import json
import os
import random
import re
from collections import deque

import torch
from torch.nn.functional import cross_entropy
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm

from agent import AgentEpisode, Harness
from rlhf import RLHFTrainer, gather, reduce_mean
from sandbox import SandboxPool
from verifier import Verifier

GIVE_UP_VALUE = 0.5
MOST_VISITS = 6
GROUP_MEMORY, STEP_MEMORY = 0.9, 0.99
SENTENCE_ENDS = (".", "!", "?", "\u3002", "\uff01", "\uff1f")
TAKES_BACK = re.compile(
    r"""\W*(?:(?:but|oh|ah|okay|ok|so|and|hmm|well|however|then)\b\W*)*
    (?:
        (?:wait|hold\ on|oops|actually|sorry|correction|scratch\ that|never\ ?mind)\b
        | no(?:pe)?\b(?=\W*$|\s*[^\w\s]|\s+(?:that|this|it|wait)\b)
        | (?:that|this|it)\b\s*(?:
            (?:is|was|does|did|would|will|could)(?:n['\u2019]t|\ not)\b
            | (?:can|won)['\u2019]t\b | cannot\b | contradicts\b
            | (?:['\u2019]s|is|was)\ (?:not|wrong|incorrect|impossible|a\ mistake)\b
        )
    )""",
    re.IGNORECASE | re.VERBOSE,
)


def compare_with_group(scores, gave_up):
    tried = (~gave_up).float()
    pass_rate = (scores * tried).sum(dim=1, keepdim=True) / tried.sum(
        dim=1, keepdim=True
    ).clamp(min=1)
    scores = torch.where(gave_up, GIVE_UP_VALUE * pass_rate, scores)
    return (scores - scores.mean(dim=1, keepdim=True)) / scores.std(
        dim=1, keepdim=True, unbiased=False
    ).clamp(min=0.25)


def split_sentences(tokenizer, reply):
    pieces = tokenizer.batch_decode([[token] for token in reply.tolist()])
    lengths, ended = [0], False
    for piece, following in zip(pieces, [*pieces[1:], ""]):
        lengths[-1] += 1
        ended = (
            "\n" in piece
            or piece.rstrip().endswith(SENTENCE_ENDS)
            or (ended and not piece.strip())
        )
        is_decimal = piece.endswith(".") and following[:1].isdigit()
        if ended and following.strip() and not is_decimal:
            lengths.append(0)
    return lengths, tokenizer.batch_decode(reply.split(lengths))


def skip_retracted(lengths, sentences):
    kept = [not TAKES_BACK.match(following) for following in [*sentences[1:], ""]]
    return torch.tensor(kept).float().repeat_interleave(torch.tensor(lengths))


class TaskPicker:
    def __init__(self, categories, indices, rollouts, seed):
        self.categories = categories
        self.rollouts = rollouts
        self.seed = seed
        self.queues = {}
        for index in indices:
            self.queues.setdefault(categories[index], deque()).append(index)
        self.tallies = {category: [0.0, 0.0] for category in self.queues}
        self.undecided = {}

    def usefulness(self, category):
        passes, attempts = self.tallies[category]
        rate = (passes + 1) / (attempts + 2)
        return (1 - rate**self.rollouts - (1 - rate) ** self.rollouts) ** 2

    def next_in(self, category):
        self.queues[category].rotate(-1)
        return self.queues[category][-1]

    def pick(self, count, step):
        source = random.Random(f"{self.seed} {step}")
        again = source.sample(
            sorted(self.undecided), min(len(self.undecided), count // 2)
        )
        return again + [
            self.next_in(category)
            for category in source.choices(
                list(self.queues),
                [self.usefulness(category) for category in self.queues],
                k=count - len(again),
            )
        ]

    def record(self, results):
        for tally in self.tallies.values():
            tally[:] = [STEP_MEMORY * value for value in tally]
        for index, rate, is_split in results:
            tally = self.tallies[self.categories[index]]
            tally[:] = [
                GROUP_MEMORY * tally[0] + rate * self.rollouts,
                GROUP_MEMORY * tally[1] + self.rollouts,
            ]
            visits = self.undecided.pop(index, 0) + 1
            if is_split and visits < MOST_VISITS:
                self.undecided[index] = visits


class RLVRTrainer(RLHFTrainer):
    def __init__(self, config, stage, model, tokenizer, dataset):
        super().__init__(config, stage, model, tokenizer, dataset)
        self.max_new_tokens = config.rlvr_max_new_tokens
        self.verifier = Verifier(os.cpu_count() // self.world_size)
        self.sandboxes = (
            SandboxPool() if any(task != "null" for task in dataset["agent"]) else None
        )
        self.harness = Harness(self.tokenizer, config.rl_output_tokens)
        self.picker = TaskPicker(
            dataset["category"],
            self.training_indices,
            config.rl_rollouts,
            config.seed,
        )

    def _evaluation_sizes(self):
        prompts = min(self.config.rl_evaluation_prompts, len(self.dataset) // 6)
        return prompts, max(1, 256 // prompts)

    def _load_scorer(self):
        return None

    def _calibrate(self):
        pass

    def _solved_examples(self):
        return [
            (
                self.tokenizer(example["prompt"])["input_ids"],
                json.loads(example["demonstration"]),
            )
            for example in self._shard(
                [
                    self.dataset[index]
                    for index in self.training_indices
                    if self.dataset[index]["demonstration"] != "[]"
                ]
            )
        ]

    def _imitation_loss(self, episodes):
        batch = self._collate(episodes)
        hidden = self._hidden(self.model_engine.module, batch)
        return torch.stack(
            [
                checkpoint(
                    lambda hidden, targets: cross_entropy(
                        self.model_engine.module.get_output_embeddings()(
                            hidden
                        ).float(),
                        targets,
                        reduction="sum",
                    ),
                    *piece,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
                for piece in zip(
                    hidden.split(self.loss_tokens),
                    batch.targets.split(self.loss_tokens),
                )
            ]
        ).sum()

    def _prepare_policy(self, baseline):
        if self.global_step or baseline.scores.mean() >= self.config.imitation_below:
            return baseline
        episodes = [
            self.harness.record(prompt, turns, self.ending_ids)
            for prompt, turns in self._solved_examples()
        ]
        if reduce_mean(len(episodes), self.device) < 1:
            return baseline

        source = random.Random(self.config.seed)
        self.model_engine.train()
        with tqdm(
            total=self.config.imitation_steps,
            desc="Learning from example solutions",
            disable=not self.is_world_process_zero(),
        ) as progress:
            for step in range(1, self.config.imitation_steps + 1):
                chosen = source.choices(episodes, k=self.config.imitation_episodes)
                tokens = reduce_mean(
                    sum(
                        reply.stop - reply.start
                        for episode in chosen
                        for reply in episode.replies
                    ),
                    self.device,
                )
                self.warm_up_rate = (
                    self.config.imitation_learning_rate
                    / self.stage.learning_rate
                    * min(1.0, step / 10)
                )
                groups = self._split(chosen, range(len(chosen)))
                total = 0.0
                for batch_index, (group, share) in enumerate(groups):
                    self.model_engine.set_gradient_accumulation_boundary(
                        batch_index == len(groups) - 1
                    )
                    loss = (
                        self._imitation_loss([chosen[index] for index in group])
                        * share
                        / tokens
                    )
                    self.model_engine.backward(loss)
                    total += loss.detach()
                self.model_engine.step()
                progress.set_postfix_str(f"loss: {total.item():.3f}")
                progress.update(1)
                if step % self.config.imitation_check_every == 0:
                    baseline = self.evaluate(
                        self.model_engine.module, self.selection_set, self.config.seed
                    )
                    solved = baseline.scores.mean().item()
                    self._report(f"Warm-up step {step}", {"solved": solved})
                    if solved >= self.config.imitation_until:
                        break

        self.warm_up_rate = None
        self.warmed_up = True
        self.scheduler.last_epoch = -1
        self.scheduler.step()
        self.optimizer.optimizer.state.clear()
        self.reference.load_state_dict(self.model_engine.module.state_dict())
        return baseline

    def _check_baseline(self, baseline):
        super()._check_baseline(baseline)
        solved = baseline.scores.mean().item()
        if solved <= self.config.rlvr_solved_floor:
            print(f"Last verifier error: {self.verifier.last_error}")
            raise RuntimeError(
                f"The starting model solved {solved:.0%} of the held-out prompts, so there is nothing to reinforce. Start from a larger model (stages and start_model_id in config.py), use easier prompts, raise rlvr_max_new_tokens, or give agent tasks a solution so the model can warm up on them."
            )
        if solved == 1:
            raise RuntimeError("The starting model already solves every prompt.")

    def _training_examples(self):
        count = self.config.rl_prompts_per_step
        self.picked = self.picker.pick(count * self.world_size, self.global_step)
        return [
            self.dataset[index]
            for index in self._shard(self.picked)
            for _ in range(self.config.rl_rollouts)
        ]

    def _start_episode(self, example, prompt):
        task = json.loads(example["agent"])
        if task:
            episode = AgentEpisode(
                self.harness,
                self.sandboxes.open(task["environment"]),
                task["budget"],
                self.engine.inbox,
                prompt,
                len(prompt) + self.config.rl_episode_tokens,
                self.max_new_tokens,
                self.stop_ids,
                self.ending_ids,
            )
        else:
            episode = super()._start_episode(example, prompt)
        episode.task = json.loads(example["verifier"])
        episode.on_finish = self._verify
        return episode

    def _verify(self, episode):
        episode.verdict = None
        sandbox = getattr(episode, "sandbox", None)
        if episode.finished:
            episode.verdict = self.verifier.submit(
                self.tokenizer.decode(
                    episode.tokens[episode.replies[-1]], skip_special_tokens=True
                ),
                episode.task,
                sandbox,
            )
        if sandbox:
            sandbox.close()

    def _score(self, _, episodes, texts):
        return torch.tensor(
            [
                (
                    self.verifier.judge(text, episode.task, episode.verdict)
                    if episode.finished
                    else 0.0
                )
                for episode, text in zip(episodes, texts)
            ]
        )

    def rollout(self, model, examples, seed):
        rollouts = super().rollout(model, examples, seed)
        rollouts.gave_up = rollouts.scores.isnan()
        rollouts.scores = rollouts.scores.nan_to_num(0.0)
        return rollouts

    def _credit(self, episode):
        replies = [
            split_sentences(self.tokenizer, torch.tensor(episode.tokens[reply]))
            for reply in episode.replies
        ]
        failed = getattr(episode, "failed", [])
        recovered = [
            index < len(failed) and failed[index] and not all(failed[index:])
            for index in range(len(replies))
        ]
        openings = [sentences[0] for _, sentences in replies[1:]] + [""]
        return torch.cat(
            [
                skip_retracted(lengths, sentences)
                * (not recovered[index] and not TAKES_BACK.match(openings[index]))
                for index, (lengths, sentences) in enumerate(replies)
            ]
        )

    def _assign(self, rollouts):
        shape = (-1, self.config.rl_rollouts)
        scores, gave_up = rollouts.scores.view(shape), rollouts.gave_up.view(shape)
        relative = compare_with_group(scores, gave_up)
        groups = torch.stack(
            [scores.mean(dim=1), (relative.abs().amax(dim=1) > self.config.rl_margin)],
            dim=1,
        )
        order = [
            index
            for rank in range(self.world_size)
            for index in self.picked[rank :: self.world_size]
        ]
        self.picker.record(
            [
                (index, rate, is_split > 0)
                for index, (rate, is_split) in zip(
                    order, gather(groups, self.device).tolist()
                )
            ]
        )

        relative = relative.flatten()
        advantages = relative * (relative.abs() > self.config.rl_margin)
        rewarded = [
            rollouts.episodes[index]
            for index in (advantages > 0).nonzero().flatten().tolist()
        ]
        for episode in rewarded:
            episode.credit = self._credit(episode)

        commands = [
            len(episode.failed)
            for episode in rollouts.episodes
            if isinstance(episode, AgentEpisode)
        ]
        return advantages, {
            "gave up": rollouts.gave_up.float().mean(),
            "mistakes skipped": (
                1 - torch.cat([episode.credit for episode in rewarded]).mean()
                if rewarded
                else 0.0
            ),
            "useful groups": groups[:, 1].mean(),
            "commands": sum(commands) / max(1, len(commands)),
        }
