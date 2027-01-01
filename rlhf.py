import json
import time
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm

from engine import ATTENTION, Engine, Episode
from trainer import Trainer, TrainingConfig

REPLY_PLACEHOLDER = "REPLYPLACEHOLDER"
LOSS_BYTES = 1 << 30
BYTES_PER_LOGIT = 24
OPTIMIZER_BYTES = 16
PASS_OVERHEAD_TOKENS = 1024
LARGEST_MISMATCH = 0.3
SMALLEST_GAIN = 1e-6
CONFIRMATION_REPEATS = 4


def split_template(tokenizer, conversation):
    prefix, suffix = tokenizer.apply_chat_template(
        [*conversation[:-1], {"role": "assistant", "content": REPLY_PLACEHOLDER}],
        tokenize=False,
    ).split(REPLY_PLACEHOLDER)
    return prefix, suffix


def find_stop_ids(tokenizer, conversation):
    closing = tokenizer.encode(
        split_template(tokenizer, conversation)[1].lstrip(), add_special_tokens=False
    )[:1]
    return {tokenizer.eos_token_id} | (set(closing) & set(tokenizer.all_special_ids))


def assign_advantages(scores, finished, typical_spread, margin):
    judged = finished & scores.isfinite()
    has_judged = judged.any(dim=1, keepdim=True)
    lowest = scores.masked_fill(~judged, torch.inf).amin(dim=1, keepdim=True)
    ranked = torch.where(judged, scores, lowest - typical_spread)
    ranked = torch.where(has_judged, ranked, 0.0)

    relative = (ranked - ranked.mean(dim=1, keepdim=True)) / ranked.std(
        dim=1, keepdim=True, unbiased=False
    ).clamp(min=0.5 * typical_spread)

    rewarded = (relative > margin) & judged
    punished = relative < -margin
    return relative * (rewarded | punished)


def policy_loss(log_probs, old_log_probs, advantages, clip_range):
    ratio = (log_probs - old_log_probs).exp()
    return -torch.minimum(
        ratio * advantages, ratio.clamp(1 - clip_range, 1 + clip_range) * advantages
    )


def entropy_weights(entropy, credit):
    weights = entropy * credit
    return weights * credit.sum() / weights.sum().clamp(min=1e-6)


def split_batches(lengths, most_tokens):
    best = [(0, 0)]
    for end, width in enumerate(lengths, 1):
        best.append(
            min(
                (best[start][0] + PASS_OVERHEAD_TOKENS + (end - start) * width, start)
                for start in range(max(0, end - max(1, most_tokens // width)), end)
            )
        )
    batches, end = [], len(lengths)
    while end:
        start = best[end][1]
        batches.append(slice(start, end))
        end = start
    return batches


def reduce_mean(value, device):
    tensor = torch.tensor(float(value), device=device)
    dist.all_reduce(tensor)
    return tensor.item() / dist.get_world_size()


def reduce_max(value, device):
    tensor = torch.tensor(float(value), device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.item()


def gather(tensor, device):
    pieces = [None] * dist.get_world_size()
    dist.all_gather_object(pieces, tensor.cpu())
    return torch.cat(pieces).to(device)


@dataclass(kw_only=True)
class RLHFConfig(TrainingConfig):
    steps: int
    prompts_per_step: int
    rollouts_per_prompt: int
    max_new_tokens: int
    temperature: float
    margin: float
    clip_range: float
    target_kl: float
    updates_per_step: int
    evaluations: int
    patience: int
    evaluation_prompts: int
    evaluation_samples: int
    parallel_episodes: int
    episode_tokens: int
    output_tokens: int
    warm_up_learning_rate: float
    seed: int


class RLHFTrainer(Trainer):
    phase = "RLHF"

    def __init__(
        self, reference_model, device, scorer=None, resume_state=None, **kwargs
    ):
        super().__init__(
            resume_step=(resume_state or {}).get("global_step", 0), **kwargs
        )
        self.scorer = scorer
        self.device = device
        self.reference = reference_model.to(self.device).eval().requires_grad_(False)
        self.typical_spread = (resume_state or {}).get("typical_spread")
        self.learning_rate_scale = (resume_state or {}).get("learning_rate_scale", 1.0)
        self.warmed_up = (resume_state or {}).get("warmed_up", False)
        self.warm_up_rate = None
        if self.warmed_up:
            self.reference.load_state_dict(self.model.state_dict())

        for model in (self.model, self.reference):
            model.config._attn_implementation = ATTENTION
        self.engine = Engine(
            self.device, self.args.temperature, self.args.parallel_episodes
        )
        self.checked_engine = False
        self.loss_tokens = max(
            64,
            LOSS_BYTES
            // (BYTES_PER_LOGIT * self.model.config.get_text_config().vocab_size),
        )

        self.ending_ids = find_stop_ids(
            self.processing_class, json.loads(self.train_dataset[0]["conversation"])
        )
        self.stop_ids = self.ending_ids | set(self.processing_class.all_special_ids)

        held_out = 2 * self.args.evaluation_prompts
        self.selection_set, self.confirmation_set = [
            [self.train_dataset[index] for index in range(start, held_out, 2)]
            for start in (0, 1)
        ]
        self.training_indices = range(held_out, len(self.train_dataset))

    def state(self):
        return {
            "global_step": self.global_step,
            "typical_spread": self.typical_spread,
            "learning_rate_scale": self.learning_rate_scale,
            "warmed_up": self.warmed_up,
        }

    def _create_scheduler(self, num_training_steps):
        for group in self.optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
        schedule = self._get_cosine_schedule_with_warmup(
            self.optimizer,
            self.args.warmup_steps,
            num_training_steps * self.args.updates_per_step,
            last_epoch=self.global_step * self.args.updates_per_step - 1,
        )
        cosine = schedule.lr_lambdas[0]
        schedule.lr_lambdas = [
            lambda step: (
                cosine(step) * self.learning_rate_scale
                if self.warm_up_rate is None
                else self.warm_up_rate
            )
        ] * len(schedule.lr_lambdas)
        return schedule

    def _plan_memory(self):
        fits = True
        self.model.gradient_checkpointing_disable()
        if self.device.type == "cuda":
            self.model.to(self.device).train()
            torch.cuda.reset_peak_memory_stats(self.device)
            try:
                self.model.base_model(
                    input_ids=torch.zeros(
                        self.args.per_device_train_batch_size,
                        self.args.max_length,
                        dtype=torch.long,
                        device=self.device,
                    ),
                    use_cache=False,
                ).last_hidden_state.float().mean().backward()
                fits = (
                    torch.cuda.max_memory_allocated(self.device)
                    + OPTIMIZER_BYTES
                    * sum(weight.numel() for weight in self.model.parameters())
                    + 2 * LOSS_BYTES
                    < 0.9 * torch.cuda.get_device_properties(self.device).total_memory
                )
            except torch.cuda.OutOfMemoryError:
                fits = False
            self.model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        self.args.gradient_checkpointing = reduce_max(not fits, self.device) > 0

    def _adjust_learning_rate(self, divergence):
        if divergence > 1.5 * self.args.target_kl:
            self.learning_rate_scale *= 0.7
        elif divergence < 0.75 * self.args.target_kl:
            self.learning_rate_scale = min(1.0, self.learning_rate_scale * 1.05)

    def _score(self, examples, _, texts):
        return self.scorer.score(
            [
                [
                    *json.loads(example["conversation"])[:-1],
                    {"role": "assistant", "content": text.strip()},
                ]
                for example, text in zip(examples, texts)
            ]
        )

    def _start_episode(self, _, prompt):
        return Episode(
            prompt,
            len(prompt) + self.args.max_new_tokens,
            self.args.max_new_tokens,
            self.stop_ids,
            self.ending_ids,
        )

    def rollout(self, model, examples, seed):
        start = time.perf_counter()
        prompts = {
            text: self.processing_class(text)["input_ids"]
            for text in {example["prompt"] for example in examples}
        }
        episodes = [
            self._start_episode(example, prompts[example["prompt"]])
            for example in examples
        ]
        was_training = model.training
        self.engine.run(model.eval(), episodes, seed)
        model.train(was_training)

        texts = self.processing_class.batch_decode(
            [episode.tokens[episode.replies[-1]] for episode in episodes],
            skip_special_tokens=True,
        )
        rollouts = SimpleNamespace(
            examples=examples,
            episodes=episodes,
            texts=texts,
            finished=torch.tensor(
                [episode.finished for episode in episodes], device=self.device
            ),
            scores=self._score(examples, episodes, texts).to(self.device),
        )
        for episode in episodes:
            episode.credit = torch.ones(episode.sampled)
        rollouts.seconds = time.perf_counter() - start
        return rollouts

    def _collate(self, episodes):
        width = max(len(episode.tokens) for episode in episodes)
        input_ids = torch.tensor(
            [
                episode.tokens + [0] * (width - len(episode.tokens))
                for episode in episodes
            ],
            device=self.device,
        )
        rows, columns = torch.tensor(
            [
                (row, column)
                for row, episode in enumerate(episodes)
                for reply in episode.replies
                for column in range(reply.start, reply.stop)
            ],
            device=self.device,
        ).unbind(1)
        return SimpleNamespace(
            input_ids=input_ids,
            rows=rows,
            places=(rows, columns - 1),
            targets=input_ids[rows, columns],
        )

    def _collate_rollouts(self, episodes, advantages, share):
        batch = self._collate(episodes)
        batch.advantages = advantages[batch.rows]
        batch.weights = torch.cat(
            [
                entropy_weights(episode.entropy.cpu(), episode.credit)
                for episode in episodes
            ]
        ).to(self.device)
        batch.sampled_log_probs = torch.cat([episode.log_probs for episode in episodes])
        batch.old_log_probs = None
        batch.share = share
        return batch

    def _hidden(self, model, batch):
        return model.base_model(
            input_ids=batch.input_ids, use_cache=False
        ).last_hidden_state[batch.places]

    def _distribution(self, model, hidden):
        return (
            model.get_output_embeddings()(hidden).float() / self.args.temperature
        ).log_softmax(-1)

    def _split(self, episodes, indices):
        indices = sorted(indices, key=lambda index: len(episodes[index].tokens))
        groups = [
            (indices[part], 1.0)
            for part in split_batches(
                [len(episodes[index].tokens) for index in indices],
                self.args.per_device_train_batch_size * self.args.max_length,
            )
        ]
        missing = int(reduce_max(len(groups), self.device)) - len(groups)
        return groups + [([0], 0.0)] * missing

    def _build_micro_batches(self, rollouts, advantages):
        return [
            self._collate_rollouts(
                [rollouts.episodes[index] for index in group], advantages[group], share
            )
            for group, share in self._split(
                rollouts.episodes, advantages.nonzero().flatten().tolist()
            )
        ]

    def _chunk_loss(self, hidden, reference, targets, advantages, weights, old):
        policy = self._distribution(self.model_engine.module, hidden)
        with torch.no_grad():
            reference = self._distribution(self.reference, reference)
        log_probs = policy.gather(-1, targets[:, None])[:, 0]
        divergence = (policy.exp() * (policy - reference)).sum(-1)
        mean_divergence = divergence.detach().mean()
        loss = (
            policy_loss(
                log_probs,
                log_probs.detach() if old is None else old,
                advantages,
                self.args.clip_range,
            )
            * weights
            * (mean_divergence < 3 * self.args.target_kl)
            + divergence * mean_divergence / self.args.target_kl
        )
        return loss.sum(), log_probs.detach(), divergence.detach().sum()

    def _loss(self, batch):
        pieces = [
            part.split(self.loss_tokens)
            for part in (
                self._hidden(self.model_engine.module, batch),
                batch.reference,
                batch.targets,
                batch.advantages,
                batch.weights,
            )
        ]
        losses, log_probs, divergences = zip(
            *[
                checkpoint(
                    self._chunk_loss,
                    *piece,
                    old,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
                for *piece, old in zip(
                    *pieces,
                    (
                        [None] * len(pieces[0])
                        if batch.old_log_probs is None
                        else batch.old_log_probs.split(self.loss_tokens)
                    ),
                )
            ]
        )
        if batch.old_log_probs is None:
            batch.old_log_probs = torch.cat(log_probs)
        return torch.stack(losses).sum(), torch.stack(divergences).sum()

    def _check_engine(self, batches):
        mismatch = reduce_mean(
            torch.cat(
                [batch.old_log_probs - batch.sampled_log_probs for batch in batches]
            )
            .abs()
            .mean(),
            self.device,
        )
        if mismatch > LARGEST_MISMATCH:
            raise RuntimeError(
                f"Generated tokens don't match the model's own probabilities (off by {mismatch:.2f} on average), so {type(self.model).__name__} isn't supported by engine.py."
            )
        self.checked_engine = True

    def update(self, rollouts, advantages):
        start = time.perf_counter()
        batches = self._build_micro_batches(rollouts, advantages)
        if not batches:
            return {"kl": 0.0}

        active_tokens = reduce_mean(
            sum(batch.share * len(batch.targets) for batch in batches), self.device
        )
        self.model_engine.train()
        with torch.no_grad():
            for batch in batches:
                batch.reference = self._hidden(self.reference, batch)

        for update_index in range(self.args.updates_per_step):
            totals = torch.zeros(2, device=self.device)
            for batch_index, batch in enumerate(batches):
                self.model_engine.set_gradient_accumulation_boundary(
                    batch_index == len(batches) - 1
                )
                loss, divergence = self._loss(batch)
                loss = loss * batch.share / active_tokens
                self.model_engine.backward(loss)
                totals += torch.stack([loss.detach(), divergence * batch.share])

            if not totals.isfinite().all():
                raise RuntimeError(
                    "RL loss became non-finite. Lower RL_LEARNING_RATE or switch PRECISION."
                )
            loss_sum, divergence_sum = totals.tolist()
            self.total_loss += loss_sum
            if update_index == 0 and not self.checked_engine:
                self._check_engine(batches)
            divergence_mean = reduce_mean(divergence_sum, self.device) / active_tokens
            self._adjust_learning_rate(divergence_mean)
            self.model_engine.step()

        return {
            "kl": divergence_mean,
            "update seconds": time.perf_counter() - start,
        }

    def _shard(self, examples):
        return examples[max(self.local_rank, 0) :: self.world_size]

    def evaluate(self, model, examples, seed, repeats=1):
        samples = repeats * self.args.evaluation_samples
        rollouts = self.rollout(
            model,
            [example for example in self._shard(examples) for _ in range(samples)],
            seed + max(self.local_rank, 0),
        )
        return SimpleNamespace(
            scores=gather(rollouts.scores.view(-1, samples).mean(dim=1), self.device),
            finished=gather(rollouts.finished.float(), self.device).mean().item(),
            length=gather(
                torch.tensor([float(episode.sampled) for episode in rollouts.episodes]),
                self.device,
            )
            .mean()
            .item(),
            texts=rollouts.texts,
        )

    @staticmethod
    def compare(candidate, baseline):
        difference = candidate.scores - baseline.scores
        return SimpleNamespace(
            gain=difference.mean().item(),
            confidence=(
                difference.mean() / (difference.std() / len(difference) ** 0.5 + 1e-8)
            ).item(),
            win_rate=((difference > 0).float() + 0.5 * (difference == 0).float())
            .mean()
            .item(),
        )

    def _report(self, title, metrics):
        if self.is_world_process_zero():
            tqdm.write(f"{title} | {self._format_metrics(metrics)}")

    def _calibrate(self):
        conversations = [
            json.loads(example["conversation"]) for example in self.selection_set[:64]
        ]
        accuracy = self.scorer.calibrate(
            conversations,
            [
                [*conversation[:-1], other[-1]]
                for conversation, other in zip(
                    conversations, conversations[1:] + conversations[:1]
                )
            ],
        )
        self._report("Scorer check", {"prefers matching reply": accuracy})
        if accuracy < 0.25:
            raise RuntimeError(
                f"The scorer prefers replies to a different prompt {1 - accuracy:.0%} of the time, so its score is probably inverted. Check REWARD_LABEL and REWARD_TEMPLATE."
            )
        if accuracy < 0.6 and self.is_world_process_zero():
            print(
                "Warning: the scorer barely notices when a reply belongs to a different prompt. That is expected for style or sentiment scorers, but a quality scorer should do much better, so check REWARD_TEMPLATE."
            )

    def _prepare_policy(self, baseline):
        return baseline

    def _check_baseline(self, baseline):
        if baseline.finished < 0.1:
            raise RuntimeError(
                f"Only {baseline.finished:.0%} of the instruct model's replies end on their own within {self.args.max_new_tokens} tokens. Raise RL_MAX_NEW_TOKENS, or rerun the instruct phase so it learns to emit the end-of-turn token."
            )

    def _snapshot(self):
        return {
            name: tensor.detach().cpu().clone()
            for name, tensor in self.model_engine.module.state_dict().items()
        }

    def _training_examples(self):
        stride = self.args.prompts_per_step
        first = (self.global_step * self.world_size + max(self.local_rank, 0)) * stride
        return [
            self.train_dataset[
                self.training_indices[index % len(self.training_indices)]
            ]
            for index in range(first, first + stride)
            for _ in range(self.args.rollouts_per_prompt)
        ]

    def _assign(self, rollouts):
        shape = (-1, self.args.rollouts_per_prompt)
        scores, finished = rollouts.scores.view(shape), rollouts.finished.view(shape)

        if self.typical_spread is None:
            self.typical_spread = reduce_mean(
                scores.nan_to_num(0.0, 0.0, 0.0).std(dim=1, unbiased=False).mean(),
                self.device,
            )
            if self.typical_spread == 0:
                raise RuntimeError(
                    "Every rollout got the same score, so there is nothing to rank."
                )

        return (
            assign_advantages(
                scores, finished, self.typical_spread, self.args.margin
            ).flatten(),
            {},
        )

    def training_step(self):
        rollouts = self.rollout(
            self.model_engine.module,
            self._training_examples(),
            self.args.seed + 1000 * (self.global_step + 1) + max(self.local_rank, 0),
        )
        advantages, details = self._assign(rollouts)
        metrics = {
            "score": reduce_mean(
                rollouts.scores.nan_to_num(0.0, 0.0, 0.0).mean(), self.device
            ),
            "rewarded": reduce_mean((advantages > 0).float().mean(), self.device),
            "punished": reduce_mean((advantages < 0).float().mean(), self.device),
            "finished": reduce_mean(rollouts.finished.float().mean(), self.device),
            **{
                name: reduce_mean(value, self.device) for name, value in details.items()
            },
        }
        return {
            **metrics,
            **self.update(rollouts, advantages),
            "rollout seconds": rollouts.seconds,
        }

    def _should_stop(self):
        control = SimpleNamespace(should_training_stop=False)
        for callback in self.callbacks:
            callback.on_step_end(
                self.args,
                SimpleNamespace(global_step=self.global_step, epoch=0),
                control,
                trainer=self,
            )
        return reduce_max(control.should_training_stop, self.device) > 0

    def train(self):
        start_time = time.time()
        self._calibrate()
        self._plan_memory()
        self._initialize_deepspeed(self.args.steps)

        baseline = self.evaluate(self.reference, self.selection_set, self.args.seed)
        self._report(
            "Instruct model",
            {
                "score": baseline.scores.mean().item(),
                "finished": baseline.finished,
                "reply tokens": baseline.length,
            },
        )
        baseline = self._prepare_policy(baseline)
        self._check_baseline(baseline)

        best = SimpleNamespace(gain=0.0, weights=None)
        stale_evaluations = 0

        def consider_snapshot():
            candidate = self.evaluate(
                self.model_engine.module, self.selection_set, self.args.seed
            )
            result = self.compare(candidate, baseline)
            self._report(
                f"Evaluation at step {self.global_step}",
                {
                    "score": candidate.scores.mean().item(),
                    "gain": result.gain,
                    "win rate": result.win_rate,
                    "finished": candidate.finished,
                    "reply tokens": candidate.length,
                },
            )
            if (
                result.gain <= best.gain + SMALLEST_GAIN
                or candidate.finished < baseline.finished - 0.05
            ):
                return False
            best.gain, best.weights = result.gain, self._snapshot()
            return True

        if self.global_step > 0:
            consider_snapshot()

        evaluate_every = max(1, self.args.steps // self.args.evaluations)
        stopped_early = False
        with tqdm(
            total=self.args.steps,
            initial=self.global_step,
            desc=self.phase,
            disable=not self.is_world_process_zero(),
        ) as progress:
            while self.global_step < self.args.steps:
                metrics = self.training_step()
                self.global_step += 1
                progress.set_postfix_str(self._format_metrics(metrics))
                progress.update(1)

                stopped_early = self._should_stop()
                if (
                    stopped_early
                    or self.global_step % evaluate_every == 0
                    or self.global_step == self.args.steps
                ):
                    self._report(f"Step {self.global_step}", metrics)
                    stale_evaluations = (
                        0 if consider_snapshot() else stale_evaluations + 1
                    )
                if stopped_early or stale_evaluations >= self.args.patience:
                    break

        self.model_engine.module.load_state_dict(
            best.weights or self.reference.state_dict()
        )
        improved = best.weights is not None
        if improved and not stopped_early:
            result = self.compare(
                *[
                    self.evaluate(
                        model,
                        self.confirmation_set,
                        self.args.seed + 1,
                        CONFIRMATION_REPEATS,
                    )
                    for model in (self.model_engine.module, self.reference)
                ]
            )
            improved = result.confidence > 1.64
            self._report("Confirmation on unseen prompts", vars(result))
            if not improved:
                self.model_engine.module.load_state_dict(self.reference.state_dict())

        if self.is_world_process_zero():
            print(
                f"{self.phase} {'paused' if stopped_early else 'finished'} after {(time.time() - start_time) / 60:.1f} minutes, "
                + (
                    "keeping the best snapshot."
                    if improved
                    else (
                        "no reliable improvement over the warmed-up model, keeping that one."
                        if self.warmed_up
                        else "no reliable improvement over the instruct model."
                    )
                )
            )
        return SimpleNamespace(
            training_loss=self.total_loss / max(1, self.global_step),
            completed=not stopped_early,
            accepted=improved or self.warmed_up,
        )
