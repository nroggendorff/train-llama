import json
import math
import time
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm

from scorer import run_in_chunks
from trainer import Trainer, TrainingConfig

REPLY_PLACEHOLDER = "REPLYPLACEHOLDER"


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


def entropy_weights(distribution, mask):
    entropy = -(distribution.exp() * distribution).sum(-1) * mask
    return (
        entropy
        * mask.sum(dim=1, keepdim=True)
        / entropy.sum(dim=1, keepdim=True).clamp(min=1e-6)
    )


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

        self.processing_class.padding_side = "left"
        if self.processing_class.pad_token_id is None:
            self.processing_class.pad_token = self.processing_class.eos_token

        self.stop_ids = find_stop_ids(
            self.processing_class, json.loads(self.train_dataset[0]["conversation"])
        )
        self.special_ids = torch.tensor(
            sorted(self.stop_ids | set(self.processing_class.all_special_ids)),
            device=self.device,
        )

        held_out = 2 * self.args.evaluation_prompts
        self.selection_set, self.confirmation_set = [
            [self.train_dataset[index] for index in range(start, held_out, 2)]
            for start in (0, 1)
        ]
        self.training_indices = range(held_out, len(self.train_dataset))
        self.rollout_chunk = self.args.prompts_per_step * self.args.rollouts_per_prompt

    def state(self):
        return {
            "global_step": self.global_step,
            "typical_spread": self.typical_spread,
            "learning_rate_scale": self.learning_rate_scale,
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
            lambda step: cosine(step) * self.learning_rate_scale
        ] * len(schedule.lr_lambdas)
        return schedule

    def _adjust_learning_rate(self, divergence):
        if divergence > 1.5 * self.args.target_kl:
            self.learning_rate_scale *= 0.7
        elif divergence < 0.75 * self.args.target_kl:
            self.learning_rate_scale = min(1.0, self.learning_rate_scale * 1.05)

    def _score(self, examples, texts):
        return self.scorer.score(
            [
                [
                    *json.loads(example["conversation"])[:-1],
                    {"role": "assistant", "content": text.strip()},
                ]
                for example, text in zip(examples, texts)
            ]
        )

    @torch.no_grad()
    def rollout(self, model, examples, seed):
        def generate(chunk):
            prompts = self.processing_class(
                [example["prompt"] for example in chunk],
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            return prompts["attention_mask"], model.generate(
                input_ids=prompts["input_ids"],
                attention_mask=prompts["attention_mask"],
                do_sample=True,
                temperature=self.args.temperature,
                top_k=0,
                top_p=1.0,
                max_new_tokens=self.args.max_new_tokens,
                eos_token_id=self.special_ids.tolist(),
                pad_token_id=self.processing_class.pad_token_id,
                use_cache=True,
            )

        was_training = model.training
        model.eval()
        with torch.random.fork_rng(
            devices=[self.device] if self.device.type == "cuda" else []
        ):
            torch.manual_seed(seed)
            chunks, self.rollout_chunk = run_in_chunks(
                generate, examples, self.rollout_chunk
            )
        model.train(was_training)

        rows = [
            (tokens[: mask.shape[0]][mask.bool()], tokens[mask.shape[0] :])
            for prompt_mask, sequences in chunks
            for mask, tokens in zip(prompt_mask, sequences)
        ]
        prompt_ids, replies = [], []
        for prompt, reply in rows:
            stops = torch.isin(reply, self.special_ids).nonzero()
            prompt_ids.append(prompt)
            replies.append(reply[: stops[0].item() + 1] if len(stops) else reply)

        finished = torch.tensor(
            [reply[-1].item() in self.stop_ids for reply in replies],
            device=self.device,
        )
        texts = self.processing_class.batch_decode(replies, skip_special_tokens=True)
        return SimpleNamespace(
            examples=examples,
            prompts=prompt_ids,
            replies=replies,
            credit=[torch.ones(len(reply), device=self.device) for reply in replies],
            texts=texts,
            finished=finished,
            scores=self._score(examples, texts).to(self.device),
        )

    def _collate(self, prompts, replies):
        prompt_width = max(map(len, prompts))
        reply_width = max(map(len, replies))
        input_ids = torch.full(
            (len(prompts), prompt_width + reply_width),
            self.processing_class.pad_token_id,
            device=self.device,
        )
        attention_mask = torch.zeros_like(input_ids)
        for row, (prompt, reply) in enumerate(zip(prompts, replies)):
            columns = slice(prompt_width - len(prompt), prompt_width + len(reply))
            input_ids[row, columns] = torch.cat([prompt, reply])
            attention_mask[row, columns] = 1
        return SimpleNamespace(
            inputs={
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": (attention_mask.cumsum(-1) - 1).clamp(min=0),
                "logits_to_keep": reply_width + 1,
                "use_cache": False,
            },
            reply_ids=input_ids[:, prompt_width:],
            reply_mask=attention_mask[:, prompt_width:].float(),
        )

    def _distribution(self, model, batch):
        return (
            model(**batch.inputs).logits[:, :-1].float() / self.args.temperature
        ).log_softmax(-1)

    def _build_micro_batches(self, rollouts, advantages):
        kept = sorted(
            advantages.nonzero().flatten().tolist(),
            key=lambda index: len(rollouts.prompts[index])
            + len(rollouts.replies[index]),
        )
        size = self.args.per_device_train_batch_size
        count = int(reduce_max(math.ceil(len(kept) / size), self.device))
        groups = [kept[start : start + size] for start in range(0, len(kept), size)]
        batches = []
        for position in range(count):
            is_filler = position >= len(groups)
            group = [0] if is_filler else groups[position]
            batch = self._collate(
                [rollouts.prompts[index] for index in group],
                [rollouts.replies[index] for index in group],
            )
            batch.advantages = advantages[group][:, None]
            batch.active = batch.reply_mask * (not is_filler)
            batch.credited = batch.active * pad_sequence(
                [rollouts.credit[index] for index in group], batch_first=True
            )
            batches.append(batch)
        return batches

    def update(self, rollouts, advantages):
        batches = self._build_micro_batches(rollouts, advantages)
        if not batches:
            return {"kl": 0.0}

        active_tokens = reduce_mean(
            sum(batch.active.sum().item() for batch in batches), self.device
        )
        self.model_engine.train()

        for update_index in range(self.args.updates_per_step):
            divergence_sum = 0.0
            for batch_index, batch in enumerate(batches):
                self.model_engine.set_gradient_accumulation_boundary(
                    batch_index == len(batches) - 1
                )
                with torch.no_grad():
                    reference = self._distribution(self.reference, batch)
                policy = self._distribution(self.model_engine, batch)
                log_probs = policy.gather(-1, batch.reply_ids[..., None])[..., 0]
                if update_index == 0:
                    batch.old_log_probs = log_probs.detach()
                    batch.entropy_weights = entropy_weights(
                        policy.detach(), batch.credited
                    )

                divergence = (policy.exp() * (policy - reference)).sum(-1)
                mean_divergence = (
                    divergence.detach() * batch.active
                ).sum() / batch.active.sum().clamp(min=1)
                token_loss = (
                    policy_loss(
                        log_probs,
                        batch.old_log_probs,
                        batch.advantages,
                        self.args.clip_range,
                    )
                    * batch.entropy_weights
                    * (mean_divergence < 3 * self.args.target_kl)
                    + divergence * mean_divergence / self.args.target_kl
                )
                loss = (token_loss * batch.active).sum() / active_tokens
                if not loss.isfinite():
                    raise RuntimeError(
                        "RL loss became non-finite. Lower RL_LEARNING_RATE or switch PRECISION."
                    )
                self.model_engine.backward(loss)
                self.total_loss += loss.item()
                divergence_sum += (divergence.detach() * batch.active).sum().item()

            divergence_mean = reduce_mean(divergence_sum, self.device) / active_tokens
            self._adjust_learning_rate(divergence_mean)
            self.model_engine.step()

        return {"kl": divergence_mean}

    def _shard(self, examples):
        return examples[max(self.local_rank, 0) :: self.world_size]

    def evaluate(self, model, examples, seed):
        samples = self.args.evaluation_samples
        rollouts = self.rollout(
            model,
            [example for example in self._shard(examples) for _ in range(samples)],
            seed + max(self.local_rank, 0),
        )
        return SimpleNamespace(
            scores=gather(rollouts.scores.view(-1, samples).mean(dim=1), self.device),
            finished=gather(rollouts.finished.float(), self.device).mean().item(),
            length=gather(
                torch.tensor([float(len(reply)) for reply in rollouts.replies]),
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
        return {**metrics, **self.update(rollouts, advantages)}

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
                result.gain <= best.gain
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
        accepted = best.weights is not None
        if accepted and not stopped_early:
            result = self.compare(
                self.evaluate(
                    self.model_engine.module, self.confirmation_set, self.args.seed + 1
                ),
                self.evaluate(
                    self.reference, self.confirmation_set, self.args.seed + 1
                ),
            )
            accepted = result.confidence > 1.64
            self._report("Confirmation on unseen prompts", vars(result))

        if self.is_world_process_zero():
            print(
                f"{self.phase} {'paused' if stopped_early else 'finished'} after {(time.time() - start_time) / 60:.1f} minutes, "
                + (
                    "keeping the best snapshot."
                    if accepted
                    else "no reliable improvement over the instruct model."
                )
            )
        return SimpleNamespace(
            training_loss=self.total_loss / max(1, self.global_step),
            completed=not stopped_early,
            accepted=accepted,
        )
