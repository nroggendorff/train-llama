import math
import time
from functools import partial
from types import SimpleNamespace

import deepspeed
import torch
import torch.distributed as dist
from torch.nn.functional import cross_entropy
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, DistributedSampler
from tqdm.auto import tqdm

from config import DTYPE

LOSS_BYTES = 1 << 30
BYTES_PER_LOGIT = 24


def reduce_mean(value, device):
    tensor = torch.tensor(float(value), device=device)
    dist.all_reduce(tensor)
    return tensor.item() / dist.get_world_size()


def reduce_max(value, device):
    tensor = torch.tensor(float(value), device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.item()


def deepspeed_config(config, stage):
    return {
        "zero_optimization": {
            "stage": 2,
            "offload_optimizer": {"device": "none"},
            "offload_param": {"device": "none"},
            "overlap_comm": True,
            "contiguous_gradients": True,
            "sub_group_size": 1e9,
            "reduce_bucket_size": 5e8,
            "allgather_partitions": True,
            "allgather_bucket_size": 5e8,
            "reduce_scatter": True,
            "round_robin_gradients": True,
        },
        **(
            {"bf16": {"enabled": True}}
            if DTYPE == torch.bfloat16
            else {
                "fp16": {
                    "enabled": DTYPE == torch.float16,
                    "auto_cast": False,
                    "loss_scale": 0,
                    "loss_scale_window": 1000,
                    "initial_scale_power": 16,
                    "hysteresis": 2,
                    "min_loss_scale": 1,
                }
            }
        ),
        "gradient_clipping": config.gradient_clip,
        "train_batch_size": config.batch_size
        * stage.gradient_accumulation_steps
        * dist.get_world_size(),
        "train_micro_batch_size_per_gpu": config.batch_size,
        "gradient_accumulation_steps": stage.gradient_accumulation_steps,
        "wall_clock_breakdown": False,
        "steps_per_print": 2000000000,
    }


def plain_labels(input_ids):
    return input_ids.clone()


def assistant_labels(start_id, end_id, input_ids):
    labels = input_ids.clone()
    for row in labels:
        inside = False
        for index, token in enumerate(row.tolist()):
            if not inside:
                inside = token == start_id
                row[index] = -100
            elif token == end_id:
                inside = False
    return labels


def collate(tokenizer, max_length, labels, examples):
    batch = tokenizer(
        [example["text"] for example in examples],
        truncation=True,
        max_length=max_length,
        padding="longest",
        pad_to_multiple_of=8,
        padding_side="right",
        add_special_tokens=False,
        return_tensors="pt",
    )
    return {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
        "labels": labels(batch["input_ids"]).masked_fill(
            batch["attention_mask"] == 0, -100
        ),
    }


def format_metrics(metrics):
    return " | ".join(
        (
            f"{key}: {value:.2e}"
            if isinstance(value, float) and 0 < abs(value) < 0.01
            else (
                f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}"
            )
        )
        for key, value in metrics.items()
    )


class SupervisedTrainer:
    def __init__(self, config, stage, model, tokenizer, dataset):
        self.config = config
        self.stage = stage
        self.model = model
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.device = (
            torch.device("cuda", dist.get_node_local_rank())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.gradient_checkpointing = True
        self.loss_tokens = max(
            64,
            LOSS_BYTES
            // (BYTES_PER_LOGIT * self.model.config.get_text_config().vocab_size),
        )
        self.global_step = 0
        self.total_loss = 0.0
        self.loss_count = 0
        self.consecutive_nan_steps = 0
        self.records = []
        self.model_engine = None
        self.optimizer = None
        self.scheduler = None

    def is_world_process_zero(self):
        return self.rank == 0

    def _labels(self):
        return plain_labels

    def _create_dataloader(self):
        return DataLoader(
            self.dataset,
            batch_size=self.config.batch_size,
            collate_fn=partial(
                collate, self.tokenizer, self.config.max_length, self._labels()
            ),
            num_workers=self.config.dataloader_workers,
            pin_memory=True,
            sampler=DistributedSampler(
                self.dataset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=True,
                seed=self.config.seed,
                drop_last=True,
            ),
            **(
                dict(
                    persistent_workers=True,
                    prefetch_factor=self.config.prefetch_factor,
                )
                if self.config.dataloader_workers > 0
                else {}
            ),
        )

    def _create_optimizer(self):
        groups = [
            group
            for group in (
                {
                    "params": [
                        parameter
                        for parameter in self.model.parameters()
                        if (parameter.ndim < 2) == exempt and parameter.requires_grad
                    ],
                    "weight_decay": 0.0 if exempt else self.stage.weight_decay,
                }
                for exempt in (False, True)
            )
            if group["params"]
        ]
        try:
            return AdamW(
                groups,
                lr=self.stage.learning_rate,
                betas=self.config.adam_betas,
                fused=True,
            )
        except (RuntimeError, ValueError) as error:
            if self.is_world_process_zero():
                print(
                    f"Fused AdamW unavailable ({error}), falling back to standard AdamW"
                )
            return AdamW(
                groups, lr=self.stage.learning_rate, betas=self.config.adam_betas
            )

    @staticmethod
    def _cosine_schedule(optimizer, warmup_steps, training_steps):
        def multiplier(step):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(
                max(1, training_steps - warmup_steps)
            )
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return LambdaLR(optimizer, multiplier)

    def _create_scheduler(self, training_steps):
        return self._cosine_schedule(
            self.optimizer, self.stage.warmup_steps, training_steps
        )

    def _initialize_deepspeed(self, training_steps):
        if self.gradient_checkpointing:
            self.model.activation_checkpointing_enable(
                activation_checkpointing_kwargs={"use_reentrant": False}
            )
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler(training_steps)
        self.model_engine, self.optimizer, _, self.scheduler = deepspeed.initialize(
            model=self.model,
            optimizer=self.optimizer,
            lr_scheduler=self.scheduler,
            config=deepspeed_config(self.config, self.stage),
            dist_init_required=False,
        )
        if self.is_world_process_zero():
            print(
                f"\nDeepSpeed: world size {self.world_size}, precision {DTYPE}, ZeRO stage 2, "
                f"gradient accumulation {self.stage.gradient_accumulation_steps}, "
                f"effective batch size {self.config.batch_size * self.world_size * self.stage.gradient_accumulation_steps}"
            )

    def _cross_entropy(self, hidden, targets):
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
                    hidden.split(self.loss_tokens), targets.split(self.loss_tokens)
                )
            ]
        ).sum()

    def training_step(self, batch):
        self.model_engine.train()
        batch = {key: value.to(self.device) for key, value in batch.items()}
        targets = batch["labels"][:, 1:]
        labeled = targets != -100
        loss = self._cross_entropy(
            self.model_engine.module.base_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
            ).last_hidden_state[:, :-1][labeled],
            targets[labeled],
        ) / labeled.sum().clamp(min=1)
        loss_value = reduce_mean(loss.detach(), self.device)

        if not math.isfinite(loss_value):
            self.consecutive_nan_steps += 1
            if self.is_world_process_zero():
                print(
                    f"Warning: non-finite loss ({loss_value}) at step {self.global_step}, "
                    f"skipping batch ({self.consecutive_nan_steps}/{self.config.max_nonfinite_steps})"
                )
            if self.consecutive_nan_steps >= self.config.max_nonfinite_steps:
                raise RuntimeError(
                    f"Loss was non-finite for {self.consecutive_nan_steps} consecutive steps. "
                    "Training is unstable; consider lowering the learning rate."
                )
            return None

        self.consecutive_nan_steps = 0
        self.model_engine.backward(loss)
        self.total_loss += loss_value
        self.loss_count += 1
        return loss_value

    def train(self):
        loader = self._create_dataloader()
        if len(loader) == 0:
            raise ValueError(
                "Training dataloader produced no batches; check dataset size, "
                "batch size, and gradient_accumulation_steps."
            )
        accumulation = self.stage.gradient_accumulation_steps
        steps_per_epoch = max(1, len(loader) // accumulation)
        training_steps = max(1, int(self.config.epochs * steps_per_epoch))
        self._initialize_deepspeed(training_steps)

        if self.is_world_process_zero():
            print(
                f"{self.stage.name}: {len(self.dataset)} examples, {self.config.epochs} epochs, "
                f"{training_steps} optimization steps, {self.stage.warmup_steps} warmup steps, "
                f"learning rate {self.stage.learning_rate}, "
                f"{sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad):,} trainable parameters\n"
            )

        log_loss, log_steps = 0.0, 0
        start_time = last_log_time = time.time()
        epoch = 0
        while self.global_step < training_steps:
            loader.sampler.set_epoch(epoch)
            epoch_start_time = time.time()
            with tqdm(
                total=steps_per_epoch,
                desc=f"{self.stage.name} epoch {epoch + 1}",
                mininterval=1.0,
                disable=not self.is_world_process_zero(),
            ) as progress:
                for batch in loader:
                    loss = self.training_step(batch)
                    if loss is None:
                        continue
                    log_loss += loss
                    log_steps += 1
                    boundary = self.model_engine.is_gradient_accumulation_boundary()
                    self.model_engine.step()
                    if not boundary:
                        continue
                    self.global_step += 1

                    if (
                        self.global_step % self.config.logging_steps == 0
                        and log_steps > 0
                    ):
                        now = time.time()
                        steps_per_second = self.config.logging_steps / max(
                            now - last_log_time, 1e-9
                        )
                        metrics = {
                            "loss": log_loss / log_steps,
                            "learning_rate": self.scheduler.get_last_lr()[0],
                            "step": self.global_step,
                        }
                        self.records.append({"stage": self.stage.name, **metrics})
                        progress.set_postfix_str(format_metrics(metrics))
                        if (
                            self.is_world_process_zero()
                            and self.global_step % (self.config.logging_steps * 5) == 0
                        ):
                            print(
                                f"\nStep {self.global_step}/{training_steps} | {format_metrics(metrics)}\n"
                                f"Speed: {steps_per_second * self.config.batch_size * self.world_size * accumulation:.2f} samples/s | "
                                f"{steps_per_second:.2f} steps/s"
                            )
                        log_loss, log_steps, last_log_time = 0.0, 0, now

                    progress.update(1)
                    if self.global_step >= training_steps:
                        break

            if self.is_world_process_zero():
                print(
                    f"Epoch {epoch + 1} completed in {(time.time() - epoch_start_time) / 60:.2f} minutes"
                )
            epoch += 1

        training_loss = self.total_loss / max(1, self.loss_count)
        if self.is_world_process_zero():
            print(
                f"{self.stage.name} finished in {(time.time() - start_time) / 60:.2f} minutes, "
                f"average loss {training_loss:.4f}, final learning rate {self.scheduler.get_last_lr()[0]:.2e}\n"
            )
        return SimpleNamespace(training_loss=training_loss, accepted=True)


class InstructTrainer(SupervisedTrainer):
    def _labels(self):
        return partial(
            assistant_labels,
            *self.tokenizer.convert_tokens_to_ids(list(self.config.chat_tokens[1:])),
        )
