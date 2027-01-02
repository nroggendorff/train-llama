from dataclasses import dataclass
from functools import cached_property

import torch

STAGES = ("pretrain", "instruct", "rlhf", "rlvr")


@dataclass
class Config:
    stages: tuple = STAGES
    start_model_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    dataset_directory: str = "data"
    output_directory: str = "output"
    seed: int = 42
    max_retries: int = 5

    pretrain_dataset_id: str = "nroggendorff/picorpus"
    instruct_dataset_id: str = "nroggendorff/openhermes"
    rlvr_dataset: str = "nroggendorff/5-6-max-4000-tasks"
    pretrain_document_limit: int = 1_000_000_000
    instruct_document_limit: int = 1_000_000_000
    shuffle_buffer: int = 10000
    rlvr_least_rows: int = 48

    vocabulary_size: int = 52000
    bos_token: str = "<s>"
    eos_token: str = "</s>"
    unknown_token: str = "<unk>"
    padding_token: str = "<pad>"
    mask_token: str = "<mask>"
    chat_tokens: tuple = ("<|user|>", "<|bot|>", "<|end|>")
    chat_template: str = (
        "{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
        "{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}"
        "{% if message['role'] == 'user' %}{{ '<|user|>\n' + message['content'] + '<|end|>\n' }}"
        "{% elif message['role'] == 'assistant' %}{{ '<|bot|>\n' + message['content'] + '<|end|>\n' + eos_token}}"
        "{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}"
    )

    target_parameters: int = 200_000_000
    tie_word_embeddings: bool = True
    rms_norm_epsilon: float = 1e-5
    initializer_range: float = 0.02
    max_length: int = 2048

    epochs: float = 3.0
    learning_rate: float = 3e-4
    instruct_learning_rate: float = 2e-5
    warmup_steps: int = 0
    weight_decay: float = 1e-2
    batch_size: int = 4
    gradient_accumulation_steps: int = 2
    adam_betas: tuple = (0.9, 0.95)
    gradient_clip: float = 1.0
    max_nonfinite_steps: int = 50
    dataloader_workers: int = 4
    prefetch_factor: int = 2

    reward_model_id: str = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"
    reward_template: str = ""
    reward_label: str = ""
    reward_trust_remote_code: bool = False

    rl_steps: int = 300
    rl_learning_rate: float = 2e-5
    rl_warmup_steps: int = 10
    rl_weight_decay: float = 0.0
    rl_prompts_per_step: int = 8
    rl_rollouts: int = 8
    rlhf_max_new_tokens: int = 256
    rlvr_max_new_tokens: int = 512
    rl_max_commands: int = 10
    rl_episode_tokens: int = 1024
    rl_target_kl: float = 0.1
    rl_temperature: float = 1.0
    rl_margin: float = 0.5
    rl_clip_range: float = 0.2
    rl_updates_per_step: int = 2
    rl_evaluations: int = 10
    rl_patience: int = 5
    rl_evaluation_prompts: int = 128
    rl_evaluation_samples: int = 1
    rlvr_selection_samples: int = 256
    rl_parallel_episodes: int = 256
    rl_least_finished: float = 0.1
    rlvr_solved_floor: float = 0.0

    imitation_learning_rate: float = 1e-4
    imitation_below: float = 0.1
    imitation_until: float = 0.25
    imitation_steps: int = 600
    imitation_check_every: int = 25
    imitation_episodes: int = 32

    @property
    def stage_names(self):
        unknown = set(self.stages) - set(STAGES)
        if unknown:
            raise ValueError(f"Unknown stages {sorted(unknown)}, pick from {STAGES}.")
        return tuple(name for name in STAGES if name in self.stages)

    @property
    def tokenizer_directory(self):
        return f"{self.dataset_directory}/tokenizer"

    @property
    def log_path(self):
        return f"{self.output_directory}/log.json"

    def stage_directory(self, name):
        return f"{self.output_directory}/{name}"

    @property
    def logging_steps(self):
        return max(self.batch_size, self.warmup_steps)

    @property
    def rl_output_tokens(self):
        return self.rl_episode_tokens // 6

    @cached_property
    def topology(self):
        best = None
        for hidden_size in range(128, 16384 + 1, 128):
            intermediate_size = ((int(8 * hidden_size / 3) + 255) // 256) * 256
            head_count = hidden_size // 128
            key_value_head_count = next(
                candidate
                for candidate in range(max(1, round(head_count / 4)), 0, -1)
                if head_count % candidate == 0
            )
            for layer_count in range(
                max(4, hidden_size // 128), max(8, hidden_size // 32) + 1
            ):
                parameter_count = (
                    self.vocabulary_size
                    * hidden_size
                    * (1 if self.tie_word_embeddings else 2)
                    + layer_count
                    * (
                        2 * hidden_size**2
                        + 2 * hidden_size * key_value_head_count * 128
                        + 3 * hidden_size * intermediate_size
                        + 2 * hidden_size
                    )
                    + hidden_size
                )
                difference = abs(parameter_count - self.target_parameters)
                if best is None or difference < best[0]:
                    best = (
                        difference,
                        dict(
                            hidden_size=hidden_size,
                            layer_count=layer_count,
                            intermediate_size=intermediate_size,
                            head_count=head_count,
                            key_value_head_count=key_value_head_count,
                            parameter_count=parameter_count,
                        ),
                    )
                elif parameter_count > self.target_parameters and difference > best[0]:
                    break
        return best[1]


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = (
    torch.bfloat16
    if DEVICE == "cuda" and torch.cuda.is_bf16_supported()
    else torch.float16 if DEVICE == "cuda" else torch.float32
)
