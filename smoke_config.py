from dataclasses import dataclass

from config import Config


@dataclass
class SmokeConfig(Config):
    dataset_directory: str = "smoke_data"
    output_directory: str = "smoke_output"
    pretrain_document_limit: int = 64
    instruct_document_limit: int = 64
    shuffle_buffer: int = 16
    rlvr_least_rows: int = 6
    vocabulary_size: int = 2048
    target_parameters: int = 1_000_000
    epochs: float = 1.0
    batch_size: int = 2
    dataloader_workers: int = 1
    rl_steps: int = 4
    rl_prompts_per_step: int = 4
    rl_rollouts: int = 8
    rlhf_max_new_tokens: int = 64
    rlvr_max_new_tokens: int = 32
    rl_max_commands: int = 2
    rl_episode_tokens: int = 128
    rl_evaluations: int = 2
    rl_evaluation_prompts: int = 8
    rl_parallel_episodes: int = 16
    rl_least_finished: float = 0.0
    rlvr_solved_floor: float = -1.0
    imitation_steps: int = 2
    imitation_check_every: int = 1
    imitation_episodes: int = 2
