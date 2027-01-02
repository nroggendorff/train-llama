import gc
import json
import os
from dataclasses import asdict, dataclass

import torch
import torch.distributed as dist

from dataset import configure_chat
from model import prepare
from rlhf import RLHFTrainer
from rlvr import RLVRTrainer
from supervised import InstructTrainer, SupervisedTrainer


@dataclass
class Stage:
    name: str
    trainer: type
    learning_rate: float
    warmup_steps: int
    weight_decay: float
    gradient_accumulation_steps: int


def curriculum(config):
    stages = {
        "pretrain": Stage(
            "pretrain",
            SupervisedTrainer,
            config.learning_rate,
            config.warmup_steps,
            config.weight_decay,
            config.gradient_accumulation_steps,
        ),
        "instruct": Stage(
            "instruct",
            InstructTrainer,
            config.instruct_learning_rate,
            config.warmup_steps,
            config.weight_decay,
            config.gradient_accumulation_steps,
        ),
        "rlhf": Stage(
            "rlhf",
            RLHFTrainer,
            config.rl_learning_rate,
            config.rl_warmup_steps,
            config.rl_weight_decay,
            1,
        ),
        "rlvr": Stage(
            "rlvr",
            RLVRTrainer,
            config.rl_learning_rate,
            config.rl_warmup_steps,
            config.rl_weight_decay,
            1,
        ),
    }
    return [stages[name] for name in config.stage_names]


class Trainer:
    def __init__(self, config, datasets, tokenizer):
        self.config = config
        self.datasets = datasets
        self.tokenizer = tokenizer
        self.records = []

    def run_stage(self, stage, source):
        if stage.name == "instruct":
            configure_chat(self.config, self.tokenizer)
        trainer = stage.trainer(
            self.config,
            stage,
            prepare(self.config, stage.name, source, self.tokenizer),
            self.tokenizer,
            self.datasets[stage.name],
        )
        result = trainer.train()
        self.records += trainer.records + [
            dict(
                stage=stage.name,
                training_loss=result.training_loss,
                accepted=result.accepted,
            )
        ]
        if dist.get_rank() == 0:
            trainer.model_engine.module.save_pretrained(
                self.config.stage_directory(stage.name)
            )
            self.tokenizer.save_pretrained(self.config.stage_directory(stage.name))
            self.save()
        dist.barrier()

    def save(self):
        os.makedirs(self.config.output_directory, exist_ok=True)
        json.dump(
            dict(config=asdict(self.config), records=self.records),
            open(self.config.log_path, "w"),
            indent=1,
        )

    def run(self):
        source = self.config.start_model_id
        for stage in curriculum(self.config):
            self.run_stage(stage, source)
            source = self.config.stage_directory(stage.name)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return self.records
