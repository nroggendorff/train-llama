import gc
import os
import uuid
import warnings
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.distributed.launcher.api import LaunchConfig, elastic_launch

from config import Config
from dataset import load
from trainer import Trainer

WINDOWS_MEMORY_FRACTION = 0.85


def work(config, datasets, tokenizer):
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if torch.cuda.is_available():
        torch.cuda.set_device(dist.get_node_local_rank())
        if os.path.exists("/dev/dxg"):
            torch.cuda.set_per_process_memory_fraction(WINDOWS_MEMORY_FRACTION)
    dist.init_process_group(
        backend="nccl" if torch.cuda.is_available() else "gloo",
        timeout=timedelta(seconds=7200),
    )
    if dist.get_rank() == 0:
        warnings.filterwarnings(
            "ignore", category=FutureWarning, module="torch.utils.checkpoint"
        )
        print(
            "\n".join(
                f"GPU {index}: {torch.cuda.get_device_name(index)}, "
                f"{torch.cuda.get_device_properties(index).total_memory / 1e9:.2f} GB"
                for index in range(torch.cuda.device_count())
            )
        )
    else:
        warnings.filterwarnings("ignore")
    try:
        return Trainer(config, datasets, tokenizer).run()
    finally:
        gc.collect()
        dist.destroy_process_group()


def main(config):
    datasets, tokenizer = load(config)
    return elastic_launch(
        LaunchConfig(
            min_nodes=1,
            max_nodes=1,
            nproc_per_node=max(1, torch.cuda.device_count()),
            run_id=uuid.uuid4().hex,
            rdzv_backend="c10d",
            rdzv_endpoint="localhost:0",
            max_restarts=0,
        ),
        work,
    )(config, datasets, tokenizer)[0]


if __name__ == "__main__":
    main(Config())
