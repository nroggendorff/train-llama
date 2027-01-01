import json
import math
import os

from smoke_config import SmokeConfig
from train import main
from trainer import curriculum

if __name__ == "__main__":
    config = SmokeConfig()
    main(config)
    log = json.load(open(config.log_path))
    assert {stage.name for stage in curriculum(config)} <= {
        record["stage"] for record in log["records"]
    }
    assert all(
        math.isfinite(value)
        for record in log["records"]
        for value in record.values()
        if isinstance(value, float)
    )
    assert all(
        os.path.isfile(f"{config.stage_directory(stage.name)}/model.safetensors")
        for stage in curriculum(config)
    )
    assert any(
        record["stage"] in ("pretrain", "instruct") and "loss" in record
        for record in log["records"]
    )
    assert any(
        record["stage"] == "rlhf" and record.get("kl", 0) > 0
        for record in log["records"]
    )
    print("smoke test passed")
