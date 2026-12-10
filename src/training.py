"""Use ms-swift to warm-start the Proposer and update the Solver."""

import os
from pathlib import Path
import subprocess

from .data import write_rows
from .inference import prompt

ROOT = Path(__file__).resolve().parents[1]


def swift(script, settings, gpus, image_pixels):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpus), NPROC_PER_NODE=str(len(gpus)),
               MAX_PIXELS=str(image_pixels), IMAGE_MAX_TOKEN_NUM=str(image_pixels // (32 * 32)),
               PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))))
    env.update({f"CVIS_{name.upper()}": str(value) for name, value in settings.items()})
    subprocess.run(["bash", str(ROOT / "scripts" / script)], env=env, check=True)


def last_checkpoint(directory):
    return max(directory.glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[-1]))


def accumulation(batch_size, per_device, gpus):
    steps, remainder = divmod(batch_size, per_device * len(gpus))
    if not steps or remainder:
        raise ValueError("The global batch size must be a multiple of the batch across GPUs.")
    return steps


def warmstart(model, data, directory, gpus, config):
    cfg = config["warmstart"].copy()
    batch_size = cfg.pop("batch_size")
    swift("swift_sft.sh", dict(
        **cfg, model=model, dataset=data, output_dir=directory, seed=config["seed"],
        gradient_accumulation_steps=accumulation(batch_size, 1, gpus),
    ), gpus, config["inference"]["image_max_pixels"])
    return last_checkpoint(directory)


def train_solver(model, cases, directory, gpus, config, seed):
    cfg = config["grpo"].copy()
    dataset = directory / "train.jsonl"
    instruction = prompt("solver.md")
    write_rows(dataset, (
        {"messages": [{"role": "user", "content": f"<image>\n{case['question']}\n{instruction}"}],
         "images": [case["image"]], "solution": case["answer"]}
        for case in cases
    ))
    batch_size = cfg.pop("optimizer_batch_size")
    updates = len(cases) * cfg["num_generations"] // batch_size
    swift("swift_grpo.sh", dict(
        **cfg, model=model, dataset=dataset, output_dir=directory / "solver", seed=seed,
        reward_plugin=ROOT / "src/reward.py", max_steps=updates,
        gradient_accumulation_steps=accumulation(batch_size, cfg["per_device_train_batch_size"], gpus),
    ), gpus, config["inference"]["image_max_pixels"])
    return last_checkpoint(directory / "solver")
