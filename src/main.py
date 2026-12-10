"""Run the C-Vis evolution loop from Algorithm 1."""

import argparse
import json
import os
from pathlib import Path

import yaml

from .curriculum import CATEGORIES, DIFFICULTIES, allocate, probe
from .data import read_rows
from .inference import Inference, prompt
from .synthesis import collect
from .training import train_solver, warmstart


def evolve(model, adapter, proposer_data, cases, output, gpus, config):
    output.mkdir(parents=True)
    if proposer_data:
        adapter = warmstart(model, proposer_data, output / "warmstart", gpus, config)
    current, previous, bank, used = model, None, [], set()
    inference = config["inference"]
    course = config["curriculum"]
    split = inference["generation_gpus"]
    for index in range(1, config["rounds"] + 1):
        directory = output / f"round_{index:02d}"
        directory.mkdir()
        seed = config["seed"] + index - 1
        with Inference(gpus[split:], current, inference, seed) as solver:
            accuracy = probe(solver, cases, course["probe_attempts"], prompt("solver.md"))
            quotas = allocate(accuracy, previous, course["budget"], course["epsilon"], course["direction"])
            curriculum = {
                category: {"accuracy": accuracy[category],
                           "difficulty": {difficulty: {"accuracy": accuracy[category, difficulty],
                                                       "budget": quotas[category, difficulty]}
                                          for difficulty in DIFFICULTIES}}
                for category in CATEGORIES
            }
            (directory / "curriculum.json").write_text(json.dumps(curriculum, indent=2) + "\n", encoding="utf-8")
            with Inference(gpus[:split], model, inference, seed, adapter) as generator:
                accepted, bank = collect(generator, solver, quotas, bank, used, directory / "rendered",
                                         config["synthesis"], seed)
        used.update((case["plan"], case["question"]) for case in accepted)
        current = train_solver(current, accepted, directory, gpus, config, seed)
        previous = accuracy
        print(f"Round {index} Solver: {current}", flush=True)
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("train",), default="train")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--proposer-data", type=Path, help="Swift JSONL for the optional Proposer warm-start")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    settings = config["models"][args.backbone]
    model = settings["base"]
    root = config_path.parent
    if "base_dir" in settings:
        base_dir = root / settings["base_dir"]
        if base_dir.exists():
            if not (base_dir / "config.json").is_file():
                parser.error(f"Base model download is incomplete in {base_dir}. Rerun python scripts/download.py.")
            model = str(base_dir)
    output = root / settings["output"]
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(config["gpus"])))).split(",")

    adapter = root / settings["proposer_adapter"]
    if not args.proposer_data and not (adapter / "adapter_config.json").is_file():
        parser.error(f"Put this backbone's Proposer LoRA in {adapter} or pass --proposer-data.")
    cases = list(read_rows(root / config["probe"]))
    evolve(model, adapter, args.proposer_data.resolve() if args.proposer_data else None, cases, output, gpus, config)


if __name__ == "__main__":
    main()
