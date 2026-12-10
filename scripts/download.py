"""Download the models and datasets used by C-Vis."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    models = config["models"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=models, help="Download only this backbone and its adapter")
    args = parser.parse_args()

    probe = ROOT / config["probe"]
    snapshot_download(
        "Ryougetsu/C-Vis-Probe", repo_type="dataset",
        revision="235e74b555d1ea8ca6c2d7b45f2e6c87fdc38bca", local_dir=probe.parent,
    )
    hf_hub_download(
        "Ryougetsu/C-Vis-Proposer-SFT", filename="train.jsonl", repo_type="dataset",
        revision="6bea393f0b5106404fa6f238fbe1a9aedeefc59e", local_dir=ROOT / "data/proposer",
    )
    for backbone in ([args.backbone] if args.backbone else models):
        settings = models[backbone]
        print(f"Downloading {backbone} and its Proposer adapter", flush=True)
        snapshot_download(settings["base"], local_dir=ROOT / settings["base_dir"])
        snapshot_download(
            settings["proposer_repo"], revision=settings["proposer_revision"],
            local_dir=ROOT / settings["proposer_adapter"],
        )


if __name__ == "__main__":
    main()
