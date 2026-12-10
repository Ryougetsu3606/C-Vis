import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import download
from src import main


class DownloadTest(TestCase):
    def test_downloads_feed_both_launchers(self):
        def fake_snapshot(repo_id, *, local_dir, **options):
            local_dir.mkdir(parents=True, exist_ok=True)
            if options.get("repo_type") == "dataset":
                (local_dir / "cases.jsonl").write_text('{"image": "images/001.png"}\n', encoding="utf-8")
            else:
                name = "config.json" if repo_id.startswith("Qwen/") else "adapter_config.json"
                (local_dir / name).write_text("{}", encoding="utf-8")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.yaml"
            shutil.copyfile(download.ROOT / "config.yaml", config)

            with (
                patch.object(download, "ROOT", root),
                patch.object(download, "snapshot_download", side_effect=fake_snapshot) as download_snapshot,
                patch.object(download, "hf_hub_download") as download_file,
                patch.object(sys, "argv", ["download"]),
            ):
                download.main()

            self.assertEqual(download_snapshot.call_count, 5)
            self.assertEqual(download_file.call_args.kwargs["local_dir"], root / "data/proposer")
            self.assertEqual(download_file.call_args.kwargs["filename"], "train.jsonl")
            for backbone in ("qwen35", "qwen3vl"):
                with (
                    patch.object(main, "evolve") as evolve,
                    patch.object(sys, "argv", ["main", "--backbone", backbone, "--config", str(config)]),
                ):
                    main.main()
                model, adapter, _, cases, *_ = evolve.call_args.args
                self.assertEqual(Path(model), root / f"checkpoints/{backbone}-base")
                self.assertEqual(adapter, root / f"checkpoints/{backbone}-proposer")
                self.assertEqual(Path(cases[0]["image"]), root / "data/probe/images/001.png")

    def test_selecting_one_backbone_downloads_only_its_checkpoints(self):
        with (
            patch.object(download, "snapshot_download") as download_snapshot,
            patch.object(download, "hf_hub_download"),
            patch.object(sys, "argv", ["download", "--backbone", "qwen3vl"]),
        ):
            download.main()

        selected = [call.args[0] for call in download_snapshot.call_args_list]
        self.assertEqual(selected, [
            "Ryougetsu/C-Vis-Probe",
            "Qwen/Qwen3-VL-8B-Instruct",
            "Ryougetsu/C-VIS-Qwen3-VL-8B-Instruct-Proposer-4cat-v7",
        ])
