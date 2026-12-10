"""JSONL manifests with image paths relative to each manifest."""

import json


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                case = json.loads(line)
                if "image" in case:
                    case["image"] = str((path.parent / case["image"]).resolve())
                if "images" in case:
                    case["images"] = [str((path.parent / image).resolve()) for image in case["images"]]
                yield case


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
