"""Inspect scout format and localization on distinct development images."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
import yaml

from src.contracts import View
from src.data import read_jsonl
from src.model import QwenBackend
from src.output_parser import parse_scout_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("runs/scout-probe.jsonl"))
    args = parser.parse_args()
    manifest = Path("data/hrbench/manifest.jsonl")
    config = yaml.safe_load(Path("configs/fixed_crop_2k.yaml").read_text())
    backend = QwenBackend(config["model"])
    seen = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        for row in read_jsonl(manifest):
            if row["split"] != "dev" or row["image_id"] in seen:
                continue
            seen.add(row["image_id"])
            with Image.open(manifest.parent / row["image_path"]) as source:
                image = source.convert("RGB")
            choices = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"]))
            prompt = Path("prompts/scout.txt").read_text().format(question=row["question"], choices=choices)
            call = backend.infer([View(image, 512, "scout_overview")], prompt, "scout", 128)
            record = {"instance_id": row["instance_id"], "question": row["question"],
                      "parse_valid": parse_scout_output(call.text) is not None, **call.to_dict()}
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(json.dumps({key: record[key] for key in ["question", "text", "parse_valid"]}), flush=True)
            if len(seen) >= args.limit:
                break


if __name__ == "__main__":
    main()
