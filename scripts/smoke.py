"""Exercise single-image, multi-image, and guided-crop inference on one dev row."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from PIL import Image

from src.data import read_jsonl
from src.model import QwenBackend
from src.policies import run_policy


def main():
    manifest = Path("data/hrbench/manifest.jsonl")
    row = next(row for row in read_jsonl(manifest) if row["split"] == "dev")
    events = []
    model_config = yaml.safe_load(Path("configs/baseline_global_2k.yaml").read_text())["model"]
    backend = QwenBackend(model_config, on_event=events.append)
    with Image.open(manifest.parent / row["image_path"]) as source:
        image = source.convert("RGB")
    results = []
    for name in ["baseline_global_2k", "uniform_2k", "fixed_crop_2k"]:
        config = yaml.safe_load(Path(f"configs/{name}.yaml").read_text())
        output = run_policy(image, row["question"], row["choices"], backend, config)
        assert output.answer in "ABCD" and len(output.answer) == 1
        tokens = sum(call["usage"]["visual_tokens"] for call in output.calls)
        assert tokens <= config["budget"]["instance_limit"]
        summary = {"config": name, "answer": output.answer, "metadata": output.metadata,
                   "calls": [call["usage"] for call in output.calls]}
        results.append(summary)
        print(json.dumps(summary), flush=True)
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "smoke.json")
    target.write_text(json.dumps({"instance_id": row["instance_id"], "results": results,
                                 "events": events}, indent=2) + "\n")


if __name__ == "__main__":
    main()
