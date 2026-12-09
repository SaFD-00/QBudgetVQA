"""Choose global-resolution routing thresholds using development observations."""

import copy
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from src.data import file_hash, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
PROBABILITIES = [0.5, 0.65, 0.75, 0.85, 0.9, 0.95]


def main():
    manifest = {row["instance_id"]: row for row in read_jsonl(ROOT / "data/hrbench/manifest.jsonl")}
    scout_path = ROOT / "runs/resolution-probes/probe_global_1k/merged.jsonl"
    scout = {row["instance_id"]: row for row in read_jsonl(scout_path)}
    if len(scout) != 160 or any(manifest[key]["split"] != "dev" for key in scout):
        raise ValueError("Adaptive calibration requires the complete development split only")
    source_config = yaml.safe_load((ROOT / "configs/baseline_global_2k.yaml").read_text())
    calibration = {"scope": "development_calibration", "count": 160,
                   "candidate_probabilities": PROBABILITIES, "min_margin": 0.0,
                   "cost_interpretation": "prospective routing costs, not measured early-stop execution",
                   "scout_predictions_sha256": file_hash(scout_path)}
    for name, reader_path, mean_limit, headroom, reader_cap in [
        ("2k", ROOT / "runs/dev/baseline_global_4k/merged.jsonl", 2048, 1850, 4096),
        ("4k", ROOT / "runs/resolution-probes/probe_global_8k/merged.jsonl", 4096, 3500, 8192),
    ]:
        reader = {row["instance_id"]: row for row in read_jsonl(reader_path)}
        if set(reader) != set(scout):
            raise ValueError("Calibration observations must share the exact development instances")
        candidates = []
        for threshold in PROBABILITIES:
            correct, tokens, escalated = 0, 0, 0
            for identifier, first in scout.items():
                logits = first["policy_calls"][0]["choice_logits"]
                maximum = max(logits.values())
                exp_values = [math.exp(logits[letter] - maximum) for letter in "ABCD"]
                probability = max(exp_values) / sum(exp_values)
                stop = probability >= threshold
                last = first if stop else reader[identifier]
                correct += last["answer"] == manifest[identifier]["answer"]
                escalated += not stop
                tokens += first["usage"]["visual_tokens"] + (0 if stop else last["usage"]["visual_tokens"])
            candidates.append({"min_probability": threshold, "min_margin": 0.0,
                               "correct": correct, "accuracy": correct / 160,
                               "prospective_mean_visual_tokens": tokens / 160,
                               "escalated": escalated})
        feasible = [candidate for candidate in candidates if candidate["prospective_mean_visual_tokens"] <= headroom]
        if not feasible:
            raise ValueError(f"No declared {name} threshold satisfies the development headroom")
        selected = min(feasible, key=lambda item: (-item["accuracy"], item["prospective_mean_visual_tokens"], item["min_probability"]))
        config = copy.deepcopy(source_config)
        config["experiment"]["name"] = f"adaptive_global_{name}"
        config["policy"] = {"name": "adaptive_global", "scout_tokens": 1024,
                            "reader_global_tokens": reader_cap,
                            "early_stop_thresholds": {"min_probability": selected["min_probability"], "min_margin": 0.0}}
        config["budget"] = {"limit": mean_limit, "instance_limit": 1024 + reader_cap}
        path = ROOT / f"configs/adaptive_global_{name}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        calibration[name] = {"mean_limit": mean_limit, "development_headroom": headroom,
                             "reader_predictions_sha256": file_hash(reader_path),
                             "candidates": candidates, "selected": selected,
                             "config": path.relative_to(ROOT).as_posix()}
    destination = ROOT / "runs/adaptive-calibration.json"
    destination.write_text(json.dumps(calibration, indent=2) + "\n")
    print(json.dumps(calibration, indent=2))


if __name__ == "__main__":
    main()
