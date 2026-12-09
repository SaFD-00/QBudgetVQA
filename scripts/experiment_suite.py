"""Run a fixed list of development configurations on independent GPU workers."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/hrbench/manifest.jsonl"))
    parser.add_argument("--run-root", type=Path, default=Path("runs/dev"))
    parser.add_argument("--gpus", nargs="+", default=["0", "1"])
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=True)
    plan = {"configs": [str(path) for path in args.configs], "split": "dev", "gpus": args.gpus}
    plan_path = args.run_root / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("An existing development suite has a different fixed plan")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    pending = list(args.configs)
    active = {}
    while pending or active:
        for gpu in args.gpus:
            if gpu in active or not pending:
                continue
            config = pending.pop(0)
            directory = args.run_root / config.stem
            directory.mkdir(parents=True, exist_ok=True)
            log = (directory / "worker.log").open("a")
            command = [sys.executable, "-m", "src.run", "--config", str(config),
                       "--manifest", str(args.manifest), "--run-dir", str(directory),
                       "--split", "dev", "--shard", "0/1", "--resume"]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": "4",
                   "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1"}
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            active[gpu] = (process, config, directory, log)
            print(json.dumps({"event": "launched", "gpu": gpu, "config": str(config), "pid": process.pid}), flush=True)
        for gpu, (process, config, directory, log) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            log.close()
            del active[gpu]
            if code != 0:
                for other, _, _, _ in active.values():
                    other.terminate()
                raise RuntimeError(f"Configuration {config} exited with {code}; inspect {directory / 'worker.log'}")
            with (directory / "evaluation.log").open("a") as evaluation_log:
                subprocess.run([sys.executable, "-m", "src.merge_results", "--run-dir", str(directory),
                                "--shards", "1"], check=True, stdout=evaluation_log, stderr=subprocess.STDOUT)
                subprocess.run([sys.executable, "-m", "src.evaluate", "--manifest", str(args.manifest),
                                "--predictions", str(directory / "merged.jsonl"), "--allow-partial",
                                "--output", str(directory / "metrics.json")], check=True,
                               stdout=evaluation_log, stderr=subprocess.STDOUT)
            metrics = json.loads((directory / "metrics.json").read_text())
            print(json.dumps({"event": "completed", "config": str(config), "accuracy": metrics["accuracy"],
                              "mean_visual_tokens": metrics["cost"]["visual_tokens"]["mean"]}), flush=True)
        if active:
            time.sleep(2)


if __name__ == "__main__":
    main()
