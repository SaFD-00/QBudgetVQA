"""Run two isolated shards, verify their provenance, and evaluate one condition."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/hrbench/manifest.jsonl"))
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--split", choices=["all", "dev", "holdout"], default="all")
    parser.add_argument("--gpus", nargs=2, default=["0", "1"])
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    workers = []
    try:
        for index, gpu in enumerate(args.gpus):
            log = (args.run_dir / f"worker-{index}.log").open("a")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": "4",
                   "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1"}
            command = [sys.executable, "-m", "src.run", "--config", str(args.config), "--manifest", str(args.manifest),
                       "--run-dir", str(args.run_dir), "--split", args.split, "--shard", f"{index}/2", "--resume"]
            workers.append((subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT), log))
        failures = [process.wait() for process, _ in workers]
        if any(failures):
            raise RuntimeError(f"GPU workers failed: {failures}. Inspect worker logs; durable costs are retained.")
    finally:
        for process, log in workers:
            if process.poll() is None:
                process.terminate()
            log.close()
    subprocess.run([sys.executable, "-m", "src.merge_results", "--run-dir", str(args.run_dir), "--shards", "2"], check=True)
    command = [sys.executable, "-m", "src.evaluate", "--manifest", str(args.manifest),
               "--predictions", str(args.run_dir / "merged.jsonl"), "--output", str(args.run_dir / "metrics.json")]
    if args.split != "all":
        command.append("--allow-partial")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
