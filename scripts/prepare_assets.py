"""Fetch only the pinned original checkpoint and HR-Bench 4K parquet."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
MODEL_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
DATA_ID = "DreamMr/HR-Bench"
DATA_REVISION = "83b9013d6293b85dc507e87199ca52517536939c"
DATA_SHA256 = "6c00e2f95ce560fe5f78070b863100730b1ef09c713f8c1372cfff2a6d41bdef"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("assets.lock.json"))
    args = parser.parse_args()
    dataset = hf_hub_download(DATA_ID, "hr_bench_4k.parquet", repo_type="dataset", revision=DATA_REVISION)
    digest = sha256(dataset)
    if digest != DATA_SHA256:
        raise RuntimeError(f"HR-Bench file checksum mismatch: {digest}")
    model = snapshot_download(
        MODEL_ID, revision=MODEL_REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
        max_workers=4,
    )
    lock = {
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION, "snapshot_path": model},
        "dataset": {"id": DATA_ID, "revision": DATA_REVISION, "filename": "hr_bench_4k.parquet",
                    "path": dataset, "sha256": digest},
    }
    args.output.write_text(json.dumps(lock, indent=2) + "\n")
    print(json.dumps(lock, indent=2), flush=True)


if __name__ == "__main__":
    main()
