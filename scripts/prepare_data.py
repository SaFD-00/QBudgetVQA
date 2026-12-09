"""Prepare the pinned dataset using the paths recorded by prepare_assets.py."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import file_hash, read_jsonl, validate_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-lock", type=Path, default=Path("assets.lock.json"))
    parser.add_argument("--output", type=Path, default=Path("data/hrbench"))
    args = parser.parse_args()
    dataset = json.loads(args.asset_lock.read_text())["dataset"]
    manifest = args.output / "manifest.jsonl"
    if manifest.exists():
        provenance = json.loads((args.output / "provenance.json").read_text())
        if (provenance["revision"] != dataset["revision"] or provenance["source_sha256"] != dataset["sha256"]
                or provenance["manifest_sha256"] != file_hash(manifest)):
            raise ValueError("Existing dataset provenance differs from the pinned asset lock")
        validate_manifest(read_jsonl(manifest), expected_base_count=200)
        print(manifest)
        return
    subprocess.run([sys.executable, "-m", "src.data", "--source", dataset["path"],
                    "--revision", dataset["revision"], "--output", str(args.output)], check=True)


if __name__ == "__main__":
    main()
