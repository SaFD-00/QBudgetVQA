"""Prepare the official HR-Bench4K source without altering its 800 option orders."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

LETTERS = "ABCD"
OFFICIAL_REVISION = "83b9013d6293b85dc507e87199ca52517536939c"
OFFICIAL_PARQUET_SHA256 = "6c00e2f95ce560fe5f78070b863100730b1ef09c713f8c1372cfff2a6d41bdef"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def object_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}; repair a truncated tail explicitly") from exc
    return records


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")


def load_source(path: str | Path) -> Iterable[dict]:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        source = pq.ParquetFile(path)
        for batch in source.iter_batches(batch_size=8):
            yield from batch.to_pylist()
    elif path.suffix.lower() == ".tsv":
        csv.field_size_limit(1024 * 1024 * 1024)
        with path.open(encoding="utf-8", newline="") as handle:
            yield from csv.DictReader(handle, delimiter="\t")
    else:
        raise ValueError("Source must be the official 4K .parquet or .tsv file")


def decode_image(value: Any) -> bytes:
    if isinstance(value, dict):
        value = value.get("bytes")
    if isinstance(value, bytes):
        return value
    if not isinstance(value, str):
        raise ValueError("Expected source image bytes or base64 string")
    value = value.strip()
    # Official Parquet serializes the base64 value as a JSON string.
    if value.startswith('"'):
        value = json.loads(value)
    if value.startswith("data:"):
        value = value.split(",", 1)[1]
    try:
        return base64.b64decode(value, validate=True)
    except Exception as exc:
        raise ValueError("Invalid image base64 (numeric image references must resolve first)") from exc


def save_image(raw: bytes, output: Path) -> dict:
    from PIL import Image

    byte_hash = hashlib.sha256(raw).hexdigest()
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        width, height = image.size
        image_format = image.format
        rgb = image.convert("RGB")
        pixel_hash = hashlib.sha256(f"RGB:{width}:{height}:".encode() + rgb.tobytes()).hexdigest()
    suffix = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "TIFF": "tiff"}.get(image_format, "img")
    relative = Path("images") / f"{byte_hash}.{suffix}"
    destination = output / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        destination.write_bytes(raw)
    elif file_hash(destination) != byte_hash:
        raise ValueError(f"Existing image has incorrect content: {destination}")
    return {"image_id": pixel_hash, "image_sha256": byte_hash, "image_path": relative.as_posix(),
            "width": width, "height": height, "image_format": image_format}


def validate_manifest(rows: list[dict], expected_base_count: int | None = None) -> None:
    if not rows:
        raise ValueError("Manifest is empty")
    required = {"instance_id", "base_id", "image_id", "image_path", "question", "choices", "answer", "category", "split"}
    groups = defaultdict(list)
    image_splits = defaultdict(set)
    seen = set()
    for row in rows:
        if required - row.keys():
            raise ValueError(f"Missing manifest keys: {sorted(required - row.keys())}")
        if row["instance_id"] in seen:
            raise ValueError(f"Duplicate instance_id: {row['instance_id']}")
        seen.add(row["instance_id"])
        if row["answer"] not in LETTERS or len(row["answer"]) != 1:
            raise ValueError("Manifest answers must be one of A/B/C/D")
        if len(row["choices"]) != 4 or len(set(row["choices"])) != 4:
            raise ValueError("Each instance needs four distinct choices")
        if row["category"] not in {"single", "cross"}:
            raise ValueError(f"Unknown category: {row['category']}")
        if row["split"] not in {"dev", "holdout"}:
            raise ValueError("Split must be dev or holdout")
        groups[row["base_id"]].append(row)
        image_splits[row["image_id"]].add(row["split"])
    if any(len(splits) != 1 for splits in image_splits.values()):
        raise ValueError("An image group crosses development and holdout")
    if expected_base_count is not None and len(groups) != expected_base_count:
        raise ValueError(f"Expected {expected_base_count} base questions; found {len(groups)}")
    for base_id, variants in groups.items():
        if len(variants) != 4:
            raise ValueError(f"Base {base_id} needs exactly four option orders; found {len(variants)}")
        first = variants[0]
        correct = first["choices"][LETTERS.index(first["answer"])]
        if {v["answer"] for v in variants} != set(LETTERS):
            raise ValueError(f"Base {base_id} must put the correct choice in all four positions")
        for variant in variants:
            if any(variant[key] != first[key] for key in ("image_id", "question", "category", "split")):
                raise ValueError(f"Inconsistent base metadata: {base_id}")
            if sorted(variant["choices"]) != sorted(first["choices"]):
                raise ValueError(f"Choices change across option orders: {base_id}")
            if variant["choices"][LETTERS.index(variant["answer"])] != correct:
                raise ValueError(f"Incorrect answer remapping: {base_id}")
    if expected_base_count == 200:
        counts = Counter(variants[0]["category"] for variants in groups.values())
        if counts != {"single": 100, "cross": 100}:
            raise ValueError(f"Expected 100 single and 100 cross bases; found {dict(counts)}")


def prepare_rows(source_rows: Iterable[dict], output: str | Path, *, revision: str,
                 expected_base_count: int = 200, seed: int = 42, dev_fraction: float = 0.2) -> list[dict]:
    """Preserve expanded source orders, or expand a verified one-row-per-base source."""
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between zero and one")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, image_refs, image_cache = [], {}, {}
    for position, source in enumerate(source_rows):
        source_index = str(source.get("index", position))
        image_value = source["image"]
        if isinstance(image_value, str) and image_value.strip() in image_refs:
            image = image_refs[image_value.strip()]
        else:
            raw = decode_image(image_value)
            digest = hashlib.sha256(raw).hexdigest()
            if digest not in image_cache:
                image_cache[digest] = save_image(raw, output)
            image = image_cache[digest]
        image_refs[source_index] = image
        choices = [str(source[letter]) for letter in LETTERS]
        question = str(source["question"]).strip()
        answer = str(source["answer"]).strip().upper()
        category = str(source["category"]).strip().lower()
        base_key = {"image": image["image_id"], "question": question, "choices": sorted(choices)}
        rows.append({**image, "base_id": object_hash(base_key), "question": question,
                     "choices": choices, "answer": answer, "category": category,
                     "source_index": source_index, "source_cycle": str(source.get("cycle_category", ""))})
    if len(rows) == expected_base_count:
        groups = Counter(row["base_id"] for row in rows)
        if any(count != 1 for count in groups.values()):
            raise ValueError("Unexpanded input has duplicated base questions")
        expanded = []
        for row in rows:
            if row["answer"] not in LETTERS or len(row["answer"]) != 1:
                raise ValueError("Invalid source answer")
            for shift in range(4):
                variant = dict(row)
                variant["choices"] = row["choices"][shift:] + row["choices"][:shift]
                variant["answer"] = LETTERS[(LETTERS.index(row["answer"]) - shift) % 4]
                variant["generated_rotation"] = shift
                expanded.append(variant)
        rows = expanded
    elif len(rows) != 4 * expected_base_count:
        raise ValueError(f"Expected {expected_base_count} or {4 * expected_base_count} source rows; found {len(rows)}")
    image_ids = sorted({row["image_id"] for row in rows})
    random.Random(seed).shuffle(image_ids)
    n_dev = max(1, min(len(image_ids) - 1, math.ceil(len(image_ids) * dev_fraction))) if len(image_ids) > 1 else 1
    development = set(image_ids[:n_dev])
    for row in rows:
        row["split"] = "dev" if row["image_id"] in development else "holdout"
        row["instance_id"] = object_hash({"base": row["base_id"], "choices": row["choices"]})
    rows.sort(key=lambda row: (row["base_id"], row["instance_id"]))
    validate_manifest(rows, expected_base_count)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--expected-base-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be the exact 40-character Hugging Face commit")
    if (args.output / "manifest.jsonl").exists():
        parser.error("Output manifest already exists; use a new output directory")
    source_sha = file_hash(args.source)
    if args.revision == OFFICIAL_REVISION and args.source.suffix == ".parquet" and source_sha != OFFICIAL_PARQUET_SHA256:
        raise ValueError("Source bytes do not match the pinned official 4K Parquet SHA256")
    rows = prepare_rows(load_source(args.source), args.output, revision=args.revision,
                        expected_base_count=args.expected_base_count, seed=args.seed, dev_fraction=args.dev_fraction)
    manifest_path = args.output / "manifest.jsonl"
    write_jsonl(manifest_path, rows)
    provenance = {"dataset": "DreamMr/HR-Bench", "dataset_split": "hrbench_4k", "revision": args.revision,
                  "source_file": args.source.name, "source_sha256": source_sha, "source_bytes": args.source.stat().st_size,
                  "manifest_sha256": file_hash(manifest_path), "preparation_code_sha256": file_hash(__file__),
                  "instances": len(rows), "base_questions": len({row['base_id'] for row in rows}),
                  "image_groups": len({row['image_id'] for row in rows}), "seed": args.seed,
                  "dev_fraction": args.dev_fraction, "split_counts": dict(Counter(row['split'] for row in rows)),
                  "category_counts": dict(Counter(row['category'] for row in rows))}
    (args.output / "provenance.json").write_text(canonical_json(provenance) + "\n", encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
