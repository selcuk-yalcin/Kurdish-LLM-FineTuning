"""Preprocess raw Kurdish data into training format."""

import json
from pathlib import Path
from typing import Any


def normalize_sample(raw: dict[str, Any], dialect: str = "kurmanji") -> dict[str, Any] | None:
    """
    Convert a raw dataset row into ShareGPT-style format.

    Override field mappings per dataset in preprocess.py.
    Returns None if sample should be filtered out.
    """
    # TODO: Implement per-dataset field mapping
    # Expected output:
    # {
    #   "id": "...",
    #   "conversations": [{"role": "user", ...}, {"role": "assistant", ...}],
    #   "metadata": {"source": "...", "dialect": "...", "script": "..."}
    # }
    if "conversations" in raw:
        return raw

    if "instruction" in raw and "output" in raw:
        return {
            "id": raw.get("id", ""),
            "conversations": [
                {"role": "user", "content": raw["instruction"]},
                {"role": "assistant", "content": raw["output"]},
            ],
            "metadata": {"dialect": dialect},
        }

    return None


def preprocess_file(
    input_path: Path,
    output_path: Path,
    dialect: str = "kurmanji",
) -> int:
    """Process a single raw JSONL file. Returns number of valid samples."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with open(input_path) as fin, open(output_path, "w") as fout:
        for line in fin:
            raw = json.loads(line)
            sample = normalize_sample(raw, dialect=dialect)
            if sample:
                fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
                count += 1

    return count


def train_val_test_split(
    input_path: Path,
    output_dir: Path,
    train_ratio: float = 0.9,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, Path]:
    """Split processed data into train / val / test JSONL files."""
    import random

    with open(input_path) as f:
        lines = f.readlines()

    random.seed(seed)
    random.shuffle(lines)

    n = len(lines)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    splits = {
        "train": lines[:train_end],
        "val": lines[train_end:val_end],
        "test": lines[val_end:],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    for name, data in splits.items():
        path = output_dir / f"{name}.jsonl"
        with open(path, "w") as f:
            f.writelines(data)
        paths[name] = path
        print(f"  {name}: {len(data)} samples -> {path}")

    return paths
