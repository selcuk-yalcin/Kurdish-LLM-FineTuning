#!/usr/bin/env python3
"""Preprocess raw Kurdish data into train/val/test splits."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.preprocessor import preprocess_file, train_val_test_split
from src.utils.config import load_config


def main() -> None:
    config = load_config("datasets")
    raw_dir = Path(config["output"]["raw_dir"])
    processed_dir = Path(config["output"]["processed_dir"])
    splits_cfg = config["splits"]

    raw_files = list(raw_dir.glob("*.jsonl"))
    if not raw_files:
        print(f"No raw files found in {raw_dir}. Run scripts/download_data.py first.")
        sys.exit(1)

    combined_path = processed_dir / "all.jsonl"
    total = 0

    with open(combined_path, "w") as fout:
        for raw_file in raw_files:
            temp_path = processed_dir / f"_temp_{raw_file.stem}.jsonl"
            count = preprocess_file(raw_file, temp_path)
            total += count
            with open(temp_path) as fin:
                fout.write(fin.read())
            temp_path.unlink()
            print(f"Processed {raw_file.name}: {count} samples")

    print(f"\nTotal: {total} samples")
    print("Splitting into train/val/test...")
    train_val_test_split(
        combined_path,
        processed_dir,
        train_ratio=splits_cfg["train_ratio"],
        val_ratio=splits_cfg["val_ratio"],
        seed=splits_cfg["seed"],
    )


if __name__ == "__main__":
    main()
