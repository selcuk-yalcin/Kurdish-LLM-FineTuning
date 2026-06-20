#!/usr/bin/env python3
"""Run LoRA fine-tuning on Kurdish data."""

import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.trainer import train
from src.utils.config import load_config


def main() -> None:
    load_dotenv()

    base_config = load_config("base")
    lora_config = load_config("lora")
    training_config = load_config("training")

    processed_dir = Path("data/processed")
    train_path = processed_dir / "train.jsonl"
    val_path = processed_dir / "val.jsonl"

    if not train_path.exists():
        print(f"Training data not found: {train_path}")
        print("Run scripts/download_data.py and scripts/preprocess.py first.")
        sys.exit(1)

    print("Starting LoRA fine-tuning...")
    save_path = train(
        base_config=base_config,
        lora_config=lora_config,
        training_config=training_config,
        train_data_path=str(train_path),
        val_data_path=str(val_path) if val_path.exists() else None,
    )
    print(f"\nTraining complete. Adapter saved to: {save_path}")


if __name__ == "__main__":
    main()
