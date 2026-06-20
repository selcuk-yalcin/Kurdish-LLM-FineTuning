#!/usr/bin/env python3
"""Upload fine-tuned model to Hugging Face Hub."""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload model to Hugging Face Hub")
    parser.add_argument("--repo", type=str, required=True, help="HF repo ID (user/model-name)")
    parser.add_argument("--adapter", type=str, default=None, help="Path to adapter folder")
    args = parser.parse_args()

    load_dotenv()
    base_config = load_config("base")
    adapter_path = Path(
        args.adapter or Path(base_config["project"]["output_dir"]) / "final"
    )

    if not adapter_path.exists():
        print(f"Adapter not found: {adapter_path}")
        sys.exit(1)

    api = HfApi()
    api.create_repo(args.repo, exist_ok=True, repo_type="model")
    api.upload_folder(
        folder_path=str(adapter_path),
        repo_id=args.repo,
        repo_type="model",
    )
    print(f"Uploaded to: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
