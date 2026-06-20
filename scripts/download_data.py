#!/usr/bin/env python3
"""Download Kurdish datasets from Hugging Face."""

import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.downloader import download_all
from src.utils.config import load_config


def main() -> None:
    load_dotenv()
    config = load_config("datasets")
    paths = download_all(config)
    print(f"\nDownloaded {len(paths)} dataset(s).")


if __name__ == "__main__":
    main()
