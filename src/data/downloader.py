"""Download Kurdish datasets from Hugging Face."""

from pathlib import Path
from typing import Any

from datasets import load_dataset


def download_dataset(
    dataset_name: str,
    output_dir: Path,
    split: str = "train",
    config: str | None = None,
    max_samples: int | None = None,
) -> Path:
    """
    Download a dataset from Hugging Face and save as JSONL.

    Returns the path to the saved file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    kwargs: dict[str, Any] = {"path": dataset_name, "split": split}
    if config:
        kwargs["name"] = config

    ds = load_dataset(**kwargs)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    safe_name = dataset_name.replace("/", "_")
    out_path = output_dir / f"{safe_name}_{split}.jsonl"
    ds.to_json(out_path)
    return out_path


def download_all(datasets_config: dict[str, Any]) -> list[Path]:
    """Download all enabled datasets from config."""
    output_dir = Path(datasets_config["output"]["raw_dir"])
    saved: list[Path] = []

    for entry in datasets_config["datasets"]:
        if not entry.get("enabled", True):
            continue
        path = download_dataset(
            dataset_name=entry["name"],
            output_dir=output_dir,
            split=entry.get("split", "train"),
            config=entry.get("config"),
            max_samples=entry.get("max_samples"),
        )
        saved.append(path)
        print(f"Downloaded: {entry['name']} -> {path}")

    return saved
