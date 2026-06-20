"""Load YAML configuration files."""

from pathlib import Path
from typing import Any

import yaml


def load_config(config_name: str, config_dir: str = "config") -> dict[str, Any]:
    """Load a YAML config file by name (without extension)."""
    path = Path(config_dir) / f"{config_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f)


def merge_configs(*configs: dict[str, Any]) -> dict[str, Any]:
    """Shallow-merge multiple config dicts (later keys override earlier)."""
    merged: dict[str, Any] = {}
    for cfg in configs:
        merged.update(cfg)
    return merged
