"""Tests for config loading."""

from src.utils.config import load_config, merge_configs


def test_load_base_config():
    config = load_config("base")
    assert "model" in config
    assert "name" in config["model"]


def test_merge_configs():
    a = {"x": 1, "y": 2}
    b = {"y": 3, "z": 4}
    merged = merge_configs(a, b)
    assert merged == {"x": 1, "y": 3, "z": 4}
