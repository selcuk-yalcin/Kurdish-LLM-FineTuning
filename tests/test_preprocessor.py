"""Tests for data preprocessing."""

import json
import tempfile
from pathlib import Path

from src.data.preprocessor import normalize_sample, preprocess_file


def test_normalize_alpaca_format():
    raw = {"instruction": "سڵاو", "output": "سڵاو! چۆنی؟"}
    result = normalize_sample(raw)
    assert result is not None
    assert len(result["conversations"]) == 2
    assert result["conversations"][0]["role"] == "user"
    assert result["conversations"][1]["role"] == "assistant"


def test_normalize_sharegpt_passthrough():
    raw = {
        "conversations": [
            {"role": "user", "content": "test"},
            {"role": "assistant", "content": "response"},
        ]
    }
    result = normalize_sample(raw)
    assert result == raw


def test_preprocess_file():
    with tempfile.TemporaryDirectory() as tmp:
        input_path = Path(tmp) / "input.jsonl"
        output_path = Path(tmp) / "output.jsonl"

        with open(input_path, "w") as f:
            f.write(json.dumps({"instruction": "hello", "output": "world"}) + "\n")

        count = preprocess_file(input_path, output_path)
        assert count == 1
        assert output_path.exists()
