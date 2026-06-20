"""Evaluation metrics for Kurdish model quality."""

import json
from pathlib import Path
from typing import Any


def load_eval_prompts(path: Path) -> list[dict[str, Any]]:
    """Load evaluation prompts from JSONL."""
    prompts = []
    with open(path) as f:
        for line in f:
            prompts.append(json.loads(line))
    return prompts


def kurdish_response_rate(
    predictions: list[str],
    min_kurdish_chars: int = 10,
) -> float:
    """
    Estimate Kurdish response rate using simple heuristics.

    TODO: Replace with proper language identification (e.g. fastText, langdetect).
    """
    if not predictions:
        return 0.0

    kurdish_chars = set("êîşçûöáíúýẍ")
    kurdish_count = 0

    for pred in predictions:
        if any(c in pred.lower() for c in kurdish_chars) or len(pred.strip()) >= min_kurdish_chars:
            kurdish_count += 1

    return kurdish_count / len(predictions)


def run_evaluation(
    model: Any,
    tokenizer: Any,
    eval_prompts: list[dict[str, Any]],
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    """Generate responses and compute basic metrics."""
    predictions = []

    for item in eval_prompts:
        prompt = item.get("prompt", item.get("user", ""))
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        predictions.append(response)

    return {
        "num_samples": len(predictions),
        "kurdish_response_rate": kurdish_response_rate(predictions),
        "predictions": predictions,
    }
