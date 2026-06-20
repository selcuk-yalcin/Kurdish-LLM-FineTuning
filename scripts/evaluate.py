#!/usr/bin/env python3
"""Evaluate fine-tuned Kurdish model."""

import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.metrics import load_eval_prompts, run_evaluation
from src.utils.config import load_config


def main() -> None:
    load_dotenv()

    base_config = load_config("base")
    model_name = base_config["model"]["name"]
    adapter_path = Path(base_config["project"]["output_dir"]) / "final"
    eval_path = Path("data/eval/prompts.jsonl")

    if not eval_path.exists():
        print(f"Eval prompts not found: {eval_path}")
        sys.exit(1)

    print(f"Loading base model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")

    if adapter_path.exists():
        print(f"Loading LoRA adapter: {adapter_path}")
        model = PeftModel.from_pretrained(model, str(adapter_path))

    prompts = load_eval_prompts(eval_path)
    results = run_evaluation(model, tokenizer, prompts)

    print(f"\nSamples evaluated: {results['num_samples']}")
    print(f"Kurdish response rate: {results['kurdish_response_rate']:.2%}")

    output_path = Path("logs/eval_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(
            {k: v for k, v in results.items() if k != "predictions"},
            f,
            indent=2,
        )
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
