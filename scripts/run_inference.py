#!/usr/bin/env python3
"""Run inference with the fine-tuned Kurdish model."""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Kurdish LLM inference")
    parser.add_argument("--prompt", type=str, required=True, help="User prompt in Kurdish")
    parser.add_argument("--adapter", type=str, default=None, help="Path to LoRA adapter")
    args = parser.parse_args()

    load_dotenv()
    base_config = load_config("base")
    inference_cfg = base_config.get("inference", {})

    model_name = base_config["model"]["name"]
    adapter_path = args.adapter or str(
        Path(base_config["project"]["output_dir"]) / "final"
    )

    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")

    if Path(adapter_path).exists():
        print(f"Loading adapter: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)

    inputs = tokenizer(args.prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=inference_cfg.get("max_new_tokens", 512),
        temperature=inference_cfg.get("temperature", 0.7),
        top_p=inference_cfg.get("top_p", 0.9),
        do_sample=inference_cfg.get("do_sample", True),
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"\n--- Response ---\n{response}")


if __name__ == "__main__":
    main()
