"""LoRA fine-tuning with PEFT and TRL."""

from pathlib import Path
from typing import Any

from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def load_model_and_tokenizer(
    base_config: dict[str, Any],
    lora_config: dict[str, Any],
) -> tuple[Any, Any]:
    """Load base model, apply LoRA, and return (model, tokenizer)."""
    model_cfg = base_config["model"]
    quant_cfg = base_config.get("quantization", {})

    bnb_config = None
    if quant_cfg.get("load_in_4bit"):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=quant_cfg.get("bnb_4bit_compute_dtype", "bfloat16"),
            bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["name"],
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        quantization_config=bnb_config,
        trust_remote_code=model_cfg.get("trust_remote_code", False),
        device_map="auto",
    )

    if quant_cfg.get("load_in_4bit") or quant_cfg.get("load_in_8bit"):
        model = prepare_model_for_kbit_training(model)

    lora_cfg = lora_config["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
        target_modules=lora_cfg["target_modules"],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    return model, tokenizer


def format_conversation(sample: dict[str, Any]) -> str:
    """Format a ShareGPT-style sample into a training string."""
    parts = []
    for turn in sample["conversations"]:
        role = turn["role"]
        content = turn["content"]
        parts.append(f"<|{role}|>\n{content}")
    return "\n".join(parts)


def train(
    base_config: dict[str, Any],
    lora_config: dict[str, Any],
    training_config: dict[str, Any],
    train_data_path: str,
    val_data_path: str | None = None,
) -> Path:
    """Run LoRA SFT training. Returns path to saved adapter."""
    model, tokenizer = load_model_and_tokenizer(base_config, lora_config)

    train_ds = load_dataset("json", data_files=train_data_path, split="train")
    eval_ds = None
    if val_data_path:
        eval_ds = load_dataset("json", data_files=val_data_path, split="train")

    train_cfg = training_config["training"]
    output_dir = base_config["project"]["output_dir"]

    sft_config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg.get("per_device_eval_batch_size", 4),
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        weight_decay=train_cfg.get("weight_decay", 0.01),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.03),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        max_seq_length=train_cfg["max_seq_length"],
        logging_steps=train_cfg.get("logging_steps", 10),
        eval_steps=train_cfg.get("eval_steps", 100) if eval_ds else None,
        save_steps=train_cfg.get("save_steps", 500),
        save_total_limit=train_cfg.get("save_total_limit", 3),
        bf16=train_cfg.get("bf16", True),
        fp16=train_cfg.get("fp16", False),
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
        optim=train_cfg.get("optim", "adamw_torch"),
        report_to=train_cfg.get("report_to", "none"),
        evaluation_strategy="steps" if eval_ds else "no",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        formatting_func=format_conversation,
    )

    trainer.train()
    save_path = Path(output_dir) / "final"
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))

    return save_path
