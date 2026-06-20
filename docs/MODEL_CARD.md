# Model Card — Kurdish LLM (Draft)

> **Status:** Not yet trained  
> **Base model:** TBD (see `config/base.yaml`)  
> **Method:** LoRA fine-tuning (PEFT)

## Model Description

A fine-tuned language model optimized for **Kurdish conversational responses**. Built via parameter-efficient fine-tuning on publicly available Kurdish datasets from Hugging Face.

## Intended Use

- Kurdish language chat and Q&A
- Kurdish content generation
- Research and education on low-resource language NLP

## Out-of-Scope Use

- Legal, medical, or safety-critical decisions
- Generating misinformation or harmful content
- Situations requiring perfect translation accuracy

## Training Data

See [DATASETS.md](./DATASETS.md) for full dataset documentation.

- **Dialect:** Kurmanji (primary)
- **Format:** Instruction-following / conversational pairs
- **Source:** Hugging Face datasets

## Training Procedure

| Setting | Value |
|---------|-------|
| Method | LoRA (PEFT) |
| Framework | Hugging Face TRL + PEFT |
| Hardware | TBD |

Full hyperparameters in `config/lora.yaml` and `config/training.yaml`.

## Evaluation

| Metric | Result |
|--------|--------|
| Kurdish response rate | TBD |
| Perplexity (val) | TBD |
| Human fluency (1–5) | TBD |

## Limitations

- Limited by quantity and quality of available Kurdish training data
- May occasionally respond in Turkish, Arabic, or English
- Dialect coverage may be uneven (Kurmanji vs Sorani)
- Not suitable for formal/legal Kurdish without further validation

## License

Depends on base model license and dataset licenses. Update before public release.

## Citation

```bibtex
@misc{kurdish-llm-finetuning,
  title={Kurdish LLM Fine-Tuning},
  year={2026},
  url={https://github.com/YOUR_USERNAME/Kurdish-LLM-FineTuning}
}
```
