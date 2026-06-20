# Kurdish LLM Fine-Tuning

Fine-tune a language model with **LoRA** to build a **Kurdish-speaking** conversational AI. Data is sourced from [Hugging Face](https://huggingface.co/datasets) datasets.

## Quick Start

```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env and set HF_TOKEN

# 4. Download data
python scripts/download_data.py

# 5. Preprocess
python scripts/preprocess.py

# 6. Train
python scripts/train.py

# 7. Evaluate
python scripts/evaluate.py

# 8. Run inference
python scripts/run_inference.py --prompt "سڵاو، چۆنی؟"
```

## Project Structure

See [SPEC.md](./SPEC.md) for the full specification, roadmap, and task backlog.

```
config/       → YAML configuration files
data/         → Raw, processed, and evaluation data
src/          → Core Python modules
scripts/      → CLI entry points
notebooks/    → Exploratory notebooks
checkpoints/  → Saved LoRA adapters
docs/         → Model card and dataset documentation
```

## Requirements

- Python 3.10+
- CUDA-capable GPU (8 GB+ VRAM for 1B models, 16 GB+ for 7B QLoRA)
- Hugging Face account and API token

## License

TBD — depends on base model and dataset licenses.
