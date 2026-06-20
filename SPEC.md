# Kurdish LLM Fine-Tuning — Specification

> **Status:** Draft  
> **Goal:** Build a Kurdish-only conversational language model via LoRA fine-tuning  
> **Data source:** Hugging Face datasets  
> **Approach:** Parameter-efficient fine-tuning (LoRA) on a multilingual base model

---

## 1. Problem Statement

Low-resource languages like Kurdish (Kurmanji, Sorani, and related dialects) are underrepresented in mainstream LLMs. This project aims to produce a model that **responds primarily in Kurdish** with acceptable fluency, cultural relevance, and instruction-following behavior.

### Success Criteria

| Metric | Target (v1) |
|--------|-------------|
| Kurdish response rate | ≥ 95% on Kurdish prompts |
| Perplexity (held-out) | Lower than base model on Kurdish eval set |
| Human eval (fluency) | ≥ 3.5 / 5 on sample review |
| Inference latency | ≤ 2× base model (LoRA merged or PEFT) |

### Out of Scope (v1)

- Speech / TTS / ASR
- Full pre-training from scratch
- Production deployment infrastructure
- Multi-modal capabilities

---

## 2. Architecture Overview

```
Hugging Face Datasets
        │
        ▼
  data/raw/  ──►  preprocess  ──►  data/processed/
                                        │
                                        ▼
                              LoRA Fine-Tuning (PEFT)
                                        │
                    ┌───────────────────┼───────────────────┐
                    ▼                   ▼                   ▼
              checkpoints/         evaluation/           export/
```

### Base Model Candidates

Evaluate and pick one before training:

| Model | Params | Pros | Cons |
|-------|--------|------|------|
| `meta-llama/Llama-3.2-1B-Instruct` | 1B | Small, fast iteration | Limited Kurdish in pretrain |
| `Qwen/Qwen2.5-0.5B-Instruct` | 0.5B | Very fast experiments | Smaller capacity |
| `google/gemma-2-2b-it` | 2B | Good instruction tuning | GPU memory |
| `mistralai/Mistral-7B-Instruct-v0.3` | 7B | Strong quality | Needs more VRAM |

**Decision:** _TBD — document choice in `config/base.yaml`_

### Kurdish Dialect Focus

- **Primary:** Kurmanji (Northern Kurdish, Latin script)
- **Secondary (optional):** Sorani (Central Kurdish, Arabic script)
- Document script normalization strategy in preprocessing spec

---

## 3. Roadmap

### Phase 0 — Project Setup `Week 1`
- [x] Initialize repository structure
- [ ] Set up Python environment (`requirements.txt`)
- [ ] Configure Hugging Face token (`HF_TOKEN`)
- [ ] Select base model and document rationale
- [ ] Define hardware requirements (local GPU vs cloud)

### Phase 1 — Data Pipeline `Week 1–2`
- [ ] Research and list Kurdish datasets on Hugging Face
- [ ] Implement `scripts/download_hf_data.py`
- [ ] Implement `src/data/preprocessor.py`
- [ ] Define chat / instruction format (Alpaca, ShareGPT, or ChatML)
- [ ] Create train / validation / test splits
- [ ] Run data quality report (length, language, duplicates)

**Candidate HF datasets to evaluate:**
- Search: `kurdish`, `kurmanji`, `sorani`, `ckb`, `kmr`
- Community datasets (verify license before use)
- Translate-augmented data (use cautiously — quality risk)

### Phase 2 — Training `Week 2–3`
- [ ] Configure LoRA hyperparameters in `config/lora.yaml`
- [ ] Implement `src/training/trainer.py` (TRL + PEFT)
- [ ] Add W&B or TensorBoard logging
- [ ] Run smoke test (100 steps)
- [ ] Run full training run
- [ ] Save best checkpoint by eval loss

### Phase 3 — Evaluation `Week 3–4`
- [ ] Build Kurdish eval prompt set (`data/eval/prompts.jsonl`)
- [ ] Implement automatic metrics (perplexity, language ID)
- [ ] Implement `scripts/run_inference.py`
- [ ] Manual review rubric (fluency, relevance, script correctness)
- [ ] Compare base vs fine-tuned side-by-side

### Phase 4 — Export & Release `Week 4+`
- [ ] Merge LoRA weights into base model (optional)
- [ ] Export to Hugging Face Hub (`scripts/upload_model.py`)
- [ ] Write model card (`docs/MODEL_CARD.md`)
- [ ] Document inference examples in README

---

## 4. Technical Specifications

### 4.1 Data Format

Processed samples use ShareGPT-style JSONL:

```json
{
  "id": "sample-001",
  "conversations": [
    {"role": "user", "content": "سڵاو، چۆنی؟"},
    {"role": "assistant", "content": "سڵاو! من باشم، سوپاس. تۆ چۆنی؟"}
  ],
  "metadata": {
    "source": "hf:dataset-name",
    "dialect": "kurmanji",
    "script": "latin"
  }
}
```

### 4.2 LoRA Configuration (defaults — tune in experiments)

| Parameter | Value |
|-----------|-------|
| `r` | 16 |
| `lora_alpha` | 32 |
| `lora_dropout` | 0.05 |
| `target_modules` | `q_proj, k_proj, v_proj, o_proj` |
| `bias` | `none` |
| `task_type` | `CAUSAL_LM` |

### 4.3 Training Configuration (defaults)

| Parameter | Value |
|-----------|-------|
| `learning_rate` | 2e-4 |
| `batch_size` | 4 (gradient accumulation × 4) |
| `max_seq_length` | 2048 |
| `epochs` | 3 |
| `warmup_ratio` | 0.03 |
| `lr_scheduler` | cosine |
| `fp16` / `bf16` | bf16 if supported |
| `optimizer` | adamw_torch |

### 4.4 Hardware Requirements

| Setup | Min VRAM | Notes |
|-------|----------|-------|
| 1B model + LoRA | 8 GB | Colab T4 viable |
| 7B model + LoRA (4-bit QLoRA) | 16 GB | Recommended for quality |
| 7B model + LoRA (fp16) | 24+ GB | A100 / RTX 4090 |

---

## 5. Directory Structure

```
Kurdish-LLM-FineTuning/
├── SPEC.md                 # This file — spec-driven plan
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
│
├── config/
│   ├── base.yaml           # Base model & project settings
│   ├── lora.yaml           # LoRA hyperparameters
│   ├── training.yaml       # Training hyperparameters
│   └── datasets.yaml       # HF dataset registry
│
├── data/
│   ├── raw/                # Downloaded HF data (gitignored)
│   ├── processed/          # Cleaned & formatted data (gitignored)
│   └── eval/               # Evaluation prompts
│
├── src/
│   ├── data/               # Download & preprocessing
│   ├── training/           # LoRA training loop
│   ├── evaluation/         # Metrics & benchmarks
│   └── utils/              # Shared helpers
│
├── scripts/
│   ├── download_data.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── run_inference.py
│   └── upload_model.py
│
├── notebooks/              # Exploratory analysis
├── checkpoints/            # Saved LoRA adapters (gitignored)
├── logs/                   # Training logs (gitignored)
├── tests/
└── docs/
    ├── MODEL_CARD.md
    └── DATASETS.md
```

---

## 6. Task Backlog

### P0 — Must Have
| ID | Task | Owner | Status |
|----|------|-------|--------|
| T-001 | Select base model | — | `todo` |
| T-002 | Curate HF dataset list with licenses | — | `todo` |
| T-003 | Implement data download script | — | `todo` |
| T-004 | Implement preprocessing pipeline | — | `todo` |
| T-005 | Implement LoRA training script | — | `todo` |
| T-006 | Kurdish eval prompt set (50+ samples) | — | `todo` |

### P1 — Should Have
| ID | Task | Owner | Status |
|----|------|-------|--------|
| T-007 | W&B experiment tracking | — | `todo` |
| T-008 | Language detection filter in preprocessing | — | `todo` |
| T-009 | QLoRA 4-bit support for 7B models | — | `todo` |
| T-010 | Side-by-side inference comparison script | — | `todo` |

### P2 — Nice to Have
| ID | Task | Owner | Status |
|----|------|-------|--------|
| T-011 | DPO / preference tuning on Kurdish pairs | — | `todo` |
| T-012 | Gradio demo UI | — | `todo` |
| T-013 | Sorani dialect support | — | `todo` |
| T-014 | vLLM deployment guide | — | `todo` |

---

## 7. Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Scarce high-quality Kurdish data | High | Combine multiple HF sources; manual curation |
| Model replies in Turkish/Arabic | High | Kurdish system prompt; language-ID filter; more Kurdish SFT data |
| License issues on datasets | Medium | Audit licenses before download; document in `docs/DATASETS.md` |
| Catastrophic forgetting (English) | Low | Acceptable for v1 Kurdish-only goal |
| GPU cost | Medium | Start with 1B model; use QLoRA; cloud spot instances |

---

## 8. Open Questions

1. **Dialect priority:** Kurmanji only, or Kurmanji + Sorani from day one?
2. **Script:** Latin (Kurmanji) vs Arabic (Sorani) — separate models or unified?
3. **Use case:** General chat, Q&A, or domain-specific (e.g. education)?
4. **Base model license:** Confirm commercial use requirements before release.
5. **Evaluation:** Native speaker review — who and how many reviewers?

---

## 9. References

- [PEFT — LoRA](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora)
- [TRL — SFT Trainer](https://huggingface.co/docs/trl/main/en/sft_trainer)
- [Hugging Face Datasets](https://huggingface.co/datasets?search=kurdish)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)

---

*Last updated: 2026-06-20*
