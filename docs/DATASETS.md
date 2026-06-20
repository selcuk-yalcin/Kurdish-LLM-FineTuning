# Kurdish Datasets — Registry (Draft)

Document every Hugging Face dataset used in this project. Verify license before enabling in `config/datasets.yaml`.

## How to Add a Dataset

1. Find dataset on [Hugging Face](https://huggingface.co/datasets?search=kurdish)
2. Verify license allows your intended use
3. Inspect schema (columns, format, quality)
4. Add entry to `config/datasets.yaml` with `enabled: true`
5. Update field mapping in `src/data/preprocessor.py` if needed
6. Record details in the table below

## Dataset Registry

| HF Dataset ID | License | Dialect | Script | Samples | Status | Notes |
|---------------|---------|---------|--------|---------|--------|-------|
| _TBD_ | — | kurmanji | latin | — | `todo` | Search HF for candidates |
| _TBD_ | — | sorani | arabic | — | `todo` | Optional secondary |

## Search Queries for Hugging Face

- `kurdish`
- `kurmanji`
- `sorani`
- `ckb` (Central Kurdish ISO code)
- `kmr` (Northern Kurdish ISO code)

## Quality Checklist

Before including a dataset, verify:

- [ ] License is compatible with project goals
- [ ] Data is actually in Kurdish (not just metadata)
- [ ] Instruction/response pairs are coherent
- [ ] No significant duplication
- [ ] Script matches target dialect (Latin vs Arabic)
- [ ] No toxic or harmful content (spot-check)

## Preprocessing Notes

Each dataset may use different column names. Map them in `normalize_sample()`:

| Dataset | User field | Assistant field | Notes |
|---------|-----------|-----------------|-------|
| Alpaca-style | `instruction` | `output` | Supported by default |
| ShareGPT | `conversations` | — | Supported by default |
| Custom | TBD | TBD | Add mapping |
