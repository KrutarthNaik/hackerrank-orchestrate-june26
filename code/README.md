# Multi-Modal Evidence Review (`code/`)

Lightweight, reproducible Python pipeline for verifying damage claims across `car`, `laptop`, and `package` categories using submitted images, claim conversations, user history, and minimum evidence rules.

## Architecture

- [`main.py`](./main.py): Main CLI for dataset validation, budgeted multimodal inference (`output.csv` generation), strict output CSV verification (`--validate-output`), and clean `code.zip` packaging (`--package-zip`).
- [`evidence_review/`](./evidence_review/):
  - `schemas.py`: Strict 14-column I/O schemas, allowed enums, lowercase boolean / semicolon list parsing, input preservation checks, and `validate_predictions_csv`.
  - `images.py`: Path containment checks, image ID extraction, and Pillow validation (`JPEG`, `PNG`, `WEBP`, `AVIF`).
  - `dataset.py`: CSV loaders and lookup helpers for `claims.csv`, `sample_claims.csv`, `user_history.csv`, and `evidence_requirements.csv`.
  - `allegation.py`: Customer conversation allegation extraction and prompt-injection filtering.
  - `prompting.py`: Evidence-first prompt builder, strict JSON response parser, user-history risk-flag merging, and optional ambiguity detection.
  - `client.py`: Configurable REST client (`gemini` / `openai`) using Python stdlib + EXIF-corrected 4:4:4 JPEG preprocessing (`encode_image_for_model`).
  - `cache.py`: Persistent SHA-256 keyed SQLite inference cache (`InferenceCache`) and append-only JSONL checkpoint/resume store (`CheckpointStore`).
  - `pricing.py`: Documented token pricing defaults and USD cost estimation.
  - `engine.py`: `ClaimVerificationEngine` with request budgeting, bounded exponential backoff, immediate auth/config halt, conservative concurrency (`1`–`4`), and optional second-pass review (disabled by default).
- [`evaluation/`](./evaluation/): Strategy A (direct) vs Strategy B (evidence-first + deterministic consistency) evaluation harness (`evaluation/main.py`, `metrics.py`, `strategies.py`, `report.py`, `evaluation_report.md`).
- [`tests/`](./tests/): Unit tests (`test_foundation.py`, `test_engine.py`, `test_optimization.py`, `test_evaluation.py`, `test_finalization.py`).

## Installation

Python `3.10+` (verified on `3.13.6`) with Pillow:

```bash
pip install -r code/requirements.txt
```

## Configuration

Copy [`code/.env.example`](./.env.example) to `.env` (or export environment variables directly). Never commit `.env` or API keys.

- Required (one of): `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) for `gemini`, or `OPENAI_API_KEY` for `openai`.
- Optional: `EVIDENCE_PROVIDER` (`gemini`), `EVIDENCE_MODEL` (`gemini-2.5-flash`), `EVIDENCE_MAX_REQUESTS`, `EVIDENCE_TEMPERATURE` (`0.0`), `EVIDENCE_MAX_CONCURRENCY` (`1`–`4`), `EVIDENCE_MAX_RETRIES` (`2`), `EVIDENCE_MAX_IMAGE_SIDE` (`1280`), `EVIDENCE_JPEG_QUALITY` (`88`), `EVIDENCE_ENABLE_SECOND_PASS` (`false`), `EVIDENCE_SECOND_PASS_MAX_REQUESTS` (`0`).

## CLI Usage

Run from the repository root (`hackerrank-orchestrate-june26-main/`):

```bash
# 1. Validate datasets and image readability (no AI calls)
python code/main.py --dataset sample --validate
python code/main.py --dataset test --validate

# 2. Run unit test suite (mocked AI responses)
python -m unittest discover -s code/tests -t code -v

# 3. Evaluate Strategy A vs Strategy B on dataset/sample_claims.csv (<= 40 primary calls)
python code/evaluation/main.py

# 4. Generate predictions on dataset/claims.csv -> output.csv (uses cache & checkpoint resume)
python code/main.py --dataset test --run --max-requests 44 --output output.csv

# 5. Validate output.csv schema, alignment, and allowed values
python code/main.py --dataset test --validate-output output.csv

# 6. Build clean submission archive (excludes caches, checkpoints, .env, __pycache__)
python code/main.py --package-zip code.zip
```

## Evaluation & Strategy Comparison

`code/evaluation/main.py` compares Strategy A (direct structured prompting) against Strategy B (allegation extraction, evidence-first prompting, user-history risk preservation, and deterministic consistency checks) on `dataset/sample_claims.csv` using a shared 40-call primary budget, smoke-test SQLite cache reuse, and second-pass disabled. Full metrics, cost projections, and operational analysis are recorded in [`evaluation/evaluation_report.md`](./evaluation/evaluation_report.md).

## Limitations

- Live sample evaluation and `output.csv` generation require configured API credentials (`GEMINI_API_KEY` or `OPENAI_API_KEY`); when credentials are unavailable, the pipeline halts immediately without fabricating predictions.
- `dataset/sample_claims.csv` contains 20 labeled cases, so single-row flips shift accuracy by 5%.
- 8 files in `dataset/images/test/` carry `.jpg` filenames while encoded as AVIF; `Pillow>=11.3.0` decodes and normalizes them to in-memory JPEG before inference.
- Cost estimates rely on published list-price defaults unless overridden via `EVIDENCE_INPUT_COST_PER_1M` and `EVIDENCE_OUTPUT_COST_PER_1M`.
