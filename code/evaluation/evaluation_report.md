# Evaluation Report — Multi-Modal Evidence Review

- **Generated (UTC):** `2026-12-09T15:03:39+00:00`
- **Evaluation Dataset:** `dataset/sample_claims.csv` (`20` claims, `29` images)
- **Target Test Dataset (Not Executed):** `dataset/claims.csv` (`44` claims, `82` images)
- **Base Model Configuration:** provider=`gemini`, model=`gemini-2.5-flash`, temperature=`0.0`, max_image_side=`1280`, jpeg_quality=`88`, fix_orientation=`True`, second_pass=`False`
- **Shared Budget Guard:** primary calls `0/40` (smoke calls used: `0`), total attempts `0/48`

## Execution Status: BLOCKED

> **Live evaluation did not execute:** `Missing API credentials for provider 'gemini' (GEMINI_API_KEY not set).`
>
> No accuracy, token usage, latency, or cost metrics were fabricated. Configure `GEMINI_API_KEY` or `OPENAI_API_KEY` in environment variables (or `.env`) and re-run `python code/evaluation/main.py` to populate measured live metrics.

## Strategies Compared

- **Strategy A (`Direct Structured Multimodal Prompting`):** Single-request direct structured JSON prompt containing the raw conversation, attached images, user history summary, category requirements, and allowed schema enums (`prompt_version=eval_strategy_a_direct_v1`).
- **Strategy B (`Evidence-First Prompting + Deterministic Reasoning & Validation`):** Conversation allegation extraction + prompt-injection filtering, evidence-first reasoning prompt (`prompt_version=v1`, shared with `code/main.py`), user-history `risk_flags` preservation, and deterministic cross-field consistency normalization.

## Quality & Operational Metrics

Not available — live model inference did not run (`0` primary calls executed).

## Operational Analysis & Full Test-Set Projection

- **Pricing Assumption:** `gemini/gemini-2.5-flash` at `$0.30` / 1M input tokens and `$2.50` / 1M output tokens (`documented_default`).
- **Full Test-Set Scope (`dataset/claims.csv`):** `44` claims, `82` images -> `44` primary model calls (single request per claim with all images attached; `0` calls for any row lacking readable images).
- **Estimated Test-Set Token & Cost Projection:** `Placeholder assumption (1,500 input / 250 output tokens/call; live measurement blocked)` -> ~`66,000` input tokens, ~`11,000` output tokens, estimated cost ~`$0.0473` USD.
- **RPM / TPM & Reliability Controls:**
  - One multimodal request per claim avoids `N_images × N_fields` call amplification (~`1.86` images/claim on test set in one batch call).
  - Images are EXIF-oriented, proportionally capped at `1280px` max side, and 4:4:4 JPEG-encoded in memory (including AVIF-to-JPEG normalization for the 8 AVIF-encoded test images).
  - Conservative worker concurrency (`1`–`4`, default `1`), bounded exponential backoff (`initial=1.0s`, `max=16.0s`, honoring `Retry-After`), SQLite content-hash caching, and JSONL checkpoint/resume prevent duplicate calls under RPM/TPM limits or partial interruptions.

## Limitations

- `dataset/sample_claims.csv` contains 20 labeled cases, so small absolute differences (1–2 rows) represent 5–10% accuracy shifts.
- Token cost estimates use published list-price assumptions unless overridden via `EVIDENCE_INPUT_COST_PER_1M` / `EVIDENCE_OUTPUT_COST_PER_1M`.
- Optional second-pass ambiguity review is disabled during initial strategy comparison to preserve strict 1-call/claim cost parity.

## Final Strategy Selection

- **Selected Strategy:** `Strategy B — Evidence-First Prompting + Deterministic Reasoning & Validation (Provisional)`
- **Provisional:** `yes`
- **Rationale:** Live sample evaluation is blocked due to missing API credentials or quota, so no empirical winner could be measured yet. Strategy B remains the provisional default because it adds conversation allegation extraction, prompt-injection stripping, user-history risk-flag preservation, and deterministic schema consistency checks at negligible token overhead.

## Test Dataset Processing Status (`dataset/claims.csv`)

- **Output File:** `output.csv`
- **Completed & Validated Predictions:** `0/44`
- **Validation Status:** not generated (0/44 completed; blocked pending live API credentials and completed sample evaluation)
