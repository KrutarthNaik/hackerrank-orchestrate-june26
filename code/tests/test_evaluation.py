"""Mocked unit tests for the evaluation and strategy comparison pipeline."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evaluation.main import main as eval_main  # noqa: E402
from evaluation.main import run_evaluation  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    compute_evaluation_metrics,
    compute_macro_f1,
    compute_multilabel_prf1,
)
from evaluation.strategies import (  # noqa: E402
    EvaluationBudgetError,
    STRATEGY_A_ID,
    STRATEGY_B_ID,
    SharedEvaluationBudget,
    build_strategy_a_prompt,
    evaluate_strategy,
)
from evidence_review.allegation import extract_claim_allegation  # noqa: E402
from evidence_review.client import EncodedImage, EngineConfig, ModelResponse, TransientAPIError  # noqa: E402
from evidence_review.dataset import (  # noqa: E402
    get_evidence_requirements,
    get_user_history,
    load_evidence_requirements,
    load_sample_claims,
    load_user_history,
)
from evidence_review.prompting import PROMPT_OUTPUT_KEYS, build_verification_prompt  # noqa: E402
from evidence_review.schemas import ClaimOutput  # noqa: E402


class StrategyAwareMockClient:
    """Mock vision client returning distinct Strategy A vs Strategy B responses."""

    def __init__(self, ground_truth: list[ClaimOutput]) -> None:
        self._gt_by_key = {(gt.user_id, gt.image_paths): gt for gt in ground_truth}
        self.calls: list[tuple[str, str]] = []

    def generate(
        self,
        prompt: str,
        images: list[EncodedImage],
        config: EngineConfig,
    ) -> ModelResponse:
        strategy = "B" if "Reasoning Rules:" in prompt else "A"
        self.calls.append((strategy, prompt))

        matched_gt = None
        for (_, _), gt in self._gt_by_key.items():
            if gt.user_claim in prompt:
                matched_gt = gt
                break
        if matched_gt is None:
            raise AssertionError("Prompt did not match any sample claim")

        row = matched_gt.to_csv_row()
        payload = {key: row[key] for key in PROMPT_OUTPUT_KEYS}
        if strategy == "A":
            # Strategy A misses user_history_risk when not explicitly guided and misclassifies
            # a multi-turn clarification case as not_enough_information.
            if "user_history_risk" in payload["risk_flags"]:
                payload["risk_flags"] = "none"
            if matched_gt.user_id == "user_006":
                payload["claim_status"] = "contradicted"
                payload["evidence_standard_met"] = "true"
        return ModelResponse(
            text=json.dumps(payload),
            input_tokens=900 if strategy == "A" else 1050,
            output_tokens=180,
            model=config.model,
        )


class FailingThenOkMockClient:
    """Mock client that raises TransientAPIError before succeeding."""

    def __init__(self, fail_times: int) -> None:
        self.fail_times = fail_times
        self.attempts = 0

    def generate(
        self,
        prompt: str,
        images: list[EncodedImage],
        config: EngineConfig,
    ) -> ModelResponse:
        self.attempts += 1
        if self.attempts <= self.fail_times:
            raise TransientAPIError("HTTP 429 rate limited")
        payload = {
            "evidence_standard_met": "true",
            "evidence_standard_met_reason": "Visible.",
            "risk_flags": "none",
            "issue_type": "dent",
            "object_part": "rear_bumper",
            "claim_status": "supported",
            "claim_status_justification": "img_1 shows dent.",
            "supporting_image_ids": "img_1",
            "valid_image": "true",
            "severity": "medium",
        }
        return ModelResponse(text=json.dumps(payload), input_tokens=100, output_tokens=40)


class TestEvaluationPipeline(unittest.TestCase):
    def test_no_expected_labels_leaked_into_prompts(self) -> None:
        sample_rows = load_sample_claims(DATASET_DIR / "sample_claims.csv")
        history = load_user_history(DATASET_DIR / "user_history.csv")
        reqs = load_evidence_requirements(DATASET_DIR / "evidence_requirements.csv")

        for gt in sample_rows:
            claim = gt.to_claim_input()
            app_reqs = get_evidence_requirements(reqs, claim.claim_object)
            user_hist = get_user_history(history, claim.user_id)
            prompt_a = build_strategy_a_prompt(claim, ["img_1"], user_hist, app_reqs)
            allegation = extract_claim_allegation(claim.user_claim, claim.claim_object)
            prompt_b = build_verification_prompt(claim, allegation, ["img_1"], [], user_hist, app_reqs)

            for prompt in (prompt_a, prompt_b):
                self.assertNotIn(gt.evidence_standard_met_reason, prompt)
                self.assertNotIn(gt.claim_status_justification, prompt)

    def test_metrics_macro_f1_multilabel_and_schema_failures(self) -> None:
        sample_rows = load_sample_claims(DATASET_DIR / "sample_claims.csv")[:3]
        preds: list[ClaimOutput | None] = [
            sample_rows[0],
            ClaimOutput.from_input(
                sample_rows[1].to_claim_input(),
                evidence_standard_met=True,
                evidence_standard_met_reason="Visible.",
                risk_flags="wrong_object;manual_review_required",
                issue_type="broken_part",
                object_part="front_bumper",
                claim_status="supported",  # mismatch vs expected not_enough_information
                claim_status_justification="Mismatch test.",
                supporting_image_ids="img_1",
                valid_image=True,
                severity="medium",
            ),
            None,  # simulate failed / schema-invalid row
        ]
        metrics = compute_evaluation_metrics(sample_rows, preds, schema_invalid_count=1)
        self.assertEqual(metrics.total_claims, 3)
        self.assertEqual(metrics.completed_claims, 2)
        self.assertEqual(metrics.failures, 1)
        self.assertEqual(metrics.schema_invalid_count, 1)
        self.assertAlmostEqual(metrics.completion_rate, 2 / 3)
        self.assertAlmostEqual(metrics.schema_validity_rate, 2 / 3)
        self.assertAlmostEqual(metrics.claim_status_accuracy, 0.5)

        macro = compute_macro_f1(["supported", "contradicted"], ["supported", "supported"])
        # supported: P=0.5, R=1.0 -> F1=2/3; contradicted: 0; not_enough_information: 0
        self.assertAlmostEqual(macro, (2 / 3) / 3)

        ml = compute_multilabel_prf1(
            [{"wrong_object", "claim_mismatch"}, set()],
            [{"wrong_object"}, {"blurry_image"}],
        )
        # TP=1, FP=1, FN=1 -> P=0.5, R=0.5, F1=0.5
        self.assertAlmostEqual(ml.precision, 0.5)
        self.assertAlmostEqual(ml.recall, 0.5)
        self.assertAlmostEqual(ml.f1, 0.5)

    def test_smoke_cache_reuse_40_call_cap_and_strategy_comparison(self) -> None:
        sample_rows = load_sample_claims(DATASET_DIR / "sample_claims.csv")
        mock_client = StrategyAwareMockClient(sample_rows)

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            cache_path = root / "eval_cache.sqlite3"
            report_path = root / "evaluation_report.md"

            exit_code, summary, budget = run_evaluation(
                dataset_dir=DATASET_DIR,
                report_path=report_path,
                cache_path=cache_path,
                smoke_size=2,
                max_primary_calls=40,
                max_total_attempts=48,
                client=mock_client,
            )
            self.assertEqual(exit_code, 0)
            self.assertEqual(budget.primary_calls_succeeded, 40)
            self.assertEqual(len(mock_client.calls), 40)
            self.assertIn("Strategy B", summary)

            report_text = report_path.read_text(encoding="utf-8")
            self.assertIn("## Execution Status: COMPLETED", report_text)
            self.assertIn("Cache Hits (Smoke Reuse) | 2 | 2", report_text)
            self.assertIn("Selected Strategy:** `Strategy B", report_text)
            self.assertIn("case_001", report_text)
            self.assertIn("case_020", report_text)

    def test_total_attempts_limit_including_retries_enforced(self) -> None:
        sample_rows = load_sample_claims(DATASET_DIR / "sample_claims.csv")[:2]
        history = load_user_history(DATASET_DIR / "user_history.csv")
        reqs = load_evidence_requirements(DATASET_DIR / "evidence_requirements.csv")
        budget = SharedEvaluationBudget(max_primary_calls=4, max_total_attempts=2)
        client = FailingThenOkMockClient(fail_times=5)

        with self.assertRaises(EvaluationBudgetError):
            evaluate_strategy(
                strategy_id=STRATEGY_B_ID,
                ground_truth=sample_rows,
                dataset_dir=DATASET_DIR,
                history_by_user=history,
                requirements=reqs,
                base_config=EngineConfig(max_requests=4, max_retries=3),
                budget=budget,
                client=client,
                sleep_fn=lambda _: None,
            )
        self.assertEqual(budget.total_attempts, 2)

    def test_blocked_evaluation_writes_honest_report_with_zero_fabricated_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = Path(tmp_dir) / "blocked_report.md"
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in {"GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"}
            }
            with patch.dict(os.environ, clean_env, clear=True):
                rc = eval_main(
                    [
                        "--dataset-dir",
                        str(DATASET_DIR),
                        "--report-path",
                        str(report_path),
                        "--no-cache",
                    ]
                )
            self.assertEqual(rc, 0)
            text = report_path.read_text(encoding="utf-8")
            self.assertIn("## Execution Status: BLOCKED", text)
            self.assertIn("0/40", text)
            self.assertIn("Not available", text)


if __name__ == "__main__":
    unittest.main()
