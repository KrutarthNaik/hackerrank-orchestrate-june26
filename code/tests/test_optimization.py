"""Targeted tests for caching, checkpoint/resume, retries, pricing, and second-pass review."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
from email.message import Message
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evidence_review.cache import CheckpointStore, InferenceCache  # noqa: E402
from evidence_review.client import (  # noqa: E402
    AuthenticationAPIError,
    EncodedImage,
    EngineConfig,
    HttpVisionClient,
    ModelResponse,
    NonRetryableAPIError,
    TransientAPIError,
    encode_image_for_model,
)
from evidence_review.dataset import load_evidence_requirements, load_user_history  # noqa: E402
from evidence_review.engine import ClaimVerificationEngine  # noqa: E402
from evidence_review.pricing import estimate_cost_usd  # noqa: E402
from evidence_review.schemas import ClaimInput, EvidenceRequirement, UserHistory  # noqa: E402


def _payload(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "evidence_standard_met": "true",
        "evidence_standard_met_reason": "The claimed car door dent is clearly visible.",
        "risk_flags": "none",
        "issue_type": "dent",
        "object_part": "door",
        "claim_status": "supported",
        "claim_status_justification": "img_1 shows a visible dent on the door.",
        "supporting_image_ids": "img_1",
        "valid_image": "true",
        "severity": "medium",
    }
    base.update(overrides)
    return base


class SequencedMockClient:
    """Mock client returning scripted ModelResponses or raising scripted exceptions."""

    def __init__(self, events: list[ModelResponse | Exception]) -> None:
        self._events = list(events)
        self.calls = 0

    def generate(
        self,
        prompt: str,
        images: list[EncodedImage],
        config: EngineConfig,
    ) -> ModelResponse:
        idx = self.calls
        self.calls += 1
        event = self._events[idx] if idx < len(self._events) else self._events[-1]
        if isinstance(event, Exception):
            raise event
        return event


class TestInferenceCachingAndInvalidation(unittest.TestCase):
    def _setup_case(self, root: Path) -> tuple[Path, ClaimInput, list[EvidenceRequirement], UserHistory]:
        dataset_dir = root / "dataset"
        case_dir = dataset_dir / "images" / "test" / "case_c"
        case_dir.mkdir(parents=True)
        Image.new("RGB", (80, 60), color=(20, 40, 60)).save(case_dir / "img_1.jpg", format="JPEG")
        claim = ClaimInput(
            user_id="user_001",
            image_paths="images/test/case_c/img_1.jpg",
            user_claim="Customer: Door has a dent.",
            claim_object="car",
        )
        reqs = load_evidence_requirements(DATASET_DIR / "evidence_requirements.csv")
        history = load_user_history(DATASET_DIR / "user_history.csv")["user_001"]
        return dataset_dir, claim, reqs, history

    def test_sqlite_cache_hit_across_engines_and_no_secret_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_dir, claim, reqs, history = self._setup_case(root)
            db_path = root / "cache.sqlite3"
            secret = "super-secret-api-key-12345"

            client_1 = SequencedMockClient(
                [ModelResponse(text=json.dumps(_payload()), input_tokens=100, output_tokens=50)]
            )
            cfg_1 = EngineConfig(provider="gemini", model="gemini-2.5-flash", api_key=secret, max_requests=2)
            with InferenceCache(db_path) as cache:
                eng_1 = ClaimVerificationEngine(cfg_1, client=client_1, cache=cache)
                out_1 = eng_1.verify_claim(claim, dataset_dir, history, reqs)
                self.assertEqual(eng_1.stats.requests_used, 1)
                self.assertEqual(eng_1.stats.cache_hits, 0)

            # Second engine with different api_key/timeout reuses cached result without any API call.
            client_2 = SequencedMockClient(
                [RuntimeError("Should not call model on cache hit")]
            )
            cfg_2 = EngineConfig(
                provider="gemini",
                model="gemini-2.5-flash",
                api_key="other-secret",
                timeout_seconds=15.0,
                max_requests=0,
            )
            with InferenceCache(db_path) as cache:
                eng_2 = ClaimVerificationEngine(cfg_2, client=client_2, cache=cache)
                out_2 = eng_2.verify_claim(claim, dataset_dir, history, reqs)
                self.assertEqual(eng_2.stats.requests_used, 0)
                self.assertEqual(eng_2.stats.cache_hits, 1)
                self.assertEqual(out_1, out_2)

            self.assertNotIn(secret.encode("utf-8"), db_path.read_bytes())

    def test_cache_invalidation_on_inputs_rules_history_config_and_prompt_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_dir, claim, reqs, history = self._setup_case(root)
            db_path = root / "cache.sqlite3"
            ok_resp = ModelResponse(text=json.dumps(_payload()), input_tokens=50, output_tokens=20)
            client = SequencedMockClient([ok_resp] * 10)
            base_cfg = EngineConfig(provider="gemini", model="gemini-2.5-flash", max_requests=10)

            with InferenceCache(db_path) as cache:
                eng = ClaimVerificationEngine(base_cfg, client=client, cache=cache)
                eng.verify_claim(claim, dataset_dir, history, reqs)
                self.assertEqual(client.calls, 1)

                # 1. Changing prompt_version invalidates cache.
                ClaimVerificationEngine(
                    EngineConfig(provider="gemini", model="gemini-2.5-flash", prompt_version="v2", max_requests=10),
                    client=client,
                    cache=cache,
                ).verify_claim(claim, dataset_dir, history, reqs)
                self.assertEqual(client.calls, 2)

                # 2. Changing model or max_image_side invalidates cache.
                ClaimVerificationEngine(
                    EngineConfig(provider="gemini", model="gemini-2.0-flash", max_requests=10),
                    client=client,
                    cache=cache,
                ).verify_claim(claim, dataset_dir, history, reqs)
                self.assertEqual(client.calls, 3)

                ClaimVerificationEngine(
                    EngineConfig(provider="gemini", model="gemini-2.5-flash", max_image_side=640, max_requests=10),
                    client=client,
                    cache=cache,
                ).verify_claim(claim, dataset_dir, history, reqs)
                self.assertEqual(client.calls, 4)

                # 3. Changing claim text invalidates cache.
                changed_claim = ClaimInput(
                    user_id=claim.user_id,
                    image_paths=claim.image_paths,
                    user_claim="Customer: Door has a deep scratch.",
                    claim_object=claim.claim_object,
                )
                eng.verify_claim(changed_claim, dataset_dir, history, reqs)
                self.assertEqual(client.calls, 5)

                # 4. Changing user history invalidates cache.
                changed_history = UserHistory(
                    user_id=history.user_id,
                    past_claim_count=history.past_claim_count + 1,
                    accept_claim=history.accept_claim,
                    manual_review_claim=history.manual_review_claim,
                    rejected_claim=history.rejected_claim,
                    last_90_days_claim_count=history.last_90_days_claim_count,
                    history_flags=("user_history_risk",),
                    history_summary="Updated risk summary",
                )
                eng.verify_claim(claim, dataset_dir, changed_history, reqs)
                self.assertEqual(client.calls, 6)

                # 5. Changing evidence rules invalidates cache.
                changed_reqs = [
                    EvidenceRequirement(
                        requirement_id="REQ_CUSTOM",
                        claim_object="car",
                        applies_to="dent",
                        minimum_image_evidence="Updated minimum evidence rule",
                    )
                ]
                eng.verify_claim(claim, dataset_dir, history, changed_reqs)
                self.assertEqual(client.calls, 7)

                # 6. Changing image bytes invalidates cache.
                img_file = dataset_dir / "images" / "test" / "case_c" / "img_1.jpg"
                Image.new("RGB", (80, 60), color=(200, 10, 10)).save(img_file, format="JPEG")
                eng.verify_claim(claim, dataset_dir, history, reqs)
                self.assertEqual(client.calls, 8)


class TestCheckpointsRetriesAndAuthStop(unittest.TestCase):
    def test_checkpoint_resume_after_mid_batch_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_dir = root / "dataset"
            img_dir = dataset_dir / "images" / "test"
            img_dir.mkdir(parents=True)
            for idx in range(3):
                Image.new("RGB", (40, 40), color=(idx * 40, 10, 10)).save(
                    img_dir / f"img_{idx}.jpg",
                    format="JPEG",
                )

            claims = [
                ClaimInput(
                    user_id="user_001",
                    image_paths=f"images/test/img_{idx}.jpg",
                    user_claim=f"Customer: Claim {idx} door dent.",
                    claim_object="car",
                )
                for idx in range(3)
            ]
            history = load_user_history(DATASET_DIR / "user_history.csv")
            reqs = load_evidence_requirements(DATASET_DIR / "evidence_requirements.csv")
            ckpt = CheckpointStore(root / "run.ckpt.jsonl")

            # First run succeeds on claims 0 and 1, then fails permanently after retries on claim 2.
            ok_0 = ModelResponse(text=json.dumps(_payload(supporting_image_ids="img_0")), input_tokens=10, output_tokens=5)
            ok_1 = ModelResponse(text=json.dumps(_payload(supporting_image_ids="img_1")), input_tokens=10, output_tokens=5)
            err = TransientAPIError("HTTP 503 overloaded")
            client_1 = SequencedMockClient([ok_0, ok_1, err, err])
            eng_1 = ClaimVerificationEngine(
                EngineConfig(max_requests=3, max_retries=1, initial_backoff_seconds=0.5),
                client=client_1,
                sleep_fn=lambda _: None,
            )
            with self.assertRaises(TransientAPIError):
                eng_1.verify_claims(claims, dataset_dir, history, reqs, checkpoint=ckpt)

            # Second run resumes from checkpoint: only claim 2 runs!
            ok_2 = ModelResponse(text=json.dumps(_payload(supporting_image_ids="img_2")), input_tokens=10, output_tokens=5)
            client_2 = SequencedMockClient([ok_2])
            eng_2 = ClaimVerificationEngine(
                EngineConfig(max_requests=1, max_retries=0),
                client=client_2,
            )
            outputs = eng_2.verify_claims(claims, dataset_dir, history, reqs, checkpoint=ckpt)
            self.assertEqual(len(outputs), 3)
            self.assertEqual(eng_2.stats.checkpoint_hits, 2)
            self.assertEqual(eng_2.stats.requests_used, 1)
            self.assertEqual(client_2.calls, 1)
            self.assertEqual([out.supporting_image_ids for out in outputs], [("img_0",), ("img_1",), ("img_2",)])

    def test_bounded_exponential_backoff_and_immediate_auth_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_dir = root / "dataset"
            img_dir = dataset_dir / "images" / "test"
            img_dir.mkdir(parents=True)
            Image.new("RGB", (32, 32), color=(0, 0, 0)).save(img_dir / "img_1.jpg", format="JPEG")
            claim = ClaimInput(
                user_id="user_001",
                image_paths="images/test/img_1.jpg",
                user_claim="Customer: Door dent.",
                claim_object="car",
            )
            reqs = load_evidence_requirements(DATASET_DIR / "evidence_requirements.csv")
            history = load_user_history(DATASET_DIR / "user_history.csv")["user_001"]

            # Bounded exponential backoff: 2 retries -> delays [1.0, 2.0], then succeeds on 3rd attempt.
            sleeps: list[float] = []
            client_retry = SequencedMockClient(
                [
                    TransientAPIError("rate limit"),
                    TransientAPIError("server error"),
                    ModelResponse(text=json.dumps(_payload()), input_tokens=100, output_tokens=50),
                ]
            )
            eng_retry = ClaimVerificationEngine(
                EngineConfig(max_requests=1, max_retries=2, initial_backoff_seconds=1.0, max_backoff_seconds=4.0),
                client=client_retry,
                sleep_fn=sleeps.append,
            )
            out = eng_retry.verify_claim(claim, dataset_dir, history, reqs)
            self.assertEqual(out.claim_status, "supported")
            self.assertEqual(eng_retry.stats.retries, 2)
            self.assertEqual(sleeps, [1.0, 2.0])

            # Retry exhaustion raises TransientAPIError instead of synthesizing fake prediction.
            sleeps_exhaust: list[float] = []
            client_fail = SequencedMockClient([TransientAPIError("429"), TransientAPIError("429")])
            eng_fail = ClaimVerificationEngine(
                EngineConfig(max_requests=1, max_retries=1, initial_backoff_seconds=2.0, max_backoff_seconds=3.0),
                client=client_fail,
                sleep_fn=sleeps_exhaust.append,
            )
            with self.assertRaises(TransientAPIError):
                eng_fail.verify_claim(claim, dataset_dir, history, reqs)
            self.assertEqual(sleeps_exhaust, [2.0])

            # Authentication error stops immediately with 0 retries.
            auth_sleeps: list[float] = []
            client_auth = SequencedMockClient([AuthenticationAPIError("401 invalid key")])
            eng_auth = ClaimVerificationEngine(
                EngineConfig(max_requests=1, max_retries=3),
                client=client_auth,
                sleep_fn=auth_sleeps.append,
            )
            with self.assertRaises(AuthenticationAPIError):
                eng_auth.verify_claim(claim, dataset_dir, history, reqs)
            self.assertEqual(eng_auth.stats.retries, 0)
            self.assertEqual(client_auth.calls, 1)
            self.assertEqual(auth_sleeps, [])

            # Non-retryable 400 stops immediately with 0 retries.
            bad_client = SequencedMockClient([NonRetryableAPIError("400 bad request")])
            eng_bad = ClaimVerificationEngine(
                EngineConfig(max_requests=1, max_retries=3),
                client=bad_client,
                sleep_fn=auth_sleeps.append,
            )
            with self.assertRaises(NonRetryableAPIError):
                eng_bad.verify_claim(claim, dataset_dir, history, reqs)
            self.assertEqual(eng_bad.stats.retries, 0)
            self.assertEqual(bad_client.calls, 1)

    def test_http_client_error_classification(self) -> None:
        http_client = HttpVisionClient()

        def _make_http_err(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
            hdrs = Message()
            if retry_after is not None:
                hdrs["Retry-After"] = retry_after
            return urllib.error.HTTPError(
                url="https://example.invalid",
                code=code,
                msg="err",
                hdrs=hdrs,
                fp=BytesIO(b"error body"),
            )

        with patch("urllib.request.urlopen", side_effect=_make_http_err(401)):
            with self.assertRaises(AuthenticationAPIError):
                http_client._post_json("https://example.invalid", {}, {}, 5.0)

        with patch("urllib.request.urlopen", side_effect=_make_http_err(400)):
            with self.assertRaises(NonRetryableAPIError):
                http_client._post_json("https://example.invalid", {}, {}, 5.0)

        with patch("urllib.request.urlopen", side_effect=_make_http_err(429, retry_after="3")):
            with self.assertRaises(TransientAPIError) as ctx:
                http_client._post_json("https://example.invalid", {}, {}, 5.0)
            self.assertEqual(ctx.exception.retry_after_seconds, 3.0)


class TestPreprocessingSecondPassAndAccounting(unittest.TestCase):
    def test_exif_orientation_correction_and_detail_resize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            img_path = Path(tmp_dir) / "rotated.jpg"
            img = Image.new("RGB", (1600, 800), color=(90, 120, 150))
            exif = Image.Exif()
            exif[0x0112] = 6  # Rotate 90 CW when displayed upright -> 800x1600 portrait
            img.save(img_path, format="JPEG", exif=exif)

            encoded = encode_image_for_model(img_path, "img_1", max_side=1000, jpeg_quality=90)
            self.assertEqual((encoded.width, encoded.height), (500, 1000))
            self.assertEqual(encoded.mime_type, "image/jpeg")

    def test_optional_second_pass_disabled_by_default_and_separate_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_dir = root / "dataset"
            img_dir = dataset_dir / "images" / "test"
            img_dir.mkdir(parents=True)
            Image.new("RGB", (60, 60), color=(10, 10, 10)).save(img_dir / "img_1.jpg", format="JPEG")
            Image.new("RGB", (60, 60), color=(20, 20, 20)).save(img_dir / "img_2.jpg", format="JPEG")

            claims = [
                ClaimInput(
                    user_id="user_001",
                    image_paths="images/test/img_1.jpg;images/test/img_2.jpg",
                    user_claim=f"Customer: Door dent claim {idx}.",
                    claim_object="car",
                )
                for idx in range(2)
            ]
            history = load_user_history(DATASET_DIR / "user_history.csv")
            reqs = load_evidence_requirements(DATASET_DIR / "evidence_requirements.csv")

            ambiguous = _payload(
                evidence_standard_met="true",
                claim_status="not_enough_information",
                supporting_image_ids="none",
                severity="unknown",
                issue_type="unknown",
            )
            refined = _payload(
                evidence_standard_met="true",
                claim_status="supported",
                supporting_image_ids="img_2",
                severity="medium",
                issue_type="dent",
            )

            # Disabled by default -> 1 call only.
            c_disabled = SequencedMockClient([ModelResponse(text=json.dumps(ambiguous))])
            eng_disabled = ClaimVerificationEngine(EngineConfig(max_requests=2), client=c_disabled)
            out_disabled = eng_disabled.verify_claim(claims[0], dataset_dir, history["user_001"], reqs)
            self.assertEqual(eng_disabled.stats.requests_used, 1)
            self.assertEqual(eng_disabled.stats.second_pass_requests_used, 0)
            self.assertEqual(out_disabled.claim_status, "not_enough_information")

            # Enabled with separate budget=1 -> claim 0 gets second pass, claim 1 keeps first pass.
            c_enabled = SequencedMockClient(
                [
                    ModelResponse(text=json.dumps(ambiguous), input_tokens=100, output_tokens=40),
                    ModelResponse(text=json.dumps(refined), input_tokens=120, output_tokens=50),
                    ModelResponse(text=json.dumps(ambiguous), input_tokens=100, output_tokens=40),
                ]
            )
            eng_enabled = ClaimVerificationEngine(
                EngineConfig(max_requests=2, enable_second_pass=True, second_pass_max_requests=1),
                client=c_enabled,
            )
            outputs = eng_enabled.verify_claims(claims, dataset_dir, history, reqs)
            self.assertEqual(eng_enabled.stats.primary_requests_used, 2)
            self.assertEqual(eng_enabled.stats.second_pass_requests_used, 1)
            self.assertEqual(eng_enabled.stats.requests_used, 3)
            self.assertEqual(outputs[0].claim_status, "supported")
            self.assertEqual(outputs[1].claim_status, "not_enough_information")

    def test_usage_accounting_cost_estimation_and_conservative_concurrency(self) -> None:
        with self.assertRaises(ValueError):
            EngineConfig(max_concurrency=5)

        cost_default = estimate_cost_usd(
            input_tokens=1_000_000,
            output_tokens=1_000_000,
            provider="gemini",
            model="gemini-2.5-flash",
        )
        self.assertAlmostEqual(cost_default, 2.80, places=6)

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_dir = root / "dataset"
            img_dir = dataset_dir / "images" / "test"
            img_dir.mkdir(parents=True)
            for idx in range(3):
                Image.new("RGB", (40, 40), color=(10, 20, 30)).save(img_dir / f"img_{idx}.jpg", format="JPEG")

            claims = [
                ClaimInput(
                    user_id="user_001",
                    image_paths=f"images/test/img_{idx}.jpg",
                    user_claim=f"Customer: Door dent {idx}.",
                    claim_object="car",
                )
                for idx in range(3)
            ]
            history = load_user_history(DATASET_DIR / "user_history.csv")
            reqs = load_evidence_requirements(DATASET_DIR / "evidence_requirements.csv")
            client = SequencedMockClient(
                [
                    ModelResponse(
                        text=json.dumps(_payload(supporting_image_ids=f"img_{idx}")),
                        input_tokens=1000,
                        output_tokens=500,
                    )
                    for idx in range(3)
                ]
            )
            cfg = EngineConfig(
                provider="gemini",
                model="gemini-2.5-flash",
                max_requests=3,
                max_concurrency=2,
                input_cost_per_1m_tokens=1.0,
                output_cost_per_1m_tokens=2.0,
            )
            engine = ClaimVerificationEngine(cfg, client=client)
            outputs = engine.verify_claims(claims, dataset_dir, history, reqs)

            self.assertEqual([o.supporting_image_ids for o in outputs], [("img_0",), ("img_1",), ("img_2",)])
            self.assertEqual(engine.stats.claims_processed, 3)
            self.assertEqual(engine.stats.requests_used, 3)
            self.assertEqual(engine.stats.images_processed, 3)
            self.assertEqual(engine.stats.images_sent, 3)
            self.assertEqual(engine.stats.input_tokens, 3000)
            self.assertEqual(engine.stats.output_tokens, 1500)
            self.assertGreaterEqual(engine.stats.runtime_seconds, 0.0)
            self.assertAlmostEqual(engine.stats.estimated_cost_usd, 0.006, places=6)


if __name__ == "__main__":
    unittest.main()
