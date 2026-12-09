"""Targeted tests for dataset loading, image validation, and output schemas."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evidence_review.dataset import (  # noqa: E402
    get_evidence_requirements,
    get_user_history,
    load_claims,
    load_evidence_requirements,
    load_sample_claims,
    load_user_history,
)
from evidence_review.images import (  # noqa: E402
    ImagePathEscapeError,
    extract_image_id,
    extract_image_ids,
    parse_image_paths,
    resolve_image_path,
    validate_image,
)
from evidence_review.schemas import (  # noqa: E402
    CLAIM_OBJECTS,
    OBJECT_PARTS_BY_CATEGORY,
    OUTPUT_COLUMNS,
    ClaimInput,
    ClaimOutput,
    parse_lowercase_bool,
    parse_risk_flags,
    parse_supporting_image_ids,
    validate_input_preservation,
    write_predictions_csv,
)
from main import main as cli_main  # noqa: E402


class TestDatasetAndImageParsing(unittest.TestCase):
    def test_load_real_csvs_and_parse_paths(self) -> None:
        sample_rows = load_sample_claims(DATASET_DIR / "sample_claims.csv")
        test_rows = load_claims(DATASET_DIR / "claims.csv")
        history = load_user_history(DATASET_DIR / "user_history.csv")
        requirements = load_evidence_requirements(DATASET_DIR / "evidence_requirements.csv")

        self.assertGreater(len(sample_rows), 0)
        self.assertGreater(len(test_rows), 0)
        self.assertIn("user_001", history)
        self.assertGreater(len(requirements), 0)

        multi = parse_image_paths("images/sample/case_002/img_1.jpg;images/sample/case_002/img_2.jpg")
        self.assertEqual(
            multi,
            ["images/sample/case_002/img_1.jpg", "images/sample/case_002/img_2.jpg"],
        )
        self.assertEqual(
            extract_image_ids("images/sample/case_002/img_1.jpg;images/sample/case_002/img_2.jpg"),
            ["img_1", "img_2"],
        )
        self.assertEqual(extract_image_id(r"images\sample\case_001\img_1.jpg"), "img_1")

        with self.assertRaises(ValueError):
            parse_image_paths("images/a.jpg;;images/b.jpg")

    def test_missing_user_history_returns_none(self) -> None:
        history = load_user_history(DATASET_DIR / "user_history.csv")
        self.assertIsNotNone(get_user_history(history, "user_001"))
        self.assertIsNone(get_user_history(history, "user_does_not_exist"))

    def test_evidence_requirements_by_category(self) -> None:
        requirements = load_evidence_requirements(DATASET_DIR / "evidence_requirements.csv")
        for category in CLAIM_OBJECTS:
            with_general = get_evidence_requirements(requirements, category, include_general=True)
            only_category = get_evidence_requirements(requirements, category, include_general=False)
            self.assertTrue(all(r.claim_object in {category, "all"} for r in with_general))
            self.assertTrue(all(r.claim_object == category for r in only_category))
            self.assertGreater(len(only_category), 0)
            self.assertGreater(len(with_general), len(only_category))

        with self.assertRaises(ValueError):
            get_evidence_requirements(requirements, "bicycle")


class TestImageValidationAndContainment(unittest.TestCase):
    def test_valid_missing_corrupt_unsupported_and_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_dir = root / "dataset"
            img_dir = dataset_dir / "images" / "sample" / "case_1"
            img_dir.mkdir(parents=True)
            (root / "secret.jpg").write_bytes(b"outside")

            valid_jpg = img_dir / "img_1.jpg"
            Image.new("RGB", (16, 12), color=(255, 0, 0)).save(valid_jpg, format="JPEG")

            corrupt_jpg = img_dir / "corrupt.jpg"
            corrupt_jpg.write_bytes(b"not-a-valid-jpeg-stream")

            bmp_path = img_dir / "unsupported.bmp"
            Image.new("RGB", (8, 8), color=(0, 255, 0)).save(bmp_path, format="BMP")

            ok = validate_image("images/sample/case_1/img_1.jpg", dataset_dir)
            self.assertTrue(ok.is_valid)
            self.assertTrue(ok.exists)
            self.assertEqual(ok.image_id, "img_1")
            self.assertEqual(ok.format, "JPEG")
            self.assertEqual((ok.width, ok.height), (16, 12))

            missing = validate_image("images/sample/case_1/missing.jpg", dataset_dir)
            self.assertFalse(missing.exists)
            self.assertFalse(missing.is_valid)

            corrupt = validate_image("images/sample/case_1/corrupt.jpg", dataset_dir)
            self.assertTrue(corrupt.exists)
            self.assertFalse(corrupt.is_valid)

            unsupported = validate_image("images/sample/case_1/unsupported.bmp", dataset_dir)
            self.assertTrue(unsupported.exists)
            self.assertFalse(unsupported.is_valid)

            for bad_path in (
                "../secret.jpg",
                "images/../../secret.jpg",
                "/etc/passwd",
                r"C:\Windows\win.ini",
            ):
                with self.assertRaises(ImagePathEscapeError):
                    resolve_image_path(bad_path, dataset_dir)
                res = validate_image(bad_path, dataset_dir)
                self.assertFalse(res.is_valid)
                self.assertIsNone(res.resolved_path)


class TestSchemasAndPreservation(unittest.TestCase):
    def _sample_input(self, claim_object: str = "car") -> ClaimInput:
        return ClaimInput(
            user_id="user_001",
            image_paths="images/test/case_001/img_1.jpg;images/test/case_001/img_2.jpg",
            user_claim='Customer: "Bumper" | Agent: Please confirm.',
            claim_object=claim_object,
        )

    def test_category_specific_object_parts(self) -> None:
        car_in = self._sample_input("car")
        car_out = ClaimOutput.from_input(
            car_in,
            evidence_standard_met=True,
            evidence_standard_met_reason="Rear bumper is visible.",
            risk_flags="none",
            issue_type="dent",
            object_part="rear_bumper",
            claim_status="supported",
            claim_status_justification="Dent visible in img_1.",
            supporting_image_ids="img_1",
            valid_image=True,
            severity="medium",
        )
        self.assertEqual(car_out.object_part, "rear_bumper")

        with self.assertRaises(ValueError):
            ClaimOutput.from_input(
                car_in,
                evidence_standard_met=True,
                evidence_standard_met_reason="Visible.",
                risk_flags="none",
                issue_type="crack",
                object_part="screen",  # laptop-only part
                claim_status="supported",
                claim_status_justification="Visible.",
                supporting_image_ids="img_1",
                valid_image=True,
                severity="medium",
            )

        for cat in CLAIM_OBJECTS:
            self.assertIn("unknown", OBJECT_PARTS_BY_CATEGORY[cat])

    def test_output_schema_strict_booleans_and_semicolon_lists(self) -> None:
        self.assertEqual(len(OUTPUT_COLUMNS), 14)
        self.assertTrue(parse_lowercase_bool("true"))
        self.assertFalse(parse_lowercase_bool("false"))
        for bad_bool in ("True", "False", "1", "yes"):
            with self.assertRaises(ValueError):
                parse_lowercase_bool(bad_bool)

        self.assertEqual(
            parse_risk_flags("blurry_image;user_history_risk"),
            ("blurry_image", "user_history_risk"),
        )
        with self.assertRaises(ValueError):
            parse_risk_flags("none;blurry_image")
        with self.assertRaises(ValueError):
            parse_risk_flags("not_a_real_flag")

        self.assertEqual(
            parse_supporting_image_ids("img_1;img_2", allowed_image_ids={"img_1", "img_2"}),
            ("img_1", "img_2"),
        )
        with self.assertRaises(ValueError):
            parse_supporting_image_ids("img_99", allowed_image_ids={"img_1", "img_2"})

        row_dict = {col: "" for col in reversed(OUTPUT_COLUMNS)}
        with self.assertRaises(ValueError):
            ClaimOutput.from_csv_row(row_dict, strict_column_order=True)

    def test_original_input_columns_and_order_preserved(self) -> None:
        inp_a = ClaimInput(
            user_id="user_001",
            image_paths="images/test/c1/img_1.jpg",
            user_claim="  Keep exact spaces and | pipe  ",
            claim_object="laptop",
        )
        inp_b = ClaimInput(
            user_id="user_002",
            image_paths="images/test/c2/img_1.jpg;images/test/c2/img_2.jpg",
            user_claim="Package seal torn",
            claim_object="package",
        )
        out_a = ClaimOutput.from_input(
            inp_a,
            evidence_standard_met=True,
            evidence_standard_met_reason="Screen visible.",
            risk_flags="none",
            issue_type="crack",
            object_part="screen",
            claim_status="supported",
            claim_status_justification="Crack seen in img_1.",
            supporting_image_ids="img_1",
            valid_image=True,
            severity="medium",
        )
        out_b = ClaimOutput.from_input(
            inp_b,
            evidence_standard_met="true",
            evidence_standard_met_reason="Seal visible.",
            risk_flags=("user_history_risk", "manual_review_required"),
            issue_type="torn_packaging",
            object_part="seal",
            claim_status="supported",
            claim_status_justification="Torn seal visible in img_1 and img_2.",
            supporting_image_ids=("img_1", "img_2"),
            valid_image="true",
            severity="low",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "output.csv"
            write_predictions_csv(out_path, [out_a, out_b], expected_inputs=[inp_a, inp_b])
            with open(out_path, "r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames or ()), OUTPUT_COLUMNS)
                rows = list(reader)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["user_claim"], inp_a.user_claim)
            self.assertEqual(rows[0]["evidence_standard_met"], "true")
            self.assertEqual(rows[1]["risk_flags"], "user_history_risk;manual_review_required")
            self.assertEqual(rows[1]["supporting_image_ids"], "img_1;img_2")

        with self.assertRaises(ValueError):
            validate_input_preservation([inp_a, inp_b], [out_b, out_a])


class TestCLI(unittest.TestCase):
    def test_cli_validates_sample_and_test_splits(self) -> None:
        self.assertEqual(cli_main(["--dataset", "sample", "--validate"]), 0)
        self.assertEqual(cli_main(["--dataset", "test", "--validate"]), 0)


if __name__ == "__main__":
    unittest.main()
