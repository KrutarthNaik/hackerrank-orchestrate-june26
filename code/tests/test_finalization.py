"""Targeted tests for output.csv validation, submission zip packaging, and CLI checks."""

from __future__ import annotations

import csv
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evidence_review.dataset import load_sample_claims  # noqa: E402
from evidence_review.schemas import (  # noqa: E402
    OUTPUT_COLUMNS,
    validate_predictions_csv,
    write_predictions_csv,
)
from main import build_submission_zip  # noqa: E402
from main import main as cli_main  # noqa: E402


class TestOutputValidationAndPackaging(unittest.TestCase):
    def test_validate_predictions_csv_accepts_sample_and_catches_defects(self) -> None:
        sample_rows = load_sample_claims(DATASET_DIR / "sample_claims.csv")
        expected_inputs = [row.to_claim_input() for row in sample_rows]

        ok_report = validate_predictions_csv(DATASET_DIR / "sample_claims.csv", expected_inputs)
        self.assertTrue(ok_report.is_valid)
        self.assertTrue(ok_report.exists)
        self.assertEqual(ok_report.valid_rows, 20)
        self.assertEqual(ok_report.expected_rows, 20)
        self.assertEqual(ok_report.errors, ())

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)

            # 1. Missing output file
            missing = validate_predictions_csv(root / "missing.csv", expected_inputs)
            self.assertFalse(missing.exists)
            self.assertFalse(missing.is_valid)
            self.assertEqual(missing.valid_rows, 0)

            # 2. Truncated row count
            short_csv = root / "short.csv"
            write_predictions_csv(short_csv, sample_rows[:19])
            short_report = validate_predictions_csv(short_csv, expected_inputs)
            self.assertFalse(short_report.is_valid)
            self.assertIn("Row count mismatch", short_report.errors[0])

            # 3. Modified input text or swapped order
            swapped_csv = root / "swapped.csv"
            swapped_rows = [sample_rows[1], sample_rows[0], *sample_rows[2:]]
            write_predictions_csv(swapped_csv, swapped_rows)
            swapped_report = validate_predictions_csv(swapped_csv, expected_inputs)
            self.assertFalse(swapped_report.is_valid)
            self.assertTrue(any("original input columns" in err for err in swapped_report.errors))

            # 4. Wrong header order
            bad_header_csv = root / "bad_header.csv"
            with open(bad_header_csv, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(reversed(OUTPUT_COLUMNS)))
                writer.writeheader()
                for row in sample_rows:
                    writer.writerow(row.to_csv_row())
            header_report = validate_predictions_csv(bad_header_csv, expected_inputs)
            self.assertFalse(header_report.is_valid)
            self.assertIn("Invalid CSV header", header_report.errors[0])

            # 5. Uppercase boolean + inconsistent supported/none
            bad_values_csv = root / "bad_values.csv"
            write_predictions_csv(bad_values_csv, sample_rows)
            with open(bad_values_csv, "r", encoding="utf-8", newline="") as handle:
                dict_rows = list(csv.DictReader(handle))
            dict_rows[0]["valid_image"] = "True"
            dict_rows[1]["claim_status"] = "supported"
            dict_rows[1]["issue_type"] = "none"
            with open(bad_values_csv, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(OUTPUT_COLUMNS), lineterminator="\n")
                writer.writeheader()
                writer.writerows(dict_rows)
            val_report = validate_predictions_csv(bad_values_csv, expected_inputs)
            self.assertFalse(val_report.is_valid)
            self.assertEqual(len(val_report.errors), 2)

    def test_build_submission_zip_includes_required_files_and_excludes_junk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            fake_code = root / "code"
            shutil.copytree(
                CODE_DIR,
                fake_code,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".env", "*.sqlite3*"),
            )
            # Plant excluded artifacts inside temp code/ copy.
            (fake_code / ".env").write_text("GEMINI_API_KEY=secret\n", encoding="utf-8")
            (fake_code / "__pycache__").mkdir(exist_ok=True)
            (fake_code / "__pycache__" / "junk.pyc").write_bytes(b"pyc")
            (fake_code / ".cache").mkdir(exist_ok=True)
            (fake_code / ".cache" / "inference_cache.sqlite3").write_bytes(b"sqlite")

            zip_path = root / "code.zip"
            archived = build_submission_zip(fake_code, zip_path)
            self.assertTrue(zip_path.is_file())
            self.assertIn("code/main.py", archived)
            self.assertIn("code/README.md", archived)
            self.assertIn("code/requirements.txt", archived)
            self.assertIn("code/.env.example", archived)
            self.assertIn("code/evidence_review/engine.py", archived)
            self.assertIn("code/evaluation/main.py", archived)
            self.assertIn("code/evaluation/evaluation_report.md", archived)
            self.assertNotIn("code/.env", archived)
            self.assertFalse(any("__pycache__" in name or name.endswith(".pyc") for name in archived))
            self.assertFalse(any(".cache" in name or ".sqlite3" in name for name in archived))

            with zipfile.ZipFile(zip_path, "r") as zf:
                self.assertEqual(sorted(zf.namelist()), archived)

    def test_cli_validate_output_and_package_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            zip_path = root / "sub.zip"
            self.assertEqual(cli_main(["--package-zip", str(zip_path)]), 0)
            self.assertTrue(zip_path.is_file())

            self.assertEqual(
                cli_main(
                    [
                        "--dataset",
                        "sample",
                        "--validate-output",
                        str(DATASET_DIR / "sample_claims.csv"),
                    ]
                ),
                0,
            )
            self.assertEqual(
                cli_main(
                    [
                        "--dataset",
                        "test",
                        "--validate-output",
                        str(root / "missing_output.csv"),
                    ]
                ),
                1,
            )


if __name__ == "__main__":
    unittest.main()
