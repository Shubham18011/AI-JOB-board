"""Tests for the reproducible job dataset audit."""

import tempfile
import unittest
from pathlib import Path

from src.data_audit import audit_dataset


class DataAuditTests(unittest.TestCase):
    def test_audits_sample_schema_and_duplicate_rows(self) -> None:
        result = audit_dataset("data/raw/sample_jobs.csv")

        self.assertEqual(result["rows"], 4)
        self.assertEqual(result["columns"], 8)
        self.assertEqual(result["usable_disclosed_salary_rows"], 3)
        self.assertEqual(result["duplicate_rows"], 0)
        self.assertEqual(result["missing_recommended_columns"], [])

    def test_reports_missing_required_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "minimal.csv"
            csv_path.write_text("job_title,location\nEngineer,Bangalore\n", encoding="utf-8")

            result = audit_dataset(csv_path)

            self.assertEqual(result["rows"], 1)
            self.assertIn("salary_midpoint_lpa", result["missing_recommended_columns"])


if __name__ == "__main__":
    unittest.main()
