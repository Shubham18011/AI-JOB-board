"""Reproducible audit helpers for job-posting datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

RECOMMENDED_COLUMNS = (
    "job_title",
    "location",
    "work_mode",
    "experience_tier",
    "skills_required",
    "job_description",
    "salary_disclosed",
    "salary_midpoint_lpa",
)


def audit_dataset(path: str | Path) -> dict[str, Any]:
    """Read a CSV and report schema, quality, and usable-salary counts."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    data = pd.read_csv(csv_path, low_memory=False)
    missing_columns = sorted(set(RECOMMENDED_COLUMNS) - set(data.columns))

    usable = pd.Series(False, index=data.index)
    if "salary_disclosed" in data.columns and "salary_midpoint_lpa" in data.columns:
        disclosed = data["salary_disclosed"].fillna(False).astype(str).str.lower().isin(
            {"1", "true", "yes"}
        )
        midpoint = pd.to_numeric(data["salary_midpoint_lpa"], errors="coerce")
        usable = disclosed & midpoint.gt(0)

    return {
        "path": str(csv_path),
        "rows": int(len(data)),
        "columns": int(len(data.columns)),
        "column_names": data.columns.tolist(),
        "missing_recommended_columns": missing_columns,
        "duplicate_rows": int(data.duplicated().sum()),
        "usable_disclosed_salary_rows": int(usable.sum()),
        "missing_values": {
            column: int(count)
            for column, count in data.isna().sum().items()
            if int(count) > 0
        },
    }


def main() -> None:
    """Print a JSON dataset audit for a CSV path."""
    parser = argparse.ArgumentParser(
        description="Audit a job-postings CSV and report key quality metrics."
    )
    parser.add_argument("csv_path", help="Path to the raw CSV file.")
    args = parser.parse_args()

    print(json.dumps(audit_dataset(args.csv_path), indent=2))


if __name__ == "__main__":
    main()
