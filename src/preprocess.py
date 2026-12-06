"""Reusable data-cleaning helpers for the Tech Job Market project."""

from __future__ import annotations

import html
import math
import numbers
import re
import unicodedata
from typing import Any

import pandas as pd

_NUMBER_PATTERN = re.compile(r"(?<!\w)\d[\d,]*(?:\.\d+)?")
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(value: Any) -> str:
    """Normalize a text value by decoding entities, removing tags, and spacing."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    text = unicodedata.normalize("NFKC", html.unescape(str(value)))
    text = _HTML_TAG_PATTERN.sub(" ", text)
    return _WHITESPACE_PATTERN.sub(" ", text).strip().lower()


def parse_salary_midpoint(value: Any) -> float | None:
    """Parse a disclosed salary or salary range into an annualized midpoint.

    LPA/lakh and crore amounts are treated as INR. Explicit monthly amounts are
    annualized; unqualified amounts are assumed to already be annual.
    """
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, numbers.Real):
        amount = float(value)
        return amount if math.isfinite(amount) and amount > 0 else None

    salary_text = clean_text(value)
    matches = _NUMBER_PATTERN.findall(salary_text)
    if not matches or len(matches) > 2:
        return None

    amounts = [float(match.replace(",", "")) for match in matches]
    if any(not math.isfinite(amount) or amount <= 0 for amount in amounts):
        return None

    if re.search(r"\b(?:crore|crores|cr)\b", salary_text):
        multiplier = 10_000_000
    elif re.search(r"\b(?:lpa|lakh|lakhs)\b", salary_text):
        multiplier = 100_000
    elif re.search(r"\b\d+(?:\.\d+)?\s*k\b", salary_text):
        multiplier = 1_000
    elif re.search(r"\b(?:million|m)\b", salary_text):
        multiplier = 1_000_000
    else:
        multiplier = 1

    if re.search(r"\b(?:monthly|per month|/month|/mo)\b", salary_text):
        multiplier *= 12

    return sum(amounts) / len(amounts) * multiplier


def filter_salary_outliers(
    data: pd.DataFrame,
    salary_column: str,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> pd.DataFrame:
    """Return rows with numeric salaries inside the requested quantile bounds.

    Rows with missing or non-numeric salary values are excluded. The salary
    column in the returned copy is converted to a numeric dtype.
    """
    if salary_column not in data.columns:
        raise KeyError(f"Salary column {salary_column!r} is not present.")
    if not 0 <= lower_quantile < upper_quantile <= 1:
        raise ValueError(
            "Quantiles must satisfy 0 <= lower_quantile < upper_quantile <= 1."
        )

    salaries = pd.to_numeric(data[salary_column], errors="coerce")
    valid_salaries = salaries.dropna()
    if valid_salaries.empty:
        raise ValueError(f"Salary column {salary_column!r} has no numeric values.")

    lower_bound = valid_salaries.quantile(lower_quantile)
    upper_bound = valid_salaries.quantile(upper_quantile)
    keep = salaries.between(lower_bound, upper_bound, inclusive="both")

    filtered = data.loc[keep].copy()
    filtered[salary_column] = salaries.loc[keep]
    return filtered
