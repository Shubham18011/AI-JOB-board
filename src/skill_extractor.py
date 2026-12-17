"""Regex-based skill extraction and train-split-safe TF-IDF helpers."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import clean_text

DEFAULT_SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "aws": ("aws", "amazon web services"),
    "azure": ("azure", "microsoft azure"),
    "c++": ("c++", "cpp"),
    "c#": ("c#", "c sharp"),
    "css": ("css", "cascading style sheets"),
    "docker": ("docker",),
    "gcp": ("gcp", "google cloud platform"),
    "git": ("git", "github", "gitlab"),
    "golang": ("go language",),
    "html": ("html",),
    "java": ("java",),
    "javascript": ("javascript", "ecmascript"),
    "kubernetes": ("kubernetes", "k8s"),
    "machine learning": ("machine learning", "ml"),
    "mongodb": ("mongodb", "mongo db"),
    "mysql": ("mysql", "my sql"),
    "natural language processing": ("natural language processing", "nlp"),
    "next.js": ("next.js", "nextjs"),
    "node.js": ("node.js", "nodejs"),
    "postgresql": ("postgresql", "postgres", "postgre sql"),
    "power bi": ("power bi", "powerbi"),
    "python": ("python",),
    "pytorch": ("pytorch", "py torch"),
    "react": ("react", "react.js", "reactjs"),
    "redis": ("redis",),
    "scikit-learn": ("scikit-learn", "scikit learn", "sklearn"),
    "spark": ("apache spark", "spark"),
    "sql": ("sql", "structured query language"),
    "tensorflow": ("tensorflow", "tensor flow"),
    "typescript": ("typescript", "ts"),
}

_TOKEN_BOUNDARY = r"(?<![a-z0-9]){}(?![a-z0-9])"
_NON_ALPHANUMERIC = re.compile(r"[^a-z0-9]+")


def _compile_skill_patterns(
    skill_aliases: Mapping[str, Sequence[str]],
) -> list[tuple[str, re.Pattern[str]]]:
    """Compile aliases longest-first to prefer specific multiword matches."""
    patterns = []
    for skill, aliases in skill_aliases.items():
        for alias in {skill, *aliases}:
            normalized_alias = clean_text(alias)
            if normalized_alias:
                patterns.append(
                    (
                        skill,
                        re.compile(
                            _TOKEN_BOUNDARY.format(re.escape(normalized_alias))
                        ),
                    )
                )
    return sorted(patterns, key=lambda item: len(item[1].pattern), reverse=True)


def extract_skills(
    text: object,
    skill_aliases: Mapping[str, Sequence[str]] = DEFAULT_SKILL_ALIASES,
) -> list[str]:
    """Return canonical skills found in a posting's text, in vocabulary order."""
    normalized_text = clean_text(text)
    if not normalized_text:
        return []

    return _find_skills(
        normalized_text,
        skill_aliases,
        _compile_skill_patterns(skill_aliases),
    )


def _find_skills(
    normalized_text: str,
    skill_aliases: Mapping[str, Sequence[str]],
    patterns: Sequence[tuple[str, re.Pattern[str]]],
) -> list[str]:
    """Find skills in normalized text using already-compiled patterns."""
    found = {skill for skill, pattern in patterns if pattern.search(normalized_text)}
    return [skill for skill in skill_aliases if skill in found]


def skills_to_frame(
    texts: Iterable[object],
    skill_aliases: Mapping[str, Sequence[str]] = DEFAULT_SKILL_ALIASES,
) -> pd.DataFrame:
    """Create one boolean column per canonical skill and one row per text."""
    vocabulary = list(skill_aliases)
    patterns = _compile_skill_patterns(skill_aliases)
    rows = [
        {
            skill: skill in _find_skills(clean_text(text), skill_aliases, patterns)
            for skill in vocabulary
        }
        for text in texts
    ]
    return pd.DataFrame(rows, columns=vocabulary, dtype=bool)


def make_tfidf_vectorizer(
    max_features: int = 5_000,
    ngram_range: tuple[int, int] = (1, 2),
) -> TfidfVectorizer:
    """Create a TF-IDF vectorizer; fit it only on the training text split."""
    if max_features < 1:
        raise ValueError("max_features must be a positive integer.")
    if (
        len(ngram_range) != 2
        or ngram_range[0] < 1
        or ngram_range[1] < ngram_range[0]
    ):
        raise ValueError("ngram_range must contain valid positive bounds.")
    return TfidfVectorizer(
        lowercase=True,
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words="english",
        token_pattern=r"(?u)\b\w\w+\b",
    )


def _clean_documents(texts: Iterable[object] | str) -> list[str]:
    """Normalize an iterable of documents while treating a string as one doc."""
    if isinstance(texts, str):
        texts = [texts]
    return [clean_text(text) for text in texts]


def extract_tfidf_terms(
    texts: Iterable[object] | str,
    vectorizer: TfidfVectorizer,
    top_n: int = 10,
) -> list[list[tuple[str, float]]]:
    """Rank each document's highest-weight terms using a fitted vectorizer.

    Fit ``vectorizer`` on training text only before calling this function. The
    returned terms and weights are useful for inspection, not model features.
    """
    if top_n < 1:
        raise ValueError("top_n must be a positive integer.")
    check_is_fitted(vectorizer, attributes=["vocabulary_"])

    matrix = vectorizer.transform(_clean_documents(texts))
    feature_names = vectorizer.get_feature_names_out()
    ranked_documents: list[list[tuple[str, float]]] = []
    for row_index in range(matrix.shape[0]):
        row = matrix.getrow(row_index)
        ranked_indices = row.data.argsort()[::-1][:top_n]
        ranked_documents.append(
            [
                (str(feature_names[row.indices[index]]), float(row.data[index]))
                for index in ranked_indices
            ]
        )
    return ranked_documents

def _normalized_term(term: str) -> str:
    """Normalize a TF-IDF feature for matching against skill aliases."""
    return _NON_ALPHANUMERIC.sub(" ", clean_text(term)).strip()


def extract_tfidf_skills(
    texts: Iterable[object] | str,
    vectorizer: TfidfVectorizer,
    skill_aliases: Mapping[str, Sequence[str]] = DEFAULT_SKILL_ALIASES,
    top_n: int = 10,
) -> list[list[tuple[str, float]]]:
    """Rank known skills present in each text by fitted TF-IDF feature weight.

    Only skill aliases that exist as learned TF-IDF features can be returned.
    Fit the vectorizer on training text only to avoid vocabulary leakage.
    """
    if top_n < 1:
        raise ValueError("top_n must be a positive integer.")
    check_is_fitted(vectorizer, attributes=["vocabulary_"])

    feature_to_skill: dict[str, str] = {}
    for skill, aliases in skill_aliases.items():
        for alias in (skill, *aliases):
            normalized_alias = _normalized_term(alias)
            if normalized_alias:
                feature_to_skill[normalized_alias] = skill

    matrix = vectorizer.transform(_clean_documents(texts))
    feature_names = vectorizer.get_feature_names_out()
    ranked_documents: list[list[tuple[str, float]]] = []
    for row_index in range(matrix.shape[0]):
        row = matrix.getrow(row_index)
        skill_weights: dict[str, float] = {}
        for feature_index, weight in zip(row.indices, row.data):
            skill = feature_to_skill.get(
                _normalized_term(str(feature_names[feature_index]))
            )
            if skill is not None:
                skill_weights[skill] = max(skill_weights.get(skill, 0.0), float(weight))
        ranked_documents.append(
            sorted(skill_weights.items(), key=lambda item: item[1], reverse=True)[
                :top_n
            ]
        )
    return ranked_documents


def main() -> None:
    """Run a small skill-extraction demo from the command line."""
    parser = argparse.ArgumentParser(
        description="Extract curated tech skills from job-posting text."
    )
    parser.add_argument(
        "text",
        nargs="?",
        default="Python, SQL, AWS, Kubernetes, and machine learning",
        help="Job description or skills text.",
    )
    args = parser.parse_args()
    print(", ".join(extract_skills(args.text)))


if __name__ == "__main__":
    main()
