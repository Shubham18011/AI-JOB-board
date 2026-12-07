"""Focused tests for curated and TF-IDF skill extraction."""

import unittest

from sklearn.exceptions import NotFittedError

from src.skill_extractor import (
    extract_skills,
    extract_tfidf_skills,
    extract_tfidf_terms,
    make_tfidf_vectorizer,
    skills_to_frame,
)


class SkillExtractorTests(unittest.TestCase):
    def test_extracts_canonical_skills_from_aliases(self) -> None:
        skills = extract_skills(
            "Python, AWS, Kubernetes (K8s), C++, machine learning, and React.js"
        )

        self.assertEqual(
            skills,
            ["aws", "c++", "kubernetes", "machine learning", "python", "react"],
        )

    def test_avoids_common_word_false_positives(self) -> None:
        self.assertEqual(
            extract_skills("Please go to the office and write practical scripts."),
            [],
        )

    def test_creates_boolean_features_in_input_order(self) -> None:
        features = skills_to_frame(["Python and SQL", ""])

        self.assertEqual(len(features), 2)
        self.assertTrue(features.loc[0, "python"])
        self.assertTrue(features.loc[0, "sql"])
        self.assertFalse(features.loc[1].any())
        self.assertTrue(all(dtype == bool for dtype in features.dtypes))

    def test_tfidf_ranks_known_skills_without_learning_test_vocabulary(self) -> None:
        training_text = [
            "python aws machine learning",
            "java sql database",
        ]
        vectorizer = make_tfidf_vectorizer()
        with self.assertRaises(NotFittedError):
            extract_tfidf_terms("python", vectorizer)

        vectorizer.fit(training_text)
        ranked_skills = extract_tfidf_skills(
            "python aws machine learning", vectorizer
        )[0]
        ranked_terms = extract_tfidf_terms("python aws machine learning", vectorizer)[
            0
        ]

        self.assertEqual(
            {skill for skill, _ in ranked_skills},
            {"python", "aws", "machine learning"},
        )
        self.assertTrue(ranked_terms)
        self.assertEqual(extract_tfidf_skills("kubernetes", vectorizer), [[]])


if __name__ == "__main__":
    unittest.main()
