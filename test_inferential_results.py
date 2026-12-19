"""Unit tests for the reusable Member 3 inferential analysis API."""
import unittest
import pandas as pd

from inferential_results import prepare_inferential_data, run_analysis


def sample_data():
    return pd.DataFrame({
        "age": [22, 38, 26, 35, 30, 19, 45, 28, 41, 24, 33, 50],
        "fare": [7, 71, 8, 53, 13, 7, 80, 9, 60, 8, 40, 100],
        "survived": [0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0],
        "pclass": [3, 1, 3, 1, 2, 3, 1, 3, 2, 3, 2, 1],
        "sex": ["male", "female"] * 6,
        "sibsp": [0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0],
        "parch": [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
    })


class InferentialResultsTests(unittest.TestCase):
    def test_column_normalization_and_family_size(self):
        prepared = prepare_inferential_data(sample_data())
        self.assertIn("Age", prepared.columns)
        self.assertIn("FamilySize", prepared.columns)
        self.assertEqual(prepared.iloc[0]["FamilySize"], 1)

    def test_required_columns_are_validated(self):
        with self.assertRaises(ValueError):
            prepare_inferential_data(pd.DataFrame({"age": [1]}))

    def test_run_analysis_returns_confidence_intervals(self):
        result = run_analysis(sample_data())
        self.assertIn("age_mean_ci", result)
        self.assertIn("survival_proportion_ci", result)
        self.assertLess(result["age_mean_ci"]["lower"], result["age_mean_ci"]["upper"])

    def test_hypothesis_tests_include_hypotheses_and_decision(self):
        result = run_analysis(sample_data())
        for name in ("age_vs_30", "fare_by_survival", "age_by_class",
                     "fare_by_class", "sex_by_survival", "pclass_by_survival"):
            test = result["tests"][name]
            self.assertEqual(test["status"], "ok")
            self.assertIn("h0", test)
            self.assertIn("h1", test)
            self.assertIn("decision", test)
            self.assertIn("p_value", test)

    def test_age_anova_is_included(self):
        result = run_analysis(sample_data())
        self.assertEqual(result["tests"]["age_by_class"]["test"], "Welch one-way ANOVA")

    def test_limitations_are_returned(self):
        result = run_analysis(sample_data())
        self.assertTrue(result["limitations"])


if __name__ == "__main__":
    unittest.main()
