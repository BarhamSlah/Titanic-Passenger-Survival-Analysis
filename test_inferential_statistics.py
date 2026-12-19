"""Unit tests for Member 3's reusable inferential analysis API."""
import unittest

import pandas as pd

from inferential_statistics import (
    confidence_interval_mean,
    confidence_interval_proportion,
    interpret_p_value,
    prepare_data,
    run_analysis,
    select_random_sample,
)


def sample_dataset():
    rows = []
    for pclass in (1, 2, 3):
        for i in range(12):
            rows.append({
                "age": 20 + i + pclass,
                "fare": 10.0 + (pclass * 8) + i,
                "survived": i % 2,
                "pclass": pclass,
                "sex": "female" if i % 2 else "male",
                "sibsp": i % 3,
                "parch": i % 2,
            })
    return pd.DataFrame(rows)


class TestInferentialStatistics(unittest.TestCase):
    def test_prepare_data_normalizes_columns_and_creates_family_size(self):
        result = prepare_data(sample_dataset())
        self.assertIn("Age", result.columns)
        self.assertIn("FamilySize", result.columns)
        self.assertEqual(int(result.iloc[0]["FamilySize"]), 1)

    def test_random_sample_is_reproducible(self):
        data = prepare_data(sample_dataset())
        first = select_random_sample(data, 10)
        second = select_random_sample(data, 10)
        self.assertTrue(first.equals(second))

    def test_mean_confidence_interval(self):
        mean, lower, upper, n = confidence_interval_mean([1, 2, 3, 4, 5])
        self.assertEqual(n, 5)
        self.assertLess(lower, mean)
        self.assertGreater(upper, mean)

    def test_wilson_interval_is_bounded(self):
        estimate, lower, upper = confidence_interval_proportion(6, 10)
        self.assertAlmostEqual(estimate, 0.6)
        self.assertGreaterEqual(lower, 0)
        self.assertLessEqual(upper, 1)
        self.assertLess(lower, upper)

    def test_p_value_interpretation(self):
        self.assertIn("Reject", interpret_p_value(0.01))
        self.assertIn("Fail to reject", interpret_p_value(0.20))

    def test_run_analysis_returns_reusable_results(self):
        result = run_analysis(sample_dataset(), sample_size=30)
        self.assertEqual(result["sample_size"], 30)
        self.assertIn("mean_age", result["confidence_intervals"])
        self.assertIn("welch_anova_age_by_class", result["tests"])
        self.assertIn("chi_square_sex_survival", result["tests"])

    def test_invalid_sample_size_is_rejected(self):
        data = prepare_data(sample_dataset())
        with self.assertRaises(ValueError):
            select_random_sample(data, len(data) + 1)


if __name__ == "__main__":
    unittest.main()
