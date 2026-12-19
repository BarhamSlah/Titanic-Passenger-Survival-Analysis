"""
Member 3 - Inferential Statistics
Titanic Passenger Survival Analysis

This module covers:
- Population, sample, and reproducible random sampling
- 95% confidence intervals for mean age and survival proportion
- One-sample and independent-samples t-tests
- One-way ANOVA for fare and age by passenger class
- Chi-square tests for sex/class and survival
- Pearson and Spearman correlations
- Plain-English interpretations of p-values

Expected Titanic CSV columns include:
Age, Fare, Survived, Pclass, Sex, SibSp, Parch

Run:
    python inferential_statistics.py

Optional:
    python inferential_statistics.py --data data/titanic.csv --sample-size 600

Dependencies:
    pandas, numpy, scipy, statsmodels
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.oneway import anova_oneway


DATA_URL = (
    "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
)
DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "titanic.csv"
RANDOM_STATE = 42
CONFIDENCE_LEVEL = 0.95
ALPHA = 0.05


def load_titanic_data(data_path: str | None = None) -> pd.DataFrame:
    """Load the Titanic CSV from a supplied path or the project's data folder."""
    path = Path(data_path) if data_path else DEFAULT_DATA_PATH

    if path.exists():
        print(f"Loading dataset from: {path}")
        return pd.read_csv(path)

    if data_path:
        raise FileNotFoundError(f"Dataset file was not found: {path}")

    print("Local dataset was not found. Loading the public Titanic CSV...")
    return pd.read_csv(DATA_URL)


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names, validate the data, and create family size."""
    clean = data.copy()

    # The public Titanic CSV uses lowercase names (age, fare, pclass, etc.).
    # Normalize names so both lowercase and title-case CSV files are accepted.
    clean.columns = [str(column).strip().lower() for column in clean.columns]
    column_mapping = {
        "age": "Age",
        "fare": "Fare",
        "survived": "Survived",
        "pclass": "Pclass",
        "sex": "Sex",
        "sibsp": "SibSp",
        "parch": "Parch",
    }
    clean = clean.rename(columns=column_mapping)

    required_columns = {"Age", "Fare", "Survived", "Pclass", "Sex"}
    missing_columns = required_columns.difference(clean.columns)

    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        available = ", ".join(map(str, clean.columns))
        raise ValueError(
            f"The dataset is missing required columns: {missing}. "
            f"Available columns: {available}"
        )

    # Convert key columns to numeric values where possible.
    for column in ["Age", "Fare", "Survived", "Pclass"]:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")

    # Family size is the passenger plus siblings/spouses and parents/children.
    if {"SibSp", "Parch"}.issubset(clean.columns):
        clean["FamilySize"] = (
            pd.to_numeric(clean["SibSp"], errors="coerce").fillna(0)
            + pd.to_numeric(clean["Parch"], errors="coerce").fillna(0)
            + 1
        )

    clean = clean.dropna(subset=["Survived", "Pclass", "Sex"])
    clean = clean[clean["Survived"].isin([0, 1])]
    clean = clean[clean["Pclass"].isin([1, 2, 3])]
    return clean


def select_random_sample(
    data: pd.DataFrame, sample_size: int | None = None
) -> pd.DataFrame:
    """Select a reproducible simple random sample from the available records."""
    if data.empty:
        raise ValueError("There are no valid rows available for sampling.")

    if sample_size is None:
        # Use up to 300 records, or all records if the dataset is smaller.
        sample_size = min(300, len(data))

    if sample_size <= 0:
        raise ValueError("Sample size must be greater than zero.")

    if sample_size > len(data):
        raise ValueError(
            f"Sample size ({sample_size}) cannot exceed available rows ({len(data)})."
        )

    return data.sample(n=sample_size, random_state=RANDOM_STATE)


def print_population_and_sample(data: pd.DataFrame, sample: pd.DataFrame) -> None:
    """Explain the study population and show the sample selected for this analysis."""
    print("\n" + "=" * 68)
    print("1. POPULATION AND SAMPLE")
    print("=" * 68)
    print(
        "Target population: passengers who travelled on the Titanic. "
        "The exact population must be defined carefully before generalising."
    )
    print(
        "Available dataset: the passenger records contained in the Titanic CSV."
    )
    print(
        "Sample used for this analysis: a simple random sample selected "
        f"from the available records (n = {len(sample)})."
    )
    print(f"Available valid records: {len(data)}")
    print(f"Random state: {RANDOM_STATE} (makes the sample reproducible)")
    print(
        "Limitation: randomly selecting rows from this CSV does not prove that "
        "the CSV itself is a random or fully representative sample of every "
        "Titanic passenger. Conclusions should be interpreted with this "
        "sampling limitation in mind."
    )


def confidence_interval_mean(values: Iterable[float]) -> tuple[float, float, float, int]:
    """Calculate a two-sided t confidence interval for a population mean."""
    series = pd.Series(values).dropna()
    n = len(series)

    if n < 2:
        raise ValueError("At least two observations are needed for a mean CI.")

    mean = float(series.mean())
    standard_error = stats.sem(series)
    critical_value = stats.t.ppf(
        1 - (1 - CONFIDENCE_LEVEL) / 2, df=n - 1
    )
    margin = critical_value * standard_error
    return mean, float(mean - margin), float(mean + margin), n


def confidence_interval_proportion(
    successes: int, total: int
) -> tuple[float, float, float]:
    """Calculate a 95% Wilson score confidence interval for a proportion."""
    if total <= 0:
        raise ValueError("Total must be greater than zero.")

    z_value = stats.norm.ppf(1 - (1 - CONFIDENCE_LEVEL) / 2)
    proportion = successes / total
    denominator = 1 + (z_value**2 / total)
    center = (proportion + z_value**2 / (2 * total)) / denominator
    margin = (
        z_value
        * np.sqrt(
            proportion * (1 - proportion) / total
            + z_value**2 / (4 * total**2)
        )
        / denominator
    )
    return proportion, max(0.0, center - margin), min(1.0, center + margin)


def interpret_p_value(p_value: float, alpha: float = ALPHA) -> str:
    """Return a careful, plain-English interpretation of a p-value."""
    if p_value < alpha:
        return (
            f"p = {p_value:.4f} is below {alpha}. Reject the null hypothesis. "
            "The result is statistically significant."
        )
    return (
        f"p = {p_value:.4f} is at least {alpha}. Fail to reject the null "
        "hypothesis. There is not enough statistical evidence for a difference "
        "or association in this test."
    )


def print_test_result(
    title: str, statistic_name: str, statistic: float, p_value: float
) -> None:
    print(f"\n{title}")
    print(f"{statistic_name} = {statistic:.4f}")
    print(interpret_p_value(p_value))


def run_confidence_intervals(sample: pd.DataFrame) -> None:
    print("\n" + "=" * 68)
    print("2. 95% CONFIDENCE INTERVALS")
    print("=" * 68)

    ages = sample["Age"].dropna()
    if len(ages) >= 2:
        mean, lower, upper, n = confidence_interval_mean(ages)
        print(f"\nMean age: {mean:.2f} years (n = {n})")
        print(f"95% t confidence interval: [{lower:.2f}, {upper:.2f}]")
        print(
            "Interpretation: this interval gives a range of plausible values "
            "for the population mean age under the sampling assumptions."
        )
    else:
        print("\nNot enough non-missing Age values to calculate the mean CI.")

    survival = sample["Survived"].dropna()
    if len(survival) > 0:
        successes = int(survival.sum())
        proportion, lower, upper = confidence_interval_proportion(
            successes, len(survival)
        )
        print(f"\nSample survival proportion: {proportion:.3f}")
        print(f"95% Wilson confidence interval: [{lower:.3f}, {upper:.3f}]")
        print(
            "Interpretation: the interval estimates the population survival "
            "proportion, subject to the dataset's sampling limitations."
        )


def run_one_sample_t_test(sample: pd.DataFrame) -> None:
    print("\n" + "=" * 68)
    print("3. ONE-SAMPLE T-TEST: MEAN AGE VS 30")
    print("=" * 68)

    ages = sample["Age"].dropna()
    if len(ages) < 2:
        print("Not enough non-missing ages for this test.")
        return

    # H0: the population mean age is 30.
    # H1: the population mean age is different from 30.
    result = stats.ttest_1samp(ages, popmean=30)
    print("H0: The population mean passenger age is 30 years.")
    print("H1: The population mean passenger age is different from 30 years.")
    print(f"Sample mean age = {ages.mean():.2f}; n = {len(ages)}")
    print_test_result(
        "Two-sided one-sample t-test",
        "t statistic",
        float(result.statistic),
        float(result.pvalue),
    )


def run_independent_t_test(sample: pd.DataFrame) -> None:
    print("\n" + "=" * 68)
    print("4. INDEPENDENT TWO-SAMPLE T-TEST: FARE BY SURVIVAL")
    print("=" * 68)

    survivors = sample.loc[sample["Survived"] == 1, "Fare"].dropna()
    non_survivors = sample.loc[sample["Survived"] == 0, "Fare"].dropna()

    if len(survivors) < 2 or len(non_survivors) < 2:
        print("Not enough fare observations in both survival groups.")
        return

    # Welch's t-test does not assume equal population variances.
    result = stats.ttest_ind(
        survivors, non_survivors, equal_var=False, alternative="two-sided"
    )
    print("H0: Mean fare is equal for survivors and non-survivors.")
    print("H1: Mean fare is different for survivors and non-survivors.")
    print(f"Survivors: mean = {survivors.mean():.2f}, n = {len(survivors)}")
    print(
        f"Non-survivors: mean = {non_survivors.mean():.2f}, "
        f"n = {len(non_survivors)}"
    )
    print_test_result(
        "Welch independent two-sample t-test",
        "t statistic",
        float(result.statistic),
        float(result.pvalue),
    )


def run_anova(
    sample: pd.DataFrame, variable: str, title: str
) -> None:
    """Run Welch's one-way ANOVA for a numeric variable across Pclass groups."""
    print("\n" + "=" * 68)
    print(title.upper())
    print("=" * 68)

    groups = [
        sample.loc[sample["Pclass"] == class_number, variable].dropna().to_numpy()
        for class_number in [1, 2, 3]
    ]

    if any(len(group) < 2 for group in groups):
        print(f"Not enough {variable} observations in every passenger class.")
        return

    for class_number, group in zip([1, 2, 3], groups):
        print(
            f"Class {class_number}: mean {variable.lower()} = "
            f"{np.mean(group):.2f}, n = {len(group)}"
        )

    # Welch ANOVA is more robust when group variances are unequal.
    result = anova_oneway(groups, use_var="unequal")
    print(f"\nH0: Mean {variable.lower()} is equal across all three classes.")
    print(
        f"H1: At least one passenger class has a different mean "
        f"{variable.lower()}."
    )
    print_test_result(
        "Welch one-way ANOVA",
        "F statistic",
        float(result.statistic),
        float(result.pvalue),
    )
    print(
        "Note: a significant ANOVA says at least one group mean differs. "
        "A suitable post-hoc test is needed to identify exactly which groups differ."
    )


def run_chi_square_test(
    sample: pd.DataFrame, category: str, title: str
) -> None:
    print("\n" + "=" * 68)
    print(title.upper())
    print("=" * 68)

    table = pd.crosstab(sample[category], sample["Survived"])
    if table.shape[0] < 2 or table.shape[1] < 2:
        print("Not enough categories to run a chi-square test.")
        return

    chi2, p_value, degrees_freedom, expected = stats.chi2_contingency(table)

    print("Observed frequency table (rows are categories; columns are survival 0/1):")
    print(table)
    print("\nH0: The category and survival are independent (no association).")
    print("H1: The category and survival are associated.")
    print(f"Degrees of freedom = {degrees_freedom}")
    print_test_result(
        "Chi-square test of independence",
        "Chi-square statistic",
        float(chi2),
        float(p_value),
    )

    if (expected < 5).any():
        print(
            "Assumption warning: at least one expected cell count is below 5. "
            "Interpret the chi-square approximation carefully."
        )
    else:
        print("Expected cell-count check: all expected counts are at least 5.")


def run_correlations(sample: pd.DataFrame) -> None:
    print("\n" + "=" * 68)
    print("9. PEARSON AND SPEARMAN CORRELATIONS")
    print("=" * 68)

    pairs = [
        ("Age", "Fare"),
        ("Age", "FamilySize"),
        ("Fare", "FamilySize"),
    ]

    if "FamilySize" not in sample.columns:
        print("FamilySize is unavailable because SibSp/Parch columns are missing.")
        pairs = [("Age", "Fare")]

    for first, second in pairs:
        pair_data = sample[[first, second]].dropna()
        if len(pair_data) < 3:
            print(f"\nNot enough paired observations for {first} and {second}.")
            continue

        pearson = stats.pearsonr(pair_data[first], pair_data[second])
        spearman = stats.spearmanr(pair_data[first], pair_data[second])

        print(f"\nVariables: {first} and {second} (n = {len(pair_data)})")
        print(
            f"Pearson r = {pearson.statistic:.4f}; "
            f"p-value = {pearson.pvalue:.4f}"
        )
        print(
            f"Spearman rho = {spearman.statistic:.4f}; "
            f"p-value = {spearman.pvalue:.4f}"
        )
        print(
            "Pearson measures linear association. Spearman measures rank-based "
            "monotonic association. Correlation does not prove causation."
        )


def print_final_notes() -> None:
    print("\n" + "=" * 68)
    print("IMPORTANT STATISTICAL NOTES")
    print("=" * 68)
    print(f"Significance level (alpha): {ALPHA}")
    print(
        "A p-value is the probability, assuming the null hypothesis is true, "
        "of obtaining a result at least as extreme as the observed result. "
        "It is NOT the probability that the null hypothesis is true."
    )
    print(
        "Statistical significance does not automatically mean the difference "
        "is large or practically important."
    )
    print(
        "These tests examine differences and associations. They do not show "
        "that sex, class, fare, age, or another variable caused survival."
    )
    print(
        "The random sample is drawn from the available CSV records. The "
        "dataset's coverage and historical sampling process limit how far "
        "results can be generalised."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Member 3's Titanic inferential statistics analysis."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Optional path to titanic.csv. Defaults to data/titanic.csv.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Random sample size. Defaults to up to 300 valid records.",
    )
    args = parser.parse_args()

    raw_data = load_titanic_data(args.data)
    data = prepare_data(raw_data)
    sample = select_random_sample(data, args.sample_size)

    print_population_and_sample(data, sample)
    run_confidence_intervals(sample)
    run_one_sample_t_test(sample)
    run_independent_t_test(sample)
    run_anova(sample, "Fare", "5. One-way ANOVA: mean fare across passenger classes")
    run_anova(sample, "Age", "6. Additional ANOVA: mean age across passenger classes")
    run_chi_square_test(sample, "Sex", "7. Chi-square: sex and survival")
    run_chi_square_test(sample, "Pclass", "8. Chi-square: passenger class and survival")
    run_correlations(sample)
    print_final_notes()


if __name__ == "__main__":
    main()


def run_analysis(data: pd.DataFrame, sample_size: int | None = None) -> dict:
    """Return reusable inferential results for notebooks, tests, and the Streamlit app.

    The input should be a Titanic DataFrame. Results contain plain Python
    numbers, strings, and dictionaries so they can be displayed by other modules.
    """
    clean = prepare_data(data)
    sample = select_random_sample(clean, sample_size)
    output = {
        "population_size": int(len(clean)),
        "sample_size": int(len(sample)),
        "random_state": RANDOM_STATE,
        "confidence_level": CONFIDENCE_LEVEL,
        "alpha": ALPHA,
        "confidence_intervals": {},
        "tests": {},
        "correlations": {},
        "limitations": [
            "A random sample from this CSV does not make the original dataset representative.",
            "Statistical association does not prove causation.",
            "A significant ANOVA does not identify which groups differ; post-hoc testing is needed.",
        ],
    }

    ages = sample["Age"].dropna()
    if len(ages) >= 2:
        mean, lower, upper, n = confidence_interval_mean(ages)
        output["confidence_intervals"]["mean_age"] = {
            "estimate": mean, "lower": lower, "upper": upper, "n": n,
            "method": "95% t confidence interval",
        }

    survival = sample["Survived"].dropna()
    if len(survival):
        estimate, lower, upper = confidence_interval_proportion(
            int(survival.sum()), len(survival)
        )
        output["confidence_intervals"]["survival_proportion"] = {
            "estimate": estimate, "lower": lower, "upper": upper,
            "n": int(len(survival)), "method": "95% Wilson score interval",
        }

    if len(ages) >= 2:
        result = stats.ttest_1samp(ages, popmean=30)
        output["tests"]["one_sample_age_t"] = {
            "null_hypothesis": "The population mean passenger age is 30 years.",
            "alternative_hypothesis": "The population mean passenger age differs from 30 years.",
            "statistic": float(result.statistic), "p_value": float(result.pvalue),
            "conclusion": interpret_p_value(float(result.pvalue)),
            "assumption_notes": "Independent observations; age distribution should be approximately normal or sample sufficiently large.",
        }

    survivors = sample.loc[sample["Survived"] == 1, "Fare"].dropna()
    non_survivors = sample.loc[sample["Survived"] == 0, "Fare"].dropna()
    if len(survivors) >= 2 and len(non_survivors) >= 2:
        result = stats.ttest_ind(survivors, non_survivors, equal_var=False)
        output["tests"]["welch_fare_t"] = {
            "null_hypothesis": "Mean fare is equal for survivors and non-survivors.",
            "alternative_hypothesis": "Mean fare differs between survivors and non-survivors.",
            "statistic": float(result.statistic), "p_value": float(result.pvalue),
            "conclusion": interpret_p_value(float(result.pvalue)),
            "assumption_notes": "Independent groups; Welch's test does not require equal variances. Strong outliers and severe non-normality can still affect results.",
        }

    for variable in ("Age", "Fare"):
        groups = [
            sample.loc[sample["Pclass"] == class_number, variable].dropna().to_numpy()
            for class_number in (1, 2, 3)
        ]
        if all(len(group) >= 2 for group in groups):
            result = anova_oneway(groups, use_var="unequal")
            key = f"welch_anova_{variable.lower()}_by_class"
            output["tests"][key] = {
                "null_hypothesis": f"Mean {variable.lower()} is equal across passenger classes.",
                "alternative_hypothesis": f"At least one passenger class has a different mean {variable.lower()}.",
                "statistic": float(result.statistic), "p_value": float(result.pvalue),
                "conclusion": interpret_p_value(float(result.pvalue)),
                "group_means": {str(i): float(np.mean(group)) for i, group in zip((1, 2, 3), groups)},
                "assumption_notes": "Independent observations; Welch ANOVA is used because it does not assume equal group variances.",
            }

    for category in ("Sex", "Pclass"):
        table = pd.crosstab(sample[category], sample["Survived"])
        if table.shape[0] >= 2 and table.shape[1] >= 2:
            statistic, p_value, dof, expected = stats.chi2_contingency(table)
            output["tests"][f"chi_square_{category.lower()}_survival"] = {
                "null_hypothesis": f"{category} and survival are independent.",
                "alternative_hypothesis": f"{category} and survival are associated.",
                "statistic": float(statistic), "p_value": float(p_value),
                "degrees_of_freedom": int(dof),
                "conclusion": interpret_p_value(float(p_value)),
                "expected_counts_all_at_least_5": bool((expected >= 5).all()),
                "assumption_notes": "Expected cell counts should generally be at least 5; observations should be independent.",
            }

    pairs = [("Age", "Fare")]
    if "FamilySize" in sample.columns:
        pairs.extend([("Age", "FamilySize"), ("Fare", "FamilySize")])
    for first, second in pairs:
        pair = sample[[first, second]].dropna()
        if len(pair) >= 3:
            pearson = stats.pearsonr(pair[first], pair[second])
            spearman = stats.spearmanr(pair[first], pair[second])
            output["correlations"][f"{first.lower()}_vs_{second.lower()}"] = {
                "n": int(len(pair)),
                "pearson_r": float(pearson.statistic),
                "pearson_p_value": float(pearson.pvalue),
                "spearman_rho": float(spearman.statistic),
                "spearman_p_value": float(spearman.pvalue),
            }
    return output
