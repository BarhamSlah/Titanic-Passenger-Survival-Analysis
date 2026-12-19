"""Reusable inferential-statistics functions for the Streamlit app (Member 3).

Import run_analysis(data) to receive JSON-friendly dictionaries instead of
printing results. Input accepts the Seaborn Titanic column names or the
capitalized column names used by other project modules.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.oneway import anova_oneway

ALPHA = 0.05


def prepare_inferential_data(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize the Titanic columns and keep rows with valid outcomes/classes."""
    frame = data.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    frame = frame.rename(columns={
        "age": "Age", "fare": "Fare", "survived": "Survived",
        "pclass": "Pclass", "sex": "Sex", "sibsp": "SibSp", "parch": "Parch",
    })
    required = {"Age", "Fare", "Survived", "Pclass", "Sex"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    for column in ("Age", "Fare", "Survived", "Pclass"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["Survived", "Pclass", "Sex"])
    frame = frame[frame["Survived"].isin([0, 1]) & frame["Pclass"].isin([1, 2, 3])]
    if {"SibSp", "Parch"}.issubset(frame.columns):
        frame["FamilySize"] = (
            pd.to_numeric(frame["SibSp"], errors="coerce").fillna(0)
            + pd.to_numeric(frame["Parch"], errors="coerce").fillna(0) + 1
        )
    return frame


def _decision(p_value: float) -> dict:
    significant = bool(p_value < ALPHA)
    return {
        "p_value": float(p_value),
        "alpha": ALPHA,
        "decision": "Reject H0" if significant else "Fail to reject H0",
        "significant": significant,
    }


def _welch_anova(frame: pd.DataFrame, column: str) -> dict:
    groups = [
        frame.loc[frame["Pclass"] == cls, column].dropna().to_numpy()
        for cls in (1, 2, 3)
    ]
    if any(len(group) < 2 for group in groups):
        return {"status": "insufficient_data", "variable": column}
    result = anova_oneway(groups, use_var="unequal")
    outcome = _decision(result.pvalue)
    outcome.update({
        "status": "ok",
        "test": "Welch one-way ANOVA",
        "variable": column,
        "h0": f"Mean {column} is equal across passenger classes 1, 2, and 3.",
        "h1": f"At least one passenger class has a different mean {column}.",
        "statistic_name": "F",
        "statistic": float(result.statistic),
        "degrees_freedom": [float(result.df_num), float(result.df_denom)],
        "group_means": {
            str(cls): float(np.mean(group))
            for cls, group in zip((1, 2, 3), groups)
        },
        "assumptions": [
            "Observations are independent within and between groups.",
            "The outcome is numeric; Welch ANOVA does not require equal variances.",
            "Group distributions should not be extremely non-normal, especially for small groups.",
        ],
        "limitation": "A significant result means at least one mean differs; post-hoc testing is needed to identify which classes differ.",
    })
    return outcome


def run_analysis(data: pd.DataFrame) -> dict:
    """Run reusable confidence intervals and hypothesis tests on Titanic data."""
    frame = prepare_inferential_data(data)
    results = {"sample_size": int(len(frame)), "alpha": ALPHA, "tests": {}}

    ages = frame["Age"].dropna()
    if len(ages) >= 2:
        mean = float(ages.mean())
        sem = float(stats.sem(ages))
        margin = float(stats.t.ppf(0.975, len(ages) - 1) * sem)
        results["age_mean_ci"] = {
            "mean": mean, "lower": mean - margin, "upper": mean + margin,
            "confidence_level": 0.95, "n": int(len(ages)),
        }

    survival = frame["Survived"].dropna()
    if len(survival):
        count = int(survival.sum())
        proportion = count / len(survival)
        z = float(stats.norm.ppf(0.975))
        denominator = 1 + z*z/len(survival)
        center = (proportion + z*z/(2*len(survival))) / denominator
        half = z * np.sqrt(proportion*(1-proportion)/len(survival)
                           + z*z/(4*len(survival)**2)) / denominator
        results["survival_proportion_ci"] = {
            "proportion": float(proportion), "lower": float(center-half),
            "upper": float(center+half), "confidence_level": 0.95,
            "successes": count, "n": int(len(survival)),
        }

    if len(ages) >= 2:
        test = stats.ttest_1samp(ages, popmean=30)
        item = _decision(test.pvalue)
        item.update({
            "status": "ok", "test": "One-sample t-test",
            "h0": "The population mean passenger age is 30 years.",
            "h1": "The population mean passenger age is different from 30 years.",
            "statistic_name": "t", "statistic": float(test.statistic),
            "sample_mean": float(ages.mean()), "n": int(len(ages)),
            "assumptions": ["Independent observations.", "Age is numeric.", "The sampling distribution of the mean is approximately normal; large samples help."],
            "limitation": "The dataset may not be a representative random sample of all Titanic passengers.",
        })
        results["tests"]["age_vs_30"] = item

    survivors = frame.loc[frame["Survived"] == 1, "Fare"].dropna()
    non_survivors = frame.loc[frame["Survived"] == 0, "Fare"].dropna()
    if len(survivors) >= 2 and len(non_survivors) >= 2:
        test = stats.ttest_ind(survivors, non_survivors, equal_var=False)
        item = _decision(test.pvalue)
        item.update({
            "status": "ok", "test": "Welch independent-samples t-test",
            "h0": "Mean fare is equal for survivors and non-survivors.",
            "h1": "Mean fare differs between survivors and non-survivors.",
            "statistic_name": "t", "statistic": float(test.statistic),
            "survivor_mean_fare": float(survivors.mean()),
            "non_survivor_mean_fare": float(non_survivors.mean()),
            "assumptions": ["The two groups are independent.", "Fare is numeric.", "Group means have approximately normal sampling distributions."],
            "limitation": "Welch's test handles unequal variances, but extreme fare outliers can affect means.",
        })
        results["tests"]["fare_by_survival"] = item

    results["tests"]["age_by_class"] = _welch_anova(frame, "Age")
    results["tests"]["fare_by_class"] = _welch_anova(frame, "Fare")

    for category in ("Sex", "Pclass"):
        table = pd.crosstab(frame[category], frame["Survived"])
        if table.shape[0] < 2 or table.shape[1] < 2:
            results["tests"][f"{category.lower()}_by_survival"] = {
                "status": "insufficient_data"
            }
            continue
        statistic, p_value, dof, expected = stats.chi2_contingency(table)
        item = _decision(p_value)
        item.update({
            "status": "ok", "test": "Chi-square test of independence",
            "h0": f"{category} and survival are independent.",
            "h1": f"{category} and survival are associated.",
            "statistic_name": "chi_square", "statistic": float(statistic),
            "degrees_freedom": int(dof),
            "expected_counts_minimum": float(expected.min()),
            "expected_counts_all_at_least_5": bool((expected >= 5).all()),
            "observed_table": table.to_dict(),
            "assumptions": ["Observations are independent.", "Categories are mutually exclusive.", "Expected cell counts should generally be at least 5."],
            "limitation": "A chi-square association does not show causation.",
        })
        results["tests"][f"{category.lower()}_by_survival"] = item

    results["limitations"] = [
        "The available Titanic CSV may not represent every passenger.",
        "Statistical association does not prove causation.",
        "Missing ages and fares reduce the sample size for tests using those variables.",
        "A p-value does not measure the size or practical importance of an effect.",
    ]
    return results
