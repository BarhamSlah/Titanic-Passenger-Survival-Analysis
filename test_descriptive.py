
import math
from data_loader import load_data

from descriptive_functions import (
    missing_values,
    descriptive_statistics,
    calculate_quartiles,
    detect_outliers,
    compare_survival,
    survival_rate
)

df = load_data()

# Test dataset
assert df.shape == (891, 15)
assert df["survived"].sum() == 342
print("Dataset test: PASSED")


# Test 1: Missing values
missing = missing_values(df)

assert len(missing) == 15
assert missing.loc["age", "Missing Values"] == 177
assert missing.loc["age", "Percentage (%)"] == 19.87
assert missing.loc["deck", "Missing Values"] == 688
assert missing.loc["deck", "Percentage (%)"] == 77.22
assert missing.loc["fare", "Missing Values"] == 0

print("Missing values test: PASSED")


# Test 2: Descriptive statistics
age = descriptive_statistics(df, "age")

assert age["Count"] == 714
assert round(age["Mean"], 2) == 29.70
assert age["Median"] == 28
assert age["Mode"] == [24.0]
assert age["Minimum"] == 0.42
assert age["Maximum"] == 80
assert round(age["Range"], 2) == 79.58
assert round(age["Variance"], 2) == 211.02
assert round(age["Standard Deviation"], 2) == 14.53

fare = descriptive_statistics(df, "fare")

assert fare["Count"] == 891
assert round(fare["Mean"], 2) == 32.20
assert fare["Median"] == 14.4542
assert round(fare["Variance"], 2) == 2469.44
assert round(fare["Standard Deviation"], 2) == 49.69

print("Descriptive statistics test: PASSED")


# Test 3: Quartiles and percentiles
quartiles = calculate_quartiles(df, "age")

assert math.isclose(quartiles["Q1"], 20.125)
assert quartiles["Q2"] == 28
assert quartiles["Q3"] == 38
assert math.isclose(quartiles["IQR"], 17.875)

assert (
    quartiles["10th Percentile"]
    <= quartiles["Q1"]
    <= quartiles["Q2"]
    <= quartiles["Q3"]
    <= quartiles["90th Percentile"]
)

print("Quartiles and percentiles test: PASSED")


# Test 4: Outlier detection
age_outliers = detect_outliers(df, "age")
fare_outliers = detect_outliers(df, "fare")

assert age_outliers["Number of Outliers"] == 11
assert fare_outliers["Number of Outliers"] == 116

assert math.isclose(age_outliers["Lower Bound"], -6.6875)
assert math.isclose(age_outliers["Upper Bound"], 64.8125)

for column, result in [
    ("age", age_outliers),
    ("fare", fare_outliers)
]:
    values = result["Outliers"][column]

    assert (
        (values < result["Lower Bound"]) |
        (values > result["Upper Bound"])
    ).all()

print("Outlier detection test: PASSED")


# Test 5: Survival comparison
comparison = compare_survival(df)

assert comparison.loc[0, ("age", "mean")] == 30.63
assert comparison.loc[1, ("age", "mean")] == 28.34

assert comparison.loc[0, ("age", "median")] == 28
assert comparison.loc[1, ("age", "median")] == 28

assert comparison.loc[0, ("fare", "mean")] == 22.12
assert comparison.loc[1, ("fare", "mean")] == 48.40

print("Survival comparison test: PASSED")


# Test 6: Survival rates by gender
gender = survival_rate(df, "sex")

assert gender.loc["female", "Total Passengers"] == 314
assert gender.loc["female", "Survivors"] == 233
assert gender.loc["female", "Survival Rate (%)"] == 74.20

assert gender.loc["male", "Total Passengers"] == 577
assert gender.loc["male", "Survivors"] == 109
assert gender.loc["male", "Survival Rate (%)"] == 18.89

print("Gender survival rate test: PASSED")


# Test 7: Survival rates by passenger class
classes = survival_rate(df, "pclass")

assert classes.loc[1, "Survival Rate (%)"] == 62.96
assert classes.loc[2, "Survival Rate (%)"] == 47.28
assert classes.loc[3, "Survival Rate (%)"] == 24.24

assert classes["Total Passengers"].sum() == 891
assert classes["Survivors"].sum() == 342

print("Passenger class survival rate test: PASSED")


print("\nAll statistical result tests passed successfully!")
