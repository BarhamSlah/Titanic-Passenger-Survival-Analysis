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

print("\n--- Missing Values ---")
print(missing_values(df))

print("\n--- Descriptive Statistics ---")
print(descriptive_statistics(df, "age"))

print("\n--- Quartiles ---")
print(calculate_quartiles(df, "age"))

print("\n--- Outliers ---")
print(detect_outliers(df, "age")["Number of Outliers"])

print("\n--- Survival Comparison ---")
print(compare_survival(df))

print("\n--- Survival by Gender ---")
print(survival_rate(df, "sex"))

print("\n--- Survival by Class ---")
print(survival_rate(df, "pclass"))

print("\nAll function calls completed successfully!")