
from data_loader import load_data

df = load_data()

# 1. Dataset dimensions
print("\n--- Dataset Dimensions ---")
print("Number of passengers:", df.shape[0])
print("Number of variables:", df.shape[1])

# 2. Dataset information
print("\n--- Dataset Information ---")
df.info()

# 3. Numerical variables
print("\n--- Numerical Variables ---")
print(df.select_dtypes(include="number").columns.tolist())

# 4. Categorical variables
print("\n--- Categorical Variables ---")
print(df.select_dtypes(exclude="number").columns.tolist())

# 5. Missing values
print("\n--- Missing Values ---")
print(df.isnull().sum())

# 6. Missing value percentages
print("\n--- Missing Value Percentages ---")
print((df.isnull().mean() * 100).round(2))

# 7. Duplicate rows
print("\n--- Duplicate Rows ---")
print(df.duplicated().sum())

# 8. Survival counts
print("\n--- Survival Counts ---")
print(df["survived"].value_counts())

# 9. Descriptive Statistics

print("\n--- Descriptive Statistics ---")

for column in ["age", "fare"]:
    data = df[column].dropna()

    print(f"\nStatistics for {column.upper()}")
    print("Count:", data.count())
    print("Mean:", round(data.mean(), 2))
    print("Median:", round(data.median(), 2))
    print("Mode:", data.mode().tolist())
    print("Minimum:", data.min())
    print("Maximum:", data.max())
    print("Range:", round(data.max() - data.min(), 2))
    print("Variance:", round(data.var(), 2))
    print("Standard Deviation:", round(data.std(), 2))

# 10. Quartiles, Percentiles and Outliers

print("\n--- Quartiles and Outliers ---")

for column in ["age", "fare"]:
    data = df[column].dropna()

    Q1 = data.quantile(0.25)
    Q2 = data.quantile(0.50)
    Q3 = data.quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = data[
        (data < lower_bound) |
        (data > upper_bound)
    ]

    print(f"\nResults for {column.upper()}")
    print("10th Percentile:", round(data.quantile(0.10), 2))
    print("Q1:", round(Q1, 2))
    print("Q2:", round(Q2, 2))
    print("Q3:", round(Q3, 2))
    print("90th Percentile:", round(data.quantile(0.90), 2))
    print("IQR:", round(IQR, 2))
    print("Lower Bound:", round(lower_bound, 2))
    print("Upper Bound:", round(upper_bound, 2))
    print("Number of Outliers:", len(outliers))

# 11. Compare Survivors and Non-Survivors

print("\n--- Survival Group Comparison ---")

comparison = df.groupby("survived")[["age", "fare"]].agg(
    ["count", "mean", "median", "std", "min", "max"]
)

print(comparison.round(2).to_string())


# 12. Survival Rate by Gender

print("\n--- Survival Rate by Gender ---")

gender_survival = df.groupby("sex")["survived"].agg(
    ["count", "sum", "mean"]
)

gender_survival.columns = [
    "Total Passengers", "Survivors", "Survival Rate"
]

gender_survival["Survival Rate"] *= 100

print(gender_survival.round(2))


# 13. Survival Rate by Passenger Class

print("\n--- Survival Rate by Passenger Class ---")

class_survival = df.groupby("pclass")["survived"].agg(
    ["count", "sum", "mean"]
)

class_survival.columns = [
    "Total Passengers", "Survivors", "Survival Rate"
]

class_survival["Survival Rate"] *= 100

print(class_survival.round(2))


# 14. Overall Survival Rate

print("\n--- Overall Survival Rate ---")

print(round(df["survived"].mean() * 100, 2), "%")
