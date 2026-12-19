
import pandas as pd


# Missing values and percentages
def missing_values(df):
    return pd.DataFrame({
        "Missing Values": df.isnull().sum(),
        "Percentage (%)": df.isnull().mean() * 100
    }).round(2)


# Descriptive statistics
def descriptive_statistics(df, column):
    data = df[column].dropna()

    return {
        "Count": data.count(),
        "Mean": data.mean(),
        "Median": data.median(),
        "Mode": data.mode().tolist(),
        "Minimum": data.min(),
        "Maximum": data.max(),
        "Range": data.max() - data.min(),
        "Variance": data.var(),
        "Standard Deviation": data.std()
    }


# Quartiles and percentiles
def calculate_quartiles(df, column):
    data = df[column].dropna()

    q1 = data.quantile(0.25)
    q3 = data.quantile(0.75)

    return {
        "10th Percentile": data.quantile(0.10),
        "Q1": q1,
        "Q2": data.median(),
        "Q3": q3,
        "90th Percentile": data.quantile(0.90),
        "IQR": q3 - q1
    }


# Detect outliers using IQR
def detect_outliers(df, column):
    data = df[column].dropna()

    q1 = data.quantile(0.25)
    q3 = data.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = df[
        (df[column] < lower) |
        (df[column] > upper)
    ]

    return {
        "Lower Bound": lower,
        "Upper Bound": upper,
        "Number of Outliers": len(outliers),
        "Outliers": outliers
    }


# Compare survivors and non-survivors
def compare_survival(df):
    return df.groupby("survived")[["age", "fare"]].agg(
        ["count", "mean", "median", "std", "min", "max"]
    ).round(2)


# Calculate survival rate by a selected variable
def survival_rate(df, column):
    result = df.groupby(column)["survived"].agg(
        ["count", "sum", "mean"]
    )

    result.columns = [
        "Total Passengers",
        "Survivors",
        "Survival Rate (%)"
    ]

    result["Survival Rate (%)"] *= 100

    return result.round(2)
