"""
Member 2 - Probability
Titanic Passenger Survival Analysis (Probability and Statistics project)
Each section = one requirement of the project. Run top to bottom.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ------------------------------------------------------------------
# 0. Load data (Kaggle CSV in dataset/ folder, or seaborn as fallback)
# ------------------------------------------------------------------
try:
    df = pd.read_csv("dataset/titanic.csv")
except FileNotFoundError:
    import seaborn as sns
    df = sns.load_dataset("titanic")
df.columns = df.columns.str.lower()            # Kaggle uses Survived, Pclass ...
df["sex"] = df["sex"].str.lower()
N = len(df)
print("Passengers:", N)

# ------------------------------------------------------------------
# 1. Basic probability: P(Survived)
# ------------------------------------------------------------------
p_survived = df["survived"].mean()             # survivors / total
print(f"\n1) P(Survived) = {df['survived'].sum()}/{N} = {p_survived:.4f}")

# ------------------------------------------------------------------
# 2. Complementary probability: P(not S) = 1 - P(S)
# ------------------------------------------------------------------
p_not_survived = 1 - p_survived
print(f"2) P(Not survived) = 1 - {p_survived:.4f} = {p_not_survived:.4f}")

# ------------------------------------------------------------------
# 3. Joint probability: P(Female AND Survived)
# ------------------------------------------------------------------
p_female_and_surv = ((df["sex"] == "female") & (df["survived"] == 1)).mean()
print(f"3) P(Female and Survived) = {p_female_and_surv:.4f}")
