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


# ------------------------------------------------------------------
# 4. Conditional probability: P(S | class) = P(S and class) / P(class)
# ------------------------------------------------------------------
print("\n4) Conditional probability P(Survived | Pclass)")
for c in [1, 2, 3]:
    sub = df[df["pclass"] == c]
    p_joint = ((df["pclass"] == c) & (df["survived"] == 1)).mean()
    p_class = (df["pclass"] == c).mean()
    print(f"   Class {c}: {p_joint:.4f} / {p_class:.4f} = {p_joint / p_class:.4f}"
          f"  (check: {sub['survived'].mean():.4f})")

p_s_female = df[df["sex"] == "female"]["survived"].mean()
p_s_male = df[df["sex"] == "male"]["survived"].mean()
print(f"   P(S | Female) = {p_s_female:.4f},  P(S | Male) = {p_s_male:.4f}")

# ------------------------------------------------------------------
# 5. Binomial distribution: sample of n = 10 passengers, X = survivors
#    X ~ Binomial(n=10, p=P(Survived))
# ------------------------------------------------------------------
n = 10
p = p_survived
x = np.arange(0, n + 1)
pmf = stats.binom.pmf(x, n, p)
print(f"\n5) Binomial(n={n}, p={p:.4f})")
print(f"   P(X = 4)  = {stats.binom.pmf(4, n, p):.4f}")
print(f"   P(X >= 5) = {1 - stats.binom.cdf(4, n, p):.4f}")
print(f"   E[X] = n*p = {n * p:.3f},  Var[X] = n*p*(1-p) = {n * p * (1 - p):.3f}")

plt.figure(figsize=(7, 4))
plt.bar(x, pmf, edgecolor="black")
plt.title(f"Binomial distribution: survivors in a sample of {n} passengers")
plt.xlabel("Number of survivors (X)")
plt.ylabel("P(X = x)")
plt.tight_layout()
plt.show() 

# ------------------------------------------------------------------
# 6. Normal distribution of passenger ages
# ------------------------------------------------------------------
age = df["age"].dropna()
mu, sigma = age.mean(), age.std(ddof=1)
print(f"\n6) Age: mean = {mu:.2f}, std = {sigma:.2f}, n = {len(age)}")
print(f"   P(Age < 18)        = {stats.norm.cdf(18, mu, sigma):.4f} (normal model)"
      f" vs {(age < 18).mean():.4f} (real data)")
print(f"   P(20 < Age < 40)   = {stats.norm.cdf(40, mu, sigma) - stats.norm.cdf(20, mu, sigma):.4f}")
print(f"   Skewness = {age.skew():.3f}  (0 = perfectly symmetric)")
sh_stat, sh_p = stats.shapiro(age)
print(f"   Shapiro-Wilk test: W = {sh_stat:.4f}, p = {sh_p:.4g}")

plt.figure(figsize=(7, 4))
plt.hist(age, bins=25, density=True, edgecolor="black", alpha=0.6, label="Observed ages")
xs = np.linspace(age.min(), age.max(), 200)
plt.plot(xs, stats.norm.pdf(xs, mu, sigma), "r", lw=2, label="Normal curve")
plt.title("Passenger ages vs Normal distribution")
plt.xlabel("Age")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.show()

fig = plt.figure(figsize=(5, 5))
stats.probplot(age, dist="norm", plot=plt)
plt.title("Q-Q plot of passenger ages")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------------
# 7. Expected value and variance
#    E[X] = mean of the data, Var[X] = average squared distance from E[X]
# ------------------------------------------------------------------
fare = df["fare"]
e_fare, var_fare = fare.mean(), fare.var(ddof=0)       # population formulas
e_surv = df["survived"].mean()
var_surv = e_surv * (1 - e_surv)                       # Bernoulli: p(1-p)
print(f"\n7) Fare:     E[Fare] = {e_fare:.3f},  Var = {var_fare:.3f},  SD = {np.sqrt(var_fare):.3f}")
print(f"   Survival: E[S] = {e_surv:.4f},  Var = p(1-p) = {var_surv:.4f},"
      f"  check with data: {df['survived'].var(ddof=0):.4f}")
