
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from data_loader import load_data

df = load_data()

# Create a folder to store the graphs
output = Path("visualizations")
output.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Histogram - Passenger Age
plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="age", bins=30, kde=True)
plt.title("Distribution of Passenger Ages")
plt.xlabel("Age (Years)")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig(output / "histogram.png", dpi=300)
plt.close()

# 2. Box Plot - Fare by Survival
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="survived", y="fare")
plt.xticks([0, 1], ["Not Survived", "Survived"])
plt.title("Ticket Fare by Survival Status")
plt.xlabel("Survival Status")
plt.ylabel("Ticket Fare")
plt.tight_layout()
plt.savefig(output / "boxplot.png", dpi=300)
plt.close()

# 3. Bar Chart - Survival by Class
plt.figure(figsize=(9, 5))
rates = df.groupby("pclass")["survived"].mean() * 100
ax = rates.plot(kind="bar", rot=0)
ax.bar_label(ax.containers[0], fmt="%.2f%%")
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate (%)")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig(output / "bar_chart.png", dpi=300)
plt.close()

# 4. Scatter Plot - Age and Fare
plt.figure(figsize=(9, 5))
sns.scatterplot(
    data=df,
    x="age",
    y="fare",
    hue="alive",
    style="alive",
    alpha=0.6
)
plt.title("Relationship Between Age and Ticket Fare")
plt.xlabel("Age (Years)")
plt.ylabel("Ticket Fare")
plt.tight_layout()
plt.savefig(output / "scatter_plot.png", dpi=300)
plt.close()

# 5. Correlation Heatmap
plt.figure(figsize=(9, 7))
columns = [
    "survived", "pclass", "age",
    "sibsp", "parch", "fare"
]

correlation = df[columns].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)
plt.title("Titanic Correlation Heatmap")
plt.tight_layout()
plt.savefig(output / "heatmap.png", dpi=300)
plt.close()

print("All five visualizations created successfully!")
print("Check the visualizations folder.")

# 6. Age Distribution by Survival Status

plt.figure(figsize=(9, 5))

sns.boxplot(data=df, x="survived", y="age")

plt.xticks([0, 1], ["Not Survived", "Survived"])
plt.title("Passenger Age by Survival Status")
plt.xlabel("Survival Status")
plt.ylabel("Age (Years)")
plt.tight_layout()
plt.savefig(output / "age_survival.png", dpi=300)
plt.close()


# 7. Survival Rate by Gender

plt.figure(figsize=(9, 5))

rates = df.groupby("sex")["survived"].mean() * 100

ax = rates.plot(kind="bar", rot=0)
ax.bar_label(ax.containers[0], fmt="%.2f%%")

plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate (%)")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig(output / "gender_survival.png", dpi=300)
plt.close()

print("Additional visualizations created successfully!")
