
import matplotlib.pyplot as plt
import seaborn as sns


def create_histogram(df, column):
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(data=df, x=column, bins=30, kde=True, ax=ax)
    ax.set_title(f"Distribution of {column}")
    fig.tight_layout()
    return fig


def create_boxplot(df, column, group="survived"):
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=df, x=group, y=column, ax=ax)
    ax.set_title(f"{column} by {group}")
    fig.tight_layout()
    return fig


def create_bar_chart(df, column):
    fig, ax = plt.subplots(figsize=(9, 5))
    rates = df.groupby(column)["survived"].mean() * 100
    rates.plot(kind="bar", ax=ax, rot=0)
    ax.bar_label(ax.containers[0], fmt="%.2f%%")
    ax.set_title(f"Survival Rate by {column}")
    ax.set_ylabel("Survival Rate (%)")
    ax.set_ylim(0, 100)
    fig.tight_layout()
    return fig


def create_scatter_plot(df, x, y):
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(data=df, x=x, y=y,
                    hue="survived", style="survived", ax=ax)
    ax.set_title(f"Relationship Between {x} and {y}")
    fig.tight_layout()
    return fig


def create_heatmap(df):
    fig, ax = plt.subplots(figsize=(9, 7))
    numeric = df.select_dtypes(include="number")
    sns.heatmap(numeric.corr(), annot=True,
                cmap="coolwarm", fmt=".2f",
                vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    return fig
