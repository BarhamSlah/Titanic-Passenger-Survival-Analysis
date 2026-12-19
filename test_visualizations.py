
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.figure import Figure
from matplotlib.collections import PathCollection, QuadMesh

from data_loader import load_data

from visualization_functions import (
    create_histogram,
    create_boxplot,
    create_bar_chart,
    create_scatter_plot,
    create_heatmap
)

df = load_data()


# Test 1: Age histogram
fig = create_histogram(df, "age")
assert isinstance(fig, Figure)

ax = fig.axes[0]

assert ax.get_xlabel() == "age"
assert ax.get_title() == "Distribution of age"
assert len(ax.patches) == 30

total = sum(bar.get_height() for bar in ax.patches)

assert np.isclose(total, 714)

plt.close(fig)

print("Histogram test: PASSED")


# Test 2: Fare boxplot
fig = create_boxplot(df, "fare")
assert isinstance(fig, Figure)

ax = fig.axes[0]

assert ax.get_xlabel() == "survived"
assert ax.get_ylabel() == "fare"
assert len(ax.patches) == 2

medians = []

for line in ax.lines:
    x = line.get_xdata()
    y = line.get_ydata()

    if len(x) == 2 and len(y) == 2:
        if np.isclose(abs(x[1] - x[0]), 0.8):
            if np.isclose(y[0], y[1]):
                medians.append(y[0])

assert len(medians) == 2
assert np.allclose(medians, [10.5, 26.0])

plt.close(fig)

print("Boxplot test: PASSED")


# Test 3: Survival rate by class
fig = create_bar_chart(df, "pclass")
assert isinstance(fig, Figure)

ax = fig.axes[0]

heights = [bar.get_height() for bar in ax.patches]

assert len(heights) == 3

assert np.allclose(
    heights,
    [62.96, 47.28, 24.24],
    atol=0.01
)

assert ax.get_ylabel() == "Survival Rate (%)"
assert ax.get_ylim() == (0, 100)

plt.close(fig)

print("Bar chart test: PASSED")


# Test 4: Age and fare scatter plot
fig = create_scatter_plot(df, "age", "fare")
assert isinstance(fig, Figure)

ax = fig.axes[0]

assert ax.get_xlabel() == "age"
assert ax.get_ylabel() == "fare"

points = [
    collection.get_offsets()
    for collection in ax.collections
    if isinstance(collection, PathCollection)
    and len(collection.get_offsets()) > 0
]

actual = np.concatenate(points)

expected = df[["age", "fare"]].dropna().to_numpy()

assert len(actual) == 714
assert np.allclose(
    actual[np.lexsort(actual.T)],
    expected[np.lexsort(expected.T)]
)

plt.close(fig)

print("Scatter plot test: PASSED")


# Test 5: Correlation heatmap
fig = create_heatmap(df)
assert isinstance(fig, Figure)

ax = fig.axes[0]

expected = df.select_dtypes(
    include="number"
).corr()

mesh = next(
    item for item in ax.collections
    if isinstance(item, QuadMesh)
)

actual = np.asarray(
    mesh.get_array()
).reshape(expected.shape)

assert actual.shape == expected.shape

assert np.allclose(
    actual,
    expected.to_numpy(),
    equal_nan=True
)

assert np.allclose(np.diag(actual), 1)

assert round(expected.loc["age", "fare"], 2) == 0.10
assert round(expected.loc["survived", "fare"], 2) == 0.26
assert round(expected.loc["survived", "pclass"], 2) == -0.34

plt.close(fig)

print("Heatmap test: PASSED")


# Test 6: Saved PNG files
folder = Path(__file__).resolve().parent / "visualizations"

required_files = [
    "age_histogram.png",
    "fare_boxplot.png",
    "survival_by_class.png",
    "age_fare_scatter.png",
    "correlation_heatmap.png"
]

for filename in required_files:
    path = folder / filename

    assert path.is_file(), f"Missing file: {filename}"

    with path.open("rb") as file:
        assert file.read(8) == b"\x89PNG\r\n\x1a\n"

    image = plt.imread(path)

    assert image.size > 0
    assert image.shape[0] > 0
    assert image.shape[1] > 0

    print(f"{filename}: PASSED")


print("\nAll visualization result tests passed successfully!")
