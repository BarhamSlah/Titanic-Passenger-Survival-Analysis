import matplotlib.pyplot as plt

from data_loader import load_data
from visualization_functions import (
    create_histogram,
    create_boxplot,
    create_bar_chart,
    create_scatter_plot,
    create_heatmap
)

df = load_data()

create_histogram(df, "age")
print("Histogram: PASSED")

create_boxplot(df, "fare")
print("Box Plot: PASSED")

create_bar_chart(df, "pclass")
print("Bar Chart: PASSED")

create_scatter_plot(df, "age", "fare")
print("Scatter Plot: PASSED")

create_heatmap(df)
print("Heatmap: PASSED")

print("\nAll visualization functions executed successfully!")

plt.show()