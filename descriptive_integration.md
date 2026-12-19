
# Descriptive Statistics Integration Guide

Author: Ramyar Ghazy

## Reusable Statistical Functions

Import the following functions from descriptive_functions.py:

- missing_values(df)
- descriptive_statistics(df, column)
- calculate_quartiles(df, column)
- detect_outliers(df, column)
- compare_survival(df)
- survival_rate(df, column)

## Reusable Visualization Functions

Import the following functions from visualization_functions.py:

- create_histogram(df, column)
- create_boxplot(df, column, group)
- create_bar_chart(df, column)
- create_scatter_plot(df, x, y)
- create_heatmap(df)

## Streamlit Integration Example

```python
import streamlit as st
import matplotlib.pyplot as plt
from descriptive_functions import descriptive_statistics
from visualization_functions import create_histogram

st.write(descriptive_statistics(df, "age"))

fig = create_histogram(df, "age")
st.pyplot(fig)
plt.close(fig)
```

All functions accept a Pandas DataFrame and return results
that can be displayed directly in the Streamlit application.

The statistical and visualization functions have been
tested locally using the Titanic dataset.
