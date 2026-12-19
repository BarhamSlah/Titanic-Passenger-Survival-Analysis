
# Descriptive Statistics Integration Guide

**Author:** Ramyar Ghazy  
**Project:** Titanic Passenger Survival Analysis  
**Purpose:** Integration of descriptive statistics and
visualizations into the Streamlit application.

## 1. Required Libraries

- pandas
- numpy
- matplotlib
- seaborn
- streamlit

Install the project dependencies using:

```bash
python -m pip install -r requirements.txt
```

## 2. Importing the Functions

```python
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from descriptive_functions import (
    missing_values,
    descriptive_statistics,
    calculate_quartiles,
    detect_outliers,
    compare_survival,
    survival_rate
)

from visualization_functions import (
    create_histogram,
    create_boxplot,
    create_bar_chart,
    create_scatter_plot,
    create_heatmap
)
```

## 3. Dataset Requirements

All functions accept a Pandas DataFrame.

Use the DataFrame already loaded by the Streamlit
application.

The main columns required for the examples are:

- age: Passenger age
- fare: Ticket fare
- survived: Survival status (0 or 1)
- pclass: Passenger class (1, 2 or 3)
- sex: Passenger gender

Make sure numerical columns contain numerical values
and the column names match the dataset.

## 4. Statistical Functions

| Function | Parameters | Return Value |
|---|---|---|
| missing_values | df | DataFrame |
| descriptive_statistics | df, column | Dictionary |
| calculate_quartiles | df, column | Dictionary |
| detect_outliers | df, column | Dictionary |
| compare_survival | df | DataFrame |
| survival_rate | df, column | DataFrame |

## 5. Displaying Statistical Results

### Missing Values

```python
st.subheader("Missing Values")
st.dataframe(missing_values(df))
```

### Descriptive Statistics

```python
st.subheader("Descriptive Statistics")

column = st.selectbox(
    "Select a numerical variable",
    ["age", "fare"]
)

stats = descriptive_statistics(df, column)

st.dataframe(
    pd.DataFrame(
        list(stats.items()),
        columns=["Statistic", "Value"]
    ).assign(
        Value=lambda table: table["Value"].astype(str)
    )
)
```

### Quartiles and Percentiles

```python
st.subheader("Quartiles and Percentiles")
st.write(calculate_quartiles(df, column))
```

### Outlier Detection

```python
st.subheader("Outlier Detection")

result = detect_outliers(df, column)

st.write("Lower Bound:", result["Lower Bound"])
st.write("Upper Bound:", result["Upper Bound"])

st.metric(
    "Number of Outliers",
    result["Number of Outliers"]
)

st.dataframe(result["Outliers"])
```

### Comparing Survival Groups

```python
st.subheader("Survival Comparison")
st.dataframe(compare_survival(df))
```

### Survival Rates

```python
st.subheader("Survival Rates")

group = st.selectbox(
    "Select a grouping variable",
    ["sex", "pclass"]
)

st.dataframe(survival_rate(df, group))
```

## 6. Visualization Functions

All visualization functions return Matplotlib Figure
objects.

| Function | Parameters | Return Value |
|---|---|---|
| create_histogram | df, column | Figure |
| create_boxplot | df, column, group | Figure |
| create_bar_chart | df, column | Figure |
| create_scatter_plot | df, x, y | Figure |
| create_heatmap | df | Figure |

## 7. Displaying Graphs in Streamlit

### Age Histogram

```python
st.subheader("Passenger Age Distribution")

fig = create_histogram(df, "age")
st.pyplot(fig)
plt.close(fig)
```

### Fare Boxplot

```python
st.subheader("Ticket Fare by Survival Status")

fig = create_boxplot(df, "fare", "survived")
st.pyplot(fig)
plt.close(fig)
```

### Survival Rate by Passenger Class

```python
st.subheader("Survival Rate by Passenger Class")

fig = create_bar_chart(df, "pclass")
st.pyplot(fig)
plt.close(fig)
```

### Age and Fare Scatter Plot

```python
st.subheader("Relationship Between Age and Fare")

fig = create_scatter_plot(df, "age", "fare")
st.pyplot(fig)
plt.close(fig)
```

### Correlation Heatmap

```python
st.subheader("Correlation Heatmap")

fig = create_heatmap(df)
st.pyplot(fig)
plt.close(fig)
```

## 8. Interactive Visualization Selector

Member 4 can optionally allow users to select which
graph they want to display.

```python
graph = st.selectbox(
    "Select a visualization",
    [
        "Age Histogram",
        "Fare Boxplot",
        "Survival by Class",
        "Age-Fare Scatter Plot",
        "Correlation Heatmap"
    ]
)

if graph == "Age Histogram":
    fig = create_histogram(df, "age")

elif graph == "Fare Boxplot":
    fig = create_boxplot(df, "fare", "survived")

elif graph == "Survival by Class":
    fig = create_bar_chart(df, "pclass")

elif graph == "Age-Fare Scatter Plot":
    fig = create_scatter_plot(df, "age", "fare")

else:
    fig = create_heatmap(df)

st.pyplot(fig)
plt.close(fig)
```

## 9. Saved Visualizations

The following PNG files are available inside the
visualizations directory:

- age_histogram.png
- fare_boxplot.png
- survival_by_class.png
- age_fare_scatter.png
- correlation_heatmap.png

These images can be displayed directly if required.

```python
st.image("visualizations/age_histogram.png")
```

The original visualization files are also preserved.

## 10. Testing and Validation

Run the statistical tests:

```bash
python test_descriptive.py
```

Run the visualization tests:

```bash
python test_visualizations.py
```

The tests verify:

- Dataset dimensions and survival counts
- Missing-value counts and percentages
- Descriptive statistics
- Quartiles and percentiles
- Outlier counts and boundaries
- Survival comparisons
- Survival rate percentages
- Histogram frequencies
- Boxplot medians
- Bar chart values
- Scatter plot observations
- Correlation coefficients
- PNG file existence and readability

All statistical and visualization result tests passed
locally using the Titanic dataset.

## 11. Integration Notes

- Reuse the DataFrame already loaded in app.py.
- Import functions instead of duplicating calculations.
- Use st.dataframe() for DataFrames.
- Use st.write() for dictionaries.
- Use st.metric() for important numerical results.
- Use st.pyplot(fig) to display Matplotlib figures.
- Close figures with plt.close(fig) after displaying.
- Validate uploaded datasets before calling functions.
- Handle missing columns and invalid data gracefully.
- The functions do not require changes to their source
  code for the provided integration examples.

## 12. Running the Application

After integrating the functions, launch Streamlit:

```bash
python -m streamlit run app.py
```

The application will be available in the browser at:

http://localhost:8501
