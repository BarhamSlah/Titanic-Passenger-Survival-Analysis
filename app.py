from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Titanic Survival Analysis",
    page_icon="🚢",
    layout="wide",
)

DATA_PATH = Path("dataset/titanic.csv")

st.title("Titanic Passenger Survival Analysis")
st.caption("Interactive statistical analysis dashboard")

with st.sidebar:
    st.header("Dataset")
    uploaded_file = st.file_uploader("Upload the Titanic CSV file", type=["csv"])
    st.caption("You can also place the file at dataset/titanic.csv.")

@st.cache_data
def load_data(file):
    if file is not None:
        return pd.read_csv(file)
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None

try:
    df = load_data(uploaded_file)
except Exception as exc:
    df = None
    st.error(f"The dataset could not be loaded: {exc}")

if df is None:
    st.info("Upload the Titanic CSV file using the sidebar to activate the dataset preview.")
else:
    st.success(f"Dataset loaded: {len(df):,} rows and {len(df.columns):,} columns.")

tab1, tab2, tab3, tab4 = st.tabs([
    "Data Explorer",
    "Descriptive Statistics & Visuals",
    "Probability Calculator",
    "Hypothesis Testing Lab",
])

with tab1:
    st.header("Data Explorer")
    if df is None:
        st.info("Upload the dataset to use this tab.")
    else:
        st.subheader("Dataset preview")
        rows_to_show = st.slider(
            "Number of rows to display",
            min_value=5,
            max_value=max(5, min(100, len(df))),
            value=min(10, max(5, len(df))),
        )
        st.dataframe(df.head(rows_to_show), use_container_width=True)

        left, middle, right = st.columns(3)
        left.metric("Rows", f"{len(df):,}")
        middle.metric("Columns", f"{len(df.columns):,}")
        right.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

        st.subheader("Dataset summary")
        st.dataframe(
            pd.DataFrame({
                "Column": df.columns,
                "Data type": [str(dtype) for dtype in df.dtypes],
                "Missing values": [int(df[col].isna().sum()) for col in df.columns],
                "Unique values": [int(df[col].nunique(dropna=True)) for col in df.columns],
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Select a variable")
        selected_column = st.selectbox("Variable", list(df.columns))
        st.write(f"**Data type:** {df[selected_column].dtype}")
        st.write(f"**Missing values:** {int(df[selected_column].isna().sum())}")
        st.write(f"**Unique values:** {int(df[selected_column].nunique(dropna=True))}")
        st.dataframe(df[selected_column].value_counts(dropna=False).rename_axis(selected_column).reset_index(name="Count"),
                     use_container_width=True)

        st.subheader("Missing-value filter")
        missing_only = st.checkbox("Show rows with a missing value in the selected variable")
        if missing_only:
            st.dataframe(df[df[selected_column].isna()], use_container_width=True)
        else:
            st.caption("Select the checkbox to display rows with missing values.")

        st.subheader("Outlier filter")
        st.caption("Outlier detection rules and results will be connected from Member 1's analysis module.")
        numeric_columns = df.select_dtypes(include="number").columns.tolist()
        if numeric_columns:
            st.selectbox("Numeric variable for outlier review", numeric_columns, key="outlier_variable")
            st.info("Outlier results will appear here after Member 1's IQR analysis is integrated.")
        else:
            st.info("No numeric columns were found in this dataset.")

with tab2:
    st.header("Descriptive Statistics and Visualizations")
    st.write("This section is prepared for Member 1's descriptive-statistics and visualization functions.")
    if df is None:
        st.info("Upload the dataset to prepare this section.")
    else:
        numeric_columns = df.select_dtypes(include="number").columns.tolist()
        all_columns = df.columns.tolist()
        st.subheader("Visualization controls")
        chart_type = st.selectbox(
            "Visualization",
            ["Histogram", "Box Plot", "Bar Chart", "Scatter Plot", "Correlation Heatmap"],
        )
        if chart_type in ["Histogram", "Box Plot"]:
            st.selectbox("Variable", numeric_columns or all_columns, key="desc_single_variable")
        elif chart_type == "Bar Chart":
            st.selectbox("Category", all_columns, key="desc_bar_variable")
        elif chart_type == "Scatter Plot":
            col1, col2 = st.columns(2)
            col1.selectbox("X variable", numeric_columns or all_columns, key="desc_scatter_x")
            col2.selectbox("Y variable", numeric_columns or all_columns, key="desc_scatter_y")
        else:
            st.multiselect("Variables", numeric_columns, default=numeric_columns[:min(5, len(numeric_columns))],
                           key="desc_heatmap_variables")
        st.info("The controls are ready. Member 1's calculations and chart functions will be connected here when their module is available.")

with tab3:
    st.header("Probability Calculator")
    st.write("This section is prepared for Member 2's probability calculations.")
    if df is None:
        st.info("Upload the dataset to prepare this section.")
    else:
        probability_type = st.selectbox(
            "Choose a probability topic",
            [
                "Basic probability",
                "Complementary probability",
                "Joint probability",
                "Conditional probability",
                "Binomial distribution",
                "Normal distribution",
                "Expected value and variance",
            ],
        )
        st.subheader(probability_type)
        if probability_type in ["Basic probability", "Complementary probability"]:
            st.selectbox("Event variable", df.columns.tolist(), key="prob_basic_variable")
            st.text_input("Event value", placeholder="Example: 1 or female", key="prob_basic_value")
        elif probability_type == "Joint probability":
            c1, c2 = st.columns(2)
            c1.selectbox("First variable", df.columns.tolist(), key="prob_joint_col1")
            c1.text_input("First event value", key="prob_joint_val1")
            c2.selectbox("Second variable", df.columns.tolist(), key="prob_joint_col2")
            c2.text_input("Second event value", key="prob_joint_val2")
        elif probability_type == "Conditional probability":
            c1, c2 = st.columns(2)
            c1.selectbox("Event variable", df.columns.tolist(), key="prob_cond_event_col")
            c1.text_input("Event value", key="prob_cond_event_val")
            c2.selectbox("Condition variable", df.columns.tolist(), key="prob_cond_given_col")
            c2.text_input("Condition value", key="prob_cond_given_val")
        elif probability_type == "Binomial distribution":
            st.number_input("Number of trials (n)", min_value=1, value=10, step=1)
            st.number_input("Success probability (p)", min_value=0.0, max_value=1.0, value=0.5)
            st.number_input("Number of successes (k)", min_value=0, value=5, step=1)
        elif probability_type == "Normal distribution":
            numeric_columns = df.select_dtypes(include="number").columns.tolist()
            st.selectbox("Numeric variable", numeric_columns or df.columns.tolist(), key="prob_normal_variable")
            st.number_input("Value to evaluate", value=30.0)
        else:
            numeric_columns = df.select_dtypes(include="number").columns.tolist()
            st.selectbox("Numeric variable", numeric_columns or df.columns.tolist(), key="prob_ev_variable")
        st.info("Input controls are ready. Member 2's probability functions will be connected here when their module is available.")

with tab4:
    st.header("Hypothesis Testing Lab")
    st.write("This section is prepared for Member 3's inferential-statistics functions.")
    if df is None:
        st.info("Upload the dataset to prepare this section.")
    else:
        test_name = st.selectbox(
            "Choose a statistical test",
            [
                "One-Sample T-Test",
                "Independent Two-Sample T-Test",
                "One-Way ANOVA",
                "Chi-Square Test",
                "Pearson Correlation",
                "Spearman Correlation",
            ],
        )
        numeric_columns = df.select_dtypes(include="number").columns.tolist()
        all_columns = df.columns.tolist()
        st.subheader(test_name)
        if test_name == "One-Sample T-Test":
            st.selectbox("Numeric variable", numeric_columns or all_columns, key="test_one_var")
            st.number_input("Hypothesized mean", value=30.0)
        elif test_name == "Independent Two-Sample T-Test":
            st.selectbox("Numeric variable", numeric_columns or all_columns, key="test_two_numeric")
            st.selectbox("Group variable", all_columns, key="test_two_group")
        elif test_name == "One-Way ANOVA":
            st.selectbox("Numeric variable", numeric_columns or all_columns, key="test_anova_numeric")
            st.selectbox("Class/group variable", all_columns, key="test_anova_group")
        elif test_name == "Chi-Square Test":
            c1, c2 = st.columns(2)
            c1.selectbox("First categorical variable", all_columns, key="test_chi_col1")
            c2.selectbox("Second categorical variable", all_columns, key="test_chi_col2")
        else:
            c1, c2 = st.columns(2)
            c1.selectbox("First numeric variable", numeric_columns or all_columns, key="test_corr_col1")
            c2.selectbox("Second numeric variable", numeric_columns or all_columns, key="test_corr_col2")

        alpha = st.selectbox("Significance level (alpha)", [0.01, 0.05, 0.10], index=1)
        st.caption(f"Selected significance level: α = {alpha}")
        st.info("Test execution, p-values, and interpretations will be connected from Member 3's module when it is available.")

st.divider()
st.caption("Titanic Passenger Survival Analysis | Group project")
