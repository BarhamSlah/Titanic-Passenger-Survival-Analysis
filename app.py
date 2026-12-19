import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from scipy import stats


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Titanic Survival Analysis",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM PROFESSIONAL DESIGN
# =========================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #07111f 0%,
        #101d33 50%,
        #0b1424 100%
    );
    color: #e8f0fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

h1 {
    color: #ffffff !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2 {
    color: #60c7ff !important;
    font-weight: 700 !important;
}

h3 {
    color: #9bdcff !important;
    font-weight: 650 !important;
}

p, label, li {
    color: #d5e3f5 !important;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #101f35,
        #091426
    );
    border-right: 1px solid #263d5c;
}

div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #172c49,
        #102139
    );
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #294b70;
    box-shadow: 0 5px 20px rgba(0,0,0,0.25);
    transition: 0.3s ease;
}

div[data-testid="stMetric"]:hover {
    border-color: #38bdf8;
    transform: translateY(-3px);
}

div[data-testid="stMetricLabel"] {
    color: #9bb9d8 !important;
}

div[data-testid="stMetricValue"] {
    color: #5ccaff !important;
    font-weight: 800 !important;
}

button[data-baseweb="tab"] {
    color: #b8cce4 !important;
    font-weight: 650 !important;
    background: transparent !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #60c7ff !important;
    border-bottom: 3px solid #38bdf8 !important;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #172b45 !important;
    border: 1px solid #345474 !important;
    border-radius: 10px !important;
}

input {
    color: white !important;
}

.stButton > button {
    background: linear-gradient(
        90deg,
        #087dbb,
        #2563eb
    );
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 700;
    transition: 0.3s ease;
}

.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #159bdc,
        #3b82f6
    );
    box-shadow: 0 4px 18px rgba(56,189,248,0.3);
}

div[data-testid="stDataFrame"] {
    border: 1px solid #294563;
    border-radius: 12px;
    overflow: hidden;
}

details {
    background: #142740;
    border: 1px solid #294563;
    border-radius: 12px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

hr {
    border-color: #294563 !important;
}

.stCaption {
    color: #8ba9c9 !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

@st.cache_data
def load_titanic():

    possible_paths = [
        "dataset/titanic.csv",
        "data/titanic.csv",
        "titanic.csv"
    ]

    for path in possible_paths:
        try:
            return pd.read_csv(path)

        except (FileNotFoundError, OSError, pd.errors.EmptyDataError):
            continue

    return sns.load_dataset("titanic")


def prepare_data(data):

    data = data.copy()

    data.columns = [
        str(column).strip()
        for column in data.columns
    ]

    aliases = {
        "survived": ["Survived", "Survival"],
        "sex": ["Sex", "gender", "Gender"],
        "age": ["Age"],
        "pclass": ["Pclass", "class", "Class"],
        "fare": ["Fare", "ticket_fare", "Ticket_Fare"],
        "embarked": ["Embarked", "port", "Port"],
        "sibsp": ["SibSp"],
        "parch": ["Parch"]
    }

    rename = {}

    for standard, choices in aliases.items():

        if standard in data.columns:
            continue

        for choice in choices:

            if choice in data.columns:
                rename[choice] = standard
                break

    data = data.rename(columns=rename)

    if "survived" in data.columns:

        data["survived"] = pd.to_numeric(
            data["survived"],
            errors="coerce"
        )

    return data


def p_value_interpretation(p_value, alpha):

    if pd.isna(p_value):
        return "The test could not produce a valid p-value."

    if p_value < alpha:

        return (
            f"p-value ({p_value:.4f}) is below "
            f"alpha ({alpha}). Reject the null hypothesis."
        )

    return (
        f"p-value ({p_value:.4f}) is greater than or equal "
        f"to alpha ({alpha}). Do not reject the null hypothesis."
    )


def show_plot(fig):

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# =========================================================
# LOAD DATASET
# =========================================================

st.sidebar.title("Titanic Dashboard")
st.sidebar.caption("Passenger Survival Analysis")

try:

    df = prepare_data(load_titanic())

    if df.empty:
        st.error("The Titanic dataset is empty.")
        st.stop()

    st.sidebar.success("Titanic dataset loaded.")

except Exception as error:

    st.error(f"Could not load the Titanic dataset: {error}")

    st.info(
        "Place your Titanic CSV file inside "
        "dataset/titanic.csv, data/titanic.csv, "
        "or the same folder as app.py."
    )

    st.stop()


numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

categorical_columns = df.select_dtypes(
    exclude=np.number
).columns.tolist()


if "survived" in df.columns:

    survival_rate = df["survived"].mean()

    survivors = int(
        (df["survived"] == 1).sum()
    )

    non_survivors = int(
        (df["survived"] == 0).sum()
    )

else:

    survival_rate = np.nan
    survivors = 0
    non_survivors = 0


# =========================================================
# MAIN HEADER
# =========================================================

st.title("🚢 Titanic Passenger Survival Analysis")

st.markdown(
    "An interactive statistical dashboard exploring "
    "passenger data, descriptive statistics, probability, "
    "and hypothesis testing."
)

st.divider()


# =========================================================
# DASHBOARD METRICS
# =========================================================

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Total Passengers",
    f"{len(df):,}"
)

m2.metric(
    "Survivors",
    f"{survivors:,}"
)

m3.metric(
    "Non-survivors",
    f"{non_survivors:,}"
)

m4.metric(
    "Survival Rate",
    f"{survival_rate:.1%}"
    if not pd.isna(survival_rate)
    else "N/A"
)


st.sidebar.markdown("---")

st.sidebar.write(
    "**Dataset shape:**",
    f"{df.shape[0]} rows × {df.shape[1]} columns"
)

st.sidebar.write(
    "**Missing values:**",
    f"{int(df.isna().sum().sum()):,}"
)


# =========================================================
# MAIN TABS
# =========================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📁 Data Explorer",
    "📊 Descriptive Statistics & Visuals",
    "🎲 Probability Calculator",
    "🧪 Hypothesis Testing Lab"
])


# =========================================================
# TAB 1: DATA EXPLORER
# =========================================================

with tab1:

    st.header("Data Explorer")

    st.write(
        "Explore the Titanic dataset, inspect variables, "
        "and identify missing values."
    )

    with st.expander("Dataset Preview", expanded=True):

        rows_to_show = st.slider(
            "Number of rows to display",
            min_value=1,
            max_value=min(100, len(df)),
            value=min(10, len(df))
        )

        st.dataframe(
            df.head(rows_to_show),
            use_container_width=True
        )

    st.subheader("Dataset Information")

    info1, info2, info3 = st.columns(3)

    info1.metric("Rows", len(df))

    info2.metric("Columns", len(df.columns))

    info3.metric(
        "Duplicate Rows",
        int(df.duplicated().sum())
    )

    st.subheader("Variable Summary")

    summary = pd.DataFrame({

        "Data Type": df.dtypes.astype(str),

        "Non-Null Values": df.notna().sum(),

        "Missing Values": df.isna().sum(),

        "Unique Values": df.nunique(dropna=True)

    })

    st.dataframe(
        summary,
        use_container_width=True
    )

    st.subheader("Missing Values")

    missing = df.isna().sum().sort_values(
        ascending=False
    )

    missing = missing[missing > 0]

    if missing.empty:

        st.success(
            "There are no missing values in this dataset."
        )

    else:

        missing_df = missing.reset_index()

        missing_df.columns = [
            "Variable",
            "Missing Values"
        ]

        st.dataframe(
            missing_df,
            use_container_width=True
        )

        fig, ax = plt.subplots(figsize=(9, 4))

        missing.sort_values().plot(
            kind="barh",
            ax=ax
        )

        ax.set_title("Missing Values by Variable")

        ax.set_xlabel("Number of Missing Values")

        show_plot(fig)

    st.subheader("Filter the Data")

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:

        if numeric_columns:

            selected_numeric = st.selectbox(
                "Choose a numeric variable",
                numeric_columns,
                key="explorer_numeric"
            )

            numeric_series = pd.to_numeric(
                df[selected_numeric],
                errors="coerce"
            )

            minimum = (
                float(numeric_series.min())
                if numeric_series.notna().any()
                else 0.0
            )

            maximum = (
                float(numeric_series.max())
                if numeric_series.notna().any()
                else 1.0
            )

            if minimum < maximum:

                selected_range = st.slider(
                    "Select value range",
                    min_value=minimum,
                    max_value=maximum,
                    value=(minimum, maximum),
                    key="numeric_range"
                )

                filtered = df[
                    numeric_series.between(
                        selected_range[0],
                        selected_range[1]
                    )
                ]

            else:

                filtered = df.copy()

        else:

            filtered = df.copy()

            st.info("No numeric variables are available.")

    with filter_col2:

        if categorical_columns:

            selected_category = st.selectbox(
                "Choose a categorical variable",
                ["None"] + categorical_columns,
                key="explorer_category"
            )

            if selected_category != "None":

                options = sorted(
                    df[selected_category]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                selected_values = st.multiselect(
                    "Choose category values",
                    options,
                    default=options,
                    key="category_values"
                )

                filtered = filtered[
                    filtered[selected_category]
                    .astype(str)
                    .isin(selected_values)
                ]

    st.write(
        f"Filtered dataset: **{len(filtered)} rows**"
    )

    st.dataframe(
        filtered,
        use_container_width=True
    )

    st.subheader("Outlier Detection (IQR Method)")

    if numeric_columns:

        outlier_col = st.selectbox(
            "Select a numeric variable",
            numeric_columns,
            key="outlier_column"
        )

        values = pd.to_numeric(
            df[outlier_col],
            errors="coerce"
        ).dropna()

        if len(values) >= 4:

            q1 = values.quantile(0.25)

            q3 = values.quantile(0.75)

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr

            upper = q3 + 1.5 * iqr

            outliers = values[
                (values < lower) | (values > upper)
            ]

            a, b, c = st.columns(3)

            a.metric("Lower Bound", f"{lower:.2f}")

            b.metric("Upper Bound", f"{upper:.2f}")

            c.metric("Detected Outliers", len(outliers))

        else:

            st.info(
                "There are not enough valid values "
                "to detect outliers."
            )


# =========================================================
# TAB 2: DESCRIPTIVE STATISTICS AND VISUALS
# =========================================================

with tab2:

    st.header("Descriptive Statistics & Visualizations")

    st.write(
        "Summarize the dataset and explore relationships "
        "between variables."
    )

    if numeric_columns:

        selected_desc = st.multiselect(
            "Choose numeric variables",
            numeric_columns,
            default=numeric_columns[:min(5, len(numeric_columns))]
        )

        if selected_desc:

            st.dataframe(
                df[selected_desc].describe().T,
                use_container_width=True
            )

        else:

            st.info("Select at least one numeric variable.")

    if "survived" in df.columns:

        st.subheader("Survival Group Comparison")

        numeric_for_group = [
            c for c in numeric_columns
            if c != "survived"
        ]

        if numeric_for_group:

            group_variable = st.selectbox(
                "Choose a variable to compare by survival",
                numeric_for_group,
                key="group_variable"
            )

            group_table = df.groupby(
                "survived"
            )[group_variable].agg(
                ["count", "mean", "median", "std"]
            )

            group_table.index = [
                "Did not survive" if i == 0 else "Survived"
                for i in group_table.index
            ]

            st.dataframe(
                group_table,
                use_container_width=True
            )

    st.subheader("Create a Visualization")

    chart_type = st.selectbox(
        "Choose chart type",
        [
            "Histogram",
            "Box Plot",
            "Bar Chart",
            "Scatter Plot",
            "Correlation Heatmap"
        ]
    )

    # HISTOGRAM

    if chart_type == "Histogram":

        if numeric_columns:

            x = st.selectbox(
                "Select variable",
                numeric_columns,
                key="hist_x"
            )

            bins = st.slider(
                "Number of bins",
                5,
                60,
                20
            )

            fig, ax = plt.subplots(figsize=(9, 4))

            sns.histplot(
                df[x].dropna(),
                bins=bins,
                kde=True,
                ax=ax
            )

            ax.set_title(f"Distribution of {x}")

            show_plot(fig)

        else:

            st.info("No numeric variables are available.")

    # BOX PLOT

    elif chart_type == "Box Plot":

        if numeric_columns:

            y = st.selectbox(
                "Select numeric variable",
                numeric_columns,
                key="box_y"
            )

            x_choice = "None"

            if categorical_columns:

                x_choice = st.selectbox(
                    "Group by (optional)",
                    ["None"] + categorical_columns,
                    key="box_group"
                )

            fig, ax = plt.subplots(figsize=(9, 4))

            if x_choice == "None":

                sns.boxplot(
                    y=df[y],
                    ax=ax
                )

            else:

                sns.boxplot(
                    data=df,
                    x=x_choice,
                    y=y,
                    ax=ax
                )

                ax.tick_params(
                    axis="x",
                    rotation=30
                )

            ax.set_title(f"Box Plot of {y}")

            show_plot(fig)

        else:

            st.info("No numeric variables are available.")

    # BAR CHART

    elif chart_type == "Bar Chart":

        if categorical_columns:

            bar_col = st.selectbox(
                "Select categorical variable",
                categorical_columns,
                key="bar_col"
            )

            counts = (
                df[bar_col]
                .astype(str)
                .value_counts()
                .head(20)
            )

            fig, ax = plt.subplots(figsize=(9, 4))

            counts.plot(
                kind="bar",
                ax=ax
            )

            ax.set_title(f"Counts of {bar_col}")

            ax.set_ylabel("Count")

            ax.tick_params(
                axis="x",
                rotation=30
            )

            show_plot(fig)

        else:

            st.info("No categorical variables are available.")

    # SCATTER PLOT

    elif chart_type == "Scatter Plot":

        if len(numeric_columns) >= 2:

            x_col, y_col = st.columns(2)

            with x_col:

                x = st.selectbox(
                    "X-axis",
                    numeric_columns,
                    key="scatter_x"
                )

            with y_col:

                y_options = [
                    c for c in numeric_columns
                    if c != x
                ]

                y = st.selectbox(
                    "Y-axis",
                    y_options,
                    key="scatter_y"
                )

            fig, ax = plt.subplots(figsize=(9, 4))

            sns.scatterplot(
                data=df,
                x=x,
                y=y,
                hue="survived"
                if "survived" in df.columns
                else None,
                ax=ax
            )

            ax.set_title(f"{y} vs {x}")

            show_plot(fig)

        else:

            st.info(
                "At least two numeric variables are required."
            )

    # CORRELATION HEATMAP

    elif chart_type == "Correlation Heatmap":

        if len(numeric_columns) >= 2:

            corr = df[numeric_columns].corr(
                numeric_only=True
            )

            fig, ax = plt.subplots(figsize=(10, 6))

            sns.heatmap(
                corr,
                annot=True,
                cmap="coolwarm",
                center=0,
                fmt=".2f",
                ax=ax
            )

            ax.set_title("Correlation Heatmap")

            show_plot(fig)

        else:

            st.info(
                "At least two numeric variables are required."
            )

    # SURVIVAL RATES BY CATEGORY

    if "survived" in df.columns:

        st.subheader("Survival Rates by Category")

        possible_groups = [
            c for c in categorical_columns
            if c != "survived"
        ]

        if possible_groups:

            group_col = st.selectbox(
                "Choose a category",
                possible_groups,
                key="survival_group"
            )

            rate_table = df.groupby(
                group_col,
                dropna=False
            )["survived"].mean().sort_values(
                ascending=False
            )

            st.dataframe(
                (rate_table * 100).rename(
                    "Survival Rate (%)"
                ).to_frame(),
                use_container_width=True
            )

            fig, ax = plt.subplots(figsize=(9, 4))

            (rate_table * 100).plot(
                kind="bar",
                ax=ax
            )

            ax.set_ylabel("Survival Rate (%)")

            ax.set_title(
                f"Survival Rate by {group_col}"
            )

            ax.tick_params(
                axis="x",
                rotation=30
            )

            show_plot(fig)


# =========================================================
# TAB 3: PROBABILITY CALCULATOR
# =========================================================

with tab3:

    st.header("Probability Calculator")

    st.write(
        "Calculate basic, conditional, joint, binomial, "
        "and normal probabilities."
    )

    # BASIC PROBABILITY

    if "survived" in df.columns:

        st.subheader("Basic Probability")

        p_survive = df["survived"].dropna().eq(1).mean()

        p_not_survive = 1 - p_survive

        p1, p2 = st.columns(2)

        p1.metric(
            "P(Survived)",
            f"{p_survive:.4f}"
        )

        p2.metric(
            "P(Did not survive)",
            f"{p_not_survive:.4f}"
        )

        st.caption(
            "Complement rule: P(not A) = 1 − P(A)."
        )

    # CONDITIONAL AND JOINT PROBABILITY

    st.subheader("Conditional and Joint Probability")

    possible_categories = [
        c for c in categorical_columns
        if c != "survived"
    ]

    if "survived" in df.columns and possible_categories:

        condition_col = st.selectbox(
            "Choose a categorical variable",
            possible_categories,
            key="prob_condition_col"
        )

        categories = sorted(
            df[condition_col]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        if categories:

            chosen_category = st.selectbox(
                "Choose a category value",
                categories,
                key="prob_category"
            )

            subset = df[
                df[condition_col].astype(str)
                == chosen_category
            ]

            joint = (
                (
                    df[condition_col].astype(str)
                    == chosen_category
                )
                & (df["survived"] == 1)
            ).mean()

            conditional = (
                subset["survived"].eq(1).mean()
                if len(subset)
                else np.nan
            )

            c1, c2 = st.columns(2)

            c1.metric(
                "Joint Probability",
                f"{joint:.4f}"
            )

            c2.metric(
                "Conditional Survival Probability",
                f"{conditional:.4f}"
                if not pd.isna(conditional)
                else "N/A"
            )

            st.caption(
                f"Joint: P({condition_col} = {chosen_category} "
                "and survived). "
                f"Conditional: P(survived | {condition_col} "
                f"= {chosen_category})."
            )

    # BINOMIAL DISTRIBUTION

    st.subheader("Binomial Probability")

    st.write(
        "Use the binomial distribution for a fixed "
        "number of independent trials."
    )

    n = st.number_input(
        "Number of trials (n)",
        min_value=1,
        max_value=1000,
        value=10
    )

    probability = st.number_input(
        "Probability of success (p)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05
    )

    k = st.number_input(
        "Number of successes (k)",
        min_value=0,
        max_value=int(n),
        value=min(5, int(n))
    )

    binom_probability = stats.binom.pmf(
        int(k),
        int(n),
        probability
    )

    st.metric(
        f"P(X = {int(k)})",
        f"{binom_probability:.6f}"
    )

    x_values = np.arange(0, int(n) + 1)

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.bar(
        x_values,
        stats.binom.pmf(
            x_values,
            int(n),
            probability
        )
    )

    ax.set_xlabel("Number of Successes")

    ax.set_ylabel("Probability")

    ax.set_title("Binomial Distribution")

    show_plot(fig)

    # NORMAL DISTRIBUTION

    st.subheader("Normal Distribution")

    if numeric_columns:

        normal_col = st.selectbox(
            "Choose a numeric variable",
            numeric_columns,
            key="normal_variable"
        )

        values = pd.to_numeric(
            df[normal_col],
            errors="coerce"
        ).dropna()

        if len(values) >= 2 and values.std(ddof=1) > 0:

            mean = float(values.mean())

            std = float(values.std(ddof=1))

            st.write(
                f"Dataset mean = **{mean:.3f}**, "
                f"standard deviation = **{std:.3f}**."
            )

            lower_bound = st.number_input(
                "Lower bound",
                value=float(mean - std),
                key="normal_lower"
            )

            upper_bound = st.number_input(
                "Upper bound",
                value=float(mean + std),
                key="normal_upper"
            )

            if lower_bound <= upper_bound:

                probability_between = (
                    stats.norm.cdf(
                        upper_bound,
                        mean,
                        std
                    )
                    -
                    stats.norm.cdf(
                        lower_bound,
                        mean,
                        std
                    )
                )

                st.metric(
                    "Normal-model probability between bounds",
                    f"{probability_between:.4f}"
                )

                st.caption(
                    "This is a normal-distribution model "
                    "using the selected variable's sample "
                    "mean and standard deviation."
                )

            else:

                st.warning(
                    "The lower bound must be less than "
                    "or equal to the upper bound."
                )

        else:

            st.info(
                "This variable does not have enough "
                "variation for a normal model."
            )

    # EXPECTED VALUE AND VARIANCE

    st.subheader("Expected Value and Variance")

    if numeric_columns:

        expected_col = st.selectbox(
            "Select a numeric variable",
            numeric_columns,
            key="expected_variable"
        )

        values = pd.to_numeric(
            df[expected_col],
            errors="coerce"
        ).dropna()

        if len(values):

            e1, e2 = st.columns(2)

            e1.metric(
                "Mean (Expected Value)",
                f"{values.mean():.4f}"
            )

            e2.metric(
                "Variance",
                f"{values.var():.4f}"
            )


# =========================================================
# TAB 4: HYPOTHESIS TESTING LAB
# =========================================================

with tab4:

    st.header("Hypothesis Testing Lab")

    st.write(
        "Run common statistical tests and interpret "
        "their p-values."
    )

    alpha = st.selectbox(
        "Choose significance level (alpha)",
        [0.01, 0.05, 0.10],
        index=1,
        format_func=lambda value: f"{value:.2f}"
    )

    st.caption(
        "If p-value < alpha, the result is statistically "
        "significant and we reject the null hypothesis."
    )

    # CONFIDENCE INTERVAL

    st.subheader("Confidence Interval for a Mean")

    if numeric_columns:

        ci_col = st.selectbox(
            "Choose a numeric variable",
            numeric_columns,
            key="ci_variable"
        )

        ci_values = pd.to_numeric(
            df[ci_col],
            errors="coerce"
        ).dropna()

        if len(ci_values) >= 2:

            confidence = 1 - alpha

            mean = ci_values.mean()

            sem = stats.sem(ci_values)

            margin = (
                stats.t.ppf(
                    1 - alpha / 2,
                    len(ci_values) - 1
                )
                * sem
            )

            ci1, ci2, ci3 = st.columns(3)

            ci1.metric(
                "Sample Mean",
                f"{mean:.4f}"
            )

            ci2.metric(
                "Lower Bound",
                f"{mean - margin:.4f}"
            )

            ci3.metric(
                "Upper Bound",
                f"{mean + margin:.4f}"
            )

            st.caption(
                f"{confidence:.0%} confidence interval "
                "for the population mean."
            )

    # ONE-SAMPLE T-TEST

    st.subheader("One-Sample T-Test")

    if numeric_columns:

        one_col = st.selectbox(
            "Select a variable",
            numeric_columns,
            key="one_sample_variable"
        )

        one_values = pd.to_numeric(
            df[one_col],
            errors="coerce"
        ).dropna()

        if len(one_values) >= 2:

            default_mu = float(one_values.mean())

            population_mean = st.number_input(
                "Hypothesized population mean",
                value=float(round(default_mu, 2)),
                key="population_mean"
            )

            t_stat, p_val = stats.ttest_1samp(
                one_values,
                population_mean
            )

            st.write(
                f"t-statistic: **{t_stat:.4f}**"
            )

            st.write(
                f"p-value: **{p_val:.6f}**"
            )

            st.info(
                p_value_interpretation(p_val, alpha)
            )

    # INDEPENDENT T-TEST

    st.subheader("Independent Samples T-Test")

    if "survived" in df.columns:

        test_numeric = [
            c for c in numeric_columns
            if c != "survived"
        ]

        if test_numeric:

            ttest_col = st.selectbox(
                "Numeric variable to compare",
                test_numeric,
                key="independent_variable"
            )

            group0 = pd.to_numeric(
                df.loc[
                    df["survived"] == 0,
                    ttest_col
                ],
                errors="coerce"
            ).dropna()

            group1 = pd.to_numeric(
                df.loc[
                    df["survived"] == 1,
                    ttest_col
                ],
                errors="coerce"
            ).dropna()

            if len(group0) >= 2 and len(group1) >= 2:

                t_stat, p_val = stats.ttest_ind(
                    group0,
                    group1,
                    equal_var=False
                )

                st.write(
                    f"t-statistic: **{t_stat:.4f}**"
                )

                st.write(
                    f"p-value: **{p_val:.6f}**"
                )

                st.info(
                    p_value_interpretation(p_val, alpha)
                )

                st.caption(
                    "Welch's t-test compares the means "
                    "of two independent groups without "
                    "assuming equal variances."
                )

    # ANOVA

    st.subheader("ANOVA")

    if "survived" in df.columns:

        anova_numeric = [
            c for c in numeric_columns
            if c != "survived"
        ]

        if anova_numeric:

            anova_col = st.selectbox(
                "Numeric variable for ANOVA",
                anova_numeric,
                key="anova_variable"
            )

            groups = [
                pd.to_numeric(
                    group[anova_col],
                    errors="coerce"
                ).dropna().values

                for _, group in df.groupby("survived")
            ]

            groups = [
                group for group in groups
                if len(group) >= 2
            ]

            if len(groups) >= 2:

                f_stat, p_val = stats.f_oneway(
                    *groups
                )

                st.write(
                    f"F-statistic: **{f_stat:.4f}**"
                )

                st.write(
                    f"p-value: **{p_val:.6f}**"
                )

                st.info(
                    p_value_interpretation(p_val, alpha)
                )

                st.caption(
                    "Here the groups are passengers who "
                    "survived and passengers who did not."
                )

    # CHI-SQUARE TEST

    st.subheader("Chi-Square Test of Independence")

    if len(categorical_columns) >= 2:

        chi1, chi2 = st.columns(2)

        with chi1:

            cat_a = st.selectbox(
                "First categorical variable",
                categorical_columns,
                key="chi_a"
            )

        with chi2:

            cat_b_options = [
                c for c in categorical_columns
                if c != cat_a
            ]

            cat_b = st.selectbox(
                "Second categorical variable",
                cat_b_options,
                key="chi_b"
            )

        contingency = pd.crosstab(
            df[cat_a],
            df[cat_b]
        )

        if (
            contingency.shape[0] >= 2
            and contingency.shape[1] >= 2
        ):

            chi_stat, p_val, dof, expected = (
                stats.chi2_contingency(contingency)
            )

            st.write(
                f"Chi-square statistic: **{chi_stat:.4f}**"
            )

            st.write(
                f"Degrees of freedom: **{dof}**"
            )

            st.write(
                f"p-value: **{p_val:.6f}**"
            )

            st.info(
                p_value_interpretation(p_val, alpha)
            )

            with st.expander("Observed Frequency Table"):

                st.dataframe(
                    contingency,
                    use_container_width=True
                )

        else:

            st.info(
                "The selected variables need at least "
                "two categories each."
            )

    # CORRELATION TESTS

    st.subheader("Correlation Tests")

    if len(numeric_columns) >= 2:

        corr1, corr2 = st.columns(2)

        with corr1:

            corr_x = st.selectbox(
                "First numeric variable",
                numeric_columns,
                key="corr_x"
            )

        with corr2:

            corr_y = st.selectbox(
                "Second numeric variable",
                [
                    c for c in numeric_columns
                    if c != corr_x
                ],
                key="corr_y"
            )

        pair = df[
            [corr_x, corr_y]
        ].apply(
            pd.to_numeric,
            errors="coerce"
        ).dropna()

        if len(pair) >= 3:

            pearson_r, pearson_p = stats.pearsonr(
                pair[corr_x],
                pair[corr_y]
            )

            spearman_r, spearman_p = stats.spearmanr(
                pair[corr_x],
                pair[corr_y]
            )

            st.markdown("**Pearson Correlation**")

            st.write(
                f"Correlation coefficient: **{pearson_r:.4f}**"
            )

            st.write(
                f"p-value: **{pearson_p:.6f}**"
            )

            st.info(
                p_value_interpretation(pearson_p, alpha)
            )

            st.markdown("**Spearman Rank Correlation**")

            st.write(
                f"Correlation coefficient: **{spearman_r:.4f}**"
            )

            st.write(
                f"p-value: **{spearman_p:.6f}**"
            )

            st.info(
                p_value_interpretation(spearman_p, alpha)
            )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Titanic Passenger Survival Analysis | "
    "Probability & Statistics Project. "
    "Statistical association does not necessarily mean causation."
)
