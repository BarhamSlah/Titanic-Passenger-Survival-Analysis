# 🚢 Titanic Passenger Survival Analysis

A **Probability and Statistics Group Project** that explores the Titanic passenger dataset using Python, statistical methods, probability calculations, data visualization, and an interactive Streamlit dashboard.

The project investigates passenger characteristics and examines relationships between variables such as age, gender, passenger class, ticket fare, and survival.

---

## 📌 Project Overview

The project is divided into four main sections:

### 1. Dataset Exploration & Descriptive Statistics

- Explore the Titanic dataset and its structure.
- Identify numerical and categorical variables.
- Examine missing values and duplicate records.
- Calculate mean, median, mode, variance, and standard deviation.
- Analyze quartiles, percentiles, and outliers.
- Compare passenger groups and survival rates.

### 2. Probability Analysis

- Basic probability
- Complementary probability
- Joint probability
- Conditional probability
- Binomial distribution
- Normal distribution
- Expected value and variance

### 3. Inferential Statistics

- Population and sample analysis
- Random sampling
- 95% confidence intervals
- One-sample t-test
- Independent two-sample t-test
- One-way ANOVA
- Chi-square tests
- Pearson and Spearman correlations
- Statistical interpretation of p-values

### 4. Interactive GUI Dashboard

A Streamlit application provides an interactive interface with four sections:

- **Data Explorer:** Preview the dataset, inspect variables, and examine missing values.
- **Descriptive Statistics & Visuals:** Select variables and visualization types.
- **Probability Calculator:** Select probability topics and enter calculation inputs.
- **Hypothesis Testing Lab:** Select statistical tests and significance levels.

The dashboard includes the interface and input controls for connecting the statistical analysis modules.

---

## 🛠️ Technologies & Libraries

- **Python** — Main programming language
- **Pandas** — Data manipulation and analysis
- **NumPy** — Numerical calculations
- **SciPy** — Statistical calculations and tests
- **Statsmodels** — Statistical analysis
- **Matplotlib** — Data visualization
- **Seaborn** — Statistical visualization and dataset loading
- **Streamlit** — Interactive dashboard
- **Jupyter Notebook** — Data exploration and analysis

---

## 📊 Visualizations

The project includes several visualizations to help understand passenger data and survival patterns.

Examples include:

- Passenger age distribution
- Ticket fare by survival status
- Survival rate by passenger class
- Age and fare relationships
- Correlation heatmap
- Age distribution by survival status
- Survival rate by gender

---

## 📁 Project Structure

```text
Titanic-Passenger-Survival-Analysis/
│
├── visualizations/
│
├── data_loader.py
├── descriptive.py
├── probability.py
├── inferential_statistics.py
├── visualizations.py
│
├── app.py
├── requirements.txt
├── ramyar_analysis.ipynb
│
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/BarhamSlah/Titanic-Passenger-Survival-Analysis.git
```

### 2. Navigate to the Project Folder

```bash
cd Titanic-Passenger-Survival-Analysis
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

The inferential statistics module also uses Statsmodels:

```bash
pip install statsmodels
```

### 5. Run the Streamlit Dashboard

```bash
streamlit run app.py
```

Upload the Titanic CSV dataset through the dashboard sidebar, or place it at:

```text
dataset/titanic.csv
```

---

## 📚 Dataset

The project uses the Titanic passenger dataset, containing **891 passenger records and 15 variables** in the Seaborn dataset used for the descriptive analysis.

Important variables include:

- `survived` — Survival status (0 = No, 1 = Yes)
- `pclass` — Passenger class
- `sex` — Passenger gender
- `age` — Passenger age
- `sibsp` — Number of siblings and spouses aboard
- `parch` — Number of parents and children aboard
- `fare` — Passenger ticket fare
- `embarked` — Port of embarkation

---

## 🎯 Project Objectives

- Apply probability and statistical concepts to real-world data.
- Understand and explore passenger information.
- Identify patterns and relationships in survival outcomes.
- Perform statistical tests and interpret their results.
- Present data through visualizations and an interactive dashboard.
- Practice Python programming and collaborative software development using Git and GitHub.

---

## ⚠️ Limitations

- Some passenger information contains missing values.
- The dataset may not represent every Titanic passenger.
- Statistical associations do not prove causation.
- Some dashboard sections currently provide interface controls that are prepared for integration with the corresponding statistical modules.

---

## 👥 Project Information

**Course:** Probability and Statistics

**Project:** Titanic Passenger Survival Analysis

**Programming Language:** Python

**Project Type:** Group Project

**Repository:** [Titanic Passenger Survival Analysis](https://github.com/BarhamSlah/Titanic-Passenger-Survival-Analysis)

---

⭐ If you find this project interesting, consider giving the repository a star!
