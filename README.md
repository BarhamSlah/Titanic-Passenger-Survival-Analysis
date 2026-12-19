# Titanic Passenger Survival Analysis — Member 4 GUI

A Streamlit dashboard starter for the Titanic Probability and Statistics group project.

## Current status

The application shell and the four required tabs are in place. The dataset upload/local loading, dataset preview, column summary, and basic data-explorer controls are available.

The statistical calculations and chart-generation logic are intentionally not duplicated here. Those parts belong to Members 1, 2, and 3 and can be connected after their Python modules are ready.

## Project structure

```text
titanic_member4_starter/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── dataset/
│   └── (place titanic.csv here)
└── modules/
    └── README.md
```

## Requirements

- Python 3.9 or later
- Packages listed in `requirements.txt`

## Run locally

1. Open a terminal in this project folder.
2. Create and activate a virtual environment (recommended).
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

5. Upload the Titanic CSV from the sidebar, or place it at `dataset/titanic.csv`.

## Tabs

1. **Data Explorer** — dataset preview, summary, variable selector, missing-value filter, and outlier integration placeholder.
2. **Descriptive Statistics & Visuals** — controls for the five required visualizations; awaits Member 1's analysis functions.
3. **Probability Calculator** — input controls for the required probability topics; awaits Member 2's functions.
4. **Hypothesis Testing Lab** — test selection and alpha controls; awaits Member 3's test functions.

## Integration plan

- Member 1: provide reusable Python functions for descriptive statistics, outlier detection, and plots.
- Member 2: provide reusable Python functions for probability calculations.
- Member 3: provide reusable Python functions for confidence intervals, hypothesis tests, correlations, and interpretations.

When those modules are available, import their functions into `app.py` (or a separate integration layer) and connect each tab's controls to the relevant functions.

## GitHub workflow

Use a feature branch for GUI development, for example:

```bash
git checkout -b feature/gui-app
git add app.py README.md requirements.txt .gitignore modules/
git commit -m "feat(gui): create Streamlit dashboard structure"
```

Merge through a Pull Request according to the group's repository workflow. The project requirements specify releases `v1.0-notebook` and `v2.0-gui`.
