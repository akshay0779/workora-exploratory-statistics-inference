# [Day 3] Exploratory Statistics Inference — Workora Data Science (Task 1)

This repository completes **Day 3 · Task 1: Exploratory Statistics Inference** for the Data Science track. It generates scatter plots with OLS trendlines, boxplots identifying distribution skewness, and one-way ANOVA verification studies (F-statistic, p-value, and $\eta^2$ effect size), with strict input validation and automated unit tests.

## Project Structure
- `src/stats_inference.py` — Input validation (`InputValidationError`), scatter trend regression (`compute_scatter_trend`), skewness diagnostics (`compute_skewness_summary`), one-way ANOVA (`run_anova_study`), and Matplotlib chart generation (`plot_eda_diagnostics`).
- `scripts/run_eda_inference.py` — CLI tool printing scatter regression, skewness metrics, ANOVA results, saving PNG charts (`output/scatter_trend.png`, `output/boxplot_skewness_anova.png`), and emitting clear `[INPUT ERROR]` messages when inputs are invalid.
- `tests/test_stats_inference.py` — Automated `unittest` suite covering trend detection, right-skewness classification, significant vs. null ANOVA cases, PNG chart generation, invalid input checks, and CLI exit codes.
- `requirements.txt` & `environment.yml` — Dependencies (`pandas`, `numpy`, `scipy`, `matplotlib`).

---

## How to Run It

### 1. Clone the Repository
```bash
git clone https://github.com/akshay0779/workora-exploratory-statistics-inference.git
cd workora-exploratory-statistics-inference
```

### 2. Set Up the Environment
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run Exploratory Inference & Generate Plots
- **Run with default multi-group dataset and save plots to `output/`:**
  ```bash
  python scripts/run_eda_inference.py
  ```

- **Run on a custom CSV with custom columns and significance level:**
  ```bash
  python scripts/run_eda_inference.py --input path/to/data.csv --group-col cohort --x-col hours --y-col score --skew-col latency --alpha 0.01
  ```

- **Example of clear input validation error handling:**
  ```bash
  python scripts/run_eda_inference.py --alpha 1.5
  # [INPUT ERROR] Invalid alpha '1.5'. Significance level '--alpha' must be strictly between 0 and 1.
  ```

### 4. Run Automated Tests
```bash
python -m unittest discover -s tests -v
```
