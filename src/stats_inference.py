"""Scatter trend analysis, skewness-identifying boxplots, and ANOVA verification."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


class InputValidationError(ValueError):
    """Raised when input dataset, columns, or statistical parameters are invalid."""


@dataclass
class ScatterTrendResult:
    """Linear trend and correlation statistics for two numeric variables."""

    x_col: str
    y_col: str
    n_points: int
    slope: float
    intercept: float
    pearson_r: float
    r_squared: float
    p_value: float


@dataclass
class SkewnessSummary:
    """Descriptive dispersion and skewness metrics for one cohort or dataset."""

    label: str
    count: int
    mean: float
    median: float
    std: float
    iqr: float
    skewness: float
    classification: str


@dataclass
class AnovaResult:
    """One-way ANOVA verification summary across groups."""

    group_col: str
    value_col: str
    alpha: float
    group_counts: Dict[str, int]
    group_means: Dict[str, float]
    f_statistic: float
    p_value: float
    eta_squared: float
    significant: bool


def generate_experiment_dataset(
    n_per_group: int = 60,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a multi-group experiment dataset with trend, skewness, and group shift."""
    if isinstance(n_per_group, bool) or not isinstance(n_per_group, int) or n_per_group < 5:
        raise InputValidationError(
            f"Invalid n_per_group '{n_per_group}'. Must be an integer >= 5."
        )

    rng = np.random.default_rng(random_state)
    groups = [
        ("Control", 50.0, 0.35),
        ("Variant_A", 58.0, 0.55),
        ("Variant_B", 67.0, 0.80),
    ]

    frames: List[pd.DataFrame] = []
    for name, base_offset, skew_scale in groups:
        study_hours = np.round(rng.uniform(1.0, 12.0, size=n_per_group), 2)
        response_score = np.round(
            base_offset + 3.4 * study_hours + rng.normal(0.0, 4.0, size=n_per_group),
            2,
        )
        # Right-skewed latency distribution (log-normal tail)
        latency_ms = np.round(
            45.0 + np.exp(rng.normal(loc=3.2 + skew_scale, scale=0.65, size=n_per_group)),
            2,
        )
        frames.append(
            pd.DataFrame(
                {
                    "group": name,
                    "study_hours": study_hours,
                    "response_score": response_score,
                    "latency_ms": latency_ms,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def load_csv_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate an input CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise InputValidationError(f"Input file not found: '{path}'.")
    if not path.is_file():
        raise InputValidationError(f"Input path is not a file: '{path}'.")
    if path.suffix.lower() != ".csv":
        raise InputValidationError(
            f"Unsupported file extension '{path.suffix or '(none)'}'. Expected a '.csv' file."
        )
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise InputValidationError(f"Input CSV '{path}' is empty.") from exc
    if df.empty:
        raise InputValidationError(f"Input CSV '{path}' contains 0 rows.")
    return df


def validate_inputs(
    df: pd.DataFrame,
    group_col: str = "group",
    x_col: str = "study_hours",
    y_col: str = "response_score",
    skew_col: str = "latency_ms",
    alpha: float = 0.05,
) -> None:
    """Validate dataset columns, data types, group counts, and significance level."""
    if df.empty:
        raise InputValidationError("Dataset is empty (0 rows).")

    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or math.isnan(alpha) or not (0.0 < alpha < 1.0):
        raise InputValidationError(
            f"Invalid alpha '{alpha}'. Significance level '--alpha' must be strictly between 0 and 1."
        )

    required = [group_col, x_col, y_col, skew_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise InputValidationError(
            f"Missing required column(s): {missing}. Available columns: {list(df.columns)}."
        )

    for num_col in (x_col, y_col, skew_col):
        if not pd.api.types.is_numeric_dtype(df[num_col]):
            raise InputValidationError(
                f"Column '{num_col}' must be numeric (found dtype={df[num_col].dtype})."
            )
        if df[num_col].isna().any():
            bad_cnt = int(df[num_col].isna().sum())
            raise InputValidationError(
                f"Column '{num_col}' contains {bad_cnt} missing value(s). Clean or impute missing values first."
            )

    if df[group_col].isna().any():
        raise InputValidationError(
            f"Grouping column '{group_col}' contains missing values."
        )

    group_sizes = df.groupby(group_col).size()
    if len(group_sizes) < 2:
        raise InputValidationError(
            f"ANOVA requires at least 2 distinct groups in '{group_col}', found {len(group_sizes)}."
        )
    small_groups = group_sizes[group_sizes < 2]
    if not small_groups.empty:
        raise InputValidationError(
            f"Every group in '{group_col}' must have at least 2 observations for ANOVA; "
            f"too few rows in: {small_groups.to_dict()}."
        )


def classify_skewness(skew_value: float) -> str:
    """Classify skewness direction and magnitude."""
    if skew_value > 0.5:
        return "right-skewed (positive)"
    if skew_value < -0.5:
        return "left-skewed (negative)"
    return "approximately symmetric"


def compute_scatter_trend(
    df: pd.DataFrame,
    x_col: str = "study_hours",
    y_col: str = "response_score",
) -> ScatterTrendResult:
    """Compute linear regression trend and Pearson correlation."""
    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    if np.ptp(x) == 0.0:
        raise InputValidationError(
            f"Column '{x_col}' has zero variance (all values identical); cannot fit a scatter trend."
        )
    reg = stats.linregress(x, y)
    return ScatterTrendResult(
        x_col=x_col,
        y_col=y_col,
        n_points=len(df),
        slope=float(reg.slope),
        intercept=float(reg.intercept),
        pearson_r=float(reg.rvalue),
        r_squared=float(reg.rvalue ** 2),
        p_value=float(reg.pvalue),
    )


def compute_skewness_summary(
    df: pd.DataFrame,
    group_col: str = "group",
    skew_col: str = "latency_ms",
) -> List[SkewnessSummary]:
    """Compute median, IQR, mean, std, and skewness overall and per group."""
    summaries: List[SkewnessSummary] = []

    def _summarize(label: str, series: pd.Series) -> SkewnessSummary:
        arr = series.to_numpy(dtype=float)
        q1, q3 = np.percentile(arr, [25, 75])
        skew_val = float(stats.skew(arr, bias=False)) if len(arr) >= 3 and np.ptp(arr) > 0 else 0.0
        return SkewnessSummary(
            label=label,
            count=len(arr),
            mean=float(np.mean(arr)),
            median=float(np.median(arr)),
            std=float(np.std(arr, ddof=1)),
            iqr=float(q3 - q1),
            skewness=skew_val,
            classification=classify_skewness(skew_val),
        )

    summaries.append(_summarize("OVERALL", df[skew_col]))
    for grp_name, grp_df in df.groupby(group_col, sort=True):
        summaries.append(_summarize(str(grp_name), grp_df[skew_col]))
    return summaries


def run_anova_study(
    df: pd.DataFrame,
    group_col: str = "group",
    value_col: str = "response_score",
    alpha: float = 0.05,
) -> AnovaResult:
    """Run one-way ANOVA across cohorts and compute eta-squared effect size."""
    grouped = [(str(name), grp[value_col].to_numpy(dtype=float)) for name, grp in df.groupby(group_col, sort=True)]
    arrays = [arr for _, arr in grouped]

    f_stat, p_val = stats.f_oneway(*arrays)
    if math.isnan(f_stat) or math.isnan(p_val):
        raise InputValidationError(
            f"ANOVA could not be computed for '{value_col}' across '{group_col}' (degenerate zero variance)."
        )

    all_vals = df[value_col].to_numpy(dtype=float)
    grand_mean = float(np.mean(all_vals))
    ss_total = float(np.sum((all_vals - grand_mean) ** 2))
    ss_between = float(sum(len(arr) * (float(np.mean(arr)) - grand_mean) ** 2 for arr in arrays))
    eta_sq = (ss_between / ss_total) if ss_total > 0.0 else 0.0

    return AnovaResult(
        group_col=group_col,
        value_col=value_col,
        alpha=alpha,
        group_counts={name: len(arr) for name, arr in grouped},
        group_means={name: float(np.mean(arr)) for name, arr in grouped},
        f_statistic=float(f_stat),
        p_value=float(p_val),
        eta_squared=float(eta_sq),
        significant=bool(p_val < alpha),
    )


def plot_eda_diagnostics(
    df: pd.DataFrame,
    trend: ScatterTrendResult,
    skew_summaries: List[SkewnessSummary],
    anova: AnovaResult,
    group_col: str = "group",
    skew_col: str = "latency_ms",
    output_dir: str | Path = "output",
) -> Tuple[Path, Path]:
    """Generate scatter trend plot and skewness/ANOVA boxplot diagnostics."""
    out_path = Path(output_dir)
    if out_path.exists() and out_path.is_file():
        raise InputValidationError(
            f"Output directory '{out_path}' points to an existing file, not a directory."
        )
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Scatter plot with group colors and OLS trendline
    scatter_path = out_path / "scatter_trend.png"
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=140)
    for grp_name, grp_df in df.groupby(group_col, sort=True):
        ax.scatter(
            grp_df[trend.x_col],
            grp_df[trend.y_col],
            label=str(grp_name),
            alpha=0.75,
            edgecolors="white",
            linewidth=0.5,
            s=42,
        )
    x_line = np.linspace(df[trend.x_col].min(), df[trend.x_col].max(), 100)
    y_line = trend.slope * x_line + trend.intercept
    ax.plot(
        x_line,
        y_line,
        color="#111827",
        linestyle="--",
        linewidth=2.0,
        label=f"OLS Trend (R^2={trend.r_squared:.3f}, r={trend.pearson_r:.3f})",
    )
    ax.set_title(f"Scatter Trend: {trend.y_col} vs. {trend.x_col}")
    ax.set_xlabel(trend.x_col)
    ax.set_ylabel(trend.y_col)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(scatter_path)
    plt.close(fig)

    # 2. Boxplots: Skewness identification + ANOVA cohort comparison
    boxplot_path = out_path / "boxplot_skewness_anova.png"
    fig, (ax_skew, ax_anova) = plt.subplots(1, 2, figsize=(12.0, 5.2), dpi=140)

    group_names = sorted(df[group_col].unique().tolist())
    skew_data = [df.loc[df[group_col] == g, skew_col].to_numpy() for g in group_names]
    ax_skew.boxplot(skew_data, tick_labels=group_names, showmeans=True)
    overall_skew = skew_summaries[0]
    ax_skew.set_title(
        f"Skewness Boxplot ({skew_col})\n"
        f"Overall skew={overall_skew.skewness:.2f} [{overall_skew.classification}]"
    )
    ax_skew.set_ylabel(skew_col)
    ax_skew.grid(True, axis="y", linestyle=":", alpha=0.5)

    anova_data = [df.loc[df[group_col] == g, anova.value_col].to_numpy() for g in group_names]
    ax_anova.boxplot(anova_data, tick_labels=group_names, showmeans=True)
    ax_anova.set_title(
        f"ANOVA Cohort Comparison ({anova.value_col})\n"
        f"F={anova.f_statistic:.2f}, p={anova.p_value:.2e}, eta^2={anova.eta_squared:.3f}"
    )
    ax_anova.set_ylabel(anova.value_col)
    ax_anova.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(boxplot_path)
    plt.close(fig)

    return scatter_path, boxplot_path


def run_exploratory_inference(
    df: pd.DataFrame,
    group_col: str = "group",
    x_col: str = "study_hours",
    y_col: str = "response_score",
    skew_col: str = "latency_ms",
    alpha: float = 0.05,
    output_dir: Optional[str | Path] = "output",
) -> Dict[str, object]:
    """Validate inputs and execute scatter trend, skewness analysis, ANOVA, and plotting."""
    validate_inputs(
        df,
        group_col=group_col,
        x_col=x_col,
        y_col=y_col,
        skew_col=skew_col,
        alpha=alpha,
    )
    trend = compute_scatter_trend(df, x_col=x_col, y_col=y_col)
    skew_summaries = compute_skewness_summary(df, group_col=group_col, skew_col=skew_col)
    anova = run_anova_study(df, group_col=group_col, value_col=y_col, alpha=alpha)

    plots: Optional[Tuple[Path, Path]] = None
    if output_dir is not None:
        plots = plot_eda_diagnostics(
            df,
            trend=trend,
            skew_summaries=skew_summaries,
            anova=anova,
            group_col=group_col,
            skew_col=skew_col,
            output_dir=output_dir,
        )

    return {
        "rows": len(df),
        "trend": trend,
        "skewness": skew_summaries,
        "anova": anova,
        "plots": plots,
    }
