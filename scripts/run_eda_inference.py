"""CLI runner for Exploratory Statistics Inference (scatter trends, skewness boxplots, ANOVA)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stats_inference import (
    InputValidationError,
    generate_experiment_dataset,
    load_csv_dataset,
    run_exploratory_inference,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot scatter trends, boxplots identifying skewness, "
            "and run one-way ANOVA verification studies."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional CSV input file (defaults to generated multi-group experiment dataset).",
    )
    parser.add_argument("--group-col", default="group", help="Cohort/group column name.")
    parser.add_argument("--x-col", default="study_hours", help="Scatter X-axis numeric column.")
    parser.add_argument("--y-col", default="response_score", help="Scatter Y-axis & ANOVA target column.")
    parser.add_argument("--skew-col", default="latency_ms", help="Column evaluated for boxplot skewness.")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="ANOVA significance threshold (0 < alpha < 1, default: 0.05).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "output",
        help="Directory where PNG plots are saved (default: output/).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip saving PNG charts and output statistics only.",
    )
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.input is not None:
            df = load_csv_dataset(args.input)
            source_label = str(args.input)
        else:
            df = generate_experiment_dataset(n_per_group=60, random_state=42)
            source_label = "synthetic_experiment_dataset (180 rows, 3 groups)"

        res = run_exploratory_inference(
            df,
            group_col=args.group_col,
            x_col=args.x_col,
            y_col=args.y_col,
            skew_col=args.skew_col,
            alpha=args.alpha,
            output_dir=None if args.no_plots else args.out_dir,
        )
    except InputValidationError as exc:
        print(f"[INPUT ERROR] {exc}", file=sys.stderr)
        return 2

    trend = res["trend"]
    anova = res["anova"]

    print(f"Dataset : {source_label}")
    print(
        f"\n1. Scatter Trend ({trend.y_col} ~ {trend.x_col}):\n"
        f"   slope={trend.slope:.4f}, intercept={trend.intercept:.4f}, "
        f"r={trend.pearson_r:.4f}, R^2={trend.r_squared:.4f}, p={trend.p_value:.2e}"
    )

    print(f"\n2. Skewness Identification ({args.skew_col}):")
    print(f"   {'Cohort':<12} {'N':<5} {'Mean':<9} {'Median':<9} {'IQR':<9} {'Skew':<8} {'Classification'}")
    print("   " + "-" * 74)
    for item in res["skewness"]:
        print(
            f"   {item.label:<12} {item.count:<5} {item.mean:<9.2f} {item.median:<9.2f} "
            f"{item.iqr:<9.2f} {item.skewness:<8.3f} {item.classification}"
        )

    decision = "REJECT H0 (groups differ significantly)" if anova.significant else "FAIL TO REJECT H0"
    print(
        f"\n3. One-Way ANOVA ({anova.value_col} by {anova.group_col}, alpha={anova.alpha}):\n"
        f"   Group means : { {k: round(v, 2) for k, v in anova.group_means.items()} }\n"
        f"   F-statistic : {anova.f_statistic:.4f}\n"
        f"   p-value     : {anova.p_value:.2e}\n"
        f"   eta-squared : {anova.eta_squared:.4f}\n"
        f"   Decision    : {decision}"
    )

    if res["plots"] is not None:
        scatter_path, boxplot_path = res["plots"]
        print(f"\n4. Saved Diagnostic Plots:\n   - {scatter_path}\n   - {boxplot_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
