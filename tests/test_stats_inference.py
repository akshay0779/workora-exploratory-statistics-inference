"""Automated tests for scatter trends, skewness detection, ANOVA, plotting, and input checks."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_eda_inference import main as cli_main
from src.stats_inference import (
    InputValidationError,
    compute_scatter_trend,
    compute_skewness_summary,
    generate_experiment_dataset,
    load_csv_dataset,
    run_anova_study,
    run_exploratory_inference,
)


class TestExploratoryStatsInference(unittest.TestCase):
    """Test main exploratory statistics, visualization, ANOVA, and validation cases."""

    def setUp(self) -> None:
        self.df = generate_experiment_dataset(n_per_group=50, random_state=42)

    def test_scatter_trend_detects_positive_linear_relationship(self) -> None:
        trend = compute_scatter_trend(self.df, x_col="study_hours", y_col="response_score")
        self.assertGreater(trend.slope, 2.0)
        self.assertGreater(trend.pearson_r, 0.5)
        self.assertLess(trend.p_value, 1e-5)

    def test_skewness_summary_identifies_right_skewed_distribution(self) -> None:
        summaries = compute_skewness_summary(self.df, group_col="group", skew_col="latency_ms")
        overall = summaries[0]
        self.assertEqual(overall.label, "OVERALL")
        self.assertGreater(overall.skewness, 0.5)
        self.assertIn("right-skewed", overall.classification)
        self.assertGreater(overall.mean, overall.median)

    def test_anova_detects_significant_and_null_cases(self) -> None:
        sig_anova = run_anova_study(self.df, group_col="group", value_col="response_score", alpha=0.05)
        self.assertTrue(sig_anova.significant)
        self.assertLess(sig_anova.p_value, 0.01)
        self.assertGreater(sig_anova.eta_squared, 0.1)

        # Equal-mean null dataset should not reject H0
        rng = np.random.default_rng(7)
        null_df = pd.DataFrame(
            {
                "group": ["A"] * 30 + ["B"] * 30 + ["C"] * 30,
                "response_score": rng.normal(50.0, 5.0, size=90),
            }
        )
        null_anova = run_anova_study(null_df, group_col="group", value_col="response_score", alpha=0.05)
        self.assertFalse(null_anova.significant)
        self.assertGreaterEqual(null_anova.p_value, 0.05)

    def test_end_to_end_pipeline_saves_scatter_and_boxplot_pngs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_exploratory_inference(self.df, output_dir=tmpdir)
            scatter_path, boxplot_path = res["plots"]
            self.assertTrue(scatter_path.exists())
            self.assertTrue(boxplot_path.exists())
            self.assertGreater(scatter_path.stat().st_size, 5_000)
            self.assertGreater(boxplot_path.stat().st_size, 5_000)

    def test_invalid_inputs_raise_clear_messages(self) -> None:
        with self.assertRaises(InputValidationError) as ctx_alpha:
            run_exploratory_inference(self.df, alpha=1.5, output_dir=None)
        self.assertIn("Invalid alpha", str(ctx_alpha.exception))

        with self.assertRaises(InputValidationError) as ctx_col:
            run_exploratory_inference(self.df, y_col="unknown_metric", output_dir=None)
        self.assertIn("Missing required column", str(ctx_col.exception))

        single_group = self.df[self.df["group"] == "Control"].copy()
        with self.assertRaises(InputValidationError) as ctx_grp:
            run_exploratory_inference(single_group, output_dir=None)
        self.assertIn("at least 2 distinct groups", str(ctx_grp.exception))

        bad_type = self.df.copy()
        bad_type["study_hours"] = "text"
        with self.assertRaises(InputValidationError) as ctx_num:
            run_exploratory_inference(bad_type, output_dir=None)
        self.assertIn("must be numeric", str(ctx_num.exception))

        with self.assertRaises(InputValidationError) as ctx_file:
            load_csv_dataset(ROOT / "data" / "nonexistent.csv")
        self.assertIn("Input file not found", str(ctx_file.exception))

    def test_cli_valid_and_invalid_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rc_ok = cli_main(["--out-dir", tmpdir])
            self.assertEqual(rc_ok, 0)

        rc_bad = cli_main(["--alpha", "0.0", "--no-plots"])
        self.assertEqual(rc_bad, 2)

    def test_readme_documents_how_to_run(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for token in ["run_eda_inference.py", "--alpha", "unittest"]:
            self.assertIn(token, readme)


if __name__ == "__main__":
    unittest.main()
