"""
Master script to run all three experiments sequentially.

Usage:
    python exp/run_all_experiments.py [--window {a,b}] [--force-refresh]
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import setup_logging, results_dir, save_json
from exp.exp_1_main_replication import run_experiment_1
from exp.exp_2_jaccard_similarity import run_experiment_2
from exp.exp_3_early_stopping import run_experiment_3

logger = logging.getLogger(__name__)

RESULTS_DIR = results_dir()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all ETF trend classification experiments.")
    parser.add_argument(
        "--window",
        choices=["a", "b"],
        default="b",
        help="Date window: a=2009-12-12 to 2020-01-01, b=2009-01-01 to 2020-01-01",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Force re-download of data",
    )
    args = parser.parse_args()

    setup_logging(logging.INFO)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.time()

    logger.info("=" * 70)
    logger.info("ETF TREND CLASSIFICATION — FULL EXPERIMENT SUITE")
    logger.info(f"Date window: {args.window}")
    logger.info("=" * 70)

    # ─── Experiment 1 ─────────────────────────────────────────────────────────
    logger.info("\n\n" + "=" * 70)
    logger.info("RUNNING EXPERIMENT 1: Main Replication")
    logger.info("=" * 70)
    t1 = time.time()
    exp1_results = run_experiment_1(window=args.window, force_refresh=args.force_refresh)
    t1_elapsed = time.time() - t1
    logger.info(f"Experiment 1 completed in {t1_elapsed:.1f}s")

    # ─── Experiment 2 ─────────────────────────────────────────────────────────
    logger.info("\n\n" + "=" * 70)
    logger.info("RUNNING EXPERIMENT 2: Jaccard Similarity Analysis")
    logger.info("=" * 70)
    t2 = time.time()
    exp2_results = run_experiment_2()
    t2_elapsed = time.time() - t2
    logger.info(f"Experiment 2 completed in {t2_elapsed:.1f}s")

    # ─── Experiment 3 ─────────────────────────────────────────────────────────
    logger.info("\n\n" + "=" * 70)
    logger.info("RUNNING EXPERIMENT 3: Early-Stopping Comparison")
    logger.info("=" * 70)
    t3 = time.time()
    exp3_results = run_experiment_3(window=args.window, force_refresh=False)
    t3_elapsed = time.time() - t3
    logger.info(f"Experiment 3 completed in {t3_elapsed:.1f}s")

    total_elapsed = time.time() - t_start
    logger.info(f"\n\nAll experiments completed in {total_elapsed:.1f}s")

    # ─── Generate RESULTS.md ──────────────────────────────────────────────────
    _generate_results_md(exp1_results, exp2_results, exp3_results, args.window)


def _generate_results_md(
    exp1_results: dict,
    exp2_results: dict,
    exp3_results: dict,
    window: str,
) -> None:
    """Generate the RESULTS.md summary file."""
    import pandas as pd

    results_path = RESULTS_DIR / "RESULTS.md"

    lines = [
        "# ETF Trend Classification — Experiment Results",
        "",
        "## Overview",
        "",
        "Replication of the paper's core experiment for three ETFs (ECH, EWZ, IVV).",
        f"Date window: {'2009-12-12 to 2020-01-01' if window == 'a' else '2009-01-01 to 2020-01-01'}",
        "",
        "---",
        "",
        "## Experiment 1: Main Replication",
        "",
        "### Methodology",
        "- 216 features = 6 raw OHLCV + 210 pandas-ta indicators",
        "- 8 feature-selection methods: LV, CHI2, LASSO, TREE, PEARSON, PFA, MAD, DR",
        "- First quartile (top 54/216) selected per method",
        "- Selected(n) = features appearing in ≥ n method subsets",
        "- MLP: h=int((p+2)/2), logistic, lbfgs, lr=0.03, max_iter=5000, momentum=0.2",
        "- 10-fold StratifiedKFold(shuffle=False)",
        "- Headline metric: median accuracy across folds",
        "",
    ]

    # Load accuracy summary
    summary_path = RESULTS_DIR / "all_etf_accuracy_summary.csv"
    if summary_path.exists():
        df = pd.read_csv(summary_path)
        lines.append("### Accuracy Results (Median % across 10 folds)")
        lines.append("")
        lines.append("| Ticker | Selected(n) | N Features | Median Acc (%) | Mean Acc (%) |")
        lines.append("|--------|-------------|------------|----------------|--------------|")
        for _, row in df.iterrows():
            lines.append(
                f"| {row['ticker']} | Selected({int(row['selected_n'])}) | "
                f"{int(row['n_features'])} | {row['median_accuracy']:.2f} | "
                f"{row['mean_accuracy']:.2f} |"
            )
        lines.append("")

    # Paper benchmarks
    lines.extend([
        "### Paper Benchmark Comparison",
        "",
        "| ETF | Selected(0) Paper | Selected(0) Replicated | Selected(5) Paper | Selected(5) Replicated |",
        "|-----|-------------------|------------------------|-------------------|------------------------|",
    ])

    paper_benchmarks = {
        "ECH": {"sel0": 78.01, "sel5": 80.27},
        "EWZ": {"sel0": 76.46, "sel5": 77.82},
        "IVV": {"sel0": 77.26, "sel5": 78.54},
    }

    if summary_path.exists():
        df = pd.read_csv(summary_path)
        for ticker in ["ECH", "EWZ", "IVV"]:
            df_t = df[df["ticker"] == ticker]
            sel0 = df_t[df_t["selected_n"] == 0]["median_accuracy"].values
            sel5 = df_t[df_t["selected_n"] == 5]["median_accuracy"].values
            sel0_str = f"{sel0[0]:.2f}" if len(sel0) > 0 else "N/A"
            sel5_str = f"{sel5[0]:.2f}" if len(sel5) > 0 else "N/A"
            bench = paper_benchmarks.get(ticker, {})
            lines.append(
                f"| {ticker} | {bench.get('sel0', 'N/A')} | {sel0_str} | "
                f"{bench.get('sel5', 'N/A')} | {sel5_str} |"
            )

    lines.extend([
        "",
        "### Selected(n) Feature Counts",
        "",
        "| ETF | Sel(0) | Sel(1) | Sel(2) | Sel(3) | Sel(4) | Sel(5) | Sel(6) | Sel(7) |",
        "|-----|--------|--------|--------|--------|--------|--------|--------|--------|",
    ])

    for ticker in ["ECH", "EWZ", "IVV"]:
        selected_path = RESULTS_DIR / f"{ticker}_selected_sets.json"
        if selected_path.exists():
            with open(selected_path) as f:
                selected_sets = json.load(f)
            counts = [len(selected_sets.get(str(n), [])) for n in range(8)]
            counts_str = " | ".join(str(c) if c > 0 else "—" for c in counts)
            lines.append(f"| {ticker} | {counts_str} |")

    lines.extend([
        "",
        "### Paper Expected Counts",
        "",
        "| ETF | Sel(0) | Sel(1) | Sel(2) | Sel(3) | Sel(4) | Sel(5) | Sel(6) | Sel(7) |",
        "|-----|--------|--------|--------|--------|--------|--------|--------|--------|",
        "| ECH | 216 | 101 | 72 | 39 | 20 | 10 | 4 | 0 |",
        "| EWZ | 216 | 107 | 67 | 29 | 17 | 10 | 2 | 0 |",
        "| IVV | 216 | 104 | 71 | 35 | 19 | 9 | 3 | 0 |",
        "",
        "---",
        "",
        "## Experiment 2: Jaccard Similarity Analysis",
        "",
    ])

    # Load Jaccard results
    jaccard_path = RESULTS_DIR / "exp2_jaccard_summary.csv"
    if jaccard_path.exists():
        df_j = pd.read_csv(jaccard_path)
        lines.append("### Pairwise Jaccard Distances (Selected(5) Feature Sets)")
        lines.append("")
        lines.append("| Pair | N(A) | N(B) | Intersection | Union | Jaccard Distance | Jaccard Similarity |")
        lines.append("|------|------|------|--------------|-------|------------------|--------------------|")
        for _, row in df_j.iterrows():
            lines.append(
                f"| {row['pair']} | {int(row['n_A'])} | {int(row['n_B'])} | "
                f"{int(row['n_intersection'])} | {int(row['n_union'])} | "
                f"{row['jaccard_distance']:.4f} | {row['jaccard_similarity']:.4f} |"
            )
        lines.append("")

    lines.extend([
        "### Paper Expected Jaccard Distances",
        "",
        "| Pair | Paper Distance |",
        "|------|----------------|",
        "| ECH-EWZ | ~0.33 |",
        "| ECH-IVV | ~0.64 |",
        "| EWZ-IVV | ~0.53 |",
        "",
    ])

    # Hypothesis result
    hyp_path = RESULTS_DIR / "exp2_hypothesis_test.json"
    if hyp_path.exists():
        with open(hyp_path) as f:
            hyp = json.load(f)
        confirmed = hyp.get("hypothesis_confirmed", "N/A")
        lines.extend([
            f"**Hypothesis (ECH-EWZ is closest pair): {'✅ CONFIRMED' if confirmed else '❌ NOT CONFIRMED'}**",
            "",
        ])

    lines.extend([
        "---",
        "",
        "## Experiment 3: Early-Stopping vs Main MLP",
        "",
        "### Configuration",
        "- Regime A (Main): solver=lbfgs, early_stopping=False",
        "- Regime B (Supplementary): solver=adam, early_stopping=True",
        "  - Note: lbfgs does not support early_stopping in sklearn",
        "",
    ])

    exp3_path = RESULTS_DIR / "exp3_comparison_summary.csv"
    if exp3_path.exists():
        df_e3 = pd.read_csv(exp3_path)
        lines.append("### Results")
        lines.append("")
        lines.append("| Ticker | Config | Regime | N Features | Median Acc (%) | Total Fit Time (s) |")
        lines.append("|--------|--------|--------|------------|----------------|---------------------|")
        for _, row in df_e3.iterrows():
            lines.append(
                f"| {row['ticker']} | {row['config']} | {row['regime']} | "
                f"{int(row['n_features'])} | {row['median_accuracy']:.2f} | "
                f"{row['total_fit_time_s']:.1f} |"
            )
        lines.append("")

    lines.extend([
        "---",
        "",
        "## Ambiguities and Implementation Notes",
        "",
        "1. **Date window**: Paper is inconsistent; used 2009-01-01 to 2020-01-01 (window b).",
        "2. **Indicator count**: pandas-ta AllStudy generates ~271 columns; first 210 alphabetically selected.",
        "3. **Chi-squared**: Applied directly to min-max normalized features (paper mentions discretization without specifying how).",
        "4. **LASSO**: Implemented as L1-penalized logistic regression (LogisticRegression, penalty='l1', solver='liblinear').",
        "5. **PFA**: PCA + k-means on feature loadings; n_clusters=subset_size=54.",
        "6. **DR**: Epsilon-stabilized (x + 1e-12) to handle zeros from min-max scaling.",
        "7. **CV shuffle**: StratifiedKFold(shuffle=False) per paper's explicit code snippet.",
        "8. **Early stopping**: Not supported with lbfgs; supplementary experiment uses adam.",
        "",
        "---",
        "",
        "## Files",
        "",
        "- `all_etf_accuracy_summary.csv` — Combined accuracy table",
        "- `{TICKER}_selected_sets.json` — Selected(n) feature sets per ETF",
        "- `{TICKER}_feature_rankings.json` — Per-method feature rankings",
        "- `{TICKER}_feature_recurrence.csv` — Feature recurrence counts",
        "- `exp2_jaccard_distance_matrix.csv` — Pairwise Jaccard distances",
        "- `exp2_jaccard_summary.csv` — Overlap statistics",
        "- `exp3_comparison_summary.csv` — Early-stopping comparison",
        "- `exp1_accuracy_trajectories.png` — Accuracy vs Selected(n) plot",
        "- `exp1_feature_counts.png` — Feature count per Selected(n)",
        "- `exp2_jaccard_heatmap.png` — Jaccard distance heatmap",
        "- `exp2_feature_overlap.png` — Feature overlap visualization",
        "- `exp3_regime_comparison.png` — Regime comparison plot",
        "- `exp3_training_time.png` — Training time comparison",
    ])

    with open(results_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    logger.info(f"Saved RESULTS.md to {results_path}.")


if __name__ == "__main__":
    main()
