"""
Experiment 1: Main replication of ETF trend classification.

Replicates the paper's core experiment for ECH, EWZ, and IVV:
1. Build 216-feature daily dataset per ETF
2. Apply 8 heterogeneous feature-selection methods
3. Aggregate into Selected(n) subsets
4. Evaluate with MLP under 10-fold cross-validation
5. Report median accuracy per Selected(n) per ETF

Paper-faithful workflow (leakage-prone):
- Full-sample feature generation
- Full-sample min-max normalization
- Row deletion for missing values
- Full-sample feature selection
- Then cross-validation
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import set_global_seeds, save_json, setup_logging, results_dir, data_dir
from src.technical_features import prepare_etf_dataset, N_FEATURES_TOTAL
from src.feature_selection import (
    run_all_feature_selection,
    build_selected_sets,
    get_feature_recurrence_counts,
)
from src.mlp_evaluation import evaluate_all_selected_sets, summarize_results
from data.download_data import download_all_etfs, TICKERS, DATE_WINDOWS

logger = logging.getLogger(__name__)

RESULTS_DIR = results_dir()
DATA_DIR = data_dir()


def run_experiment_1(
    window: str = "b",
    force_refresh: bool = False,
) -> dict:
    """
    Run the main replication experiment for all three ETFs.

    Parameters
    ----------
    window : str
        Date window: 'a' (2009-12-12 to 2020-01-01) or
        'b' (2009-01-01 to 2020-01-01).
    force_refresh : bool
        If True, re-download and reprocess data.

    Returns
    -------
    dict
        Full results for all ETFs.
    """
    set_global_seeds(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("EXPERIMENT 1: Main ETF Trend Classification Replication")
    logger.info(f"Date window: {window} = {DATE_WINDOWS[window]}")
    logger.info("=" * 70)

    # ─── Step 1: Download data ────────────────────────────────────────────────
    logger.info("\n[Step 1] Downloading ETF data...")
    raw_data = download_all_etfs(window=window, force_refresh=force_refresh)

    all_etf_results = {}
    all_summaries = []

    for ticker in TICKERS:
        logger.info(f"\n{'─' * 60}")
        logger.info(f"Processing {ticker}...")
        logger.info(f"{'─' * 60}")

        df_raw = raw_data[ticker]
        logger.info(f"{ticker}: {len(df_raw)} raw rows, "
                    f"{df_raw.index.min()} to {df_raw.index.max()}")

        # ─── Step 2-6: Build features, label, normalize, drop NaN ────────────
        logger.info(f"\n[Steps 2-6] Building feature matrix for {ticker}...")
        X, y, feature_names = prepare_etf_dataset(
            df_raw,
            ticker=ticker,
            save_dir=DATA_DIR,
        )

        logger.info(
            f"{ticker}: cleaned dataset shape = {X.shape}, "
            f"label distribution = {dict(y.value_counts().to_dict())}"
        )

        if X.shape[1] != N_FEATURES_TOTAL:
            logger.warning(
                f"{ticker}: Feature count = {X.shape[1]} (expected {N_FEATURES_TOTAL}). "
                f"Some indicators were dropped due to >50% NaN (paper ambiguity)."
            )

        # ─── Step 7-8: Feature selection ─────────────────────────────────────
        logger.info(f"\n[Steps 7-8] Running 8 feature-selection methods for {ticker}...")
        method_results = run_all_feature_selection(X, y)

        # Save per-method rankings
        rankings_path = RESULTS_DIR / f"{ticker}_feature_rankings.json"
        rankings_data = {
            method: {
                "selected": res["selected"],
                "ranking": res["ranking"],
                "scores": res["scores"].tolist(),
            }
            for method, res in method_results.items()
        }
        save_json(rankings_data, rankings_path)
        logger.info(f"Saved feature rankings to {rankings_path}.")

        # ─── Step 9: Build Selected(n) sets ──────────────────────────────────
        logger.info(f"\n[Step 9] Building Selected(n) sets for {ticker}...")
        selected_sets = build_selected_sets(method_results, feature_names)

        # Save Selected(n) sets
        selected_path = RESULTS_DIR / f"{ticker}_selected_sets.json"
        save_json({str(k): v for k, v in selected_sets.items()}, selected_path)
        logger.info(f"Saved Selected(n) sets to {selected_path}.")

        # Log feature counts per Selected(n)
        logger.info(f"\n{ticker} Selected(n) feature counts:")
        for n, features in sorted(selected_sets.items()):
            logger.info(f"  Selected({n}): {len(features)} features")

        # Save recurrence counts
        recurrence_df = get_feature_recurrence_counts(method_results, feature_names)
        recurrence_path = RESULTS_DIR / f"{ticker}_feature_recurrence.csv"
        recurrence_df.to_csv(recurrence_path, index=False)

        # ─── Steps 10-12: MLP evaluation ─────────────────────────────────────
        logger.info(f"\n[Steps 10-12] MLP evaluation for {ticker}...")
        eval_results = evaluate_all_selected_sets(X, y, selected_sets, ticker=ticker)

        # Save fold-level results
        fold_results_path = RESULTS_DIR / f"{ticker}_fold_results.json"
        save_json(eval_results, fold_results_path)

        # Create summary table
        summary_df = summarize_results(eval_results, ticker=ticker)
        summary_path = RESULTS_DIR / f"{ticker}_accuracy_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        logger.info(f"\n{ticker} Accuracy Summary:")
        logger.info(summary_df.to_string(index=False))

        all_summaries.append(summary_df)
        all_etf_results[ticker] = {
            "method_results": {k: {"selected": v["selected"]} for k, v in method_results.items()},
            "selected_sets": {str(k): v for k, v in selected_sets.items()},
            "eval_results": eval_results,
            "summary": summary_df.to_dict(orient="records"),
        }

    # ─── Step 13-14: Cross-ETF comparison ────────────────────────────────────
    logger.info("\n[Steps 13-14] Cross-ETF comparison...")
    combined_summary = pd.concat(all_summaries, ignore_index=True)
    combined_path = RESULTS_DIR / "all_etf_accuracy_summary.csv"
    combined_summary.to_csv(combined_path, index=False)
    logger.info(f"\nCombined accuracy summary:\n{combined_summary.to_string(index=False)}")

    # ─── Visualizations ──────────────────────────────────────────────────────
    _plot_accuracy_trajectories(combined_summary)
    _plot_feature_counts(all_etf_results)

    logger.info("\n[Experiment 1 Complete]")
    return all_etf_results


def _plot_accuracy_trajectories(summary_df: pd.DataFrame) -> None:
    """Plot median accuracy vs Selected(n) for all ETFs."""
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = {"ECH": "#1f77b4", "EWZ": "#ff7f0e", "IVV": "#2ca02c"}
    markers = {"ECH": "o", "EWZ": "s", "IVV": "^"}

    for ticker in TICKERS:
        df_t = summary_df[summary_df["ticker"] == ticker].sort_values("selected_n")
        if df_t.empty:
            continue
        ax.plot(
            df_t["selected_n"],
            df_t["median_accuracy"],
            marker=markers.get(ticker, "o"),
            color=colors.get(ticker, "gray"),
            label=ticker,
            linewidth=2,
            markersize=8,
        )

    ax.set_xlabel("Selected(n) — Minimum method recurrence threshold", fontsize=12)
    ax.set_ylabel("Median Accuracy (%) — 10-fold CV", fontsize=12)
    ax.set_title("MLP Classification Accuracy vs Feature Subset Size\n(ETF Trend Classification Replication)", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(sorted(summary_df["selected_n"].unique()))

    plt.tight_layout()
    out_path = RESULTS_DIR / "exp1_accuracy_trajectories.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved accuracy trajectory plot to {out_path}.")


def _plot_feature_counts(all_etf_results: dict) -> None:
    """Plot feature counts per Selected(n) for all ETFs."""
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = {"ECH": "#1f77b4", "EWZ": "#ff7f0e", "IVV": "#2ca02c"}
    width = 0.25
    x_vals = None

    for i, ticker in enumerate(TICKERS):
        if ticker not in all_etf_results:
            continue
        selected_sets = all_etf_results[ticker]["selected_sets"]
        ns = sorted(int(k) for k in selected_sets.keys())
        counts = [len(selected_sets[str(n)]) for n in ns]

        if x_vals is None:
            x_vals = np.array(ns)

        offset = (i - 1) * width
        ax.bar(
            x_vals + offset,
            counts,
            width=width,
            label=ticker,
            color=colors.get(ticker, "gray"),
            alpha=0.8,
        )

    ax.set_xlabel("Selected(n)", fontsize=12)
    ax.set_ylabel("Number of Features", fontsize=12)
    ax.set_title("Feature Count per Selected(n) Subset by ETF", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")
    if x_vals is not None:
        ax.set_xticks(x_vals)

    plt.tight_layout()
    out_path = RESULTS_DIR / "exp1_feature_counts.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved feature count plot to {out_path}.")


if __name__ == "__main__":
    setup_logging(logging.INFO)
    results = run_experiment_1(window="b", force_refresh=False)
    logger.info("Experiment 1 finished.")
