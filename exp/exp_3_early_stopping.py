"""
Experiment 3: Supplementary comparison of early-stopping vs main MLP configuration.

Compares the paper's main MLP setup (lbfgs, no early stopping) against
a supplementary early-stopping variant (adam) for:
- Full 216-feature set (Selected(0))
- Selected(5) feature set

Note: sklearn early_stopping is not supported with solver='lbfgs'.
The supplementary regime uses solver='adam' as a documented approximation.
This is labeled as an ambiguity-driven replication choice.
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

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import set_global_seeds, save_json, setup_logging, results_dir, data_dir
from src.technical_features import prepare_etf_dataset, N_FEATURES_TOTAL
from src.mlp_evaluation import (
    evaluate_feature_subset,
    evaluate_feature_subset_early_stopping,
)
from data.download_data import download_all_etfs, TICKERS, DATE_WINDOWS

logger = logging.getLogger(__name__)

RESULTS_DIR = results_dir()
DATA_DIR = data_dir()


def load_selected_5(ticker: str) -> list[str]:
    """Load Selected(5) feature set from Experiment 1 results."""
    selected_path = RESULTS_DIR / f"{ticker}_selected_sets.json"
    if not selected_path.exists():
        raise FileNotFoundError(
            f"Selected sets not found for {ticker}. Run Experiment 1 first."
        )
    with open(selected_path) as f:
        selected_sets = json.load(f)
    return selected_sets.get("5", [])


def run_experiment_3(
    window: str = "b",
    force_refresh: bool = False,
) -> dict:
    """
    Run the supplementary early-stopping comparison experiment.

    Parameters
    ----------
    window : str
        Date window key.
    force_refresh : bool
        If True, re-download data.

    Returns
    -------
    dict
        Results for all ETFs and configurations.
    """
    set_global_seeds(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("EXPERIMENT 3: Early-Stopping vs Main MLP Comparison")
    logger.info(f"Date window: {window} = {DATE_WINDOWS[window]}")
    logger.info("=" * 70)

    # ─── Download data ────────────────────────────────────────────────────────
    logger.info("\n[Step 1] Loading ETF data...")
    raw_data = download_all_etfs(window=window, force_refresh=force_refresh)

    all_results = {}
    comparison_rows = []

    for ticker in TICKERS:
        logger.info(f"\n{'─' * 60}")
        logger.info(f"Processing {ticker}...")
        logger.info(f"{'─' * 60}")

        df_raw = raw_data[ticker]

        # ─── Prepare dataset ──────────────────────────────────────────────────
        logger.info(f"[Step 2] Preparing dataset for {ticker}...")
        X, y, feature_names = prepare_etf_dataset(
            df_raw,
            ticker=ticker,
            save_dir=DATA_DIR,
        )

        # ─── Load Selected(5) ─────────────────────────────────────────────────
        try:
            selected_5 = load_selected_5(ticker)
            logger.info(f"{ticker} Selected(5): {len(selected_5)} features")
        except FileNotFoundError:
            logger.warning(f"Selected(5) not found for {ticker}; skipping.")
            continue

        if not selected_5:
            logger.warning(f"{ticker}: Selected(5) is empty; skipping.")
            continue

        # ─── Evaluate four configurations ────────────────────────────────────
        configs = [
            ("Selected(0)", feature_names, "main_lbfgs"),
            ("Selected(5)", selected_5, "main_lbfgs"),
            ("Selected(0)", feature_names, "early_stopping_adam"),
            ("Selected(5)", selected_5, "early_stopping_adam"),
        ]

        ticker_results = {}

        for config_name, features, regime in configs:
            key = f"{config_name}_{regime}"
            logger.info(f"\n  [{ticker}] {config_name} ({regime})...")

            if regime == "main_lbfgs":
                result = evaluate_feature_subset(X, y, features)
                result["regime"] = "main_lbfgs"
            else:
                result = evaluate_feature_subset_early_stopping(X, y, features)

            result["config"] = config_name
            result["ticker"] = ticker
            ticker_results[key] = result

            comparison_rows.append({
                "ticker": ticker,
                "config": config_name,
                "regime": regime,
                "n_features": result["n_features"],
                "hidden_layer_size": result["hidden_layer_size"],
                "median_accuracy": result["median_accuracy"] * 100,
                "mean_accuracy": result["mean_accuracy"] * 100,
                "std_accuracy": result["std_accuracy"] * 100,
                "total_fit_time_s": result["total_fit_time"],
                "convergence_warnings": result["convergence_warnings"],
                "mean_n_iter": float(np.mean(result["n_iter"])),
            })

        all_results[ticker] = ticker_results

        # Save per-ticker results
        ticker_path = RESULTS_DIR / f"{ticker}_exp3_results.json"
        save_json(ticker_results, ticker_path)

    # ─── Summary table ────────────────────────────────────────────────────────
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_path = RESULTS_DIR / "exp3_comparison_summary.csv"
    comparison_df.to_csv(comparison_path, index=False)
    logger.info(f"\nExperiment 3 Comparison Summary:\n{comparison_df.to_string(index=False)}")

    # ─── Visualizations ──────────────────────────────────────────────────────
    _plot_regime_comparison(comparison_df)
    _plot_training_time_comparison(comparison_df)

    logger.info("\n[Experiment 3 Complete]")
    return all_results


def _plot_regime_comparison(comparison_df: pd.DataFrame) -> None:
    """Plot accuracy comparison across regimes and feature configs."""
    fig, axes = plt.subplots(1, len(TICKERS), figsize=(15, 6), sharey=True)

    for ax, ticker in zip(axes, TICKERS):
        df_t = comparison_df[comparison_df["ticker"] == ticker]
        if df_t.empty:
            continue

        configs = df_t["config"].unique()
        regimes = df_t["regime"].unique()
        x = np.arange(len(configs))
        width = 0.35

        colors = {"main_lbfgs": "#1f77b4", "early_stopping_adam": "#ff7f0e"}

        for i, regime in enumerate(regimes):
            df_r = df_t[df_t["regime"] == regime].set_index("config")
            vals = [df_r.loc[c, "median_accuracy"] if c in df_r.index else 0 for c in configs]
            offset = (i - 0.5) * width
            ax.bar(
                x + offset,
                vals,
                width,
                label=regime.replace("_", " "),
                color=colors.get(regime, "gray"),
                alpha=0.8,
            )

        ax.set_title(ticker, fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(configs, rotation=15, fontsize=9)
        ax.set_ylabel("Median Accuracy (%)" if ax == axes[0] else "", fontsize=11)
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_ylim(40, 100)

    axes[-1].legend(fontsize=9, loc="lower right")
    fig.suptitle(
        "Exp 3: Main MLP vs Early-Stopping MLP\n(Full Features vs Selected(5))",
        fontsize=13,
    )
    plt.tight_layout()
    out_path = RESULTS_DIR / "exp3_regime_comparison.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved regime comparison plot to {out_path}.")


def _plot_training_time_comparison(comparison_df: pd.DataFrame) -> None:
    """Plot training time comparison."""
    fig, ax = plt.subplots(figsize=(10, 6))

    pivot = comparison_df.pivot_table(
        index=["ticker", "config"],
        columns="regime",
        values="total_fit_time_s",
        aggfunc="mean",
    ).reset_index()

    x = np.arange(len(pivot))
    width = 0.35
    regimes = [c for c in pivot.columns if c not in ["ticker", "config"]]
    colors = {"main_lbfgs": "#1f77b4", "early_stopping_adam": "#ff7f0e"}

    for i, regime in enumerate(regimes):
        if regime not in pivot.columns:
            continue
        offset = (i - 0.5) * width
        ax.bar(
            x + offset,
            pivot[regime],
            width,
            label=regime.replace("_", " "),
            color=colors.get(regime, "gray"),
            alpha=0.8,
        )

    labels = [f"{row['ticker']}\n{row['config']}" for _, row in pivot.iterrows()]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Total CV Fit Time (seconds)", fontsize=11)
    ax.set_title("Training Time: Main MLP vs Early-Stopping MLP", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = RESULTS_DIR / "exp3_training_time.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved training time plot to {out_path}.")


if __name__ == "__main__":
    setup_logging(logging.INFO)
    results = run_experiment_3(window="b", force_refresh=False)
    logger.info("Experiment 3 finished.")
