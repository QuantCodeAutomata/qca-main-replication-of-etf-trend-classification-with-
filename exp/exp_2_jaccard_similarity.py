"""
Experiment 2: Cross-ETF similarity analysis of Selected(5) feature sets.

Compares Selected(5) feature sets for ECH, EWZ, and IVV using Jaccard distance.
Tests whether emerging-market ETFs (ECH, EWZ) share more similar salient
technical features with each other than either does with IVV.

Expected paper results:
- J(ECH, EWZ) ≈ 0.33 (closest pair)
- J(ECH, IVV) ≈ 0.64
- J(EWZ, IVV) ≈ 0.53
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
from src.similarity import (
    compute_pairwise_jaccard,
    compute_overlap_summary,
    compute_common_across_all,
    verify_em_similarity_hypothesis,
)
from data.download_data import TICKERS

logger = logging.getLogger(__name__)

RESULTS_DIR = results_dir()
DATA_DIR = data_dir()


def load_selected_5(ticker: str) -> list[str]:
    """
    Load the Selected(5) feature set for a given ETF from saved results.

    Parameters
    ----------
    ticker : str
        ETF ticker symbol.

    Returns
    -------
    list[str]
        Selected(5) feature names.
    """
    selected_path = RESULTS_DIR / f"{ticker}_selected_sets.json"
    if not selected_path.exists():
        raise FileNotFoundError(
            f"Selected sets not found for {ticker} at {selected_path}. "
            "Run Experiment 1 first."
        )
    with open(selected_path) as f:
        selected_sets = json.load(f)

    if "5" not in selected_sets:
        logger.warning(f"{ticker}: Selected(5) is empty or not available.")
        return []

    return selected_sets["5"]


def run_experiment_2() -> dict:
    """
    Run the cross-ETF Jaccard similarity analysis.

    Returns
    -------
    dict
        Full similarity analysis results.
    """
    set_global_seeds(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("EXPERIMENT 2: Cross-ETF Jaccard Similarity Analysis")
    logger.info("=" * 70)

    # ─── Load Selected(5) sets ────────────────────────────────────────────────
    logger.info("\n[Step 1] Loading Selected(5) feature sets...")
    selected_5 = {}
    for ticker in TICKERS:
        try:
            features = load_selected_5(ticker)
            selected_5[ticker] = features
            logger.info(f"  {ticker} Selected(5): {len(features)} features: {features}")
        except FileNotFoundError as e:
            logger.error(str(e))
            return {}

    # ─── Pairwise Jaccard distances ───────────────────────────────────────────
    logger.info("\n[Step 2] Computing pairwise Jaccard distances...")
    dist_matrix = compute_pairwise_jaccard(selected_5)
    logger.info(f"\nJaccard Distance Matrix:\n{dist_matrix.round(4).to_string()}")

    dist_path = RESULTS_DIR / "exp2_jaccard_distance_matrix.csv"
    dist_matrix.to_csv(dist_path)
    logger.info(f"Saved distance matrix to {dist_path}.")

    # ─── Overlap summary ─────────────────────────────────────────────────────
    logger.info("\n[Step 3] Computing overlap summaries...")
    overlap = compute_overlap_summary(selected_5)

    for pair_key, stats in overlap.items():
        logger.info(f"\n  {pair_key}:")
        logger.info(f"    Jaccard distance: {stats['jaccard_distance']:.4f}")
        logger.info(f"    Jaccard similarity: {stats['jaccard_similarity']:.4f}")
        logger.info(f"    Intersection ({stats['n_intersection']}): {stats['intersection']}")
        logger.info(f"    Union ({stats['n_union']}): {stats['union']}")

    overlap_path = RESULTS_DIR / "exp2_overlap_summary.json"
    save_json(overlap, overlap_path)

    # ─── Common features across all ETFs ─────────────────────────────────────
    logger.info("\n[Step 4] Computing common features across all ETFs...")
    common = compute_common_across_all(selected_5)

    logger.info(f"  Features in all three ETFs ({common['n_all_three']}): "
                f"{common['all_three']}")
    if "ECH_EWZ_only" in common:
        logger.info(f"  Features in ECH+EWZ only ({common['n_ECH_EWZ_only']}): "
                    f"{common['ECH_EWZ_only']}")

    common_path = RESULTS_DIR / "exp2_common_features.json"
    save_json(common, common_path)

    # ─── Hypothesis verification ──────────────────────────────────────────────
    logger.info("\n[Step 5] Verifying emerging-market similarity hypothesis...")
    hypothesis = verify_em_similarity_hypothesis(dist_matrix)

    logger.info(f"\n  Paper expected: J(ECH,EWZ)≈0.33, J(ECH,IVV)≈0.64, J(EWZ,IVV)≈0.53")
    logger.info(f"  Replicated:     J(ECH,EWZ)={hypothesis.get('J_ECH_EWZ', 'N/A'):.4f}, "
                f"J(ECH,IVV)={hypothesis.get('J_ECH_IVV', 'N/A'):.4f}, "
                f"J(EWZ,IVV)={hypothesis.get('J_EWZ_IVV', 'N/A'):.4f}")
    logger.info(f"  Hypothesis confirmed: {hypothesis.get('hypothesis_confirmed', 'N/A')}")

    hypothesis_path = RESULTS_DIR / "exp2_hypothesis_test.json"
    save_json(hypothesis, hypothesis_path)

    # ─── Visualizations ──────────────────────────────────────────────────────
    _plot_jaccard_heatmap(dist_matrix)
    _plot_feature_overlap_bars(selected_5, overlap)

    # ─── Summary table ────────────────────────────────────────────────────────
    summary_rows = []
    for pair_key, stats in overlap.items():
        summary_rows.append({
            "pair": pair_key,
            "n_A": stats["n_a"],
            "n_B": stats["n_b"],
            "n_intersection": stats["n_intersection"],
            "n_union": stats["n_union"],
            "jaccard_distance": round(stats["jaccard_distance"], 4),
            "jaccard_similarity": round(stats["jaccard_similarity"], 4),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_path = RESULTS_DIR / "exp2_jaccard_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"\nJaccard Summary:\n{summary_df.to_string(index=False)}")

    results = {
        "selected_5": selected_5,
        "dist_matrix": dist_matrix.to_dict(),
        "overlap": overlap,
        "common": common,
        "hypothesis": hypothesis,
    }

    logger.info("\n[Experiment 2 Complete]")
    return results


def _plot_jaccard_heatmap(dist_matrix: pd.DataFrame) -> None:
    """Plot Jaccard distance heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))

    mask = np.zeros_like(dist_matrix.values, dtype=bool)
    np.fill_diagonal(mask, True)

    sns.heatmap(
        dist_matrix,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        ax=ax,
        vmin=0,
        vmax=1,
        linewidths=0.5,
        mask=mask,
        annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_title("Jaccard Distance Matrix — Selected(5) Feature Sets", fontsize=13)
    ax.set_xlabel("ETF", fontsize=12)
    ax.set_ylabel("ETF", fontsize=12)

    plt.tight_layout()
    out_path = RESULTS_DIR / "exp2_jaccard_heatmap.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved Jaccard heatmap to {out_path}.")


def _plot_feature_overlap_bars(
    selected_5: dict[str, list[str]],
    overlap: dict,
) -> None:
    """Plot feature overlap bar chart for ETF pairs."""
    pairs = list(overlap.keys())
    n_intersection = [overlap[p]["n_intersection"] for p in pairs]
    n_union = [overlap[p]["n_union"] for p in pairs]
    jaccard_sim = [overlap[p]["jaccard_similarity"] for p in pairs]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Bar chart: intersection vs union
    x = np.arange(len(pairs))
    width = 0.35
    axes[0].bar(x - width / 2, n_union, width, label="Union", color="#4c72b0", alpha=0.8)
    axes[0].bar(x + width / 2, n_intersection, width, label="Intersection", color="#dd8452", alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(pairs, fontsize=11)
    axes[0].set_ylabel("Number of Features", fontsize=11)
    axes[0].set_title("Feature Set Overlap: Union vs Intersection", fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3, axis="y")

    # Bar chart: Jaccard similarity
    colors = ["#2ca02c" if s > 0.5 else "#d62728" for s in jaccard_sim]
    axes[1].bar(pairs, jaccard_sim, color=colors, alpha=0.8)
    axes[1].set_ylabel("Jaccard Similarity", fontsize=11)
    axes[1].set_title("Jaccard Similarity Between ETF Pairs", fontsize=12)
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, alpha=0.3, axis="y")
    for i, (pair, sim) in enumerate(zip(pairs, jaccard_sim)):
        axes[1].text(i, sim + 0.02, f"{sim:.3f}", ha="center", fontsize=11)

    plt.tight_layout()
    out_path = RESULTS_DIR / "exp2_feature_overlap.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved feature overlap plot to {out_path}.")


if __name__ == "__main__":
    setup_logging(logging.INFO)
    results = run_experiment_2()
    logger.info("Experiment 2 finished.")
