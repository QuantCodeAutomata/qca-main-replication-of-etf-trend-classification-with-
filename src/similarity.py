"""
Cross-ETF similarity analysis using Jaccard distance.

Compares Selected(5) feature sets across ECH, EWZ, and IVV to test
whether emerging-market ETFs (ECH, EWZ) share more similar salient
technical features than either does with the developed-market ETF (IVV).

Jaccard distance: J(A, B) = |A △ B| / |A ∪ B| = 1 - |A ∩ B| / |A ∪ B|

# Custom — Context7 found no library equivalent for this exact ETF similarity analysis
"""

import logging
from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def jaccard_distance(set_a: set, set_b: set) -> float:
    """
    Compute Jaccard distance between two sets.

    J(A, B) = |A △ B| / |A ∪ B| = 1 - |A ∩ B| / |A ∪ B|

    Parameters
    ----------
    set_a : set
        First feature set.
    set_b : set
        Second feature set.

    Returns
    -------
    float
        Jaccard distance in [0, 1]. Returns 1.0 if both sets are empty.
    """
    union = set_a | set_b
    if not union:
        return 1.0
    intersection = set_a & set_b
    return 1.0 - len(intersection) / len(union)


def jaccard_similarity(set_a: set, set_b: set) -> float:
    """
    Compute Jaccard similarity (Jaccard index) between two sets.

    Parameters
    ----------
    set_a : set
        First feature set.
    set_b : set
        Second feature set.

    Returns
    -------
    float
        Jaccard similarity in [0, 1].
    """
    return 1.0 - jaccard_distance(set_a, set_b)


def compute_pairwise_jaccard(
    selected_sets: dict[str, list[str]],
) -> pd.DataFrame:
    """
    Compute pairwise Jaccard distance matrix for ETF feature sets.

    Parameters
    ----------
    selected_sets : dict[str, list[str]]
        Mapping from ETF ticker to list of selected feature names.

    Returns
    -------
    pd.DataFrame
        Symmetric distance matrix with tickers as index and columns.
    """
    tickers = list(selected_sets.keys())
    n = len(tickers)
    dist_matrix = np.zeros((n, n))

    for i, ticker_a in enumerate(tickers):
        for j, ticker_b in enumerate(tickers):
            if i == j:
                dist_matrix[i, j] = 0.0
            else:
                set_a = set(selected_sets[ticker_a])
                set_b = set(selected_sets[ticker_b])
                dist_matrix[i, j] = jaccard_distance(set_a, set_b)

    return pd.DataFrame(dist_matrix, index=tickers, columns=tickers)


def compute_overlap_summary(
    selected_sets: dict[str, list[str]],
) -> dict:
    """
    Compute detailed overlap statistics for all ETF pairs.

    Parameters
    ----------
    selected_sets : dict[str, list[str]]
        Mapping from ETF ticker to list of selected feature names.

    Returns
    -------
    dict
        Nested dict with pairwise overlap statistics:
        - intersection: common features
        - union: all features
        - symmetric_difference: features in one but not both
        - jaccard_distance: float
        - jaccard_similarity: float
        - n_intersection: count
        - n_union: count
    """
    tickers = list(selected_sets.keys())
    summary = {}

    for ticker_a, ticker_b in combinations(tickers, 2):
        set_a = set(selected_sets[ticker_a])
        set_b = set(selected_sets[ticker_b])

        intersection = sorted(set_a & set_b)
        union = sorted(set_a | set_b)
        sym_diff = sorted(set_a ^ set_b)
        only_a = sorted(set_a - set_b)
        only_b = sorted(set_b - set_a)

        pair_key = f"{ticker_a}-{ticker_b}"
        summary[pair_key] = {
            "ticker_a": ticker_a,
            "ticker_b": ticker_b,
            "n_a": len(set_a),
            "n_b": len(set_b),
            "intersection": intersection,
            "n_intersection": len(intersection),
            "union": union,
            "n_union": len(union),
            "symmetric_difference": sym_diff,
            "n_symmetric_difference": len(sym_diff),
            f"only_{ticker_a}": only_a,
            f"only_{ticker_b}": only_b,
            "jaccard_distance": jaccard_distance(set_a, set_b),
            "jaccard_similarity": jaccard_similarity(set_a, set_b),
        }

    return summary


def compute_common_across_all(
    selected_sets: dict[str, list[str]],
) -> dict:
    """
    Find features common across all ETFs and subsets thereof.

    Parameters
    ----------
    selected_sets : dict[str, list[str]]
        Mapping from ETF ticker to list of selected feature names.

    Returns
    -------
    dict
        - 'all_three': features in all three ETF sets
        - 'emerging_market_only': features in ECH and EWZ but not IVV
        - 'per_ticker': features unique to each ETF
    """
    tickers = list(selected_sets.keys())
    sets = {t: set(selected_sets[t]) for t in tickers}

    result = {}

    # Common to all
    all_common = sorted(set.intersection(*sets.values()))
    result["all_three"] = all_common
    result["n_all_three"] = len(all_common)

    # Emerging market pair (ECH + EWZ) if both present
    if "ECH" in sets and "EWZ" in sets:
        em_common = sorted(sets["ECH"] & sets["EWZ"])
        em_only = sorted((sets["ECH"] & sets["EWZ"]) - sets.get("IVV", set()))
        result["ECH_EWZ_common"] = em_common
        result["ECH_EWZ_only"] = em_only
        result["n_ECH_EWZ_common"] = len(em_common)
        result["n_ECH_EWZ_only"] = len(em_only)

    # Unique to each ticker
    for ticker in tickers:
        others = set.union(*[s for t, s in sets.items() if t != ticker])
        unique = sorted(sets[ticker] - others)
        result[f"unique_{ticker}"] = unique
        result[f"n_unique_{ticker}"] = len(unique)

    return result


def verify_em_similarity_hypothesis(
    dist_matrix: pd.DataFrame,
) -> dict:
    """
    Verify the paper's hypothesis: J(ECH, EWZ) < J(ECH, IVV) and J(EWZ, IVV).

    Parameters
    ----------
    dist_matrix : pd.DataFrame
        Pairwise Jaccard distance matrix.

    Returns
    -------
    dict
        Hypothesis test results with distances and boolean outcomes.
    """
    result = {}

    if "ECH" in dist_matrix.index and "EWZ" in dist_matrix.index:
        j_ech_ewz = dist_matrix.loc["ECH", "EWZ"]
        result["J_ECH_EWZ"] = j_ech_ewz

        if "IVV" in dist_matrix.index:
            j_ech_ivv = dist_matrix.loc["ECH", "IVV"]
            j_ewz_ivv = dist_matrix.loc["EWZ", "IVV"]
            result["J_ECH_IVV"] = j_ech_ivv
            result["J_EWZ_IVV"] = j_ewz_ivv

            result["hypothesis_ECH_EWZ_closer_than_ECH_IVV"] = bool(j_ech_ewz < j_ech_ivv)
            result["hypothesis_ECH_EWZ_closer_than_EWZ_IVV"] = bool(j_ech_ewz < j_ewz_ivv)
            result["hypothesis_confirmed"] = bool(
                j_ech_ewz < j_ech_ivv and j_ech_ewz < j_ewz_ivv
            )

            logger.info(
                f"Jaccard distances: "
                f"ECH-EWZ={j_ech_ewz:.4f}, "
                f"ECH-IVV={j_ech_ivv:.4f}, "
                f"EWZ-IVV={j_ewz_ivv:.4f}"
            )
            logger.info(
                f"Hypothesis (ECH-EWZ closest): "
                f"{'CONFIRMED' if result['hypothesis_confirmed'] else 'NOT CONFIRMED'}"
            )

    return result
