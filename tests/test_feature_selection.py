"""
Tests for src/feature_selection.py

Verifies:
- Each method returns exactly subset_size features
- Selected(n) sets are properly nested (Selected(n+1) ⊆ Selected(n))
- Selected(0) = all features
- Deterministic tie-breaking
- Mathematical properties of each method
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.feature_selection import (
    select_low_variance,
    select_chi_squared,
    select_lasso,
    select_tree_importance,
    select_pearson_correlation,
    select_pfa,
    select_mad,
    select_dispersion_ratio,
    run_all_feature_selection,
    build_selected_sets,
    get_feature_recurrence_counts,
    _quartile_size,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def make_feature_data(
    n_samples: int = 200,
    n_features: int = 20,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Create synthetic normalized feature data and binary labels."""
    np.random.seed(seed)
    X = pd.DataFrame(
        np.random.rand(n_samples, n_features),
        columns=[f"feat_{i:03d}" for i in range(n_features)],
    )
    y = pd.Series(
        np.where(np.random.rand(n_samples) > 0.5, 1, -1),
        name="Gamma",
    )
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# Tests: quartile size
# ─────────────────────────────────────────────────────────────────────────────

def test_quartile_size_216():
    """For 216 features, quartile size should be 54."""
    assert _quartile_size(216) == 54


def test_quartile_size_20():
    """For 20 features, quartile size should be 5."""
    assert _quartile_size(20) == 5


# ─────────────────────────────────────────────────────────────────────────────
# Tests: individual methods
# ─────────────────────────────────────────────────────────────────────────────

def test_low_variance_subset_size():
    """Low variance method should return exactly subset_size features."""
    X, y = make_feature_data(200, 20)
    subset_size = 5
    selected, scores = select_low_variance(X, subset_size)
    assert len(selected) == subset_size
    assert len(scores) == 20


def test_low_variance_features_valid():
    """Selected features should be valid column names."""
    X, y = make_feature_data(200, 20)
    selected, _ = select_low_variance(X, 5)
    for f in selected:
        assert f in X.columns, f"Feature '{f}' not in X.columns"


def test_chi_squared_subset_size():
    """Chi-squared method should return exactly subset_size features."""
    X, y = make_feature_data(200, 20)
    selected, scores = select_chi_squared(X, y, 5)
    assert len(selected) == 5
    assert len(scores) == 20


def test_chi_squared_scores_nonnegative():
    """Chi-squared scores should be non-negative."""
    X, y = make_feature_data(200, 20)
    _, scores = select_chi_squared(X, y, 5)
    assert (scores >= 0).all(), "Chi-squared scores must be non-negative"


def test_lasso_subset_size():
    """LASSO method should return exactly subset_size features."""
    X, y = make_feature_data(200, 20)
    selected, scores = select_lasso(X, y, 5)
    assert len(selected) == 5
    assert len(scores) == 20


def test_lasso_scores_nonnegative():
    """LASSO absolute coefficient scores should be non-negative."""
    X, y = make_feature_data(200, 20)
    _, scores = select_lasso(X, y, 5)
    assert (scores >= 0).all(), "LASSO scores (|coef|) must be non-negative"


def test_tree_importance_subset_size():
    """Tree importance method should return exactly subset_size features."""
    X, y = make_feature_data(200, 20)
    selected, scores = select_tree_importance(X, y, 5)
    assert len(selected) == 5
    assert len(scores) == 20


def test_tree_importance_scores_sum_to_one():
    """Tree importance scores should sum to approximately 1."""
    X, y = make_feature_data(200, 20)
    _, scores = select_tree_importance(X, y, 5)
    assert abs(scores.sum() - 1.0) < 0.01, (
        f"Tree importance scores should sum to ~1, got {scores.sum():.4f}"
    )


def test_pearson_subset_size():
    """Pearson correlation method should return exactly subset_size features."""
    X, y = make_feature_data(200, 20)
    selected, scores = select_pearson_correlation(X, y, 5)
    assert len(selected) == 5
    assert len(scores) == 20


def test_pearson_scores_in_range():
    """Pearson |correlation| scores should be in [0, 1]."""
    X, y = make_feature_data(200, 20)
    _, scores = select_pearson_correlation(X, y, 5)
    assert (scores >= 0).all(), "Pearson |r| must be >= 0"
    assert (scores <= 1 + 1e-10).all(), "Pearson |r| must be <= 1"


def test_pfa_subset_size():
    """PFA method should return exactly subset_size features."""
    X, y = make_feature_data(200, 20)
    selected, scores = select_pfa(X, 5)
    assert len(selected) == 5, f"Expected 5 features, got {len(selected)}"
    assert len(scores) == 20


def test_pfa_features_valid():
    """PFA selected features should be valid column names."""
    X, y = make_feature_data(200, 20)
    selected, _ = select_pfa(X, 5)
    for f in selected:
        assert f in X.columns, f"PFA feature '{f}' not in X.columns"


def test_mad_subset_size():
    """MAD method should return exactly subset_size features."""
    X, y = make_feature_data(200, 20)
    selected, scores = select_mad(X, 5)
    assert len(selected) == 5
    assert len(scores) == 20


def test_mad_scores_nonnegative():
    """MAD scores should be non-negative."""
    X, y = make_feature_data(200, 20)
    _, scores = select_mad(X, 5)
    assert (scores >= 0).all(), "MAD scores must be non-negative"


def test_dispersion_ratio_subset_size():
    """Dispersion ratio method should return exactly subset_size features."""
    X, y = make_feature_data(200, 20)
    selected, scores = select_dispersion_ratio(X, 5)
    assert len(selected) == 5
    assert len(scores) == 20


def test_dispersion_ratio_scores_finite():
    """Dispersion ratio scores should be finite (no inf/nan)."""
    X, y = make_feature_data(200, 20)
    _, scores = select_dispersion_ratio(X, 5)
    assert np.isfinite(scores).all(), "DR scores must be finite"


def test_dispersion_ratio_with_zeros():
    """DR should handle features with zero values (min-max creates zeros)."""
    X, y = make_feature_data(200, 20)
    # Force some zeros (as min-max normalization would create)
    X.iloc[:, 0] = 0.0
    selected, scores = select_dispersion_ratio(X, 5)
    assert len(selected) == 5
    assert np.isfinite(scores).all()


# ─────────────────────────────────────────────────────────────────────────────
# Tests: run_all_feature_selection
# ─────────────────────────────────────────────────────────────────────────────

def test_run_all_feature_selection_methods():
    """Should return results for all 8 methods."""
    X, y = make_feature_data(200, 20)
    results = run_all_feature_selection(X, y, subset_size=5)
    expected_methods = {"LV", "CHI2", "LASSO", "TREE", "PEARSON", "PFA", "MAD", "DR"}
    assert set(results.keys()) == expected_methods


def test_run_all_feature_selection_subset_sizes():
    """Each method should select exactly subset_size features."""
    X, y = make_feature_data(200, 20)
    subset_size = 5
    results = run_all_feature_selection(X, y, subset_size=subset_size)
    for method, result in results.items():
        assert len(result["selected"]) == subset_size, (
            f"Method {method} selected {len(result['selected'])} features, "
            f"expected {subset_size}"
        )


def test_run_all_feature_selection_no_duplicates():
    """Each method's selected features should have no duplicates."""
    X, y = make_feature_data(200, 20)
    results = run_all_feature_selection(X, y, subset_size=5)
    for method, result in results.items():
        selected = result["selected"]
        assert len(selected) == len(set(selected)), (
            f"Method {method} has duplicate features in selected set"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tests: build_selected_sets
# ─────────────────────────────────────────────────────────────────────────────

def test_build_selected_sets_selected_0():
    """Selected(0) should equal all features."""
    X, y = make_feature_data(200, 20)
    results = run_all_feature_selection(X, y, subset_size=5)
    all_features = list(X.columns)
    selected_sets = build_selected_sets(results, all_features)
    assert 0 in selected_sets
    assert sorted(selected_sets[0]) == sorted(all_features)


def test_build_selected_sets_nested():
    """Selected(n+1) should be a subset of Selected(n)."""
    X, y = make_feature_data(200, 20)
    results = run_all_feature_selection(X, y, subset_size=5)
    all_features = list(X.columns)
    selected_sets = build_selected_sets(results, all_features)

    ns = sorted(selected_sets.keys())
    for i in range(len(ns) - 1):
        n_lower = ns[i]
        n_higher = ns[i + 1]
        set_lower = set(selected_sets[n_lower])
        set_higher = set(selected_sets[n_higher])
        assert set_higher.issubset(set_lower), (
            f"Selected({n_higher}) is not a subset of Selected({n_lower})"
        )


def test_build_selected_sets_decreasing_size():
    """Selected(n) should have non-increasing size as n increases."""
    X, y = make_feature_data(200, 20)
    results = run_all_feature_selection(X, y, subset_size=5)
    all_features = list(X.columns)
    selected_sets = build_selected_sets(results, all_features)

    ns = sorted(selected_sets.keys())
    sizes = [len(selected_sets[n]) for n in ns]
    for i in range(len(sizes) - 1):
        assert sizes[i] >= sizes[i + 1], (
            f"Selected({ns[i]}) size {sizes[i]} < Selected({ns[i+1]}) size {sizes[i+1]}"
        )


def test_build_selected_sets_selected_8_subset():
    """Selected(8) should only contain features selected by all 8 methods."""
    X, y = make_feature_data(200, 20)
    results = run_all_feature_selection(X, y, subset_size=5)
    all_features = list(X.columns)
    selected_sets = build_selected_sets(results, all_features)

    if 8 in selected_sets:
        # Every feature in Selected(8) must appear in all 8 method subsets
        for f in selected_sets[8]:
            count = sum(1 for r in results.values() if f in r["selected"])
            assert count == 8, (
                f"Feature '{f}' in Selected(8) but only in {count} methods"
            )


# ─────────────────────────────────────────────────────────────────────────────
# Tests: get_feature_recurrence_counts
# ─────────────────────────────────────────────────────────────────────────────

def test_feature_recurrence_counts_shape():
    """Recurrence DataFrame should have one row per feature."""
    X, y = make_feature_data(200, 20)
    results = run_all_feature_selection(X, y, subset_size=5)
    all_features = list(X.columns)
    df = get_feature_recurrence_counts(results, all_features)
    assert len(df) == len(all_features)


def test_feature_recurrence_counts_range():
    """Recurrence counts should be in [0, 8]."""
    X, y = make_feature_data(200, 20)
    results = run_all_feature_selection(X, y, subset_size=5)
    all_features = list(X.columns)
    df = get_feature_recurrence_counts(results, all_features)
    assert df["count"].min() >= 0
    assert df["count"].max() <= 8


# ─────────────────────────────────────────────────────────────────────────────
# Tests: edge cases
# ─────────────────────────────────────────────────────────────────────────────

def test_feature_selection_single_feature():
    """Methods should handle subset_size=1."""
    X, y = make_feature_data(200, 20)
    selected, _ = select_low_variance(X, 1)
    assert len(selected) == 1


def test_feature_selection_all_features():
    """Methods should handle subset_size = n_features."""
    X, y = make_feature_data(200, 20)
    selected, _ = select_low_variance(X, 20)
    assert len(selected) == 20
    assert set(selected) == set(X.columns)


def test_deterministic_tie_breaking():
    """Feature selection should be deterministic (same result on repeated calls)."""
    X, y = make_feature_data(200, 20)
    selected_1, _ = select_low_variance(X, 5)
    selected_2, _ = select_low_variance(X, 5)
    assert selected_1 == selected_2, "Feature selection must be deterministic"
