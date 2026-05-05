"""
Tests for src/mlp_evaluation.py

Verifies:
- MLP hidden layer size formula: h = int((p + c) / 2)
- Cross-validation produces correct number of folds
- Accuracy values are in [0, 1]
- Results structure is correct
- Early-stopping variant works
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mlp_evaluation import (
    build_mlp,
    build_mlp_early_stopping,
    evaluate_feature_subset,
    evaluate_feature_subset_early_stopping,
    summarize_results,
    MLP_ACTIVATION,
    MLP_SOLVER,
    MLP_EARLY_STOPPING,
    CV_N_SPLITS,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def make_classification_data(
    n_samples: int = 200,
    n_features: int = 10,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Create synthetic normalized classification data."""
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
# Tests: build_mlp
# ─────────────────────────────────────────────────────────────────────────────

def test_build_mlp_hidden_layer_size():
    """Hidden layer size should be int((p + c) / 2)."""
    for p in [10, 54, 100, 216]:
        mlp = build_mlp(p, n_classes=2)
        expected_h = int((p + 2) / 2)
        assert mlp.hidden_layer_sizes == (expected_h,), (
            f"For p={p}: expected h={expected_h}, got {mlp.hidden_layer_sizes}"
        )


def test_build_mlp_activation():
    """MLP should use logistic activation."""
    mlp = build_mlp(10)
    assert mlp.activation == MLP_ACTIVATION


def test_build_mlp_solver():
    """MLP should use lbfgs solver."""
    mlp = build_mlp(10)
    assert mlp.solver == MLP_SOLVER


def test_build_mlp_no_early_stopping():
    """Main MLP should have early_stopping=False."""
    mlp = build_mlp(10)
    assert mlp.early_stopping == MLP_EARLY_STOPPING


def test_build_mlp_learning_rate_init():
    """MLP learning rate init should be 0.03."""
    mlp = build_mlp(10)
    assert mlp.learning_rate_init == 0.03


def test_build_mlp_max_iter():
    """MLP max_iter should be 5000."""
    mlp = build_mlp(10)
    assert mlp.max_iter == 5000


def test_build_mlp_momentum():
    """MLP momentum should be 0.2."""
    mlp = build_mlp(10)
    assert mlp.momentum == 0.2


# ─────────────────────────────────────────────────────────────────────────────
# Tests: build_mlp_early_stopping
# ─────────────────────────────────────────────────────────────────────────────

def test_build_mlp_early_stopping_enabled():
    """Early-stopping MLP should have early_stopping=True."""
    mlp = build_mlp_early_stopping(10)
    assert mlp.early_stopping is True


def test_build_mlp_early_stopping_solver():
    """Early-stopping MLP should use adam solver (lbfgs doesn't support ES)."""
    mlp = build_mlp_early_stopping(10)
    assert mlp.solver == "adam"


def test_build_mlp_early_stopping_hidden_layer():
    """Early-stopping MLP should use same hidden layer formula."""
    for p in [10, 54, 216]:
        mlp = build_mlp_early_stopping(p)
        expected_h = int((p + 2) / 2)
        assert mlp.hidden_layer_sizes == (expected_h,)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: evaluate_feature_subset
# ─────────────────────────────────────────────────────────────────────────────

def test_evaluate_feature_subset_fold_count():
    """Should produce exactly CV_N_SPLITS fold accuracies."""
    X, y = make_classification_data(200, 10)
    features = list(X.columns)
    result = evaluate_feature_subset(X, y, features, n_splits=5)
    assert len(result["fold_accuracies"]) == 5


def test_evaluate_feature_subset_accuracy_range():
    """Fold accuracies should be in [0, 1]."""
    X, y = make_classification_data(200, 10)
    features = list(X.columns)
    result = evaluate_feature_subset(X, y, features, n_splits=5)
    for acc in result["fold_accuracies"]:
        assert 0.0 <= acc <= 1.0, f"Accuracy {acc} out of [0, 1]"


def test_evaluate_feature_subset_median_accuracy():
    """Median accuracy should equal numpy median of fold accuracies."""
    X, y = make_classification_data(200, 10)
    features = list(X.columns)
    result = evaluate_feature_subset(X, y, features, n_splits=5)
    expected_median = float(np.median(result["fold_accuracies"]))
    assert abs(result["median_accuracy"] - expected_median) < 1e-10


def test_evaluate_feature_subset_mean_accuracy():
    """Mean accuracy should equal numpy mean of fold accuracies."""
    X, y = make_classification_data(200, 10)
    features = list(X.columns)
    result = evaluate_feature_subset(X, y, features, n_splits=5)
    expected_mean = float(np.mean(result["fold_accuracies"]))
    assert abs(result["mean_accuracy"] - expected_mean) < 1e-10


def test_evaluate_feature_subset_n_features():
    """Result should record correct number of features."""
    X, y = make_classification_data(200, 10)
    features = list(X.columns)[:5]
    result = evaluate_feature_subset(X, y, features, n_splits=5)
    assert result["n_features"] == 5


def test_evaluate_feature_subset_fit_times():
    """Fit times should be positive."""
    X, y = make_classification_data(200, 10)
    features = list(X.columns)
    result = evaluate_feature_subset(X, y, features, n_splits=5)
    for t in result["fit_times"]:
        assert t >= 0, f"Fit time {t} should be non-negative"


# ─────────────────────────────────────────────────────────────────────────────
# Tests: evaluate_feature_subset_early_stopping
# ─────────────────────────────────────────────────────────────────────────────

def test_evaluate_early_stopping_fold_count():
    """Early-stopping evaluation should produce correct fold count."""
    X, y = make_classification_data(200, 10)
    features = list(X.columns)
    result = evaluate_feature_subset_early_stopping(X, y, features, n_splits=5)
    assert len(result["fold_accuracies"]) == 5


def test_evaluate_early_stopping_accuracy_range():
    """Early-stopping fold accuracies should be in [0, 1]."""
    X, y = make_classification_data(200, 10)
    features = list(X.columns)
    result = evaluate_feature_subset_early_stopping(X, y, features, n_splits=5)
    for acc in result["fold_accuracies"]:
        assert 0.0 <= acc <= 1.0


def test_evaluate_early_stopping_regime_label():
    """Early-stopping result should have regime='early_stopping_adam'."""
    X, y = make_classification_data(200, 10)
    features = list(X.columns)
    result = evaluate_feature_subset_early_stopping(X, y, features, n_splits=5)
    assert result["regime"] == "early_stopping_adam"


# ─────────────────────────────────────────────────────────────────────────────
# Tests: summarize_results
# ─────────────────────────────────────────────────────────────────────────────

def test_summarize_results_columns():
    """Summary DataFrame should have expected columns."""
    X, y = make_classification_data(200, 10)
    features = list(X.columns)
    eval_results = {
        0: evaluate_feature_subset(X, y, features, n_splits=5),
        1: evaluate_feature_subset(X, y, features[:5], n_splits=5),
    }
    summary = summarize_results(eval_results, ticker="TEST")
    expected_cols = {
        "ticker", "selected_n", "n_features", "hidden_layer_size",
        "median_accuracy", "mean_accuracy", "std_accuracy",
    }
    assert expected_cols.issubset(set(summary.columns))


def test_summarize_results_accuracy_percentage():
    """Summary accuracies should be in percentage form (0-100)."""
    X, y = make_classification_data(200, 10)
    features = list(X.columns)
    eval_results = {0: evaluate_feature_subset(X, y, features, n_splits=5)}
    summary = summarize_results(eval_results, ticker="TEST")
    assert summary["median_accuracy"].iloc[0] <= 100.0
    assert summary["median_accuracy"].iloc[0] >= 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Tests: edge cases
# ─────────────────────────────────────────────────────────────────────────────

def test_evaluate_single_feature():
    """Should handle single-feature subset."""
    X, y = make_classification_data(200, 10)
    features = [list(X.columns)[0]]
    result = evaluate_feature_subset(X, y, features, n_splits=5)
    assert result["n_features"] == 1
    assert len(result["fold_accuracies"]) == 5


def test_evaluate_all_features():
    """Should handle all features."""
    X, y = make_classification_data(200, 10)
    features = list(X.columns)
    result = evaluate_feature_subset(X, y, features, n_splits=5)
    assert result["n_features"] == 10
