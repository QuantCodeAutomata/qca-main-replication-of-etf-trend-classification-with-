"""
MLP evaluation module for ETF trend classification.

Implements the paper's MLP configuration and 10-fold cross-validation
for evaluating Selected(n) feature subsets.

Paper MLP configuration:
- Hidden layer size: h = int((p + c) / 2) where p = n_features, c = 2 classes
- activation = 'logistic'
- solver = 'lbfgs'
- learning_rate = 'adaptive'
- learning_rate_init = 0.03
- max_iter = 5000
- momentum = 0.2
- batch_size = 'auto'
- early_stopping = False

Cross-validation:
- StratifiedKFold(n_splits=10, shuffle=False) — paper's explicit snippet
- Headline metric: median accuracy across folds (paper's main results table)
- Also report: mean accuracy, std, per-fold accuracies

# Using sklearn MLPClassifier, StratifiedKFold — Context7 confirmed (/websites/scikit-learn_dev)
"""

import logging
import time
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier  # Context7 confirmed
from sklearn.model_selection import StratifiedKFold  # Context7 confirmed

logger = logging.getLogger(__name__)

# Paper MLP hyperparameters
MLP_ACTIVATION = "logistic"
MLP_SOLVER = "lbfgs"
MLP_LEARNING_RATE = "adaptive"
MLP_LEARNING_RATE_INIT = 0.03
MLP_MAX_ITER = 5000
MLP_MOMENTUM = 0.2
MLP_BATCH_SIZE = "auto"
MLP_EARLY_STOPPING = False

# Cross-validation settings
CV_N_SPLITS = 10
CV_SHUFFLE = False  # Paper's explicit snippet uses shuffle=False

# Random seed
RANDOM_SEED = 42


def build_mlp(n_features: int, n_classes: int = 2) -> MLPClassifier:
    """
    Build the paper's MLP classifier.

    Hidden layer size: h = int((p + c) / 2)
    where p = n_features, c = n_classes.

    # Using sklearn MLPClassifier — Context7 confirmed

    Parameters
    ----------
    n_features : int
        Number of input features (p).
    n_classes : int
        Number of output classes (c). Default = 2.

    Returns
    -------
    MLPClassifier
        Configured MLP classifier.
    """
    h = int((n_features + n_classes) / 2)
    logger.debug(f"MLP hidden layer size: h = int(({n_features} + {n_classes}) / 2) = {h}")

    return MLPClassifier(
        hidden_layer_sizes=(h,),
        activation=MLP_ACTIVATION,
        solver=MLP_SOLVER,
        learning_rate=MLP_LEARNING_RATE,
        learning_rate_init=MLP_LEARNING_RATE_INIT,
        max_iter=MLP_MAX_ITER,
        momentum=MLP_MOMENTUM,
        batch_size=MLP_BATCH_SIZE,
        early_stopping=MLP_EARLY_STOPPING,
        random_state=RANDOM_SEED,
    )


def evaluate_feature_subset(
    X: pd.DataFrame,
    y: pd.Series,
    feature_subset: list[str],
    n_splits: int = CV_N_SPLITS,
    shuffle: bool = CV_SHUFFLE,
) -> dict:
    """
    Evaluate a feature subset using MLP with k-fold cross-validation.

    Parameters
    ----------
    X : pd.DataFrame
        Full normalized feature matrix (n_samples × 216).
    y : pd.Series
        Binary label series with values in {1, -1}.
    feature_subset : list[str]
        Feature names to use for this evaluation.
    n_splits : int
        Number of CV folds.
    shuffle : bool
        Whether to shuffle data before splitting.

    Returns
    -------
    dict
        Results dictionary with keys:
        - 'n_features': number of features used
        - 'hidden_layer_size': h
        - 'fold_accuracies': list of per-fold accuracy values
        - 'mean_accuracy': mean across folds
        - 'median_accuracy': median across folds (headline metric)
        - 'std_accuracy': std across folds
        - 'fit_times': list of per-fold fit times (seconds)
        - 'n_iter': list of per-fold iteration counts
        - 'convergence_warnings': count of convergence warnings
    """
    # Select feature subset
    X_sub = X[feature_subset].values.astype(float)
    y_arr = y.values

    n_features = len(feature_subset)
    h = int((n_features + 2) / 2)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=shuffle)
    if shuffle:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

    fold_accuracies = []
    fit_times = []
    n_iters = []
    convergence_warnings = 0

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X_sub, y_arr)):
        X_train, X_test = X_sub[train_idx], X_sub[test_idx]
        y_train, y_test = y_arr[train_idx], y_arr[test_idx]

        mlp = build_mlp(n_features)

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            mlp.fit(X_train, y_train)
            for w in caught_warnings:
                if "ConvergenceWarning" in str(w.category):
                    convergence_warnings += 1

        fit_time = time.perf_counter() - t0
        accuracy = mlp.score(X_test, y_test)

        fold_accuracies.append(accuracy)
        fit_times.append(fit_time)
        n_iters.append(mlp.n_iter_)

        logger.debug(
            f"  Fold {fold_idx + 1}/{n_splits}: acc={accuracy:.4f}, "
            f"iter={mlp.n_iter_}, time={fit_time:.2f}s"
        )

    results = {
        "n_features": n_features,
        "hidden_layer_size": h,
        "fold_accuracies": fold_accuracies,
        "mean_accuracy": float(np.mean(fold_accuracies)),
        "median_accuracy": float(np.median(fold_accuracies)),
        "std_accuracy": float(np.std(fold_accuracies)),
        "fit_times": fit_times,
        "total_fit_time": float(sum(fit_times)),
        "n_iter": n_iters,
        "convergence_warnings": convergence_warnings,
    }

    logger.info(
        f"  n_features={n_features}, h={h}: "
        f"median_acc={results['median_accuracy']:.4f}, "
        f"mean_acc={results['mean_accuracy']:.4f}"
    )

    return results


def evaluate_all_selected_sets(
    X: pd.DataFrame,
    y: pd.Series,
    selected_sets: dict[int, list[str]],
    ticker: str = "",
) -> dict[int, dict]:
    """
    Evaluate all Selected(n) feature subsets for one ETF.

    Parameters
    ----------
    X : pd.DataFrame
        Full normalized feature matrix.
    y : pd.Series
        Binary label series.
    selected_sets : dict[int, list[str]]
        Mapping from n to feature list (output of build_selected_sets).
    ticker : str
        ETF ticker for logging.

    Returns
    -------
    dict[int, dict]
        Mapping from n to evaluation results dict.
    """
    all_results = {}

    for n, features in sorted(selected_sets.items()):
        logger.info(
            f"{ticker} Selected({n}): evaluating {len(features)} features..."
        )
        result = evaluate_feature_subset(X, y, features)
        result["selected_n"] = n
        result["ticker"] = ticker
        all_results[n] = result

    return all_results


def summarize_results(
    all_results: dict[int, dict],
    ticker: str = "",
) -> pd.DataFrame:
    """
    Create a summary DataFrame of cross-validation results.

    Parameters
    ----------
    all_results : dict[int, dict]
        Output of evaluate_all_selected_sets().
    ticker : str
        ETF ticker for labeling.

    Returns
    -------
    pd.DataFrame
        Summary table with columns: ticker, selected_n, n_features,
        hidden_layer_size, median_accuracy, mean_accuracy, std_accuracy,
        total_fit_time, convergence_warnings.
    """
    rows = []
    for n, result in sorted(all_results.items()):
        rows.append({
            "ticker": ticker,
            "selected_n": n,
            "n_features": result["n_features"],
            "hidden_layer_size": result["hidden_layer_size"],
            "median_accuracy": result["median_accuracy"] * 100,
            "mean_accuracy": result["mean_accuracy"] * 100,
            "std_accuracy": result["std_accuracy"] * 100,
            "total_fit_time_s": result["total_fit_time"],
            "convergence_warnings": result["convergence_warnings"],
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Supplementary: Early-stopping MLP (Exp 3)
# ─────────────────────────────────────────────────────────────────────────────

def build_mlp_early_stopping(n_features: int, n_classes: int = 2) -> MLPClassifier:
    """
    Build a supplementary MLP with early stopping.

    Note: sklearn early_stopping is not supported with solver='lbfgs'.
    We use solver='adam' as a documented approximation.
    This is labeled as an ambiguity-driven replication choice.

    Parameters
    ----------
    n_features : int
        Number of input features.
    n_classes : int
        Number of output classes.

    Returns
    -------
    MLPClassifier
        MLP with early stopping enabled (solver='adam').
    """
    h = int((n_features + n_classes) / 2)
    return MLPClassifier(
        hidden_layer_sizes=(h,),
        activation=MLP_ACTIVATION,
        solver="adam",  # Required for early_stopping; lbfgs doesn't support it
        learning_rate_init=MLP_LEARNING_RATE_INIT,
        max_iter=MLP_MAX_ITER,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=RANDOM_SEED,
    )


def evaluate_feature_subset_early_stopping(
    X: pd.DataFrame,
    y: pd.Series,
    feature_subset: list[str],
    n_splits: int = CV_N_SPLITS,
) -> dict:
    """
    Evaluate a feature subset using early-stopping MLP with k-fold CV.

    Parameters
    ----------
    X : pd.DataFrame
        Full normalized feature matrix.
    y : pd.Series
        Binary label series.
    feature_subset : list[str]
        Feature names to use.
    n_splits : int
        Number of CV folds.

    Returns
    -------
    dict
        Same structure as evaluate_feature_subset().
    """
    X_sub = X[feature_subset].values.astype(float)
    y_arr = y.values
    n_features = len(feature_subset)
    h = int((n_features + 2) / 2)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=False)

    fold_accuracies = []
    fit_times = []
    n_iters = []
    convergence_warnings = 0

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X_sub, y_arr)):
        X_train, X_test = X_sub[train_idx], X_sub[test_idx]
        y_train, y_test = y_arr[train_idx], y_arr[test_idx]

        mlp = build_mlp_early_stopping(n_features)

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            mlp.fit(X_train, y_train)
            for w in caught_warnings:
                if "ConvergenceWarning" in str(w.category):
                    convergence_warnings += 1

        fit_time = time.perf_counter() - t0
        accuracy = mlp.score(X_test, y_test)

        fold_accuracies.append(accuracy)
        fit_times.append(fit_time)
        n_iters.append(mlp.n_iter_)

    results = {
        "n_features": n_features,
        "hidden_layer_size": h,
        "fold_accuracies": fold_accuracies,
        "mean_accuracy": float(np.mean(fold_accuracies)),
        "median_accuracy": float(np.median(fold_accuracies)),
        "std_accuracy": float(np.std(fold_accuracies)),
        "fit_times": fit_times,
        "total_fit_time": float(sum(fit_times)),
        "n_iter": n_iters,
        "convergence_warnings": convergence_warnings,
        "regime": "early_stopping_adam",
    }

    logger.info(
        f"  [ES] n_features={n_features}, h={h}: "
        f"median_acc={results['median_accuracy']:.4f}"
    )

    return results
