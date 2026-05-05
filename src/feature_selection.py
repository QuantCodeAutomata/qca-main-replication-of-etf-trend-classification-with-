"""
Feature selection module implementing eight heterogeneous methods.

Methods implemented:
1. Low Variance (LV)       — rank by feature variance (descending)
2. Chi-Squared (CHI2)      — rank by chi2 statistic (descending)
3. LASSO (LASSO)           — rank by |coefficient| from L1-penalized logistic regression
4. Tree-based (TREE)       — rank by feature_importances_ from RandomForestClassifier
5. Pearson Correlation (PEARSON) — rank by |Pearson r| with binary label
6. Principal Feature Analysis (PFA) — PCA + k-means clustering on feature loadings
7. Mean Absolute Difference (MAD)  — rank by mean absolute deviation from feature mean
8. Dispersion Ratio (DR)   — rank by AM/GM ratio (epsilon-stabilized)

Paper methodology:
- Each method produces a complete ranking of all 216 features.
- First quartile (top 54 of 216) is selected per method.
- Ties broken deterministically by ascending feature name.
- Aggregation: Selected(n) = features appearing in >= n method subsets.

# Using sklearn feature_selection — Context7 confirmed (/websites/scikit-learn_dev)
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier  # Context7 confirmed
from sklearn.feature_selection import chi2  # Context7 confirmed
from sklearn.linear_model import LogisticRegression  # Context7 confirmed
from sklearn.decomposition import PCA  # Context7 confirmed
from sklearn.cluster import KMeans  # Context7 confirmed

logger = logging.getLogger(__name__)

# Global random seed for reproducibility
RANDOM_SEED = 42

# Quartile fraction for subset selection
QUARTILE_FRACTION = 0.25

# Epsilon for DR stabilization (paper inconsistency: min-max scaling creates zeros)
DR_EPSILON = 1e-12


def _quartile_size(n_features: int) -> int:
    """Return the first-quartile subset size (floor of 25% of features)."""
    return int(np.floor(n_features * QUARTILE_FRACTION))


def _rank_to_subset(
    scores: np.ndarray,
    feature_names: list[str],
    subset_size: int,
    ascending: bool = False,
) -> list[str]:
    """
    Select top-k features by score with deterministic tie-breaking.

    Parameters
    ----------
    scores : np.ndarray
        Score array of shape (n_features,).
    feature_names : list[str]
        Feature names corresponding to scores.
    subset_size : int
        Number of features to select.
    ascending : bool
        If True, lower scores are better (e.g., p-values).

    Returns
    -------
    list[str]
        Selected feature names (length = subset_size).
    """
    df = pd.DataFrame({"feature": feature_names, "score": scores})
    # Primary sort: score (descending for importance, ascending for p-values)
    # Secondary sort: feature name ascending (deterministic tie-breaking)
    df = df.sort_values(
        ["score", "feature"],
        ascending=[ascending, True],
    )
    if not ascending:
        df = df.sort_values(
            ["score", "feature"],
            ascending=[False, True],
        )
    return df["feature"].iloc[:subset_size].tolist()


# ─────────────────────────────────────────────────────────────────────────────
# Method 1: Low Variance
# ─────────────────────────────────────────────────────────────────────────────

def select_low_variance(
    X: pd.DataFrame,
    subset_size: int,
) -> tuple[list[str], np.ndarray]:
    """
    Rank features by variance (descending) and select top-k.

    Note: The paper's "low variance" method is ambiguous for continuous features.
    We implement it as ranking by variance (higher variance = more informative).
    This is a practical continuous-feature variance ranking.

    Parameters
    ----------
    X : pd.DataFrame
        Normalized feature matrix (n_samples × n_features).
    subset_size : int
        Number of features to select.

    Returns
    -------
    tuple[list[str], np.ndarray]
        (selected_features, variance_scores)
    """
    variances = X.var(axis=0).values
    feature_names = list(X.columns)
    selected = _rank_to_subset(variances, feature_names, subset_size, ascending=False)
    return selected, variances


# ─────────────────────────────────────────────────────────────────────────────
# Method 2: Chi-Squared
# ─────────────────────────────────────────────────────────────────────────────

def select_chi_squared(
    X: pd.DataFrame,
    y: pd.Series,
    subset_size: int,
) -> tuple[list[str], np.ndarray]:
    """
    Rank features by chi-squared statistic (descending) and select top-k.

    Uses sklearn.feature_selection.chi2 directly on min-max normalized
    (non-negative) features. The paper mentions discretization but does not
    specify how; we use chi2 on normalized continuous features as a
    documented approximation.

    # Using sklearn chi2 — Context7 confirmed (/websites/scikit-learn_dev)

    Parameters
    ----------
    X : pd.DataFrame
        Normalized feature matrix (values in [0, 1]).
    y : pd.Series
        Binary label series with values in {1, -1}.
    subset_size : int
        Number of features to select.

    Returns
    -------
    tuple[list[str], np.ndarray]
        (selected_features, chi2_scores)
    """
    # Encode label as {0, 1} for chi2
    y_enc = (y == 1).astype(int).values
    X_arr = X.values.astype(float)

    # Clip to [0, 1] to ensure non-negativity (min-max should already do this)
    X_arr = np.clip(X_arr, 0, None)

    chi2_scores, _ = chi2(X_arr, y_enc)
    feature_names = list(X.columns)
    selected = _rank_to_subset(chi2_scores, feature_names, subset_size, ascending=False)
    return selected, chi2_scores


# ─────────────────────────────────────────────────────────────────────────────
# Method 3: LASSO
# ─────────────────────────────────────────────────────────────────────────────

def select_lasso(
    X: pd.DataFrame,
    y: pd.Series,
    subset_size: int,
) -> tuple[list[str], np.ndarray]:
    """
    Rank features by absolute L1-penalized logistic regression coefficients.

    Uses LogisticRegression(penalty='l1', solver='liblinear') as a practical
    LASSO proxy for binary classification. Features ranked by |coefficient|.

    # Using sklearn LogisticRegression — Context7 confirmed (/websites/scikit-learn_dev)

    Parameters
    ----------
    X : pd.DataFrame
        Normalized feature matrix.
    y : pd.Series
        Binary label series with values in {1, -1}.
    subset_size : int
        Number of features to select.

    Returns
    -------
    tuple[list[str], np.ndarray]
        (selected_features, abs_coefficient_scores)
    """
    y_enc = y.values
    X_arr = X.values.astype(float)

    model = LogisticRegression(
        penalty="l1",
        solver="liblinear",
        C=0.1,
        max_iter=5000,
        random_state=RANDOM_SEED,
    )
    model.fit(X_arr, y_enc)
    coef_scores = np.abs(model.coef_[0])

    feature_names = list(X.columns)
    selected = _rank_to_subset(coef_scores, feature_names, subset_size, ascending=False)
    return selected, coef_scores


# ─────────────────────────────────────────────────────────────────────────────
# Method 4: Tree-based Feature Importance
# ─────────────────────────────────────────────────────────────────────────────

def select_tree_importance(
    X: pd.DataFrame,
    y: pd.Series,
    subset_size: int,
) -> tuple[list[str], np.ndarray]:
    """
    Rank features by RandomForestClassifier feature_importances_ (descending).

    # Using sklearn RandomForestClassifier — Context7 confirmed (/websites/scikit-learn_dev)

    Parameters
    ----------
    X : pd.DataFrame
        Normalized feature matrix.
    y : pd.Series
        Binary label series with values in {1, -1}.
    subset_size : int
        Number of features to select.

    Returns
    -------
    tuple[list[str], np.ndarray]
        (selected_features, importance_scores)
    """
    y_enc = y.values
    X_arr = X.values.astype(float)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_arr, y_enc)
    importances = model.feature_importances_

    feature_names = list(X.columns)
    selected = _rank_to_subset(importances, feature_names, subset_size, ascending=False)
    return selected, importances


# ─────────────────────────────────────────────────────────────────────────────
# Method 5: Pearson Correlation
# ─────────────────────────────────────────────────────────────────────────────

def select_pearson_correlation(
    X: pd.DataFrame,
    y: pd.Series,
    subset_size: int,
) -> tuple[list[str], np.ndarray]:
    """
    Rank features by absolute Pearson correlation with the binary label.

    # Custom — Context7 found no library equivalent for this exact ranking approach

    Parameters
    ----------
    X : pd.DataFrame
        Normalized feature matrix.
    y : pd.Series
        Binary label series with values in {1, -1}.
    subset_size : int
        Number of features to select.

    Returns
    -------
    tuple[list[str], np.ndarray]
        (selected_features, abs_correlation_scores)
    """
    y_arr = y.values.astype(float)
    correlations = np.array([
        abs(np.corrcoef(X.iloc[:, i].values, y_arr)[0, 1])
        for i in range(X.shape[1])
    ])
    # Replace NaN correlations (constant features) with 0
    correlations = np.nan_to_num(correlations, nan=0.0)

    feature_names = list(X.columns)
    selected = _rank_to_subset(correlations, feature_names, subset_size, ascending=False)
    return selected, correlations


# ─────────────────────────────────────────────────────────────────────────────
# Method 6: Principal Feature Analysis (PFA)
# ─────────────────────────────────────────────────────────────────────────────

def select_pfa(
    X: pd.DataFrame,
    subset_size: int,
) -> tuple[list[str], np.ndarray]:
    """
    Principal Feature Analysis: PCA + k-means clustering on feature loadings.

    Algorithm:
    1. Run PCA retaining enough components to explain >= 95% variance.
    2. For each feature, compute its loading vector across retained components.
    3. Cluster features into k=subset_size clusters using k-means on loadings.
    4. From each cluster, select the feature closest to the cluster centroid.
    5. Score features by their proximity to cluster centroid (inverse distance).

    The paper omits exact PFA settings; we fix n_clusters=subset_size and
    use deterministic seeds throughout.

    # Custom — Context7 found no library equivalent for PFA (paper methodology)

    Parameters
    ----------
    X : pd.DataFrame
        Normalized feature matrix.
    subset_size : int
        Number of features to select (= number of k-means clusters).

    Returns
    -------
    tuple[list[str], np.ndarray]
        (selected_features, pfa_scores) where pfa_scores are inverse distances
        to cluster centroids (higher = more representative).
    """
    X_arr = X.values.astype(float)
    feature_names = list(X.columns)
    n_features = X_arr.shape[1]

    # Step 1: PCA — retain components explaining >= 95% variance
    pca = PCA(random_state=RANDOM_SEED)
    pca.fit(X_arr)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumvar, 0.95)) + 1
    n_components = min(n_components, n_features, X_arr.shape[0])

    pca_k = PCA(n_components=n_components, random_state=RANDOM_SEED)
    pca_k.fit(X_arr)

    # Step 2: Feature loading matrix (n_features × n_components)
    # components_ shape: (n_components, n_features) → transpose
    loadings = pca_k.components_.T  # (n_features, n_components)

    # Step 3: K-means clustering on feature loadings
    kmeans = KMeans(
        n_clusters=subset_size,
        random_state=RANDOM_SEED,
        n_init=10,
    )
    kmeans.fit(loadings)
    labels = kmeans.labels_
    centroids = kmeans.cluster_centers_

    # Step 4: For each cluster, select the feature closest to centroid
    scores = np.zeros(n_features)
    selected = []

    for cluster_id in range(subset_size):
        cluster_mask = labels == cluster_id
        cluster_indices = np.where(cluster_mask)[0]

        if len(cluster_indices) == 0:
            continue

        centroid = centroids[cluster_id]
        distances = np.linalg.norm(loadings[cluster_indices] - centroid, axis=1)
        best_local_idx = np.argmin(distances)
        best_global_idx = cluster_indices[best_local_idx]

        # Score = inverse distance (higher = closer to centroid = more representative)
        min_dist = distances[best_local_idx]
        scores[best_global_idx] = 1.0 / (min_dist + 1e-10)
        selected.append(feature_names[best_global_idx])

    # If fewer than subset_size features selected (duplicate cluster assignments),
    # fill remaining slots from highest-scored unselected features
    if len(selected) < subset_size:
        remaining = [f for f in feature_names if f not in selected]
        remaining_scores = [(scores[feature_names.index(f)], f) for f in remaining]
        remaining_scores.sort(key=lambda x: (-x[0], x[1]))
        for _, f in remaining_scores[: subset_size - len(selected)]:
            selected.append(f)

    # Ensure exactly subset_size features, deterministically
    selected = sorted(set(selected))[:subset_size]

    return selected, scores


# ─────────────────────────────────────────────────────────────────────────────
# Method 7: Mean Absolute Difference (MAD)
# ─────────────────────────────────────────────────────────────────────────────

def select_mad(
    X: pd.DataFrame,
    subset_size: int,
) -> tuple[list[str], np.ndarray]:
    """
    Rank features by Mean Absolute Deviation from the feature mean (descending).

    MAD(x) = mean(|x - mean(x)|)

    # Custom — Context7 found no library equivalent (paper Eq. MAD)

    Parameters
    ----------
    X : pd.DataFrame
        Normalized feature matrix.
    subset_size : int
        Number of features to select.

    Returns
    -------
    tuple[list[str], np.ndarray]
        (selected_features, mad_scores)
    """
    X_arr = X.values.astype(float)
    feature_means = X_arr.mean(axis=0)
    mad_scores = np.mean(np.abs(X_arr - feature_means), axis=0)

    feature_names = list(X.columns)
    selected = _rank_to_subset(mad_scores, feature_names, subset_size, ascending=False)
    return selected, mad_scores


# ─────────────────────────────────────────────────────────────────────────────
# Method 8: Dispersion Ratio (DR)
# ─────────────────────────────────────────────────────────────────────────────

def select_dispersion_ratio(
    X: pd.DataFrame,
    subset_size: int,
) -> tuple[list[str], np.ndarray]:
    """
    Rank features by Dispersion Ratio = AM / GM (descending).

    DR(x) = arithmetic_mean(x) / geometric_mean(x)

    Note: Min-max scaling creates zeros, making GM=0 and DR undefined.
    We stabilize by computing DR on (x + epsilon) where epsilon=1e-12.
    This is documented as a paper inconsistency.

    # Custom — Context7 found no library equivalent (paper Eq. DR)

    Parameters
    ----------
    X : pd.DataFrame
        Normalized feature matrix (values in [0, 1]).
    subset_size : int
        Number of features to select.

    Returns
    -------
    tuple[list[str], np.ndarray]
        (selected_features, dr_scores)
    """
    X_arr = X.values.astype(float)
    X_eps = X_arr + DR_EPSILON  # Epsilon stabilization

    n_samples = X_eps.shape[0]
    am = X_eps.mean(axis=0)
    # Geometric mean via log-sum-exp for numerical stability
    log_gm = np.sum(np.log(X_eps), axis=0) / n_samples
    gm = np.exp(log_gm)

    dr_scores = am / (gm + DR_EPSILON)

    # Replace inf/nan with 0
    dr_scores = np.nan_to_num(dr_scores, nan=0.0, posinf=0.0, neginf=0.0)

    feature_names = list(X.columns)
    selected = _rank_to_subset(dr_scores, feature_names, subset_size, ascending=False)
    return selected, dr_scores


# ─────────────────────────────────────────────────────────────────────────────
# Aggregation: Selected(n) sets
# ─────────────────────────────────────────────────────────────────────────────

def run_all_feature_selection(
    X: pd.DataFrame,
    y: pd.Series,
    subset_size: Optional[int] = None,
) -> dict[str, dict]:
    """
    Run all eight feature-selection methods and return per-method results.

    Parameters
    ----------
    X : pd.DataFrame
        Normalized feature matrix (n_samples × 216).
    y : pd.Series
        Binary label series with values in {1, -1}.
    subset_size : int or None
        First-quartile subset size. If None, computed as floor(n_features * 0.25).

    Returns
    -------
    dict[str, dict]
        Mapping from method name to dict with keys:
        - 'selected': list of selected feature names (length = subset_size)
        - 'scores': np.ndarray of scores for all features
        - 'ranking': list of all feature names sorted by score (best first)
    """
    n_features = X.shape[1]
    if subset_size is None:
        subset_size = _quartile_size(n_features)

    logger.info(
        f"Running 8 feature-selection methods on {n_features} features, "
        f"selecting top {subset_size} per method..."
    )

    feature_names = list(X.columns)
    results = {}

    # 1. Low Variance
    logger.info("  [1/8] Low Variance...")
    sel, scores = select_low_variance(X, subset_size)
    results["LV"] = {
        "selected": sel,
        "scores": scores,
        "ranking": _scores_to_ranking(scores, feature_names, ascending=False),
    }

    # 2. Chi-Squared
    logger.info("  [2/8] Chi-Squared...")
    sel, scores = select_chi_squared(X, y, subset_size)
    results["CHI2"] = {
        "selected": sel,
        "scores": scores,
        "ranking": _scores_to_ranking(scores, feature_names, ascending=False),
    }

    # 3. LASSO
    logger.info("  [3/8] LASSO...")
    sel, scores = select_lasso(X, y, subset_size)
    results["LASSO"] = {
        "selected": sel,
        "scores": scores,
        "ranking": _scores_to_ranking(scores, feature_names, ascending=False),
    }

    # 4. Tree-based
    logger.info("  [4/8] Tree-based importance...")
    sel, scores = select_tree_importance(X, y, subset_size)
    results["TREE"] = {
        "selected": sel,
        "scores": scores,
        "ranking": _scores_to_ranking(scores, feature_names, ascending=False),
    }

    # 5. Pearson Correlation
    logger.info("  [5/8] Pearson Correlation...")
    sel, scores = select_pearson_correlation(X, y, subset_size)
    results["PEARSON"] = {
        "selected": sel,
        "scores": scores,
        "ranking": _scores_to_ranking(scores, feature_names, ascending=False),
    }

    # 6. PFA
    logger.info("  [6/8] Principal Feature Analysis (PFA)...")
    sel, scores = select_pfa(X, subset_size)
    results["PFA"] = {
        "selected": sel,
        "scores": scores,
        "ranking": _scores_to_ranking(scores, feature_names, ascending=False),
    }

    # 7. MAD
    logger.info("  [7/8] Mean Absolute Difference (MAD)...")
    sel, scores = select_mad(X, subset_size)
    results["MAD"] = {
        "selected": sel,
        "scores": scores,
        "ranking": _scores_to_ranking(scores, feature_names, ascending=False),
    }

    # 8. Dispersion Ratio
    logger.info("  [8/8] Dispersion Ratio (DR)...")
    sel, scores = select_dispersion_ratio(X, subset_size)
    results["DR"] = {
        "selected": sel,
        "scores": scores,
        "ranking": _scores_to_ranking(scores, feature_names, ascending=False),
    }

    return results


def _scores_to_ranking(
    scores: np.ndarray,
    feature_names: list[str],
    ascending: bool = False,
) -> list[str]:
    """Return feature names sorted by score (best first)."""
    df = pd.DataFrame({"feature": feature_names, "score": scores})
    df = df.sort_values(["score", "feature"], ascending=[ascending, True])
    if not ascending:
        df = df.sort_values(["score", "feature"], ascending=[False, True])
    return df["feature"].tolist()


def build_selected_sets(
    method_results: dict[str, dict],
    all_features: list[str],
) -> dict[int, list[str]]:
    """
    Build Selected(n) sets from method-specific quartile subsets.

    Selected(n) = {f : feature f appears in >= n method-specific subsets}
    Selected(0) = all 216 features (full set)

    Parameters
    ----------
    method_results : dict[str, dict]
        Output of run_all_feature_selection().
    all_features : list[str]
        Complete list of all 216 feature names.

    Returns
    -------
    dict[int, list[str]]
        Mapping from n (0..8) to sorted list of feature names in Selected(n).
        Only non-empty sets are included (except Selected(0)).
    """
    # Count how many methods selected each feature
    feature_counts: dict[str, int] = {f: 0 for f in all_features}
    for method_name, result in method_results.items():
        for f in result["selected"]:
            if f in feature_counts:
                feature_counts[f] += 1

    selected_sets: dict[int, list[str]] = {}

    # Selected(0) = all features
    selected_sets[0] = sorted(all_features)

    # Selected(1) through Selected(8)
    for n in range(1, 9):
        subset = sorted([f for f, cnt in feature_counts.items() if cnt >= n])
        if subset:
            selected_sets[n] = subset
        else:
            logger.info(f"Selected({n}) is empty; stopping.")
            break

    # Log counts
    for n, features in selected_sets.items():
        logger.info(f"Selected({n}): {len(features)} features")

    return selected_sets


def get_feature_recurrence_counts(
    method_results: dict[str, dict],
    all_features: list[str],
) -> pd.DataFrame:
    """
    Return a DataFrame showing how many methods selected each feature.

    Parameters
    ----------
    method_results : dict[str, dict]
        Output of run_all_feature_selection().
    all_features : list[str]
        Complete list of all feature names.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: feature, count, methods.
        Sorted by count descending, then feature name ascending.
    """
    method_names = list(method_results.keys())
    records = []
    for f in all_features:
        methods_selected = [m for m in method_names if f in method_results[m]["selected"]]
        records.append({
            "feature": f,
            "count": len(methods_selected),
            "methods": ",".join(sorted(methods_selected)),
        })

    df = pd.DataFrame(records).sort_values(
        ["count", "feature"], ascending=[False, True]
    ).reset_index(drop=True)
    return df
