"""
Technical feature generation module.

Generates exactly 210 technical indicator columns from OHLCV data
using pandas-ta (AllStudy), then selects the first 210 alphabetically
to ensure deterministic, reproducible output.

Paper requirement: 216 features = 6 raw OHLCV variables + 210 indicators.

Note: pandas-ta AllStudy generates ~271 columns (without TA-Lib).
We deterministically select the first 210 alphabetically.
This is documented as a paper ambiguity since the exact version/config
used in the original paper is not specified.

# Using pandas-ta AllStudy — Context7 confirmed (/xgboosted/pandas-ta-classic)
"""

import json
import logging
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pandas_ta as ta  # Context7: /xgboosted/pandas-ta-classic

logger = logging.getLogger(__name__)

# Raw OHLCV columns (6 features)
RAW_COLS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]

# Number of indicator columns required by the paper
N_INDICATORS = 210

# Total features = 6 raw + 210 indicators
N_FEATURES_TOTAL = 216

# Cached indicator column list (populated on first call)
_INDICATOR_COLS_CACHE: Optional[list[str]] = None


def _get_pandas_ta_version() -> str:
    """Return the installed pandas-ta version string."""
    try:
        import importlib.metadata
        return importlib.metadata.version("pandas-ta")
    except Exception:
        return "unknown"


def _generate_all_indicators(df_ohlcv: pd.DataFrame) -> pd.DataFrame:
    """
    Run pandas-ta AllStudy on an OHLCV DataFrame.

    Parameters
    ----------
    df_ohlcv : pd.DataFrame
        DataFrame with lowercase columns: open, high, low, close, volume.
        Must have a DatetimeIndex.

    Returns
    -------
    pd.DataFrame
        Original DataFrame with all indicator columns appended.
    """
    df = df_ohlcv.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Using pandas-ta AllStudy — Context7 confirmed
        df.ta.study(ta.AllStudy, verbose=False)
    return df


def get_indicator_column_list(df_ohlcv: pd.DataFrame) -> list[str]:
    """
    Determine the stable list of 210 indicator column names.

    Runs AllStudy on the provided DataFrame and returns the first
    N_INDICATORS=210 indicator columns sorted alphabetically.

    Parameters
    ----------
    df_ohlcv : pd.DataFrame
        OHLCV DataFrame with lowercase column names.

    Returns
    -------
    list[str]
        Sorted list of exactly 210 indicator column names.
    """
    global _INDICATOR_COLS_CACHE
    if _INDICATOR_COLS_CACHE is not None:
        return _INDICATOR_COLS_CACHE

    df_with_indicators = _generate_all_indicators(df_ohlcv)
    raw_lower = {"open", "high", "low", "close", "volume"}
    all_indicator_cols = sorted(
        [c for c in df_with_indicators.columns if c.lower() not in raw_lower]
    )

    if len(all_indicator_cols) < N_INDICATORS:
        logger.warning(
            f"pandas-ta generated only {len(all_indicator_cols)} indicator columns; "
            f"expected at least {N_INDICATORS}. Using all available."
        )
        _INDICATOR_COLS_CACHE = all_indicator_cols
    else:
        # Take first 210 alphabetically for deterministic reproducibility
        _INDICATOR_COLS_CACHE = all_indicator_cols[:N_INDICATORS]

    logger.info(
        f"Selected {len(_INDICATOR_COLS_CACHE)} indicator columns "
        f"(pandas-ta version: {_get_pandas_ta_version()})."
    )
    return _INDICATOR_COLS_CACHE


def build_feature_matrix(
    df_raw: pd.DataFrame,
    indicator_cols: Optional[list[str]] = None,
    save_path: Optional[Path] = None,
    col_list_path: Optional[Path] = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Build the 216-feature matrix from raw OHLCV data.

    Steps:
    1. Rename columns to lowercase for pandas-ta compatibility.
    2. Run AllStudy to generate all technical indicators.
    3. Select exactly 210 indicator columns (first alphabetically).
    4. Combine with 6 raw OHLCV columns.
    5. Optionally save to parquet and persist column list as JSON.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw OHLCV DataFrame with columns: Open, High, Low, Close,
        Adj Close, Volume. Must have a DatetimeIndex.
    indicator_cols : list[str] or None
        Pre-specified list of 210 indicator column names. If None,
        determined automatically from the data.
    save_path : Path or None
        If provided, save the feature matrix as parquet.
    col_list_path : Path or None
        If provided, save the indicator column list as JSON.

    Returns
    -------
    tuple[pd.DataFrame, list[str]]
        (feature_matrix, indicator_col_names) where feature_matrix has
        exactly 216 columns: 6 raw + 210 indicators.
    """
    assert set(RAW_COLS).issubset(df_raw.columns), (
        f"df_raw must contain columns: {RAW_COLS}"
    )

    # Rename to lowercase for pandas-ta
    rename_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    }
    df_ta = df_raw.rename(columns=rename_map)[
        ["open", "high", "low", "close", "volume"]
    ].copy()

    # Ensure DatetimeIndex
    if not isinstance(df_ta.index, pd.DatetimeIndex):
        df_ta.index = pd.DatetimeIndex(df_ta.index)

    logger.info(f"Generating technical indicators for {len(df_ta)} rows...")
    df_with_indicators = _generate_all_indicators(df_ta)

    # Determine indicator columns
    if indicator_cols is None:
        indicator_cols = get_indicator_column_list(df_ta)

    # Verify all requested columns exist
    missing = [c for c in indicator_cols if c not in df_with_indicators.columns]
    if missing:
        logger.warning(f"{len(missing)} indicator columns not found: {missing[:5]}...")
        indicator_cols = [c for c in indicator_cols if c in df_with_indicators.columns]

    # Build 216-column feature matrix
    # Raw columns use original capitalization
    feature_df = pd.concat(
        [df_raw[RAW_COLS], df_with_indicators[indicator_cols]],
        axis=1,
    )

    assert feature_df.shape[1] == len(RAW_COLS) + len(indicator_cols), (
        f"Expected {len(RAW_COLS) + len(indicator_cols)} columns, "
        f"got {feature_df.shape[1]}"
    )

    logger.info(
        f"Feature matrix shape: {feature_df.shape} "
        f"({len(RAW_COLS)} raw + {len(indicator_cols)} indicators)."
    )

    if save_path is not None:
        feature_df.to_parquet(save_path)
        logger.info(f"Saved feature matrix to {save_path}.")

    if col_list_path is not None:
        with open(col_list_path, "w") as f:
            json.dump(
                {
                    "pandas_ta_version": _get_pandas_ta_version(),
                    "n_raw": len(RAW_COLS),
                    "n_indicators": len(indicator_cols),
                    "n_total": len(RAW_COLS) + len(indicator_cols),
                    "raw_cols": RAW_COLS,
                    "indicator_cols": indicator_cols,
                },
                f,
                indent=2,
            )
        logger.info(f"Saved indicator column list to {col_list_path}.")

    return feature_df, indicator_cols


def create_label(df_raw: pd.DataFrame) -> pd.Series:
    """
    Create the binary classification label Gamma(t).

    Gamma(t) = 1  if Open(t) - Open(t-1) > 0
    Gamma(t) = -1 otherwise

    Parameters
    ----------
    df_raw : pd.DataFrame
        DataFrame containing an 'Open' column.

    Returns
    -------
    pd.Series
        Binary label series with values in {1, -1}, same index as df_raw.
    """
    open_diff = df_raw["Open"].diff()
    label = pd.Series(
        np.where(open_diff > 0, 1, -1),
        index=df_raw.index,
        name="Gamma",
    )
    return label


def minmax_normalize(df_features: pd.DataFrame) -> pd.DataFrame:
    """
    Apply feature-wise min-max normalization to [0, 1] over the full sample.

    x' = (x - min(x)) / (max(x) - min(x))

    Features where max == min are set to 0 (constant features).

    Parameters
    ----------
    df_features : pd.DataFrame
        Feature matrix to normalize.

    Returns
    -------
    pd.DataFrame
        Normalized feature matrix with same shape and columns.
    """
    # Using sklearn MinMaxScaler — Context7 confirmed (/websites/scikit-learn_dev)
    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler(feature_range=(0, 1))
    arr_norm = scaler.fit_transform(df_features.values)
    return pd.DataFrame(arr_norm, index=df_features.index, columns=df_features.columns)


def prepare_etf_dataset(
    df_raw: pd.DataFrame,
    ticker: str,
    indicator_cols: Optional[list[str]] = None,
    save_dir: Optional[Path] = None,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    Full preprocessing pipeline for one ETF.

    Steps (paper-faithful, leakage-prone workflow):
    1. Build 216-feature matrix (6 raw + 210 indicators).
    2. Create binary label Gamma(t).
    3. Apply full-sample min-max normalization.
    4. Drop rows with any missing values (no imputation).

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw OHLCV DataFrame.
    ticker : str
        ETF ticker (used for file naming).
    indicator_cols : list[str] or None
        Pre-specified indicator column list.
    save_dir : Path or None
        Directory to save intermediate artifacts.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series, list[str]]
        (X_clean, y_clean, feature_names) where X_clean has 216 columns,
        y_clean has values in {1, -1}, and feature_names lists all 216 columns.
    """
    save_path = (save_dir / f"{ticker}_features.parquet") if save_dir else None
    col_list_path = (save_dir / f"{ticker}_indicator_cols.json") if save_dir else None

    # Step 1: Build feature matrix
    feature_df, indicator_cols = build_feature_matrix(
        df_raw,
        indicator_cols=indicator_cols,
        save_path=save_path,
        col_list_path=col_list_path,
    )

    # Step 2: Create label
    label = create_label(df_raw)

    # Step 3: Combine features and label, then normalize features
    combined = feature_df.copy()
    combined["Gamma"] = label

    # Drop rows where label is NaN (first row due to diff())
    combined = combined.dropna(subset=["Gamma"])

    # Separate features and label
    X = combined[feature_df.columns]
    y = combined["Gamma"]

    # Pre-processing: drop columns with >50% NaN values.
    # Some indicators (e.g., PSARl/PSARs) produce scattered NaN values
    # (not just lookback-window NaN) because they are NaN when the trend
    # is in the opposite direction. Including them causes every row to have
    # at least one NaN, making the entire dataset empty after row dropping.
    # This is documented as a paper ambiguity: the paper does not specify
    # which exact 210 indicators were used, and the original version likely
    # excluded such indicators.
    nan_frac = X.isna().mean()
    cols_to_keep = nan_frac[nan_frac <= 0.5].index.tolist()
    n_dropped_cols = X.shape[1] - len(cols_to_keep)
    if n_dropped_cols > 0:
        logger.warning(
            f"{ticker}: Dropping {n_dropped_cols} columns with >50% NaN values "
            f"(e.g., PSAR directional columns). Paper ambiguity: exact indicator "
            f"set not specified."
        )
        X = X[cols_to_keep]

    # Step 3: Full-sample min-max normalization on features
    X_norm = minmax_normalize(X)

    # Step 4: Drop rows with any missing values
    valid_mask = X_norm.notna().all(axis=1) & y.notna()
    X_clean = X_norm[valid_mask]
    y_clean = y[valid_mask]

    n_raw = len(df_raw)
    n_after_indicators = len(combined)
    n_final = len(X_clean)

    logger.info(
        f"{ticker}: raw={n_raw}, after_label={n_after_indicators}, "
        f"final_clean={n_final} rows. "
        f"Dropped {n_after_indicators - n_final} rows with NaN."
    )

    if save_dir:
        clean_path = save_dir / f"{ticker}_cleaned.parquet"
        pd.concat([X_clean, y_clean], axis=1).to_parquet(clean_path)
        logger.info(f"Saved cleaned dataset to {clean_path}.")

        # Save row count metadata
        meta = {
            "ticker": ticker,
            "n_raw_rows": n_raw,
            "n_after_label": n_after_indicators,
            "n_final_clean": n_final,
            "n_features": X_clean.shape[1],
            "feature_names": list(X_clean.columns),
        }
        meta_path = save_dir / f"{ticker}_prep_meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    feature_names = list(X_clean.columns)
    if len(feature_names) != N_FEATURES_TOTAL:
        logger.warning(
            f"{ticker}: Final feature count = {len(feature_names)} "
            f"(expected {N_FEATURES_TOTAL}; {n_dropped_cols} columns dropped "
            f"due to >50% NaN — paper ambiguity)."
        )

    return X_clean, y_clean, feature_names
