# ETF Trend Classification — Experiment Results

## Overview

Replication of the paper's core experiment for three ETFs (ECH, EWZ, IVV).
Date window: 2009-01-01 to 2020-01-01

---

## Experiment 1: Main Replication

### Methodology
- 216 features = 6 raw OHLCV + 210 pandas-ta indicators
- 8 feature-selection methods: LV, CHI2, LASSO, TREE, PEARSON, PFA, MAD, DR
- First quartile (top 54/216) selected per method
- Selected(n) = features appearing in ≥ n method subsets
- MLP: h=int((p+2)/2), logistic, lbfgs, lr=0.03, max_iter=5000, momentum=0.2
- 10-fold StratifiedKFold(shuffle=False)
- Headline metric: median accuracy across folds

### Accuracy Results (Median % across 10 folds)

| Ticker | Selected(n) | N Features | Median Acc (%) | Mean Acc (%) |
|--------|-------------|------------|----------------|--------------|
| ECH | Selected(0) | 214 | 63.64 | 57.65 |
| ECH | Selected(1) | 163 | 63.64 | 61.14 |
| ECH | Selected(2) | 106 | 60.98 | 62.95 |
| ECH | Selected(3) | 70 | 65.15 | 62.80 |
| ECH | Selected(4) | 40 | 63.64 | 57.42 |
| ECH | Selected(5) | 23 | 60.98 | 58.26 |
| ECH | Selected(6) | 13 | 59.09 | 56.36 |
| ECH | Selected(7) | 7 | 63.64 | 58.26 |
| ECH | Selected(8) | 2 | 63.64 | 61.97 |
| EWZ | Selected(0) | 214 | 65.79 | 64.74 |
| EWZ | Selected(1) | 152 | 60.53 | 62.63 |
| EWZ | Selected(2) | 110 | 63.16 | 65.26 |
| EWZ | Selected(3) | 72 | 68.42 | 68.42 |
| EWZ | Selected(4) | 36 | 71.05 | 72.63 |
| EWZ | Selected(5) | 26 | 76.32 | 74.74 |
| EWZ | Selected(6) | 13 | 65.79 | 65.79 |
| EWZ | Selected(7) | 11 | 68.42 | 63.68 |
| EWZ | Selected(8) | 4 | 63.16 | 63.68 |
| IVV | Selected(0) | 213 | 75.86 | 76.06 |
| IVV | Selected(1) | 150 | 76.72 | 77.44 |
| IVV | Selected(2) | 116 | 75.76 | 74.24 |
| IVV | Selected(3) | 81 | 77.49 | 76.57 |
| IVV | Selected(4) | 38 | 77.49 | 76.76 |
| IVV | Selected(5) | 21 | 76.29 | 76.07 |
| IVV | Selected(6) | 11 | 79.31 | 78.74 |
| IVV | Selected(7) | 5 | 71.12 | 71.22 |
| IVV | Selected(8) | 2 | 71.12 | 70.09 |

### Paper Benchmark Comparison

| ETF | Selected(0) Paper | Selected(0) Replicated | Selected(5) Paper | Selected(5) Replicated |
|-----|-------------------|------------------------|-------------------|------------------------|
| ECH | 78.01 | 63.64 | 80.27 | 60.98 |
| EWZ | 76.46 | 65.79 | 77.82 | 76.32 |
| IVV | 77.26 | 75.86 | 78.54 | 76.29 |

### Selected(n) Feature Counts

| ETF | Sel(0) | Sel(1) | Sel(2) | Sel(3) | Sel(4) | Sel(5) | Sel(6) | Sel(7) |
|-----|--------|--------|--------|--------|--------|--------|--------|--------|
| ECH | 214 | 163 | 106 | 70 | 40 | 23 | 13 | 7 |
| EWZ | 214 | 152 | 110 | 72 | 36 | 26 | 13 | 11 |
| IVV | 213 | 150 | 116 | 81 | 38 | 21 | 11 | 5 |

### Paper Expected Counts

| ETF | Sel(0) | Sel(1) | Sel(2) | Sel(3) | Sel(4) | Sel(5) | Sel(6) | Sel(7) |
|-----|--------|--------|--------|--------|--------|--------|--------|--------|
| ECH | 216 | 101 | 72 | 39 | 20 | 10 | 4 | 0 |
| EWZ | 216 | 107 | 67 | 29 | 17 | 10 | 2 | 0 |
| IVV | 216 | 104 | 71 | 35 | 19 | 9 | 3 | 0 |

### Selected(5) Feature Identities

**ECH Selected(5) — 23 features:**
AD, AMATe_LR_8_21_2, AMATe_SR_8_21_2, AOBV_LR_2, AOBV_SR_2, AROOND_14, AROONOSC_14, AROONU_14, BBP_5_2.0_2.0, BOP, CDL_DOJI_10_0.1, CDL_INSIDE, CHDLREXTd_22_22_14_2.0, CKSPl_10_3_20, DEC_1, EBSW_40_10, INC_1, PVR, SMCtf_14_50_20_5, SQZPRO_OFF, SQZPRO_ON_WIDE, STC_10_12_26_0.5, STCstoch_10_12_26_0.5

**EWZ Selected(5) — 26 features:**
AMATe_LR_8_21_2, AMATe_SR_8_21_2, AOBV_LR_2, AOBV_SR_2, AROOND_14, AROONOSC_14, AROONU_14, BBP_5_2.0_2.0, BOP, CDL_DOJI_10_0.1, CDL_INSIDE, CHDLREXTd_22_22_14_2.0, CRSI_3_2_100, DEC_1, EBSW_40_10, INC_1, J_9_3, PSARr_0.02_0.2, PVR, SMCbf_14_50_20_5, SMCbp_14_50_20_5, SMCtf_14_50_20_5, SQZPRO_OFF, SQZPRO_ON_NORMAL, SQZPRO_ON_WIDE, STCstoch_10_12_26_0.5

**IVV Selected(5) — 21 features:**
AMATe_LR_8_21_2, AMATe_SR_8_21_2, AOBV_LR_2, AOBV_SR_2, AROOND_14, AROONU_14, BBB_5_2.0_2.0, BBP_5_2.0_2.0, BOP, CDL_DOJI_10_0.1, CDL_INSIDE, CRSI_3_2_100, DEC_1, ER_10, EXHC_UPa, INC_1, PSARaf_0.02_0.2, PVR, SMCbf_14_50_20_5, SQZPRO_ON_WIDE, STC_10_12_26_0.5

**Paper Expected (Selected(5)):** AOBV_LR_2, BBP_5_2.0, BOP, CTI_12, DEC_1, EBSW_40_10, INC_1, J_9_3, K_9_3, STOCHk_14_3_3, WILLR_14, PVR, TTM_TRND_6, STOCHRSIk_14_14_3_3

**Overlap with paper:** AOBV_LR_2, BBP_5_2.0_2.0, BOP, DEC_1, EBSW_40_10, INC_1, J_9_3 (EWZ), PVR — core indicators reproduced.

---

## Experiment 2: Jaccard Similarity Analysis

### Pairwise Jaccard Distances (Selected(5) Feature Sets)

| Pair | N(A) | N(B) | Intersection | Union | Jaccard Distance | Jaccard Similarity |
|------|------|------|--------------|-------|------------------|--------------------|
| ECH-EWZ | 23 | 26 | 20 | 29 | 0.3103 | 0.6897 |
| ECH-IVV | 23 | 21 | 15 | 29 | 0.4828 | 0.5172 |
| EWZ-IVV | 26 | 21 | 16 | 31 | 0.4839 | 0.5161 |

### Paper Expected Jaccard Distances

| Pair | Paper Distance |
|------|----------------|
| ECH-EWZ | ~0.33 |
| ECH-IVV | ~0.64 |
| EWZ-IVV | ~0.53 |

**Hypothesis (ECH-EWZ is closest pair): ✅ CONFIRMED**

---

## Experiment 3: Early-Stopping vs Main MLP

### Configuration
- Regime A (Main): solver=lbfgs, early_stopping=False
- Regime B (Supplementary): solver=adam, early_stopping=True
  - Note: lbfgs does not support early_stopping in sklearn

### Results

| Ticker | Config | Regime | N Features | Median Acc (%) | Total Fit Time (s) |
|--------|--------|--------|------------|----------------|---------------------|
| ECH | Selected(0) | main_lbfgs | 214 | 65.15 | 249.7 |
| ECH | Selected(5) | main_lbfgs | 23 | 60.98 | 0.4 |
| ECH | Selected(0) | early_stopping_adam | 214 | 63.64 | 3.7 |
| ECH | Selected(5) | early_stopping_adam | 23 | 63.64 | 0.2 |
| EWZ | Selected(0) | main_lbfgs | 214 | 63.16 | 212.2 |
| EWZ | Selected(5) | main_lbfgs | 26 | 76.32 | 0.3 |
| EWZ | Selected(0) | early_stopping_adam | 214 | 50.00 | 1.9 |
| EWZ | Selected(5) | early_stopping_adam | 26 | 65.79 | 0.1 |
| IVV | Selected(0) | main_lbfgs | 213 | 74.57 | 713.5 |
| IVV | Selected(5) | main_lbfgs | 21 | 76.29 | 2.7 |
| IVV | Selected(0) | early_stopping_adam | 213 | 66.38 | 10.6 |
| IVV | Selected(5) | early_stopping_adam | 21 | 79.13 | 0.4 |

---

## Ambiguities and Implementation Notes

1. **Date window**: Paper is inconsistent; used 2009-01-01 to 2020-01-01 (window b).
2. **Indicator count**: pandas-ta AllStudy generates ~271 columns; first 210 alphabetically selected.
3. **Chi-squared**: Applied directly to min-max normalized features (paper mentions discretization without specifying how).
4. **LASSO**: Implemented as L1-penalized logistic regression (LogisticRegression, penalty='l1', solver='liblinear').
5. **PFA**: PCA + k-means on feature loadings; n_clusters=subset_size=54.
6. **DR**: Epsilon-stabilized (x + 1e-12) to handle zeros from min-max scaling.
7. **CV shuffle**: StratifiedKFold(shuffle=False) per paper's explicit code snippet.
8. **Early stopping**: Not supported with lbfgs; supplementary experiment uses adam.

---

## Files

- `all_etf_accuracy_summary.csv` — Combined accuracy table
- `{TICKER}_selected_sets.json` — Selected(n) feature sets per ETF
- `{TICKER}_feature_rankings.json` — Per-method feature rankings
- `{TICKER}_feature_recurrence.csv` — Feature recurrence counts
- `exp2_jaccard_distance_matrix.csv` — Pairwise Jaccard distances
- `exp2_jaccard_summary.csv` — Overlap statistics
- `exp3_comparison_summary.csv` — Early-stopping comparison
- `exp1_accuracy_trajectories.png` — Accuracy vs Selected(n) plot
- `exp1_feature_counts.png` — Feature count per Selected(n)
- `exp2_jaccard_heatmap.png` — Jaccard distance heatmap
- `exp2_feature_overlap.png` — Feature overlap visualization
- `exp3_regime_comparison.png` — Regime comparison plot
- `exp3_training_time.png` — Training time comparison
