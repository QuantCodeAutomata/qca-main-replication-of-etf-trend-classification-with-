# AGENTS.md — Repository Knowledge Base

## Project Overview
Replication of ETF trend classification paper for ECH, EWZ, IVV using:
- 216 features (6 raw OHLCV + 210 pandas-ta indicators)
- 8 feature-selection methods aggregated into Selected(n) subsets
- MLP classifier with 10-fold StratifiedKFold cross-validation

## Repository Structure
```
data/           — Data download scripts + cached parquet files (gitignored)
src/            — Core modules: technical_features, feature_selection, mlp_evaluation, similarity, utils
exp/            — Experiment scripts: exp_1, exp_2, exp_3, run_all_experiments
tests/          — pytest tests (93 tests, all passing)
results/        — Output artifacts: CSVs, JSONs, PNGs, RESULTS.md
```

## Key Implementation Decisions

### Data
- **Source**: yfinance (primary), Massive API (fallback)
- **Window**: 2009-01-01 to 2020-01-01 (window "b")
- **Rows after cleaning**: ECH≈190, EWZ≈190, IVV≈1157 (IVV has more data due to longer history)
- **Feature count**: 214 (ECH/EWZ) or 213 (IVV) — 2-3 columns dropped due to >50% NaN (PSAR directional)

### Technical Features (`src/technical_features.py`)
- pandas-ta `df.ta.strategy("all")` generates ~271 columns; first 210 alphabetically selected
- Columns with >50% NaN dropped before cleaning (paper ambiguity)
- Label: Gamma(t) = 1 if Open(t) - Open(t-1) > 0, else -1
- Min-max normalization applied full-sample before CV (paper's leakage-prone workflow)

### Feature Selection (`src/feature_selection.py`)
- **LV**: Variance ranking (continuous features, not binary threshold)
- **CHI2**: sklearn chi2 on min-max normalized features (no discretization)
- **LASSO**: L1 LogisticRegression (liblinear solver), rank by |coef_|
- **TREE**: ExtraTreesClassifier(n_estimators=100, random_state=42), rank by feature_importances_
- **PEARSON**: |correlation| with binary label
- **PFA**: PCA + k-means on feature loadings, n_clusters=54 (quartile size)
- **MAD**: Mean absolute deviation from feature mean
- **DR**: Dispersion ratio with epsilon=1e-12 stabilization (paper inconsistency: min-max creates zeros)
- Quartile size = 54 (floor(216/4)); tie-breaking by ascending feature name
- Selected(n) = features in ≥ n of 8 method subsets

### MLP (`src/mlp_evaluation.py`)
- h = int((p + 2) / 2) — note: paper says (p+c)/2 with c=2, same result
- solver='lbfgs', activation='logistic', lr_init=0.03, max_iter=5000, momentum=0.2
- StratifiedKFold(n_splits=10, shuffle=False)
- Headline metric: median accuracy (paper's main table)
- Exp 3 early-stopping uses solver='adam' (lbfgs doesn't support early_stopping)

### Similarity (`src/similarity.py`)
- Jaccard distance = |symmetric_difference| / |union|
- ECH-EWZ hypothesis confirmed: J(ECH,EWZ)=0.310 < J(ECH,IVV)=0.483 ≈ J(EWZ,IVV)=0.484

## Key Results Summary
| ETF | Selected(0) Median% | Selected(5) Median% | Selected(5) Size |
|-----|---------------------|---------------------|------------------|
| ECH | 63.64 | 60.98 | 23 |
| EWZ | 65.79 | 76.32 | 26 |
| IVV | 75.86 | 76.29 | 21 |

Paper benchmarks: ECH 78.01/80.27, EWZ 76.46/77.82, IVV 77.26/78.54
IVV replication is closest to paper; ECH/EWZ diverge due to fewer clean rows (~190 vs paper's implied ~2500).

## Running Experiments
```bash
# Full run (takes ~60 min due to lbfgs MLP)
python exp/run_all_experiments.py --window b

# Individual experiments
python exp/exp_1_main_replication.py --ticker ECH --window b
python exp/exp_2_jaccard_similarity.py
python exp/exp_3_early_stopping.py

# Tests
python -m pytest tests/ -v
```

## Known Issues / Paper Ambiguities
1. Date window inconsistency: paper says both 2009-12-12 and 2009-01-01
2. ECH/EWZ have very few clean rows (~190) due to indicator lookback + NaN dropping
3. pandas-ta version sensitivity: indicator names vary by version
4. Chi-squared: paper mentions discretization but doesn't specify method
5. PFA: paper omits exact configuration; using PCA+k-means approximation
6. DR: min-max scaling creates zeros; epsilon stabilization required
7. Selected(n) counts differ from paper (paper: ECH Sel(5)=10; replicated: 23)
   — likely due to different pandas-ta version and indicator set

## Dependencies
Key packages: yfinance==1.3.0, pandas-ta, scikit-learn, numpy, scipy, matplotlib, seaborn
See requirements.txt for full list.
