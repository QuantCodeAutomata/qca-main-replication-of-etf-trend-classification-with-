# ETF Trend Classification — Replication Study

Replication of the paper's core experiment for three ETFs (ECH, EWZ, IVV):
building a 216-feature daily dataset, applying eight heterogeneous feature-selection
methods, aggregating recurring features into Selected(n) subsets, and evaluating
classification accuracy with a multilayer perceptron under 10-fold cross-validation.

## Repository Structure

```
repo/
├── data/                    # Data loading and storage
│   ├── download_data.py     # ETF data download (Massive API + yfinance fallback)
│   └── README.md
├── src/                     # Core implementation
│   ├── technical_features.py  # 216-feature matrix generation
│   ├── feature_selection.py   # 8 feature-selection methods + aggregation
│   ├── mlp_evaluation.py      # MLP classifier + cross-validation
│   ├── similarity.py          # Jaccard distance analysis
│   └── utils.py               # Utilities
├── exp/                     # Experiment scripts
│   ├── exp_1_main_replication.py    # Main replication (Exp 1)
│   ├── exp_2_jaccard_similarity.py  # Jaccard similarity (Exp 2)
│   ├── exp_3_early_stopping.py      # Early-stopping comparison (Exp 3)
│   └── run_all_experiments.py       # Master runner
├── tests/                   # pytest tests
│   ├── test_technical_features.py
│   ├── test_feature_selection.py
│   ├── test_mlp_evaluation.py
│   └── test_similarity.py
├── results/                 # Artifacts (tables, plots, logs)
│   └── RESULTS.md
├── README.md
├── requirements.txt
└── .gitignore
```

## Setup

```bash
pip install -r requirements.txt
```

Set your Massive API key (optional; falls back to yfinance):
```bash
export MASSIVE_TOKEN=your_api_key_here
```

## Running Experiments

### All experiments (recommended):
```bash
python exp/run_all_experiments.py --window b
```

### Individual experiments:
```bash
python exp/exp_1_main_replication.py
python exp/exp_2_jaccard_similarity.py  # requires Exp 1 results
python exp/exp_3_early_stopping.py      # requires Exp 1 results
```

### Tests:
```bash
pytest tests/ -v
```

## Experiments

### Experiment 1: Main Replication
Replicates the paper's core ETF trend classification experiment:
- 216 features = 6 raw OHLCV + 210 pandas-ta indicators
- 8 feature-selection methods: LV, CHI2, LASSO, TREE, PEARSON, PFA, MAD, DR
- Selected(n) aggregation (n=0..7)
- MLP with 10-fold cross-validation
- Headline metric: median accuracy

### Experiment 2: Jaccard Similarity
Compares Selected(5) feature sets across ETFs using Jaccard distance.
Tests whether ECH and EWZ (emerging markets) are more similar to each other
than either is to IVV (developed market).

### Experiment 3: Early-Stopping Comparison
Supplementary comparison of main MLP (lbfgs) vs early-stopping MLP (adam)
for full features and Selected(5).

## Paper Benchmarks

| ETF | Selected(0) | Selected(5) | Selected(6) |
|-----|-------------|-------------|-------------|
| ECH | 78.01%      | 80.27%      | ~59.03%     |
| EWZ | 76.46%      | 77.82%      | ~51.41%     |
| IVV | 77.26%      | 78.54%      | ~71.05%     |

## Key Implementation Notes

1. **Leakage-prone workflow**: Full-sample normalization and feature selection
   before cross-validation (faithful to paper).
2. **Indicator selection**: pandas-ta AllStudy generates ~271 columns;
   first 210 alphabetically selected for determinism.
3. **DR stabilization**: Epsilon (1e-12) added to handle zeros from min-max scaling.
4. **LASSO proxy**: L1-penalized logistic regression (paper uses LASSO for classification).
5. **PFA**: PCA + k-means on feature loadings (paper omits exact settings).
6. **CV**: StratifiedKFold(shuffle=False) per paper's explicit code snippet.

## Results

See `results/RESULTS.md` for full experiment results and comparison with paper benchmarks.
