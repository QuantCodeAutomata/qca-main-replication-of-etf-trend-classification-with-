# Data Directory

This directory stores downloaded ETF data and intermediate artifacts.

## Contents

- `{TICKER}_raw.parquet` — Raw OHLCV + Adj Close data from Yahoo Finance via Massive API
- `{TICKER}_features.parquet` — 216-feature matrix (6 raw + 210 indicators) before normalization
- `{TICKER}_cleaned.parquet` — Normalized, NaN-dropped final dataset with label
- `{TICKER}_indicator_cols.json` — Exact list of 210 indicator column names used
- `metadata.json` — Row counts and date windows per ETF

## ETFs

- **ECH** — iShares MSCI Chile ETF
- **EWZ** — iShares MSCI Brazil ETF
- **IVV** — iShares Core S&P 500 ETF

## Date Windows

Two candidate windows are tested:
- (a) 2009-12-12 to 2020-01-01
- (b) 2009-01-01 to 2020-01-01
