# demandlytix

Building a generic best-case allocation baseline for a strategy-of-strategies allocator. The baseline is allowed to peek at **future market / macro data** but NOT at the strategies' own future returns. Used to upper-bound the achievable performance any allocation system can produce on a fixed strategy menu given perfect market foresight.

## Where to start

- **`research_note.md`** — narrative / diagnosis / forward plan. Read first.
- **`SUMMARY.md`** — methods, results, and per-script index. Read second.

## Setup

```bash
conda create -n demandlytix python=3.11 -y
conda activate demandlytix
pip install pandas numpy yfinance openpyxl matplotlib scipy scikit-learn statsmodels
```

## Reproducing the pipeline

Each script writes to `outputs/`. They can be run in any order but the natural progression is:

```bash
python regime_oracle.py        # Channel 1: μ from macro (linear + RF); downloads SPY + sector ETFs
python mvo_nolookahead.py      # No-lookahead MVO baselines (trailing 12m/60m/expanding)
python oracle_analysis.py      # Cross-portfolio analytics: rolling Sharpe, hit rates, regime decomposition
python mi_diagnostic.py        # MI ceiling per strategy
python regime_cov.py           # Channel 2: regime-conditioned Σ (2x2, KMeans4)
python cov_diagnostic.py       # Σ conditioning + regime distance diagnostics
python regime_cov_v2.py        # Channel 2: Σ regularization comparison (raw / LW / hybrid / factor)
python vol_targeting.py        # Channel 3 v1: linear macro vol forecast
python vol_targeting_v2.py     # Channel 3 v2: GBM walk-forward vol forecast with VIX + trailing vols
python final_baseline.py       # Walk-forward Channel 1 + Channel 3
python factor_optimizer.py     # Architectural fix: factor-Σ + weight shrinkage α sweep
```

## Data

- `cpo_data_obf.xlsx` — 62 obfuscated strategies, daily returns 1997-01 → 2022-05.
- Macro panel downloaded on first run from Yahoo Finance (SPY, sector SPDRs, GC=F, CL=F, ^TNX, ^VIX). Cached in `outputs/`.
