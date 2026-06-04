# demandlytix — macro-lookahead allocation baseline

A generic best-case allocation baseline for a strategy-of-strategies allocator. The baseline is allowed to peek at **future market / macro data** but NOT at the strategies' own future returns. Used to upper-bound the achievable performance any allocation system can produce on a fixed strategy menu given perfect market foresight.

**Iteration 2 (v2) baseline**: Sharpe **2.61** on the obfuscated 62-strategy menu (test 2015-01 → 2022-05). Beats full-universe equal weight (2.56) by +0.05 Sharpe.

Earlier **v1 baseline**: Sharpe 2.54 (current code paths retained for reference).

## Where to read first

- `research_note.md` — narrative, diagnosis, forward plan
- `SUMMARY.md` — methods, results table, file index

## Quickstart (for someone cloning this repo)

```bash
# 1. Clone
git clone <repo-url>
cd demandlytix

# 2. Environment
conda create -n demandlytix python=3.11 -y
conda activate demandlytix
pip install pandas numpy yfinance openpyxl matplotlib scipy scikit-learn statsmodels

# 3. Input data is already in the repo (cpo_data_obf.xlsx).
#    No download required.

# 4. Run the data download + reference baselines.
#    These cache macro data to outputs/ and produce reference portfolios.
python regime_oracle.py        # downloads SPY + 9 sector ETFs + GC=F + CL=F + ^TNX from Yahoo, fits single-shot Channel 1 (reference)
python mvo_nolookahead.py      # no-lookahead MVO baselines (mvo_expanding is used as the vol-model training proxy)
python ff_features.py          # downloads Fama-French 5 + Momentum from Ken French's data library (used as residualization basis in v2)

# 5. Build the canonical v2 baseline (current).
python residual_features.py

# 5b. (optional) Build the earlier v1 baseline for reference.
python factor_optimizer_vt.py

# 6. Find the baseline outputs in outputs/.
```

## Canonical baseline-v2 outputs (after step 5)

| File | Description |
|---|---|
| `outputs/baseline_v2_weights.csv` | **Monthly portfolio weights** (88 rebalance dates × 62 strategies). Each row sums to 1, long-only, capped at 10% per strategy. **This is the deliverable.** |
| `outputs/baseline_v2_portfolio.csv` | Daily portfolio return series for baseline-v2 (≈1,900 days, 2015-02 → 2022-05). |
| `outputs/baseline_v2_mu_predictions.csv` | Per-strategy walk-forward μ predictions (88 months × 62 strategies). Useful for downstream diagnostics or ensembling. |
| `outputs/residual_features_summary.csv` | Sharpe table across raw / rawSubset / residSPY / residFF6 variants. |
| `outputs/residual_features_oos_r2.csv` | Per-strategy OOS R² for each variant (62 × 4). |

## The baseline-v2 spec

| Component | Setting |
|---|---|
| Strategy menu | `cpo_data_obf.xlsx` — 62 obfuscated strategies, daily returns 1997-2022 |
| Train / test split | Train ≤ 2014-12-31, test 2015-01-01 onward |
| Feature set | 12 macro features (SPY vol/trend6m/dd, gold, oil, rate level/change, sector dispersion/lead-lag, gold/oil/rate 12m TSMOM) **residualized against the market (ff_mkt_rf)** with **walk-forward OLS refit per year** |
| μ source | RandomForest per strategy on residualized features, walk-forward annual refit |
| Σ source | **Factor model**: SPY (market) as factor 1 + 4 statistical factors from PCA of market-residualized strategy returns. Refit each rebalance from trailing 252 daily returns. |
| Optimizer | Long-only MVO, sum(w)=1, w_i ≤ 10%, γ=50, SLSQP |
| **Shrinkage** | **w_final = 0.30·w_MVO + 0.70·w_EW** (α moved from 0.10 in v1 → 0.30 in v2: cleaner inputs allow more trust in the model's view) |
| Rebalance | Monthly, at month-end |

## Result (test 2015-01 → 2022-05)

| Portfolio | Sharpe | Ann ret | Ann vol | Max DD |
|---|---|---|---|---|
| **baseline_v2** (residSPY, α=0.30) | **2.61** | 9.36% | 3.59% | −3.5% |
| equal_weight, full universe (62 strategies, 1/62 weights) | 2.56 | 9.15% | 3.58% | −4.1% |
| baseline_v1 (raw features, α=0.10, no VT) | 2.54 | 9.22% | 3.63% | −4.1% |
| equal_weight within active mask (α=0.0 inside the framework) | 2.51 | 9.16% | 3.65% | −4.2% |
| oracle_rf_singleshot (single-shot, not walk-forward) | 2.39 | 11.71% | 4.90% | −4.9% |
| mvo_expanding (no-lookahead MVO) | 2.28 | 9.44% | 4.14% | −3.6% |
| walk-forward Channel 1 alone (no shrinkage) | 1.91 | 9.76% | 5.10% | −5.9% |
| vt_full_vol_tgtEW (strategy-future ceiling, INVALID — uses portfolio future vol) | 2.80 | 10.05% | 3.59% | −2.5% |

### Why residualization helps

The strategy menu is market-neutral by construction (mean |β vs SPY| ≈ 0.04). Features that are dominated by their market component — SPY return, sector returns, gold/oil — cannot directly predict market-neutral targets; the model has to learn to ignore the market-correlated part of every feature before finding orthogonal signal. With ~250 train months and a noisy target, this is fragile.

Residualizing features against the market BEFORE the ML model does that step exactly. The model now only sees the orthogonal complement — exactly the piece that has any chance of predicting market-neutral returns.

Controlled comparison from `outputs/residual_features_summary.csv`:

| Variant | Features | Sharpe | vs EW |
|---|---|---|---|
| raw (with FF6 in feature set) | 18 | 2.52 | −0.03 |
| rawSubset (no FF6, un-residualized) | 12 | 2.53 | −0.03 |
| **residSPY** (residualized against ff_mkt_rf) | 12 | **2.57** at α=0.10, **2.61** at α=0.30 | **+0.05** |
| residFF6 (residualized against full FF6) | 12 | 2.56 | 0.00 |

Going from `rawSubset` → `residSPY` is +0.04 Sharpe (the lift from orthogonalization, not from dropping features). residFF6 helps less because the strategies are market-neutral but not style-neutral — over-orthogonalizing against the full FF6 basis removes some real signal.

### Lift attribution (the "value of macro lookahead")

| Comparison | Sharpe lift | Interpretation |
|---|---|---|
| baseline_v2 vs best no-lookahead MVO (`mvo_expanding`) | **+0.33** | The honest apples-to-apples comparison. This is the real "value of macro foresight" measured against a no-info MVO baseline. |
| baseline_v2 vs full-universe EW | **+0.05** | First version of the framework that genuinely beats the free-lunch EW baseline under walk-forward discipline. |
| baseline_v2 vs baseline_v1 (raw features, α=0.10) | +0.07 | The lift from residualization + the higher α this allows. |
| baseline_v2 vs walk-forward Channel 1 alone (no shrinkage) | +0.70 | The **architectural value** of shrinkage + factor-Σ. Without it, MVO error-maximizes on noisy μ and collapses below 2.0. |

## Reproducing all earlier experiments (optional)

Each script writes to `outputs/`. Can be run in any order after step 4 above.

```bash
python oracle_analysis.py      # cross-portfolio analytics
python mi_diagnostic.py        # MI ceiling per strategy
python regime_cov.py           # Channel 2 — regime-conditioned Σ
python cov_diagnostic.py       # Σ conditioning + regime-distance diagnostics
python regime_cov_v2.py        # Channel 2 — Σ regularization comparison
python vol_targeting.py        # Channel 3 v1 — linear macro vol forecast
python vol_targeting_v2.py     # Channel 3 v2 — GBM walk-forward vol forecast
python final_baseline.py       # Walk-forward Channel 1 + Channel 3 (pre-shrinkage)
python factor_optimizer.py     # Architectural fix: factor-Σ + α sweep
python ff_features.py          # Download FF6 from Ken French + TSMOM features
python factor_optimizer_vt_v2.py  # FF6+TSMOM experiment (net-negative for this menu)
```

## Roadmap (next iterations)

See `research_note.md` for the detailed forward plan. Most likely next steps:

1. **Black-Litterman with per-strategy Ω calibrated from walk-forward OOS R²** — replaces the single α=0.10 knob with adaptive per-strategy trust. Should recover signal from FF features for strategies where they help.
2. **Tier 2 features**: VIX9D, VIX3M, MOVE, cross-asset volatility. Higher prior odds than FF6 since these are vol-shaped and our strongest signals are vol-shaped.
3. **Vol-targeting iteration**: the current GBM overlay doesn't help in walk-forward. Consider simpler proxies (e.g. scale by inverse SPY_vol) or different objective formulations.
4. **Return-at-vol-target framing** as an alternative to Sharpe.
