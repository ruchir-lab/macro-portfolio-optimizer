# demandlytix — macro-lookahead allocation baseline

A generic best-case allocation baseline for a strategy-of-strategies allocator. The baseline is allowed to peek at **future market / macro data** but NOT at the strategies' own future returns. Used to upper-bound the achievable performance any allocation system can produce on a fixed strategy menu given perfect market foresight.

**Iteration 1 (v1) baseline**: Sharpe **2.54** on the obfuscated 62-strategy menu (test 2015-01 → 2022-05).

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

# 5. Build the canonical v1 baseline. Downloads ^VIX on first run; refits walk-forward μ and vol models.
python factor_optimizer_vt.py

# 6. Find the baseline outputs in outputs/.
```

## Canonical baseline-v1 outputs (after step 5)

| File | Description |
|---|---|
| `outputs/baseline_v1_weights.csv` | **Monthly portfolio weights** (88 rebalance dates × 62 strategies). Each row sums to 1, long-only, capped at 10% per strategy. This is the deliverable. |
| `outputs/baseline_v1_portfolio.csv` | Daily portfolio return series for the v1 baseline (1,911 days, 2015-02 → 2022-05). |
| `outputs/baseline_v1_leverage_VTref.csv` | Reference: per-month leverage k_t ∈ [0.25, 3.0] from the GBM vol-target overlay (not part of canonical v1 but provided for downstream experimentation). |
| `outputs/baseline_v1_portfolio_VTref.csv` | Reference: VT-overlaid daily returns. |

## The baseline-v1 spec

| Component | Setting |
|---|---|
| Strategy menu | `cpo_data_obf.xlsx` — 62 obfuscated strategies, daily returns 1997-2022 |
| Train / test split | Train ≤ 2014-12-31, test 2015-01-01 onward |
| μ source | RandomForest per strategy, **walk-forward annual refit** on 10 macro features (SPY ret/vol/trend6m/dd, gold, oil, rate level/change, sector dispersion/lead-lag) |
| Σ source | **Factor model**: SPY (market) as factor 1 + 4 statistical factors from PCA of market-residualized strategy returns. Refit each rebalance from trailing 252 daily returns. |
| Optimizer | Long-only MVO, sum(w)=1, w_i ≤ 10%, γ=50, SLSQP |
| **Shrinkage** | **w_final = 0.10·w_MVO + 0.90·w_EW** (this is the architectural fix that recovered the baseline from being sub-EW; α=0.10 means we trust the model's view at 10% weight, the rest is the EW prior) |
| Rebalance | Monthly, at month-end |
| Vol target overlay | Provided as a reference (`*_VTref.csv` outputs); empirically adds ~0 Sharpe in walk-forward and is NOT part of the canonical v1 |

## Result (test 2015-01 → 2022-05)

| Portfolio | Sharpe | Ann ret | Ann vol | Max DD |
|---|---|---|---|---|
| equal_weight, full universe (62 strategies, 1/62 weights) | **2.56** | 9.15% | 3.58% | −4.1% |
| **baseline_v1** (α=0.10, no VT) — see below | **2.54** | 9.22% | 3.63% | −4.1% |
| equal_weight within active mask (α=0.0 inside the framework) | 2.51 | 9.16% | 3.65% | −4.2% |
| oracle_rf_singleshot (reference; not walk-forward) | 2.39 | 11.71% | 4.90% | −4.9% |
| mvo_expanding (no-lookahead MVO) | 2.28 | 9.44% | 4.14% | −3.6% |
| walk-forward Channel 1 alone (no shrinkage) | 1.91 | 9.76% | 5.10% | −5.9% |
| vt_full_vol_tgtEW (strategy-future ceiling, INVALID — uses portfolio future vol) | 2.80 | 10.05% | 3.59% | −2.5% |

### How to read this — two EW baselines, not one

There are two distinct "equal weight" reference numbers in this table, and the distinction matters:

- **EW, full universe — Sharpe 2.56.** Hold all 62 strategies at 1/62, period. This is the unconstrained EW benchmark; the strategy menu is small enough that you could literally trade this.
- **EW within active mask — Sharpe 2.51.** Within the framework, each rebalance excludes strategies whose RF μ-prediction is NaN (typically a small handful per month). This is also what α=0.0 produces inside the optimizer. Costs ≈ −0.05 Sharpe vs the full-universe EW.

The framework's μ-channel tilt (α=0.10) is responsible for picking up **+0.03 Sharpe** above the active-mask EW (2.51 → 2.54). The remaining −0.02 Sharpe gap to the full-universe EW (2.54 vs 2.56) is the **cost of the active mask**, not a failure of the model.

### Lift attribution (the "value of macro lookahead")

| Comparison | Sharpe lift | Interpretation |
|---|---|---|
| baseline_v1 vs best no-lookahead MVO (`mvo_expanding`) | **+0.26** | The honest apples-to-apples comparison. This is the real "value of macro foresight" measured against a no-info MVO baseline. |
| baseline_v1 vs full-universe EW | −0.02 | The macro lookahead cannot beat the free-lunch baseline of equal weighting (the menu is structured for EW to win — see effective rank ≈ 4 in `research_note.md`). |
| baseline_v1 vs masked EW (= α=0.0 inside the framework) | +0.03 | The within-framework μ-tilt buys back about half the active-mask cost. |
| baseline_v1 vs walk-forward Channel 1 alone (no shrinkage) | +0.63 | The **architectural value** of the shrinkage + factor-Σ. Without it, MVO error-maximizes on noisy μ and collapses below 2.0. |

The most important number is **+0.63 over walk-forward Channel 1 alone** — the framework's primary job is preventing the noise-amplification failure mode of naive MVO. The 0.26 over no-lookahead MVO is the "real" macro foresight value. The 2.54 ≈ EW result is honest about how much macro info actually helps on this menu (very little, because the strategies were designed market-neutral *and* style-neutral).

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
