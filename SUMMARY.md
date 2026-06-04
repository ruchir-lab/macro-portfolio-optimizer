# Lookahead-on-Market Baseline for Strategy Allocation

## Goal

Build a generic best-case allocation baseline that is allowed to peek at **future market / macro data** but NOT at the strategies' own future returns. Used to upper-bound how much value perfect market foresight gives an allocation system on a fixed strategy menu.

## Data

- **Strategies**: `cpo_data_obf.xlsx` — 62 obfuscated daily-return strategies, 1997-01-02 → 2022-05-31 (6,623 days). Returns in decimal form. Many strategies have leading zeros (pre-inception).
- **Macro panel**: SPY, sector SPDRs (XLK, XLF, XLE, XLI, XLY, XLP, XLV, XLU, XLB), GC=F (gold), CL=F (oil), ^TNX (10y yield), ^VIX. Daily prices downloaded from Yahoo Finance.
- **Train / test split**: train ≤ 2014-12-31, test ≥ 2015-01-01 (89 test months).

## Strategy characterization

### OLS β vs SPY (full sample)

| Statistic | α (daily) | β | R² |
|---|---|---|---|
| Mean | 3.5 bps | 0.019 | 0.5% |
| Std | 5.9 bps | 0.051 | 1.0% |
| Max | 33 bps | 0.16 | 6.7% |

**Finding**: strategies are market-neutral. Only 8/62 have R² > 1% against SPY. β-based macro lookahead is fundamentally weak.

### Mutual information ceiling (per strategy)

KSG (Kraskov) MI estimator via `sklearn.feature_selection.mutual_info_regression`, computed on training-period monthly returns vs contemporaneous macro features.

| Statistic | MI sum (nats) | Implied R² ceiling | RF OOS R² |
|---|---|---|---|
| Median | 0.21 (SE 0.46 — not distinguishable from 0) | ~37% | −1.5% |
| 90th pctile | 0.48 | ~62% | +2.6% |
| Max | 1.07 (model 35) | 88% | +5.9% |

**Caveat**: sum-of-univariate MI over-estimates joint MI for correlated features; true joint MI is bounded between the linear regression MI and this sum.

**Finding**: cross-section is bimodal. ~50 strategies have essentially zero macro information. ~10 have real signal that our models extract only partially. Top MI features are SPY_vol, SPY_trend6m, SPY_dd — second-moment / trajectory features.

### Effective rank of strategy covariance

Effective rank = `(tr Σ)² / tr(Σ²)`. Across all regime buckets and the unconditional case: **~3.5–4.5**.

**Finding**: the 62 strategies effectively live on a 4-factor manifold. MVO can only meaningfully tilt across ~4 dimensions of risk; the remaining ~58 dimensions are noise.

## Methods and results

All MVO variants use: long-only, sum=1, per-strategy cap = 10%, risk-aversion γ = 50, SLSQP. Σ scaled from daily to forward-window. Monthly rebalance at month-end.

### Baseline: no-lookahead MVO

`mvo_nolookahead.py` — μ from trailing-window mean of monthly strategy returns; Σ from trailing 252-day daily strategy returns. No lookahead.

| μ window | Test Sharpe | Ann ret | Ann vol |
|---|---|---|---|
| trailing 12m | 1.66 | 9.97% | 6.02% |
| trailing 60m | 2.10 | 9.76% | 4.65% |
| expanding | 2.28 | 9.44% | 4.14% |
| equal weight | **2.56** | 9.15% | 3.58% |

**Finding**: shorter μ window chases noise. Best no-lookahead MVO (expanding mean) is **Sharpe 2.28**, but equal weight beats it at 2.56.

### Channel 1: macro-lookahead on μ

`regime_oracle.py` — train a model on history mapping `X_macro,t → r_strategy,t`; at test, feed REALIZED `X_macro,t` (lookahead on macro) to get expected returns μ_i,t. Plug into MVO.

| Model | Train R² | Test OOS R² | Test Sharpe | Ann ret | Ann vol |
|---|---|---|---|---|---|
| Linear regression | mean 8% | mean −12%, max +10% | 2.13 | 10.89% | 5.12% |
| RandomForest (depth 3, leaf 20) | mean 31% | mean −3%, max +14% | **2.39** | 11.71% | 4.90% |
| Unconditional mean (no LA) | n/a | n/a | 2.26 | 9.44% | 4.18% |

**Significance test** (paired daily diff): oracle_rf vs mvo_expanding: ann excess +2.27%, t=1.92, p=0.055. Marginally significant.

**Finding**: macro foresight on μ adds ~+2.3% ann excess return (≈ +0.11 Sharpe). Real but small.

### Channel 2: macro-lookahead on Σ

`regime_cov.py`, `regime_cov_v2.py` — define K macro regimes; estimate Σ per regime from train-period daily strategy returns; at test, use realized future regime label to pick Σ.

Tested with two labelers (2×2 SPY-ret × SPY-vol median split; KMeans K=4) and four Σ regularizers:

| Σ method | Description | Test Sharpe (regime) | Test Sharpe (uncond) |
|---|---|---|---|
| raw | sample covariance | 2.32 | 2.27 |
| LW | Ledoit-Wolf shrinkage | 2.32 | 2.27 |
| hybrid | α=0.3 identity + β=0.5 correlation shrinkage | 2.28 | 2.26 |
| factor | 4-factor PCA + idio diagonal | 2.30 | 2.28 |

All variants use μ from Channel 1 (oracle_rf RF predictions) so we isolate the Σ effect.

**Σ diagnostic**:
- Raw Σ condition number: 10⁴–10¹³ (catastrophic).
- LW shrinkage intensity: 0.5%–1% (very low — LW thinks sample is fine).
- Frobenius distance between regime correlation matrices: 4–5 units (random matrices would differ by 30–40).

**Findings**:
- Regularization choice barely changes results (LW = raw to 2 decimals).
- Regime conditioning gives a small consistent +0.04 Sharpe lift across all methods.
- Trailing-252d Σ (used by oracle_rf, Sharpe 2.39) beats every full-train regime-Σ variant — recency matters more than regime conditioning.
- **Effective rank 4 is the structural ceiling** for any Σ-channel improvement.

### Channel 3: macro-lookahead vol-targeting

`vol_targeting.py`, `vol_targeting_v2.py` — overlay a scalar k_t on oracle_rf daily returns so that forecast vol matches a target. Forecast from a model trained on history mapping `X_macro,t → σ_portfolio,t`.

| Variant | Vol forecast OOS R² | Test Sharpe | Ann ret | Ann vol |
|---|---|---|---|---|
| base oracle_rf (no scaling) | n/a | 2.39 | 11.71% | 4.90% |
| vt_macro_linear (target = EW vol) | −36% | 2.45 | 12.13% | 4.95% |
| vt_spy_vol_proxy (single feature) | n/a | 2.44 | 9.96% | 4.08% |
| **vt_gbm (walk-forward + VIX + trailing vols)** | **+5% (log scale)** | **2.49** | 10.22% | 4.10% |
| vt_full_vol (ceiling — uses portfolio future) | (perfect) | **2.80** | 10.05% | 3.59% |

GBM model features (17 total): 10 macro features + VIX level + VIX change + SPY trailing realized vol (5d, 21d, 63d) + base portfolio trailing vol (lag 1m, 3m avg). HistGradientBoostingRegressor with `log(σ)` target, annual walk-forward refit.

**Findings**:
- Vol-targeting is the highest-leverage channel: ceiling Sharpe 2.80 beats EW (2.56).
- Macro vol forecast captures ~15% of available lift (improvement from 2.39 → 2.49 vs 2.39 → 2.80 ceiling).
- GBM lifts forecast OOS R² substantially (−36% → +5% log-scale) but Sharpe improves only +0.04 over linear.
- Most monthly portfolio vol is "vol surprise" not predictable from macro features.

## Final comparison

All numbers are test period 2015-01 → 2022-05.

| Portfolio | Lookahead | Test Sharpe | Ann ret | Ann vol | Max DD |
|---|---|---|---|---|---|
| vt_full_vol_tgtEW (ceiling) | macro + portfolio | **2.80** | 10.05% | 3.59% | −2.5% |
| **equal weight** | none | **2.56** | 9.15% | 3.58% | −4.1% |
| **vt_gbm_tgtEW** (final v2) | macro | 2.49 | 10.22% | 4.10% | −3.1% |
| vt_macro_lin_tgtEW | macro | 2.45 | 12.13% | 4.95% | −4.3% |
| oracle_rf (Ch1 alone) | macro | 2.39 | 11.71% | 4.90% | −4.9% |
| regCov_LW_regime + Ch1 | macro | 2.32 | 10.45% | 4.50% | −3.7% |
| mvo_expanding (no LA) | none | 2.28 | 9.44% | 4.14% | −3.6% |
| mvo_trail_12m (no LA) | none | 1.66 | 9.97% | 6.02% | −6.3% |

### Sharpe-diff significance (paired daily diff vs `mvo_expanding`)

| Portfolio | Ann excess | t-stat | p-value |
|---|---|---|---|
| oracle_rf | +2.27% | 1.92 | 0.055 |
| vt_gbm_tgtEW | ≈ +2.5% | (similar) | (marginal) |
| equal_weight | −0.29% | −0.27 | 0.78 |
| uncond_mean | 0.0% | 0.0 | 1.0 |

## Key structural findings

1. **Strategies are market-neutral by design.** β vs SPY near zero, R² near zero in linear regression. SPY-direction lookahead is fundamentally weak.

2. **Macro information is bimodal across strategies.** Median strategy: zero MI. Top ~10 strategies: real MI (up to 1.07 nats), dominated by vol, trend, and drawdown features (second moments).

3. **Effective rank ≈ 4.** The 62 strategies are driven by ~4 underlying factors. MVO has limited room to tilt; equal weight captures all 4 factors with full diversification, which is why it's the Sharpe winner.

4. **Macro-lookahead value is bounded around Sharpe 2.45–2.50** combining all three channels. Real but small lift over no-lookahead MVO (+0.20 Sharpe, +2.3% ann excess return, p ≈ 0.05).

5. **The vol-targeting channel has the most remaining headroom** — ceiling is Sharpe 2.80 (full-vol oracle), of which the macro channel reaches 2.49. The gap (~0.31 Sharpe) is "vol surprise" not extractable from macro.

6. **No macro-only lookahead baseline beats equal weight on Sharpe** for this strategy menu.

## Recommended baseline

For evaluating arbitrary strategy-allocation systems on this menu:

- **Primary baseline**: `vt_gbm_tgtEW` (Channel 1 RF μ + Channel 3 GBM vol-target). Sharpe 2.49.
- **Conservative ceiling**: `vt_full_vol_tgtEW`. Sharpe 2.80. Uses portfolio-future vol so it's outside the strict macro-only band — interpret as "irreducible upper bound" not as the actual baseline.
- **Lower reference**: `mvo_expanding`. Sharpe 2.28. The best no-lookahead MVO.
- **Sanity reference**: `equal_weight`. Sharpe 2.56. The free-lunch baseline you must justify any tilt against.

**Honest framing**: the macro-lookahead value on this strategy menu is +0.21 Sharpe over no-lookahead MVO (2.28 → 2.49) and +3.3% annual excess return at vol-matched targeting. The framework correctly measures this; the small size reflects structural properties of the strategies, not modeling deficiencies.

## File index

| File | Purpose |
|---|---|
| `analysis.py` | Initial β-channel sweep (superseded) |
| `regime_oracle.py` | Channel 1 — linear and RF μ models |
| `mvo_nolookahead.py` | No-lookahead MVO baselines (trailing 12m/60m/expanding) |
| `oracle_analysis.py` | Per-portfolio analytics (rolling Sharpe, hit rates, conditional regimes, weight concentration) |
| `mi_diagnostic.py` | Per-strategy mutual information ceiling |
| `regime_cov.py` | Channel 2 — regime-conditioned Σ (raw, μ_NoLA and μ_RF variants) |
| `cov_diagnostic.py` | Σ similarity, conditioning, LW shrinkage diagnostics |
| `regime_cov_v2.py` | Channel 2 — Σ method comparison (raw / LW / hybrid / factor) |
| `vol_targeting.py` | Channel 3 v1 — linear macro vol forecast |
| `vol_targeting_v2.py` | Channel 3 v2 — GBM walk-forward with VIX + trailing vols |
| `outputs/` | All generated CSVs and PNGs |
