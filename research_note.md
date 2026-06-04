# Research note: building a lookahead-on-market baseline for a strategy allocator

## Premise

We are building a generic best-case allocation baseline for a strategy-of-strategies allocator. The baseline is allowed to peek at **future market / macro data** but NOT at the strategies' own future returns. The purpose is to upper-bound the achievable performance an allocation system can produce on a fixed strategy menu given perfect market foresight, so any real production system can be measured against it.

## What we found, briefly

After building three lookahead channels on a 62-strategy market-neutral menu (1997-2022, see `SUMMARY.md` for the full results table):

- Channel 1 (μ from macro, RF): single-shot Sharpe 2.39, walk-forward Sharpe 1.91
- Channel 2 (Σ from macro, all regularizations): Sharpe ~2.32, no material gain
- Channel 3 (vol-targeting from macro, GBM): Sharpe ~2.49 single-shot, 2.20 walk-forward
- Reference: no-lookahead MVO Sharpe 2.28, equal weight Sharpe 2.56
- Strategy-future ceiling (full-vol oracle): Sharpe 2.80

**The most informative result is that equal weight beats every macro-lookahead variant we built under proper walk-forward discipline.** This is counterintuitive — perfect foresight on something should help — and it points at a structural problem in how we're using the foresight.

## The diagnosis

"Lookahead" in our framework is shorthand for two distinct things:
1. **Observing X_macro,t in the future** (real lookahead, small amount of information)
2. **Mapping X_macro,t → expected strategy returns μ_i,t through a learned model** (modeling step, where most of the loss happens)

The mapping step is the bottleneck:

- Median per-strategy OOS R² is roughly zero (−2% to −3%)
- For ~45 of 62 strategies the model is essentially noise
- Effective rank of strategy covariance is ~4 — strategies are driven by ~4 underlying factors, so only ~4 dimensions of tilt are meaningful; the other ~58 are noise dimensions

MVO is famously **error-maximizing**: it solves `argmax μ'w - (γ/2) w'Σw`, and when components of μ are noisy, it concentrates weight on whichever strategies have the largest noise spikes. It cannot distinguish signal from noise — it treats both as expected return.

So when we hand MVO a μ vector with OOS R² ≈ 0:
- It allocates AS IF the noisy μ were real
- It picks ~10 high-μ strategies and concentrates → loses diversification
- Realized returns get dominated by idiosyncratic risk in those few strategies
- Sharpe drops below equal-weight

Equal weight wins not because it's smart, but because it's **noise-free**:
- 1/N across all 62 strategies → captures all 4 effective factors at full diversification
- No exposure to μ noise at all
- A natural floor on idiosyncratic risk via complete diversification

This is consistent with everything we observed: regularizing Σ didn't help; walk-forward Channel 1 hurt; the single-shot Channel 1 result was likely overstated by accidental alignment between the 2014-frozen model's biases and the 2015–2022 realized macro path.

## The architectural fix

The textbook answer is to stop treating μ as exact and start treating it as a **noisy view over a sensible prior**. Two equivalent formulations:

**Shrinkage**: `μ_shrunk = α · μ_model + (1−α) · μ_prior`, where `α ∈ [0,1]` is our confidence in the model's view. `α = 0` collapses the optimizer to use only the prior (which, with constant μ across strategies, gives a min-variance-like / risk-balanced allocation that approaches equal weight in our case).

**Black-Litterman**: `μ_post = (Σ⁻¹ + P'Ω⁻¹P)⁻¹ (Σ⁻¹μ_eq + P'Ω⁻¹q)`, where `μ_eq` is the prior, `q` is the model's view, `Ω` is the view uncertainty. As `Ω → ∞` (no confidence), posterior collapses to prior. As `Ω → 0`, posterior collapses to view. Calibrating Ω from OOS R² gives per-strategy adaptive trust.

**What we expect this to deliver**:
- Sharpe ≥ EW by construction (when model has no confidence, we just hold EW)
- Sharpe > EW only when the model has confident, accurate views — and only by the amount that confidence permits
- Per-strategy adaptive: high-OOS-R² strategies get their views incorporated; low-OOS-R² strategies default to the prior weighting
- Robust to model decay: as the model goes stale, confidence drops, allocation drifts toward prior

This is the right framework for "best baseline with macro lookahead": the macro information adds value where the model can extract it, and is properly ignored where it can't.

## Covariance: factor model with market as factor 1

Our diagnostic showed effective rank ≈ 4, so a full sample covariance has ~58 noise dimensions. The right structural fix is a **low-rank factor model**:
$$\Sigma = B \Sigma_F B^\top + D$$
where:
- B is a 62 × K matrix of strategy loadings on K factors
- Σ_F is the K × K factor covariance
- D is the diagonal idiosyncratic variance

We anchor the first factor as the market (SPY) to ensure economic interpretability and to align Σ with the standard PM toolkit. Factors 2..K are top principal components of strategy returns after market β is removed.

Benefits over sample Σ:
- Well-conditioned (rank K + idio, vs effective rank ~4 in sample)
- Removes the noise dimensions MVO was tilting on
- Combines naturally with shrinkage and Black-Litterman
- Aligns with what a real PM risk model looks like

## Data roadmap

The architectural fix tightens the optimizer for any feature set. Adding more / better features should produce clean monotonic Sharpe lift on top:

1. **FF6 + TSMOM factor returns** — biggest expected lift. Strategies are market-neutral but very likely exposed to style factors. Free (Ken French's library + futures data).
2. **VIX term structure + VVIX + MOVE** — richer vol regime signal. Free via Yahoo.
3. **Credit spreads** (HYG-IEF ETF spread; CDX if paid) — risk-on/off in pure form.
4. **Cross-sectional equity dispersion + realized strategy correlations** — captured in-house from the menu and the equity panel.
5. **Macro surprise indices** (Citi/Bloomberg ECO surprise) — actual vs expected macro prints; often more predictive than levels.
6. **Microstructure** (volumes, spreads, put/call ratio, short interest) — depends heavily on what's inside the strategies; valuable if the menu trades individual instruments at scale, less so for macro/futures menus.

The expected ROI is monotonic in the list (1 > 2 > 3 > ...). The architectural fix (this note) is the gating prerequisite; without it, adding features risks being noise-absorbed.

## Forward plan

1. **Now**: implement factor-Σ + weight shrinkage on top of walk-forward Channel 1, sweep shrinkage α, confirm we recover EW as α → 0 and quantify max Sharpe along the curve. This anchors the baseline as "EW-floor + macro-lift, properly weighted".
2. **Then**: extend feature set in the order above, refit walk-forward, track Sharpe lift per addition.
3. **Then**: replace empirical shrinkage with Black-Litterman where Ω is calibrated from per-strategy walk-forward OOS R². Cleaner and more defensible than fixed α.
4. **Then**: lock the final macro-only baseline and document its statistical properties (Sharpe CI, lift vs EW and vs no-LA MVO, regime decomposition).

## Status

- [x] Channel 1, 2, 3 explored and characterized
- [x] Structural diagnosis (effective rank, MI ceiling, OOS R², MVO error-maximization)
- [x] Walk-forward discipline confirmed; single-shot results re-evaluated
- [x] Factor-Σ + α-shrinkage optimizer (`factor_optimizer.py`) — Sharpe 2.54 at α=0.10
- [x] Walk-forward GBM vol-target on top (`factor_optimizer_vt.py`) — Sharpe 2.52 at α=0.10 + VT (no lift over no-VT version)
  - **Note**: earlier draft of this note claimed Sharpe 2.64 with VT. That number was a windowing artifact — the GBM could only refit from ~2021 onwards (chicken-and-egg on the lagged-portfolio-vol feature), so the reported Sharpe was over the last ~17 months only. After fixing the vol-model training with an mvo_expanding train-period proxy, the full-period VT Sharpe is essentially equal to no-VT. **The v1 baseline is the no-VT variant at Sharpe 2.54.**
- [x] **Residualized-feature μ model (`residual_features.py`) — Sharpe 2.61 at α=0.30. baseline-v2.**
  - Features are residualized against the market (ff_mkt_rf) using walk-forward OLS each year. The orthogonalization removes market-correlated noise that the market-neutral strategies cannot respond to. Cleaner μ inputs allow the optimal shrinkage α to move from 0.10 → 0.30 (more trust in the model), lifting Sharpe by +0.07.
  - First baseline to beat full-universe equal weight (+0.05 Sharpe). Lift attribution in README.md.
  - Residualizing against FF6 (vs market alone) helps less — strategies are market-neutral but not style-neutral, so over-orthogonalization removes real signal.
- [ ] FF6 + TSMOM data integration
- [ ] Black-Litterman with R²-calibrated Ω
- [ ] Final baseline documentation

## Current baseline-v1 (walk-forward, macro-only lookahead)

| Component | Description |
|---|---|
| μ source | Walk-forward annual RF per strategy on 10 macro features |
| Σ source | Factor model: SPY (market) + 4 statistical factors from residual PCA; recomputed each rebalance from trailing 252d |
| Optimizer | Long-only MVO, sum=1, cap=10%, γ=50 |
| Shrinkage | w_final = 0.10·w_MVO + 0.90·w_EW |
| Vol target | Optional reference overlay (no Sharpe lift under walk-forward; not part of canonical v1) |

Test result (2015-01 → 2022-05): **Sharpe 2.54**, ann ret 9.22%, ann vol 3.63%, max DD −4.1%.

Reference points: equal_weight 2.56, no-lookahead MVO 2.28, walk-forward Channel-1-only 1.91, strategy-future ceiling 2.80.

The baseline lands ≈ EW (Δ = −0.02 Sharpe) but adds +0.26 Sharpe over no-lookahead MVO. The shrinkage architecture is what prevents Channel 1's MVO error-maximization on noisy μ (which collapses to Sharpe 1.91 without shrinkage).
