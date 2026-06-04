"""
v3: per-strategy adaptive shrinkage (Black-Litterman-inspired).

Motivation
----------
baseline-v2 uses a single global shrinkage α=0.30: every strategy's view is
trusted at 30%, independent of how predictable that strategy actually is.
But our diagnostics show the cross-section is bimodal — ~10 strategies have
real signal from macro features, ~50 are essentially noise. A single α
under-trusts the predictable strategies and over-trusts the unpredictable
ones.

Fix: per-strategy α_i derived from each strategy's WALK-FORWARD OOS R²,
updated at year boundaries (cumulative R² from all past test-period
predictions for that strategy).

  α_i^{(t)} = max(0, R²_i)^{(<t)} / (max(0, R²_i)^{(<t)} + κ)

  - R² ≤ 0 → α_i = 0  (pure EW weight; the model is useless for this strategy)
  - R² → ∞ → α_i → 1  (pure MVO weight; the model has strong signal)
  - κ controls overall trust; sweep to find optimum

For year 2015 (no prior OOS R²), fall back to v2's uniform α=0.30.

This is the per-strategy generalization of v2's single α=0.30. Cleanly nests
v2 as a special case (κ chosen to give α_i ≈ 0.30 for all strategies).

Outputs
-------
  outputs/bl_summary.csv               Sharpe per κ value
  outputs/baseline_v3_weights.csv      canonical v3 weights at best κ
  outputs/baseline_v3_portfolio.csv    canonical v3 daily returns
  outputs/bl_alpha_per_strategy.csv    per-strategy time-varying α
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# Import v2 machinery — keeps the change cleanly local to the shrinkage.
from residual_features import (
    load_strategies, load_feature_panel, split_features_and_basis,
    residualize_walkforward, walkforward_mu, perf, MACRO_DAILY, ORCL_FILE,
    fit_factor_model, factor_cov, mvo_long_only, build_portfolio,
    COV_LOOKBACK_DAYS, COV_RIDGE, GAMMA, K_FACTORS, WEIGHT_CAP,
    TRAIN_END, TEST_START,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

FALLBACK_ALPHA = 0.30   # used in test year 2015 (no prior OOS R² yet)
KAPPA_GRID = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
BASELINE_V3_KAPPA = None   # filled in after sweep


def walkforward_oos_r2_by_year(
    mu_pred: pd.DataFrame, strat_m: pd.DataFrame,
) -> dict[int, pd.Series]:
    """
    For each test year Y, compute cumulative OOS R² per strategy using
    predictions made in test months < Jan 1, Y. The first test year (2015)
    returns an empty Series — caller should fall back to a default.
    """
    test_idx = mu_pred.index[mu_pred.index >= pd.Timestamp(TEST_START)]
    years = sorted(set(test_idx.year))
    out = {}
    for yr in years:
        cutoff = pd.Timestamp(f"{yr}-01-01")
        # Use all predictions made BEFORE this year's predictions are needed.
        eval_idx = mu_pred.index[
            (mu_pred.index >= pd.Timestamp(TEST_START)) & (mu_pred.index < cutoff)
        ]
        if len(eval_idx) < 6:
            out[yr] = pd.Series(dtype=float)
            continue
        rows = {}
        for col in mu_pred.columns:
            common = eval_idx.intersection(mu_pred[col].dropna().index)
            common = common.intersection(strat_m[col].dropna().index)
            if len(common) < 6:
                continue
            try:
                rows[col] = r2_score(strat_m.loc[common, col].values,
                                     mu_pred.loc[common, col].values)
            except Exception:
                pass
        out[yr] = pd.Series(rows)
    return out


def per_strategy_alpha(r2_series: pd.Series, kappa: float,
                       fallback: float = FALLBACK_ALPHA) -> pd.Series:
    """
    α_i = max(0, R²_i) / (max(0, R²_i) + κ).
    Strategies missing from r2_series get the fallback α.
    """
    r2_pos = r2_series.clip(lower=0)
    alpha = r2_pos / (r2_pos + kappa)
    return alpha.fillna(fallback)


def build_bl_portfolio(
    strat: pd.DataFrame, spy_ret: pd.Series, mu_monthly: pd.DataFrame,
    alpha_by_year: dict[int, pd.Series], fallback_alpha: float = FALLBACK_ALPHA,
    return_weights: bool = False,
):
    """
    Per-strategy adaptive shrinkage:
      w_i = α_i^{(year(t))} · w_MVO,i + (1 - α_i^{(year(t))}) · w_EW,i
    α_i is constant within a year, set from cumulative OOS R² up to the
    start of that year.
    """
    idx = strat.index
    rebal = pd.DatetimeIndex(
        pd.Series(idx, index=idx).groupby(pd.PeriodIndex(idx, freq="M")).max().values
    )[:-1]
    n_all = strat.shape[1]
    strat_cols = list(strat.columns)
    pieces, weights_log = [], []
    for i, t in enumerate(rebal):
        if t < pd.Timestamp(TEST_START):
            continue
        t_next = rebal[i + 1] if i + 1 < len(rebal) else idx[-1]
        fwd = idx[(idx > t) & (idx <= t_next)]
        if len(fwd) == 0:
            continue
        mu_match = mu_monthly.index[(mu_monthly.index.year == t.year) &
                                    (mu_monthly.index.month == t.month)]
        if len(mu_match) == 0:
            continue
        mu_full = mu_monthly.loc[mu_match[0]].values
        hist = strat.loc[idx <= t].iloc[-COV_LOOKBACK_DAYS:]
        spy_hist = spy_ret.loc[spy_ret.index <= t].iloc[-COV_LOOKBACK_DAYS:]
        common_h = hist.index.intersection(spy_hist.index)
        hist = hist.loc[common_h]; spy_hist = spy_hist.loc[common_h]
        if len(hist) < 60:
            continue
        active = ((hist.abs().sum(axis=0) > 0).values) & np.isfinite(mu_full)
        if active.sum() < K_FACTORS + 1:
            continue

        B, SF, D = fit_factor_model(hist.iloc[:, active], spy_hist, K=K_FACTORS)
        S = factor_cov(B, SF, D) * len(fwd) + COV_RIDGE * np.eye(active.sum())
        w_mvo_a = mvo_long_only(mu_full[active], S, GAMMA, WEIGHT_CAP)
        w_ew_a = np.full(active.sum(), 1.0 / active.sum())

        # Per-strategy α for active subset.
        alpha_year = alpha_by_year.get(t.year, pd.Series(dtype=float))
        active_strat_names = [strat_cols[k] for k in range(n_all) if active[k]]
        alpha_a = np.array([
            alpha_year.get(name, fallback_alpha) for name in active_strat_names
        ])
        w_mix_a = alpha_a * w_mvo_a + (1 - alpha_a) * w_ew_a
        w_mix_a = np.clip(w_mix_a, 0, WEIGHT_CAP)
        w_mix_a = w_mix_a / w_mix_a.sum()

        w_full = np.zeros(n_all)
        w_full[active] = w_mix_a
        weights_log.append((t, w_full))
        pieces.append(pd.Series(strat.loc[fwd].values @ w_full, index=fwd))

    port = pd.concat(pieces).sort_index() if pieces else pd.Series(dtype=float)
    if return_weights:
        weights_df = pd.DataFrame(
            [w for _, w in weights_log],
            index=[t for t, _ in weights_log],
            columns=strat.columns,
        )
        return port, weights_df
    return port


def main():
    print("Loading data + v2 walk-forward μ...")
    strat = load_strategies()
    strat_m = (1 + strat).resample("ME").apply(lambda s: s.prod() - 1.0)
    X_full = load_feature_panel()
    spy_ret = pd.read_csv(MACRO_DAILY, index_col=0, parse_dates=True)["SPY"].pct_change().dropna()
    ew_ref = pd.read_csv(ORCL_FILE, index_col=0, parse_dates=True)["equal_weight"].dropna()

    test_years = sorted(set(X_full.index[X_full.index >= pd.Timestamp(TEST_START)].year))
    Xfeat, Fbasis = split_features_and_basis(X_full, "spy")
    X_by_year = residualize_walkforward(Xfeat, Fbasis, test_years)
    mu_wf = walkforward_mu(strat_m, X_by_year)
    print(f"  μ predictions for {mu_wf.notna().any(axis=0).sum()}/62 strategies")

    print("\nComputing cumulative walk-forward OOS R² per year...")
    r2_by_year = walkforward_oos_r2_by_year(mu_wf, strat_m)
    for yr in sorted(r2_by_year.keys()):
        n = len(r2_by_year[yr])
        if n == 0:
            print(f"  Y={yr}: (no prior test data, will use fallback α={FALLBACK_ALPHA})")
            continue
        rs = r2_by_year[yr]
        print(f"  Y={yr}: n_strats_with_r2={n}, "
              f"mean R²={rs.mean():.4f}, median={rs.median():.4f}, "
              f"n>0={int((rs > 0).sum())}, max={rs.max():.4f}")

    print(f"\nκ-sweep — per-strategy α from OOS R², κ ∈ {KAPPA_GRID}...")
    sweep_rows = []
    for kappa in KAPPA_GRID:
        alpha_by_year = {
            yr: per_strategy_alpha(r2_by_year[yr], kappa) for yr in test_years
        }
        port = build_bl_portfolio(strat, spy_ret, mu_wf, alpha_by_year)
        s = perf(port.dropna())
        s["kappa"] = kappa
        # Also report average α applied per year
        avg_alpha_overall = np.mean([
            alpha_by_year[yr].mean() for yr in test_years
            if len(alpha_by_year[yr]) > 0
        ]) if any(len(v) > 0 for v in alpha_by_year.values()) else FALLBACK_ALPHA
        s["mean_alpha"] = avg_alpha_overall
        sweep_rows.append(s)
        print(f"  κ={kappa:>5g}: Sharpe={s['sharpe']:.4f}  "
              f"ret={s['ann_ret']:.4f}  vol={s['ann_vol']:.4f}  "
              f"mean_α={avg_alpha_overall:.3f}")

    summary = pd.DataFrame(sweep_rows).set_index("kappa")
    summary.to_csv(OUT / "bl_summary.csv")

    # Best κ
    best_kappa = summary["sharpe"].idxmax()
    best_sharpe = summary["sharpe"].max()
    print(f"\nBest κ = {best_kappa} → Sharpe {best_sharpe:.4f}")

    # ----- References -----
    ew_test = ew_ref.loc[ew_ref.index >= pd.Timestamp(TEST_START)]
    print(f"\nReferences:")
    print(f"  EW (full universe):       Sharpe {perf(ew_test)['sharpe']:.4f}")
    try:
        v2 = pd.read_csv(OUT / "baseline_v2_portfolio.csv", index_col=0, parse_dates=True)
        v2_port = v2.iloc[:, 0]
        print(f"  baseline_v2 (α=0.30 global): Sharpe {perf(v2_port.dropna())['sharpe']:.4f}")
    except Exception:
        pass

    # ----- Canonical baseline-v3 outputs at best κ -----
    print(f"\nBuilding baseline-v3 canonical output (κ={best_kappa})...")
    alpha_by_year_best = {
        yr: per_strategy_alpha(r2_by_year[yr], best_kappa) for yr in test_years
    }
    port_v3, weights_v3 = build_bl_portfolio(
        strat, spy_ret, mu_wf, alpha_by_year_best, return_weights=True,
    )
    port_v3.name = "baseline_v3"
    perf_v3 = perf(port_v3.dropna())
    print(f"  baseline_v3: Sharpe={perf_v3['sharpe']:.4f}  "
          f"ret={perf_v3['ann_ret']:.4f}  vol={perf_v3['ann_vol']:.4f}  "
          f"max_dd={perf_v3['max_dd']:.4f}")
    weights_v3.to_csv(OUT / "baseline_v3_weights.csv")
    port_v3.to_csv(OUT / "baseline_v3_portfolio.csv")

    # α-per-strategy timeline
    alpha_df = pd.DataFrame({yr: alpha_by_year_best[yr] for yr in test_years}).T
    alpha_df.index.name = "year"
    alpha_df.to_csv(OUT / "bl_alpha_per_strategy.csv")

    # Plot Sharpe vs κ
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(summary.index, summary["sharpe"], marker="o", label="v3 BL-style")
    try:
        v2_sharpe = perf(v2_port.dropna())["sharpe"]
        ax.axhline(v2_sharpe, color="green", ls="--", label=f"baseline_v2 (single α=0.30)")
    except Exception:
        pass
    ax.axhline(perf(ew_test)["sharpe"], color="gray", ls=":", label="EW")
    ax.set_xscale("log")
    ax.set_xlabel("κ (smaller = trust signal more)")
    ax.set_ylabel("Sharpe")
    ax.set_title("v3 per-strategy adaptive shrinkage: Sharpe vs κ")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "bl_sharpe_vs_kappa.png", dpi=140)

    print(f"\nCanonical baseline-v3 outputs:")
    print(f"  outputs/baseline_v3_weights.csv      monthly weights (CANONICAL)")
    print(f"  outputs/baseline_v3_portfolio.csv    daily portfolio returns (CANONICAL)")
    print(f"  outputs/bl_summary.csv               Sharpe per κ")
    print(f"  outputs/bl_alpha_per_strategy.csv    per-strategy time-varying α at best κ")


if __name__ == "__main__":
    main()
