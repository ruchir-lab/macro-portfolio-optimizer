"""
No-lookahead MVO baselines for cpo_data strategies.

At each month-end rebalance date t, use ONLY past data:
  - mu_i,t = trailing mean of strategy i's monthly returns over a chosen window
            (12m, 60m, or expanding from inception).
  - Sigma_t = cov of trailing 252 daily returns of strategies (no lookahead).
  - Solve long-only capped MVO; hold for next month.

This is the "real PM" style allocation — no peek at strategy or market futures.
Compared against equal-weight and against the lookahead-oracle results from
regime_oracle.py.

Outputs (./outputs/)
  - nolookahead_mvo_portfolio.csv   daily returns by variant
  - nolookahead_mvo_summary_full.csv   ann ret/vol/sharpe, full-sample (post-warmup)
  - nolookahead_mvo_summary_test.csv   same, test period only (2015-01+)
  - nolookahead_mvo_cum_returns.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

DATA_FILE = HERE / "cpo_data_obf.xlsx"

# Same optimizer config as regime_oracle.py for apples-to-apples.
COV_LOOKBACK = 252
GAMMA = 50.0
WEIGHT_CAP = 0.10
COV_RIDGE = 1e-8

# Trailing window options (in months).
MU_WINDOWS = {
    "trail_12m": 12,
    "trail_60m": 60,
    "expanding": None,   # use all history up to t
}

# For full-sample reporting, require a minimum warmup (don't trade until we
# have enough history for the slowest window and a stable covariance).
WARMUP_MONTHS = 60
TEST_START = "2015-01-01"


def load_strategies() -> pd.DataFrame:
    df = pd.read_excel(DATA_FILE)
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"], format="%Y-%b-%d")
    df = df.set_index("date").sort_index()
    df.columns = [c.strip() for c in df.columns]
    return df.astype(float)


def long_only_capped_mv_weights(mu, Sigma, gamma, cap):
    n = len(mu)
    cap = max(cap, 1.0 / n)
    try:
        x0 = np.linalg.solve(Sigma, mu)
    except np.linalg.LinAlgError:
        x0 = np.linalg.lstsq(Sigma, mu, rcond=None)[0]
    x0 = np.clip(x0, 0, cap)
    s = x0.sum()
    x0 = x0 / s if s > 1e-12 else np.full(n, 1.0 / n)

    def obj(w): return -mu @ w + 0.5 * gamma * w @ Sigma @ w
    def grad(w): return -mu + gamma * Sigma @ w
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0,
             "jac": lambda w: np.ones_like(w)},)
    bnd = [(0.0, cap)] * n
    res = minimize(obj, x0, jac=grad, method="SLSQP", bounds=bnd,
                   constraints=cons, options={"ftol": 1e-10, "maxiter": 300})
    w = res.x if res.success else x0
    w = np.clip(w, 0, cap)
    return w / w.sum()


def build_nolookahead_mvo(
    strat_daily: pd.DataFrame, mu_window_months: int | None,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Monthly rebalance. mu_t,i = trailing mean of monthly strategy returns over
    the past `mu_window_months` (or expanding if None). Sigma_t = trailing 252d
    daily cov scaled to the upcoming month length. Long-only capped MVO.

    Rebalance is at month-end t; weights apply to the next month (t, t_next].
    """
    idx = strat_daily.index
    # Pre-aggregate monthly returns for mu computation.
    strat_m = (1 + strat_daily).resample("ME").apply(lambda s: s.prod() - 1.0)

    # Rebalance dates = month-end trading days in the strategy index.
    rebal_dates = (
        pd.Series(idx, index=idx)
        .groupby(pd.PeriodIndex(idx, freq="M"))
        .max()
        .values
    )
    rebal_dates = pd.DatetimeIndex(rebal_dates)[:-1]  # drop last (no fwd window)

    n_all = strat_daily.shape[1]
    port_pieces = []
    weights_rows = []

    for i, t in enumerate(rebal_dates):
        t_next = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else idx[-1]
        fwd_idx = idx[(idx > t) & (idx <= t_next)]
        if len(fwd_idx) == 0:
            continue

        # mu from monthly returns strictly up to month containing t.
        m_idx_through_t = strat_m.index[strat_m.index <= t]
        if mu_window_months is None:
            mu_hist = strat_m.loc[m_idx_through_t]
        else:
            mu_hist = strat_m.loc[m_idx_through_t].iloc[-mu_window_months:]
        if len(mu_hist) < 6:
            continue
        mu = mu_hist.mean().values

        # Sigma from trailing 252 daily returns ending at t.
        hist = strat_daily.loc[idx <= t].iloc[-COV_LOOKBACK:]
        if len(hist) < 30:
            continue
        active = (hist.abs().sum(axis=0) > 0).values & np.isfinite(mu)
        if active.sum() < 2:
            continue

        Sigma = np.cov(hist.values[:, active], rowvar=False) * len(fwd_idx)
        Sigma = Sigma + COV_RIDGE * np.eye(Sigma.shape[0])
        w_a = long_only_capped_mv_weights(mu[active], Sigma, GAMMA, WEIGHT_CAP)
        w_full = np.zeros(n_all)
        w_full[active] = w_a

        weights_rows.append((t, w_full))
        port_pieces.append(pd.Series(
            strat_daily.loc[fwd_idx].values @ w_full, index=fwd_idx,
        ))

    port = pd.concat(port_pieces).sort_index() if port_pieces else pd.Series(dtype=float)
    weights = pd.DataFrame(
        [w for _, w in weights_rows],
        index=[t for t, _ in weights_rows],
        columns=strat_daily.columns,
    )
    return port, weights


def equal_weight_port(strat: pd.DataFrame, start: pd.Timestamp | None = None) -> pd.Series:
    """Equal weight across strategies that have any nonzero history by each date."""
    sub = strat.loc[strat.index >= (start or strat.index[0])]
    # At each day, use strategies with any nonzero return in the prior 252 days.
    out = []
    rolling_active = sub.rolling(252, min_periods=20).apply(
        lambda x: (np.abs(x) > 0).any(), raw=False
    )
    # Simpler: a strategy is active if it has any nonzero history strictly before today.
    active_mat = (sub.abs().cumsum(axis=0).shift(1) > 0).astype(float)
    weights = active_mat.div(active_mat.sum(axis=1).replace(0, np.nan), axis=0)
    ew = (sub * weights).sum(axis=1)
    return ew.dropna()


def perf(r: pd.Series) -> dict:
    if len(r) == 0:
        return {"ann_ret": np.nan, "ann_vol": np.nan, "sharpe": np.nan, "max_dd": np.nan}
    a = r.mean() * 252
    v = r.std() * np.sqrt(252)
    cum = (1 + r).cumprod()
    return {"ann_ret": a, "ann_vol": v,
            "sharpe": a / v if v > 0 else np.nan,
            "max_dd": (cum / cum.cummax() - 1).min()}


def main():
    print("Loading strategies...")
    strat = load_strategies()
    print(f"  {strat.shape[0]} days, {strat.shape[1]} strategies")

    print("Building no-lookahead MVO variants...")
    ports = {}
    for name, w in MU_WINDOWS.items():
        port, weights = build_nolookahead_mvo(strat, mu_window_months=w)
        ports[f"mvo_{name}"] = port
        weights.to_csv(OUT / f"mvo_{name}_weights.csv")
        s = perf(port)
        print(f"  {name:>10s}: ann_ret={s['ann_ret']:+.4f}  ann_vol={s['ann_vol']:.4f}  "
              f"sharpe={s['sharpe']:+.3f}  max_dd={s['max_dd']:+.3f}  "
              f"({len(port)} days)")

    print("\nEqual-weight reference...")
    ew = equal_weight_port(strat)
    ports["equal_weight"] = ew

    port_df = pd.DataFrame(ports).sort_index()
    port_df.to_csv(OUT / "nolookahead_mvo_portfolio.csv")

    # Full-sample stats, after warmup.
    warmup_cutoff = strat.index.min() + pd.DateOffset(months=WARMUP_MONTHS)
    full_df = port_df.loc[port_df.index >= warmup_cutoff]
    full_stats = pd.DataFrame({name: perf(full_df[name].dropna()) for name in full_df.columns}).T
    full_stats.to_csv(OUT / "nolookahead_mvo_summary_full.csv")

    # Test-period only (apples-to-apples with oracle).
    test_df = port_df.loc[port_df.index >= pd.Timestamp(TEST_START)]
    test_stats = pd.DataFrame({name: perf(test_df[name].dropna()) for name in test_df.columns}).T
    test_stats.to_csv(OUT / "nolookahead_mvo_summary_test.csv")

    print(f"\nFull-sample (post-warmup, from {warmup_cutoff.date()}):")
    print(full_stats.round(4).to_string())
    print(f"\nTest period (from {TEST_START}):")
    print(test_stats.round(4).to_string())

    # Plot full-sample cumulative returns.
    fig, ax = plt.subplots(figsize=(11, 6))
    (1 + full_df.fillna(0)).cumprod().plot(ax=ax, logy=True)
    ax.set_title("No-lookahead MVO baselines (long-only, capped 10%)")
    ax.set_ylabel("Cumulative return (log scale)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "nolookahead_mvo_cum_returns.png", dpi=140)

    print(f"\nOutputs in {OUT}/")


if __name__ == "__main__":
    main()
