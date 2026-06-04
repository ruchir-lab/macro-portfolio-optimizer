"""
Lookahead-optimal portfolio analysis for cpo_data strategies (alpha-channel).

These strategies are market-neutral: full-sample OLS on SPY gives mean |beta|
~ 0.04, median R^2 ~ 0.1%. So SPY is not a meaningful signal channel; the
strategies' own forward returns are. We construct the lookahead oracle on that
channel instead.

Pipeline:
  1. Load strategy daily returns from cpo_data_obf.xlsx (62 strategies, 1997-2022).
  2. Download SPY daily prices from Yahoo (for the alpha/beta characterization).
  3. Estimate per-strategy alpha_i, beta_i via OLS (full sample) -- for reference.
  4. For each month-end rebalance date t with forward window (t, t_next]:
       - Compute realized forward return r_i,fwd per strategy (LOOKAHEAD BY DESIGN).
       - Estimate trailing covariance Sigma from last COV_LOOKBACK daily returns
         and rescale to the forward window's day count (no lookahead).
       - sigma_i = sqrt(diag(Sigma))  (trailing per-strategy vol at window scale).
       - Draw eta_i ~ N(0,1) iid; forecast mu_i = r_i,fwd + s * eta_i * sigma_i.
       - Solve long-only mean-variance:
             min  -mu'w + (gamma/2) w'Sigma w   s.t.  w >= 0, sum(w) = 1.
       - Hold weights through the forward window.
  5. Sweep noise amplitude s; report ann return / vol / Sharpe.

Interpretation:
  s = 0 is the perfect oracle -- this is the upper-bound baseline.
  As s grows the forecast degrades; portfolio Sharpe decays toward the
  no-information bound. The s* at which lookahead Sharpe matches your live
  (no-lookahead) portfolio's Sharpe estimates the effective SNR of the live
  signal.

Outputs (in ./outputs/):
  - alpha_beta.csv             : per-strategy alpha, beta, t-stats, R^2
  - spy_returns.csv            : cached SPY daily returns
  - lookahead_weights_s{X}.csv : monthly weights per s
  - lookahead_portfolio_returns.csv
  - summary.csv                : ann return / vol / Sharpe per s
  - cum_returns.png, sharpe_vs_s.png
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

# ----- config -----
DATA_FILE = HERE / "cpo_data_obf.xlsx"
SPY_CACHE = OUT / "spy_returns.csv"
COV_LOOKBACK = 252         # trading days for trailing covariance
S_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0]
GAMMA = 10.0               # mean-variance risk-aversion (objective: -mu'w + (gamma/2) w'Sigma w)
COV_RIDGE = 1e-8           # tiny diagonal for numerical stability
RNG_SEED = 42


def load_strategies() -> pd.DataFrame:
    df = pd.read_excel(DATA_FILE)
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"], format="%Y-%b-%d")
    df = df.set_index("date").sort_index()
    df.columns = [c.strip() for c in df.columns]
    return df.astype(float)


def load_spy(start: str, end: str) -> pd.Series:
    if SPY_CACHE.exists():
        s = pd.read_csv(SPY_CACHE, index_col=0, parse_dates=True).iloc[:, 0]
        s.index.name = "date"
        return s
    print(f"Downloading SPY {start} -> {end} from Yahoo...")
    px = yf.download("SPY", start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(px.columns, pd.MultiIndex):
        px.columns = px.columns.get_level_values(0)
    close = px["Close"].dropna()
    r = close.pct_change().dropna()
    r.name = "spy"
    r.index.name = "date"
    r.to_csv(SPY_CACHE)
    return r


def estimate_alpha_beta(strat: pd.DataFrame, spy: pd.Series) -> pd.DataFrame:
    """Full-sample OLS r_i = alpha + beta * r_SPY + eps for each strategy."""
    # Align on common dates and drop leading zeros (pre-inception) per strategy.
    common = strat.index.intersection(spy.index)
    strat = strat.loc[common]
    spy = spy.loc[common]

    rows = []
    X = sm.add_constant(spy.values)
    for col in strat.columns:
        y = strat[col].values
        # Skip days before strategy inception (leading zeros).
        first_nz = np.argmax(np.abs(y) > 0)
        ys = y[first_nz:]
        Xs = X[first_nz:]
        if len(ys) < 60:
            rows.append((col, np.nan, np.nan, np.nan, np.nan, np.nan, 0))
            continue
        model = sm.OLS(ys, Xs).fit()
        rows.append(
            (
                col,
                model.params[0],
                model.params[1],
                model.tvalues[0],
                model.tvalues[1],
                model.rsquared,
                len(ys),
            )
        )
    out = pd.DataFrame(
        rows,
        columns=["strategy", "alpha", "beta", "t_alpha", "t_beta", "r2", "n_obs"],
    ).set_index("strategy")
    return out


def month_end_dates(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each month present in idx."""
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(s.dt.to_period("M")).max().values)


def long_only_mv_weights(mu: np.ndarray, Sigma: np.ndarray, gamma: float) -> np.ndarray:
    """
    Solve: min  -mu'w + (gamma/2) w'Sigma w
           s.t. w >= 0, sum(w) = 1.

    Uses SLSQP on the simplex. For n ~ 62 this is fast and reliable.
    Initial guess is the unconstrained tangency projected onto the simplex
    via clipping + renormalization (good warm start).
    """
    n = len(mu)

    # Warm start: clip unconstrained tangency to simplex.
    try:
        x0 = np.linalg.solve(Sigma, mu)
    except np.linalg.LinAlgError:
        x0 = np.linalg.lstsq(Sigma, mu, rcond=None)[0]
    x0 = np.clip(x0, 0, None)
    s0 = x0.sum()
    x0 = x0 / s0 if s0 > 1e-12 else np.full(n, 1.0 / n)

    def objective(w):
        return -mu @ w + 0.5 * gamma * w @ Sigma @ w

    def gradient(w):
        return -mu + gamma * Sigma @ w

    constraints = ({"type": "eq", "fun": lambda w: w.sum() - 1.0,
                    "jac": lambda w: np.ones_like(w)},)
    bounds = [(0.0, 1.0)] * n

    res = minimize(
        objective, x0, jac=gradient, method="SLSQP",
        bounds=bounds, constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 200},
    )
    if not res.success:
        # Fall back to warm start if optimizer flakes.
        return x0
    w = res.x
    # Clean up tiny numerical violations.
    w = np.clip(w, 0, None)
    return w / w.sum()


def build_lookahead_weights(
    strat: pd.DataFrame,
    s_noise: float,
    gamma: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build month-end-rebalanced long-only mean-variance portfolio with
    forecast mu_i = r_i,fwd + s * eta_i * sigma_i  (lookahead on r_i,fwd).

    Returns:
      weights_monthly : DataFrame indexed by rebalance date, columns = strategies
      portfolio_daily : Series of daily portfolio returns over the period
                        weights are held
    """
    idx = strat.index
    rebal_dates = month_end_dates(idx)
    rebal_dates = rebal_dates[:-1]  # last has no forward window

    weights_rows = []
    port_returns = []

    n_all = strat.shape[1]
    for i, t in enumerate(rebal_dates):
        t_next = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else idx[-1]
        fwd_idx = idx[(idx > t) & (idx <= t_next)]
        if len(fwd_idx) == 0:
            continue

        # Trailing daily history strictly through t.
        hist = strat.loc[idx <= t].iloc[-COV_LOOKBACK:]
        if len(hist) < 30:
            continue

        # Only strategies that have nonzero history by t.
        active = (hist.abs().sum(axis=0) > 0).values
        if active.sum() < 2:
            continue

        # Covariance at the forward-window scale.
        Sigma_daily = np.cov(hist.values[:, active], rowvar=False)
        Sigma = Sigma_daily * len(fwd_idx)
        Sigma = Sigma + COV_RIDGE * np.eye(Sigma.shape[0])
        sigma_i = np.sqrt(np.diag(Sigma))  # window-scale vol per strategy

        # Realized forward window return per strategy (simple sum of daily;
        # equivalent to log-cumulation at first order, fine for monthly horizon).
        r_fwd_active = strat.loc[fwd_idx].values[:, active].sum(axis=0)

        # Forecast: lookahead truth corrupted by per-strategy Gaussian noise.
        eta = rng.standard_normal(active.sum())
        mu = r_fwd_active + s_noise * eta * sigma_i

        w_a = long_only_mv_weights(mu, Sigma, gamma)
        w_full = np.zeros(n_all)
        w_full[active] = w_a

        weights_rows.append((t, w_full))
        port_daily = strat.loc[fwd_idx].values @ w_full
        port_returns.append(pd.Series(port_daily, index=fwd_idx))

    weights_df = pd.DataFrame(
        [w for _, w in weights_rows],
        index=[t for t, _ in weights_rows],
        columns=strat.columns,
    )
    port_daily = pd.concat(port_returns).sort_index() if port_returns else pd.Series(dtype=float)
    return weights_df, port_daily


def perf_stats(r: pd.Series) -> dict:
    if len(r) == 0:
        return {"ann_ret": np.nan, "ann_vol": np.nan, "sharpe": np.nan, "max_dd": np.nan}
    ann_ret = r.mean() * 252
    ann_vol = r.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    cum = (1 + r).cumprod()
    dd = (cum / cum.cummax() - 1).min()
    return {"ann_ret": ann_ret, "ann_vol": ann_vol, "sharpe": sharpe, "max_dd": dd}


def main():
    print("Loading strategies...")
    strat = load_strategies()
    print(f"  {strat.shape[0]} days, {strat.shape[1]} strategies, "
          f"{strat.index.min().date()} -> {strat.index.max().date()}")

    spy = load_spy(
        start=str(strat.index.min().date()),
        end=str((strat.index.max() + pd.Timedelta(days=1)).date()),
    )
    print(f"  SPY: {len(spy)} days, {spy.index.min().date()} -> {spy.index.max().date()}")

    print("Estimating alpha/beta per strategy...")
    ab = estimate_alpha_beta(strat, spy)
    ab.to_csv(OUT / "alpha_beta.csv")
    print(ab.describe().loc[["mean", "std", "min", "max"]][["alpha", "beta", "r2"]])

    print(f"\nBuilding long-only lookahead-optimal portfolios (gamma={GAMMA}) across s grid...")
    all_port = {}
    summary_rows = []
    for s in S_GRID:
        rng = np.random.default_rng(RNG_SEED + int(s * 1000))
        w, r = build_lookahead_weights(strat, s_noise=s, gamma=GAMMA, rng=rng)
        w.to_csv(OUT / f"lookahead_weights_s{s:g}.csv")
        all_port[f"s={s:g}"] = r
        stats = perf_stats(r)
        stats["s"] = s
        summary_rows.append(stats)
        print(f"  s={s:>5g}: ann_ret={stats['ann_ret']:+.4f}  "
              f"ann_vol={stats['ann_vol']:.4f}  Sharpe={stats['sharpe']:+.3f}  "
              f"max_dd={stats['max_dd']:+.3f}")

    port_df = pd.DataFrame(all_port)
    port_df.to_csv(OUT / "lookahead_portfolio_returns.csv")
    summary = pd.DataFrame(summary_rows).set_index("s")
    summary.to_csv(OUT / "summary.csv")

    # Plots
    fig, ax = plt.subplots(figsize=(10, 6))
    (1 + port_df.fillna(0)).cumprod().plot(ax=ax, logy=True)
    ax.set_title("Lookahead-optimal portfolio: cumulative return by noise amplitude s")
    ax.set_ylabel("Cumulative return (log scale)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "cum_returns.png", dpi=140)

    fig, ax = plt.subplots(figsize=(8, 5))
    summary["sharpe"].plot(ax=ax, marker="o")
    ax.set_xlabel("noise amplitude s")
    ax.set_ylabel("annualized Sharpe")
    ax.set_title("Lookahead-optimal Sharpe vs noise amplitude")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "sharpe_vs_s.png", dpi=140)

    print(f"\nAll outputs written to {OUT}/")


if __name__ == "__main__":
    main()
