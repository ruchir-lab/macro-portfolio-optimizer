"""
Architectural fix: factor-model Σ + weight shrinkage toward EW prior.

Σ structure
-----------
  Σ = B Σ_F B' + D
where
  factor 1   = SPY (market)        — explicit, economically anchored
  factors 2..K = top K-1 PCs of residuals after market-β removal (statistical)
  B (62 x K) = loadings (market β + projection on residual PCs)
  Σ_F (K x K) = factor return covariance
  D (62 x 62 diag) = idiosyncratic variance per strategy

This addresses two pathologies in our prior runs:
  1. Sample Σ had effective rank ~4 → noise dimensions blew up MVO
  2. Σ is now low-rank-plus-diagonal, perfectly conditioned

Weight shrinkage
----------------
  w_final = α · w_MVO + (1−α) · w_EW
α sweep in [0, 1]:  α=0 → equal weight; α=1 → pure MVO with factor Σ.
The α* that maximizes test Sharpe quantifies how much of the model's view is
actually useful.

Pipeline
--------
- Walk-forward annual refit of:
    Channel 1 RF μ model
    Factor model (B, Σ_F, D)
- For each test month: μ from RF, Σ from factor model, MVO long-only with cap
- Apply α-shrinkage to weights; compute portfolio for each α on a sweep

Outputs
-------
  outputs/factor_opt_<alpha>_portfolio.csv (per α)
  outputs/factor_opt_summary.csv  (one row per α, columns: ann_ret, ann_vol, sharpe, max_dd)
  outputs/factor_opt_sharpe_vs_alpha.png
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

DATA_FILE = HERE / "cpo_data_obf.xlsx"
MACRO_FEAT = OUT / "macro_features_monthly.csv"
MACRO_DAILY = OUT / "macro_raw_daily.csv"
ORCL_FILE = OUT / "oracle_test_portfolio.csv"

TRAIN_END = "2014-12-31"
TEST_START = "2015-01-01"

K_FACTORS = 5             # market + 4 statistical
COV_LOOKBACK_DAYS = 252   # also used as factor-model fit window for walk-forward refit
GAMMA = 50.0
WEIGHT_CAP = 0.10
COV_RIDGE = 1e-8
ALPHA_GRID = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90, 1.00]
RNG_SEED = 42


def load_strategies():
    df = pd.read_excel(DATA_FILE)
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"], format="%Y-%b-%d")
    df = df.set_index("date").sort_index()
    df.columns = [c.strip() for c in df.columns]
    return df.astype(float)


def load_macro():
    return pd.read_csv(MACRO_FEAT, index_col=0, parse_dates=True)


def load_spy_daily():
    md = pd.read_csv(MACRO_DAILY, index_col=0, parse_dates=True)
    return md["SPY"].pct_change().dropna()


# ---------- factor model ----------
def fit_factor_model(strat_daily: pd.DataFrame, spy_ret: pd.Series, K: int):
    """
    Fit a K-factor model on the supplied (train) daily strategy data.
      Factor 1: SPY return
      Factors 2..K: top K-1 PCs of residuals after market β removal
    Returns B (n_strat x K), Sigma_F (K x K), D_idio (n_strat,)
    """
    common = strat_daily.index.intersection(spy_ret.index)
    R = strat_daily.loc[common].values    # n_days x n_strat
    s = spy_ret.loc[common].values         # n_days

    n_strat = R.shape[1]
    # Market β per strategy (OLS).
    s_mean = s.mean()
    s_var = max(np.var(s, ddof=1), 1e-12)
    betas = np.array([
        ((R[:, i] - R[:, i].mean()) * (s - s_mean)).sum() / ((s - s_mean) ** 2).sum()
        for i in range(n_strat)
    ])
    # Residuals after removing market.
    resid = R - np.outer(s, betas) - (R.mean(axis=0) - betas * s_mean)

    # PCA on residuals — top K-1 components.
    cov_resid = np.cov(resid, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov_resid)
    idx_top = np.argsort(eigvals)[::-1][:K - 1]
    Q = eigvecs[:, idx_top]               # n_strat x (K-1) — loadings of stat factors
    # Statistical factor returns = resid @ Q / scale; we keep them as resid @ Q
    # because Q is orthonormal columns from eigh (unit-norm).
    stat_factor_ret = resid @ Q           # n_days x (K-1)

    # Stack factor returns: column 0 = SPY, cols 1..K-1 = stat factors
    F_ret = np.column_stack([s, stat_factor_ret])    # n_days x K
    Sigma_F = np.cov(F_ret, rowvar=False)

    # Loadings B: market β as column 0, Q as columns 1..K-1.
    B = np.column_stack([betas, Q])

    # Idio variance: D = diag(var(R - F @ B'))
    # Reconstruction:  R̂ = F_ret @ B'  (n_days x n_strat)
    R_hat = F_ret @ B.T
    resid_full = R - R_hat
    D = np.var(resid_full, axis=0, ddof=1)
    D = np.clip(D, 1e-12, None)
    return B, Sigma_F, D


def factor_cov(B: np.ndarray, Sigma_F: np.ndarray, D: np.ndarray) -> np.ndarray:
    return B @ Sigma_F @ B.T + np.diag(D)


# ---------- μ walk-forward (same as before) ----------
def walkforward_mu(strat_m: pd.DataFrame, X: pd.DataFrame,
                   min_train_months: int = 60) -> pd.DataFrame:
    feat = list(X.columns)
    pred = pd.DataFrame(index=X.index, columns=strat_m.columns, dtype=float)
    valid_X = X[X.notna().all(axis=1)]
    test_years = sorted(set(valid_X.index[valid_X.index >= pd.Timestamp(TEST_START)].year))
    for yr in test_years:
        cutoff = pd.Timestamp(f"{yr}-01-01")
        idx_tr = valid_X.index[valid_X.index < cutoff]
        idx_te = valid_X.index[(valid_X.index >= cutoff) &
                               (valid_X.index < pd.Timestamp(f"{yr + 1}-01-01"))]
        if len(idx_te) == 0:
            continue
        Xte = X.loc[idx_te, feat].values
        for col in strat_m.columns:
            y = strat_m[col].reindex(idx_tr)
            mask = y.notna() & ((y.fillna(0).ne(0)).cumsum() > 0)
            if int(mask.sum()) < min_train_months:
                continue
            Xtr = X.loc[idx_tr[mask], feat].values
            ytr = y.loc[mask].values
            rf = RandomForestRegressor(
                n_estimators=400, max_depth=3, min_samples_leaf=20,
                max_features=0.5, random_state=RNG_SEED, n_jobs=-1,
            ).fit(Xtr, ytr)
            pred.loc[idx_te, col] = rf.predict(Xte)
    return pred


# ---------- MVO + shrinkage ----------
def mvo_long_only(mu, Sigma, gamma, cap):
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


def shrink_weights(w_mvo: np.ndarray, w_ew: np.ndarray, alpha: float) -> np.ndarray:
    w = alpha * w_mvo + (1 - alpha) * w_ew
    w = np.clip(w, 0, 1)
    return w / w.sum()


# ---------- pipeline ----------
def build_portfolios_walkforward(
    strat: pd.DataFrame, spy_ret: pd.Series, mu_monthly: pd.DataFrame,
    alpha_grid: list,
) -> tuple[dict, dict]:
    """
    For each test month:
      1. Refit factor model on trailing 252d of strategy returns (no lookahead).
      2. Build factor Σ; ridge for numerical stability.
      3. Compute MVO weights using μ_RF + factor Σ.
      4. Compute EW weights over active strategies.
      5. For each α: w_α = α·w_MVO + (1-α)·w_EW, hold for next month.
    Returns dict[alpha → daily return series] and dict[alpha → weights DataFrame].
    """
    idx = strat.index
    rebal = (pd.Series(idx, index=idx)
             .groupby(pd.PeriodIndex(idx, freq="M"))
             .max()
             .values)
    rebal = pd.DatetimeIndex(rebal)[:-1]

    n_all = strat.shape[1]
    pieces_by_alpha = {a: [] for a in alpha_grid}
    weights_by_alpha = {a: [] for a in alpha_grid}

    for i, t in enumerate(rebal):
        if t < pd.Timestamp(TEST_START):
            continue
        t_next = rebal[i + 1] if i + 1 < len(rebal) else idx[-1]
        fwd = idx[(idx > t) & (idx <= t_next)]
        if len(fwd) == 0:
            continue

        # μ lookup
        mu_match = mu_monthly.index[(mu_monthly.index.year == t.year) &
                                    (mu_monthly.index.month == t.month)]
        if len(mu_match) == 0:
            continue
        mu_full = mu_monthly.loc[mu_match[0]].values

        # Σ via factor model on trailing 252d
        hist = strat.loc[idx <= t].iloc[-COV_LOOKBACK_DAYS:]
        if len(hist) < 60:
            continue
        spy_hist = spy_ret.loc[spy_ret.index <= t].iloc[-COV_LOOKBACK_DAYS:]
        common_h = hist.index.intersection(spy_hist.index)
        hist = hist.loc[common_h]
        spy_hist = spy_hist.loc[common_h]
        if len(hist) < 60:
            continue

        # Active = nonzero history & finite μ
        active = ((hist.abs().sum(axis=0) > 0).values) & np.isfinite(mu_full)
        if active.sum() < K_FACTORS + 1:
            continue

        # Fit factor model on the active strategies.
        B_a, SigmaF_a, D_a = fit_factor_model(hist.iloc[:, active], spy_hist, K=K_FACTORS)
        Sigma_a = factor_cov(B_a, SigmaF_a, D_a) * len(fwd)
        Sigma_a = Sigma_a + COV_RIDGE * np.eye(Sigma_a.shape[0])

        # MVO and EW (over active subset).
        mu_a = mu_full[active]
        w_mvo_a = mvo_long_only(mu_a, Sigma_a, GAMMA, WEIGHT_CAP)
        w_ew_a = np.full(active.sum(), 1.0 / active.sum())

        for a in alpha_grid:
            w_a = shrink_weights(w_mvo_a, w_ew_a, a)
            w_full = np.zeros(n_all)
            w_full[active] = w_a
            weights_by_alpha[a].append((t, w_full))
            pieces_by_alpha[a].append(
                pd.Series(strat.loc[fwd].values @ w_full, index=fwd)
            )

    port = {a: pd.concat(pieces_by_alpha[a]).sort_index()
            if pieces_by_alpha[a] else pd.Series(dtype=float)
            for a in alpha_grid}
    weights = {a: pd.DataFrame(
                    [w for _, w in weights_by_alpha[a]],
                    index=[t for t, _ in weights_by_alpha[a]],
                    columns=strat.columns,
                ) for a in alpha_grid}
    return port, weights


def perf(r: pd.Series) -> dict:
    if len(r) < 2:
        return dict(ann_ret=np.nan, ann_vol=np.nan, sharpe=np.nan, max_dd=np.nan)
    a = r.mean() * 252
    v = r.std() * np.sqrt(252)
    cum = (1 + r).cumprod()
    return dict(ann_ret=a, ann_vol=v,
                sharpe=a / v if v > 0 else np.nan,
                max_dd=(cum / cum.cummax() - 1).min())


def main():
    print("Loading data...")
    strat = load_strategies()
    strat_m = (1 + strat).resample("ME").apply(lambda s: s.prod() - 1.0)
    X = load_macro()
    X = X[X.notna().all(axis=1)]
    spy_ret = load_spy_daily()

    print("\n[Channel 1] Walk-forward μ predictions (annual refit)...")
    mu_wf = walkforward_mu(strat_m, X)
    mu_wf.to_csv(OUT / "factor_opt_mu_walkforward.csv")
    n_strats_pred = mu_wf.notna().any(axis=0).sum()
    print(f"  μ predictions available for {n_strats_pred}/62 strategies")

    print(f"\nBuilding factor-Σ + α-shrinkage portfolios for α in {ALPHA_GRID}...")
    ports, weights = build_portfolios_walkforward(strat, spy_ret, mu_wf, ALPHA_GRID)

    # Save and summarize
    summary_rows = []
    for a, p in ports.items():
        s = perf(p.dropna())
        s["alpha"] = a
        summary_rows.append(s)
        # Save weights
        weights[a].to_csv(OUT / f"factor_opt_alpha{a:g}_weights.csv")
    summary = pd.DataFrame(summary_rows).set_index("alpha").sort_index()
    print("\n=== Sharpe vs α (test 2015-01 → 2022-05) ===")
    print(summary.round(4).to_string())

    # Add references for comparison.
    prior_orcl = pd.read_csv(ORCL_FILE, index_col=0, parse_dates=True)
    ew_ref = prior_orcl["equal_weight"].dropna()
    orcl_ref = prior_orcl["oracle_rf"].dropna()
    ref_rows = []
    for name, s in [("equal_weight (ref)", ew_ref),
                    ("oracle_rf_singleshot (ref)", orcl_ref)]:
        ref_rows.append({"name": name, **perf(s.loc[s.index >= pd.Timestamp(TEST_START)])})
    refs = pd.DataFrame(ref_rows).set_index("name")
    print("\n=== References ===")
    print(refs.round(4).to_string())

    summary.to_csv(OUT / "factor_opt_summary.csv")
    refs.to_csv(OUT / "factor_opt_references.csv")

    # Plot Sharpe vs α
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(summary.index, summary["sharpe"], marker="o", label="factor-Σ + α-shrink")
    ax.axhline(refs.loc["equal_weight (ref)", "sharpe"], color="gray", ls="--",
               label="EW reference")
    ax.axhline(refs.loc["oracle_rf_singleshot (ref)", "sharpe"], color="black",
               ls=":", label="oracle_rf single-shot reference")
    ax.set_xlabel("shrinkage α (0 = EW, 1 = full MVO)")
    ax.set_ylabel("test Sharpe")
    ax.set_title("Factor-Σ + weight-shrinkage: Sharpe vs α")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "factor_opt_sharpe_vs_alpha.png", dpi=140)
    print(f"\nOutputs in {OUT}/")


if __name__ == "__main__":
    main()
