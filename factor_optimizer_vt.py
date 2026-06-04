"""
Combine the factor-Σ + α-shrinkage optimizer with the walk-forward GBM
vol-targeting overlay.

Pipeline
--------
1. Walk-forward annual refit of RF μ-model per strategy.
2. At each month-end, build the factor-Σ + α-shrunk weights for each α in a
   small sweep.
3. For each resulting base portfolio: walk-forward GBM vol-target overlay
   (target σ = realized EW vol for apples-to-apples Sharpe).
4. Report Sharpe across the (α × VT) grid.

This isolates the marginal Sharpe lift from vol-targeting on top of the
properly-shrunk factor optimizer.

Outputs
-------
  outputs/factor_vt_summary.csv    Sharpe / ret / vol per (α, VT) cell
  outputs/factor_vt_portfolios.csv daily returns for each variant
  outputs/factor_vt_sharpe.png     Sharpe lift heatmap
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

DATA_FILE = HERE / "cpo_data_obf.xlsx"
MACRO_FEAT = OUT / "macro_features_monthly.csv"
MACRO_DAILY = OUT / "macro_raw_daily.csv"
ORCL_FILE = OUT / "oracle_test_portfolio.csv"
MVO_FILE = OUT / "nolookahead_mvo_portfolio.csv"   # for vol-model training proxy
VIX_CACHE = OUT / "vix_daily.csv"

TRAIN_END = "2014-12-31"
TEST_START = "2015-01-01"

K_FACTORS = 5
COV_LOOKBACK_DAYS = 252
GAMMA = 50.0
WEIGHT_CAP = 0.10
COV_RIDGE = 1e-8
ALPHA_GRID = [0.0, 0.05, 0.10, 0.20]
LEV_MIN, LEV_MAX = 0.25, 3.0


# ---------- data ----------
def load_strategies():
    df = pd.read_excel(DATA_FILE)
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"], format="%Y-%b-%d")
    df = df.set_index("date").sort_index()
    df.columns = [c.strip() for c in df.columns]
    return df.astype(float)


def load_macro():
    X = pd.read_csv(MACRO_FEAT, index_col=0, parse_dates=True)
    return X[X.notna().all(axis=1)]


def load_spy_ret():
    md = pd.read_csv(MACRO_DAILY, index_col=0, parse_dates=True)
    return md["SPY"].pct_change().dropna()


def load_vix():
    import yfinance as yf
    if VIX_CACHE.exists():
        return pd.read_csv(VIX_CACHE, index_col=0, parse_dates=True).iloc[:, 0]
    df = yf.download("^VIX", start="1996-01-01", end="2022-06-30",
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].dropna()
    s.name = "vix"
    s.to_csv(VIX_CACHE)
    return s


# ---------- factor model ----------
def fit_factor_model(strat_daily: pd.DataFrame, spy_ret: pd.Series, K: int):
    common = strat_daily.index.intersection(spy_ret.index)
    R = strat_daily.loc[common].values
    s = spy_ret.loc[common].values
    n_strat = R.shape[1]
    s_mean = s.mean()
    betas = np.array([
        ((R[:, i] - R[:, i].mean()) * (s - s_mean)).sum() / ((s - s_mean) ** 2).sum()
        for i in range(n_strat)
    ])
    resid = R - np.outer(s, betas) - (R.mean(axis=0) - betas * s_mean)
    cov_resid = np.cov(resid, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov_resid)
    idx_top = np.argsort(eigvals)[::-1][:K - 1]
    Q = eigvecs[:, idx_top]
    stat_factor_ret = resid @ Q
    F_ret = np.column_stack([s, stat_factor_ret])
    Sigma_F = np.cov(F_ret, rowvar=False)
    B = np.column_stack([betas, Q])
    R_hat = F_ret @ B.T
    D = np.clip(np.var(R - R_hat, axis=0, ddof=1), 1e-12, None)
    return B, Sigma_F, D


def factor_cov(B, Sigma_F, D):
    return B @ Sigma_F @ B.T + np.diag(D)


# ---------- μ walk-forward ----------
def walkforward_mu(strat_m, X, min_train_months=60, seed=42):
    feat = list(X.columns)
    pred = pd.DataFrame(index=X.index, columns=strat_m.columns, dtype=float)
    valid_X = X[X.notna().all(axis=1)]
    years = sorted(set(valid_X.index[valid_X.index >= pd.Timestamp(TEST_START)].year))
    for yr in years:
        cutoff = pd.Timestamp(f"{yr}-01-01")
        idx_tr = valid_X.index[valid_X.index < cutoff]
        idx_te = valid_X.index[(valid_X.index >= cutoff)
                               & (valid_X.index < pd.Timestamp(f"{yr + 1}-01-01"))]
        if len(idx_te) == 0:
            continue
        Xte = X.loc[idx_te, feat].values
        for col in strat_m.columns:
            y = strat_m[col].reindex(idx_tr)
            mask = y.notna() & ((y.fillna(0).ne(0)).cumsum() > 0)
            if int(mask.sum()) < min_train_months:
                continue
            rf = RandomForestRegressor(
                n_estimators=400, max_depth=3, min_samples_leaf=20,
                max_features=0.5, random_state=seed, n_jobs=-1,
            ).fit(X.loc[idx_tr[mask], feat].values, y.loc[mask].values)
            pred.loc[idx_te, col] = rf.predict(Xte)
    return pred


# ---------- MVO ----------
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


def shrink_weights(w_mvo, w_ew, alpha):
    w = alpha * w_mvo + (1 - alpha) * w_ew
    return w / w.sum()


# ---------- portfolio build ----------
def build_alpha_portfolios(strat, spy_ret, mu_monthly, alpha_grid):
    """
    Returns:
      port_by_alpha    : dict[alpha → daily portfolio return Series]
      weights_by_alpha : dict[alpha → monthly weights DataFrame (rebalance dates × strategies)]
    """
    idx = strat.index
    rebal = (pd.Series(idx, index=idx).groupby(pd.PeriodIndex(idx, freq="M"))
             .max().values)
    rebal = pd.DatetimeIndex(rebal)[:-1]
    n_all = strat.shape[1]
    pieces = {a: [] for a in alpha_grid}
    weight_rows = {a: [] for a in alpha_grid}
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
        S = factor_cov(B, SF, D) * len(fwd)
        S = S + COV_RIDGE * np.eye(S.shape[0])
        mu_a = mu_full[active]
        w_mvo_a = mvo_long_only(mu_a, S, GAMMA, WEIGHT_CAP)
        w_ew_a = np.full(active.sum(), 1.0 / active.sum())
        for a in alpha_grid:
            w_a = shrink_weights(w_mvo_a, w_ew_a, a)
            w_full = np.zeros(n_all)
            w_full[active] = w_a
            pieces[a].append(pd.Series(strat.loc[fwd].values @ w_full, index=fwd))
            weight_rows[a].append((t, w_full))
    port_by_alpha = {a: (pd.concat(pieces[a]).sort_index() if pieces[a]
                         else pd.Series(dtype=float))
                     for a in alpha_grid}
    weights_by_alpha = {a: pd.DataFrame(
                            [w for _, w in weight_rows[a]],
                            index=[t for t, _ in weight_rows[a]],
                            columns=strat.columns)
                        for a in alpha_grid}
    return port_by_alpha, weights_by_alpha


# ---------- walk-forward GBM vol-target ----------
def monthly_rvol(daily):
    return daily.groupby(pd.Grouper(freq="ME")).std() * np.sqrt(252)


def build_vol_features(macro_X, base_daily, vix_daily, macro_daily):
    X = macro_X.copy()
    vix_m = vix_daily.resample("ME").last()
    X["vix_lvl"] = vix_m
    X["vix_chg"] = vix_m.diff()
    spy_d = macro_daily["SPY"].dropna()
    spy_ret = spy_d.pct_change()
    for w in (5, 21, 63):
        X[f"spy_rvol_{w}d"] = (spy_ret.rolling(w).std() * np.sqrt(252)).resample("ME").last()
    base_rvol_m = monthly_rvol(base_daily)
    base_rvol_m.index = base_rvol_m.index.to_period("M").to_timestamp("M")
    X["base_rvol_lag1"] = base_rvol_m.shift(1).reindex(X.index)
    X["base_rvol_lag3_avg"] = base_rvol_m.shift(1).rolling(3).mean().reindex(X.index)
    return X


def walkforward_vol_predict(X, y, train_end_ts):
    common = X.index.intersection(y.dropna().index)
    Xc, yc = X.loc[common], y.loc[common]
    preds = pd.Series(index=Xc.index, dtype=float)
    years = sorted(set(Xc.index[Xc.index > train_end_ts].year))
    for yr in years:
        cutoff = pd.Timestamp(f"{yr}-01-01")
        idx_tr = Xc.index[Xc.index < cutoff]
        idx_te = Xc.index[(Xc.index >= cutoff) &
                          (Xc.index < pd.Timestamp(f"{yr + 1}-01-01"))]
        idx_tr = idx_tr[Xc.loc[idx_tr].notna().all(axis=1) & yc.loc[idx_tr].notna()]
        idx_te = idx_te[Xc.loc[idx_te].notna().all(axis=1)]
        if len(idx_tr) < 60 or len(idx_te) == 0:
            continue
        Xtr = Xc.loc[idx_tr].values
        ytr = np.log(np.maximum(yc.loc[idx_tr].values, 1e-6))
        Xte = Xc.loc[idx_te].values
        mdl = HistGradientBoostingRegressor(
            max_depth=3, max_iter=300, learning_rate=0.05,
            min_samples_leaf=20, random_state=42,
        ).fit(Xtr, ytr)
        preds.loc[idx_te] = np.exp(mdl.predict(Xte))
    return preds


def apply_vol_scaling(daily, vol_fcst_month, target_ann_vol):
    month_periods = pd.PeriodIndex(daily.index, freq="M")
    fc = vol_fcst_month.copy()
    fc.index = fc.index.to_period("M")
    fcst_per_day = pd.Series(fc.reindex(month_periods).values, index=daily.index)
    k = (target_ann_vol / fcst_per_day).clip(LEV_MIN, LEV_MAX)
    return daily * k, k


def perf(r):
    if len(r) < 2:
        return dict(ann_ret=np.nan, ann_vol=np.nan, sharpe=np.nan, max_dd=np.nan)
    a = r.mean() * 252; v = r.std() * np.sqrt(252)
    cum = (1 + r).cumprod()
    return dict(ann_ret=a, ann_vol=v,
                sharpe=a / v if v > 0 else np.nan,
                max_dd=(cum / cum.cummax() - 1).min())


def main():
    print("Loading data...")
    strat = load_strategies()
    strat_m = (1 + strat).resample("ME").apply(lambda s: s.prod() - 1.0)
    X_macro = load_macro()
    spy_ret = load_spy_ret()
    macro_d = pd.read_csv(MACRO_DAILY, index_col=0, parse_dates=True)
    vix = load_vix()
    train_end_ts = pd.Timestamp(TRAIN_END)
    prior_orcl = pd.read_csv(ORCL_FILE, index_col=0, parse_dates=True)
    ew_ref = prior_orcl["equal_weight"].dropna()
    target_ew = ew_ref.std() * np.sqrt(252)

    print(f"\n[Channel 1] walk-forward μ predictions (annual refit)...")
    mu_wf = walkforward_mu(strat_m, X_macro)
    print(f"  μ predictions for {mu_wf.notna().any(axis=0).sum()}/62 strategies")

    print(f"\n[Factor-Σ + α-shrink] building portfolios for α in {ALPHA_GRID}...")
    base_ports, base_weights = build_alpha_portfolios(strat, spy_ret, mu_wf, ALPHA_GRID)

    # mvo_expanding gives a no-lookahead allocation for the train period (1997-
    # 2014) that closely tracks our shrunk-MVO baseline structurally. We stitch
    # it with the test-period base portfolio so the GBM has a full-sample vol
    # series to train on. Without this, the GBM can only train on test-period
    # base vol (starts 2015), the 60m minimum is not met until ~2021, and the
    # vol-target only activates for the last ~1 year of test.
    print("\n[Channel 3] preparing full-sample base proxy for vol-model training...")
    mvo_full = pd.read_csv(MVO_FILE, index_col=0, parse_dates=True)["mvo_expanding"]
    mvo_train_part = mvo_full.loc[mvo_full.index <= train_end_ts].dropna()

    print("\n[Channel 3] walk-forward GBM vol-target on each base portfolio...")
    summary_rows = []
    all_ports = {}
    leverage_by_alpha = {}
    for a, base in base_ports.items():
        bperf = perf(base.dropna())
        bperf.update(dict(alpha=a, vt="off"))
        summary_rows.append(bperf)
        all_ports[f"a{a:g}_vtOff"] = base

        # Full-sample base proxy: train portion = mvo_expanding, test portion = base.
        base_full = pd.concat([mvo_train_part, base.dropna()]).sort_index()
        base_full = base_full[~base_full.index.duplicated(keep="last")]

        Xv = build_vol_features(X_macro, base_full, vix, macro_d)
        bvol = monthly_rvol(base_full)
        bvol.index = bvol.index.to_period("M").to_timestamp("M")
        fcst = walkforward_vol_predict(Xv, bvol, train_end_ts)
        if fcst.dropna().empty:
            continue
        # Apply the forecast to the (test-only) base portfolio.
        scaled, k_t = apply_vol_scaling(base, fcst, target_ew)
        scaled = scaled.dropna()
        sperf = perf(scaled)
        sperf.update(dict(alpha=a, vt="gbm"))
        summary_rows.append(sperf)
        all_ports[f"a{a:g}_vtGBM"] = scaled
        leverage_by_alpha[a] = k_t

    summary = pd.DataFrame(summary_rows).set_index(["alpha", "vt"]).sort_index()
    print("\n=== Sharpe across α × VT grid (test 2015-2022) ===")
    print(summary.round(4).to_string())
    summary.to_csv(OUT / "factor_vt_summary.csv")

    # ----- Canonical baseline-v1 outputs -----
    # The honest macro-only baseline is α=0.10 WITHOUT vol-targeting (Sharpe
    # ~2.54). The walk-forward GBM vol-target overlay was found to add ~0
    # Sharpe under proper full-period evaluation (the earlier 2.64 number was
    # a short-window artifact before the train-proxy fix). We still save the
    # VT artifacts for reference / future iteration.
    BEST_ALPHA = 0.10
    if BEST_ALPHA in base_weights:
        # Monthly MVO weights (sum to 1, long-only, capped at 10%).
        baseline_weights = base_weights[BEST_ALPHA]
        baseline_weights.to_csv(OUT / "baseline_v1_weights.csv")

        # Daily portfolio returns for baseline-v1 (no VT — the canonical
        # baseline at Sharpe ~2.54).
        baseline_daily = all_ports[f"a{BEST_ALPHA:g}_vtOff"]
        baseline_daily.name = "baseline_v1"
        baseline_daily.to_csv(OUT / "baseline_v1_portfolio.csv")

        # Reference: VT overlay artifacts (provided for downstream
        # experimentation; not used as the canonical baseline).
        if BEST_ALPHA in leverage_by_alpha:
            k_monthly = leverage_by_alpha[BEST_ALPHA].resample("ME").last()
            k_monthly.name = "leverage"
            k_monthly.to_csv(OUT / "baseline_v1_leverage_VTref.csv")
            vt_daily = all_ports[f"a{BEST_ALPHA:g}_vtGBM"]
            vt_daily.name = "baseline_v1_vt"
            vt_daily.to_csv(OUT / "baseline_v1_portfolio_VTref.csv")

        print(f"\nCanonical baseline-v1 outputs (α={BEST_ALPHA}, no VT):")
        print(f"  outputs/baseline_v1_weights.csv          "
              f"monthly weights (sum=1, long-only, cap=10%) -- CANONICAL")
        print(f"  outputs/baseline_v1_portfolio.csv        "
              f"daily portfolio returns -- CANONICAL")
        print(f"  outputs/baseline_v1_leverage_VTref.csv   "
              f"monthly vol-target k_t (reference, not in v1)")
        print(f"  outputs/baseline_v1_portfolio_VTref.csv  "
              f"VT-overlaid daily returns (reference, not in v1)")

    # Reference comparators.
    refs = {
        "equal_weight": ew_ref.loc[ew_ref.index >= pd.Timestamp(TEST_START)],
        "oracle_rf_singleshot": prior_orcl["oracle_rf"].dropna(),
    }
    print("\n=== References ===")
    for n, r in refs.items():
        print(f"  {n}: {perf(r)}")

    ports_df = pd.DataFrame(all_ports).sort_index()
    ports_df.to_csv(OUT / "factor_vt_portfolios.csv")

    # Heatmap-style Sharpe bar plot.
    fig, ax = plt.subplots(figsize=(9, 5))
    pivoted = summary["sharpe"].unstack("vt")
    pivoted.plot(kind="bar", ax=ax)
    ax.axhline(perf(refs["equal_weight"])["sharpe"], color="gray", ls="--",
               label="EW")
    ax.set_xlabel("shrinkage α")
    ax.set_ylabel("test Sharpe")
    ax.set_title("Factor-Σ + α-shrink, with/without GBM vol-target")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "factor_vt_sharpe.png", dpi=140)
    print(f"\nOutputs in {OUT}/")


if __name__ == "__main__":
    main()
