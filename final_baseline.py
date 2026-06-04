"""
Final macro-lookahead baseline with walk-forward training.

Pipeline
--------
Channel 1 — μ from macro (walk-forward annual refit):
  For each test year Y, refit a RandomForestRegressor per strategy on all
  monthly data with date < Y (expanding window) OR on the trailing 120
  months (rolling window). Predict μ for each month in Y using realized
  macro features of that month.

Optimizer:
  Long-only MVO, sum(w)=1, w_i ≤ 10%, γ=50. Σ from trailing 252d daily
  strategy returns scaled to the next month. Monthly rebalance.

Channel 3 — vol-target overlay (walk-forward GBM, from vol_targeting_v2.py):
  Refit annually. Features: 10 macro + VIX level/change + SPY rvol 5d/21d/63d
  + base portfolio rvol lag-1m and lag-3m. Target log(monthly realized vol).
  Scale daily returns by k_t = σ_target / σ̂_t, clip [0.25, 3.0].
  σ_target = EW realized vol (3.58%/yr).

Outputs
-------
  outputs/oracle_walkforward_predictions_<mode>.csv  — μ predictions per strategy
  outputs/oracle_walkforward_portfolio.csv           — daily portfolio returns
  outputs/final_baseline_summary.csv                 — all variants
  outputs/final_baseline_cum_returns.png
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

DATA_FILE = HERE / "cpo_data_obf.xlsx"
MACRO_FEAT = OUT / "macro_features_monthly.csv"
MACRO_DAILY = OUT / "macro_raw_daily.csv"
VIX_CACHE = OUT / "vix_daily.csv"
ORCL_FILE = OUT / "oracle_test_portfolio.csv"
MVO_FILE = OUT / "nolookahead_mvo_portfolio.csv"

TRAIN_END = "2014-12-31"
TEST_START = "2015-01-01"

ROLLING_MONTHS = 120
MIN_TRAIN_MONTHS_PER_STRATEGY = 60

GAMMA = 50.0
WEIGHT_CAP = 0.10
COV_LOOKBACK = 252
COV_RIDGE = 1e-8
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
    return pd.read_csv(MACRO_FEAT, index_col=0, parse_dates=True)


def load_vix():
    return pd.read_csv(VIX_CACHE, index_col=0, parse_dates=True).iloc[:, 0]


def load_macro_daily():
    return pd.read_csv(MACRO_DAILY, index_col=0, parse_dates=True)


# ---------- Channel 1 walk-forward ----------
def walkforward_mu_predictions(
    strat_m: pd.DataFrame, X: pd.DataFrame, mode: str,
) -> tuple[pd.DataFrame, dict]:
    """
    For each test year Y >= 2015, fit RF per strategy on training data:
      - mode == "expanding": all months strictly before Y
      - mode == "rolling":   last ROLLING_MONTHS strictly before Y
    Predict for each month in Y using that year's RF.
    Strategies with too few training observations at year Y get NaN that year.
    """
    feat_cols = list(X.columns)
    pred = pd.DataFrame(index=X.index, columns=strat_m.columns, dtype=float)
    diag = {}
    valid_X = X[X.notna().all(axis=1)]
    test_years = sorted(set(valid_X.index[valid_X.index >= pd.Timestamp(TEST_START)].year))
    for yr in test_years:
        cutoff = pd.Timestamp(f"{yr}-01-01")
        train_idx_all = valid_X.index[valid_X.index < cutoff]
        if mode == "rolling":
            train_idx_all = train_idx_all[-ROLLING_MONTHS:]
        test_idx = valid_X.index[(valid_X.index >= cutoff) &
                                 (valid_X.index < pd.Timestamp(f"{yr + 1}-01-01"))]
        if len(test_idx) == 0:
            continue

        Xtr_all = X.loc[train_idx_all, feat_cols].values
        Xte = X.loc[test_idx, feat_cols].values

        ok_strategies = 0
        for col in strat_m.columns:
            y = strat_m[col].reindex(train_idx_all)
            mask = y.notna()
            # drop leading pre-inception zeros
            cum_nz = (y.fillna(0).ne(0)).cumsum()
            mask = mask & (cum_nz > 0)
            n_train = int(mask.sum())
            if n_train < MIN_TRAIN_MONTHS_PER_STRATEGY:
                continue
            ytr = y.loc[mask].values
            Xtr = X.loc[train_idx_all[mask], feat_cols].values
            rf = RandomForestRegressor(
                n_estimators=400, max_depth=3, min_samples_leaf=20,
                max_features=0.5, random_state=42, n_jobs=-1,
            ).fit(Xtr, ytr)
            pred.loc[test_idx, col] = rf.predict(Xte)
            ok_strategies += 1
        diag[yr] = {"n_train_months_avail": len(train_idx_all),
                    "strategies_fit": ok_strategies,
                    "n_test_months": len(test_idx)}
    return pred, diag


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


def build_oracle_portfolio(strat_daily: pd.DataFrame,
                           mu_monthly: pd.DataFrame) -> pd.Series:
    idx = strat_daily.index
    rebal = (pd.Series(idx, index=idx)
             .groupby(pd.PeriodIndex(idx, freq="M"))
             .max()
             .values)
    rebal = pd.DatetimeIndex(rebal)[:-1]

    n_all = strat_daily.shape[1]
    pieces = []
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
        mu_row = mu_monthly.loc[mu_match[0]].values
        hist = strat_daily.loc[idx <= t].iloc[-COV_LOOKBACK:]
        if len(hist) < 30:
            continue
        active = ((hist.abs().sum(axis=0) > 0).values) & np.isfinite(mu_row)
        if active.sum() < 2:
            continue
        S = np.cov(hist.values[:, active], rowvar=False) * len(fwd)
        S = S + COV_RIDGE * np.eye(S.shape[0])
        w_a = mvo_long_only(mu_row[active], S, GAMMA, WEIGHT_CAP)
        w_full = np.zeros(n_all)
        w_full[active] = w_a
        pieces.append(pd.Series(strat_daily.loc[fwd].values @ w_full, index=fwd))
    return pd.concat(pieces).sort_index() if pieces else pd.Series(dtype=float)


# ---------- Channel 3 (vol-target) walk-forward ----------
def monthly_realized_vol(daily: pd.Series) -> pd.Series:
    return daily.groupby(pd.Grouper(freq="ME")).std() * np.sqrt(252)


def build_vol_features(macro_X, base_daily, vix_daily, macro_daily):
    X = macro_X.copy()
    vix_m_end = vix_daily.resample("ME").last()
    X["vix_lvl"] = vix_m_end
    X["vix_chg"] = vix_m_end.diff()
    spy_d = macro_daily["SPY"].dropna()
    spy_ret = spy_d.pct_change()
    for w in (5, 21, 63):
        X[f"spy_rvol_{w}d"] = (spy_ret.rolling(w).std() * np.sqrt(252)).resample("ME").last()
    base_rvol_m = monthly_realized_vol(base_daily)
    base_rvol_m.index = base_rvol_m.index.to_period("M").to_timestamp("M")
    X["base_rvol_lag1"] = base_rvol_m.shift(1).reindex(X.index)
    X["base_rvol_lag3_avg"] = base_rvol_m.shift(1).rolling(3).mean().reindex(X.index)
    return X


def walkforward_vol_predict(X, y, train_end_ts):
    common = X.index.intersection(y.dropna().index)
    Xc, yc = X.loc[common], y.loc[common]
    preds = pd.Series(index=Xc.index, dtype=float)
    test_years = sorted(set(Xc.index[Xc.index > train_end_ts].year))
    for yr in test_years:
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


def perf(r: pd.Series) -> dict:
    if len(r) < 2:
        return dict(ann_ret=np.nan, ann_vol=np.nan, sharpe=np.nan, max_dd=np.nan)
    a = r.mean() * 252
    v = r.std() * np.sqrt(252)
    cum = (1 + r).cumprod()
    return dict(ann_ret=a, ann_vol=v,
                sharpe=a / v if v > 0 else np.nan,
                max_dd=(cum / cum.cummax() - 1).min())


# ---------- main ----------
def main():
    print("Loading data...")
    strat = load_strategies()
    strat_m = (1 + strat).resample("ME").apply(lambda s: s.prod() - 1.0)
    X_macro = load_macro()
    X_macro = X_macro[X_macro.notna().all(axis=1)]
    macro_d = load_macro_daily()
    vix = load_vix()

    common = X_macro.index.intersection(strat_m.index)
    X_macro = X_macro.loc[common]
    strat_m = strat_m.loc[common]

    train_end_ts = pd.Timestamp(TRAIN_END)

    # ----- Channel 1 walk-forward μ -----
    print("\n[Channel 1] Walk-forward RF μ (expanding window)...")
    pred_exp, diag_exp = walkforward_mu_predictions(strat_m, X_macro, mode="expanding")
    pred_exp.to_csv(OUT / "oracle_walkforward_predictions_expanding.csv")
    for yr, d in diag_exp.items():
        print(f"  Y={yr}: avail train months={d['n_train_months_avail']}, "
              f"strategies fit={d['strategies_fit']}, test months={d['n_test_months']}")

    print(f"\n[Channel 1] Walk-forward RF μ (rolling {ROLLING_MONTHS}m)...")
    pred_roll, diag_roll = walkforward_mu_predictions(strat_m, X_macro, mode="rolling")
    pred_roll.to_csv(OUT / "oracle_walkforward_predictions_rolling.csv")

    # OOS R² aggregate.
    def aggr_oos_r2(pred):
        rows = []
        for col in strat_m.columns:
            common_te = pred[col].dropna().index.intersection(strat_m[col].dropna().index)
            common_te = common_te[common_te >= pd.Timestamp(TEST_START)]
            if len(common_te) < 12:
                continue
            rows.append((col, r2_score(strat_m.loc[common_te, col].values,
                                       pred.loc[common_te, col].values),
                         len(common_te)))
        return pd.DataFrame(rows, columns=["strategy", "oos_r2", "n"]).set_index("strategy")

    r2_exp = aggr_oos_r2(pred_exp)
    r2_roll = aggr_oos_r2(pred_roll)
    print("\n  OOS R² (walk-forward expanding):")
    print(f"    mean={r2_exp['oos_r2'].mean():+.3f}  median={r2_exp['oos_r2'].median():+.3f}  "
          f"max={r2_exp['oos_r2'].max():+.3f}  "
          f"n>0={int((r2_exp['oos_r2']>0).sum())}/{len(r2_exp)}")
    print("  OOS R² (walk-forward rolling 120m):")
    print(f"    mean={r2_roll['oos_r2'].mean():+.3f}  median={r2_roll['oos_r2'].median():+.3f}  "
          f"max={r2_roll['oos_r2'].max():+.3f}  "
          f"n>0={int((r2_roll['oos_r2']>0).sum())}/{len(r2_roll)}")

    # ----- Build oracle portfolios -----
    print("\nBuilding oracle portfolios...")
    port_exp = build_oracle_portfolio(strat, pred_exp)
    port_roll = build_oracle_portfolio(strat, pred_roll)

    portfolios = {
        "oracle_wf_expanding": port_exp,
        "oracle_wf_rolling120m": port_roll,
    }

    # ----- Channel 3 walk-forward vol-target on each -----
    print("\n[Channel 3] Walk-forward GBM vol-target overlay...")
    Xv = build_vol_features(X_macro, port_exp, vix, macro_d)
    # Use port_exp realized vol as training target (full sample, but the GBM
    # uses walk-forward so train/test discipline is preserved by year).
    base_vol_m = monthly_realized_vol(port_exp)
    base_vol_m.index = base_vol_m.index.to_period("M").to_timestamp("M")
    fcst_exp = walkforward_vol_predict(Xv, base_vol_m, train_end_ts)

    Xv_roll = build_vol_features(X_macro, port_roll, vix, macro_d)
    base_vol_m_roll = monthly_realized_vol(port_roll)
    base_vol_m_roll.index = base_vol_m_roll.index.to_period("M").to_timestamp("M")
    fcst_roll = walkforward_vol_predict(Xv_roll, base_vol_m_roll, train_end_ts)

    # Target = EW realized vol (apples-to-apples comparison).
    ew = pd.read_csv(ORCL_FILE, index_col=0, parse_dates=True)["equal_weight"].dropna()
    target_ew = ew.std() * np.sqrt(252)
    print(f"  σ_target = EW realized vol = {target_ew:.4f}")

    vt_exp, _ = apply_vol_scaling(port_exp, fcst_exp, target_ew)
    vt_roll, _ = apply_vol_scaling(port_roll, fcst_roll, target_ew)
    portfolios["vt_oracle_wf_expanding_tgtEW"] = vt_exp
    portfolios["vt_oracle_wf_rolling_tgtEW"] = vt_roll

    # ----- Reference variants -----
    prior_orcl = pd.read_csv(ORCL_FILE, index_col=0, parse_dates=True)
    prior_mvo = pd.read_csv(MVO_FILE, index_col=0, parse_dates=True)
    portfolios["oracle_rf_single_shot"] = prior_orcl["oracle_rf"]
    portfolios["mvo_expanding"] = prior_mvo["mvo_expanding"]
    portfolios["equal_weight"] = ew

    # vt single-shot for reference
    try:
        v2 = pd.read_csv(OUT / "vol_targeted_v2_portfolio.csv",
                         index_col=0, parse_dates=True)
        if "vt_gbm_tgtEW" in v2.columns:
            portfolios["vt_gbm_oracle_rf_singleshot_tgtEW"] = v2["vt_gbm_tgtEW"]
    except FileNotFoundError:
        pass

    ports = pd.DataFrame(portfolios).sort_index()
    ports = ports.loc[ports.index >= pd.Timestamp(TEST_START)]
    ports.to_csv(OUT / "final_baseline_portfolios.csv")

    summary = pd.DataFrame({n: perf(s.dropna()) for n, s in ports.items()}).T
    summary = summary.sort_values("sharpe", ascending=False)
    summary.to_csv(OUT / "final_baseline_summary.csv")
    print("\n=== Final test-period performance, sorted by Sharpe ===")
    print(summary.round(4).to_string())

    # Plot
    fig, ax = plt.subplots(figsize=(12, 7))
    (1 + ports.fillna(0)).cumprod().plot(ax=ax)
    ax.set_title("Final macro-lookahead baseline (walk-forward Ch1 + Ch3) vs references")
    ax.set_ylabel("Cumulative return")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "final_baseline_cum_returns.png", dpi=140)
    print(f"\nOutputs in {OUT}/")


if __name__ == "__main__":
    main()
