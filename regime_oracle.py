"""
Lookahead-oracle portfolio baseline for cpo_data strategies (macro-channel).

Question we are answering
-------------------------
A PM at the start of month t does NOT know month-t's market state. They have to
forecast it. What if they did know it exactly? How much better could they do?

We answer this by:
  1) Training a model on the *training* history that maps the same-month macro
     state X_t to each strategy's monthly return r_i,t. This learns "how
     strategies respond to the market environment".
  2) At test time, feeding the model the REALIZED future X_t (lookahead by
     design, only on market data — never on strategy returns).
  3) Using the predicted mu_{i,t} as expected returns in a long-only MVO.

The gap between (this oracle) and (the actual PM realized) measures the value
of perfect market-state foresight, holding the conditioning function fixed.

Pipeline
--------
  - Load strategy daily returns; aggregate to monthly (compounded).
  - Download macro panel from Yahoo (SPY, GC=F, CL=F, ^TNX, sector SPDRs).
  - Build monthly macro features:
        spy_ret, spy_vol_real, spy_trend6m, spy_dd
        gold_ret, oil_ret, rate_chg, rate_lvl
        sec_disp, sec_lead_lag
  - Temporal train/test split (default: train <= 2014-12, test 2015-01..).
  - Per strategy, fit on TRAIN:
        (a) Linear regression of monthly return on macro features
        (b) Random Forest
    Report in-sample R^2 and out-of-sample R^2 (apples-to-apples on test).
  - At test time, predict mu_{i,t} from REALIZED test-period X_t.
  - Solve long-only MVO each month with that mu and trailing Sigma.
  - Compare to equal-weight portfolio over the same test window.

Outputs (./outputs/)
  - macro_features_monthly.csv
  - model_r2_per_strategy.csv      (in-sample and OOS R^2 for both models)
  - oracle_test_portfolio.csv       (daily returns of each oracle portfolio)
  - oracle_test_summary.csv         (ann ret/vol/sharpe per model + EW)
  - feature_importance_rf_mean.csv
  - oracle_cum_returns.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

DATA_FILE = HERE / "cpo_data_obf.xlsx"
MACRO_CACHE = OUT / "macro_raw_daily.csv"
MACRO_FEAT = OUT / "macro_features_monthly.csv"

# Train/test split (test starts at the first month with this prefix).
TRAIN_END = "2014-12-31"
TEST_START = "2015-01-01"

# Optimizer.
COV_LOOKBACK = 252
GAMMA = 50.0
WEIGHT_CAP = 0.10  # per-strategy cap (10%) to prevent corners
COV_RIDGE = 1e-8

RNG_SEED = 42

# Macro tickers.
SECTOR_TICKERS = ["XLK", "XLF", "XLE", "XLI", "XLY", "XLP", "XLV", "XLU", "XLB"]
MACRO_TICKERS = ["SPY", "GC=F", "CL=F", "^TNX"] + SECTOR_TICKERS


# ---------- data loading ----------
def load_strategies() -> pd.DataFrame:
    df = pd.read_excel(DATA_FILE)
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"], format="%Y-%b-%d")
    df = df.set_index("date").sort_index()
    df.columns = [c.strip() for c in df.columns]
    return df.astype(float)


def download_macro(start: str, end: str) -> pd.DataFrame:
    """Daily closes for the macro panel; cached."""
    if MACRO_CACHE.exists():
        return pd.read_csv(MACRO_CACHE, index_col=0, parse_dates=True)
    print(f"Downloading macro panel {start} -> {end}...")
    raw = yf.download(MACRO_TICKERS, start=start, end=end, auto_adjust=True,
                      progress=False, group_by="column")
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
    else:
        close = raw[["Close"]]
    close.index.name = "date"
    close.to_csv(MACRO_CACHE)
    return close


def build_macro_features(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate the daily macro panel to monthly features.

    Each feature is contemporaneous to the month (i.e. computed from data
    *within* the month). At test time, these are the "realized future"
    features that the oracle gets to see.
    """
    # Daily simple returns where defined.
    rets = daily.pct_change()

    # Resample helpers.
    def m_sum_logret(s: pd.Series) -> pd.Series:
        # geometric monthly return from daily simple returns
        return (1.0 + s).resample("ME").apply(lambda x: x.prod() - 1.0)

    feats = pd.DataFrame(index=rets.resample("ME").last().index)

    # SPY features.
    spy = rets["SPY"]
    feats["spy_ret"] = m_sum_logret(spy)
    feats["spy_vol"] = spy.resample("ME").std() * np.sqrt(252)
    # 6-month trailing return on month-end SPY level — uses past 6 months,
    # so this is mostly *backward-looking*; at test time it's still allowed
    # because the past 6 months ending in month t are known by month t.
    spy_level = daily["SPY"]
    feats["spy_trend6m"] = spy_level.resample("ME").last().pct_change(6)
    # Drawdown of SPY at month-end vs trailing 252d peak.
    roll_max = spy_level.rolling(252, min_periods=20).max()
    dd = spy_level / roll_max - 1.0
    feats["spy_dd"] = dd.resample("ME").last()

    # Gold, oil, rates.
    feats["gold_ret"] = m_sum_logret(rets["GC=F"])
    feats["oil_ret"] = m_sum_logret(rets["CL=F"])
    # ^TNX is the 10y yield index (in tens of %), use level and change.
    tnx_m = daily["^TNX"].resample("ME").last()
    feats["rate_lvl"] = tnx_m
    feats["rate_chg"] = tnx_m.diff()

    # Sector features.
    sec_m = pd.DataFrame({t: m_sum_logret(rets[t]) for t in SECTOR_TICKERS})
    feats["sec_disp"] = sec_m.std(axis=1)
    feats["sec_lead_lag"] = sec_m.max(axis=1) - sec_m.min(axis=1)

    return feats


# ---------- modeling ----------
def fit_predict_per_strategy(
    strat_m: pd.DataFrame, X: pd.DataFrame,
    train_mask: pd.Series, test_mask: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    For each strategy, train Linear and RandomForest on (X_train, r_train),
    then predict on the full sample (we'll use the test portion for the oracle
    portfolio, but we keep train predictions for diagnostic R^2).

    Returns:
      pred_lin       : DataFrame [months x strategies] of linear predictions
      pred_rf        : same for RF
      r2_table       : per-strategy in-sample/OOS R^2 for both models
      rf_importance  : per-strategy x feature importance (RF)
    """
    pred_lin = pd.DataFrame(index=X.index, columns=strat_m.columns, dtype=float)
    pred_rf = pd.DataFrame(index=X.index, columns=strat_m.columns, dtype=float)
    r2_rows = []
    rf_imp_rows = {}

    feat_cols = list(X.columns)

    for col in strat_m.columns:
        y = strat_m[col]
        # Skip the strategy's pre-inception zero stretch on TRAIN only
        # (we still allow zeros to remain in test if they exist).
        y_train_full = y[train_mask]
        # Drop NaN-aligned rows.
        train_idx = X.index[train_mask & X.notna().all(axis=1)]
        train_idx = train_idx.intersection(y_train_full.dropna().index)

        # Pre-inception: drop leading rows where y is identically 0 over a
        # long run (>3 months of consecutive zeros starting at the front).
        y_tr = y.loc[train_idx]
        nz = (y_tr != 0).cumsum() > 0
        train_idx = train_idx[nz.values]
        if len(train_idx) < 60:
            pred_lin[col] = np.nan
            pred_rf[col] = np.nan
            r2_rows.append((col, np.nan, np.nan, np.nan, np.nan, len(train_idx)))
            continue

        X_tr = X.loc[train_idx, feat_cols].values
        y_tr = y.loc[train_idx].values

        # Test rows: where all features are present.
        test_idx = X.index[test_mask & X.notna().all(axis=1)]

        lin = LinearRegression().fit(X_tr, y_tr)
        rf = RandomForestRegressor(
            n_estimators=400, max_depth=3, min_samples_leaf=20,
            max_features=0.5,
            random_state=RNG_SEED, n_jobs=-1,
        ).fit(X_tr, y_tr)

        # Predict on the union train+test rows where features exist.
        all_idx = X.index[X.notna().all(axis=1)]
        Xa = X.loc[all_idx, feat_cols].values
        pred_lin.loc[all_idx, col] = lin.predict(Xa)
        pred_rf.loc[all_idx, col] = rf.predict(Xa)

        # R^2 in-sample (train) and out-of-sample (test, where y exists).
        is_lin = r2_score(y_tr, lin.predict(X_tr))
        is_rf = r2_score(y_tr, rf.predict(X_tr))

        y_te = y.loc[test_idx].dropna()
        common_te = y_te.index.intersection(test_idx)
        if len(common_te) >= 6:
            oos_lin = r2_score(y.loc[common_te].values,
                               lin.predict(X.loc[common_te, feat_cols].values))
            oos_rf = r2_score(y.loc[common_te].values,
                              rf.predict(X.loc[common_te, feat_cols].values))
        else:
            oos_lin = np.nan
            oos_rf = np.nan
        r2_rows.append((col, is_lin, oos_lin, is_rf, oos_rf, len(train_idx)))
        rf_imp_rows[col] = pd.Series(rf.feature_importances_, index=feat_cols)

    r2_table = pd.DataFrame(
        r2_rows,
        columns=["strategy", "is_r2_lin", "oos_r2_lin", "is_r2_rf", "oos_r2_rf", "n_train"],
    ).set_index("strategy")
    rf_importance = pd.DataFrame(rf_imp_rows).T
    return pred_lin, pred_rf, r2_table, rf_importance


# ---------- optimization ----------
def long_only_capped_mv_weights(mu: np.ndarray, Sigma: np.ndarray,
                                gamma: float, cap: float) -> np.ndarray:
    n = len(mu)
    cap = max(cap, 1.0 / n)  # cap must allow feasibility
    # Warm start: clipped tangency on simplex.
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
    res = minimize(obj, x0, jac=grad, method="SLSQP",
                   bounds=bnd, constraints=cons,
                   options={"ftol": 1e-10, "maxiter": 300})
    w = res.x if res.success else x0
    w = np.clip(w, 0, cap)
    return w / w.sum()


def build_oracle_portfolio(
    strat_daily: pd.DataFrame, mu_monthly: pd.DataFrame,
    test_months: pd.DatetimeIndex,
) -> pd.Series:
    """
    Monthly rebalance on month-ends. For each test month with rebalance date t
    = month-end, use mu_monthly[t] (which was predicted using realized features
    of that same month — the oracle), trailing 252d Σ ending at t, long-only
    capped MVO. Hold weights through the next month.

    The rebalance happens at the START of the month using the prediction made
    with that month's realized macro — so the weights apply to the *same*
    month whose macro the oracle has read. This is the lookahead.
    """
    idx = strat_daily.index
    # Build a map: for each test month, the trading days within that month.
    months = pd.PeriodIndex(idx, freq="M")
    grp = pd.Series(idx, index=idx).groupby(months)

    port = []
    weights_log = []
    for period, days_ser in grp:
        if period.start_time < pd.Timestamp(TEST_START):
            continue
        days = pd.DatetimeIndex(days_ser.values)
        if len(days) == 0:
            continue
        month_end_ts = pd.Timestamp(period.end_time.date())
        # Look up the prediction for this month (mu_monthly is indexed by
        # month-end timestamps from resample('ME')).
        candidates = mu_monthly.index[(mu_monthly.index.year == period.year) &
                                      (mu_monthly.index.month == period.month)]
        if len(candidates) == 0:
            continue
        mu_row = mu_monthly.loc[candidates[0]].values

        # Trailing covariance ending strictly before the month starts.
        hist = strat_daily.loc[idx < days[0]].iloc[-COV_LOOKBACK:]
        if len(hist) < 30:
            continue
        # Active = has nonzero history AND has a finite mu prediction.
        active = ((hist.abs().sum(axis=0) > 0).values) & np.isfinite(mu_row)
        if active.sum() < 2:
            continue

        Sigma = np.cov(hist.values[:, active], rowvar=False) * len(days)
        Sigma = Sigma + COV_RIDGE * np.eye(Sigma.shape[0])

        mu_a = mu_row[active]
        w_a = long_only_capped_mv_weights(mu_a, Sigma, GAMMA, WEIGHT_CAP)
        w_full = np.zeros(strat_daily.shape[1])
        w_full[active] = w_a
        weights_log.append((days[0], w_full))

        daily_port = strat_daily.loc[days].values @ w_full
        port.append(pd.Series(daily_port, index=days))

    out = pd.concat(port).sort_index() if port else pd.Series(dtype=float)
    return out, weights_log


def perf(r: pd.Series) -> dict:
    if len(r) == 0:
        return {"ann_ret": np.nan, "ann_vol": np.nan, "sharpe": np.nan, "max_dd": np.nan}
    a_ret = r.mean() * 252
    a_vol = r.std() * np.sqrt(252)
    cum = (1 + r).cumprod()
    dd = (cum / cum.cummax() - 1).min()
    return {"ann_ret": a_ret, "ann_vol": a_vol,
            "sharpe": a_ret / a_vol if a_vol > 0 else np.nan, "max_dd": dd}


def main():
    print("Loading strategies...")
    strat = load_strategies()
    print(f"  daily: {strat.shape}; {strat.index.min().date()} -> {strat.index.max().date()}")

    start = str(strat.index.min().date())
    end = str((strat.index.max() + pd.Timedelta(days=1)).date())
    macro_d = download_macro(start, end)
    print(f"  macro daily: {macro_d.shape}; cols: {list(macro_d.columns)}")

    print("Building monthly macro features...")
    X_full = build_macro_features(macro_d)
    print(f"  features: {X_full.shape}; cols: {list(X_full.columns)}")
    X_full.to_csv(MACRO_FEAT)

    # Monthly strategy returns (compounded within month).
    strat_m = (1 + strat).resample("ME").apply(lambda s: s.prod() - 1.0)
    # Align indices.
    common = X_full.index.intersection(strat_m.index)
    X_full = X_full.loc[common]
    strat_m = strat_m.loc[common]

    train_mask = pd.Series(X_full.index <= pd.Timestamp(TRAIN_END), index=X_full.index)
    test_mask = pd.Series(X_full.index >= pd.Timestamp(TEST_START), index=X_full.index)
    print(f"  train months: {int(train_mask.sum())}   test months: {int(test_mask.sum())}")

    print("Fitting linear + RF per strategy...")
    pred_lin, pred_rf, r2_table, rf_imp = fit_predict_per_strategy(
        strat_m, X_full, train_mask, test_mask,
    )
    r2_table.to_csv(OUT / "model_r2_per_strategy.csv")
    rf_imp.mean(axis=0).sort_values(ascending=False).to_csv(
        OUT / "feature_importance_rf_mean.csv", header=["mean_importance"],
    )
    print("  per-strategy OOS R^2 summary:")
    print(r2_table[["oos_r2_lin", "oos_r2_rf"]].describe().loc[
        ["mean", "50%", "75%", "max"]
    ])

    print("\nBuilding test-period oracle portfolios...")
    test_months = X_full.index[test_mask]
    port_lin, w_lin = build_oracle_portfolio(strat, pred_lin, test_months)
    port_rf, w_rf = build_oracle_portfolio(strat, pred_rf, test_months)

    def _save_weights(w_log, fname):
        if not w_log:
            return
        df = pd.DataFrame(
            [w for _, w in w_log],
            index=[t for t, _ in w_log],
            columns=strat.columns,
        )
        df.to_csv(OUT / fname)

    _save_weights(w_lin, "oracle_linear_weights.csv")
    _save_weights(w_rf, "oracle_rf_weights.csv")

    # Equal-weight reference over the same dates.
    ew_idx = port_lin.index.union(port_rf.index)
    ew_daily = strat.loc[ew_idx].copy()
    active_ew = (ew_daily.abs().sum(axis=0) > 0).values
    ew_w = active_ew.astype(float) / active_ew.sum()
    ew_port = pd.Series(ew_daily.values @ ew_w, index=ew_daily.index)

    # Unconditional-mean baseline: mu_i = full-train mean monthly return per strategy.
    mu_unc = strat_m.loc[train_mask].mean()
    mu_unc_df = pd.DataFrame(
        np.tile(mu_unc.values, (X_full.index.size, 1)),
        index=X_full.index, columns=strat_m.columns,
    )
    port_unc, w_unc = build_oracle_portfolio(strat, mu_unc_df, test_months)
    _save_weights(w_unc, "oracle_uncond_weights.csv")

    ports = pd.DataFrame({
        "oracle_linear": port_lin,
        "oracle_rf": port_rf,
        "uncond_mean":  port_unc,
        "equal_weight": ew_port,
    })
    ports.to_csv(OUT / "oracle_test_portfolio.csv")

    summary = pd.DataFrame({name: perf(s.dropna()) for name, s in ports.items()}).T
    summary.to_csv(OUT / "oracle_test_summary.csv")
    print("\nTest-period performance:")
    print(summary.to_string(float_format=lambda x: f"{x:+.4f}"))

    fig, ax = plt.subplots(figsize=(10, 6))
    (1 + ports.fillna(0)).cumprod().plot(ax=ax)
    ax.set_title("Lookahead-oracle (macro channel) vs baselines — test period")
    ax.set_ylabel("Cumulative return")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "oracle_cum_returns.png", dpi=140)

    print(f"\nAll outputs in {OUT}/")


if __name__ == "__main__":
    main()
