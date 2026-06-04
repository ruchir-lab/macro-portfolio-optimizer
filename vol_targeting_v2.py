"""
Vol-targeting v2: improved vol forecast model.

Improvements over vol_targeting.py
----------------------------------
  - Add VIX (level + monthly change).
  - Add SPY trailing realized vol at 5d / 21d / 63d.
  - Add trailing realized vol of the proxy base portfolio (1m, 3m).
  - Switch target to log(realized vol). Predict log-vol, exp back at inference.
  - Switch model to HistGradientBoostingRegressor (handles nonlinearity).
  - Walk-forward annual refit: fit at end of each year on all prior data,
    predict for the following year.

Variants:
  base_oracle_rf  no scaling (reference)
  equal_weight
  vt_gbm_tgtEW    GBM macro-vol forecast (this file)
  vt_macro_lin    previous linear macro-vol forecast
  vt_full_vol     ceiling (uses portfolio realized vol)
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

MACRO_FEAT = OUT / "macro_features_monthly.csv"
MACRO_DAILY = OUT / "macro_raw_daily.csv"
ORCL_FILE = OUT / "oracle_test_portfolio.csv"
MVO_FILE = OUT / "nolookahead_mvo_portfolio.csv"
VIX_CACHE = OUT / "vix_daily.csv"

TRAIN_END = "2014-12-31"
TEST_START = "2015-01-01"
LEV_MIN, LEV_MAX = 0.25, 3.0


def download_vix() -> pd.Series:
    if VIX_CACHE.exists():
        return pd.read_csv(VIX_CACHE, index_col=0, parse_dates=True).iloc[:, 0]
    print("Downloading ^VIX...")
    df = yf.download("^VIX", start="1996-01-01", end="2022-06-30",
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].dropna()
    s.name = "vix"
    s.to_csv(VIX_CACHE)
    return s


def load_oracle_full_sample_daily() -> pd.Series:
    """Same proxy construction as v1: mvo_expanding for train, oracle_rf for test."""
    orcl = pd.read_csv(ORCL_FILE, index_col=0, parse_dates=True)["oracle_rf"]
    mvo = pd.read_csv(MVO_FILE, index_col=0, parse_dates=True)["mvo_expanding"]
    train_part = mvo.loc[mvo.index <= pd.Timestamp(TRAIN_END)].dropna()
    test_part = orcl.dropna()
    return pd.concat([train_part, test_part]).sort_index()


def monthly_realized_vol(daily: pd.Series) -> pd.Series:
    g = daily.groupby(pd.Grouper(freq="ME"))
    return g.std() * np.sqrt(252)


def build_features(macro_X: pd.DataFrame, base_daily: pd.Series,
                   vix_daily: pd.Series, macro_daily: pd.DataFrame) -> pd.DataFrame:
    """Monthly feature panel for the vol model."""
    # Base features = existing 10 macro.
    X = macro_X.copy()

    # VIX features.
    vix_m_end = vix_daily.resample("ME").last()
    X["vix_lvl"] = vix_m_end
    X["vix_chg"] = vix_m_end.diff()

    # SPY trailing realized vols.
    spy_d = macro_daily["SPY"].dropna()
    spy_ret = spy_d.pct_change()
    for w in (5, 21, 63):
        X[f"spy_rvol_{w}d"] = (spy_ret.rolling(w).std() * np.sqrt(252)).resample("ME").last()

    # Trailing realized vol of the base proxy (autoregressive feature).
    base_rvol_m = monthly_realized_vol(base_daily)
    base_rvol_m.index = base_rvol_m.index.to_period("M").to_timestamp("M")
    # Use lag-1 (prior month) and lag-3 averages — NOT including the
    # contemporaneous month (which is the target).
    X = X.copy()
    X["base_rvol_lag1"] = base_rvol_m.shift(1).reindex(X.index)
    X["base_rvol_lag3_avg"] = base_rvol_m.shift(1).rolling(3).mean().reindex(X.index)

    return X


def walk_forward_predict(X: pd.DataFrame, y: pd.Series,
                         train_end_ts: pd.Timestamp) -> tuple[pd.Series, dict]:
    """
    Annual refit. For each calendar year Y in test (>= 2015):
      train on all months with end-date < Y-01-01
      predict for months in Y.
    """
    common = X.index.intersection(y.dropna().index)
    Xc, yc = X.loc[common], y.loc[common]

    preds = pd.Series(index=Xc.index, dtype=float, name="vol_pred")
    diag = {}

    # In-train (initial) period: skip — we don't apply VT in train anyway.
    test_years = sorted(set(Xc.index[Xc.index > train_end_ts].year))

    for yr in test_years:
        train_cut = pd.Timestamp(f"{yr}-01-01")
        idx_tr = Xc.index[Xc.index < train_cut]
        idx_te = Xc.index[(Xc.index >= train_cut) &
                          (Xc.index < pd.Timestamp(f"{yr + 1}-01-01"))]
        # Drop any rows with NaN in either X or y for training.
        idx_tr = idx_tr[Xc.loc[idx_tr].notna().all(axis=1) & yc.loc[idx_tr].notna()]
        if len(idx_tr) < 60:
            continue
        idx_te = idx_te[Xc.loc[idx_te].notna().all(axis=1)]
        if len(idx_te) == 0:
            continue

        Xtr = Xc.loc[idx_tr].values
        ytr = np.log(np.maximum(yc.loc[idx_tr].values, 1e-6))
        Xte = Xc.loc[idx_te].values

        mdl = HistGradientBoostingRegressor(
            max_depth=3, max_iter=300, learning_rate=0.05,
            min_samples_leaf=20, random_state=42,
        ).fit(Xtr, ytr)
        log_yhat = mdl.predict(Xte)
        preds.loc[idx_te] = np.exp(log_yhat)

        # Diagnostic: in-sample fit on the year's train.
        diag[yr] = {
            "n_train": len(idx_tr),
            "n_test": len(idx_te),
            "is_r2_log": r2_score(ytr, mdl.predict(Xtr)),
        }
    return preds, diag


def apply_vol_scaling(daily: pd.Series, vol_fcst_month: pd.Series,
                      target_ann_vol: float):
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


def main():
    print("Loading data...")
    X_macro = pd.read_csv(MACRO_FEAT, index_col=0, parse_dates=True)
    X_macro = X_macro[X_macro.notna().all(axis=1)]
    macro_d = pd.read_csv(MACRO_DAILY, index_col=0, parse_dates=True)
    vix = download_vix()
    base_daily = load_oracle_full_sample_daily()
    print(f"  base daily: {len(base_daily)}; VIX days: {len(vix)}")

    print("\nBuilding features...")
    X = build_features(X_macro, base_daily, vix, macro_d)
    base_vol_m = monthly_realized_vol(base_daily)
    base_vol_m.index = base_vol_m.index.to_period("M").to_timestamp("M")
    print(f"  features: {X.shape[1]} cols, {X.shape[0]} months; "
          f"{X.columns.tolist()}")

    print("\nWalk-forward refit (annual)...")
    preds_gbm, diag = walk_forward_predict(
        X, base_vol_m, train_end_ts=pd.Timestamp(TRAIN_END),
    )
    # Test-period OOS R^2 on raw scale.
    test_idx = preds_gbm.dropna().index
    common = test_idx.intersection(base_vol_m.dropna().index)
    y_te = base_vol_m.loc[common]
    yhat_te = preds_gbm.loc[common]
    r2_te = r2_score(y_te.values, yhat_te.values)
    r2_te_log = r2_score(np.log(y_te.values), np.log(yhat_te.values))
    print(f"  OOS R^2 (raw vol)  = {r2_te:.3f}")
    print(f"  OOS R^2 (log-vol)  = {r2_te_log:.3f}")
    print(f"  Per-year IS log-R^2: {[ (y, round(d['is_r2_log'],3)) for y,d in diag.items()]}")

    # Apply VT on oracle_rf test-period daily returns.
    orcl_test_df = pd.read_csv(ORCL_FILE, index_col=0, parse_dates=True)
    base = orcl_test_df["oracle_rf"].dropna()
    ew = orcl_test_df["equal_weight"].dropna()

    target_ew = ew.std() * np.sqrt(252)
    print(f"\nTarget vol = EW realized = {target_ew:.4f}")

    # Variants.
    scaled_gbm, k_gbm = apply_vol_scaling(base, preds_gbm, target_ew)
    # Macro-linear from v1 (re-build for comparison).
    from sklearn.linear_model import LinearRegression
    yidx = X_macro.index[(X_macro.index <= pd.Timestamp(TRAIN_END))
                         & X_macro.notna().all(axis=1)]
    yidx = yidx.intersection(base_vol_m.dropna().index)
    lr = LinearRegression().fit(X_macro.loc[yidx].values, base_vol_m.loc[yidx].values)
    macro_idx = X_macro.index[X_macro.notna().all(axis=1)]
    fcst_lin = pd.Series(lr.predict(X_macro.loc[macro_idx].values), index=macro_idx)
    scaled_lin, _ = apply_vol_scaling(base, fcst_lin, target_ew)
    # Full vol (ceiling).
    scaled_full, _ = apply_vol_scaling(base, base_vol_m, target_ew)

    results = {
        "base_oracle_rf": base,
        "equal_weight": ew,
        "vt_macro_lin_tgtEW": scaled_lin.dropna(),
        "vt_gbm_tgtEW": scaled_gbm.dropna(),
        "vt_full_vol_tgtEW": scaled_full.dropna(),
    }
    ports = pd.DataFrame(results).sort_index()
    ports = ports.loc[ports.index >= pd.Timestamp(TEST_START)]
    ports.to_csv(OUT / "vol_targeted_v2_portfolio.csv")
    summary = pd.DataFrame({n: perf(s.dropna()) for n, s in ports.items()}).T
    summary = summary.sort_values("sharpe", ascending=False)
    summary.to_csv(OUT / "vol_targeted_v2_summary.csv")
    print("\n=== Test-period performance, sorted by Sharpe ===")
    print(summary.round(4).to_string())

    # Leverage stats for GBM variant.
    lev_stats = {
        "k_mean": k_gbm.mean(),
        "k_median": k_gbm.median(),
        "k_min": k_gbm.min(),
        "k_max": k_gbm.max(),
        "k_pct_at_cap_hi": float((k_gbm >= LEV_MAX * 0.999).mean()),
        "k_pct_at_cap_lo": float((k_gbm <= LEV_MIN * 1.001).mean()),
    }
    print(f"\nGBM leverage stats: {lev_stats}")

    # Plot.
    fig, ax = plt.subplots(figsize=(11, 6))
    (1 + ports.fillna(0)).cumprod().plot(ax=ax)
    ax.set_title("Vol-targeting v2 (GBM walk-forward) on oracle_rf")
    ax.set_ylabel("Cumulative return")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(OUT / "vol_targeted_v2_cum_returns.png", dpi=140)

    # Diagnostic plot: forecast vs realized monthly vol.
    fig, ax = plt.subplots(figsize=(11, 5))
    plot_idx = preds_gbm.dropna().index.intersection(base_vol_m.dropna().index)
    ax.plot(plot_idx, base_vol_m.loc[plot_idx].values, label="realized", lw=1.5)
    ax.plot(plot_idx, preds_gbm.loc[plot_idx].values, label="GBM forecast", lw=1.5)
    ax.plot(plot_idx, fcst_lin.reindex(plot_idx).values,
            label="linear forecast", ls="--", alpha=0.6)
    ax.set_title("Monthly realized vol vs forecasts — test period")
    ax.set_ylabel("Annualized vol")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "vol_forecast_v2.png", dpi=140)

    print(f"\nOutputs in {OUT}/")


if __name__ == "__main__":
    main()
