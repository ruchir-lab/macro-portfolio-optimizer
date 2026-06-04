"""
Channel 3: vol-targeting overlay on the oracle_rf portfolio.

Three vol-forecast variants:
  1. macro_lin   — regress monthly oracle portfolio realized vol on macro
                   features (TRAIN); at test, use realized X_macro,t for the
                   lookahead vol forecast. Pure macro-channel lookahead.
  2. spy_vol     — simple proxy: scale by inv(SPY_vol_t). Still macro lookahead.
  3. full_vol    — scale by inv(realized portfolio vol of month t).
                   This double-lookaheads on the portfolio output itself, so
                   it's strictly outside the "market-only" lookahead band; we
                   include it as a CEILING for how much vol-targeting could
                   possibly buy.

Target vol: equal-weight realized vol over the test window (apples-to-apples
Sharpe comparison) AND oracle_rf realized vol (preserve original risk).

Leverage cap: k_t in [0.25, 3.0] to prevent moonshots.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

MACRO_FEAT = OUT / "macro_features_monthly.csv"
ORCL_FILE = OUT / "oracle_test_portfolio.csv"
MVO_FILE = OUT / "nolookahead_mvo_portfolio.csv"

TRAIN_END = "2014-12-31"
TEST_START = "2015-01-01"

LEV_MIN, LEV_MAX = 0.25, 3.0


def load_macro_monthly() -> pd.DataFrame:
    X = pd.read_csv(MACRO_FEAT, index_col=0, parse_dates=True)
    return X[X.notna().all(axis=1)]


def load_oracle_full_sample_daily() -> pd.Series:
    """
    We need the oracle_rf daily returns over BOTH train and test periods to
    train the vol forecast. The existing oracle file covers only test.
    For training, rebuild a no-lookahead approximation: use the oracle_rf
    daily return series we have, fall back to mvo_expanding for the training
    portion.

    A cleaner approach: we re-fit and run the oracle_rf model end-to-end here
    for the FULL sample, predicting μ on the train period using a fitted RF
    and running the same MVO. But for the vol model we don't strictly need
    the "oracle's" train returns — we just need a portfolio return series
    structurally similar. We use mvo_expanding's train period and oracle_rf's
    test period.
    """
    orcl = pd.read_csv(ORCL_FILE, index_col=0, parse_dates=True)["oracle_rf"]
    mvo = pd.read_csv(MVO_FILE, index_col=0, parse_dates=True)["mvo_expanding"]
    train_part = mvo.loc[mvo.index <= pd.Timestamp(TRAIN_END)].dropna()
    test_part = orcl.dropna()
    return pd.concat([train_part, test_part]).sort_index()


def monthly_realized_vol(daily: pd.Series) -> pd.Series:
    """Realized vol per month (annualized)."""
    g = daily.groupby(pd.Grouper(freq="ME"))
    return g.std() * np.sqrt(252)


def fit_vol_macro_model(vol_m: pd.Series, X: pd.DataFrame) -> tuple[LinearRegression, list]:
    train_idx = X.index[(X.index <= pd.Timestamp(TRAIN_END)) & X.notna().all(axis=1)]
    y_idx = vol_m.dropna().index.intersection(train_idx)
    if len(y_idx) < 60:
        raise RuntimeError("not enough train months")
    feat = list(X.columns)
    Xtr = X.loc[y_idx, feat].values
    ytr = vol_m.loc[y_idx].values
    lr = LinearRegression().fit(Xtr, ytr)
    return lr, feat


def apply_vol_scaling(
    daily: pd.Series, scale_by_month: pd.Series, target_ann_vol: float,
    cap=(LEV_MIN, LEV_MAX),
) -> pd.Series:
    """
    daily: daily return series of the base portfolio
    scale_by_month: forecast monthly vol (annualized) per month-end index
    target_ann_vol: scaling target
    Returns scaled daily returns.
    """
    # Map each day to its month-end vol forecast.
    month_periods = pd.PeriodIndex(daily.index, freq="M")
    sb = scale_by_month.copy()
    sb.index = sb.index.to_period("M")
    fcst_per_day = pd.Series(sb.reindex(month_periods).values, index=daily.index)
    # Compute leverage k_t = target / forecast, clipped.
    k = target_ann_vol / fcst_per_day
    k = k.clip(*cap)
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
    X = load_macro_monthly()
    full = load_oracle_full_sample_daily()
    print(f"  full base daily: {len(full)} days "
          f"({full.index.min().date()} -> {full.index.max().date()})")

    # Monthly realized vol of base portfolio (full sample).
    base_vol_m = monthly_realized_vol(full)
    base_vol_m = base_vol_m.dropna()
    base_vol_m.index = base_vol_m.index + pd.offsets.MonthEnd(0)

    # Macro-vol model: train on TRAIN, predict all months (for test usage).
    print("\nFitting macro→vol model (linear)...")
    lr, feat = fit_vol_macro_model(base_vol_m, X)
    # In-sample R^2 on train.
    train_idx = X.index[(X.index <= pd.Timestamp(TRAIN_END)) & X.notna().all(axis=1)]
    y_idx = base_vol_m.dropna().index.intersection(train_idx)
    r2_tr = lr.score(X.loc[y_idx, feat].values, base_vol_m.loc[y_idx].values)
    # Predict on full sample for use in test.
    fcst_macro = pd.Series(
        lr.predict(X.loc[X.notna().all(axis=1), feat].values),
        index=X.loc[X.notna().all(axis=1)].index,
        name="fcst_macro",
    )
    # Out-of-sample R^2 in test.
    test_idx = X.index[(X.index >= pd.Timestamp(TEST_START)) & X.notna().all(axis=1)]
    y_te = base_vol_m.dropna().index.intersection(test_idx)
    r2_te = lr.score(X.loc[y_te, feat].values, base_vol_m.loc[y_te].values)
    print(f"  IS R^2 (train) = {r2_tr:.3f}   OOS R^2 (test) = {r2_te:.3f}")

    # SPY-vol proxy: scale forecast = a*SPY_vol_t + b, fit on TRAIN.
    spy_vol = X["spy_vol"]
    a, b = np.polyfit(spy_vol.loc[y_idx].values, base_vol_m.loc[y_idx].values, 1)
    fcst_spy = a * spy_vol + b
    fcst_spy.name = "fcst_spy"

    # Full-vol oracle: realized monthly vol (lookahead on portfolio itself).
    fcst_full = base_vol_m.copy()
    fcst_full.name = "fcst_full"

    # Targets.
    # EW realized test vol — from prior file.
    orcl_test = pd.read_csv(ORCL_FILE, index_col=0, parse_dates=True)
    test_ew = orcl_test["equal_weight"].dropna()
    target_ew = test_ew.std() * np.sqrt(252)
    test_orcl = orcl_test["oracle_rf"].dropna()
    target_orcl = test_orcl.std() * np.sqrt(252)
    print(f"\nTargets: EW vol = {target_ew:.4f}, oracle_rf vol = {target_orcl:.4f}")

    # Apply scaling. Base = oracle_rf test-period daily returns.
    base = test_orcl.copy()

    results = {"base_oracle_rf": base, "equal_weight": test_ew}
    leverage_log = {}
    for fcst, name in [(fcst_macro, "macro_lin"),
                       (fcst_spy, "spy_vol"),
                       (fcst_full, "full_vol")]:
        for target, tag in [(target_ew, "tgtEW"), (target_orcl, "tgtOrcl")]:
            scaled, k = apply_vol_scaling(base, fcst, target_ann_vol=target)
            key = f"vt_{name}_{tag}"
            results[key] = scaled.dropna()
            leverage_log[key] = k.dropna()

    ports = pd.DataFrame(results).sort_index()
    ports = ports.loc[ports.index >= pd.Timestamp(TEST_START)]
    ports.to_csv(OUT / "vol_targeted_portfolio.csv")
    summary = pd.DataFrame({n: perf(s.dropna()) for n, s in ports.items()}).T
    summary = summary.sort_values("sharpe", ascending=False)
    summary.to_csv(OUT / "vol_targeted_summary.csv")
    print("\n=== Test-period performance, sorted by Sharpe ===")
    print(summary.round(4).to_string())

    # Show leverage stats for each variant.
    print("\n=== Leverage stats (k_t) ===")
    lev_rows = []
    for k_name, kser in leverage_log.items():
        lev_rows.append({
            "variant": k_name,
            "k_mean": kser.mean(),
            "k_median": kser.median(),
            "k_min": kser.min(),
            "k_max": kser.max(),
            "k_pct_at_cap_hi": (kser >= LEV_MAX * 0.999).mean(),
            "k_pct_at_cap_lo": (kser <= LEV_MIN * 1.001).mean(),
        })
    lev_df = pd.DataFrame(lev_rows)
    print(lev_df.round(3).to_string(index=False))
    lev_df.to_csv(OUT / "vol_targeted_leverage_stats.csv", index=False)

    # Plot cumulative returns for tgtEW (apples-to-apples Sharpe comparison).
    fig, ax = plt.subplots(figsize=(11, 6))
    keep = [c for c in ports.columns if c.endswith("tgtEW") or c in
            ("base_oracle_rf", "equal_weight")]
    (1 + ports[keep].fillna(0)).cumprod().plot(ax=ax)
    ax.set_title("Vol-targeted oracle (target = EW vol) vs base oracle and EW")
    ax.set_ylabel("Cumulative return")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "vol_targeted_cum_returns.png", dpi=140)
    print(f"\nOutputs in {OUT}/")


if __name__ == "__main__":
    main()
