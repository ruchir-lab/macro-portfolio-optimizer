"""
Channel 2: macro-conditioned covariance Σ.

At each test-period rebalance date t, the regime of month t is identified from
the REALIZED macro features of that month (lookahead, on market data only).
The optimizer uses the regime-specific Σ — estimated from training-period
daily strategy returns restricted to days in months labeled with that regime.

Two regime labelers:
  (1) 2x2 SPY_ret × SPY_vol median split (4 bins)
  (2) KMeans K=4 on standardized full macro feature vector

For each labeler, we run MVO with two μ sources to decompose the channels:
  - μ_noLA = trailing-12m mean (no lookahead, isolates Channel 2 = Σ-only)
  - μ_LA   = oracle_rf monthly forecast (Channel 1 + Channel 2 combined)

Outputs:
  outputs/regime_cov_portfolio.csv     daily returns by variant
  outputs/regime_cov_summary_test.csv  ann ret/vol/sharpe per variant
  outputs/regime_cov_labels.csv        per-month regime labels for both schemes
  outputs/regime_cov_cum_returns.png
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

DATA_FILE = HERE / "cpo_data_obf.xlsx"
MACRO_FEAT = OUT / "macro_features_monthly.csv"

TRAIN_END = "2014-12-31"
TEST_START = "2015-01-01"

GAMMA = 50.0
WEIGHT_CAP = 0.10
COV_RIDGE = 1e-8
COV_FALLBACK_LOOKBACK = 252   # fallback if regime Σ unavailable
MU_WINDOW_NOLA = 12           # trailing months for no-lookahead μ
MIN_DAYS_PER_REGIME = 60      # require this many train days to trust regime Σ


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


def load_oracle_rf_predictions():
    """
    We need the oracle_rf monthly mu predictions from regime_oracle.py. Since
    that pipeline did not persist mu, regenerate it here by re-running the same
    model. To keep this file self-contained, do a quick refit identical to
    regime_oracle.py's RF settings.
    """
    from sklearn.ensemble import RandomForestRegressor
    strat = load_strategies()
    strat_m = (1 + strat).resample("ME").apply(lambda s: s.prod() - 1.0)
    X = load_macro()
    train_mask = X.index <= pd.Timestamp(TRAIN_END)

    pred = pd.DataFrame(index=X.index, columns=strat_m.columns, dtype=float)
    feat = X.columns.tolist()
    for col in strat_m.columns:
        y = strat_m[col].reindex(X.index)
        idx_keep = X.index[train_mask & X.notna().all(axis=1) & y.notna()]
        # drop pre-inception leading zeros
        first_nz = (y.loc[idx_keep] != 0).cumsum().eq(0)
        idx_keep = idx_keep[~first_nz.values]
        if len(idx_keep) < 60:
            continue
        Xtr = X.loc[idx_keep, feat].values
        ytr = y.loc[idx_keep].values
        rf = RandomForestRegressor(
            n_estimators=400, max_depth=3, min_samples_leaf=20,
            max_features=0.5, random_state=42, n_jobs=-1,
        ).fit(Xtr, ytr)
        all_idx = X.index[X.notna().all(axis=1)]
        pred.loc[all_idx, col] = rf.predict(X.loc[all_idx, feat].values)
    return pred


# ---------- regime labelers ----------
def label_2x2(X_macro_train: pd.DataFrame, X_macro_all: pd.DataFrame) -> pd.Series:
    """Median split on spy_ret and spy_vol, computed on TRAIN."""
    ret_thr = X_macro_train["spy_ret"].median()
    vol_thr = X_macro_train["spy_vol"].median()
    ret_hi = (X_macro_all["spy_ret"] >= ret_thr).astype(int)
    vol_hi = (X_macro_all["spy_vol"] >= vol_thr).astype(int)
    lbl = ret_hi * 2 + vol_hi  # values in {0,1,2,3}
    name_map = {0: "down_calm", 1: "down_stormy", 2: "up_calm", 3: "up_stormy"}
    return lbl.map(name_map)


def label_kmeans(X_macro_train: pd.DataFrame, X_macro_all: pd.DataFrame,
                 k: int = 4) -> pd.Series:
    scaler = StandardScaler().fit(X_macro_train.values)
    km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(
        scaler.transform(X_macro_train.values)
    )
    labels = km.predict(scaler.transform(X_macro_all.values))
    return pd.Series([f"km{i}" for i in labels], index=X_macro_all.index)


# ---------- regime Σ ----------
def estimate_regime_cov(
    strat_daily: pd.DataFrame, labels_monthly: pd.Series,
    train_end: pd.Timestamp,
) -> tuple[dict, pd.DataFrame, dict]:
    """
    For each regime, gather all train-period daily strategy returns whose
    containing month-label is that regime, compute Σ. Return:
      cov_by_regime : {label: ndarray (n_strat, n_strat)}
      day_label     : per-day regime label (Series)
      count_by_regime : {label: number of train days}
    """
    # Build per-day label by mapping the strategy index to monthly labels.
    period = pd.PeriodIndex(strat_daily.index, freq="M")
    # labels_monthly index is month-end; we use its period to look up.
    labels_period = labels_monthly.copy()
    labels_period.index = labels_period.index.to_period("M")
    day_label = pd.Series(
        labels_period.reindex(period).values,
        index=strat_daily.index,
    )

    train_mask = strat_daily.index <= train_end
    cov_by_regime = {}
    count_by_regime = {}
    for lbl, sub_idx in day_label[train_mask].groupby(day_label[train_mask]):
        idx = sub_idx.index
        if len(idx) < MIN_DAYS_PER_REGIME:
            continue
        # Active strategies = any nonzero return in this regime's train days.
        sub = strat_daily.loc[idx]
        Sigma = np.cov(sub.values, rowvar=False)
        cov_by_regime[lbl] = Sigma
        count_by_regime[lbl] = len(idx)
    return cov_by_regime, day_label, count_by_regime


# ---------- optimizer ----------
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


# ---------- portfolio builder ----------
def build_portfolio(
    strat_daily: pd.DataFrame,
    mu_monthly: pd.DataFrame,
    cov_by_regime: dict,
    month_label: pd.Series,
    fwd_window_days: int = 21,
) -> tuple[pd.Series, pd.DataFrame, list]:
    """
    Monthly rebalance over TEST months. mu_monthly is indexed by month-end
    datetime; month_label is also indexed by month-end. The Σ used for month t
    is the regime-Σ for label(t). If label not available, fall back to trailing
    252d Σ.
    """
    idx = strat_daily.index
    rebal_dates = (
        pd.Series(idx, index=idx)
        .groupby(pd.PeriodIndex(idx, freq="M"))
        .max()
        .values
    )
    rebal_dates = pd.DatetimeIndex(rebal_dates)[:-1]

    n_all = strat_daily.shape[1]
    port_pieces, weights_log, regime_log = [], [], []
    fallback_used = 0
    for i, t in enumerate(rebal_dates):
        t_next = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else idx[-1]
        fwd_idx = idx[(idx > t) & (idx <= t_next)]
        if len(fwd_idx) == 0:
            continue
        if t < pd.Timestamp(TEST_START):
            continue

        # Look up month label by year/month match
        match = month_label.index[(month_label.index.year == t.year) &
                                  (month_label.index.month == t.month)]
        if len(match) == 0 or pd.isna(month_label.loc[match[0]]):
            continue
        lbl = month_label.loc[match[0]]

        # μ for that month-end
        mu_match = mu_monthly.index[(mu_monthly.index.year == t.year) &
                                    (mu_monthly.index.month == t.month)]
        if len(mu_match) == 0:
            continue
        mu_full = mu_monthly.loc[mu_match[0]].values

        # Σ from regime — if available; else fallback to trailing 252d
        hist = strat_daily.loc[idx <= t].iloc[-COV_FALLBACK_LOOKBACK:]
        if len(hist) < 30:
            continue
        if lbl in cov_by_regime:
            Sigma_daily = cov_by_regime[lbl]
        else:
            Sigma_daily = np.cov(hist.values, rowvar=False)
            fallback_used += 1

        Sigma = Sigma_daily * len(fwd_idx)
        Sigma = Sigma + COV_RIDGE * np.eye(Sigma.shape[0])

        # Active = nonzero history & finite μ
        active = ((hist.abs().sum(axis=0) > 0).values) & np.isfinite(mu_full)
        if active.sum() < 2:
            continue
        Sigma_a = Sigma[np.ix_(active, active)]
        mu_a = mu_full[active]

        w_a = mvo_long_only(mu_a, Sigma_a, GAMMA, WEIGHT_CAP)
        w_full = np.zeros(n_all)
        w_full[active] = w_a

        weights_log.append((t, w_full))
        regime_log.append((t, lbl))
        port_pieces.append(pd.Series(strat_daily.loc[fwd_idx].values @ w_full,
                                     index=fwd_idx))

    port = pd.concat(port_pieces).sort_index() if port_pieces else pd.Series(dtype=float)
    weights = pd.DataFrame(
        [w for _, w in weights_log],
        index=[t for t, _ in weights_log],
        columns=strat_daily.columns,
    )
    if fallback_used:
        print(f"    [info] used trailing-252d Σ fallback on {fallback_used} months")
    return port, weights, regime_log


def perf(r: pd.Series) -> dict:
    if len(r) < 2:
        return dict(ann_ret=np.nan, ann_vol=np.nan, sharpe=np.nan, max_dd=np.nan)
    a = r.mean() * 252
    v = r.std() * np.sqrt(252)
    cum = (1 + r).cumprod()
    return dict(
        ann_ret=a, ann_vol=v,
        sharpe=a / v if v > 0 else np.nan,
        max_dd=(cum / cum.cummax() - 1).min(),
    )


# ---------- main ----------
def main():
    print("Loading strategies + macro + RF predictions...")
    strat = load_strategies()
    strat_m = (1 + strat).resample("ME").apply(lambda s: s.prod() - 1.0)
    X = load_macro()
    pred_rf = load_oracle_rf_predictions()

    # Align on common monthly index where macro is fully observed.
    common = X.index.intersection(strat_m.index)
    X = X.loc[common]
    strat_m_c = strat_m.loc[common]
    X = X[X.notna().all(axis=1)]
    strat_m_c = strat_m_c.loc[X.index]
    train_end_ts = pd.Timestamp(TRAIN_END)

    # μ_noLA: trailing 12m mean per strategy (shift to avoid look-ahead).
    mu_nola_m = strat_m_c.rolling(MU_WINDOW_NOLA).mean().shift(1)
    # μ_LA: RF predictions (already produced on contemporaneous X_t).
    mu_la_m = pred_rf.reindex(X.index)

    # Regime labels: train, then test (using the labelers).
    X_train = X.loc[X.index <= train_end_ts]
    print(f"\nTraining labelers on {len(X_train)} months...")

    labels_2x2 = label_2x2(X_train, X)
    labels_kmeans = label_kmeans(X_train, X, k=4)

    label_df = pd.DataFrame({"2x2": labels_2x2, "kmeans4": labels_kmeans})
    label_df.to_csv(OUT / "regime_cov_labels.csv")
    print("Regime occupancy (full sample):")
    print("  2x2    :", labels_2x2.value_counts().to_dict())
    print("  kmeans :", labels_kmeans.value_counts().to_dict())

    # Estimate per-regime Σ on TRAIN.
    cov_2x2, day_lbl_2x2, cnt_2x2 = estimate_regime_cov(strat, labels_2x2, train_end_ts)
    cov_km, day_lbl_km, cnt_km = estimate_regime_cov(strat, labels_kmeans, train_end_ts)
    print("\nTrain days per regime (2x2):", cnt_2x2)
    print("Train days per regime (kmeans):", cnt_km)

    variants = {}
    print("\nBuilding portfolios...")
    for label_name, labels_m, cov_dict in [
        ("2x2", labels_2x2, cov_2x2),
        ("kmeans4", labels_kmeans, cov_km),
    ]:
        for mu_name, mu_df in [("muNoLA", mu_nola_m), ("muRF", mu_la_m)]:
            key = f"regCov_{label_name}_{mu_name}"
            print(f"  {key}...")
            port, w, regs = build_portfolio(strat, mu_df, cov_dict, labels_m)
            variants[key] = port
            w.to_csv(OUT / f"{key}_weights.csv")

    # Baselines for comparison: pull the existing oracle_rf + mvo_expanding +
    # equal_weight from prior runs.
    prior_orcl = pd.read_csv(OUT / "oracle_test_portfolio.csv", index_col=0,
                             parse_dates=True)
    prior_mvo = pd.read_csv(OUT / "nolookahead_mvo_portfolio.csv", index_col=0,
                            parse_dates=True)
    for c in ["oracle_rf", "uncond_mean", "equal_weight"]:
        if c in prior_orcl.columns:
            variants[c] = prior_orcl[c]
    for c in ["mvo_expanding", "mvo_trail_12m"]:
        if c in prior_mvo.columns:
            variants[c] = prior_mvo[c]

    ports = pd.DataFrame(variants).sort_index()
    ports = ports.loc[ports.index >= pd.Timestamp(TEST_START)]
    ports.to_csv(OUT / "regime_cov_portfolio.csv")

    summary = pd.DataFrame({n: perf(s.dropna()) for n, s in ports.items()}).T
    summary = summary.sort_values("sharpe", ascending=False)
    summary.to_csv(OUT / "regime_cov_summary_test.csv")
    print("\n=== Test-period performance, sorted by Sharpe ===")
    print(summary.round(4).to_string())

    # Plot.
    fig, ax = plt.subplots(figsize=(11, 6))
    keep = [c for c in summary.index]
    (1 + ports[keep].fillna(0)).cumprod().plot(ax=ax)
    ax.set_title("Channel 1 + Channel 2 variants vs baselines (test period)")
    ax.set_ylabel("Cumulative return")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "regime_cov_cum_returns.png", dpi=140)
    print(f"\nOutputs in {OUT}/")


if __name__ == "__main__":
    main()
