"""
Channel 2 v2: side-by-side comparison of three Σ regularization methods,
each with and without macro-regime conditioning.

Σ methods
---------
  raw        Sample covariance (the previous, unregularized baseline)
  LW         Ledoit-Wolf shrinkage toward scaled identity (sklearn default)
  hybrid     Identity shrinkage (alpha=0.30) + correlation shrinkage toward
             unconditional R (beta=0.5). Diagonals from regime data.
  factor     4-factor model: Σ = F Λ F' + D, where F is top-4 eigenvectors of
             unconditional train covariance (shared across regimes), Λ is the
             regime-specific factor covariance (project regime returns onto F
             and take their cov), D is the unconditional idio variance diagonal.

For each method, build two variants:
  uncond  – use the method-applied Σ from the full train period, ignoring regime
  regime  – use the method-applied Σ from the macro-regime to which test month
            belongs (2x2 SPY-ret × SPY-vol labeler from regime_cov.py)

μ source for all variants: oracle_rf (Channel 1, so we can isolate Σ effect).

Outputs
-------
  outputs/regime_cov_v2_portfolio.csv
  outputs/regime_cov_v2_summary.csv
  outputs/regime_cov_v2_cum_returns.png
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestRegressor

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

DATA_FILE = HERE / "cpo_data_obf.xlsx"
MACRO_FEAT = OUT / "macro_features_monthly.csv"
REGIME_LABELS = OUT / "regime_cov_labels.csv"

TRAIN_END = "2014-12-31"
TEST_START = "2015-01-01"

GAMMA = 50.0
WEIGHT_CAP = 0.10
COV_RIDGE = 1e-8
ALPHA_IDENTITY = 0.30   # for "hybrid" method
BETA_CORR = 0.50        # correlation shrinkage weight on regime corr
N_FACTORS = 4
MIN_DAYS_ACTIVE_REGIME = 30  # strategy must have >=30 nonzero days in regime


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


def load_regime_labels():
    return pd.read_csv(REGIME_LABELS, index_col=0, parse_dates=True)


def fit_rf_predictions(strat_m: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Refit RF per strategy on train period (matching regime_oracle.py settings)."""
    train_mask = X.index <= pd.Timestamp(TRAIN_END)
    pred = pd.DataFrame(index=X.index, columns=strat_m.columns, dtype=float)
    feat = X.columns.tolist()
    for col in strat_m.columns:
        y = strat_m[col].reindex(X.index)
        idx_keep = X.index[train_mask & X.notna().all(axis=1) & y.notna()]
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


# ---------- Σ estimators ----------
def cov_raw(X: np.ndarray, mean_var: float) -> np.ndarray:
    return np.cov(X, rowvar=False) if X.shape[0] > 1 else mean_var * np.eye(X.shape[1])


def cov_lw(X: np.ndarray, mean_var: float) -> np.ndarray:
    if X.shape[0] < 2:
        return mean_var * np.eye(X.shape[1])
    try:
        S, _ = LedoitWolf().fit(X).covariance_, LedoitWolf().fit(X).shrinkage_
        return S
    except Exception:
        return np.cov(X, rowvar=False)


def cov_hybrid(X: np.ndarray, S_unc: np.ndarray, R_unc: np.ndarray,
               mean_var: float) -> np.ndarray:
    """
    Identity shrinkage (alpha) on covariance + correlation shrinkage (beta)
    toward unconditional correlation. Diagonals come from regime data (clipped).
    """
    if X.shape[0] < 2:
        return mean_var * np.eye(X.shape[1])
    S = np.cov(X, rowvar=False)
    d = np.sqrt(np.clip(np.diag(S), mean_var * 1e-3, None))
    D = np.diag(d)
    # Regime correlation, clipped numerically.
    with np.errstate(invalid="ignore", divide="ignore"):
        R = S / np.outer(d, d)
    R = np.where(np.isfinite(R), R, 0.0)
    np.fill_diagonal(R, 1.0)
    # Correlation shrinkage.
    R_shr = BETA_CORR * R + (1.0 - BETA_CORR) * R_unc
    np.fill_diagonal(R_shr, 1.0)
    S_corr_shrunk = D @ R_shr @ D
    # Identity shrinkage on covariance level.
    return (1 - ALPHA_IDENTITY) * S_corr_shrunk + ALPHA_IDENTITY * mean_var * np.eye(S.shape[0])


def factor_basis(X_train: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute top-k eigenvectors F (p x k) of the unconditional train covariance.
    Return F and the residual idio variances D (p,) from full train data.
    """
    S = np.cov(X_train, rowvar=False)
    # Eigendecomp
    eigvals, eigvecs = np.linalg.eigh(S)
    # Top-k by magnitude
    idx_top = np.argsort(eigvals)[::-1][:k]
    F = eigvecs[:, idx_top]
    # Idio variance per strategy: var of residual after removing factor projection.
    # r ~ F * f, so residual = r - F F' r (since F is orthonormal).
    proj = X_train @ F  # (n, k)
    recon = proj @ F.T  # (n, p)
    resid = X_train - recon
    d = np.var(resid, axis=0, ddof=1)
    d = np.clip(d, 1e-12, None)
    return F, d


def cov_factor(X: np.ndarray, F: np.ndarray, D_idio: np.ndarray,
               mean_var: float) -> np.ndarray:
    """4-factor model Σ = F Λ F' + diag(D_idio), Λ from regime factor returns."""
    if X.shape[0] < 2:
        return mean_var * np.eye(X.shape[1])
    f_ret = X @ F  # (n, k)
    if f_ret.shape[0] < 2:
        Lambda = np.eye(F.shape[1]) * mean_var
    else:
        Lambda = np.cov(f_ret, rowvar=False)
    return F @ Lambda @ F.T + np.diag(D_idio)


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
    strat_daily: pd.DataFrame, mu_monthly: pd.DataFrame,
    cov_table: dict, month_label: pd.Series,
):
    """
    cov_table: dict[label_or_'UNCOND' -> (cov_pxp, active_mask_p)].
    For each month-end in test period, look up regime label and use cov_table[label].
    """
    idx = strat_daily.index
    rebal_dates = (pd.Series(idx, index=idx)
                   .groupby(pd.PeriodIndex(idx, freq="M"))
                   .max()
                   .values)
    rebal_dates = pd.DatetimeIndex(rebal_dates)[:-1]

    n_all = strat_daily.shape[1]
    port_pieces = []
    weights_log = []

    for i, t in enumerate(rebal_dates):
        if t < pd.Timestamp(TEST_START):
            continue
        t_next = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else idx[-1]
        fwd_idx = idx[(idx > t) & (idx <= t_next)]
        if len(fwd_idx) == 0:
            continue

        # Regime label / μ lookup
        if month_label is not None:
            match = month_label.index[(month_label.index.year == t.year) &
                                      (month_label.index.month == t.month)]
            if len(match) == 0 or pd.isna(month_label.loc[match[0]]):
                continue
            lbl = month_label.loc[match[0]]
        else:
            lbl = "UNCOND"
        if lbl not in cov_table:
            lbl = "UNCOND"
        Sigma_daily, active_regime = cov_table[lbl]

        mu_match = mu_monthly.index[(mu_monthly.index.year == t.year) &
                                    (mu_monthly.index.month == t.month)]
        if len(mu_match) == 0:
            continue
        mu_full = mu_monthly.loc[mu_match[0]].values

        # Active = active_in_regime AND has finite μ AND has nonzero recent history
        hist = strat_daily.loc[idx <= t].iloc[-252:]
        if len(hist) < 30:
            continue
        active_recent = (hist.abs().sum(axis=0) > 0).values
        active = active_regime & active_recent & np.isfinite(mu_full)
        if active.sum() < 2:
            continue

        S = Sigma_daily[np.ix_(active, active)] * len(fwd_idx)
        S = S + COV_RIDGE * np.eye(S.shape[0])
        mu_a = mu_full[active]
        w_a = mvo_long_only(mu_a, S, GAMMA, WEIGHT_CAP)
        w_full = np.zeros(n_all)
        w_full[active] = w_a
        weights_log.append((t, w_full))
        port_pieces.append(pd.Series(strat_daily.loc[fwd_idx].values @ w_full,
                                     index=fwd_idx))

    port = pd.concat(port_pieces).sort_index() if port_pieces else pd.Series(dtype=float)
    weights = pd.DataFrame(
        [w for _, w in weights_log],
        index=[t for t, _ in weights_log],
        columns=strat_daily.columns,
    )
    return port, weights


def build_cov_table(strat_daily: pd.DataFrame, day_label: pd.Series,
                    train_end_ts: pd.Timestamp, method: str,
                    F=None, D_idio=None, R_unc=None, S_unc=None,
                    mean_var=None) -> dict:
    """
    For each label (plus 'UNCOND'), compute Σ on TRAIN data of that regime
    using the chosen method, and the active mask of strategies that have
    >= MIN_DAYS_ACTIVE_REGIME nonzero days in that regime.
    """
    out = {}
    train_d = strat_daily.loc[strat_daily.index <= train_end_ts]
    # UNCOND case
    X_full = train_d.values
    active_full = (np.abs(train_d).sum(axis=0) > 0).values
    out["UNCOND"] = (_apply_method(method, X_full, F=F, D_idio=D_idio,
                                   R_unc=R_unc, S_unc=S_unc, mean_var=mean_var),
                     active_full)

    if day_label is None:
        return out

    # Regime cases
    day_label_train = day_label.loc[day_label.index <= train_end_ts]
    for lbl, grp in day_label_train.dropna().groupby(day_label_train.dropna()):
        days = grp.index
        sub = train_d.loc[days]
        active = ((sub != 0).sum(axis=0) >= MIN_DAYS_ACTIVE_REGIME).values
        if active.sum() < 4:
            continue
        # Estimate Σ on the regime's data, using only active strategies' data.
        Xr = sub.values
        # Compute method's Σ on the FULL p but using regime data
        S = _apply_method(method, Xr, F=F, D_idio=D_idio, R_unc=R_unc,
                          S_unc=S_unc, mean_var=mean_var)
        # For inactive strategies, replace row/col with identity (won't be used
        # because active mask excludes them anyway).
        for i in np.where(~active)[0]:
            S[i, :] = 0
            S[:, i] = 0
            S[i, i] = mean_var
        out[lbl] = (S, active)
    return out


def _apply_method(method, X, *, F=None, D_idio=None, R_unc=None,
                  S_unc=None, mean_var=1e-6):
    if method == "raw":
        return cov_raw(X, mean_var)
    if method == "LW":
        return cov_lw(X, mean_var)
    if method == "hybrid":
        return cov_hybrid(X, S_unc, R_unc, mean_var)
    if method == "factor":
        return cov_factor(X, F, D_idio, mean_var)
    raise ValueError(method)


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
    labels = load_regime_labels()["2x2"]

    common = X.index.intersection(strat_m.index)
    X = X.loc[common]; strat_m = strat_m.loc[common]
    X = X[X.notna().all(axis=1)]; strat_m = strat_m.loc[X.index]

    print("Fitting RF predictions...")
    mu_rf = fit_rf_predictions(strat_m, X)
    train_end_ts = pd.Timestamp(TRAIN_END)

    # Per-day regime labels from monthly.
    period_d = pd.PeriodIndex(strat.index, freq="M")
    lbl_per = labels.copy()
    lbl_per.index = lbl_per.index.to_period("M")
    day_label = pd.Series(lbl_per.reindex(period_d).values, index=strat.index)

    # Unconditional train cov / corr / factor basis.
    train_d = strat.loc[strat.index <= train_end_ts]
    X_full = train_d.values
    S_unc = np.cov(X_full, rowvar=False)
    mean_var = float(np.mean(np.diag(S_unc)))
    d_unc = np.sqrt(np.clip(np.diag(S_unc), mean_var * 1e-3, None))
    R_unc = S_unc / np.outer(d_unc, d_unc)
    R_unc = np.where(np.isfinite(R_unc), R_unc, 0.0)
    np.fill_diagonal(R_unc, 1.0)
    F, D_idio = factor_basis(X_full, N_FACTORS)
    print(f"  unconditional mean_var={mean_var:.2e};  factor basis: F shape {F.shape}")

    # Build cov_tables for each method, regime and uncond.
    print("\nBuilding Σ tables for each method × {regime, uncond}...")
    cov_tables = {}
    for method in ["raw", "LW", "hybrid", "factor"]:
        cov_tables[(method, "regime")] = build_cov_table(
            strat, day_label, train_end_ts, method,
            F=F, D_idio=D_idio, R_unc=R_unc, S_unc=S_unc, mean_var=mean_var,
        )
        cov_tables[(method, "uncond")] = build_cov_table(
            strat, None, train_end_ts, method,
            F=F, D_idio=D_idio, R_unc=R_unc, S_unc=S_unc, mean_var=mean_var,
        )

    # Build portfolios.
    print("\nBuilding portfolios (μ = RF)...")
    variants = {}
    for (method, cond), table in cov_tables.items():
        key = f"{method}_{cond}"
        # For uncond, month_label can be None (force 'UNCOND' lookup).
        ml = labels if cond == "regime" else None
        port, w = build_portfolio(strat, mu_rf, table, ml)
        variants[key] = port
        w.to_csv(OUT / f"v2_{key}_weights.csv")

    # Baselines
    prior_orcl = pd.read_csv(OUT / "oracle_test_portfolio.csv", index_col=0,
                             parse_dates=True)
    prior_mvo = pd.read_csv(OUT / "nolookahead_mvo_portfolio.csv", index_col=0,
                            parse_dates=True)
    variants["oracle_rf"] = prior_orcl["oracle_rf"]
    variants["mvo_expanding"] = prior_mvo["mvo_expanding"]
    variants["equal_weight"] = prior_orcl["equal_weight"]

    ports = pd.DataFrame(variants).sort_index()
    ports = ports.loc[ports.index >= pd.Timestamp(TEST_START)]
    ports.to_csv(OUT / "regime_cov_v2_portfolio.csv")

    summary = pd.DataFrame({n: perf(s.dropna()) for n, s in ports.items()}).T
    summary = summary.sort_values("sharpe", ascending=False)
    summary.to_csv(OUT / "regime_cov_v2_summary.csv")
    print("\n=== Test-period performance, sorted by Sharpe ===")
    print(summary.round(4).to_string())

    # Plot
    fig, ax = plt.subplots(figsize=(12, 7))
    keep = list(summary.index)
    (1 + ports[keep].fillna(0)).cumprod().plot(ax=ax)
    ax.set_title("Σ method × {regime, uncond} (μ=RF) vs baselines")
    ax.set_ylabel("Cumulative return")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "regime_cov_v2_cum_returns.png", dpi=140)
    print(f"\nOutputs in {OUT}/")


if __name__ == "__main__":
    main()
