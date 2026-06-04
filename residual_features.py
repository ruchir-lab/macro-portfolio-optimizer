"""
Residualized-feature μ model.

Motivation
----------
The strategy menu is market-neutral by construction (mean |β vs SPY| ≈ 0.04).
Features that are dominated by their market component (SPY return, sector
returns, gold/oil returns) cannot directly predict market-neutral targets;
the model has to learn to ignore the market-correlated part of every feature
before finding any orthogonal signal. With finite samples, this is fragile
and adding features often hurts more than it helps (cf. the FF6+TSMOM
v2 experiment).

Fix: residualize features against a factor basis BEFORE feeding them to the
ML model. Then the model only sees the orthogonal complement — exactly the
piece that has any chance of predicting market-neutral returns.

This script tests three configurations:
  - raw       Existing macro features, no residualization (control)
  - residSPY  Each feature residualized against SPY (single market factor)
  - residFF6  Each feature residualized against FF6 (Mkt-RF + SMB + HML +
              RMW + CMA + MOM)

For each, we run walk-forward annual refit of the RF μ-model, then the
factor-Σ + α=0.10 shrinkage pipeline, and report test-period Sharpe.

The FF data we already downloaded (outputs/ff_features_monthly.csv) is reused
HERE AS THE ORTHOGONALIZATION BASIS — a better use of those columns than the
v2 attempt that put them in the feature matrix directly.

Outputs
-------
  outputs/residual_features_summary.csv     Sharpe table
  outputs/residual_features_portfolios.csv  daily returns by variant
  outputs/residual_features_oos_r2.csv      per-strategy OOS R² for each variant
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

DATA_FILE = HERE / "cpo_data_obf.xlsx"
MACRO_FEAT = OUT / "macro_features_monthly.csv"
FF_FEAT = OUT / "ff_features_monthly.csv"
MACRO_DAILY = OUT / "macro_raw_daily.csv"
ORCL_FILE = OUT / "oracle_test_portfolio.csv"

TRAIN_END = "2014-12-31"
TEST_START = "2015-01-01"

K_FACTORS = 5
COV_LOOKBACK_DAYS = 252
GAMMA = 50.0
WEIGHT_CAP = 0.10
COV_RIDGE = 1e-8
SHRINK_ALPHA = 0.10           # used for the across-variants comparison
BASELINE_V2_ALPHA = 0.30      # optimal α for residSPY (sweep showed 0.20-0.30 plateau)
RNG_SEED = 42


# ---------- data ----------
def load_strategies():
    df = pd.read_excel(DATA_FILE)
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"], format="%Y-%b-%d")
    df = df.set_index("date").sort_index()
    df.columns = [c.strip() for c in df.columns]
    return df.astype(float)


def load_feature_panel():
    """
    Build the full feature panel for residualization. We deliberately EXCLUDE
    columns that are themselves basis factors (or near-duplicates), since
    residualizing them would give ~0.

    Excluded:
      - spy_ret      (= same as ff_mkt_rf for residualization purposes;
                      keeping causes near-collinearity with the FF basis)
      - tsmom_12m_spy (a 12m sum of SPY ret; the SPY-residual is the 12m sum
                      of residuals which is still mostly mkt-driven; excluding
                      to keep the feature set clean)
      - ff_rf         (risk-free rate; treat as offset, not a predictive feat)
    """
    macro = pd.read_csv(MACRO_FEAT, index_col=0, parse_dates=True)
    ff = pd.read_csv(FF_FEAT, index_col=0, parse_dates=True)
    X = macro.join(ff, how="inner")

    # Drop near-collinear-with-basis features.
    drop_cols = ["spy_ret", "tsmom_12m_spy", "ff_rf"]
    X = X.drop(columns=[c for c in drop_cols if c in X.columns])

    # The FF6 factors will be moved OUT of X into the basis below.
    return X[X.notna().all(axis=1)]


def split_features_and_basis(X: pd.DataFrame, basis: str):
    """
    Returns (X_features, F_basis).
      basis == "spy"  → basis = [ff_mkt_rf]
      basis == "ff6"  → basis = [ff_mkt_rf, ff_smb, ff_hml, ff_rmw, ff_cma, ff_mom]
      basis == "raw"  → no residualization (returns X with NaN basis)
    """
    ff_factor_cols = ["ff_mkt_rf", "ff_smb", "ff_hml", "ff_rmw", "ff_cma", "ff_mom"]
    if basis == "spy":
        F = X[["ff_mkt_rf"]].copy()
        Xfeat = X.drop(columns=ff_factor_cols)
    elif basis == "ff6":
        F = X[ff_factor_cols].copy()
        Xfeat = X.drop(columns=ff_factor_cols)
    elif basis == "raw":
        F = None
        Xfeat = X.drop(columns=ff_factor_cols)
        # For raw control, we also keep the FF factors as inputs since v2 used
        # them — comparing 'raw' to 'residSPY' / 'residFF6' is then comparing
        # the same feature *set* in different orthogonal forms. To make the
        # control comparable on feature count, add FF6 back to Xfeat:
        for col in ff_factor_cols:
            if col in X.columns:
                Xfeat[col] = X[col]
    else:
        raise ValueError(basis)
    return Xfeat, F


def residualize_walkforward(
    Xfeat: pd.DataFrame, F: pd.DataFrame, year_cutoffs: list[int],
) -> dict[int, pd.DataFrame]:
    """
    For each test year, fit OLS of each X_feat column on F using train period
    < year. Apply to all months (train + test). Return dict[year → residualized
    feature DataFrame for that year's predictions].
    """
    out = {}
    feat_cols = list(Xfeat.columns)
    for yr in year_cutoffs:
        cutoff = pd.Timestamp(f"{yr}-01-01")
        tr_mask = Xfeat.index < cutoff
        idx_tr = Xfeat.index[tr_mask]
        X_resid = Xfeat.copy()
        for col in feat_cols:
            y_tr = Xfeat.loc[idx_tr, col].dropna()
            F_tr = F.loc[y_tr.index]
            if len(y_tr) < 30:
                continue
            lr = LinearRegression().fit(F_tr.values, y_tr.values)
            # Apply to all months that have both feature and basis observed.
            apply_idx = Xfeat.index[Xfeat[col].notna() & F.notna().all(axis=1)]
            X_resid.loc[apply_idx, col] = (
                Xfeat.loc[apply_idx, col].values - lr.predict(F.loc[apply_idx].values)
            )
        out[yr] = X_resid
    return out


# ---------- walk-forward μ ----------
def walkforward_mu(strat_m: pd.DataFrame, X_by_year: dict | pd.DataFrame,
                   feat_cols_by_year: dict | list = None,
                   min_train_months: int = 60) -> pd.DataFrame:
    """
    Walk-forward annual refit. X can be either:
      - DataFrame (raw mode: same features all years), feat_cols_by_year = list
      - dict[year → DataFrame] (residualized mode: features change per year)
    """
    if isinstance(X_by_year, pd.DataFrame):
        X_one = X_by_year
        valid = X_one[X_one.notna().all(axis=1)]
        years = sorted(set(valid.index[valid.index >= pd.Timestamp(TEST_START)].year))
        getX = lambda yr: X_one
        feat_cols = list(feat_cols_by_year) if feat_cols_by_year else list(X_one.columns)
        get_feat = lambda yr: feat_cols
    else:
        years = sorted(X_by_year.keys())
        getX = lambda yr: X_by_year[yr]
        get_feat = lambda yr: list(X_by_year[yr].columns)

    pred = pd.DataFrame(index=getX(years[0]).index,
                        columns=strat_m.columns, dtype=float)
    for yr in years:
        X = getX(yr); feat = get_feat(yr)
        valid_X = X[X[feat].notna().all(axis=1)]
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
                max_features=0.5, random_state=RNG_SEED, n_jobs=-1,
            ).fit(X.loc[idx_tr[mask], feat].values, y.loc[mask].values)
            pred.loc[idx_te, col] = rf.predict(Xte)
    return pred


# ---------- shared optimizer pieces (factor Σ + shrinkage) ----------
def fit_factor_model(strat_daily, spy_ret, K):
    common = strat_daily.index.intersection(spy_ret.index)
    R = strat_daily.loc[common].values
    s = spy_ret.loc[common].values
    s_mean = s.mean()
    betas = np.array([
        ((R[:, i] - R[:, i].mean()) * (s - s_mean)).sum() / ((s - s_mean) ** 2).sum()
        for i in range(R.shape[1])
    ])
    resid = R - np.outer(s, betas) - (R.mean(axis=0) - betas * s_mean)
    eigvals, eigvecs = np.linalg.eigh(np.cov(resid, rowvar=False))
    idx_top = np.argsort(eigvals)[::-1][:K - 1]
    Q = eigvecs[:, idx_top]
    F_ret = np.column_stack([s, resid @ Q])
    Sigma_F = np.cov(F_ret, rowvar=False)
    B = np.column_stack([betas, Q])
    D = np.clip(np.var(R - F_ret @ B.T, axis=0, ddof=1), 1e-12, None)
    return B, Sigma_F, D


def factor_cov(B, Sigma_F, D):
    return B @ Sigma_F @ B.T + np.diag(D)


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
    return alpha * w_mvo + (1 - alpha) * w_ew


def build_portfolio(strat, spy_ret, mu_monthly, shrink_alpha,
                    return_weights: bool = False):
    idx = strat.index
    rebal = pd.DatetimeIndex(
        pd.Series(idx, index=idx).groupby(pd.PeriodIndex(idx, freq="M")).max().values
    )[:-1]
    n_all = strat.shape[1]
    pieces = []
    weights_log = []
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
        S = factor_cov(B, SF, D) * len(fwd) + COV_RIDGE * np.eye(active.sum())
        w_mvo_a = mvo_long_only(mu_full[active], S, GAMMA, WEIGHT_CAP)
        w_ew_a = np.full(active.sum(), 1.0 / active.sum())
        w_a = shrink_weights(w_mvo_a, w_ew_a, shrink_alpha)
        w_full = np.zeros(n_all)
        w_full[active] = w_a
        weights_log.append((t, w_full))
        pieces.append(pd.Series(strat.loc[fwd].values @ w_full, index=fwd))
    port = pd.concat(pieces).sort_index() if pieces else pd.Series(dtype=float)
    if return_weights:
        weights = pd.DataFrame(
            [w for _, w in weights_log],
            index=[t for t, _ in weights_log],
            columns=strat.columns,
        )
        return port, weights
    return port


def perf(r):
    if len(r) < 2:
        return dict(ann_ret=np.nan, ann_vol=np.nan, sharpe=np.nan, max_dd=np.nan)
    a = r.mean() * 252; v = r.std() * np.sqrt(252)
    cum = (1 + r).cumprod()
    return dict(ann_ret=a, ann_vol=v,
                sharpe=a / v if v > 0 else np.nan,
                max_dd=(cum / cum.cummax() - 1).min())


def aggregate_oos_r2(pred: pd.DataFrame, strat_m: pd.DataFrame) -> pd.Series:
    rows = []
    for col in pred.columns:
        common = pred[col].dropna().index.intersection(strat_m[col].dropna().index)
        common = common[common >= pd.Timestamp(TEST_START)]
        if len(common) < 12:
            continue
        rows.append((col, r2_score(strat_m.loc[common, col].values,
                                   pred.loc[common, col].values),
                     len(common)))
    return pd.DataFrame(rows, columns=["strategy", "oos_r2", "n"]).set_index("strategy")


def main():
    print("Loading data...")
    strat = load_strategies()
    strat_m = (1 + strat).resample("ME").apply(lambda s: s.prod() - 1.0)
    X_full = load_feature_panel()
    spy_ret = pd.read_csv(MACRO_DAILY, index_col=0, parse_dates=True)["SPY"].pct_change().dropna()
    ew_ref = pd.read_csv(ORCL_FILE, index_col=0, parse_dates=True)["equal_weight"].dropna()

    print(f"  Full panel: {X_full.shape}  cols: {list(X_full.columns)}")

    test_years = sorted(set(X_full.index[X_full.index >= pd.Timestamp(TEST_START)].year))

    portfolios = {}
    summaries = {}
    oos_r2_dict = {}

    # Control: 'rawSubset' uses the same 12 features as residSPY/residFF6 but
    # without residualization, to confirm the lift is from orthogonalization,
    # not just from dropping FF6 columns.
    basis_map = {"raw": "raw", "rawSubset": "spy", "residSPY": "spy", "residFF6": "ff6"}
    for variant in ["raw", "rawSubset", "residSPY", "residFF6"]:
        print(f"\n=== variant: {variant} ===")
        Xfeat, Fbasis = split_features_and_basis(X_full, basis_map[variant])
        if variant in ("raw", "rawSubset"):
            print(f"  features ({len(Xfeat.columns)}): {list(Xfeat.columns)}")
            mu_wf = walkforward_mu(strat_m, Xfeat)
        else:
            print(f"  features ({len(Xfeat.columns)}, residualized against {variant.replace('resid', '')}): "
                  f"{list(Xfeat.columns)}")
            print(f"  basis: {list(Fbasis.columns)}")
            X_by_year = residualize_walkforward(Xfeat, Fbasis, test_years)
            mu_wf = walkforward_mu(strat_m, X_by_year)

        # OOS R²
        r2 = aggregate_oos_r2(mu_wf, strat_m)
        oos_r2_dict[variant] = r2["oos_r2"]
        print(f"  OOS R² per strategy: mean={r2['oos_r2'].mean():+.4f}, "
              f"median={r2['oos_r2'].median():+.4f}, "
              f"max={r2['oos_r2'].max():+.4f}, "
              f"n>0={int((r2['oos_r2']>0).sum())}/{len(r2)}")

        # Portfolio at α=0.10
        port = build_portfolio(strat, spy_ret, mu_wf, SHRINK_ALPHA)
        portfolios[variant] = port
        s = perf(port.dropna())
        summaries[variant] = s
        print(f"  α=0.10 portfolio: Sharpe={s['sharpe']:.4f}  "
              f"ret={s['ann_ret']:.4f}  vol={s['ann_vol']:.4f}")

    print("\n=== Summary ===")
    summary_df = pd.DataFrame(summaries).T
    summary_df.to_csv(OUT / "residual_features_summary.csv")
    print(summary_df.round(4).to_string())

    print("\n=== Per-strategy OOS R² distribution ===")
    r2_df = pd.DataFrame(oos_r2_dict)
    r2_df.to_csv(OUT / "residual_features_oos_r2.csv")
    print(r2_df.describe().round(4).to_string())

    # References
    ew_test = ew_ref.loc[ew_ref.index >= pd.Timestamp(TEST_START)]
    print(f"\nEW (full universe) reference: Sharpe {perf(ew_test)['sharpe']:.4f}")
    print(f"baseline_v1 raw (this script, α=0.10): Sharpe {summaries['raw']['sharpe']:.4f}")

    ports_df = pd.DataFrame({f"residfeat_{k}_a010": v for k, v in portfolios.items()}).sort_index()
    ports_df.to_csv(OUT / "residual_features_portfolios.csv")

    # ----- Canonical baseline-v2: residSPY at α=0.30 -----
    print(f"\n=== Building baseline-v2 canonical output (residSPY at α={BASELINE_V2_ALPHA}) ===")
    Xfeat_v2, Fbasis_v2 = split_features_and_basis(X_full, "spy")
    X_by_year_v2 = residualize_walkforward(Xfeat_v2, Fbasis_v2, test_years)
    mu_wf_v2 = walkforward_mu(strat_m, X_by_year_v2)
    port_v2, weights_v2 = build_portfolio(
        strat, spy_ret, mu_wf_v2, BASELINE_V2_ALPHA, return_weights=True,
    )
    port_v2.name = "baseline_v2"
    perf_v2 = perf(port_v2.dropna())
    print(f"  baseline_v2: Sharpe={perf_v2['sharpe']:.4f}  "
          f"ret={perf_v2['ann_ret']:.4f}  vol={perf_v2['ann_vol']:.4f}  "
          f"max_dd={perf_v2['max_dd']:.4f}")
    weights_v2.to_csv(OUT / "baseline_v2_weights.csv")
    port_v2.to_csv(OUT / "baseline_v2_portfolio.csv")
    mu_wf_v2.to_csv(OUT / "baseline_v2_mu_predictions.csv")
    print(f"\nCanonical baseline-v2 outputs:")
    print(f"  outputs/baseline_v2_weights.csv          monthly weights, sum=1, "
          f"long-only, cap=10%  (CANONICAL)")
    print(f"  outputs/baseline_v2_portfolio.csv        daily portfolio returns "
          f"(CANONICAL)")
    print(f"  outputs/baseline_v2_mu_predictions.csv   walk-forward μ "
          f"predictions per strategy")

    # Plot per-strategy OOS R² comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    for v in ["raw", "rawSubset", "residSPY", "residFF6"]:
        ax.hist(r2_df[v].dropna(), bins=30, alpha=0.5, label=v)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("OOS R² per strategy")
    ax.set_ylabel("count")
    ax.set_title("Per-strategy OOS R² distribution: raw vs residualized features")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "residual_features_oos_r2_hist.png", dpi=140)

    print(f"\nOutputs in {OUT}/")


if __name__ == "__main__":
    main()
