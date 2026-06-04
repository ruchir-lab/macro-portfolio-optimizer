"""
Analyze the existing oracle / no-lookahead MVO / EW outputs.

Loads:
  - outputs/oracle_test_portfolio.csv      (oracle_linear, oracle_rf, uncond_mean, equal_weight)
  - outputs/nolookahead_mvo_portfolio.csv  (mvo_trail_12m, mvo_trail_60m, mvo_expanding, equal_weight)
  - outputs/macro_features_monthly.csv
  - outputs/oracle_rf_weights.csv, oracle_uncond_weights.csv,
    mvo_expanding_weights.csv, mvo_trail_12m_weights.csv, mvo_trail_60m_weights.csv

Produces:
  - rolling_sharpe.png            (36m rolling Sharpe for all variants)
  - cum_diff_vs_ew.png            (cumulative excess vs EW)
  - hit_rates_vs_ew.csv           (% months each variant beats EW)
  - sharpe_diff_significance.csv  (t-stat of monthly return diff vs EW and vs mvo_expanding)
  - conditional_sharpe_by_regime.csv (Sharpe per portfolio in macro quintile buckets)
  - weight_concentration.csv      (HHI, max weight, # holdings per month per variant)
  - strategy_selection.csv        (mean weight per strategy across test period, by variant)
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

TEST_START = "2015-01-01"


def load_returns() -> pd.DataFrame:
    a = pd.read_csv(OUT / "oracle_test_portfolio.csv", index_col=0, parse_dates=True)
    b = pd.read_csv(OUT / "nolookahead_mvo_portfolio.csv", index_col=0, parse_dates=True)
    # Drop the duplicate equal_weight columns: keep oracle one (computed over test period proper).
    if "equal_weight" in a.columns and "equal_weight" in b.columns:
        b = b.drop(columns=["equal_weight"])
    df = a.join(b, how="outer")
    df = df.loc[df.index >= pd.Timestamp(TEST_START)]
    return df


def load_macro_monthly() -> pd.DataFrame:
    X = pd.read_csv(OUT / "macro_features_monthly.csv", index_col=0, parse_dates=True)
    return X.loc[X.index >= pd.Timestamp(TEST_START)]


def load_weights() -> dict[str, pd.DataFrame]:
    files = {
        "oracle_rf": "oracle_rf_weights.csv",
        "oracle_linear": "oracle_linear_weights.csv",
        "uncond_mean": "oracle_uncond_weights.csv",
        "mvo_expanding": "mvo_expanding_weights.csv",
        "mvo_trail_60m": "mvo_trail_60m_weights.csv",
        "mvo_trail_12m": "mvo_trail_12m_weights.csv",
    }
    out = {}
    for k, f in files.items():
        p = OUT / f
        if p.exists():
            out[k] = pd.read_csv(p, index_col=0, parse_dates=True)
    return out


def monthly_returns(daily: pd.DataFrame) -> pd.DataFrame:
    return (1 + daily.fillna(0)).resample("ME").apply(lambda x: x.prod() - 1.0) - 0


def rolling_sharpe(daily: pd.Series, window_days: int = 252 * 3) -> pd.Series:
    mu = daily.rolling(window_days).mean() * 252
    sd = daily.rolling(window_days).std() * np.sqrt(252)
    return mu / sd


def perf_stats(r: pd.Series) -> dict:
    if len(r) < 2:
        return dict(ann_ret=np.nan, ann_vol=np.nan, sharpe=np.nan)
    a = r.mean() * 252
    v = r.std() * np.sqrt(252)
    return dict(ann_ret=a, ann_vol=v, sharpe=a / v if v > 0 else np.nan)


def sharpe_diff_test(r1: pd.Series, r2: pd.Series) -> dict:
    """
    Paired t-test on the daily difference series. Reports:
      annual mean of diff, annual vol of diff,
      Sharpe of the diff series, t-stat, p-value (two-sided),
      and the implied 95% CI on annualized excess return.
    """
    common = r1.index.intersection(r2.index)
    d = (r1.loc[common] - r2.loc[common]).dropna()
    n = len(d)
    if n < 30:
        return {k: np.nan for k in
                ["n", "ann_excess", "ann_diff_vol", "diff_sharpe", "t_stat", "p_value"]}
    mean_d = d.mean()
    sd_d = d.std()
    t = mean_d / (sd_d / np.sqrt(n))
    from scipy.stats import t as t_dist
    p = 2 * (1 - t_dist.cdf(abs(t), df=n - 1))
    return dict(
        n=int(n),
        ann_excess=mean_d * 252,
        ann_diff_vol=sd_d * np.sqrt(252),
        diff_sharpe=(mean_d / sd_d) * np.sqrt(252) if sd_d > 0 else np.nan,
        t_stat=t,
        p_value=p,
    )


def weight_concentration(w: pd.DataFrame) -> pd.DataFrame:
    hhi = (w ** 2).sum(axis=1)
    max_w = w.max(axis=1)
    eff_n = 1.0 / hhi
    n_holdings = (w > 1e-6).sum(axis=1)
    return pd.DataFrame({"hhi": hhi, "max_w": max_w,
                         "eff_n_holdings": eff_n, "n_holdings": n_holdings})


def main():
    print("Loading returns + macro + weights...")
    r = load_returns()
    X = load_macro_monthly()
    W = load_weights()
    print(f"  return series: {list(r.columns)}; {len(r)} test days")
    print(f"  weight series available: {list(W.keys())}")

    # ----- 1. Headline stats -----
    print("\n=== Test-period performance ===")
    stats = pd.DataFrame({c: perf_stats(r[c].dropna()) for c in r.columns}).T
    print(stats.round(4).to_string())
    stats.to_csv(OUT / "analysis_test_summary.csv")

    # ----- 2. Pairwise Sharpe-diff significance vs EW and vs mvo_expanding -----
    print("\n=== Sharpe-diff vs baselines (daily paired t-test) ===")
    refs = ["equal_weight", "mvo_expanding"]
    sig_rows = []
    for ref in refs:
        for col in r.columns:
            if col == ref:
                continue
            d = sharpe_diff_test(r[col], r[ref])
            d.update({"portfolio": col, "vs": ref})
            sig_rows.append(d)
    sig_df = pd.DataFrame(sig_rows)
    sig_df = sig_df[["portfolio", "vs", "n", "ann_excess", "ann_diff_vol",
                     "diff_sharpe", "t_stat", "p_value"]]
    print(sig_df.round(4).to_string(index=False))
    sig_df.to_csv(OUT / "sharpe_diff_significance.csv", index=False)

    # ----- 3. Hit rate at monthly frequency (% months portfolio beats reference) -----
    rm = monthly_returns(r)
    print("\n=== Hit rate vs EW (monthly) ===")
    hit_rows = []
    for col in rm.columns:
        if col == "equal_weight":
            continue
        diff = (rm[col] - rm["equal_weight"]).dropna()
        hit_rows.append({"portfolio": col,
                         "hit_rate_vs_ew": (diff > 0).mean(),
                         "n_months": int(len(diff)),
                         "mean_excess_monthly": diff.mean(),
                         "median_excess_monthly": diff.median()})
    hit_df = pd.DataFrame(hit_rows)
    print(hit_df.round(4).to_string(index=False))
    hit_df.to_csv(OUT / "hit_rates_vs_ew.csv", index=False)

    # ----- 4. Conditional performance by macro regime -----
    print("\n=== Conditional monthly Sharpe by macro regime ===")
    regime_vars = ["spy_ret", "spy_vol", "spy_dd", "rate_chg", "sec_disp"]
    cond_rows = []
    rm_aligned = rm.copy()
    rm_aligned.index = rm_aligned.index.to_period("M").to_timestamp("M")
    X_aligned = X.copy()
    X_aligned.index = X_aligned.index.to_period("M").to_timestamp("M")
    common = rm_aligned.index.intersection(X_aligned.index)
    rm_a = rm_aligned.loc[common]
    X_a = X_aligned.loc[common]
    for var in regime_vars:
        try:
            buckets = pd.qcut(X_a[var], 5, labels=["q1", "q2", "q3", "q4", "q5"])
        except Exception:
            continue
        for col in rm_a.columns:
            for b in ["q1", "q2", "q3", "q4", "q5"]:
                sub = rm_a[col][buckets == b].dropna()
                if len(sub) < 3:
                    continue
                cond_rows.append({
                    "macro_var": var, "regime": b, "portfolio": col,
                    "n_months": len(sub),
                    "mean_ret": sub.mean(),
                    "vol": sub.std(),
                    "sharpe_m": (sub.mean() / sub.std()) if sub.std() > 0 else np.nan,
                })
    cond_df = pd.DataFrame(cond_rows)
    cond_df.to_csv(OUT / "conditional_sharpe_by_regime.csv", index=False)
    print("  (full table in conditional_sharpe_by_regime.csv)")

    # Pivot for quick read: oracle_rf - equal_weight monthly excess by regime.
    if not cond_df.empty:
        focus = (cond_df.set_index(["macro_var", "regime", "portfolio"])
                 ["mean_ret"].unstack("portfolio"))
        if "oracle_rf" in focus.columns and "equal_weight" in focus.columns:
            focus["oracle_rf_minus_ew"] = focus["oracle_rf"] - focus["equal_weight"]
            print("\n  oracle_rf monthly excess over EW by regime bucket:")
            print(focus[["oracle_rf_minus_ew"]]
                  .round(5).to_string())

    # ----- 5. Rolling Sharpe plot -----
    fig, ax = plt.subplots(figsize=(11, 6))
    for col in ["oracle_rf", "oracle_linear", "mvo_expanding", "mvo_trail_60m",
                "equal_weight"]:
        if col in r.columns:
            rolling_sharpe(r[col].dropna()).plot(ax=ax, label=col)
    ax.set_title("36m rolling Sharpe (test period)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("Annualized Sharpe")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "rolling_sharpe.png", dpi=140)

    # ----- 6. Cumulative excess vs EW -----
    fig, ax = plt.subplots(figsize=(11, 6))
    if "equal_weight" in r.columns:
        excess = r.subtract(r["equal_weight"], axis=0)
        for col in ["oracle_rf", "oracle_linear", "uncond_mean", "mvo_expanding",
                    "mvo_trail_60m", "mvo_trail_12m"]:
            if col in excess.columns:
                excess[col].cumsum().plot(ax=ax, label=col)
        ax.set_title("Cumulative excess daily return vs equal-weight")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylabel("Cumulative excess (sum of daily diffs)")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "cum_diff_vs_ew.png", dpi=140)

    # ----- 7. Weight concentration -----
    if W:
        print("\n=== Weight concentration (means across test rebalances) ===")
        conc_summary = {}
        all_conc = []
        for name, w in W.items():
            c = weight_concentration(w)
            c["portfolio"] = name
            all_conc.append(c)
            conc_summary[name] = {
                "mean_hhi": c["hhi"].mean(),
                "mean_max_w": c["max_w"].mean(),
                "mean_eff_n": c["eff_n_holdings"].mean(),
                "mean_n_holdings": c["n_holdings"].mean(),
            }
        cs = pd.DataFrame(conc_summary).T
        print(cs.round(4).to_string())
        cs.to_csv(OUT / "weight_concentration.csv")
        pd.concat(all_conc).to_csv(OUT / "weight_concentration_timeseries.csv")

        # Strategy selection: mean weight per strategy by variant.
        sel_rows = {}
        for name, w in W.items():
            sel_rows[name] = w.mean(axis=0)
        sel_df = pd.DataFrame(sel_rows)
        sel_df.to_csv(OUT / "strategy_selection.csv")

        # Top-10 by oracle_rf for visual.
        if "oracle_rf" in sel_df.columns:
            top10 = sel_df["oracle_rf"].sort_values(ascending=False).head(10)
            print("\n  Top-10 strategies by mean oracle_rf weight:")
            print(top10.round(4).to_string())

    print(f"\nAll analysis outputs in {OUT}/")


if __name__ == "__main__":
    main()
