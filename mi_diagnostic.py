"""
Mutual information diagnostic: how much of each strategy's monthly return is
*in principle* learnable from contemporaneous macro features?

We estimate I(X_macro_t ; r_i,t) per strategy using KSG (Kraskov) MI estimator
(via sklearn.feature_selection.mutual_info_regression).

To make MI comparable to R^2 we convert:
    Gaussian-equivalent R^2 = 1 - exp(-2 * MI)
This is exact when (X, r) is jointly Gaussian, and serves as a useful proxy
when it isn't (under Gaussianity MI is the only mutual information curve;
under non-Gaussianity the bound is tighter so the conversion *underestimates*
extractable R^2 — i.e. it is conservative).

We then compare against the actual OOS R^2 of our linear + RF models. Gap
= (MI-implied R^2) - (model OOS R^2) is signal we are leaving on the table.

We do this on the TRAINING period only to keep the MI estimate independent
of the test sample we evaluated models on.

Outputs:
  outputs/mi_per_strategy.csv
  outputs/mi_summary.png
"""

from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

DATA_FILE = HERE / "cpo_data_obf.xlsx"
MACRO_FEAT = OUT / "macro_features_monthly.csv"
MODEL_R2 = OUT / "model_r2_per_strategy.csv"
TRAIN_END = "2014-12-31"
N_BOOTSTRAP = 200  # for an SE estimate on MI

RNG = np.random.default_rng(42)


def load_strategies() -> pd.DataFrame:
    df = pd.read_excel(DATA_FILE)
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"], format="%Y-%b-%d")
    df = df.set_index("date").sort_index()
    df.columns = [c.strip() for c in df.columns]
    return df.astype(float)


def mi_to_r2(mi: float) -> float:
    """Gaussian-equivalent R^2 from MI (in nats)."""
    if not np.isfinite(mi):
        return np.nan
    return 1.0 - np.exp(-2.0 * max(mi, 0.0))


def main():
    print("Loading strategies + macro features...")
    strat = load_strategies()
    strat_m = (1 + strat).resample("ME").apply(lambda s: s.prod() - 1.0)
    X = pd.read_csv(MACRO_FEAT, index_col=0, parse_dates=True)

    # Train period only.
    train_idx = X.index[(X.index <= pd.Timestamp(TRAIN_END)) & X.notna().all(axis=1)]
    Xtr = X.loc[train_idx]
    print(f"  train months: {len(Xtr)}; features: {list(X.columns)}")

    # Model R^2 reference (already computed).
    r2_model = pd.read_csv(MODEL_R2, index_col=0) if MODEL_R2.exists() else None

    # Univariate MI per feature, plus joint MI estimate using all features.
    rows = []
    feat_cols = list(X.columns)
    for col in strat_m.columns:
        y = strat_m[col].reindex(Xtr.index)
        # Drop pre-inception leading zeros (sustained zeros that look like NaN).
        first_nz = (y != 0).cumsum().eq(0)
        idx_keep = Xtr.index[~first_nz.values]
        idx_keep = idx_keep.intersection(y.dropna().index)
        if len(idx_keep) < 60:
            continue
        Xs = Xtr.loc[idx_keep, feat_cols].values
        ys = y.loc[idx_keep].values

        # Joint MI of (full X) vs y, using KSG via sklearn.
        # mutual_info_regression returns per-feature MI(X_j, y). We approximate
        # joint MI by the SUM of per-feature MIs only as an upper-bound-style
        # proxy when features are independent; for redundancy-corrected joint
        # MI we fall back to a one-shot estimate using the multivariate input
        # via a workaround: include features one at a time and report the max
        # plus the sum. Pragmatic: report (a) sum-of-MIs, (b) max single MI,
        # (c) per-feature top-3 features.
        mi_per = mutual_info_regression(Xs, ys, n_neighbors=5, random_state=42)
        sum_mi = float(mi_per.sum())
        max_mi = float(mi_per.max())

        # Bootstrap on MI sum for a rough SE.
        n = len(ys)
        boot = np.empty(N_BOOTSTRAP)
        for b in range(N_BOOTSTRAP):
            idx_b = RNG.integers(0, n, size=n)
            boot[b] = mutual_info_regression(
                Xs[idx_b], ys[idx_b], n_neighbors=5, random_state=42 + b,
            ).sum()
        sum_se = float(boot.std())

        top3_idx = np.argsort(mi_per)[::-1][:3]
        top3 = ", ".join(f"{feat_cols[i]}={mi_per[i]:.3f}" for i in top3_idx)

        rows.append({
            "strategy": col,
            "n_obs": len(ys),
            "mi_sum_perfeat": sum_mi,
            "mi_sum_se_boot": sum_se,
            "mi_max_perfeat": max_mi,
            "implied_r2_gauss_sum": mi_to_r2(sum_mi),
            "implied_r2_gauss_max": mi_to_r2(max_mi),
            "top3_features": top3,
        })

    df = pd.DataFrame(rows).set_index("strategy")
    if r2_model is not None:
        df = df.join(r2_model[["is_r2_lin", "oos_r2_lin", "is_r2_rf", "oos_r2_rf"]])
        df["gap_vs_rf_oos"] = df["implied_r2_gauss_sum"] - df["oos_r2_rf"]

    df.to_csv(OUT / "mi_per_strategy.csv")

    print("\n=== MI per strategy summary ===")
    print(df[["mi_sum_perfeat", "mi_sum_se_boot", "implied_r2_gauss_sum",
              "oos_r2_rf", "gap_vs_rf_oos"]].describe(
        percentiles=[.25, .5, .75, .9, .95]
    ).round(4))

    print("\nTop 10 strategies by implied R^2 ceiling:")
    print(df.sort_values("implied_r2_gauss_sum", ascending=False)
          .head(10)[["mi_sum_perfeat", "implied_r2_gauss_sum", "oos_r2_rf",
                     "top3_features"]].round(4).to_string())

    # Plot: implied R^2 ceiling vs actual model OOS R^2 per strategy.
    fig, ax = plt.subplots(figsize=(10, 6))
    if "oos_r2_rf" in df.columns:
        ax.scatter(df["implied_r2_gauss_sum"], df["oos_r2_rf"],
                   s=30, alpha=0.7, label="strategies")
        lim = max(df["implied_r2_gauss_sum"].max(), 0.0)
        ax.plot([0, lim], [0, lim], "k--", lw=0.7, label="y=x (model = ceiling)")
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_xlabel("MI-implied R² ceiling (Gaussian-eq)")
        ax.set_ylabel("RF model OOS R²")
        ax.set_title("Signal ceiling vs realized model performance")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "mi_ceiling_vs_model_r2.png", dpi=140)

    print(f"\nOutputs in {OUT}/")


if __name__ == "__main__":
    main()
