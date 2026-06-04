"""
Diagnostic on regime covariance similarity and conditioning.

Outputs:
  outputs/cov_diagnostic_summary.txt
  outputs/cov_eigvals.png
  outputs/cov_regime_distance.csv
  outputs/cov_lw_shrinkage.csv         (LW shrinkage intensity per regime)
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.covariance import LedoitWolf

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

DATA_FILE = HERE / "cpo_data_obf.xlsx"
TRAIN_END = "2014-12-31"


def load_strategies():
    df = pd.read_excel(DATA_FILE)
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"], format="%Y-%b-%d")
    df = df.set_index("date").sort_index()
    df.columns = [c.strip() for c in df.columns]
    return df.astype(float)


def cov_to_corr(S):
    d = np.sqrt(np.diag(S))
    out = S / np.outer(d, d)
    # Numerical clipping
    return np.clip(out, -1, 1)


def frob_distance(A, B):
    return float(np.linalg.norm(A - B, ord="fro"))


def condition_number(S):
    eigs = np.linalg.eigvalsh(S)
    eigs = np.maximum(eigs, 1e-16)
    return float(eigs.max() / eigs.min())


def effective_rank(S):
    """Stable effective rank = (tr(S))^2 / tr(S^2). For PSD it's a soft rank."""
    tr = np.trace(S)
    tr2 = np.trace(S @ S)
    if tr2 < 1e-30:
        return np.nan
    return float((tr ** 2) / tr2)


def lw_shrink(X):
    """Return shrunk Σ and shrinkage intensity from sklearn LedoitWolf."""
    lw = LedoitWolf().fit(X)
    return lw.covariance_, float(lw.shrinkage_)


def main():
    strat = load_strategies()
    train_end_ts = pd.Timestamp(TRAIN_END)
    train_d = strat.loc[strat.index <= train_end_ts]

    # Load regime labels from prior run.
    label_path = OUT / "regime_cov_labels.csv"
    labels = pd.read_csv(label_path, index_col=0, parse_dates=True)
    # Per-day labels by mapping month -> label.
    period_d = pd.PeriodIndex(train_d.index, freq="M")
    label_2x2_period = labels["2x2"].copy()
    label_2x2_period.index = label_2x2_period.index.to_period("M")
    label_km_period = labels["kmeans4"].copy()
    label_km_period.index = label_km_period.index.to_period("M")
    day_2x2 = pd.Series(label_2x2_period.reindex(period_d).values, index=train_d.index)
    day_km = pd.Series(label_km_period.reindex(period_d).values, index=train_d.index)

    # Build per-regime raw and LW Σ for both labelers.
    results = []
    raw_corrs_by_scheme = {}
    raw_covs_by_scheme = {}
    lw_covs_by_scheme = {}
    shrink_records = []

    for scheme_name, day_label in [("2x2", day_2x2), ("kmeans4", day_km)]:
        raw_covs = {}
        raw_corrs = {}
        lw_covs = {}
        for lbl, grp in day_label.dropna().groupby(day_label.dropna()):
            X = train_d.loc[grp.index].values
            if X.shape[0] < 60:
                continue
            S_raw = np.cov(X, rowvar=False)
            S_lw, alpha = lw_shrink(X)
            raw_covs[lbl] = S_raw
            raw_corrs[lbl] = cov_to_corr(S_raw)
            lw_covs[lbl] = S_lw
            shrink_records.append({
                "scheme": scheme_name, "regime": lbl,
                "n_days": int(X.shape[0]),
                "shrinkage_intensity": alpha,
                "raw_condition_number": condition_number(S_raw),
                "lw_condition_number": condition_number(S_lw),
                "raw_effective_rank": effective_rank(S_raw),
                "lw_effective_rank": effective_rank(S_lw),
                "n_strategies_with_zero_vol": int((np.diag(S_raw) < 1e-12).sum()),
            })
            results.append({
                "scheme": scheme_name, "regime": lbl,
                "n_days": int(X.shape[0]),
            })

        # Also full-sample unconditional Σ for reference.
        X_full = train_d.values
        S_full_raw = np.cov(X_full, rowvar=False)
        S_full_lw, alpha_full = lw_shrink(X_full)
        raw_corrs["UNCOND"] = cov_to_corr(S_full_raw)
        raw_covs["UNCOND"] = S_full_raw
        lw_covs["UNCOND"] = S_full_lw
        shrink_records.append({
            "scheme": scheme_name, "regime": "UNCOND",
            "n_days": int(X_full.shape[0]),
            "shrinkage_intensity": alpha_full,
            "raw_condition_number": condition_number(S_full_raw),
            "lw_condition_number": condition_number(S_full_lw),
            "raw_effective_rank": effective_rank(S_full_raw),
            "lw_effective_rank": effective_rank(S_full_lw),
            "n_strategies_with_zero_vol": int((np.diag(S_full_raw) < 1e-12).sum()),
        })

        raw_corrs_by_scheme[scheme_name] = raw_corrs
        raw_covs_by_scheme[scheme_name] = raw_covs
        lw_covs_by_scheme[scheme_name] = lw_covs

    shrink_df = pd.DataFrame(shrink_records)
    shrink_df.to_csv(OUT / "cov_lw_shrinkage.csv", index=False)
    print("=== LW shrinkage / conditioning summary ===")
    print(shrink_df.round(4).to_string(index=False))

    # Pairwise Frobenius distances between correlation matrices per scheme.
    dist_rows = []
    for scheme, corrs in raw_corrs_by_scheme.items():
        labs = list(corrs.keys())
        for i, a in enumerate(labs):
            for b in labs[i + 1:]:
                d = frob_distance(corrs[a], corrs[b])
                dist_rows.append({"scheme": scheme, "A": a, "B": b,
                                  "frob_corr_dist": d})
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(OUT / "cov_regime_distance.csv", index=False)
    print("\n=== Frobenius distance between regime correlation matrices ===")
    print("(For reference: full random 62x62 correlation matrices differ by ~30-40 in Frob norm;\n"
          " identical matrices give 0; 1 unit ~ a few correlation points shifted across 62 strategies.)")
    print(dist_df.round(3).to_string(index=False))

    # Eigenvalue spectra plot (2x2 scheme).
    fig, ax = plt.subplots(figsize=(10, 6))
    for lbl, S in raw_covs_by_scheme["2x2"].items():
        eigs = np.linalg.eigvalsh(S)[::-1]
        ax.plot(np.arange(1, len(eigs) + 1), np.log10(np.maximum(eigs, 1e-16)),
                label=f"raw {lbl}", alpha=0.8)
    for lbl, S in lw_covs_by_scheme["2x2"].items():
        eigs = np.linalg.eigvalsh(S)[::-1]
        ax.plot(np.arange(1, len(eigs) + 1), np.log10(np.maximum(eigs, 1e-16)),
                "--", label=f"LW  {lbl}", alpha=0.6)
    ax.set_xlabel("eigenvalue rank")
    ax.set_ylabel("log10(eigenvalue)")
    ax.set_title("Σ eigenvalue spectra — raw vs Ledoit-Wolf, 2x2 regimes")
    ax.legend(fontsize=8, ncol=2, loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "cov_eigvals.png", dpi=140)

    # Save summary text.
    with open(OUT / "cov_diagnostic_summary.txt", "w") as f:
        f.write("LW shrinkage / conditioning:\n")
        f.write(shrink_df.round(4).to_string(index=False))
        f.write("\n\nPairwise Frobenius distance between regime correlation matrices:\n")
        f.write(dist_df.round(3).to_string(index=False))

    print(f"\nOutputs in {OUT}/")


if __name__ == "__main__":
    main()
