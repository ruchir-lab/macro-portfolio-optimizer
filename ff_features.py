"""
Download Fama-French 5 + Momentum factor daily returns from Ken French's data
library, plus compute TSMOM-style 12m cross-asset momentum features.

Outputs:
  outputs/ff_factors_daily.csv     daily FF5 + MOM + RF
  outputs/ff_features_monthly.csv  monthly FF5 + MOM + RF + TSMOM features
"""

from __future__ import annotations
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen, Request

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

FF5_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
MOM_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip"

UA = {"User-Agent": "Mozilla/5.0 (research script)"}


def fetch_csv_in_zip(url: str) -> str:
    req = Request(url, headers=UA)
    with urlopen(req, timeout=60) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        name = z.namelist()[0]
        return z.read(name).decode("latin-1")


def parse_ff_csv(text: str, factor_cols: list[str]) -> pd.DataFrame:
    """
    Ken French CSVs have copyright preamble + sometimes monthly tables at the
    end. We locate the daily section by the header row and parse until a row
    that's not a valid date or is empty.
    """
    lines = text.splitlines()
    # Find header line (contains the factor columns)
    header_idx = None
    for i, line in enumerate(lines):
        parts = [p.strip() for p in line.split(",")]
        if all(c in parts for c in factor_cols):
            header_idx = i
            break
    if header_idx is None:
        raise RuntimeError("Could not locate header row in Ken French CSV")

    rows = []
    for line in lines[header_idx + 1:]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        date_str = parts[0]
        if not (date_str.isdigit() and len(date_str) == 8):
            # End of daily section (monthly tables start with copyright text or
            # different date format)
            break
        try:
            dt = pd.to_datetime(date_str, format="%Y%m%d")
        except Exception:
            break
        vals = []
        for x in parts[1:1 + len(factor_cols)]:
            try:
                vals.append(float(x))
            except ValueError:
                vals.append(np.nan)
        if len(vals) == len(factor_cols):
            rows.append((dt, *vals))

    df = pd.DataFrame(rows, columns=["date"] + factor_cols).set_index("date")
    # Ken French daily factors are in PERCENT — convert to decimal.
    return df / 100.0


def load_or_download() -> pd.DataFrame:
    cache = OUT / "ff_factors_daily.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    print("Downloading FF5...")
    ff5_text = fetch_csv_in_zip(FF5_URL)
    ff5 = parse_ff_csv(ff5_text, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    print(f"  FF5: {len(ff5)} rows, {ff5.index.min().date()} -> {ff5.index.max().date()}")

    print("Downloading MOM...")
    mom_text = fetch_csv_in_zip(MOM_URL)
    # MOM csv column header is "Mom   " (with whitespace). After our strip,
    # it becomes "Mom".
    mom = parse_ff_csv(mom_text, ["Mom"])
    print(f"  MOM: {len(mom)} rows, {mom.index.min().date()} -> {mom.index.max().date()}")

    # Join on the common date range.
    out = ff5.join(mom, how="inner")
    out = out.sort_index().dropna(how="all")
    out.to_csv(cache)
    print(f"  joined: {len(out)} rows, {out.index.min().date()} -> {out.index.max().date()}")
    return out


def monthly_panel(ff_daily: pd.DataFrame, macro_daily: pd.DataFrame) -> pd.DataFrame:
    """Monthly aggregation of FF factors + TSMOM features."""
    # Cumulate daily factor returns to monthly (compound).
    def m_compound(s):
        return (1.0 + s).resample("ME").apply(lambda x: x.prod() - 1.0)

    ff_m = ff_daily.apply(m_compound)
    # Rename for clarity.
    ff_m = ff_m.rename(columns={
        "Mkt-RF": "ff_mkt_rf",
        "SMB": "ff_smb", "HML": "ff_hml", "RMW": "ff_rmw", "CMA": "ff_cma",
        "Mom": "ff_mom", "RF": "ff_rf",
    })

    # TSMOM-style 12m trailing returns on cross-asset proxies.
    # Use monthly compounded returns of SPY, GC=F (gold), CL=F (oil) from the
    # macro daily panel. Rates 12m change via ^TNX.
    md = macro_daily.copy()
    for col in ["SPY", "GC=F", "CL=F"]:
        if col in md.columns:
            r_m = m_compound(md[col].pct_change())
            ff_m[f"tsmom_12m_{col.lower().replace('=', '').replace('-', '_')}"] = (
                r_m.rolling(12).sum()
            )
    if "^TNX" in md.columns:
        tnx_m = md["^TNX"].resample("ME").last()
        ff_m["tsmom_12m_rate_chg"] = tnx_m.diff(12)

    return ff_m


def main():
    ff_daily = load_or_download()
    macro_daily = pd.read_csv(OUT / "macro_raw_daily.csv", index_col=0, parse_dates=True)
    monthly = monthly_panel(ff_daily, macro_daily)
    monthly = monthly.dropna(how="any")
    monthly.to_csv(OUT / "ff_features_monthly.csv")
    print(f"\nMonthly FF + TSMOM panel: {monthly.shape}, "
          f"{monthly.index.min().date()} -> {monthly.index.max().date()}")
    print(f"  features: {list(monthly.columns)}")
    print(f"  sample:")
    print(monthly.head(3).round(4).to_string())


if __name__ == "__main__":
    main()
