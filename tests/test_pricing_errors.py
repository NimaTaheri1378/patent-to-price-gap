from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.pricing_errors import run_pricing_error_diagnostics


def test_pricing_error_diagnostics_french_25_summary(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    raw = tmp_path / "data" / "raw" / "wrds" / "ff_portfolios25"
    processed.mkdir(parents=True)
    raw.mkdir(parents=True)

    months = pd.date_range("2014-01-31", periods=84, freq="ME")
    panel_rows = []
    portfolio_rows = []
    for t, month in enumerate(months):
        mktrf = 0.01 * np.sin(t / 4)
        smb = 0.006 * np.cos(t / 5)
        hml = 0.004 * np.sin(t / 6)
        rmw = 0.003 * np.cos(t / 7)
        cma = 0.002 * np.sin(t / 8)
        umd = 0.005 * np.cos(t / 9)
        rf = 0.001
        panel_rows.append({"month": month, "mktrf": mktrf, "smb": smb, "hml": hml, "rmw": rmw, "cma": cma, "umd": umd, "rf": rf})
        row = {"date": month, "year": month.year, "month": month.month}
        for i in range(1, 6):
            for j in range(1, 6):
                base = f"s{i}b{j}"
                alpha = (i - j) * 0.00005
                ret = rf + alpha + 0.9 * mktrf + 0.15 * (i - 3) * smb + 0.12 * (j - 3) * hml
                row[f"{base}_vwret"] = ret
                row[f"{base}_ewret"] = ret + 0.0001
                row[f"{base}_nfirms"] = 100 + i + j
                row[f"{base}_msize"] = 1000 + 10 * i + j
                row[f"{base}_level"] = 1.0
        portfolio_rows.append(row)
    pd.DataFrame(panel_rows).to_parquet(processed / "monthly_panel.parquet", index=False)
    pd.DataFrame(portfolio_rows).to_parquet(raw / "part.parquet", index=False)

    manifest = run_pricing_error_diagnostics(str(tmp_path), min_months=60)
    summary = pd.read_parquet(tmp_path / "outputs" / "tables" / "pricing_error_summary.parquet")
    alphas = pd.read_parquet(tmp_path / "outputs" / "tables" / "pricing_error_asset_alphas.parquet")

    assert manifest["status"] == "ok"
    assert not summary.empty
    assert not alphas.empty
    assert {"capm", "ff3", "ff5", "ff5_mom"}.issubset(set(summary["spec"]))
    assert summary["n_assets"].max() == 25
    ff3 = summary[(summary["weighting"].eq("value_weighted")) & (summary["spec"].eq("ff3"))].iloc[0]
    assert ff3["mean_abs_alpha_annualized"] < summary[summary["spec"].eq("capm")]["mean_abs_alpha_annualized"].max()
