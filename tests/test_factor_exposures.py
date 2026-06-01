from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.factor_exposures import run_factor_exposure_diagnostics


def test_factor_exposure_diagnostics_decompose_net_returns(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    table_dir = tmp_path / "outputs" / "tables"
    processed.mkdir(parents=True)
    table_dir.mkdir(parents=True)

    months = pd.date_range("2015-01-31", periods=48, freq="ME")
    mktrf = np.linspace(-0.04, 0.05, len(months))
    smb = np.sin(np.linspace(0, 4, len(months))) * 0.02
    hml = np.cos(np.linspace(0, 3, len(months))) * 0.015
    factors = pd.DataFrame(
        {
            "month": months,
            "gvkey": "001000",
            "permno": "10000",
            "mktrf": mktrf,
            "smb": smb,
            "hml": hml,
            "rmw": 0.004,
            "cma": -0.002,
            "umd": 0.003,
            "excess_next_ret": 0.0,
        }
    )
    factors.to_parquet(processed / "monthly_panel_enriched.parquet", index=False)
    net = 0.004 + 0.6 * mktrf - 0.3 * smb + 0.1 * hml
    pd.DataFrame(
        {
            "month": months,
            "source": "walk_forward",
            "strategy": "walk_forward:lightgbm",
            "strategy_label": "Walk-forward LightGBM",
            "strategy_type": "monthly",
            "gross_return": net + 0.001,
            "net_return": net,
            "turnover": 0.5,
        }
    ).to_parquet(table_dir / "portfolio_risk_returns.parquet", index=False)

    manifest = run_factor_exposure_diagnostics(str(tmp_path), min_months=24)
    summary = pd.read_parquet(table_dir / "factor_exposure_summary.parquet")
    loadings = pd.read_parquet(table_dir / "factor_loadings.parquet")

    assert manifest["status"] == "ok"
    assert {"capm", "ff3", "ff5", "ff5_mom"}.issubset(set(summary["spec"]))
    ff3 = summary[(summary["return_type"].eq("net")) & (summary["spec"].eq("ff3"))].iloc[0]
    assert ff3["n_months"] == len(months)
    assert abs(ff3["pricing_error_annualized"]) < 1e-10
    assert loadings[(loadings["spec"].eq("ff3")) & (loadings["factor"].eq("mktrf"))]["beta"].iloc[0] > 0.5
