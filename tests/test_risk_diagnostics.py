from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.risk_diagnostics import run_portfolio_risk_diagnostics


def test_portfolio_risk_diagnostics_summarize_oos_return_streams(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    table_dir = tmp_path / "outputs" / "tables"
    table_dir.mkdir(parents=True)
    months = pd.date_range("2016-01-31", periods=48, freq="ME")
    base = np.linspace(-1.0, 1.0, len(months))

    pd.DataFrame(
        {
            "month": months,
            "model": "lightgbm",
            "high_low": 0.006 + 0.012 * np.sin(base * np.pi),
            "turnover": 0.55,
            "cum_high_low": 0.0,
        }
    ).to_parquet(table_dir / "walk_forward_deciles.parquet", index=False)

    pd.DataFrame(
        {
            "month": months,
            "model": "lightgbm",
            "feature_group": "semantic_patent",
            "high_low": 0.008 + 0.010 * np.cos(base * np.pi),
            "turnover": 0.60,
            "cum_high_low": 0.0,
        }
    ).to_parquet(table_dir / "feature_ablation_deciles.parquet", index=False)

    manifest = run_portfolio_risk_diagnostics(str(tmp_path), cost_bps=10)
    summary = pd.read_parquet(table_dir / "portfolio_risk_summary.parquet")
    returns = pd.read_parquet(table_dir / "portfolio_risk_returns.parquet")

    assert manifest["status"] == "ok"
    assert manifest["summary_rows"] == 2
    assert {"net_sharpe", "net_sortino", "net_max_drawdown", "net_cvar_5"}.issubset(summary.columns)
    assert returns["net_return"].lt(returns["gross_return"]).all()
    assert summary["net_max_drawdown"].le(0).all()
    assert summary["n_periods"].min() == len(months)
