from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.cost_drag import run_cost_drag_diagnostics


def test_cost_drag_diagnostics_compare_one_way_and_two_way(tmp_path: Path) -> None:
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
            "high_low": 0.008 + 0.010 * np.sin(base * np.pi),
            "turnover": 0.50,
            "cum_high_low": 0.0,
        }
    ).to_parquet(table_dir / "walk_forward_deciles.parquet", index=False)
    pd.DataFrame(
        {
            "month": months,
            "model": "lightgbm",
            "feature_group": "semantic_patent",
            "high_low": 0.010 + 0.008 * np.cos(base * np.pi),
            "turnover": 0.65,
            "cum_high_low": 0.0,
        }
    ).to_parquet(table_dir / "feature_ablation_deciles.parquet", index=False)
    pd.DataFrame(
        {
            "month": months,
            "long_short": 0.006 + 0.004 * np.sin(base * np.pi),
        }
    ).to_parquet(table_dir / "portfolio_deciles.parquet", index=False)

    manifest = run_cost_drag_diagnostics(str(tmp_path), cost_bps=[10, 25])
    summary = pd.read_parquet(table_dir / "cost_drag_summary.parquet")
    returns = pd.read_parquet(table_dir / "cost_drag_returns.parquet")

    assert manifest["status"] == "ok"
    assert manifest["streams_without_observed_turnover"] == 1
    assert {"one_way", "two_way"} == set(summary["cost_model"])
    assert {10, 25} == set(summary["cost_bps"])
    assert not returns.empty
    key = "feature_ablation:lightgbm:semantic_patent"
    ten = summary[(summary["strategy"].eq(key)) & (summary["cost_bps"].eq(10))]
    one_way = ten[ten["cost_model"].eq("one_way")]["net_return_annualized"].iloc[0]
    two_way = ten[ten["cost_model"].eq("two_way")]["net_return_annualized"].iloc[0]
    assert one_way > two_way
    drag_10 = ten[ten["cost_model"].eq("two_way")]["cost_drag_annualized"].iloc[0]
    drag_25 = summary[(summary["strategy"].eq(key)) & (summary["cost_bps"].eq(25)) & (summary["cost_model"].eq("two_way"))]["cost_drag_annualized"].iloc[0]
    assert drag_25 > drag_10
    missing = summary[(summary["strategy"].eq("main_portfolio_decile")) & (summary["cost_bps"].eq(10)) & (summary["cost_model"].eq("two_way"))].iloc[0]
    assert missing["tradability_status"] == "missing_turnover"
    assert missing["turnover_observed_share"] == 0
    assert pd.isna(missing["net_return_annualized"])
