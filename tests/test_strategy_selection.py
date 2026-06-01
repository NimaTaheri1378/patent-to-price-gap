from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.strategy_selection import run_strategy_selection


def test_strategy_selection_uses_pre_holdout_winner_and_reports_holdout(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    predictions = tmp_path / "outputs" / "predictions"
    processed.mkdir(parents=True)
    predictions.mkdir(parents=True)

    months = pd.date_range("2020-01-31", periods=48, freq="ME")
    panel_rows = []
    pred_rows = []
    for month_index, month in enumerate(months):
        factor = 0.01 if month_index % 2 == 0 else -0.005
        for i in range(260):
            signal = (i - 130) / 130
            ret = signal * 0.02 + factor * 0.1
            common = {
                "gvkey": f"{i:06d}",
                "permno": str(10_000 + i),
                "month": month,
                "ret": ret,
                "rf": 0.0001,
                "mktrf": factor,
                "smb": 0.0,
                "hml": 0.0,
                "rmw": 0.0,
                "cma": 0.0,
                "umd": 0.0,
                "me": 100 + i,
                "price": 10 + i / 100,
                "mthvol": 50_000_000 + i * 5_000,
                "patent_stock_count": 1 if i > 80 else 0,
                "rd_to_assets": i / 260,
                "analyst_dispersion": i / 260,
                "analyst_coverage": 260 - i,
                "intangible_gap_proxy": i / 260,
            }
            panel_rows.append(common)
            for model, feature_group, multiplier in [
                ("lightgbm", "semantic_patent", 1.0),
                ("lightgbm", "controls_only", 0.2),
            ]:
                pred_rows.append(
                    {
                        "gvkey": common["gvkey"],
                        "permno": common["permno"],
                        "month": month,
                        "excess_next_ret": ret,
                        "model": model,
                        "feature_group": feature_group,
                        "model_group": f"{model}:{feature_group}",
                        "target_year": month.year,
                        "prediction": signal * multiplier,
                    }
                )
    panel = pd.DataFrame(panel_rows).sort_values(["permno", "month"])
    panel["next_ret"] = panel.groupby("permno")["ret"].shift(-1)
    panel["excess_next_ret"] = panel["next_ret"] - panel["rf"]
    panel.to_parquet(processed / "monthly_panel_enriched.parquet", index=False)
    pd.DataFrame(pred_rows).to_parquet(predictions / "feature_ablation_predictions.parquet", index=False)

    manifest = run_strategy_selection(
        str(tmp_path),
        holdout_start="2022-01-31",
        cost_bps=1,
        quantiles="5",
        min_month_obs=120,
        min_selection_months=18,
        beta_window=12,
        beta_min_periods=6,
    )
    summary = pd.read_parquet(tmp_path / "outputs" / "tables" / "strategy_selection_summary.parquet")
    selected = pd.read_parquet(tmp_path / "outputs" / "tables" / "strategy_selection_selected.parquet")

    assert manifest["status"] == "ok"
    assert manifest["selected_strategy"]
    assert manifest["rebalance_months"] == [1, 3, 6]
    assert manifest["capacity_constrained_selections"]
    assert {"selection", "holdout", "full"}.issubset(set(summary["period"]))
    assert {1, 3, 6}.issubset(set(summary["rebalance_months"]))
    assert not selected.empty
    assert selected["role"].astype(str).str.contains("capacity_floor").any()
    holdout = selected[(selected["role"].eq("selected_pre_holdout")) & (selected["period"].eq("holdout"))]
    assert not holdout.empty
    assert float(holdout["net_beta_hedged_annualized"].iloc[0]) > 0
