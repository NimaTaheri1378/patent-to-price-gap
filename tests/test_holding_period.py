from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.holding_period import run_holding_period_diagnostics


def test_holding_period_diagnostics_use_frozen_walk_forward_scores(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    predictions_dir = tmp_path / "outputs" / "predictions"
    processed.mkdir(parents=True)
    predictions_dir.mkdir(parents=True)

    panel_rows = []
    pred_rows = []
    months = pd.date_range("2017-01-31", periods=48, freq="ME")
    for month_idx, month in enumerate(months):
        month_effect = np.sin(month_idx / 6) * 0.0002
        for firm_idx in range(90):
            signal = ((firm_idx * 7) % 37 - 18) / 18
            panel_rows.append(
                {
                    "month": month,
                    "gvkey": f"{firm_idx:06d}",
                    "permno": firm_idx,
                    "excess_next_ret": 0.004 * signal + month_effect,
                }
            )
            if month_idx < 46:
                pred_rows.append(
                    {
                        "month": month,
                        "gvkey": f"{firm_idx:06d}",
                        "permno": firm_idx,
                        "model": "lightgbm",
                        "target_year": int(month.year),
                        "prediction": signal,
                    }
                )
    pd.DataFrame(panel_rows).to_parquet(processed / "monthly_panel_enriched.parquet", index=False)
    pd.DataFrame(pred_rows).to_parquet(predictions_dir / "walk_forward_predictions.parquet", index=False)

    manifest = run_holding_period_diagnostics(str(tmp_path), horizons=[1, 3, 6], quantiles=5, min_month_obs=20)
    monthly = pd.read_parquet(tmp_path / "outputs" / "tables" / "holding_period_monthly.parquet")
    summary = pd.read_parquet(tmp_path / "outputs" / "tables" / "holding_period_summary.parquet")

    assert manifest["status"] == "ok"
    assert set(summary["horizon_months"]) == {1, 3, 6}
    assert set(monthly["horizon_months"]) == {1, 3, 6}
    assert monthly["turnover"].between(0, 1).all()
    assert (summary["annualized_high_low"] > 0).all()
    assert summary.loc[summary["horizon_months"].eq(6), "n_months"].iloc[0] < summary.loc[summary["horizon_months"].eq(1), "n_months"].iloc[0]
