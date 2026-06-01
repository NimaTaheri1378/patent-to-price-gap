from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.industry_neutral import run_industry_neutral_diagnostics


def test_industry_neutral_diagnostics_builds_raw_and_within_industry_sorts(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    predictions_dir = tmp_path / "outputs" / "predictions"
    processed.mkdir(parents=True)
    predictions_dir.mkdir(parents=True)

    panel_rows = []
    pred_rows = []
    months = pd.date_range("2015-01-31", "2017-12-31", freq="ME")
    for month_idx, month in enumerate(months):
        month_noise = np.sin(month_idx / 3) * 0.0005
        for industry in range(6):
            industry_signal = (industry - 2.5) / 2.5
            for firm in range(30):
                firm_id = industry * 1000 + firm
                within = ((firm * 7 + month_idx) % 29 - 14) / 14
                actual = industry_signal * 0.004 + within * 0.015 + month_noise
                gvkey = f"{firm_id:06d}"
                permno = str(10000 + firm_id)
                panel_rows.append(
                    {
                        "gvkey": gvkey,
                        "permno": permno,
                        "month": month,
                        "siccd": 1000 + industry * 100,
                    }
                )
                pred_rows.append(
                    {
                        "gvkey": gvkey,
                        "permno": permno,
                        "month": month,
                        "excess_next_ret": actual,
                        "model": "lightgbm",
                        "feature_group": "controls_only",
                        "prediction": industry_signal,
                    }
                )
                pred_rows.append(
                    {
                        "gvkey": gvkey,
                        "permno": permno,
                        "month": month,
                        "excess_next_ret": actual,
                        "model": "lightgbm",
                        "feature_group": "semantic_patent",
                        "prediction": industry_signal + within,
                    }
                )
    pd.DataFrame(panel_rows).to_parquet(processed / "monthly_panel_enriched.parquet", index=False)
    pd.DataFrame(pred_rows).to_parquet(predictions_dir / "feature_ablation_predictions.parquet", index=False)

    manifest = run_industry_neutral_diagnostics(
        str(tmp_path),
        quantiles=5,
        min_month_obs=60,
        min_industry_obs=12,
        cost_bps=10,
    )

    returns = pd.read_parquet(tmp_path / "outputs" / "tables" / "industry_neutral_returns.parquet")
    summary = pd.read_parquet(tmp_path / "outputs" / "tables" / "industry_neutral_summary.parquet")

    assert manifest["status"] == "ok"
    assert manifest["return_rows"] == len(returns)
    assert {"raw", "industry_score_neutral", "within_industry"}.issubset(set(summary["spec"]))
    semantic = summary[(summary["strategy"].eq("lightgbm:semantic_patent")) & (summary["spec"].eq("within_industry"))]
    assert not semantic.empty
    assert float(semantic["net_annualized"].iloc[0]) > 0
    assert float(semantic["mean_n_industries"].iloc[0]) == 6
    assert summary["delta_net_annualized_vs_raw"].notna().any()
