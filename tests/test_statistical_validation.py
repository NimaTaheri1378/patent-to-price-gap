from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.statistical_validation import run_statistical_validation


def test_statistical_validation_writes_inference_tables(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    tables = tmp_path / "outputs" / "tables"
    predictions = tmp_path / "outputs" / "predictions"
    processed.mkdir(parents=True)
    tables.mkdir(parents=True)
    predictions.mkdir(parents=True)

    months = pd.date_range("2020-01-31", periods=36, freq="ME")
    rows = []
    sort_rows = []
    pred_rows = []
    rank_rows = []
    decile_rows = []
    for month_idx, month in enumerate(months):
        for i in range(160):
            signal = (i - 80) / 80
            ret = 0.002 * signal + 0.0001 * month_idx
            rows.append(
                {
                    "month": month,
                    "gvkey": f"{i:06d}",
                    "permno": i,
                    "innovation_signal": signal,
                    "novelty_self": signal * 0.5,
                    "excess_next_ret": ret,
                }
            )
            for model, mult in [("elastic_net", 0.5), ("lightgbm", 1.0)]:
                pred_rows.append(
                    {
                        "month": month,
                        "gvkey": f"{i:06d}",
                        "permno": i,
                        "model": model,
                        "target_year": 2020 + month_idx // 12,
                        "prediction": signal * mult,
                        "excess_next_ret": ret,
                    }
                )
        for signal_name, slope in [("innovation_signal", 0.01), ("novelty_self", 0.006)]:
            sort_rows.append(
                {
                    "month": month,
                    "signal": signal_name,
                    "label": signal_name.replace("_", " ").title(),
                    "high_low": slope + month_idx * 0.0001,
                    "n": 160,
                }
            )
        rank_rows.extend(
            [
                {"month": month, "model": "elastic_net", "rank_ic": 0.01 + month_idx * 0.0001, "n": 160},
                {"month": month, "model": "lightgbm", "rank_ic": 0.02 + month_idx * 0.0001, "n": 160},
            ]
        )
        decile_rows.extend(
            [
                {"month": month, "model": "elastic_net", "high_low": 0.003, "n": 160},
                {"month": month, "model": "lightgbm", "high_low": 0.006, "n": 160},
            ]
        )

    pd.DataFrame(rows).to_parquet(processed / "monthly_panel_enriched.parquet", index=False)
    pd.DataFrame(sort_rows).to_parquet(tables / "signal_sort_returns.parquet", index=False)
    pd.DataFrame(pred_rows).to_parquet(predictions / "walk_forward_predictions.parquet", index=False)
    pd.DataFrame(rank_rows).to_parquet(tables / "walk_forward_rank_ic.parquet", index=False)
    pd.DataFrame(decile_rows).to_parquet(tables / "walk_forward_deciles.parquet", index=False)

    manifest = run_statistical_validation(str(tmp_path), n_bootstrap=50, n_placebo=25, min_month_obs=40)

    bootstrap = pd.read_parquet(tables / "bootstrap_signal_summary.parquet")
    model_comp = pd.read_parquet(tables / "model_comparison.parquet")
    placebo = pd.read_parquet(tables / "placebo_signal_summary.parquet")
    calibration = pd.read_parquet(tables / "walk_forward_calibration.parquet")

    assert manifest["status"] == "ok"
    assert set(bootstrap["signal"]) == {"innovation_signal", "novelty_self"}
    assert {"monthly_rank_ic", "high_low_return"}.issubset(set(model_comp["metric"]))
    assert np.isfinite(placebo["empirical_p_value"]).all()
    assert calibration["decile"].nunique() == 10
