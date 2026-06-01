from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptpg.interpretability import run_model_interpretability


def test_model_interpretability_writes_shap_feature_summary(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)

    rows = []
    for month_idx, month in enumerate(pd.date_range("2020-01-31", periods=36, freq="ME")):
        for i in range(120):
            signal = (i - 60) / 60
            rows.append(
                {
                    "month": month,
                    "gvkey": f"{i:06d}",
                    "permno": i,
                    "innovation_signal": signal,
                    "grant_count": i % 5,
                    "novelty_self": signal * 0.5,
                    "crowding_local": (i % 7) / 7,
                    "log_me": 5 + i / 100,
                    "momentum_12_2": signal * 0.1,
                    "excess_next_ret": 0.01 * signal + 0.0001 * month_idx,
                }
            )
    pd.DataFrame(rows).to_parquet(processed / "monthly_panel_enriched.parquet", index=False)

    manifest = run_model_interpretability(str(tmp_path), max_train_rows=2000, max_explain_rows=500, cpu_threads=1)
    summary = pd.read_parquet(tmp_path / "outputs" / "tables" / "shap_feature_summary.parquet")

    assert manifest["status"] == "ok"
    assert not summary.empty
    assert {"feature", "mean_abs_shap", "mean_shap", "rank"}.issubset(summary.columns)
