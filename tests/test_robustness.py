from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.robustness import run_robustness_diagnostics


def test_robustness_diagnostics_write_delay_and_capacity_tables(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)

    rows = []
    for month in pd.date_range("2020-01-31", periods=30, freq="ME"):
        for i in range(180):
            signal = (i - 90) / 90
            rows.append(
                {
                    "month": month,
                    "gvkey": f"{i:06d}",
                    "permno": i,
                    "siccd": 3000 + (i % 5) * 100,
                    "innovation_signal": signal,
                    "novelty_self": signal * 0.5,
                    "obsolescence_hazard": i % 7,
                    "excess_next_ret": signal * 0.01,
                    "me": 100 + i * 10,
                    "price": 5 + i / 10,
                    "mthvol": 1000 + i * 25,
                    "patent_stock_count": i % 4,
                    "patent_stock_value": (i % 11) * 1000,
                    "rd_to_assets": (i % 10) / 100,
                }
            )
    pd.DataFrame(rows).to_parquet(processed / "monthly_panel_enriched.parquet", index=False)

    manifest = run_robustness_diagnostics(str(tmp_path))
    summary = pd.read_parquet(tmp_path / "outputs" / "tables" / "robustness_summary.parquet")
    capacity = pd.read_parquet(tmp_path / "outputs" / "tables" / "capacity_summary.parquet")

    assert manifest["status"] == "ok"
    assert {
        "delay_1m",
        "delay_2m",
        "industry_neutral",
        "mega_cap_excluded",
        "top_patent_stock_excluded",
        "top_patent_value_excluded",
    }.issubset(set(summary["spec"]))
    assert set(capacity["liquidity_bucket"]).issubset({"low", "mid", "high"})
    assert capacity["signal"].nunique() >= 2
