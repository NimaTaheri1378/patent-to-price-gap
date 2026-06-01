from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.capacity_diagnostics import run_capacity_diagnostics


def test_capacity_diagnostics_report_adv_buckets_and_participation(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    months = pd.date_range("2016-01-31", periods=36, freq="ME")
    permnos = np.arange(10000, 10300)
    rows = []
    rng = np.random.default_rng(1378)
    for month_i, month in enumerate(months):
        signal_base = np.linspace(-1, 1, len(permnos))
        for i, permno in enumerate(permnos):
            signal = signal_base[i] + 0.05 * np.sin(month_i / 3)
            rows.append(
                {
                    "month": month,
                    "gvkey": str(permno),
                    "permno": permno,
                    "innovation_signal": signal,
                    "novelty_self": -signal,
                    "excess_next_ret": 0.002 * signal + rng.normal(0, 0.01),
                    "price": 10 + (i % 50),
                    "mthvol": 20_000 + 2_000 * i,
                }
            )
    pd.DataFrame(rows).to_parquet(processed / "monthly_panel.parquet", index=False)

    manifest = run_capacity_diagnostics(str(tmp_path), aum_millions=50, adv_cap=0.05, quantiles=5, min_month_obs=100, min_bucket_obs=40)
    summary = pd.read_parquet(tmp_path / "outputs" / "tables" / "capacity_adv_summary.parquet")
    monthly = pd.read_parquet(tmp_path / "outputs" / "tables" / "capacity_adv_monthly.parquet")

    assert manifest["status"] == "ok"
    assert set(summary["adv_bucket"]).issubset({"low", "mid", "high"})
    assert {"innovation_signal", "novelty_self"}.issubset(set(summary["signal"]))
    assert pd.to_numeric(summary["median_capacity_at_adv_cap"], errors="coerce").dropna().gt(0).all()
    assert pd.to_numeric(monthly["p95_participation_at_aum"], errors="coerce").dropna().gt(0).all()
