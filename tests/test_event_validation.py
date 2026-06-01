from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptpg.event_validation import run_event_validation


def test_event_validation_writes_placebo_and_within_firm_tables(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    raw = tmp_path / "data" / "raw" / "wrds"
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)

    event_rows = []
    panel_rows = []
    daily_rows = []
    for i in range(80):
        month_idx = i // 20
        firm_idx = i % 10
        gvkey = f"{1000 + firm_idx:06d}"
        permno = 60000 + firm_idx
        grantdate = pd.Timestamp("2021-03-15") + pd.DateOffset(months=month_idx) + pd.Timedelta(days=i % 4)
        signal = month_idx + 0.1 * firm_idx
        event_rows.append(
            {
                "patnum": str(8_000_000 + i),
                "gvkey": gvkey,
                "permno": permno,
                "grantdate": grantdate,
                "grant_value_proxy": signal,
                "ret_5d": 0.001 * signal,
                "ret_20d": 0.002 * signal,
                "ret_60d": 0.003 * signal,
            }
        )
        panel_rows.append(
            {
                "gvkey": gvkey,
                "permno": permno,
                "month": grantdate.to_period("M").to_timestamp("M"),
                "innovation_signal": signal,
                "novelty_self": signal * 0.5,
                "novelty_market": signal * 0.4,
                "crowding_local": -signal * 0.2,
                "obsolescence_hazard": signal * 0.3,
                "embedding_grant_value": signal * 0.6,
            }
        )
    for permno in sorted({row["permno"] for row in event_rows}):
        for date in pd.date_range("2019-01-01", "2021-12-31", freq="B"):
            daily_rows.append({"permno": permno, "dlycaldt": date, "dlyret": 0.0001})

    pd.DataFrame(event_rows).to_parquet(processed / "event_panel.parquet", index=False)
    pd.DataFrame(panel_rows).drop_duplicates(["gvkey", "permno", "month"]).to_parquet(processed / "monthly_panel_enriched.parquet", index=False)
    (raw / "crsp_daily" / "year=2021").mkdir(parents=True)
    pd.DataFrame(daily_rows).to_parquet(raw / "crsp_daily" / "year=2021" / "part.parquet", index=False)

    manifest = run_event_validation(str(tmp_path), min_firm_events=3, min_month_obs=10)

    assert manifest["status"] == "ok"
    assert manifest["rows"]["event_timing_placebo_returns"] == 80
    assert manifest["rows"]["event_timing_placebo_summary"] > 0
    assert manifest["rows"]["event_within_firm_summary"] > 0
    summary = pd.read_parquet(tmp_path / "outputs" / "tables" / "event_timing_placebo_summary.parquet")
    assert {"actual", "lag_180d", "lag_365d"}.issubset(set(summary["window"]))
