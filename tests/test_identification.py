from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptpg.identification import run_identification_diagnostics


def test_identification_diagnostics_builds_queue_and_pretrend_tables(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    raw = tmp_path / "data" / "raw" / "wrds"
    processed = tmp_path / "data" / "processed"
    interim = tmp_path / "data" / "interim"
    processed.mkdir(parents=True)
    interim.mkdir(parents=True)

    meta_rows = []
    link_rows = []
    daily_rows = []
    event_rows = []
    for i in range(90):
        patnum = f"{7_000_000 + i:08d}"
        gvkey = f"{1000 + (i % 12):06d}"
        permno = 50000 + (i % 12)
        grantdate = pd.Timestamp("2020-06-15") + pd.Timedelta(days=i % 20)
        appldate = grantdate - pd.Timedelta(days=420 + (i % 6) * 45)
        meta_rows.append(
            {
                "patnum": patnum,
                "ptype": "utility",
                "grantdate": grantdate,
                "appldate": appldate,
                "backward_cites": i % 7,
                "forward_cites": i % 3,
            }
        )
        link_rows.append({"patnum": patnum, "gvkey": gvkey, "wrds_score": 3})
        event_rows.append(
            {
                "patnum": patnum,
                "gvkey": gvkey,
                "permno": permno,
                "grantdate": grantdate,
                "grant_value_proxy": i / 10,
                "ret_5d": 0.001 * (i % 5),
                "ret_20d": 0.002 * (i % 5),
                "ret_60d": 0.003 * (i % 5),
            }
        )
    for permno in sorted({row["permno"] for row in event_rows}):
        for date in pd.date_range("2020-03-01", "2020-09-30", freq="B"):
            daily_rows.append({"permno": permno, "dlycaldt": date, "dlyret": 0.0002})

    (raw / "patents_meta" / "year=2020").mkdir(parents=True)
    pd.DataFrame(meta_rows).to_parquet(raw / "patents_meta" / "year=2020" / "part.parquet", index=False)
    (raw / "patents_gvkey_linking").mkdir(parents=True)
    pd.DataFrame(link_rows).to_parquet(raw / "patents_gvkey_linking" / "part.parquet", index=False)
    (raw / "crsp_daily" / "year=2020").mkdir(parents=True)
    pd.DataFrame(daily_rows).to_parquet(raw / "crsp_daily" / "year=2020" / "part.parquet", index=False)
    pd.DataFrame(event_rows).to_parquet(processed / "event_panel.parquet", index=False)
    pd.DataFrame({"patnum": [row["patnum"].lstrip("0") for row in meta_rows], "cpc_group": ["G06F"] * len(meta_rows)}).to_parquet(interim / "patent_text.parquet", index=False)

    manifest = run_identification_diagnostics(str(tmp_path), min_month_obs=20)

    assert manifest["status"] == "ok"
    assert manifest["rows"]["queue_first_stage"] == 1
    assert manifest["rows"]["queue_event_sorts"] > 0
    assert manifest["rows"]["event_pretrend_summary"] == 9
    feasibility = pd.read_parquet(tmp_path / "outputs" / "tables" / "identification_feasibility.parquet")
    assert "publication_stage_date" in set(feasibility["check"])
