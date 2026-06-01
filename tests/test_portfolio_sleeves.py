from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptpg.portfolio_sleeves import run_portfolio_sleeves


def test_portfolio_sleeves_builds_monthly_and_event_sleeves(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    predictions = tmp_path / "outputs" / "predictions"
    processed.mkdir(parents=True)
    predictions.mkdir(parents=True)

    panel_rows = []
    pred_rows = []
    event_rows = []
    months = pd.date_range("2020-01-31", periods=12, freq="ME")
    for month_idx, month in enumerate(months):
        for firm_idx in range(40):
            gvkey = f"{1000 + firm_idx:06d}"
            permno = 70000 + firm_idx
            signal = firm_idx / 40 + month_idx * 0.01
            ret = 0.01 * signal - 0.002 * (1 - signal)
            panel_rows.append(
                {
                    "gvkey": gvkey,
                    "permno": permno,
                    "month": month,
                    "excess_next_ret": ret,
                    "innovation_signal": signal,
                    "patent_stock_count": 1 if firm_idx % 2 == 0 else 0,
                    "grant_count": 1 if firm_idx % 3 == 0 else 0,
                    "mktrf": 0.001,
                    "smb": 0.0,
                    "hml": 0.0,
                    "rmw": 0.0,
                    "cma": 0.0,
                    "umd": 0.0,
                }
            )
            pred_rows.append({"gvkey": gvkey, "permno": permno, "month": month, "model": "lightgbm", "prediction": signal})
            if firm_idx < 25:
                grantdate = month - pd.Timedelta(days=10)
                event_rows.append(
                    {
                        "patnum": str(9_000_000 + month_idx * 100 + firm_idx),
                        "gvkey": gvkey,
                        "permno": permno,
                        "grantdate": grantdate,
                        "grant_value_proxy": signal,
                        "ret_5d": 0.005 * signal,
                        "ret_20d": 0.01 * signal,
                        "ret_60d": 0.015 * signal,
                    }
                )

    pd.DataFrame(panel_rows).to_parquet(processed / "monthly_panel_enriched.parquet", index=False)
    pd.DataFrame(pred_rows).to_parquet(predictions / "walk_forward_predictions.parquet", index=False)
    pd.DataFrame(event_rows).to_parquet(processed / "event_panel.parquet", index=False)

    manifest = run_portfolio_sleeves(str(tmp_path), quantiles=5, min_month_obs=10, cost_bps=[5, 25])

    assert manifest["status"] == "ok"
    assert manifest["rows"]["portfolio_sleeve_returns"] > 0
    assert manifest["rows"]["portfolio_sleeve_summary"] > 0
    assert manifest["rows"]["portfolio_sleeve_costs"] > 0
    summary = pd.read_parquet(tmp_path / "outputs" / "tables" / "portfolio_sleeve_summary.parquet")
    assert {"monthly", "event"}.issubset(set(summary["sleeve_type"]))
    assert any(summary["sleeve"].str.contains("patent_intensive"))
