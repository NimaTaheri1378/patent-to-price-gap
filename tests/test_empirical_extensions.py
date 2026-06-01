from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.empirical_extensions import SIGNAL_CANDIDATES, run_empirical_extensions


def test_empirical_extensions_write_robustness_tables(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)

    rows = []
    months = pd.date_range("2020-01-31", periods=30, freq="ME")
    for m_idx, month in enumerate(months):
        for i in range(70):
            signal = (i - 35) / 35
            rows.append(
                {
                    "month": month,
                    "gvkey": f"{i:06d}",
                    "permno": i,
                    "innovation_signal": signal,
                    "innovation_signal_wrds_proxy": signal * 0.6,
                    "novelty_self": signal * 0.4 + (m_idx % 3) * 0.01,
                    "novelty_market": -signal * 0.2,
                    "crowding_local": i % 7,
                    "obsolescence_hazard": i % 5,
                    "embedding_grant_value": signal * 0.3,
                    "excess_next_ret": signal * 0.01 + np.sin(m_idx) * 0.001,
                    "log_me": np.log1p(i + 100),
                    "bm": i / 100,
                    "momentum_12_2": signal,
                    "reversal_1": -signal,
                    "mktrf": 0.0,
                    "smb": 0.0,
                    "hml": 0.0,
                    "rmw": 0.0,
                    "cma": 0.0,
                    "umd": 0.0,
                    "vix_mean": 15 + (m_idx % 2) * 10,
                    "term_spread_10y2y": 1.0 + (m_idx % 4) * 0.1,
                    "credit_spread_baa_aaa": 0.8 + (m_idx % 3) * 0.1,
                    "analyst_coverage": i % 12,
                }
            )
    panel = pd.DataFrame(rows)
    panel.to_parquet(processed / "monthly_panel_enriched.parquet", index=False)
    pred_dir = tmp_path / "outputs" / "predictions"
    pred_dir.mkdir(parents=True)
    pred = panel.loc[panel["permno"] < 10, ["gvkey", "permno", "month", "excess_next_ret", "innovation_signal"]].copy()
    pred["patent_set_pred"] = pred.pop("innovation_signal")
    pred = pd.concat([pred, pred], ignore_index=True)
    pred.to_parquet(pred_dir / "patent_set_predictions.parquet", index=False)

    event_rows = []
    for month in months:
        for i in range(45):
            event_rows.append(
                {
                    "patnum": f"{month.year}{month.month:02d}{i:04d}",
                    "gvkey": f"{i:06d}",
                    "permno": i,
                    "grantdate": month - pd.Timedelta(days=3),
                    "grant_value_proxy": i / 10,
                    "ret_5d": i * 0.0001,
                    "ret_20d": i * 0.0002,
                    "ret_60d": i * 0.0003,
                }
            )
    pd.DataFrame(event_rows).to_parquet(processed / "event_panel.parquet", index=False)

    manifest = run_empirical_extensions(str(tmp_path), min_month_obs=20, quantiles=5)

    assert manifest["status"] == "ok"
    assert manifest["panel_rows"] == len(panel)
    assert "innovation_signal" in manifest["signals"]
    assert "patent_set_pred" in manifest["signals"]
    assert manifest["rows"]["signal_rank_ic_summary"] > 0
    assert manifest["rows"]["signal_sort_summary"] > 0
    assert manifest["rows"]["fmb_horse_race"] > 0
    assert manifest["rows"]["event_heterogeneity"] > 0
    assert (tmp_path / "outputs" / "tables" / "state_dependent_sorts.parquet").exists()


def test_empirical_extension_signals_are_point_in_time() -> None:
    forbidden = {"forward_cites", "future", "next_ret"}
    joined = " ".join(SIGNAL_CANDIDATES)
    for token in forbidden:
        assert token not in joined
