from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.beta_neutral import run_beta_neutral_diagnostics


def test_beta_neutral_diagnostics_outputs_hedged_summary(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    pred_dir = tmp_path / "outputs" / "predictions"
    processed.mkdir(parents=True)
    pred_dir.mkdir(parents=True)

    months = pd.date_range("2015-01-31", periods=54, freq="ME")
    panel_rows = []
    pred_rows = []
    for permno in range(80):
        beta = 0.55 + permno / 80
        quality = (permno - 40) / 40
        for t, month in enumerate(months):
            mktrf = 0.01 * np.sin(t / 3)
            ret = beta * mktrf + 0.002 * quality
            panel_rows.append({"permno": permno, "month": month, "ret": ret, "rf": 0.0, "mktrf": mktrf})
            pred_rows.append(
                {
                    "permno": permno,
                    "month": month,
                    "model": "test_model",
                    "prediction": quality + 0.01 * t,
                    "excess_next_ret": 0.006 * quality + beta * 0.005,
                }
            )
    pd.DataFrame(panel_rows).to_parquet(processed / "monthly_panel.parquet", index=False)
    pd.DataFrame(pred_rows).to_parquet(pred_dir / "walk_forward_predictions.parquet", index=False)

    manifest = run_beta_neutral_diagnostics(str(tmp_path), beta_window=24, beta_min_periods=12, min_month_obs=40, cost_bps=5)
    summary = pd.read_parquet(tmp_path / "outputs" / "tables" / "beta_neutral_summary.parquet")
    returns = pd.read_parquet(tmp_path / "outputs" / "tables" / "beta_neutral_returns.parquet")

    assert manifest["status"] == "ok"
    assert not summary.empty
    assert not returns.empty
    assert {"mean_raw_hl_annualized", "mean_net_beta_hedged_annualized", "mean_beta_spread"}.issubset(summary.columns)
    assert summary["n_months"].iloc[0] >= 24
    assert summary["mean_beta_spread"].abs().iloc[0] > 0
