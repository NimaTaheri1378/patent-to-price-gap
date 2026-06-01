from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.model_selection import run_model_selection_diagnostics


def test_model_selection_diagnostics_dm_and_reality_check(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    pred_dir = tmp_path / "outputs" / "predictions"
    table_dir = tmp_path / "outputs" / "tables"
    pred_dir.mkdir(parents=True)
    table_dir.mkdir(parents=True)

    months = pd.date_range("2016-01-31", periods=36, freq="ME")
    pred_rows = []
    risk_rows = []
    for t, month in enumerate(months):
        for i in range(80):
            actual = 0.01 * np.sin(t / 4) + (i - 40) * 0.0002
            pred_rows.append({"month": month, "gvkey": f"{i:06d}", "permno": i, "model": "good", "prediction": actual * 0.9, "excess_next_ret": actual})
            pred_rows.append({"month": month, "gvkey": f"{i:06d}", "permno": i, "model": "bad", "prediction": -actual * 0.3, "excess_next_ret": actual})
        risk_rows.append({"month": month, "strategy": "good", "strategy_label": "Good", "strategy_type": "monthly", "gross_return": 0.006, "net_return": 0.005})
        risk_rows.append({"month": month, "strategy": "bad", "strategy_label": "Bad", "strategy_type": "monthly", "gross_return": -0.002, "net_return": -0.003})
    pd.DataFrame(pred_rows).to_parquet(pred_dir / "walk_forward_predictions.parquet", index=False)
    pd.DataFrame(risk_rows).to_parquet(table_dir / "portfolio_risk_returns.parquet", index=False)

    manifest = run_model_selection_diagnostics(str(tmp_path), min_months=24, block_length=4, n_bootstrap=200)
    dm = pd.read_parquet(table_dir / "dm_loss_comparison.parquet")
    rc = pd.read_parquet(table_dir / "reality_check_summary.parquet")

    assert manifest["status"] == "ok"
    assert {"squared_error", "absolute_error"}.issubset(set(dm["loss"]))
    assert (dm["favored_strategy"] == "good").any()
    assert rc["best_strategy"].iloc[0] == "good"
    assert rc["n_strategies"].iloc[0] == 2
