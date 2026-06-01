from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.stability_diagnostics import run_strategy_stability_diagnostics


def test_strategy_stability_splits_oos_strategy_streams(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    table_dir = tmp_path / "outputs" / "tables"
    table_dir.mkdir(parents=True)
    months = pd.date_range("2015-01-31", periods=60, freq="ME")
    early = months <= pd.Timestamp("2017-12-31")

    pd.DataFrame(
        {
            "month": months,
            "model": "lightgbm",
            "high_low": np.where(early, 0.012, 0.006),
            "turnover": 0.40,
            "cum_high_low": 0.0,
        }
    ).to_parquet(table_dir / "walk_forward_deciles.parquet", index=False)
    pd.DataFrame(
        {
            "month": months,
            "model": "elastic_net",
            "high_low": np.where(early, 0.010, -0.004),
            "turnover": 0.35,
            "cum_high_low": 0.0,
        }
    ).to_parquet(table_dir / "walk_forward_deciles_extra.parquet", index=False)
    extra = pd.read_parquet(table_dir / "walk_forward_deciles.parquet")
    extra2 = pd.read_parquet(table_dir / "walk_forward_deciles_extra.parquet")
    pd.concat([extra, extra2], ignore_index=True).to_parquet(table_dir / "walk_forward_deciles.parquet", index=False)
    (table_dir / "walk_forward_deciles_extra.parquet").unlink()

    manifest = run_strategy_stability_diagnostics(
        str(tmp_path),
        cutpoints="2017-12-31",
        min_periods=12,
        cost_bps=10,
        include_selected=False,
    )

    summary = pd.read_parquet(table_dir / "strategy_subperiod_summary.parquet")
    stability = pd.read_parquet(table_dir / "strategy_stability_summary.parquet")
    returns = pd.read_parquet(table_dir / "strategy_subperiod_returns.parquet")

    assert manifest["status"] == "ok"
    assert {"full", "2015-2017", "2018-2019"}.issubset(set(summary["period"]))
    assert manifest["subperiod_return_rows"] == len(returns)
    lightgbm = stability[stability["strategy"].eq("walk_forward:lightgbm")].iloc[0]
    elastic = stability[stability["strategy"].eq("walk_forward:elastic_net")].iloc[0]
    assert bool(lightgbm["stable_positive"])
    assert not bool(elastic["stable_positive"])
    assert lightgbm["worst_split_net_annualized"] > 0
    assert elastic["worst_split_net_annualized"] < 0
