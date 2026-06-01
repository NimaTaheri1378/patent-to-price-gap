from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.walk_forward import run_walk_forward_models


def test_walk_forward_models_use_prior_years_only(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)

    rows = []
    for month in pd.date_range("2011-01-31", "2016-12-31", freq="ME"):
        year_effect = (month.year - 2011) * 0.0005
        for i in range(70):
            signal = (i - 35) / 35
            rows.append(
                {
                    "month": month,
                    "gvkey": f"{i:06d}",
                    "permno": i,
                    "innovation_signal": signal,
                    "grant_count": i % 3,
                    "novelty_self": signal * 0.5,
                    "novelty_market": -signal * 0.25,
                    "crowding_local": i % 5,
                    "log_me": np.log1p(i + 100),
                    "momentum_12_2": signal,
                    "reversal_1": -signal,
                    "bm": i / 100,
                    "excess_next_ret": signal * 0.01 + year_effect,
                }
            )
    pd.DataFrame(rows).to_parquet(processed / "monthly_panel_enriched.parquet", index=False)

    manifest = run_walk_forward_models(
        str(tmp_path),
        models=["elastic_net"],
        optuna_trials=0,
        min_train_months=24,
        cpu_threads=1,
    )
    preds = pd.read_parquet(tmp_path / "outputs" / "predictions" / "walk_forward_predictions.parquet")
    metrics = pd.read_parquet(tmp_path / "outputs" / "tables" / "walk_forward_metrics.parquet")

    assert manifest["status"] == "ok"
    assert sorted(preds["target_year"].unique().tolist()) == [2014, 2015, 2016]
    assert preds.duplicated(["gvkey", "permno", "month", "model"]).sum() == 0
    assert metrics.loc[metrics["target_year"] == 2014, "train_end"].iloc[0] == "2012-12-31"
    assert metrics.loc[metrics["target_year"] == 2014, "valid_year"].iloc[0] == 2013
    assert metrics["test_rank_ic"].notna().all()
