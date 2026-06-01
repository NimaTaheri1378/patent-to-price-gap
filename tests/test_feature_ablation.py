from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.feature_ablation import run_feature_ablation


def test_feature_ablation_builds_strict_group_comparisons(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)

    rows = []
    for month_idx, month in enumerate(pd.date_range("2011-01-31", "2016-12-31", freq="ME")):
        month_effect = np.sin(month_idx / 4) * 0.0005
        mktrf = np.sin(month_idx / 5) * 0.01
        smb = np.cos(month_idx / 7) * 0.006
        hml = np.sin(month_idx / 9) * 0.005
        rmw = np.cos(month_idx / 11) * 0.004
        cma = np.sin(month_idx / 13) * 0.003
        umd = np.cos(month_idx / 6) * 0.007
        for firm_idx in range(80):
            control = ((firm_idx * 5) % 23 - 11) / 11
            wrds = ((firm_idx * 7) % 29 - 14) / 14
            semantic = ((firm_idx * 11) % 31 - 15) / 15
            rows.append(
                {
                    "month": month,
                    "gvkey": f"{firm_idx:06d}",
                    "permno": firm_idx,
                    "log_me": np.log1p(firm_idx + 100),
                    "bm": control,
                    "momentum_12_2": control * 0.3,
                    "reversal_1": -control * 0.2,
                    "innovation_signal": wrds,
                    "innovation_signal_wrds_proxy": wrds * 0.8,
                    "grant_count": firm_idx % 4,
                    "grant_value_surprise": wrds * 0.4,
                    "patent_stock_value": firm_idx / 100,
                    "embedded_grant_count": firm_idx % 3,
                    "embedding_grant_value": semantic * 0.6,
                    "novelty_self": semantic,
                    "novelty_market": semantic * 0.4,
                    "crowding_local": -semantic * 0.3,
                    "obsolescence_hazard": semantic * 0.2,
                    "mktrf": mktrf,
                    "smb": smb,
                    "hml": hml,
                    "rmw": rmw,
                    "cma": cma,
                    "umd": umd,
                    "excess_next_ret": semantic * 0.015 + control * 0.001 + month_effect,
                }
            )
    pd.DataFrame(rows).to_parquet(processed / "monthly_panel_enriched.parquet", index=False)

    manifest = run_feature_ablation(
        str(tmp_path),
        models=["elastic_net"],
        optuna_trials=0,
        min_train_months=12,
        cpu_threads=1,
        min_month_obs=20,
        cost_bps=[5, 25],
    )

    preds = pd.read_parquet(tmp_path / "outputs" / "predictions" / "feature_ablation_predictions.parquet")
    metrics = pd.read_parquet(tmp_path / "outputs" / "tables" / "feature_ablation_metrics.parquet")
    summary = pd.read_parquet(tmp_path / "outputs" / "tables" / "feature_ablation_summary.parquet")
    deciles = pd.read_parquet(tmp_path / "outputs" / "tables" / "feature_ablation_deciles.parquet")
    costs = pd.read_parquet(tmp_path / "outputs" / "tables" / "feature_ablation_costs.parquet")
    alpha = pd.read_parquet(tmp_path / "outputs" / "tables" / "feature_ablation_alpha.parquet")
    incremental = pd.read_parquet(tmp_path / "outputs" / "tables" / "feature_ablation_incremental_summary.parquet")
    incremental_alpha = pd.read_parquet(tmp_path / "outputs" / "tables" / "feature_ablation_incremental_alpha.parquet")
    economics = pd.read_parquet(tmp_path / "outputs" / "tables" / "feature_ablation_economics.parquet")

    assert manifest["status"] == "ok"
    assert {"controls_only", "wrds_patent", "semantic_patent", "full"}.issubset(set(summary["feature_group"]))
    assert preds.duplicated(["gvkey", "permno", "month", "model", "feature_group"]).sum() == 0
    assert metrics.loc[metrics["target_year"] == 2013, "train_end"].iloc[0] == "2011-12-31"
    assert metrics.loc[metrics["target_year"] == 2013, "valid_year"].iloc[0] == 2012
    assert summary["delta_mean_monthly_rank_ic_vs_controls"].notna().any()
    assert (summary["feature_count"] > 0).all()
    assert deciles["turnover"].between(0, 1).all()
    assert set(costs["cost_bps_one_way"]) == {5, 25}
    use = costs[(costs["model"].eq("elastic_net")) & (costs["feature_group"].eq("semantic_patent"))]
    assert use.loc[use["cost_bps_one_way"].eq(25), "net_annualized_return"].iloc[0] < use.loc[use["cost_bps_one_way"].eq(5), "net_annualized_return"].iloc[0]
    assert {"capm", "ff3", "ff5", "ff5_mom"}.intersection(set(alpha["spec"]))
    assert manifest["incremental_summary_rows"] == len(incremental)
    assert {"wrds_patent", "semantic_patent", "full"}.issubset(set(incremental["feature_group"]))
    semantic_net = incremental[
        (incremental["model"].eq("elastic_net"))
        & (incremental["feature_group"].eq("semantic_patent"))
        & (incremental["return_type"].eq("net"))
        & (incremental["cost_bps_one_way"].eq(5))
    ]
    assert not semantic_net.empty
    assert float(semantic_net["incremental_annualized_return"].iloc[0]) > 0
    assert {"capm", "ff3", "ff5", "ff5_mom"}.intersection(set(incremental_alpha["spec"]))
    assert economics["preferred_alpha_annualized"].notna().any()
