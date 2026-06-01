from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptpg.implementation_strategies import run_implementation_strategy_diagnostics


def test_implementation_strategy_diagnostics_reports_top_decile_edge(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    predictions = tmp_path / "outputs" / "predictions"
    processed.mkdir(parents=True)
    predictions.mkdir(parents=True)

    months = pd.date_range("2020-01-31", periods=36, freq="ME")
    pred_rows = []
    factor_rows = []
    for month_index, month in enumerate(months):
        market = 0.01 if month_index % 3 else -0.005
        factor_rows.append({"month": month, "mktrf": market, "smb": 0.0, "hml": 0.0, "rmw": 0.0, "cma": 0.0, "umd": 0.0})
        for i in range(150):
            signal = (i - 75) / 75
            ret = market + 0.018 * signal
            for feature_group, multiplier in [("semantic_patent", 1.0), ("controls_only", 0.25)]:
                pred_rows.append(
                    {
                        "gvkey": f"{i:06d}",
                        "permno": str(10_000 + i),
                        "month": month,
                        "model": "lightgbm",
                        "feature_group": feature_group,
                        "prediction": signal * multiplier,
                        "excess_next_ret": ret,
                    }
                )

    pd.DataFrame(pred_rows).to_parquet(predictions / "feature_ablation_predictions.parquet", index=False)
    pd.DataFrame(factor_rows).to_parquet(processed / "monthly_panel_enriched.parquet", index=False)

    manifest = run_implementation_strategy_diagnostics(
        str(tmp_path),
        quantiles="10,5",
        min_month_obs=100,
        cost_bps=1,
        min_alpha_months=12,
    )
    summary = pd.read_parquet(tmp_path / "outputs" / "tables" / "implementation_strategy_summary.parquet")
    alphas = pd.read_parquet(tmp_path / "outputs" / "tables" / "implementation_strategy_alphas.parquet")

    assert manifest["status"] == "ok"
    assert manifest["headline_patent_q10"]
    assert {5, 10}.issubset(set(summary["quantiles"]))
    semantic = summary[(summary["model"].eq("lightgbm")) & (summary["feature_group"].eq("semantic_patent")) & (summary["quantiles"].eq(10))].iloc[0]
    assert float(semantic["top_net_minus_benchmark_annualized"]) > 0
    assert float(semantic["net_high_low_annualized"]) > float(semantic["top_net_minus_benchmark_annualized"])
    assert not alphas.empty
