from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptpg.dashboard import run_build_dashboard


def test_build_dashboard_writes_public_html(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    tables = tmp_path / "outputs" / "tables"
    processed = tmp_path / "data" / "processed"
    tables.mkdir(parents=True)
    processed.mkdir(parents=True)

    pd.DataFrame(
        {
            "label": ["Innovation signal", "Self novelty"],
            "mean_ic": [-0.01, 0.02],
        }
    ).to_parquet(tables / "signal_rank_ic_summary.parquet", index=False)
    pd.DataFrame(
        {
            "label": ["Self novelty"],
            "observed_annualized": [0.02],
            "ci5_annualized": [-0.01],
            "ci95_annualized": [0.04],
            "n_months": [36],
        }
    ).to_parquet(tables / "bootstrap_signal_summary.parquet", index=False)
    pd.DataFrame(
        {
            "label": ["Self novelty"],
            "observed_annualized": [0.02],
            "placebo_mean_annualized": [0.0],
            "placebo_ci5_annualized": [-0.02],
            "placebo_ci95_annualized": [0.02],
            "n_months": [36],
        }
    ).to_parquet(tables / "placebo_signal_summary.parquet", index=False)
    pd.DataFrame(
        {
            "label": ["Self novelty", "Self novelty"],
            "spec": ["all", "delay_1m"],
            "mean_annualized": [0.02, 0.03],
        }
    ).to_parquet(tables / "robustness_summary.parquet", index=False)
    pd.DataFrame(
        {
            "signal": ["novelty_self", "novelty_self"],
            "label": ["Self novelty", "Self novelty"],
            "subperiod": ["2020-2021", "2022-2023"],
            "mean_annualized": [0.01, 0.02],
            "tstat_hac": [0.5, 1.0],
            "n_months": [24, 24],
        }
    ).to_parquet(tables / "subperiod_signal_summary.parquet", index=False)

    panel_rows = []
    for month in pd.date_range("2020-01-31", periods=36, freq="ME"):
        for i in range(80):
            panel_rows.append(
                {
                    "month": month,
                    "siccd": 3500 + (i % 2) * 100,
                    "novelty_self": i / 80,
                    "excess_next_ret": i / 10000,
                }
            )
    pd.DataFrame(panel_rows).to_parquet(processed / "monthly_panel_enriched.parquet", index=False)

    manifest = run_build_dashboard(str(tmp_path))
    html = (tmp_path / "docs" / "dashboard.html").read_text(encoding="utf-8")

    assert manifest["status"] == "ok"
    assert "Patent-to-Price Gap Dashboard" in html
    assert "Industry View" in html
    assert "Subperiod Slider" in html
    assert "sliders" in html
    assert "plotly" in html.lower()
