from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.macro_interactions import run_macro_interaction_diagnostics


def test_macro_interactions_detect_state_dependent_signal_slope(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    months = pd.date_range("2016-01-31", periods=48, freq="ME")
    firms = np.arange(120)
    rng = np.random.default_rng(1378)
    vix_values = np.asarray([12.0 + 4.0 * (idx % 6) for idx in range(len(months))])
    vix_z = (vix_values - vix_values.mean()) / vix_values.std(ddof=0)
    rows = []
    for month_idx, month in enumerate(months):
        vix = float(vix_values[month_idx])
        credit = 0.7 + 0.1 * (month_idx % 3)
        state_multiplier = float(vix_z[month_idx])
        signal = rng.normal(0, 1, len(firms))
        for firm, value in zip(firms, signal):
            ret = (0.001 + 0.006 * state_multiplier) * value + rng.normal(0, 0.01)
            rows.append(
                {
                    "month": month,
                    "gvkey": str(firm),
                    "permno": firm,
                    "novelty_self": value,
                    "innovation_signal": -value,
                    "excess_next_ret": ret,
                    "vix_mean": vix,
                    "credit_spread_baa_aaa": credit,
                    "term_spread_10y2y": 1.0 + 0.01 * month_idx,
                    "log_me": rng.normal(8, 1),
                    "bm": rng.normal(0.6, 0.2),
                }
            )
    pd.DataFrame(rows).to_parquet(processed / "monthly_panel.parquet", index=False)

    manifest = run_macro_interaction_diagnostics(str(tmp_path), min_month_obs=80, quantiles=5)
    interactions = pd.read_parquet(tmp_path / "outputs" / "tables" / "macro_interaction_summary.parquet")
    state_sorts = pd.read_parquet(tmp_path / "outputs" / "tables" / "macro_state_sort_summary.parquet")

    assert manifest["status"] == "ok"
    target = interactions[(interactions["signal"].eq("novelty_self")) & (interactions["state_var"].eq("vix_mean"))].iloc[0]
    assert target["interaction_annualized"] > 0
    assert target["interaction_tstat_hac"] > 2
    sort_target = state_sorts[(state_sorts["signal"].eq("novelty_self")) & (state_sorts["state_var"].eq("vix_mean"))].iloc[0]
    assert sort_target["high_minus_low_annualized"] > 0
