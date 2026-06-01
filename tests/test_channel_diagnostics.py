from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ptpg.channel_diagnostics import run_channel_diagnostics


def test_channel_diagnostics_detects_high_rd_interaction(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)

    rng = np.random.default_rng(1378)
    months = pd.date_range("2015-01-31", periods=72, freq="ME")
    rows = []
    for month_idx, month in enumerate(months):
        for firm_idx in range(140):
            signal = (firm_idx - 70) / 70 + 0.05 * np.sin(month_idx / 4)
            high_rd = firm_idx % 2 == 0
            rd_to_assets = 0.20 if high_rd else 0.01
            analyst_coverage = 2.0 if high_rd else 8.0
            intangible_gap_proxy = 1.0 if high_rd else -0.2
            ret = 0.002 + (0.012 if high_rd else 0.002) * signal + rng.normal(0, 0.001)
            rows.append(
                {
                    "month": month,
                    "gvkey": f"{firm_idx:06d}",
                    "permno": firm_idx,
                    "novelty_self": signal,
                    "innovation_signal": signal * 0.5,
                    "rd_to_assets": rd_to_assets,
                    "analyst_coverage": analyst_coverage,
                    "intangible_gap_proxy": intangible_gap_proxy,
                    "excess_next_ret": ret,
                }
            )
    pd.DataFrame(rows).to_parquet(processed / "monthly_panel.parquet", index=False)

    manifest = run_channel_diagnostics(str(tmp_path), min_month_obs=40, quantiles=5)
    spreads = pd.read_parquet(tmp_path / "outputs" / "tables" / "channel_spread_summary.parquet")
    interactions = pd.read_parquet(tmp_path / "outputs" / "tables" / "channel_interaction_summary.parquet")

    assert manifest["status"] == "ok"
    assert not spreads.empty
    assert not interactions.empty
    rd = spreads[(spreads["signal"].eq("novelty_self")) & (spreads["channel"].eq("high_rd"))].iloc[0]
    assert rd["diff_annualized"] > 0
    interaction = interactions[
        (interactions["signal"].eq("novelty_self"))
        & (interactions["channel"].eq("high_rd"))
        & (interactions["term"].eq("signal_x_channel"))
    ].iloc[0]
    assert interaction["annualized_coef"] > 0
