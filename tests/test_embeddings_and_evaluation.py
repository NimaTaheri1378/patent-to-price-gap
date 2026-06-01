from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptpg.embeddings import run_embed_patents
from ptpg.evaluation import run_evaluate_portfolios


def test_embed_patents_hash_fallback_writes_vectors(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    interim = tmp_path / "data" / "interim"
    interim.mkdir(parents=True)
    pd.DataFrame(
        {
            "patnum": ["1", "2"],
            "patent_date": ["2019-01-01", "2019-02-01"],
            "patent_title": ["battery separator", "robotic sensor"],
            "patent_abstract": ["porous membrane for cells", "vision sensor control"],
            "cpc_group": ["H01M", "G05D"],
            "source": ["test", "test"],
        }
    ).to_parquet(interim / "patent_text.parquet", index=False)

    manifest = run_embed_patents(
        str(tmp_path),
        model_name="missing/local/model",
        batch_size=2,
        hash_fallback_features=32,
        allow_hash_fallback=True,
    )
    out = pd.read_parquet(tmp_path / "data" / "processed" / "patent_embeddings.parquet")

    assert manifest["status"] == "ok"
    assert manifest["hash_fallback_used"] is True
    assert out["embedding_dim"].iloc[0] == 32
    assert len(out["embedding"].iloc[0]) == 32


def test_evaluate_portfolios_cost_frontier(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    rows = []
    for month in pd.date_range("2020-01-31", periods=36, freq="ME"):
        for i in range(80):
            rows.append(
                {
                    "month": month,
                    "gvkey": f"{i:06d}",
                    "permno": i,
                    "innovation_signal": i,
                    "excess_next_ret": (i / 80 - 0.5) * 0.02,
                    "mktrf": 0.0,
                    "smb": 0.0,
                    "hml": 0.0,
                    "rmw": 0.0,
                    "cma": 0.0,
                    "umd": 0.0,
                }
            )
    pd.DataFrame(rows).to_parquet(processed / "monthly_panel.parquet", index=False)

    manifest = run_evaluate_portfolios(str(tmp_path), cost_bps=[10, 25])
    cost = pd.read_parquet(tmp_path / "outputs" / "tables" / "transaction_cost_frontier.parquet")

    assert manifest["status"] == "ok"
    assert set(cost["cost_bps_one_way"]) == {10, 25}
    assert cost.loc[cost["cost_bps_one_way"] == 25, "mean_net"].iloc[0] < cost.loc[cost["cost_bps_one_way"] == 10, "mean_net"].iloc[0]
