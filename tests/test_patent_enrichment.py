from __future__ import annotations

from pathlib import Path

import pandas as pd

from ptpg.patent_enrichment import normalize_patnum, run_enrich_patents


def test_normalize_patnum_strips_wrds_leading_zeroes() -> None:
    assert normalize_patnum("09986419") == "9986419"
    assert normalize_patnum("US010000001") == "10000001"


def test_bulk_patent_enrichment_normalizes_external_tables(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    raw = tmp_path / "data" / "raw" / "wrds"
    (raw / "patents_meta" / "year=2019").mkdir(parents=True)
    (raw / "patents_gvkey_linking").mkdir(parents=True)
    pd.DataFrame(
        {
            "patnum": ["US10000001", "10000002"],
            "grantdate": ["2019-01-01", "2019-02-01"],
            "backward_cites": [4, 1],
            "forward_cites": [10, 2],
        }
    ).to_parquet(raw / "patents_meta" / "year=2019" / "part.parquet", index=False)
    pd.DataFrame({"patnum": ["10000001", "10000002"], "gvkey": ["001000", "001001"]}).to_parquet(
        raw / "patents_gvkey_linking" / "part.parquet",
        index=False,
    )
    external = tmp_path / "data" / "external" / "patentsview"
    external.mkdir(parents=True)
    (external / "g_patent.tsv").write_text(
        "patent_id\tpatent_date\tpatent_title\tpatent_abstract\n"
        "10000001\t2019-01-01\tHydrogen catalyst\tA catalyst for efficient hydrogen production.\n"
        "99999999\t2019-01-01\tIgnore me\tOutside candidate set.\n",
        encoding="utf-8",
    )
    (external / "g_cpc_current.tsv").write_text(
        "patent_id\tcpc_group_id\n10000001\tC01B3/00\n10000001\tC01B2203/00\n",
        encoding="utf-8",
    )

    manifest = run_enrich_patents(str(tmp_path), mode="bulk", max_patents=10)
    text = pd.read_parquet(tmp_path / "data" / "interim" / "patent_text.parquet")

    assert manifest["status"] == "ok"
    assert len(text) == 1
    assert text.loc[0, "patnum"] == "10000001"
    assert "Hydrogen catalyst" in text.loc[0, "patent_title"]
    assert "C01B3/00" in text.loc[0, "cpc_group"]


def test_uspto_xml_enrichment_extracts_title_abstract_and_cpc(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    raw = tmp_path / "data" / "raw" / "wrds"
    (raw / "patents_meta" / "year=2019").mkdir(parents=True)
    (raw / "patents_gvkey_linking").mkdir(parents=True)
    pd.DataFrame(
        {
            "patnum": ["1234567"],
            "grantdate": ["2019-01-01"],
            "backward_cites": [2],
            "forward_cites": [5],
        }
    ).to_parquet(raw / "patents_meta" / "year=2019" / "part.parquet", index=False)
    pd.DataFrame({"patnum": ["1234567"], "gvkey": ["001000"]}).to_parquet(
        raw / "patents_gvkey_linking" / "part.parquet",
        index=False,
    )
    external = tmp_path / "data" / "external" / "uspto"
    external.mkdir(parents=True)
    (external / "ipg_sample.xml").write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<us-patent-grant>
  <publication-reference><document-id><doc-number>1234567</doc-number><date>20190101</date></document-id></publication-reference>
  <invention-title>Adaptive wafer inspection</invention-title>
  <classifications-cpc><classification-cpc><section>G</section><class>01</class><subclass>N</subclass><main-group>21</main-group><subgroup>95</subgroup></classification-cpc></classifications-cpc>
  <abstract><p>A system for adaptive inspection of semiconductor wafers.</p></abstract>
</us-patent-grant>
""",
        encoding="utf-8",
    )

    manifest = run_enrich_patents(str(tmp_path), mode="bulk", max_patents=10)
    text = pd.read_parquet(tmp_path / "data" / "interim" / "patent_text.parquet")

    assert manifest["status"] == "ok"
    assert text.loc[0, "patent_title"] == "Adaptive wafer inspection"
    assert "semiconductor wafers" in text.loc[0, "patent_abstract"]
    assert "G01N21/95" in text.loc[0, "cpc_group"]
