from __future__ import annotations

import json
from pathlib import Path

from ptpg import odp_download
from ptpg.odp_download import run_download_odp_product


def test_odp_download_requires_env_key_without_logging_secret(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    monkeypatch.delenv("USPTO_ODP_API_KEY", raising=False)

    manifest = run_download_odp_product(str(tmp_path), max_files=1)

    assert manifest["status"] == "missing_api_key"
    assert manifest["env_var"] == "USPTO_ODP_API_KEY"


def test_odp_download_filters_by_include_pattern(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    monkeypatch.setenv("USPTO_ODP_API_KEY", "not-a-real-key")

    def fake_request_json(url: str, credential: str):
        assert credential == "not-a-real-key"
        return {
            "files": [
                {"downloadUrl": "https://example.test/g_patent.tsv.zip"},
                {"downloadUrl": "https://example.test/g_patent_abstract.tsv.zip"},
                {"downloadUrl": "https://example.test/g_cpc_current.tsv.zip"},
                {"downloadUrl": "https://example.test/g_unneeded.tsv.zip"},
            ]
        }

    def fake_download_file(url: str, out: Path, credential: str):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x")
        return {"path": str(out), "bytes": 1, "sha256": "fake"}

    monkeypatch.setattr(odp_download, "_request_json", fake_request_json)
    monkeypatch.setattr(odp_download, "_download_file", fake_download_file)

    manifest = run_download_odp_product(
        str(tmp_path),
        include_pattern=r"g_(patent|patent_abstract|cpc_current)\.tsv\.zip",
    )

    assert manifest["status"] == "ok"
    assert manifest["file_count"] == 3
    assert manifest["download_count"] == 3
    assert "not-a-real-key" not in json.dumps(manifest)
