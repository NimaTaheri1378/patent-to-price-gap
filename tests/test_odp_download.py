from __future__ import annotations

from pathlib import Path

from ptpg.odp_download import run_download_odp_product


def test_odp_download_requires_env_key_without_logging_secret(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    monkeypatch.delenv("USPTO_ODP_API_KEY", raising=False)

    manifest = run_download_odp_product(str(tmp_path), max_files=1)

    assert manifest["status"] == "missing_api_key"
    assert manifest["env_var"] == "USPTO_ODP_API_KEY"
