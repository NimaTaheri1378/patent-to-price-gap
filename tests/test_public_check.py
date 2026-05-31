from __future__ import annotations

from pathlib import Path

from ptpg.public_check import run_public_check


def test_public_check_clean_tmp_project(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "paths.yml").write_text("subdirs: {}\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("clean project\n", encoding="utf-8")
    result = run_public_check(str(tmp_path))
    assert result["finding_count"] == 0
