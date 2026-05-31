from __future__ import annotations

from pathlib import Path


def test_forward_citations_not_in_point_in_time_signal() -> None:
    source = Path("src/ptpg/build_panels.py").read_text(encoding="utf-8")
    signal_block = source.split("linked[\"grant_value_proxy\"]", maxsplit=1)[1].split("linked[\"science_link_proxy\"]", maxsplit=1)[0]
    assert "forward_cites" not in signal_block
