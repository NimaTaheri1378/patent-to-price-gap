from __future__ import annotations

import json

import numpy as np

from ptpg.manifest import write_json


def test_write_json_replaces_nonfinite_numbers(tmp_path):
    path = tmp_path / "manifest.json"
    write_json(path, {"ok": 1, "bad": np.nan, "nested": [np.inf, -np.inf]})

    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text
    assert "Infinity" not in text
    assert json.loads(text) == {"bad": None, "nested": [None, None], "ok": 1}
