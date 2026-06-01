from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from numbers import Integral, Real
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def git_sha(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def base_manifest(root: Path, command: str) -> dict[str, Any]:
    return {
        "command": command,
        "created_utc": utc_now(),
        "root": str(root),
        "git_sha": git_sha(root),
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "pid": os.getpid(),
    }


def write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    def clean(value):
        if isinstance(value, dict):
            return {str(key): clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, Integral):
            return int(value)
        if isinstance(value, Real):
            numeric = float(value)
            return numeric if math.isfinite(numeric) else None
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(clean(payload), fh, indent=2, sort_keys=True, default=str, allow_nan=False)
        fh.write("\n")
