from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from .manifest import base_manifest, write_json
from .paths import load_paths


SECRET_PATTERNS = {
    "fred_like_key": re.compile(r"\b[a-f0-9]{32}\b", re.I),
    "bea_like_uuid": re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I),
    "generic_api_assignment": re.compile(r"(?i)\b(api[_-]?key|password|secret|token)\s*[:=]\s*['\"]?[^'\"\s]{8,}"),
    "pgpass_line": re.compile(r"wrds[-\w.]*:\d+:[^:]+:[^:]+:[^:\s]+", re.I),
}

SKIP_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "data/raw",
    "data/interim",
    "data/processed",
    "data/external",
    "data/models",
    "logs",
    "outputs",
    "scratch",
}

SKIP_FILES = {
    ("data", "manifests", "public_check_manifest.json"),
}

BINARY_EXTENSIONS = {
    ".parquet",
    ".feather",
    ".pkl",
    ".joblib",
    ".pt",
    ".pth",
    ".ckpt",
    ".png",
    ".jpg",
    ".jpeg",
    ".pdf",
}


def _iter_files(root: Path) -> Iterable[Path]:
    skip_parts = {tuple(Path(d).parts) for d in SKIP_DIRS}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(rel_parts[: len(parts)] == parts for parts in skip_parts):
            continue
        if rel_parts in SKIP_FILES:
            continue
        if path.suffix.lower() in BINARY_EXTENSIONS:
            continue
        yield path


def run_public_check(root: str | None = None) -> dict:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "public-check")
    findings: list[dict[str, str | int]] = []
    for path in _iter_files(paths.root):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for name, pattern in SECRET_PATTERNS.items():
            for match in pattern.finditer(text):
                findings.append(
                    {
                        "file": str(path.relative_to(paths.root)),
                        "pattern": name,
                        "line": text[: match.start()].count("\n") + 1,
                    }
                )
    manifest["finding_count"] = len(findings)
    manifest["findings"] = findings
    write_json(paths.manifests / "public_check_manifest.json", manifest)
    if findings:
        raise RuntimeError(f"Public-safety check found {len(findings)} possible secret(s)")
    return manifest
