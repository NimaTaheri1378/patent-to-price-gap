from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    manifests: Path
    schema: Path
    raw: Path
    interim: Path
    processed: Path
    external: Path
    models: Path
    sample_outputs: Path
    logs: Path
    outputs: Path

    def ensure(self) -> None:
        for path in (
            self.manifests,
            self.schema,
            self.raw,
            self.interim,
            self.processed,
            self.external,
            self.models,
            self.sample_outputs,
            self.logs,
            self.outputs,
        ):
            path.mkdir(parents=True, exist_ok=True)


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping in {path}")
    return loaded


def load_paths(root: str | os.PathLike[str] | None = None) -> ProjectPaths:
    project_root = Path(root or os.environ.get("PTPG_ROOT") or ".").expanduser().resolve()
    config_path = project_root / "configs" / "paths.yml"
    config = read_yaml(config_path) if config_path.exists() else {}
    subdirs = config.get("subdirs", {})

    def p(key: str, default: str) -> Path:
        return project_root / str(subdirs.get(key, default))

    paths = ProjectPaths(
        root=project_root,
        manifests=p("manifests", "data/manifests"),
        schema=p("schema", "data/schema"),
        raw=p("raw", "data/raw"),
        interim=p("interim", "data/interim"),
        processed=p("processed", "data/processed"),
        external=p("external", "data/external"),
        models=p("models", "data/models"),
        sample_outputs=p("sample_outputs", "data/sample_outputs"),
        logs=p("logs", "logs"),
        outputs=p("outputs", "outputs"),
    )
    paths.ensure()
    return paths
