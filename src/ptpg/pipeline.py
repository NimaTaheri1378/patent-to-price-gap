from __future__ import annotations

from .manifest import base_manifest, write_json
from .paths import load_paths


def write_stage_placeholder(stage: str, root: str | None = None) -> dict:
    """Record an auditable stage placeholder until schema-specific code is generated."""
    paths = load_paths(root)
    manifest = base_manifest(paths.root, stage)
    manifest["status"] = "blocked_until_schema_audit_review"
    manifest["reason"] = "This stage depends on confirmed WRDS table and column names."
    out = paths.manifests / f"{stage.replace('-', '_')}_manifest.json"
    write_json(out, manifest)
    return manifest
