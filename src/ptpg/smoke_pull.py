from __future__ import annotations

from typing import Any

import pandas as pd
import yaml

from .manifest import base_manifest, write_json
from .paths import load_paths
from .wrds_tools import assert_pgpass_safe, raw_sql, relation, wrds_connection


def _load_schema_map(root) -> dict[str, Any]:
    path = root / "configs" / "schema_map.yml"
    if not path.exists():
        raise FileNotFoundError(f"Missing schema map: {path}. Run schema-audit first.")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _sample_table(db: object, schema: str, table: str, limit: int = 5) -> pd.DataFrame:
    sql = f"select * from {relation(schema, table)} limit {int(limit)}"
    return raw_sql(db, sql)


def run_smoke_pull(root: str | None = None, limit: int = 5) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "smoke-pull")
    manifest["pgpass"] = assert_pgpass_safe()
    schema_map = _load_schema_map(paths.root)

    samples: dict[str, dict[str, Any]] = {}
    with wrds_connection() as db:
        current = raw_sql(db, "select current_date as current_date")
        manifest["wrds_current_date"] = str(current.iloc[0, 0])

        for label, candidates in (schema_map.get("candidates") or {}).items():
            if not candidates:
                samples[label] = {"status": "no_candidate"}
                continue
            candidate = candidates[0]
            schema = candidate["schema"]
            table = candidate["table"]
            try:
                df = _sample_table(db, schema, table, limit=limit)
                out = paths.sample_outputs / f"wrds_sample_{label}.csv"
                df.to_csv(out, index=False)
                samples[label] = {
                    "status": "ok",
                    "schema": schema,
                    "table": table,
                    "rows": int(len(df)),
                    "columns": [str(c) for c in df.columns],
                    "output": str(out),
                }
            except Exception as exc:
                samples[label] = {
                    "status": "error",
                    "schema": schema,
                    "table": table,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:500],
                }

    manifest["samples"] = samples
    write_json(paths.manifests / "smoke_pull_manifest.json", manifest)
    return manifest
