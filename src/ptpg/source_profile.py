from __future__ import annotations

from typing import Any

import pandas as pd
import yaml

from .manifest import base_manifest, write_json
from .paths import load_paths
from .wrds_tools import raw_sql, relation, wrds_connection


DATE_COLUMNS = {
    "patent_core": {"uspatents_meta": "grantdate", "uspatents_citations": "grantdate"},
    "crsp_monthly": {"msf_v2": "mthcaldt", "stkmthsecuritydata": "mthcaldt", "msf": "date"},
    "crsp_daily": {"dsf_v2": "dlycaldt", "stkdlysecuritydata": "dlycaldt", "dsf": "date"},
    "compustat": {"funda": "datadate", "fundq": "datadate"},
    "factors": {"fivefactors_monthly": "date", "factors_monthly": "date"},
    "macro_rates": {"rates_monthly": "date", "rates_daily": "date"},
    "vix": {"cboe": "date"},
    "ibes_attention": {"nstatsum_epsus": "statpers", "statsum_epsus": "statpers"},
}


def _schema_map(root) -> dict[str, Any]:
    with (root / "configs" / "schema_map.yml").open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _date_col(label: str, table: str, columns: list[str]) -> str | None:
    configured = DATE_COLUMNS.get(label, {}).get(table)
    if configured and configured in columns:
        return configured
    for name in ("grantdate", "mthcaldt", "dlycaldt", "datadate", "statpers", "date", "linkdt"):
        if name in columns:
            return name
    return None


def _profile_sql(schema: str, table: str, date_col: str | None) -> str:
    rel = relation(schema, table)
    if date_col:
        return f"select count(*) as n_rows, min({date_col}) as min_date, max({date_col}) as max_date from {rel}"
    return f"select count(*) as n_rows from {rel}"


def run_source_profile(root: str | None = None) -> dict[str, Any]:
    paths = load_paths(root)
    schema_map = _schema_map(paths.root)
    manifest = base_manifest(paths.root, "profile-sources")
    rows: list[dict[str, Any]] = []

    with wrds_connection() as db:
        for label, candidates in (schema_map.get("candidates") or {}).items():
            for candidate in candidates[:3]:
                schema = candidate["schema"]
                table = candidate["table"]
                columns = [str(c) for c in candidate.get("columns", [])]
                date_col = _date_col(label, table, columns)
                try:
                    df = raw_sql(db, _profile_sql(schema, table, date_col))
                    rec = df.iloc[0].to_dict()
                    rows.append(
                        {
                            "label": label,
                            "schema": schema,
                            "table": table,
                            "date_col": date_col,
                            "status": "ok",
                            **rec,
                        }
                    )
                except Exception as exc:
                    rows.append(
                        {
                            "label": label,
                            "schema": schema,
                            "table": table,
                            "date_col": date_col,
                            "status": "error",
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:500],
                        }
                    )

    out = paths.manifests / "source_profile.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    manifest["profile"] = rows
    manifest["output"] = str(out)
    write_json(paths.manifests / "source_profile_manifest.json", manifest)
    return manifest
