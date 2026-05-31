from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .manifest import base_manifest, write_json
from .paths import load_paths, read_yaml
from .wrds_tools import assert_pgpass_safe, quote_literal, raw_sql, wrds_connection


PATENT_HINTS = re.compile(r"pat|invent|assignee|citation|cited|cpc|uspc|class|claim|abstract|grant|appl", re.I)
CRSP_HINTS = re.compile(r"permno|permco|ret|dlret|shrout|prc|vol|cfac|exchcd|shrcd", re.I)
COMP_HINTS = re.compile(r"gvkey|datadate|fyear|rdq|at|ceq|sale|xrd|capx|ib|seq|lt", re.I)
MACRO_HINTS = re.compile(r"date|caldt|series|yield|rate|spread|vix|treasury", re.I)
IBES_HINTS = re.compile(r"ticker|fpedats|analys|estimate|actual|meanest|stdev|numest|ibes", re.I)

CANONICAL_TABLES: dict[str, list[tuple[str, str]]] = {
    "patent_core": [
        ("wrdsapps_patents", "uspatents_meta"),
        ("wrdsapps_patents", "uspatents_citations"),
        ("wrdsapps_patents", "uspatents_gvkey_linking"),
    ],
    "crsp_monthly": [
        ("crsp_a_stock", "msf_v2"),
        ("crsp_a_stock", "stkmthsecuritydata"),
        ("crsp_a_stock", "msf"),
    ],
    "crsp_daily": [
        ("crsp_a_stock", "dsf_v2"),
        ("crsp_a_stock", "stkdlysecuritydata"),
        ("crsp_a_stock", "dsf"),
    ],
    "crsp_names": [
        ("crsp_a_stock", "stocknames_v2"),
        ("crsp_a_stock", "stksecurityinfohist"),
        ("crsp_a_stock", "stocknames"),
        ("crsp_a_stock", "msenames"),
        ("crsp_a_stock", "dsenames"),
    ],
    "crsp_delist": [
        ("crsp_a_stock", "msedelist"),
        ("crsp_a_stock", "dsedelist"),
        ("crsp_a_stock", "stkdelists"),
    ],
    "ccm_link": [
        ("crsp_a_ccm", "ccmxpf_linktable"),
        ("crsp_a_ccm", "ccmxpf_lnkhist"),
        ("crsp_a_ccm", "ccm_lookup"),
    ],
    "compustat": [
        ("comp_na_daily_all", "funda"),
        ("comp_na_daily_all", "fundq"),
        ("comp_na_daily_all", "company"),
        ("comp", "funda"),
        ("comp", "fundq"),
    ],
    "factors": [
        ("ff_all", "fivefactors_monthly"),
        ("ff_all", "factors_monthly"),
        ("ff_all", "fivefactors_daily"),
        ("ff_all", "factors_daily"),
    ],
    "macro_rates": [
        ("frb_all", "rates_monthly"),
        ("frb_all", "rates_daily"),
    ],
    "vix": [
        ("cboe_all", "cboe"),
    ],
    "ibes_attention": [
        ("tr_ibes", "nstatsum_epsus"),
        ("ibes", "nstatsum_epsus"),
        ("tr_ibes", "statsum_epsus"),
        ("ibes", "statsum_epsus"),
    ],
}


def _load_data_source_config(root: Path) -> dict[str, Any]:
    path = root / "configs" / "data_sources.yml"
    return read_yaml(path) if path.exists() else {}


def _schema_filter_sql(schemas: list[str]) -> str:
    return ",".join(quote_literal(s) for s in schemas)


def _select_candidate_schemas(all_schemas: pd.Series, config: dict[str, Any]) -> list[str]:
    wrds_cfg = config.get("wrds", {})
    exact = {str(x).lower() for x in wrds_cfg.get("exact_schemas", [])}
    patterns = [str(x).lower() for x in wrds_cfg.get("schema_patterns", [])]
    selected: list[str] = []
    for schema in sorted(str(s) for s in all_schemas.dropna().unique()):
        low = schema.lower()
        if low in exact or any(p in low for p in patterns):
            selected.append(schema)
    return selected


def _score_table(table: str, columns: list[str], pattern: re.Pattern[str]) -> int:
    text = " ".join([table, *columns])
    return len(pattern.findall(text))


def _candidate_map(tables: pd.DataFrame, columns: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    grouped = (
        columns.groupby(["table_schema", "table_name"])["column_name"]
        .apply(lambda x: [str(v) for v in x.tolist()])
        .to_dict()
    )
    patterns = {
        "patent_core": PATENT_HINTS,
        "crsp_equity": CRSP_HINTS,
        "compustat": COMP_HINTS,
        "macro_rates": MACRO_HINTS,
        "ibes_attention": IBES_HINTS,
    }
    out: dict[str, list[dict[str, Any]]] = {}
    table_set = {(str(r.table_schema), str(r.table_name)) for r in tables.itertuples(index=False)}
    for label, table_refs in CANONICAL_TABLES.items():
        rows: list[dict[str, Any]] = []
        for priority, (schema, table) in enumerate(table_refs):
            if (schema, table) not in table_set:
                continue
            cols = grouped.get((schema, table), [])
            rows.append(
                {
                    "schema": schema,
                    "table": table,
                    "score": int(10_000 - priority),
                    "selection": "canonical",
                    "columns": cols[:120],
                }
            )
        out[label] = rows

    for label, pattern in patterns.items():
        if label in out and out[label]:
            continue
        rows: list[dict[str, Any]] = []
        for _, row in tables.iterrows():
            key = (row["table_schema"], row["table_name"])
            cols = grouped.get(key, [])
            score = _score_table(str(row["table_name"]), cols, pattern)
            if score > 0:
                rows.append(
                    {
                        "schema": str(row["table_schema"]),
                        "table": str(row["table_name"]),
                        "score": int(score),
                        "selection": "pattern",
                        "columns": cols[:80],
                    }
                )
        out[label] = sorted(rows, key=lambda r: (-r["score"], r["schema"], r["table"]))[:50]
    return out


def run_schema_audit(root: str | None = None) -> dict[str, Any]:
    paths = load_paths(root)
    config = _load_data_source_config(paths.root)
    manifest = base_manifest(paths.root, "schema-audit")
    manifest["pgpass"] = assert_pgpass_safe()

    with wrds_connection() as db:
        smoke = raw_sql(db, "select current_date as current_date")
        schemas = raw_sql(
            db,
            "select schema_name from information_schema.schemata order by schema_name",
        )
        schema_names = _select_candidate_schemas(schemas["schema_name"], config)
        if not schema_names:
            raise RuntimeError("No candidate WRDS schemas matched configs/data_sources.yml")

        schema_sql = _schema_filter_sql(schema_names)
        tables = raw_sql(
            db,
            f"""
            select table_schema, table_name, table_type
            from information_schema.tables
            where table_schema in ({schema_sql})
            order by table_schema, table_name
            """,
        )
        columns = raw_sql(
            db,
            f"""
            select table_schema, table_name, column_name, data_type, ordinal_position
            from information_schema.columns
            where table_schema in ({schema_sql})
            order by table_schema, table_name, ordinal_position
            """,
        )

    paths.schema.mkdir(parents=True, exist_ok=True)
    schemas.to_csv(paths.schema / "wrds_visible_schemas.csv", index=False)
    pd.DataFrame({"schema_name": schema_names}).to_csv(paths.schema / "wrds_candidate_schemas.csv", index=False)
    tables.to_csv(paths.schema / "wrds_candidate_tables.csv", index=False)
    columns.to_csv(paths.schema / "wrds_candidate_columns.csv", index=False)

    schema_map = {
        "created_by": "ptpg schema-audit",
        "current_date": str(smoke.iloc[0, 0]),
        "visible_schema_count": int(len(schemas)),
        "candidate_schema_count": int(len(schema_names)),
        "candidate_table_count": int(len(tables)),
        "candidate_column_count": int(len(columns)),
        "candidates": _candidate_map(tables, columns),
    }
    schema_map_path = paths.root / "configs" / "schema_map.yml"
    with schema_map_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(schema_map, fh, sort_keys=False, allow_unicode=False)

    manifest.update(
        {
            "visible_schema_count": int(len(schemas)),
            "candidate_schema_count": int(len(schema_names)),
            "candidate_table_count": int(len(tables)),
            "candidate_column_count": int(len(columns)),
            "outputs": {
                "schema_map": str(schema_map_path),
                "visible_schemas": str(paths.schema / "wrds_visible_schemas.csv"),
                "candidate_tables": str(paths.schema / "wrds_candidate_tables.csv"),
                "candidate_columns": str(paths.schema / "wrds_candidate_columns.csv"),
            },
        }
    )
    write_json(paths.manifests / "schema_audit_manifest.json", manifest)
    return manifest
