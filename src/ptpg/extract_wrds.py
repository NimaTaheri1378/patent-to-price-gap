from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .manifest import base_manifest, file_sha256, write_json
from .paths import load_paths
from .wrds_tools import raw_sql, relation, wrds_connection


FF25_BASES = [f"s{i}b{j}" for i in range(1, 6) for j in range(1, 6)]
FF25_COLUMNS = (
    [f"{base}_vwret" for base in FF25_BASES]
    + [f"{base}_ewret" for base in FF25_BASES]
    + [f"{base}_nfirms" for base in FF25_BASES]
    + [f"{base}_msize" for base in FF25_BASES]
    + [f"{base}_level" for base in FF25_BASES]
    + ["year", "month", "date"]
)


@dataclass(frozen=True)
class ExtractTask:
    label: str
    schema: str
    table: str
    date_col: str | None
    columns: list[str]
    start: str | None = None
    end: str | None = None
    where: str | None = None


DEFAULT_TASKS: list[ExtractTask] = [
    ExtractTask(
        "patents_meta",
        "wrdsapps_patents",
        "uspatents_meta",
        "grantdate",
        [
            "patnum",
            "patnum_kpss",
            "ptype",
            "grantdate",
            "appldate",
            "applnum",
            "ee_number",
            "ee_name",
            "ee_role",
            "ee_role_desc",
            "ee_country",
            "ee_state",
            "ee_city",
            "backward_cites",
            "forward_cites",
        ],
        "2011-01-01",
        "2019-12-31",
    ),
    ExtractTask(
        "patents_gvkey_linking",
        "wrdsapps_patents",
        "uspatents_gvkey_linking",
        None,
        ["patnum", "gvkey", "link_bdate", "initial_assign", "subsidiary_flag", "wrds_score", "multi_names_flag"],
    ),
    ExtractTask(
        "patents_citations",
        "wrdsapps_patents",
        "uspatents_citations",
        "grantdate",
        ["patnum", "grantdate", "cited_patnum", "cited_pat_gdate", "cited_pat_country", "cite_type", "cite_sequence"],
        "2011-01-01",
        "2019-12-31",
    ),
    ExtractTask(
        "crsp_monthly",
        "crsp_a_stock",
        "msf_v2",
        "mthcaldt",
        [
            "permno",
            "permco",
            "siccd",
            "yyyymm",
            "mthcaldt",
            "mthprc",
            "mthcap",
            "mthret",
            "mthretx",
            "mthvol",
            "cusip",
            "ticker",
            "issuernm",
            "usincflg",
            "issuertype",
            "securitytype",
            "securitysubtype",
            "sharetype",
            "primaryexch",
            "tradingstatusflg",
            "conditionaltype",
            "shrout",
        ],
        "1989-01-01",
        "2026-12-31",
    ),
    ExtractTask(
        "crsp_daily",
        "crsp_a_stock",
        "dsf_v2",
        "dlycaldt",
        [
            "permno",
            "permco",
            "dlycaldt",
            "dlyprc",
            "dlycap",
            "dlyret",
            "dlyretx",
            "dlyvol",
            "dlyclose",
            "dlyopen",
            "cusip",
            "ticker",
            "shrout",
        ],
        "1989-01-01",
        "2026-12-31",
    ),
    ExtractTask(
        "crsp_names",
        "crsp_a_stock",
        "stocknames_v2",
        None,
        [
            "permno",
            "permco",
            "namedt",
            "nameenddt",
            "securitybegdt",
            "securityenddt",
            "cusip",
            "cusip9",
            "ticker",
            "issuernm",
            "primaryexch",
            "conditionaltype",
            "tradingstatusflg",
            "sharetype",
            "securitytype",
            "securitysubtype",
            "usincflg",
            "issuertype",
            "siccd",
        ],
    ),
    ExtractTask(
        "ccm_link",
        "crsp_a_ccm",
        "ccmxpf_linktable",
        None,
        ["gvkey", "linkprim", "liid", "linktype", "lpermno", "lpermco", "usedflag", "linkdt", "linkenddt"],
    ),
    ExtractTask(
        "comp_funda",
        "comp_na_daily_all",
        "funda",
        "datadate",
        [
            "gvkey",
            "datadate",
            "fyear",
            "fyr",
            "indfmt",
            "consol",
            "popsrc",
            "datafmt",
            "tic",
            "cusip",
            "conm",
            "at",
            "ceq",
            "seq",
            "lt",
            "sale",
            "revt",
            "xrd",
            "capx",
            "ib",
            "oibdp",
            "ni",
            "csho",
            "prcc_f",
            "mkvalt",
            "dltt",
            "dlc",
            "che",
            "intan",
            "ppegt",
            "ppent",
            "costat",
        ],
        "1982-01-01",
        "2026-12-31",
        "indfmt='INDL' and consol='C' and popsrc='D' and datafmt='STD'",
    ),
    ExtractTask(
        "ff_fivefactors_monthly",
        "ff_all",
        "fivefactors_monthly",
        "date",
        ["date", "mktrf", "smb", "hml", "rmw", "cma", "rf", "umd", "year", "month", "dateff"],
        "1989-01-01",
        "2026-12-31",
    ),
    ExtractTask(
        "ff_portfolios25",
        "ff_all",
        "portfolios25",
        "date",
        FF25_COLUMNS,
        "1989-01-01",
        "2026-12-31",
    ),
    ExtractTask(
        "frb_rates_monthly",
        "frb_all",
        "rates_monthly",
        "date",
        ["date", "gs2", "gs5", "gs10", "fii5", "fii10", "baa", "aaa", "fedfunds", "reaintratrearat10y"],
        "1989-01-01",
        "2026-12-31",
    ),
    ExtractTask(
        "cboe_vix_daily",
        "cboe_all",
        "cboe",
        "date",
        ["date", "vix", "vixo", "vixh", "vixl", "vxo"],
        "1989-01-01",
        "2026-12-31",
    ),
    ExtractTask(
        "ibes_eps_summary",
        "tr_ibes",
        "nstatsum_epsus",
        "statpers",
        ["ticker", "cusip", "oftic", "cname", "statpers", "measure", "fiscalp", "fpi", "numest", "meanest", "stdev", "actual", "fpedats"],
        "1989-01-01",
        "2026-12-31",
        "measure='EPS'",
    ),
]


def _sql(task: ExtractTask, start: str | None, end: str | None, limit: int | None) -> str:
    cols = ", ".join(task.columns)
    clauses: list[str] = []
    if task.date_col and start:
        clauses.append(f"{task.date_col} >= '{start}'")
    if task.date_col and end:
        clauses.append(f"{task.date_col} <= '{end}'")
    if task.where:
        clauses.append(f"({task.where})")
    where = " where " + " and ".join(clauses) if clauses else ""
    limit_sql = f" limit {int(limit)}" if limit else ""
    return f"select {cols} from {relation(task.schema, task.table)}{where}{limit_sql}"


def _year_bounds(year: int) -> tuple[str, str]:
    return f"{year}-01-01", f"{year}-12-31"


def _write_parquet(df: pd.DataFrame, path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return {"path": str(path), "rows": int(len(df)), "sha256": file_sha256(path)}


def run_extract_test_assets(
    root: str | None = None,
    start_year: int = 1989,
    end_year: int = 2026,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "extract-test-assets")
    task = next(t for t in DEFAULT_TASKS if t.label == "ff_portfolios25")
    start = f"{max(start_year, int((task.start or str(start_year))[:4]))}-01-01"
    end = f"{min(end_year, int((task.end or str(end_year))[:4]))}-12-31"
    with wrds_connection() as db:
        df = raw_sql(db, _sql(task, start, end, None))
    out = paths.raw / "wrds" / task.label / "part.parquet"
    rec = _write_parquet(df, out)
    rec.update({"label": task.label, "schema": task.schema, "table": task.table, "start": start, "end": end})
    manifest.update(
        {
            "status": "ok",
            "start_year": int(start_year),
            "end_year": int(end_year),
            "outputs": [rec],
        }
    )
    write_json(paths.manifests / "extract_test_assets_manifest.json", manifest)
    return manifest


def run_extract_wrds(
    root: str | None = None,
    mode: str = "smoke",
    start_year: int = 1982,
    end_year: int = 2026,
    limit: int | None = None,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, f"extract-wrds-{mode}")
    outputs: list[dict[str, Any]] = []

    if mode not in {"smoke", "full"}:
        raise ValueError("mode must be smoke or full")

    with wrds_connection() as db:
        for task in DEFAULT_TASKS:
            task_start = max(start_year, int((task.start or f"{start_year}-01-01")[:4]))
            task_end = min(end_year, int((task.end or f"{end_year}-12-31")[:4]))
            if task.date_col:
                years = [task_start] if mode == "smoke" else list(range(task_start, task_end + 1))
                for year in years:
                    start, end = _year_bounds(year)
                    sql = _sql(task, start, end, limit if mode == "smoke" else None)
                    df = raw_sql(db, sql)
                    out = paths.raw / "wrds" / task.label / f"year={year}" / "part.parquet"
                    rec = _write_parquet(df, out)
                    rec.update({"label": task.label, "year": year, "schema": task.schema, "table": task.table})
                    outputs.append(rec)
            else:
                sql = _sql(task, None, None, limit if mode == "smoke" else None)
                df = raw_sql(db, sql)
                out = paths.raw / "wrds" / task.label / "part.parquet"
                rec = _write_parquet(df, out)
                rec.update({"label": task.label, "schema": task.schema, "table": task.table})
                outputs.append(rec)

    manifest["mode"] = mode
    manifest["start_year"] = start_year
    manifest["end_year"] = end_year
    manifest["outputs"] = outputs
    write_json(paths.manifests / f"extract_wrds_{mode}_manifest.json", manifest)
    pd.DataFrame(outputs).to_csv(paths.manifests / f"extract_wrds_{mode}_files.csv", index=False)
    return manifest
