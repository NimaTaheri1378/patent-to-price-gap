from __future__ import annotations

import json
import re
import tarfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .data_io import read_dataset, to_numeric, write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


TEXT_COLUMNS = ["patnum", "patent_date", "patent_title", "patent_abstract", "cpc_group", "source"]
PATENT_ID_CANDIDATES = ["patnum", "patent_number", "patent_id", "patent"]
TITLE_CANDIDATES = ["patent_title", "invention_title", "title", "inventiontitle"]
ABSTRACT_CANDIDATES = ["patent_abstract", "abstract", "abstract_text", "abstracttext"]
DATE_CANDIDATES = ["patent_date", "date", "grant_date", "grantdate"]
CPC_CANDIDATES = [
    "cpc_current_group_id",
    "cpc_group_id",
    "cpc_group",
    "cpc_subgroup_id",
    "cpc_subsection_id",
    "cpc_section",
]


@dataclass(frozen=True)
class ExternalTable:
    path: Path
    member: str | None = None

    @property
    def name(self) -> str:
        return f"{self.path.name}:{self.member}" if self.member else self.path.name


def normalize_patnum(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    text = text.replace(",", "").replace(" ", "")
    if text.upper().startswith("US"):
        text = text[2:]
    if text.isdigit():
        text = text.lstrip("0") or "0"
    return text or None


def _first_present(columns: Iterable[str], candidates: list[str]) -> str | None:
    lower = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return str(lower[cand.lower()])
    return None


def _series_or_empty(df: pd.DataFrame, col: str | None) -> pd.Series:
    if col and col in df.columns:
        return df[col].astype("string")
    return pd.Series([pd.NA] * len(df), index=df.index, dtype="string")


def _concat_unique(values: pd.Series) -> str | None:
    out: list[str] = []
    for value in values.dropna().astype(str):
        for part in value.replace("|", ";").split(";"):
            part = part.strip()
            if part and part not in out:
                out.append(part)
    return ";".join(out[:12]) if out else None


def _coalesce(values: pd.Series) -> str | None:
    for value in values.dropna().astype(str):
        value = value.strip()
        if value:
            return value
    return None


def _normalize_external_chunk(chunk: pd.DataFrame, source: str, wanted: set[str]) -> pd.DataFrame:
    pat_col = _first_present(chunk.columns, PATENT_ID_CANDIDATES)
    if pat_col is None:
        return pd.DataFrame(columns=TEXT_COLUMNS)
    out = pd.DataFrame({"patnum": chunk[pat_col].map(normalize_patnum)})
    out = out[out["patnum"].isin(wanted)].copy()
    if out.empty:
        return pd.DataFrame(columns=TEXT_COLUMNS)

    chunk = chunk.loc[out.index]
    title_col = _first_present(chunk.columns, TITLE_CANDIDATES)
    abstract_col = _first_present(chunk.columns, ABSTRACT_CANDIDATES)
    date_col = _first_present(chunk.columns, DATE_CANDIDATES)
    cpc_col = _first_present(chunk.columns, CPC_CANDIDATES)

    out["patent_title"] = _series_or_empty(chunk, title_col).reindex(out.index).to_numpy()
    out["patent_abstract"] = _series_or_empty(chunk, abstract_col).reindex(out.index).to_numpy()
    out["patent_date"] = _series_or_empty(chunk, date_col).reindex(out.index).to_numpy()
    out["cpc_group"] = _series_or_empty(chunk, cpc_col).reindex(out.index).to_numpy()
    out["source"] = source
    return out[TEXT_COLUMNS]


def _discover_external_tables(base: Path) -> list[ExternalTable]:
    tables: list[ExternalTable] = []
    if not base.exists():
        return tables
    allowed = {".csv", ".tsv", ".txt", ".parquet", ".zip", ".gz", ".xml", ".tar", ".tgz"}
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in allowed:
            continue
        if path.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(path) as zf:
                    for member in zf.namelist():
                        if member.lower().endswith((".csv", ".tsv", ".txt", ".xml")):
                            tables.append(ExternalTable(path, member))
            except zipfile.BadZipFile:
                continue
        elif tarfile.is_tarfile(path):
            try:
                with tarfile.open(path) as tf:
                    for member in tf.getmembers():
                        if member.isfile() and member.name.lower().endswith((".csv", ".tsv", ".txt", ".xml")):
                            tables.append(ExternalTable(path, member.name))
            except tarfile.TarError:
                continue
        else:
            tables.append(ExternalTable(path))
    return tables


def _local_name(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _iter_desc(elem: ET.Element, name: str):
    for child in elem.iter():
        if _local_name(child.tag) == name:
            yield child


def _child_text(elem: ET.Element | None, name: str) -> str | None:
    if elem is None:
        return None
    for child in elem:
        if _local_name(child.tag) == name:
            text = "".join(child.itertext()).strip()
            return text or None
    return None


def _first_desc_text(elem: ET.Element, name: str) -> str | None:
    for child in _iter_desc(elem, name):
        text = "".join(child.itertext()).strip()
        if text:
            return text
    return None


def _format_patent_date(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip()
    if re.fullmatch(r"\d{8}", value):
        return f"{value[:4]}-{value[4:6]}-{value[6:]}"
    return value


def _split_xml_documents(raw: bytes) -> list[bytes]:
    text = raw.decode("utf-8", errors="ignore")
    starts = [m.start() for m in re.finditer(r"(?=<\?xml\b|<us-patent-grant\b)", text)]
    if not starts:
        return []
    docs: list[bytes] = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        doc = text[start:end].strip()
        if doc:
            docs.append(doc.encode("utf-8"))
    return docs


def _parse_cpc_groups(root: ET.Element) -> str | None:
    groups: list[str] = []
    for cpc in _iter_desc(root, "classification-cpc"):
        section = _child_text(cpc, "section") or ""
        klass = _child_text(cpc, "class") or ""
        subclass = _child_text(cpc, "subclass") or ""
        main_group = _child_text(cpc, "main-group") or ""
        subgroup = _child_text(cpc, "subgroup") or ""
        if section and klass and subclass and main_group:
            label = f"{section}{klass}{subclass}{main_group}"
            if subgroup:
                label = f"{label}/{subgroup}"
            if label not in groups:
                groups.append(label)
    for text_node in _iter_desc(root, "classification-cpc-text"):
        text = "".join(text_node.itertext()).strip()
        if text and text not in groups:
            groups.append(text)
    return ";".join(groups[:12]) if groups else None


def _parse_uspto_xml_bytes(raw: bytes, source: str, wanted: set[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for doc in _split_xml_documents(raw):
        try:
            root = ET.fromstring(doc)
        except ET.ParseError:
            continue
        publication_ref = next(_iter_desc(root, "publication-reference"), None)
        doc_id = next(_iter_desc(publication_ref, "document-id"), None) if publication_ref is not None else None
        patnum = normalize_patnum(_child_text(doc_id, "doc-number") or _first_desc_text(root, "doc-number"))
        if not patnum or patnum not in wanted:
            continue
        title = _first_desc_text(root, "invention-title")
        abstract_elem = next(_iter_desc(root, "abstract"), None)
        abstract = " ".join(" ".join(abstract_elem.itertext()).split()) if abstract_elem is not None else None
        date = _format_patent_date(_child_text(doc_id, "date"))
        rows.append(
            {
                "patnum": patnum,
                "patent_date": date,
                "patent_title": title,
                "patent_abstract": abstract,
                "cpc_group": _parse_cpc_groups(root),
                "source": source,
            }
        )
    return pd.DataFrame(rows, columns=TEXT_COLUMNS)


def _read_external_table(table: ExternalTable, wanted: set[str], chunksize: int) -> pd.DataFrame:
    suffix_name = (table.member or table.path.name).lower()
    if suffix_name.endswith(".xml"):
        if table.member and table.path.suffix.lower() == ".zip":
            with zipfile.ZipFile(table.path) as zf:
                with zf.open(table.member) as fh:
                    return _parse_uspto_xml_bytes(fh.read(), table.name, wanted)
        if table.member and tarfile.is_tarfile(table.path):
            with tarfile.open(table.path) as tf:
                member = tf.extractfile(table.member)
                if member is None:
                    return pd.DataFrame(columns=TEXT_COLUMNS)
                return _parse_uspto_xml_bytes(member.read(), table.name, wanted)
        return _parse_uspto_xml_bytes(table.path.read_bytes(), table.name, wanted)
    sep = "\t" if suffix_name.endswith((".tsv", ".txt")) else ","
    frames: list[pd.DataFrame] = []
    if table.path.suffix.lower() == ".parquet":
        df = pd.read_parquet(table.path)
        return _normalize_external_chunk(df, table.name, wanted)
    if table.member:
        with zipfile.ZipFile(table.path) as zf:
            with zf.open(table.member) as fh:
                for chunk in pd.read_csv(fh, sep=sep, dtype=str, chunksize=chunksize, low_memory=False):
                    norm = _normalize_external_chunk(chunk, table.name, wanted)
                    if not norm.empty:
                        frames.append(norm)
    else:
        for chunk in pd.read_csv(table.path, sep=sep, dtype=str, chunksize=chunksize, low_memory=False, compression="infer"):
            norm = _normalize_external_chunk(chunk, table.name, wanted)
            if not norm.empty:
                frames.append(norm)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=TEXT_COLUMNS)


def _dedupe_text(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame(columns=TEXT_COLUMNS)
    rows = rows.copy()
    rows["has_text"] = rows["patent_title"].fillna("").str.len() + rows["patent_abstract"].fillna("").str.len()
    rows = rows.sort_values(["patnum", "has_text"], ascending=[True, False])
    grouped = (
        rows.groupby("patnum", as_index=False)
        .agg(
            patent_date=("patent_date", _coalesce),
            patent_title=("patent_title", _coalesce),
            patent_abstract=("patent_abstract", _coalesce),
            cpc_group=("cpc_group", _concat_unique),
            source=("source", _concat_unique),
        )
    )
    return grouped[TEXT_COLUMNS]


def _candidate_patents(root: Path, max_patents: int | None, linked_only: bool) -> pd.DataFrame:
    meta = read_dataset(root, "patents_meta")
    meta = to_numeric(meta, ["backward_cites", "forward_cites"])
    meta["patnum"] = meta["patnum"].map(normalize_patnum)
    meta["grantdate"] = pd.to_datetime(meta["grantdate"], errors="coerce")
    cols = ["patnum", "grantdate", "backward_cites", "forward_cites"]
    out = meta[cols].dropna(subset=["patnum"]).copy()
    if linked_only:
        link = read_dataset(root, "patents_gvkey_linking")
        link["patnum"] = link["patnum"].map(normalize_patnum)
        out = out.merge(link[["patnum", "gvkey"]].dropna().drop_duplicates(), on="patnum", how="inner")
    out = out.sort_values(["backward_cites", "grantdate"], ascending=[False, True]).drop_duplicates("patnum")
    if max_patents:
        out = out.head(max_patents)
    return out.reset_index(drop=True)


def _legacy_api_fetch(
    patent_numbers: list[str],
    endpoint: str,
    batch_size: int,
    pause_seconds: float,
    timeout_seconds: int,
) -> tuple[pd.DataFrame, list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    fields = [
        "patent_number",
        "patent_date",
        "patent_title",
        "patent_abstract",
        "cpc_current_group_id",
        "cpc_current_group_title",
        "cpcs",
    ]
    for start in range(0, len(patent_numbers), batch_size):
        batch = patent_numbers[start : start + batch_size]
        query: dict[str, Any]
        if len(batch) == 1:
            query = {"_eq": {"patent_number": batch[0]}}
        else:
            query = {"_in": {"patent_number": batch}}
        payload = json.dumps({"q": query, "f": fields, "o": {"per_page": len(batch), "page": 1}}).encode("utf-8")
        request = urllib.request.Request(endpoint, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                raw = response.read()
                content_type = response.headers.get("Content-Type", "")
            if b"<!doctype html" in raw[:200].lower() or "text/html" in content_type:
                errors.append("PatentsView API returned HTML instead of JSON; use ODP bulk files or an updated API endpoint.")
                break
            payload_json = json.loads(raw.decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            errors.append(str(exc)[:500])
            break
        for rec in payload_json.get("patents", []):
            cpc_group = rec.get("cpc_current_group_id")
            if not cpc_group and isinstance(rec.get("cpcs"), list):
                cpcs = rec.get("cpcs") or []
                cpc_group = ";".join(
                    str(c.get("cpc_group_id") or c.get("cpc_current_group_id") or "")
                    for c in cpcs
                    if isinstance(c, dict)
                )
            rows.append(
                {
                    "patnum": normalize_patnum(rec.get("patent_number")),
                    "patent_date": rec.get("patent_date"),
                    "patent_title": rec.get("patent_title"),
                    "patent_abstract": rec.get("patent_abstract"),
                    "cpc_group": cpc_group,
                    "source": endpoint,
                }
            )
        if pause_seconds:
            time.sleep(pause_seconds)
    return _dedupe_text(pd.DataFrame(rows)), errors


def run_enrich_patents(
    root: str | None = None,
    mode: str = "auto",
    max_patents: int | None = 50_000,
    linked_only: bool = True,
    chunksize: int = 250_000,
    api_batch_size: int = 50,
    api_pause_seconds: float = 0.25,
    api_endpoint: str = "https://api.patentsview.org/patents/query",
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "enrich-patents")
    candidates = _candidate_patents(paths.root, max_patents=max_patents, linked_only=linked_only)
    candidate_out = paths.interim / "patent_candidate_ids.parquet"
    write_parquet(candidates, candidate_out)
    wanted = set(candidates["patnum"].dropna().astype(str))

    frames: list[pd.DataFrame] = []
    bulk_tables = _discover_external_tables(paths.external / "patentsview") + _discover_external_tables(paths.external / "uspto")
    table_records: list[dict[str, Any]] = []
    if mode in {"auto", "bulk"}:
        for table in bulk_tables:
            try:
                table_df = _read_external_table(table, wanted, chunksize=chunksize)
            except Exception as exc:
                table_records.append({"table": table.name, "status": "error", "error": str(exc)[:500]})
                continue
            table_records.append({"table": table.name, "status": "ok", "rows": int(len(table_df))})
            if not table_df.empty:
                frames.append(table_df)

    api_errors: list[str] = []
    if mode in {"auto", "api"}:
        have = set(pd.concat(frames, ignore_index=True)["patnum"].dropna().astype(str)) if frames else set()
        missing = [p for p in candidates["patnum"].dropna().astype(str) if p not in have]
        if missing:
            api_df, api_errors = _legacy_api_fetch(
                missing,
                endpoint=api_endpoint,
                batch_size=api_batch_size,
                pause_seconds=api_pause_seconds,
                timeout_seconds=30,
            )
            if not api_df.empty:
                frames.append(api_df)

    text = _dedupe_text(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame(columns=TEXT_COLUMNS)
    text_out = paths.interim / "patent_text.parquet"
    write_parquet(text, text_out)
    text_ready = text["patent_title"].fillna("").str.len() + text["patent_abstract"].fillna("").str.len() if not text.empty else pd.Series(dtype=int)
    manifest.update(
        {
            "mode": mode,
            "candidate_patents": int(len(candidates)),
            "candidate_output": str(candidate_out),
            "text_output": str(text_out),
            "text_rows": int(len(text)),
            "text_ready_rows": int((text_ready > 0).sum()) if len(text_ready) else 0,
            "coverage": float(len(text) / max(len(candidates), 1)),
            "external_tables_scanned": table_records,
            "api_endpoint": api_endpoint,
            "api_errors": api_errors,
            "status": "ok" if len(text) else "needs_external_patent_text",
            "note": "Place PatentsView ODP bulk tables such as g_patent and g_cpc_current under data/external/patentsview, or provide a working API endpoint/key outside git.",
        }
    )
    write_json(paths.manifests / "enrich_patents_manifest.json", manifest)
    return manifest
