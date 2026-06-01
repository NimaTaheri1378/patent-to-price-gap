from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

from .manifest import base_manifest, file_sha256, write_json
from .paths import load_paths


def _walk_urls(obj: Any) -> list[str]:
    urls: list[str] = []
    if isinstance(obj, dict):
        for value in obj.values():
            urls.extend(_walk_urls(value))
    elif isinstance(obj, list):
        for value in obj:
            urls.extend(_walk_urls(value))
    elif isinstance(obj, str) and obj.startswith(("http://", "https://")):
        urls.append(obj)
    return urls


def _url_year(url: str) -> int | None:
    match = re.search(r"(19|20)\d{2}", url)
    return int(match.group(0)) if match else None


def _safe_name(url: str) -> str:
    name = url.rstrip("/").split("/")[-1].split("?")[0]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name) or "download.bin"


def _request_json(url: str, credential: str) -> Any:
    request = urllib.request.Request(url, headers={"X-API-KEY": credential, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _download_file(url: str, out: Path, credential: str) -> dict[str, Any]:
    out.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"X-API-KEY": credential})
    with urllib.request.urlopen(request, timeout=300) as response:
        with out.open("wb") as fh:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
    return {"path": str(out), "bytes": int(out.stat().st_size), "sha256": file_sha256(out)}


def run_download_odp_product(
    root: str | None = None,
    product_id: str = "pvgpatdis",
    start_year: int = 2011,
    end_year: int = 2019,
    max_files: int | None = None,
    include_pattern: str | None = None,
    api_base: str = "https://api.uspto.gov/api/v1/datasets/products",
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "download-odp-product")
    credential = os.environ.get("USPTO_ODP_API_KEY")
    if not credential:
        manifest.update(
            {
                "status": "missing_api_key",
                "env_var": "USPTO_ODP_API_KEY",
                "note": "Set USPTO_ODP_API_KEY outside git/logged config, then rerun this stage.",
            }
        )
        write_json(paths.manifests / "download_odp_product_manifest.json", manifest)
        return manifest

    product_url = f"{api_base.rstrip('/')}/{product_id}?includeFiles=true"
    payload = _request_json(product_url, credential=credential)
    urls = [u for u in _walk_urls(payload) if u.lower().endswith((".zip", ".tar", ".tgz", ".gz", ".xml", ".csv", ".tsv"))]
    filtered = []
    for url in urls:
        year = _url_year(url)
        if year is None or start_year <= year <= end_year:
            filtered.append(url)
    filtered = sorted(dict.fromkeys(filtered))
    if include_pattern:
        include_re = re.compile(include_pattern, re.I)
        filtered = [url for url in filtered if include_re.search(_safe_name(url)) or include_re.search(url)]
    if max_files:
        filtered = filtered[:max_files]

    out_dir = paths.external / "uspto" / "odp" / product_id
    downloads: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for url in filtered:
        out = out_dir / _safe_name(url)
        if out.exists() and out.stat().st_size > 0:
            downloads.append({"path": str(out), "bytes": int(out.stat().st_size), "status": "cached"})
            continue
        try:
            rec = _download_file(url, out, credential=credential)
            rec["status"] = "downloaded"
            downloads.append(rec)
        except Exception as exc:
            errors.append({"url": url, "error": str(exc)[:500]})

    manifest.update(
        {
            "status": "ok" if downloads else "no_downloads",
            "product_id": product_id,
            "start_year": start_year,
            "end_year": end_year,
            "include_pattern": include_pattern,
            "file_count": int(len(filtered)),
            "download_count": int(len(downloads)),
            "output_dir": str(out_dir),
            "downloads": downloads,
            "errors": errors,
            "credential_logged": False,
        }
    )
    write_json(paths.manifests / "download_odp_product_manifest.json", manifest)
    return manifest
