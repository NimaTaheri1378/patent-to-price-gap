from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import pandas as pd

from .data_io import month_end, read_dataset, to_numeric, write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths
from .patent_enrichment import normalize_patnum


ENRICHED_FEATURES = [
    "embedded_grant_count",
    "novelty_self",
    "novelty_market",
    "crowding_local",
    "obsolescence_hazard",
    "embedding_grant_value",
    "cpc_breadth",
]


def _as_matrix(values: pd.Series) -> np.ndarray:
    return np.vstack(values.map(lambda x: np.asarray(x, dtype="float32")).to_numpy()).astype("float32")


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0:
        return np.nan
    return float(1 - np.dot(a, b) / denom)


def _patent_link_frame(root) -> pd.DataFrame:
    meta = read_dataset(root, "patents_meta")
    link = read_dataset(root, "patents_gvkey_linking")
    meta = to_numeric(meta, ["backward_cites", "forward_cites"])
    meta["patnum"] = meta["patnum"].map(normalize_patnum)
    link["patnum"] = link["patnum"].map(normalize_patnum)
    linked = meta.merge(link[["patnum", "gvkey", "wrds_score"]], on="patnum", how="inner")
    linked = linked.dropna(subset=["patnum", "gvkey", "grantdate"]).copy()
    linked["gvkey"] = linked["gvkey"].astype(str)
    linked["grantdate"] = pd.to_datetime(linked["grantdate"], errors="coerce")
    linked["month"] = month_end(linked["grantdate"])
    linked["backward_cites"] = linked["backward_cites"].fillna(0)
    linked["grant_value_proxy"] = np.log1p(linked["backward_cites"])
    return linked


def _panel_path(paths) -> Any:
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _patent_month_vectors(linked: pd.DataFrame, embeddings: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    emb = embeddings.copy()
    emb["patnum"] = emb["patnum"].map(normalize_patnum)
    use = linked.merge(emb[["patnum", "embedding", "cpc_group"]], on="patnum", how="inner")
    if use.empty:
        return pd.DataFrame()
    panel_keys = panel[["gvkey", "month", "siccd"]].dropna(subset=["gvkey", "month"]).drop_duplicates(["gvkey", "month"])
    use = use.merge(panel_keys, on=["gvkey", "month"], how="left")
    sic = pd.to_numeric(use["siccd"] if "siccd" in use else pd.Series(np.nan, index=use.index), errors="coerce")
    use["sic2"] = sic.floordiv(100).astype("Int64").astype(str)
    use["sic2"] = use["sic2"].replace("<NA>", "unknown")
    use["cpc_group"] = use["cpc_group"].fillna("")
    use["cpc_breadth"] = use["cpc_group"].map(lambda x: len({p.strip() for p in str(x).split(";") if p.strip()}))
    use = use.reset_index(drop=True)
    matrix = _as_matrix(use["embedding"])
    rows: list[dict[str, Any]] = []
    for (gvkey, month), idx in use.groupby(["gvkey", "month"]).groups.items():
        loc = np.fromiter(idx, dtype=int)
        weights = np.log1p(use.loc[idx, "backward_cites"].to_numpy(dtype=float)) + 1.0
        vec = np.average(matrix[loc], axis=0, weights=weights).astype("float32")
        g = use.loc[idx]
        rows.append(
            {
                "gvkey": gvkey,
                "month": month,
                "sic2": g["sic2"].dropna().mode().iloc[0] if g["sic2"].notna().any() else "unknown",
                "embedded_grant_count": int(g["patnum"].nunique()),
                "embedding_grant_value": float(g["grant_value_proxy"].sum()),
                "cpc_breadth": float(g["cpc_breadth"].mean()),
                "vector": vec,
            }
        )
    return pd.DataFrame(rows).sort_values(["gvkey", "month"]).reset_index(drop=True)


def _add_centroid_features(monthly: pd.DataFrame, trailing_months: int = 60) -> pd.DataFrame:
    if monthly.empty:
        return monthly
    dim = len(monthly["vector"].iloc[0])
    monthly = monthly.sort_values(["gvkey", "month"]).copy()
    own_dist = np.full(len(monthly), np.nan, dtype="float32")
    own_hazard = np.full(len(monthly), np.nan, dtype="float32")
    for _, idx in monthly.groupby("gvkey").groups.items():
        locs = list(idx)
        history: deque[tuple[pd.Timestamp, np.ndarray, float]] = deque()
        for loc in locs:
            month = pd.Timestamp(monthly.at[loc, "month"])
            vec = monthly.at[loc, "vector"]
            cutoff = month - pd.DateOffset(months=trailing_months)
            while history and history[0][0] < cutoff:
                history.popleft()
            if history:
                weights = np.asarray([x[2] for x in history], dtype="float32")
                mat = np.vstack([x[1] for x in history]).astype("float32")
                centroid = np.average(mat, axis=0, weights=weights)
                own_dist[loc] = _cosine_distance(vec, centroid)
                own_hazard[loc] = max(0.0, 1.0 - _cosine_distance(centroid, vec))
            history.append((month, vec, float(monthly.at[loc, "embedded_grant_count"])))
    monthly["novelty_self"] = own_dist
    monthly["own_stock_alignment"] = own_hazard

    expanded = np.vstack(monthly["vector"].to_numpy()).astype("float32")
    monthly["_row"] = np.arange(len(monthly))
    market_dist = np.full(len(monthly), np.nan, dtype="float32")
    crowd = np.full(len(monthly), np.nan, dtype="float32")
    hazard = np.full(len(monthly), np.nan, dtype="float32")
    for (_, _), g in monthly.groupby(["sic2", "month"]):
        loc = g["_row"].to_numpy(dtype=int)
        if len(loc) < 2:
            continue
        weights = g["embedded_grant_count"].to_numpy(dtype="float32")
        total_w = float(weights.sum())
        total = (expanded[loc] * weights[:, None]).sum(axis=0)
        for pos, row_idx in enumerate(loc):
            rival_w = total_w - weights[pos]
            if rival_w <= 0:
                continue
            rival = (total - expanded[row_idx] * weights[pos]) / rival_w
            dist = _cosine_distance(expanded[row_idx], rival)
            market_dist[row_idx] = dist
            similarity = 1.0 - dist if np.isfinite(dist) else np.nan
            crowd[row_idx] = float(max(similarity, 0.0) * np.log1p(rival_w)) if np.isfinite(similarity) else np.nan
            own_align = monthly.at[row_idx, "own_stock_alignment"]
            hazard[row_idx] = float(max(own_align, 0.0) * max(similarity, 0.0) * np.log1p(rival_w)) if np.isfinite(own_align) and np.isfinite(similarity) else np.nan
    monthly["novelty_market"] = market_dist
    monthly["crowding_local"] = crowd
    monthly["obsolescence_hazard"] = hazard
    return monthly.drop(columns=["_row"])


def run_build_technology_features(root: str | None = None, trailing_months: int = 60) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "build-technology-features")
    emb_path = paths.processed / "patent_embeddings.parquet"
    base_panel_path = _panel_path(paths)
    if not emb_path.exists():
        manifest.update({"status": "missing_embeddings", "embedding_path": str(emb_path)})
        write_json(paths.manifests / "build_technology_features_manifest.json", manifest)
        return manifest

    panel = pd.read_parquet(base_panel_path)
    panel["month"] = pd.to_datetime(panel["month"])
    panel["gvkey"] = panel["gvkey"].astype(str)
    embeddings = pd.read_parquet(emb_path)
    linked = _patent_link_frame(paths.root)
    monthly_vectors = _patent_month_vectors(linked, embeddings, panel)
    if monthly_vectors.empty:
        manifest.update({"status": "no_linked_embeddings", "embedding_path": str(emb_path)})
        write_json(paths.manifests / "build_technology_features_manifest.json", manifest)
        return manifest

    features = _add_centroid_features(monthly_vectors, trailing_months=trailing_months)
    feature_cols = ["gvkey", "month", *ENRICHED_FEATURES]
    feature_frame = features[feature_cols].copy()
    for col in ENRICHED_FEATURES:
        feature_frame[col] = pd.to_numeric(feature_frame[col], errors="coerce")
    out = panel.merge(feature_frame, on=["gvkey", "month"], how="left", suffixes=("", "_emb"))
    for col in ENRICHED_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in ["novelty_self", "novelty_market", "crowding_local", "obsolescence_hazard", "embedding_grant_value"]:
        out[col] = out[col].fillna(0.0)
    if "innovation_signal" in out:
        out["innovation_signal_wrds_proxy"] = out["innovation_signal"]
        out["innovation_signal"] = (
            out["grant_value_surprise"].fillna(0)
            + out["novelty_self"].fillna(0)
            + out["novelty_market"].fillna(0)
            - out["obsolescence_hazard"].fillna(0)
        )
    out_path = paths.processed / "monthly_panel_enriched.parquet"
    vector_path = paths.processed / "patent_month_vectors.parquet"
    write_parquet(out, out_path)
    write_parquet(features.drop(columns=["vector"]), vector_path)
    manifest.update(
        {
            "status": "ok",
            "base_panel": str(base_panel_path),
            "output": str(out_path),
            "patent_month_vectors": str(vector_path),
            "embedding_rows": int(len(embeddings)),
            "linked_embedding_patent_months": int(len(features)),
            "panel_rows": int(len(out)),
            "nonzero_enriched_rows": int((out["embedded_grant_count"].fillna(0) > 0).sum()),
            "features": ENRICHED_FEATURES,
        }
    )
    write_json(paths.manifests / "build_technology_features_manifest.json", manifest)
    return manifest
