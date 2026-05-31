from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths, read_yaml


def _text_for_embedding(frame: pd.DataFrame) -> pd.Series:
    title = frame.get("patent_title", pd.Series("", index=frame.index)).fillna("").astype(str)
    abstract = frame.get("patent_abstract", pd.Series("", index=frame.index)).fillna("").astype(str)
    cpc = frame.get("cpc_group", pd.Series("", index=frame.index)).fillna("").astype(str)
    text = (title + ". " + abstract + " CPC " + cpc).str.replace(r"\s+", " ", regex=True).str.strip()
    return text


def _hash_embeddings(texts: list[str], n_features: int) -> np.ndarray:
    vectorizer = HashingVectorizer(n_features=n_features, alternate_sign=False, norm=None, ngram_range=(1, 2))
    matrix = vectorizer.transform(texts).astype("float32")
    return normalize(matrix, norm="l2", copy=False).toarray().astype("float32")


def _sentence_transformer_embeddings(
    texts: list[str],
    model_name: str,
    batch_size: int,
    normalize_embeddings: bool,
) -> tuple[np.ndarray, str, str]:
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
    ).astype("float32")
    return vectors, "sentence-transformers", device


def run_embed_patents(
    root: str | None = None,
    model_name: str | None = None,
    max_patents: int | None = None,
    batch_size: int = 256,
    hash_fallback_features: int = 384,
    allow_hash_fallback: bool = True,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "embed-patents")
    config = read_yaml(paths.root / "configs" / "model.yml") if (paths.root / "configs" / "model.yml").exists() else {}
    model_name = model_name or str(config.get("compute", {}).get("embedding_model") or "AI-Growth-Lab/PatentSBERTa")

    text_path = paths.interim / "patent_text.parquet"
    if not text_path.exists():
        manifest.update({"status": "missing_patent_text", "text_path": str(text_path)})
        write_json(paths.manifests / "embed_patents_manifest.json", manifest)
        return manifest
    text = pd.read_parquet(text_path)
    if text.empty:
        manifest.update({"status": "empty_patent_text", "text_path": str(text_path)})
        write_json(paths.manifests / "embed_patents_manifest.json", manifest)
        return manifest

    text["embedding_text"] = _text_for_embedding(text)
    text = text[text["embedding_text"].str.len() > 0].drop_duplicates("patnum").copy()
    if max_patents:
        text = text.head(max_patents)
    if text.empty:
        manifest.update({"status": "no_nonempty_text", "text_path": str(text_path)})
        write_json(paths.manifests / "embed_patents_manifest.json", manifest)
        return manifest

    texts = text["embedding_text"].tolist()
    errors: list[str] = []
    backend = "sentence-transformers"
    device = "unknown"
    try:
        vectors, backend, device = _sentence_transformer_embeddings(
            texts,
            model_name=model_name,
            batch_size=batch_size,
            normalize_embeddings=True,
        )
    except Exception as exc:
        errors.append(str(exc)[:800])
        if not allow_hash_fallback:
            manifest.update({"status": "embedding_model_failed", "errors": errors, "model_name": model_name})
            write_json(paths.manifests / "embed_patents_manifest.json", manifest)
            return manifest
        vectors = _hash_embeddings(texts, n_features=hash_fallback_features)
        backend = "hashing-vectorizer"
        device = "cpu"

    out = text[["patnum", "patent_date", "patent_title", "patent_abstract", "cpc_group"]].copy()
    out["embedding"] = [row.astype("float32").tolist() for row in vectors]
    out["embedding_dim"] = int(vectors.shape[1])
    out_path = paths.processed / "patent_embeddings.parquet"
    write_parquet(out, out_path)
    manifest.update(
        {
            "status": "ok",
            "backend": backend,
            "device": device,
            "model_name": model_name,
            "rows": int(len(out)),
            "embedding_dim": int(vectors.shape[1]),
            "output": str(out_path),
            "errors": errors,
            "hash_fallback_used": backend == "hashing-vectorizer",
        }
    )
    write_json(paths.manifests / "embed_patents_manifest.json", manifest)
    return manifest
