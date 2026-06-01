from __future__ import annotations

from bisect import bisect_right
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..data_io import month_end, read_dataset, to_numeric, write_parquet
from ..manifest import base_manifest, write_json
from ..paths import load_paths
from ..patent_enrichment import normalize_patnum
from .baselines import FEATURES


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _load_linked_embeddings(root, paths) -> pd.DataFrame:
    emb = pd.read_parquet(paths.processed / "patent_embeddings.parquet")
    emb["patnum"] = emb["patnum"].map(normalize_patnum)
    meta = read_dataset(root, "patents_meta")
    link = read_dataset(root, "patents_gvkey_linking")
    meta = to_numeric(meta, ["backward_cites"])
    meta["patnum"] = meta["patnum"].map(normalize_patnum)
    link["patnum"] = link["patnum"].map(normalize_patnum)
    patents = meta.merge(link[["patnum", "gvkey"]], on="patnum", how="inner")
    patents = patents.merge(emb[["patnum", "embedding", "cpc_group"]], on="patnum", how="inner")
    patents = patents.dropna(subset=["gvkey", "grantdate"]).copy()
    patents["gvkey"] = patents["gvkey"].astype(str)
    patents["grantdate"] = pd.to_datetime(patents["grantdate"], errors="coerce")
    patents["month"] = month_end(patents["grantdate"])
    patents["grant_month_num"] = patents["month"].dt.year * 12 + patents["month"].dt.month
    patents["backward_cites"] = patents["backward_cites"].fillna(0)
    return patents.sort_values(["gvkey", "grant_month_num"])


class PatentSetDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        firm_patents: dict[str, dict[str, Any]],
        x_tab: np.ndarray,
        y: np.ndarray,
        max_patents: int,
        embedding_dim: int,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.firm_patents = firm_patents
        self.x_tab = x_tab.astype("float32")
        self.y = y.astype("float32")
        self.max_patents = max_patents
        self.embedding_dim = embedding_dim

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        firm = self.firm_patents.get(str(row.gvkey))
        x_set = np.zeros((self.max_patents, self.embedding_dim + 2), dtype="float32")
        mask = np.zeros(self.max_patents, dtype="bool")
        if firm is not None:
            cutoff = int(row.month_num)
            end = bisect_right(firm["months"], cutoff)
            start = max(0, end - self.max_patents)
            if end > start:
                emb = firm["embeddings"][start:end]
                months = firm["months"][start:end]
                cites = firm["cites"][start:end]
                n = len(emb)
                ages = np.maximum(cutoff - months, 0).astype("float32") / 60.0
                side = np.column_stack([ages, np.log1p(cites).astype("float32")])
                x_set[:n, : self.embedding_dim] = emb
                x_set[:n, self.embedding_dim :] = side
                mask[:n] = True
        return torch.from_numpy(x_set), torch.from_numpy(mask), torch.from_numpy(self.x_tab[idx]), torch.tensor(self.y[idx])


class PatentSetNet(nn.Module):
    def __init__(self, patent_input_dim: int, tabular_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.patent_proj = nn.Sequential(
            nn.Linear(patent_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.attention = nn.Linear(hidden_dim, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + tabular_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_set: torch.Tensor, mask: torch.Tensor, x_tab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.patent_proj(x_set)
        scores = self.attention(h).squeeze(-1).masked_fill(~mask, -1e9)
        empty = ~mask.any(dim=1)
        scores = scores.masked_fill(empty[:, None], 0.0)
        weights = torch.softmax(scores, dim=1).masked_fill(~mask, 0.0)
        pooled = (h * weights.unsqueeze(-1)).sum(dim=1)
        pred = self.head(torch.cat([pooled, x_tab], dim=1)).squeeze(-1)
        return pred, weights


def _firm_patent_dict(patents: pd.DataFrame) -> tuple[dict[str, dict[str, Any]], int]:
    if patents.empty:
        return {}, 0
    dim = len(patents["embedding"].iloc[0])
    out: dict[str, dict[str, Any]] = {}
    for gvkey, g in patents.groupby("gvkey", sort=False):
        out[str(gvkey)] = {
            "months": g["grant_month_num"].to_numpy(dtype="int32"),
            "embeddings": np.vstack(g["embedding"].map(lambda x: np.asarray(x, dtype="float32")).to_numpy()).astype("float32"),
            "cites": g["backward_cites"].fillna(0).to_numpy(dtype="float32"),
            "patnums": g["patnum"].astype(str).to_numpy(),
        }
    return out, dim


def _rank_ic(pred: np.ndarray, y: np.ndarray) -> float | None:
    value = pd.Series(pred).corr(pd.Series(y), method="spearman")
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def run_train_patent_set_encoder(
    root: str | None = None,
    epochs: int = 12,
    batch_size: int = 512,
    max_patents_per_set: int = 64,
    hidden_dim: int = 128,
    max_rows: int | None = None,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "train-patent-set-encoder")
    emb_path = paths.processed / "patent_embeddings.parquet"
    if not emb_path.exists():
        manifest.update({"status": "missing_embeddings", "embedding_path": str(emb_path)})
        write_json(paths.manifests / "train_patent_set_encoder_manifest.json", manifest)
        return manifest

    panel = pd.read_parquet(_panel_file(paths))
    panel["month"] = pd.to_datetime(panel["month"])
    panel["gvkey"] = panel["gvkey"].astype(str)
    panel["month_num"] = panel["month"].dt.year * 12 + panel["month"].dt.month
    data = panel.dropna(subset=["excess_next_ret"]).sort_values("month").copy()
    xcols = [c for c in FEATURES if c in data.columns]
    for col in xcols:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data[xcols] = data[xcols].replace([np.inf, -np.inf], np.nan).fillna(0).astype(float)
    data["excess_next_ret"] = pd.to_numeric(data["excess_next_ret"], errors="coerce").clip(-1.0, 1.0)
    data = data[np.isfinite(data["excess_next_ret"])].copy()
    patents = _load_linked_embeddings(paths.root, paths)
    firms_with_patents = set(patents["gvkey"].astype(str).unique())
    data = data[data["gvkey"].isin(firms_with_patents)].copy()
    if max_rows and len(data) > max_rows:
        data = data.groupby("month", group_keys=False).apply(lambda g: g.sample(min(len(g), max(1, int(max_rows / max(data["month"].nunique(), 1)))), random_state=1378))
        data = data.head(max_rows).sort_values("month").copy()
    if len(data) < 500 or not xcols:
        manifest.update({"status": "too_few_rows", "rows": int(len(data)), "features": xcols})
        write_json(paths.manifests / "train_patent_set_encoder_manifest.json", manifest)
        return manifest

    firm_patents, embedding_dim = _firm_patent_dict(patents)
    months = sorted(data["month"].dropna().unique())
    split = months[int(len(months) * 0.75)]
    train = data[data["month"] <= split].copy()
    test = data[data["month"] > split].copy()
    scaler = StandardScaler()
    x_train = np.nan_to_num(scaler.fit_transform(train[xcols]), nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
    x_test = np.nan_to_num(scaler.transform(test[xcols]), nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
    y_train = train["excess_next_ret"].to_numpy(dtype="float32")
    y_test = test["excess_next_ret"].to_numpy(dtype="float32")

    train_ds = PatentSetDataset(train, firm_patents, x_train, y_train, max_patents_per_set, embedding_dim)
    test_ds = PatentSetDataset(test, firm_patents, x_test, y_test, max_patents_per_set, embedding_dim)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda_device_count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    model = PatentSetNet(embedding_dim + 2, len(xcols), hidden_dim=hidden_dim).to(device)
    if cuda_device_count > 1:
        model = nn.DataParallel(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    losses: list[float] = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        nobs = 0
        for x_set, mask, x_tab, yb in loader:
            x_set = x_set.to(device)
            mask = mask.to(device)
            x_tab = x_tab.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred, _ = model(x_set, mask, x_tab)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach().cpu()) * len(yb)
            nobs += len(yb)
        losses.append(total / max(nobs, 1))

    model.eval()
    preds: list[np.ndarray] = []
    attn_rows: list[dict[str, Any]] = []
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    offset = 0
    with torch.no_grad():
        for x_set, mask, x_tab, _ in test_loader:
            pred, weights = model(x_set.to(device), mask.to(device), x_tab.to(device))
            preds.append(pred.detach().cpu().numpy())
            if len(attn_rows) < 500:
                weights_np = weights.detach().cpu().numpy()
                mask_np = mask.numpy()
                for local_i in range(min(len(weights_np), 50)):
                    row = test.iloc[offset + local_i]
                    firm = firm_patents.get(str(row.gvkey))
                    if firm is None:
                        continue
                    cutoff = int(row.month_num)
                    end = bisect_right(firm["months"], cutoff)
                    start = max(0, end - max_patents_per_set)
                    patnums = firm["patnums"][start:end]
                    valid = mask_np[local_i]
                    if valid.any() and len(patnums):
                        top = int(np.argmax(weights_np[local_i][valid]))
                        attn_rows.append(
                            {
                                "gvkey": row.gvkey,
                                "month": row.month,
                                "patnum": str(patnums[top]),
                                "attention_weight": float(weights_np[local_i][valid][top]),
                            }
                        )
            offset += len(x_set)
    pred_arr = np.concatenate(preds) if preds else np.asarray([], dtype="float32")
    pred_frame = test[["gvkey", "permno", "month", "excess_next_ret"]].copy()
    pred_frame["patent_set_pred"] = pred_arr
    pred_frame = (
        pred_frame.groupby(["gvkey", "permno", "month"], as_index=False)
        .agg(excess_next_ret=("excess_next_ret", "mean"), patent_set_pred=("patent_set_pred", "mean"))
    )
    pred_path = paths.outputs / "predictions" / "patent_set_predictions.parquet"
    attn_path = paths.outputs / "tables" / "patent_set_attention.parquet"
    write_parquet(pred_frame, pred_path)
    write_parquet(pd.DataFrame(attn_rows), attn_path)
    model_path = paths.models / "patent_set_encoder.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "features": xcols, "embedding_dim": embedding_dim}, model_path)
    manifest.update(
        {
            "status": "ok",
            "device": str(device),
            "cuda_device_count": cuda_device_count,
            "data_parallel": bool(cuda_device_count > 1),
            "embedding_dim": int(embedding_dim),
            "max_patents_per_set": int(max_patents_per_set),
            "rows": int(len(data)),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "features": xcols,
            "test_r2": float(r2_score(y_test, pred_arr)) if len(pred_arr) else None,
            "test_rank_ic": _rank_ic(pred_arr, y_test) if len(pred_arr) else None,
            "losses": losses,
            "prediction_output": str(pred_path),
            "attention_output": str(attn_path),
            "model_output": str(model_path),
        }
    )
    write_json(paths.manifests / "train_patent_set_encoder_manifest.json", manifest)
    return manifest
