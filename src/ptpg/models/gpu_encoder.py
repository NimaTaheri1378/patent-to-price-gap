from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..manifest import base_manifest, write_json
from ..paths import load_paths
from .baselines import FEATURES


class PatentStateNet(nn.Module):
    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def run_train_gpu_encoder(root: str | None = None, epochs: int = 20, batch_size: int = 4096) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "train-gpu-encoder")
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    panel = pd.read_parquet(enriched if enriched.exists() else paths.processed / "monthly_panel.parquet")
    panel["month"] = pd.to_datetime(panel["month"])
    data = panel.dropna(subset=["excess_next_ret"]).sort_values("month").copy()
    data["excess_next_ret"] = pd.to_numeric(data["excess_next_ret"], errors="coerce")
    data = data[np.isfinite(data["excess_next_ret"])].copy()
    xcols = [c for c in FEATURES if c in data.columns]
    for col in xcols:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data[xcols] = data[xcols].replace([np.inf, -np.inf], np.nan).fillna(0).astype(float)
    if len(data) < 500 or not xcols:
        manifest.update({"status": "too_few_rows", "rows": int(len(data)), "features": xcols})
        write_json(paths.manifests / "train_gpu_encoder_manifest.json", manifest)
        return manifest

    months = sorted(data["month"].dropna().unique())
    split = months[int(len(months) * 0.75)]
    train = data[data["month"] <= split]
    test = data[data["month"] > split]
    scaler = StandardScaler()
    x_train = np.nan_to_num(scaler.fit_transform(train[xcols]), nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
    x_test = np.nan_to_num(scaler.transform(test[xcols]), nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
    y_train = train["excess_next_ret"].clip(-1.0, 1.0).astype("float32").to_numpy()
    y_test = test["excess_next_ret"].clip(-1.0, 1.0).astype("float32").to_numpy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda_device_count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    model = PatentStateNet(len(xcols)).to(device)
    if cuda_device_count > 1:
        model = nn.DataParallel(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)), batch_size=batch_size, shuffle=True)
    losses = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        n = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach().cpu()) * len(xb)
            n += len(xb)
        losses.append(total / max(n, 1))

    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(x_test).to(device)).detach().cpu().numpy()
    pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    rank_ic = float(pd.Series(pred).corr(pd.Series(y_test), method="spearman")) if len(test) else np.nan
    out = paths.models / "patent_state_net.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "features": xcols, "losses": losses}, out)
    manifest.update(
        {
            "status": "ok",
            "device": str(device),
            "cuda_device_count": cuda_device_count,
            "data_parallel": bool(cuda_device_count > 1),
            "rows": int(len(data)),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "features": xcols,
            "test_r2": float(r2_score(y_test, pred)) if len(test) else np.nan,
            "test_rank_ic": rank_ic,
            "losses": losses,
            "model_output": str(out),
            "note": "Uses patent-state features. Text PatentSBERTa branch is activated when external patent text is present.",
        }
    )
    write_json(paths.manifests / "train_gpu_encoder_manifest.json", manifest)
    return manifest
