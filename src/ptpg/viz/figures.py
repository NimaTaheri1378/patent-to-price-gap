from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ..data_io import read_dataset
from ..manifest import base_manifest, write_json
from ..paths import load_paths


def run_make_figures(root: str | None = None) -> dict:
    import matplotlib.pyplot as plt

    paths = load_paths(root)
    manifest = base_manifest(paths.root, "make-figures")
    fig_dir = paths.outputs / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []

    decile_path = paths.outputs / "tables" / "decile_backtest.parquet"
    if decile_path.exists():
        dec = pd.read_parquet(decile_path)
        if not dec.empty:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(pd.to_datetime(dec["month"]), dec["cum_long_short"], color="#1f6f8b", lw=2)
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title("Innovation Signal Long-Short Cumulative Return")
            ax.set_ylabel("Cumulative excess return")
            ax.set_xlabel("")
            fig.tight_layout()
            for ext in ("png", "svg", "pdf"):
                out = fig_dir / f"decile_long_short.{ext}"
                fig.savefig(out, dpi=220)
                outputs.append(str(out))
            plt.close(fig)

    event_path = paths.processed / "event_panel.parquet"
    if event_path.exists():
        ev = pd.read_parquet(event_path)
        cols = [c for c in ["ret_5d", "ret_20d", "ret_60d"] if c in ev.columns]
        if cols and len(ev):
            means = ev[cols].mean()
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar([c.replace("ret_", "").replace("d", " trading days") for c in cols], means.values, color="#6a8f3a")
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title("Patent Grant Event Drift")
            ax.set_ylabel("Mean post-grant return")
            fig.tight_layout()
            for ext in ("png", "svg", "pdf"):
                out = fig_dir / f"event_drift.{ext}"
                fig.savefig(out, dpi=220)
                outputs.append(str(out))
            plt.close(fig)

    try:
        patents = read_dataset(paths.root, "patents_meta")
        patents["grant_year"] = pd.to_datetime(patents["grantdate"], errors="coerce").dt.year
        x = patents[["backward_cites", "forward_cites", "grant_year"]].apply(pd.to_numeric, errors="coerce").dropna()
        x = x.sample(min(len(x), 25000), random_state=1378) if len(x) else x
        if len(x) > 10:
            coords = PCA(n_components=2, random_state=1378).fit_transform(StandardScaler().fit_transform(np.log1p(x)))
            if x["grant_year"].nunique() > 2:
                color = x["grant_year"]
                label = "Grant year"
            else:
                color = np.log1p(x["forward_cites"])
                label = "log(1 + forward citations)"
            fig, ax = plt.subplots(figsize=(7, 5))
            sc = ax.scatter(coords[:, 0], coords[:, 1], c=color, s=5, cmap="viridis", alpha=0.65)
            ax.set_title("Patent Citation-Space Map")
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(sc, ax=ax, label=label)
            fig.tight_layout()
            for ext in ("png", "svg", "pdf"):
                out = fig_dir / f"patent_citation_map.{ext}"
                fig.savefig(out, dpi=220)
                outputs.append(str(out))
            plt.close(fig)
    except Exception as exc:
        manifest["patent_map_error"] = str(exc)[:500]

    manifest["figures"] = outputs
    write_json(paths.manifests / "make_figures_manifest.json", manifest)
    return manifest
