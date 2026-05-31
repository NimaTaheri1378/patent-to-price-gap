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

    cost_path = paths.outputs / "tables" / "transaction_cost_frontier.parquet"
    if cost_path.exists():
        cost = pd.read_parquet(cost_path)
        if not cost.empty and {"cost_bps_one_way", "mean_net"}.issubset(cost.columns):
            fig, ax1 = plt.subplots(figsize=(7, 4.2))
            line1 = ax1.plot(cost["cost_bps_one_way"], cost["mean_net"], marker="o", color="#2f6f5e", lw=2, label="Annualized net return")
            ax1.axhline(0, color="black", lw=0.8)
            ax1.set_title("Transaction-Cost Frontier")
            ax1.set_xlabel("One-way cost, bps")
            ax1.set_ylabel("Annualized net long-short return")
            lines = line1
            if "sharpe_net" in cost:
                ax2 = ax1.twinx()
                line2 = ax2.plot(cost["cost_bps_one_way"], cost["sharpe_net"], marker="s", color="#734f96", lw=1.5, label="Net Sharpe")
                ax2.set_ylabel("Net Sharpe")
                lines += line2
            ax1.legend(lines, [line.get_label() for line in lines], frameon=False, loc="lower left")
            fig.tight_layout()
            for ext in ("png", "svg", "pdf"):
                out = fig_dir / f"transaction_cost_frontier.{ext}"
                fig.savefig(out, dpi=220)
                outputs.append(str(out))
            plt.close(fig)

    alpha_path = paths.outputs / "tables" / "factor_alpha.parquet"
    if alpha_path.exists():
        alpha = pd.read_parquet(alpha_path)
        if not alpha.empty:
            fig, ax = plt.subplots(figsize=(7, 4.0))
            ax.bar(alpha["spec"], alpha["alpha_annualized"], color="#b35c44")
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title("Factor-Adjusted Alpha")
            ax.set_ylabel("Annualized alpha")
            for i, row in enumerate(alpha.itertuples(index=False)):
                ax.text(i, row.alpha_annualized, f"t={row.alpha_tstat_hac:.2f}", ha="center", va="bottom" if row.alpha_annualized >= 0 else "top", fontsize=8)
            fig.tight_layout()
            for ext in ("png", "svg", "pdf"):
                out = fig_dir / f"factor_alpha.{ext}"
                fig.savefig(out, dpi=220)
                outputs.append(str(out))
            plt.close(fig)

    emb_path = paths.processed / "patent_embeddings.parquet"
    if emb_path.exists():
        try:
            emb = pd.read_parquet(emb_path)
            if not emb.empty and "embedding" in emb:
                emb = emb.sample(min(len(emb), 30000), random_state=1378)
                matrix = np.vstack(emb["embedding"].map(lambda x: np.asarray(x, dtype="float32")).to_numpy())
                coords = PCA(n_components=2, random_state=1378).fit_transform(matrix)
                cpc = emb.get("cpc_group", pd.Series("", index=emb.index)).fillna("").astype(str).str[:1]
                categories = {name: i for i, name in enumerate(sorted(cpc.replace("", "unknown").unique()))}
                colors = cpc.replace("", "unknown").map(categories).to_numpy()
                fig, ax = plt.subplots(figsize=(7, 5))
                sc = ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=5, cmap="tab20", alpha=0.65)
                ax.set_title("Technology-Space Map from Patent Text Embeddings")
                ax.set_xticks([])
                ax.set_yticks([])
                cbar = fig.colorbar(sc, ax=ax, ticks=list(categories.values())[:20])
                cbar.ax.set_yticklabels(list(categories.keys())[:20])
                cbar.set_label("CPC section")
                fig.tight_layout()
                for ext in ("png", "svg", "pdf"):
                    out = fig_dir / f"technology_space_map.{ext}"
                    fig.savefig(out, dpi=220)
                    outputs.append(str(out))
                plt.close(fig)
        except Exception as exc:
            manifest["technology_map_error"] = str(exc)[:500]

    frontier_path = paths.processed / "patent_month_vectors.parquet"
    if frontier_path.exists():
        frontier = pd.read_parquet(frontier_path)
        if not frontier.empty and {"month", "novelty_self", "novelty_market", "crowding_local"}.issubset(frontier.columns):
            timeline = (
                frontier.assign(month=pd.to_datetime(frontier["month"]))
                .groupby("month")[["novelty_self", "novelty_market", "crowding_local"]]
                .mean()
                .rolling(6, min_periods=2)
                .mean()
                .reset_index()
            )
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for col, color in zip(["novelty_self", "novelty_market", "crowding_local"], ["#26547c", "#ef476f", "#06a77d"]):
                ax.plot(timeline["month"], timeline[col], label=col, lw=2, color=color)
            ax.set_title("Patent Frontier Drift and Crowding")
            ax.set_ylabel("Six-month rolling mean")
            ax.set_xlabel("")
            ax.legend(frameon=False, ncol=3, fontsize=8)
            fig.tight_layout()
            for ext in ("png", "svg", "pdf"):
                out = fig_dir / f"frontier_drift.{ext}"
                fig.savefig(out, dpi=220)
                outputs.append(str(out))
            plt.close(fig)

    attention_path = paths.outputs / "tables" / "patent_set_attention.parquet"
    if attention_path.exists():
        attention = pd.read_parquet(attention_path)
        if not attention.empty and {"patnum", "attention_weight"}.issubset(attention.columns):
            top = attention.groupby("patnum")["attention_weight"].mean().sort_values(ascending=False).head(20)
            fig, ax = plt.subplots(figsize=(7, 4.8))
            ax.barh(top.index.astype(str)[::-1], top.values[::-1], color="#2d6a8e")
            ax.set_title("Patent-Set Encoder Attention")
            ax.set_xlabel("Mean attention weight")
            fig.tight_layout()
            for ext in ("png", "svg", "pdf"):
                out = fig_dir / f"attention_heatmap.{ext}"
                fig.savefig(out, dpi=220)
                outputs.append(str(out))
            plt.close(fig)

    baseline_manifest_path = paths.manifests / "train_baselines_manifest.json"
    if baseline_manifest_path.exists():
        try:
            import json

            metrics = json.loads(baseline_manifest_path.read_text(encoding="utf-8")).get("ml_metrics", {})
            importance = metrics.get("lightgbm_feature_importance", {})
            if importance:
                imp = pd.Series(importance).sort_values(ascending=True).tail(20)
                fig, ax = plt.subplots(figsize=(7, 5))
                ax.barh(imp.index, imp.values, color="#5d737e")
                ax.set_title("LightGBM Feature Importance")
                ax.set_xlabel("Split importance")
                fig.tight_layout()
                for ext in ("png", "svg", "pdf"):
                    out = fig_dir / f"feature_importance.{ext}"
                    fig.savefig(out, dpi=220)
                    outputs.append(str(out))
                plt.close(fig)
        except Exception as exc:
            manifest["feature_importance_error"] = str(exc)[:500]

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
