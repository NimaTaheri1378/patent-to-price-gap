from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ..data_io import read_dataset
from ..manifest import base_manifest, write_json
from ..paths import load_paths


def _pretty_label(value: str) -> str:
    labels = {
        "capm": "CAPM",
        "ff3": "FF3",
        "ff5": "FF5",
        "ff5_mom": "FF5 + Momentum",
        "innovation_signal": "Innovation signal",
        "innovation_signal_wrds_proxy": "WRDS proxy",
        "novelty_self": "Self novelty",
        "novelty_market": "Market novelty",
        "crowding_local": "Local crowding",
        "obsolescence_hazard": "Obsolescence hazard",
        "embedding_grant_value": "Embedding value",
        "patent_set_pred": "Patent-set encoder",
        "vix_mean": "VIX",
        "term_spread_10y2y": "Term spread",
        "credit_spread_baa_aaa": "Credit spread",
        "analyst_coverage": "Analyst coverage",
        "ret_5d": "5 trading days",
        "ret_20d": "20 trading days",
        "ret_60d": "60 trading days",
    }
    return labels.get(value, value.replace("_", " "))


def _save_all(fig, fig_dir, stem: str, outputs: list[str]) -> None:
    for ext in ("png", "svg", "pdf"):
        out = fig_dir / f"{stem}.{ext}"
        fig.savefig(out, dpi=220, bbox_inches="tight")
        outputs.append(str(out))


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
            alpha = alpha.copy()
            alpha["spec_label"] = alpha["spec"].astype(str).map(_pretty_label)
            fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
            bars = ax.bar(alpha["spec_label"], alpha["alpha_annualized"], color="#b35c44")
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title("Factor-Adjusted Alpha")
            ax.set_ylabel("Annualized alpha")
            ymin = float(min(0, alpha["alpha_annualized"].min()))
            ymax = float(max(0, alpha["alpha_annualized"].max()))
            pad = max((ymax - ymin) * 0.18, 0.005)
            ax.set_ylim(ymin - pad, ymax + pad)
            ax.tick_params(axis="x", labelrotation=12)
            for bar, row in zip(bars, alpha.itertuples(index=False)):
                value = float(row.alpha_annualized)
                offset = -9 if value < 0 else 9
                va = "top" if value < 0 else "bottom"
                ax.annotate(
                    f"t={row.alpha_tstat_hac:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center",
                    va=va,
                    fontsize=8,
                )
            _save_all(fig, fig_dir, "factor_alpha", outputs)
            plt.close(fig)

    rank_ic_path = paths.outputs / "tables" / "signal_rank_ic_summary.parquet"
    if rank_ic_path.exists():
        rank_ic = pd.read_parquet(rank_ic_path)
        if not rank_ic.empty and {"label", "mean_ic"}.issubset(rank_ic.columns):
            rank_ic = rank_ic.sort_values("mean_ic").tail(10).copy()
            fig, ax = plt.subplots(figsize=(7.8, 4.8), constrained_layout=True)
            colors = np.where(rank_ic["mean_ic"] >= 0, "#2f6f5e", "#b35c44")
            ax.barh(rank_ic["label"], rank_ic["mean_ic"], color=colors)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_title("Signal Rank IC by Characteristic")
            ax.set_xlabel("Mean monthly Spearman IC")
            xmin, xmax = ax.get_xlim()
            span = xmax - xmin
            ax.set_xlim(xmin - 0.12 * span, xmax + 0.12 * span)
            if "ic_tstat" in rank_ic.columns:
                xmin, xmax = ax.get_xlim()
                span = xmax - xmin
                for y, row in enumerate(rank_ic.itertuples(index=False)):
                    val = float(row.mean_ic)
                    tstat = getattr(row, "ic_tstat", np.nan)
                    if pd.notna(tstat):
                        ax.text(val + (0.015 * span if val >= 0 else -0.015 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
            _save_all(fig, fig_dir, "signal_rank_ic", outputs)
            plt.close(fig)

    sort_summary_path = paths.outputs / "tables" / "signal_sort_summary.parquet"
    if sort_summary_path.exists():
        sort_summary = pd.read_parquet(sort_summary_path)
        if not sort_summary.empty and {"label", "mean_annualized"}.issubset(sort_summary.columns):
            sort_summary = sort_summary.sort_values("mean_annualized").tail(10).copy()
            fig, ax = plt.subplots(figsize=(8.0, 4.9), constrained_layout=True)
            colors = np.where(sort_summary["mean_annualized"] >= 0, "#2f6f5e", "#b35c44")
            ax.barh(sort_summary["label"], sort_summary["mean_annualized"], color=colors)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_title("High-minus-Low Returns by Patent Signal")
            ax.set_xlabel("Annualized high-minus-low return")
            xmin, xmax = ax.get_xlim()
            span = xmax - xmin
            ax.set_xlim(xmin - 0.12 * span, xmax + 0.12 * span)
            if "tstat_hac" in sort_summary.columns:
                xmin, xmax = ax.get_xlim()
                span = xmax - xmin
                for y, row in enumerate(sort_summary.itertuples(index=False)):
                    val = float(row.mean_annualized)
                    tstat = getattr(row, "tstat_hac", np.nan)
                    if pd.notna(tstat):
                        ax.text(val + (0.015 * span if val >= 0 else -0.015 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
            _save_all(fig, fig_dir, "signal_sort_summary", outputs)
            plt.close(fig)

    fmb_path = paths.outputs / "tables" / "fmb_horse_race.parquet"
    if fmb_path.exists():
        fmb = pd.read_parquet(fmb_path)
        keep_terms = {
            "innovation_signal_wrds_proxy",
            "novelty_self",
            "novelty_market",
            "crowding_local",
            "obsolescence_hazard",
            "embedding_grant_value",
            "patent_set_pred",
        }
        if not fmb.empty and {"spec", "term", "mean_coef"}.issubset(fmb.columns):
            use = fmb[(fmb["spec"].isin(["horse_race", "patent_set_horse_race"])) & (fmb["term"].isin(keep_terms))].copy()
            if not use.empty:
                use["plot_label"] = use["spec"].str.replace("_", " ", regex=False).str.title() + ": " + use["term"].map(_pretty_label)
                use = use.sort_values("mean_coef")
                fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
                colors = np.where(use["mean_coef"] >= 0, "#2f6f5e", "#b35c44")
                ax.barh(use["plot_label"], use["mean_coef"], color=colors)
                ax.axvline(0, color="black", lw=0.8)
                ax.set_title("Fama-MacBeth Patent Horse Race")
                ax.set_xlabel("Mean monthly coefficient, z-scored predictors")
                _save_all(fig, fig_dir, "fmb_horse_race", outputs)
                plt.close(fig)

    state_path = paths.outputs / "tables" / "state_dependent_sorts.parquet"
    if state_path.exists():
        state = pd.read_parquet(state_path)
        if not state.empty and {"state_var", "state_bucket", "mean_annualized"}.issubset(state.columns):
            state = state.copy()
            state["plot_label"] = state["state_var"].map(_pretty_label) + " " + state["state_bucket"].astype(str)
            state = state.sort_values("mean_annualized")
            fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
            colors = np.where(state["mean_annualized"] >= 0, "#2f6f5e", "#b35c44")
            ax.barh(state["plot_label"], state["mean_annualized"], color=colors)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_title("State-Dependent Patent Signal Returns")
            ax.set_xlabel("Annualized high-minus-low return")
            _save_all(fig, fig_dir, "state_dependent_sorts", outputs)
            plt.close(fig)

    event_het_path = paths.outputs / "tables" / "event_heterogeneity.parquet"
    if event_het_path.exists():
        event_het = pd.read_parquet(event_het_path)
        if not event_het.empty and {"partition_var", "horizon", "mean_high_low"}.issubset(event_het.columns):
            use = event_het[event_het["horizon"].astype(str).isin(["ret_20d", "ret_60d"])].copy()
            if not use.empty:
                use["plot_label"] = use["partition_var"].map(_pretty_label) + " / " + use["horizon"].map(_pretty_label)
                use = use.sort_values("mean_high_low")
                fig, ax = plt.subplots(figsize=(8.2, 5.0), constrained_layout=True)
                colors = np.where(use["mean_high_low"] >= 0, "#2f6f5e", "#b35c44")
                ax.barh(use["plot_label"], use["mean_high_low"], color=colors)
                ax.axvline(0, color="black", lw=0.8)
                ax.set_title("Patent Grant Event Heterogeneity")
                ax.set_xlabel("High-minus-low post-grant return")
                _save_all(fig, fig_dir, "event_heterogeneity", outputs)
                plt.close(fig)

    walk_summary_path = paths.outputs / "tables" / "walk_forward_summary.parquet"
    if walk_summary_path.exists():
        walk_summary = pd.read_parquet(walk_summary_path)
        if not walk_summary.empty and {"model", "mean_monthly_rank_ic"}.issubset(walk_summary.columns):
            use = walk_summary.sort_values("mean_monthly_rank_ic").copy()
            fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
            colors = np.where(use["mean_monthly_rank_ic"] >= 0, "#2f6f5e", "#b35c44")
            ax.barh(use["model"].str.replace("_", " ", regex=False).str.title(), use["mean_monthly_rank_ic"], color=colors)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_title("Strict Walk-Forward Model Rank IC")
            ax.set_xlabel("Mean monthly Spearman IC")
            if "monthly_rank_ic_tstat" in use.columns:
                xmin, xmax = ax.get_xlim()
                span = xmax - xmin if xmax > xmin else 1.0
                ax.set_xlim(xmin - 0.12 * span, xmax + 0.12 * span)
                xmin, xmax = ax.get_xlim()
                span = xmax - xmin
                for y, row in enumerate(use.itertuples(index=False)):
                    val = float(row.mean_monthly_rank_ic)
                    tstat = getattr(row, "monthly_rank_ic_tstat", np.nan)
                    if pd.notna(tstat):
                        ax.text(val + (0.02 * span if val >= 0 else -0.02 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
            _save_all(fig, fig_dir, "walk_forward_rank_ic", outputs)
            plt.close(fig)

    walk_decile_path = paths.outputs / "tables" / "walk_forward_deciles.parquet"
    if walk_decile_path.exists():
        walk_deciles = pd.read_parquet(walk_decile_path)
        if not walk_deciles.empty and {"model", "month", "cum_high_low"}.issubset(walk_deciles.columns):
            fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
            palette = {"elastic_net": "#26547c", "lightgbm": "#06a77d"}
            for model, g in walk_deciles.assign(month=pd.to_datetime(walk_deciles["month"])).groupby("model"):
                ax.plot(g["month"], g["cum_high_low"], label=model.replace("_", " ").title(), lw=2, color=palette.get(model, None))
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title("Strict Walk-Forward Cumulative High-minus-Low Return")
            ax.set_ylabel("Cumulative excess return")
            ax.set_xlabel("")
            ax.legend(frameon=False, loc="best")
            _save_all(fig, fig_dir, "walk_forward_cumulative", outputs)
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
            fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
            labels = {
                "novelty_self": "Self novelty",
                "novelty_market": "Market novelty",
                "crowding_local": "Local crowding",
            }
            for col, color in zip(["novelty_self", "novelty_market", "crowding_local"], ["#26547c", "#ef476f", "#06a77d"]):
                ax.plot(timeline["month"], timeline[col], label=labels[col], lw=2, color=color)
            ax.set_title("Patent Frontier Drift and Crowding")
            ax.set_ylabel("Six-month rolling mean")
            ax.set_xlabel("")
            ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
            _save_all(fig, fig_dir, "frontier_drift", outputs)
            plt.close(fig)

    attention_path = paths.outputs / "tables" / "patent_set_attention.parquet"
    if attention_path.exists():
        attention = pd.read_parquet(attention_path)
        if not attention.empty and {"patnum", "attention_weight"}.issubset(attention.columns):
            rendered_attention = False
            summary = (
                attention.groupby("patnum")
                .agg(mean_attention=("attention_weight", "mean"), selections=("attention_weight", "size"))
                .reset_index()
            )
            top_by_attention = summary.sort_values("mean_attention", ascending=False).head(18)
            flat_top = top_by_attention["mean_attention"].max() - top_by_attention["mean_attention"].min() < 0.02
            sparse_selections = summary["selections"].max() <= 2
            if flat_top and sparse_selections:
                fig, ax = plt.subplots(figsize=(7.5, 4.7), constrained_layout=True)
                weights = pd.to_numeric(attention["attention_weight"], errors="coerce").dropna()
                ax.hist(weights, bins=np.linspace(0, 1, 21), color="#2d6a8e", edgecolor="white")
                if not weights.empty:
                    ax.axvline(weights.median(), color="#b35c44", lw=1.5, label=f"Median {weights.median():.2f}")
                    ax.legend(frameon=False, loc="upper right")
                ax.set_title("Patent-Set Encoder Attention Concentration")
                ax.set_xlabel("Top selected patent attention weight")
                ax.set_ylabel("Firm-month count")
                _save_all(fig, fig_dir, "attention_heatmap", outputs)
                plt.close(fig)
                rendered_attention = True
            elif summary["mean_attention"].max() - summary["mean_attention"].min() < 0.02:
                top = summary.sort_values(["selections", "mean_attention"], ascending=False).head(18)
                values = top["selections"]
                xlabel = "Times selected as top-attended patent"
                title = "Patent-Set Encoder Attention Frequency"
            else:
                top = summary.sort_values("mean_attention", ascending=False).head(18)
                values = top["mean_attention"]
                xlabel = "Mean attention weight"
                title = "Patent-Set Encoder Attention"
            if not rendered_attention:
                fig, ax = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)
                ax.barh(top["patnum"].astype(str)[::-1], values.to_numpy()[::-1], color="#2d6a8e")
                ax.set_title(title)
                ax.set_xlabel(xlabel)
                _save_all(fig, fig_dir, "attention_heatmap", outputs)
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
