from __future__ import annotations

import textwrap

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
        "5d": "5 trading days",
        "20d": "20 trading days",
        "60d": "60 trading days",
        "queue_pendency_lfo_days": "Queue pendency",
        "pendency_residual_days": "Pendency residual",
        "pendency_days": "Own pendency",
        "pre": "Pre-event",
        "post": "Post-event",
        "post_minus_pre": "Post minus pre",
        "actual": "Actual grant",
        "lag_180d": "Fake date -180d",
        "lag_365d": "Fake date -365d",
        "actual_minus_lag_180d": "Actual - fake -180d",
        "actual_minus_lag_365d": "Actual - fake -365d",
        "grant_value_proxy": "Grant-value proxy",
        "all": "All",
        "nonmicrocap": "Ex micro",
        "mega_cap_excluded": "Ex mega",
        "liquid_price5": "Liquid, price >= 5",
        "high_rd": "High R&D",
        "low_analyst_coverage": "Low analyst coverage",
        "high_analyst_dispersion": "High analyst dispersion",
        "high_intangible_gap": "High patent-accounting gap",
        "signal_x_channel": "Signal x channel",
        "channel_z": "Channel",
        "signal_z": "Signal",
        "patent_active": "Patent-active",
        "top_patent_stock_excluded": "Ex top patent stock",
        "top_patent_value_excluded": "Ex top patent value",
        "industry_neutral": "Industry neutral",
        "delay_1m": "Delay 1m",
        "delay_2m": "Delay 2m",
        "monthly_rank_ic": "Rank IC",
        "high_low_return": "High-minus-low",
        "monthly": "Monthly",
        "event": "Event",
        "walk_lightgbm": "Walk-forward LightGBM",
        "walk_elastic_net": "Walk-forward Elastic Net",
        "controls_only": "Controls only",
        "wrds_patent": "WRDS patent + controls",
        "semantic_patent": "Semantic patent + controls",
        "full": "Full feature set",
        "one_way": "One-way",
        "two_way": "Two-way",
        "vix_mean": "VIX",
        "term_spread_10y2y": "Term spread",
        "credit_spread_baa_aaa": "Credit spread",
        "fii5": "5y real yield",
        "reaintratrearat10y": "10y real rate",
        "gs5": "5y Treasury yield",
    }
    return labels.get(value, value.replace("_", " "))


def _model_label(value: str) -> str:
    labels = {"elastic_net": "Elastic Net", "lightgbm": "LightGBM"}
    return labels.get(str(value), str(value).replace("_", " ").title())


def _sleeve_label(value: str) -> str:
    text = str(value)
    replacements = {
        "broad_walk_lightgbm": "Broad LightGBM",
        "patent_intensive_walk_lightgbm": "Patent-intensive LightGBM",
        "broad_innovation_signal": "Broad innovation signal",
    }
    if text in replacements:
        return replacements[text]
    if text.startswith("event_"):
        body = text.removeprefix("event_")
        horizon = ""
        for suffix in ("_5d", "_20d", "_60d"):
            if body.endswith(suffix):
                body = body[: -len(suffix)]
                horizon = suffix.removeprefix("_")
                break
        return f"Event {_pretty_label(body)} / {horizon}" if horizon else f"Event {_pretty_label(body)}"
    return text.replace("_", " ").title()


def _compact_model_selection_label(value: str) -> str:
    text = str(value).replace("Lightgbm", "LightGBM")
    replacements = {
        "Elastic Net": "EN",
        "LightGBM": "LGBM",
        "Ablation ": "",
        "Walk-forward ": "WF ",
        " / ": " ",
        " + controls": "",
        "feature set": "features",
        "Patent-intensive": "Patent-int.",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def _wrap_axis_label(value: str, width: int = 34) -> str:
    return "\n".join(textwrap.wrap(str(value), width=width, break_long_words=False))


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

    sleeve_summary_path = paths.outputs / "tables" / "portfolio_sleeve_summary.parquet"
    if sleeve_summary_path.exists():
        sleeve = pd.read_parquet(sleeve_summary_path)
        if not sleeve.empty and {"sleeve", "sleeve_type", "mean_return"}.issubset(sleeve.columns):
            use = sleeve.copy()
            use["plot_return"] = np.where(use["sleeve_type"].eq("monthly") & use["annualized_return"].notna(), use["annualized_return"], use["mean_return"])
            use["plot_label"] = use["sleeve"].map(_sleeve_label)
            use = use.sort_values("plot_return")
            if len(use) > 16:
                use = use.tail(16)
            fig, ax = plt.subplots(figsize=(8.4, 5.4), constrained_layout=True)
            colors = np.where(use["plot_return"] >= 0, "#2f6f5e", "#b35c44")
            ax.barh(use["plot_label"], use["plot_return"], color=colors)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_title("Portfolio Sleeves")
            ax.set_xlabel("Annualized monthly return or event-window return")
            if "tstat_hac" in use.columns:
                xmin, xmax = ax.get_xlim()
                span = xmax - xmin if xmax > xmin else 1.0
                ax.set_xlim(xmin - 0.14 * span, xmax + 0.14 * span)
                xmin, xmax = ax.get_xlim()
                span = xmax - xmin
                for y, row in enumerate(use.itertuples(index=False)):
                    val = float(row.plot_return)
                    tstat = getattr(row, "tstat_hac", np.nan)
                    if pd.notna(tstat):
                        ax.text(val + (0.016 * span if val >= 0 else -0.016 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
            _save_all(fig, fig_dir, "portfolio_sleeve_summary", outputs)
            plt.close(fig)

    sleeve_cost_path = paths.outputs / "tables" / "portfolio_sleeve_costs.parquet"
    if sleeve_cost_path.exists():
        sleeve_cost = pd.read_parquet(sleeve_cost_path)
        if not sleeve_cost.empty and {"sleeve", "cost_bps_one_way", "net_mean_return"}.issubset(sleeve_cost.columns):
            use = sleeve_cost[sleeve_cost["cost_bps_one_way"].isin([5, 10, 25, 50])].copy()
            use["plot_return"] = np.where(use["net_annualized_return"].notna(), use["net_annualized_return"], use["net_mean_return"])
            keep = use.groupby("sleeve")["plot_return"].mean().abs().sort_values().tail(5).index
            use = use[use["sleeve"].isin(keep)].copy()
            if not use.empty:
                fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
                for sleeve_name, group in use.sort_values("cost_bps_one_way").groupby("sleeve"):
                    ax.plot(group["cost_bps_one_way"], group["plot_return"], marker="o", lw=1.8, label=_sleeve_label(str(sleeve_name)))
                ax.axhline(0, color="black", lw=0.8)
                ax.set_title("Portfolio Sleeve Cost Frontier")
                ax.set_xlabel("One-way cost, bps")
                ax.set_ylabel("Net return")
                ax.legend(frameon=False, fontsize=8, loc="best")
                _save_all(fig, fig_dir, "portfolio_sleeve_costs", outputs)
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

    macro_interaction_path = paths.outputs / "tables" / "macro_interaction_summary.parquet"
    macro_sort_path = paths.outputs / "tables" / "macro_state_sort_summary.parquet"
    if macro_interaction_path.exists() or macro_sort_path.exists():
        macro = pd.read_parquet(macro_interaction_path) if macro_interaction_path.exists() else pd.DataFrame()
        macro_sort = pd.read_parquet(macro_sort_path) if macro_sort_path.exists() else pd.DataFrame()
        have_macro = not macro.empty and {"signal_label", "state_label", "interaction_annualized", "interaction_tstat_hac"}.issubset(macro.columns)
        have_sort = not macro_sort.empty and {"signal_label", "state_label", "high_minus_low_annualized", "high_minus_low_tstat_hac"}.issubset(macro_sort.columns)
        if have_macro or have_sort:
            fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), constrained_layout=True)
            if have_macro:
                use = macro.copy()
                use["interaction_annualized"] = pd.to_numeric(use["interaction_annualized"], errors="coerce")
                use["interaction_tstat_hac"] = pd.to_numeric(use["interaction_tstat_hac"], errors="coerce")
                use = use.dropna(subset=["interaction_annualized"])
                use["importance"] = use["interaction_tstat_hac"].abs().fillna(0) + use["interaction_annualized"].abs()
                use = use.sort_values("importance").tail(10).sort_values("interaction_annualized")
                labels = (use["signal_label"].astype(str) + " x " + use["state_label"].astype(str)).map(lambda x: _wrap_axis_label(x, width=34))
                axes[0].barh(labels, use["interaction_annualized"], color=np.where(use["interaction_annualized"] >= 0, "#2f6f5e", "#b35c44"))
                axes[0].axvline(0, color="black", lw=0.8)
                axes[0].set_title("Macro-Conditional Signal Slopes")
                axes[0].set_xlabel("Annualized interaction coefficient")
                xmin, xmax = axes[0].get_xlim()
                span = xmax - xmin if xmax > xmin else 1.0
                axes[0].set_xlim(xmin - 0.12 * span, xmax + 0.12 * span)
                xmin, xmax = axes[0].get_xlim()
                span = xmax - xmin
                for y, row in enumerate(use.itertuples(index=False)):
                    val = float(row.interaction_annualized)
                    tstat = getattr(row, "interaction_tstat_hac", np.nan)
                    if pd.notna(tstat):
                        axes[0].text(val + (0.014 * span if val >= 0 else -0.014 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
            else:
                axes[0].axis("off")
            if have_sort:
                use = macro_sort.copy()
                use["high_minus_low_annualized"] = pd.to_numeric(use["high_minus_low_annualized"], errors="coerce")
                use["high_minus_low_tstat_hac"] = pd.to_numeric(use["high_minus_low_tstat_hac"], errors="coerce")
                use = use.dropna(subset=["high_minus_low_annualized"])
                use["importance"] = use["high_minus_low_tstat_hac"].abs().fillna(0) + use["high_minus_low_annualized"].abs()
                use = use.sort_values("importance").tail(10).sort_values("high_minus_low_annualized")
                labels = (use["signal_label"].astype(str) + " x " + use["state_label"].astype(str)).map(lambda x: _wrap_axis_label(x, width=34))
                axes[1].barh(labels, use["high_minus_low_annualized"], color=np.where(use["high_minus_low_annualized"] >= 0, "#2f6f5e", "#b35c44"))
                axes[1].axvline(0, color="black", lw=0.8)
                axes[1].set_title("High-State minus Low-State Sort Returns")
                axes[1].set_xlabel("Annualized H-L differential")
                xmin, xmax = axes[1].get_xlim()
                span = xmax - xmin if xmax > xmin else 1.0
                axes[1].set_xlim(xmin - 0.12 * span, xmax + 0.12 * span)
                xmin, xmax = axes[1].get_xlim()
                span = xmax - xmin
                for y, row in enumerate(use.itertuples(index=False)):
                    val = float(row.high_minus_low_annualized)
                    tstat = getattr(row, "high_minus_low_tstat_hac", np.nan)
                    if pd.notna(tstat):
                        axes[1].text(val + (0.014 * span if val >= 0 else -0.014 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
            else:
                axes[1].axis("off")
            _save_all(fig, fig_dir, "macro_interactions", outputs)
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

    queue_event_path = paths.outputs / "tables" / "queue_event_sorts.parquet"
    if queue_event_path.exists():
        queue = pd.read_parquet(queue_event_path)
        if not queue.empty and {"partition_var", "horizon", "mean_high_low"}.issubset(queue.columns):
            use = queue[queue["horizon"].astype(str).isin(["ret_20d", "ret_60d"])].copy()
            if not use.empty:
                use["plot_label"] = use["partition_var"].map(_pretty_label) + " / " + use["horizon"].map(_pretty_label)
                use = use.sort_values("mean_high_low")
                fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
                colors = np.where(use["mean_high_low"] >= 0, "#2f6f5e", "#b35c44")
                ax.barh(use["plot_label"], use["mean_high_low"], color=colors)
                ax.axvline(0, color="black", lw=0.8)
                ax.set_title("Queue-Timing Event Sorts")
                ax.set_xlabel("High-minus-low post-grant return")
                if "tstat_hac" in use.columns:
                    xmin, xmax = ax.get_xlim()
                    span = xmax - xmin if xmax > xmin else 1.0
                    ax.set_xlim(xmin - 0.14 * span, xmax + 0.14 * span)
                    xmin, xmax = ax.get_xlim()
                    span = xmax - xmin
                    for y, row in enumerate(use.itertuples(index=False)):
                        val = float(row.mean_high_low)
                        tstat = getattr(row, "tstat_hac", np.nan)
                        if pd.notna(tstat):
                            ax.text(val + (0.018 * span if val >= 0 else -0.018 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
                _save_all(fig, fig_dir, "queue_timing_event_sorts", outputs)
                plt.close(fig)

    pretrend_path = paths.outputs / "tables" / "event_pretrend_summary.parquet"
    if pretrend_path.exists():
        pretrend = pd.read_parquet(pretrend_path)
        if not pretrend.empty and {"horizon", "window", "mean_return"}.issubset(pretrend.columns):
            keep_windows = ["pre", "post", "post_minus_pre"]
            use = pretrend[pretrend["window"].isin(keep_windows)].copy()
            if not use.empty:
                order = ["5d", "20d", "60d"]
                pivot = use.pivot_table(index="horizon", columns="window", values="mean_return", aggfunc="mean").reindex(order)
                pivot = pivot[[c for c in keep_windows if c in pivot.columns]]
                x = np.arange(len(pivot.index))
                width = 0.24
                colors = {"pre": "#7f8c8d", "post": "#2f6f5e", "post_minus_pre": "#b35c44"}
                fig, ax = plt.subplots(figsize=(7.8, 4.7), constrained_layout=True)
                for idx, col in enumerate(pivot.columns):
                    ax.bar(x + (idx - (len(pivot.columns) - 1) / 2) * width, pivot[col], width=width, label=_pretty_label(col), color=colors.get(col))
                ax.axhline(0, color="black", lw=0.8)
                ax.set_title("Patent Grant Event Pre-Trend Placebo")
                ax.set_ylabel("Mean return around grant event")
                ax.set_xticks(x)
                ax.set_xticklabels([_pretty_label(h) for h in pivot.index])
                ax.legend(frameon=False, loc="best")
                _save_all(fig, fig_dir, "event_pretrend_placebo", outputs)
                plt.close(fig)

    timing_path = paths.outputs / "tables" / "event_timing_placebo_summary.parquet"
    if timing_path.exists():
        timing = pd.read_parquet(timing_path)
        if not timing.empty and {"horizon", "window", "mean_return"}.issubset(timing.columns):
            keep_windows = ["actual", "lag_180d", "lag_365d"]
            use = timing[timing["window"].isin(keep_windows)].copy()
            if not use.empty:
                order = ["5d", "20d", "60d"]
                pivot = use.pivot_table(index="horizon", columns="window", values="mean_return", aggfunc="mean").reindex(order)
                pivot = pivot[[c for c in keep_windows if c in pivot.columns]]
                x = np.arange(len(pivot.index))
                width = 0.24
                colors = {"actual": "#2f6f5e", "lag_180d": "#7f8c8d", "lag_365d": "#b35c44"}
                fig, ax = plt.subplots(figsize=(7.9, 4.7), constrained_layout=True)
                for idx, col in enumerate(pivot.columns):
                    ax.bar(x + (idx - (len(pivot.columns) - 1) / 2) * width, pivot[col], width=width, label=_pretty_label(col), color=colors.get(col))
                ax.axhline(0, color="black", lw=0.8)
                ax.set_title("Fake Grant-Date Event Placebos")
                ax.set_ylabel("Mean post-event return")
                ax.set_xticks(x)
                ax.set_xticklabels([_pretty_label(h) for h in pivot.index])
                ax.legend(frameon=False, loc="best")
                _save_all(fig, fig_dir, "event_timing_placebos", outputs)
                plt.close(fig)

    within_path = paths.outputs / "tables" / "event_within_firm_summary.parquet"
    if within_path.exists():
        within = pd.read_parquet(within_path)
        if not within.empty and {"signal", "horizon", "mean_slope"}.issubset(within.columns):
            use = within[within["horizon"].astype(str).isin(["20d", "60d"])].copy()
            if not use.empty:
                use["plot_label"] = use["signal"].map(_pretty_label) + " / " + use["horizon"].map(_pretty_label)
                use = use.sort_values("mean_slope")
                fig, ax = plt.subplots(figsize=(8.4, 5.4), constrained_layout=True)
                colors = np.where(use["mean_slope"] >= 0, "#2f6f5e", "#b35c44")
                ax.barh(use["plot_label"], use["mean_slope"], color=colors)
                ax.axvline(0, color="black", lw=0.8)
                ax.set_title("Within-Firm Patent Grant Event Slopes")
                ax.set_xlabel("Post-grant return per within-firm signal SD")
                if "tstat_hac" in use.columns:
                    xmin, xmax = ax.get_xlim()
                    span = xmax - xmin if xmax > xmin else 1.0
                    ax.set_xlim(xmin - 0.14 * span, xmax + 0.14 * span)
                    xmin, xmax = ax.get_xlim()
                    span = xmax - xmin
                    for y, row in enumerate(use.itertuples(index=False)):
                        val = float(row.mean_slope)
                        tstat = getattr(row, "tstat_hac", np.nan)
                        if pd.notna(tstat):
                            ax.text(val + (0.016 * span if val >= 0 else -0.016 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
                _save_all(fig, fig_dir, "event_within_firm_slopes", outputs)
                plt.close(fig)

    walk_summary_path = paths.outputs / "tables" / "walk_forward_summary.parquet"
    if walk_summary_path.exists():
        walk_summary = pd.read_parquet(walk_summary_path)
        if not walk_summary.empty and {"model", "mean_monthly_rank_ic"}.issubset(walk_summary.columns):
            use = walk_summary.sort_values("mean_monthly_rank_ic").copy()
            fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
            colors = np.where(use["mean_monthly_rank_ic"] >= 0, "#2f6f5e", "#b35c44")
            ax.barh(use["model"].map(_model_label), use["mean_monthly_rank_ic"], color=colors)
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
                ax.plot(g["month"], g["cum_high_low"], label=_model_label(model), lw=2, color=palette.get(model, None))
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title("Strict Walk-Forward Cumulative High-minus-Low Return")
            ax.set_ylabel("Cumulative excess return")
            ax.set_xlabel("")
            ax.legend(frameon=False, loc="best")
            _save_all(fig, fig_dir, "walk_forward_cumulative", outputs)
            plt.close(fig)

    holding_path = paths.outputs / "tables" / "holding_period_summary.parquet"
    if holding_path.exists():
        holding = pd.read_parquet(holding_path)
        required = {"model", "horizon_months", "annualized_high_low"}
        if not holding.empty and required.issubset(holding.columns):
            use = holding.copy()
            use["horizon_months"] = pd.to_numeric(use["horizon_months"], errors="coerce")
            use["annualized_high_low"] = pd.to_numeric(use["annualized_high_low"], errors="coerce")
            use = use.dropna(subset=["horizon_months", "annualized_high_low"]).sort_values(["model", "horizon_months"])
            if not use.empty:
                fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
                palette = {"elastic_net": "#26547c", "lightgbm": "#2f6f5e"}
                for model, group in use.groupby("model"):
                    ax.plot(group["horizon_months"], group["annualized_high_low"], marker="o", lw=2, label=_model_label(str(model)), color=palette.get(str(model)))
                    if "high_low_tstat_hac" in group.columns:
                        for row in group.itertuples(index=False):
                            tstat = getattr(row, "high_low_tstat_hac", np.nan)
                            if pd.notna(tstat):
                                ax.annotate(f"t={tstat:.1f}", xy=(row.horizon_months, row.annualized_high_low), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
                ax.axhline(0, color="black", lw=0.8)
                ax.set_title("Walk-Forward Holding-Period Decay")
                ax.set_xlabel("Holding horizon, months")
                ax.set_ylabel("Annualized high-minus-low return")
                ax.set_xticks(sorted(use["horizon_months"].unique()))
                ax.legend(frameon=False, loc="best")
                _save_all(fig, fig_dir, "holding_period_decay", outputs)
                plt.close(fig)

    risk_path = paths.outputs / "tables" / "portfolio_risk_summary.parquet"
    if risk_path.exists():
        risk = pd.read_parquet(risk_path)
        required = {"strategy_label", "net_sharpe", "net_max_drawdown", "net_annualized"}
        if not risk.empty and required.issubset(risk.columns):
            use = risk.copy()
            for col in ["net_sharpe", "net_max_drawdown", "net_annualized"]:
                use[col] = pd.to_numeric(use[col], errors="coerce")
            use = use.dropna(subset=["net_sharpe", "net_max_drawdown", "net_annualized"])
            if not use.empty:
                use["importance"] = use["net_sharpe"].abs() + use["net_annualized"].abs()
                use = use.sort_values("importance").tail(12).sort_values("net_sharpe")
                fig, axes = plt.subplots(1, 2, figsize=(10.8, max(4.8, 0.34 * len(use) + 1.4)), constrained_layout=True)
                colors = np.where(use["net_annualized"] >= 0, "#2f6f5e", "#b35c44")
                axes[0].barh(use["strategy_label"], use["net_sharpe"], color=colors)
                axes[0].axvline(0, color="black", lw=0.8)
                axes[0].set_title("Net Sharpe After Costs", pad=12)
                axes[0].set_xlabel("Sharpe after costs")
                axes[1].barh(use["strategy_label"], use["net_max_drawdown"], color="#455a64")
                axes[1].axvline(0, color="black", lw=0.8)
                axes[1].set_title("Net Drawdown", pad=12)
                axes[1].set_xlabel("Maximum drawdown")
                _save_all(fig, fig_dir, "portfolio_risk_diagnostics", outputs)
                plt.close(fig)

    implementation_path = paths.outputs / "tables" / "implementation_strategy_summary.parquet"
    if implementation_path.exists():
        implementation = pd.read_parquet(implementation_path)
        required = {
            "model",
            "feature_group",
            "quantiles",
            "strategy_label",
            "top_net_excess_annualized",
            "top_net_minus_benchmark_annualized",
            "net_high_low_annualized",
            "top_net_minus_benchmark_sharpe",
            "net_high_low_sharpe",
        }
        if not implementation.empty and required.issubset(implementation.columns):
            use = implementation[implementation["model"].astype(str).eq("lightgbm") & implementation["quantiles"].eq(10)].copy()
            if use.empty:
                use = implementation[implementation["quantiles"].eq(pd.to_numeric(implementation["quantiles"], errors="coerce").max())].copy()
            order = {"controls_only": 0, "wrds_patent": 1, "semantic_patent": 2, "full": 3}
            use["order"] = use["feature_group"].map(order).fillna(99).astype(int)
            for col in [
                "top_net_excess_annualized",
                "top_net_minus_benchmark_annualized",
                "net_high_low_annualized",
                "top_net_minus_benchmark_tstat_hac",
                "net_high_low_tstat_hac",
                "top_net_minus_benchmark_sharpe",
                "net_high_low_sharpe",
            ]:
                if col in use.columns:
                    use[col] = pd.to_numeric(use[col], errors="coerce")
            use = use.dropna(subset=["top_net_minus_benchmark_annualized", "net_high_low_annualized"]).sort_values("order")
            if not use.empty:
                labels = [_wrap_axis_label(_pretty_label(str(x)), width=28) for x in use["feature_group"]]
                y = np.arange(len(use))
                fig, axes = plt.subplots(1, 2, figsize=(12.6, max(4.8, 0.44 * len(use) + 1.6)), constrained_layout=True)
                width = 0.25
                axes[0].barh(y + width, use["top_net_excess_annualized"], height=width, label="Top decile net", color="#7f8c8d")
                axes[0].barh(y, use["top_net_minus_benchmark_annualized"], height=width, label="Top minus universe", color="#2f6f5e")
                axes[0].barh(y - width, use["net_high_low_annualized"], height=width, label="Top minus bottom", color="#4f7cac")
                axes[0].axvline(0, color="black", lw=0.8)
                axes[0].set_yticks(y)
                axes[0].set_yticklabels(labels)
                axes[0].set_title("Implementation Return Frontier")
                axes[0].set_xlabel("Annualized return after costs")
                axes[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
                axes[1].barh(y + width / 2, use["top_net_minus_benchmark_sharpe"], height=width, label="Top minus universe", color="#2f6f5e")
                axes[1].barh(y - width / 2, use["net_high_low_sharpe"], height=width, label="Top minus bottom", color="#4f7cac")
                axes[1].axvline(0, color="black", lw=0.8)
                axes[1].set_yticks(y)
                axes[1].set_yticklabels(labels)
                axes[1].set_title("Net Sharpe")
                axes[1].set_xlabel("Sharpe")
                axes[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
                _save_all(fig, fig_dir, "implementation_strategy_diagnostics", outputs)
                plt.close(fig)

    stability_path = paths.outputs / "tables" / "strategy_stability_summary.parquet"
    if stability_path.exists():
        stability = pd.read_parquet(stability_path)
        required = {"strategy_label", "full_net_annualized", "worst_split_net_annualized", "last_split_net_annualized"}
        if not stability.empty and required.issubset(stability.columns):
            use = stability.copy()
            for col in ["full_net_annualized", "worst_split_net_annualized", "last_split_net_annualized"]:
                use[col] = pd.to_numeric(use[col], errors="coerce")
            use = use.dropna(subset=["full_net_annualized", "worst_split_net_annualized"])
            if not use.empty:
                use["rank_score"] = use["full_net_annualized"] + use["worst_split_net_annualized"]
                use = use.sort_values("rank_score").tail(10)
                labels = [_wrap_axis_label(str(label), width=34) for label in use["strategy_label"]]
                y = np.arange(len(use))
                fig, ax = plt.subplots(figsize=(10.8, max(4.8, 0.42 * len(use) + 1.4)), constrained_layout=True)
                width = 0.26
                ax.barh(y + width, use["full_net_annualized"], height=width, label="Full OOS", color=np.where(use["full_net_annualized"] >= 0, "#2f6f5e", "#b35c44"))
                ax.barh(y, use["last_split_net_annualized"], height=width, label="Late split", color="#4f7cac")
                ax.barh(y - width, use["worst_split_net_annualized"], height=width, label="Worst split", color="#7f8c8d")
                ax.axvline(0, color="black", lw=0.8)
                ax.set_yticks(y)
                ax.set_yticklabels(labels)
                ax.set_title("Strategy Stability Across Out-of-Sample Splits")
                ax.set_xlabel("Annualized net return")
                ax.legend(frameon=False, fontsize=8, loc="best")
                _save_all(fig, fig_dir, "strategy_stability_diagnostics", outputs)
                plt.close(fig)

    cost_drag_path = paths.outputs / "tables" / "cost_drag_summary.parquet"
    if cost_drag_path.exists():
        cost_drag = pd.read_parquet(cost_drag_path)
        req = {"strategy", "strategy_label", "cost_model", "cost_bps", "gross_return_annualized", "net_return_annualized", "cost_drag_annualized"}
        if not cost_drag.empty and req.issubset(cost_drag.columns):
            use = cost_drag[cost_drag["cost_bps"].eq(10)].copy()
            if use.empty:
                use = cost_drag[cost_drag["cost_bps"].eq(pd.to_numeric(cost_drag["cost_bps"], errors="coerce").min())].copy()
            if "turnover_observed_share" in use.columns:
                use = use[pd.to_numeric(use["turnover_observed_share"], errors="coerce").fillna(0.0).gt(0)].copy()
            for col in ["gross_return_annualized", "net_return_annualized", "cost_drag_annualized"]:
                use[col] = pd.to_numeric(use[col], errors="coerce")
            two_way = use[use["cost_model"].astype(str).eq("two_way")].dropna(subset=["net_return_annualized"]).copy()
            if not two_way.empty:
                top = two_way.sort_values("net_return_annualized").tail(8)
                strategies = top["strategy"].astype(str).tolist()
                labels = top.set_index("strategy")["strategy_label"].to_dict()
                fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6), constrained_layout=True)
                ordered_labels = [_wrap_axis_label(labels.get(s, s), width=30) for s in strategies]
                y = np.arange(len(strategies))
                gross = use.drop_duplicates("strategy").set_index("strategy").reindex(strategies)["gross_return_annualized"]
                one = use[use["cost_model"].astype(str).eq("one_way")].set_index("strategy").reindex(strategies)["net_return_annualized"]
                two = use[use["cost_model"].astype(str).eq("two_way")].set_index("strategy").reindex(strategies)["net_return_annualized"]
                width = 0.24
                axes[0].barh(y + width, gross, height=width, label="Gross", color="#7f8c8d")
                axes[0].barh(y, one, height=width, label="One-way net", color="#2f6f5e")
                axes[0].barh(y - width, two, height=width, label="Two-way net", color="#b35c44")
                axes[0].axvline(0, color="black", lw=0.8)
                axes[0].set_yticks(y)
                axes[0].set_yticklabels(ordered_labels)
                axes[0].set_title("One-Way and Two-Way Cost Drag")
                axes[0].set_xlabel("Annualized return at 10 bps")
                axes[0].legend(frameon=False, fontsize=8, loc="best")
                frontier = cost_drag[cost_drag["strategy"].astype(str).eq(strategies[-1])].copy()
                for model, color in [("one_way", "#2f6f5e"), ("two_way", "#b35c44")]:
                    group = frontier[frontier["cost_model"].astype(str).eq(model)].sort_values("cost_bps")
                    if not group.empty:
                        axes[1].plot(group["cost_bps"], group["net_return_annualized"], marker="o", lw=2, label=_pretty_label(model), color=color)
                axes[1].axhline(0, color="black", lw=0.8)
                axes[1].set_title(_wrap_axis_label(f"Cost Frontier: {labels.get(strategies[-1], strategies[-1])}", width=38))
                axes[1].set_xlabel("Transaction cost, bps")
                axes[1].set_ylabel("Annualized net return")
                axes[1].legend(frameon=False, loc="best")
                _save_all(fig, fig_dir, "cost_drag_diagnostics", outputs)
                plt.close(fig)

    exposure_summary_path = paths.outputs / "tables" / "factor_exposure_summary.parquet"
    exposure_loadings_path = paths.outputs / "tables" / "factor_loadings.parquet"
    if exposure_summary_path.exists() and exposure_loadings_path.exists():
        exposure = pd.read_parquet(exposure_summary_path)
        loadings = pd.read_parquet(exposure_loadings_path)
        req_summary = {"strategy", "strategy_label", "return_type", "spec", "alpha_annualized"}
        req_loadings = {"strategy", "return_type", "spec", "factor_label", "beta"}
        if not exposure.empty and not loadings.empty and req_summary.issubset(exposure.columns) and req_loadings.issubset(loadings.columns):
            use_summary = exposure[exposure["return_type"].astype(str).eq("net") & exposure["spec"].astype(str).eq("ff5_mom")].copy()
            use_loadings = loadings[loadings["return_type"].astype(str).eq("net") & loadings["spec"].astype(str).eq("ff5_mom")].copy()
            if not use_summary.empty and not use_loadings.empty:
                use_summary["alpha_annualized"] = pd.to_numeric(use_summary["alpha_annualized"], errors="coerce")
                keep = use_summary.dropna(subset=["alpha_annualized"]).sort_values("alpha_annualized", key=lambda s: s.abs()).tail(10)
                use_loadings = use_loadings[use_loadings["strategy"].isin(set(keep["strategy"]))].copy()
                use_loadings["beta"] = pd.to_numeric(use_loadings["beta"], errors="coerce")
                pivot = use_loadings.pivot_table(index="strategy", columns="factor_label", values="beta", aggfunc="mean").reindex(keep["strategy"].tolist())
                labels = keep.set_index("strategy")["strategy_label"].to_dict()
                pivot.index = [labels.get(idx, idx) for idx in pivot.index]
                if not pivot.empty:
                    fig, ax = plt.subplots(figsize=(10.8, max(4.8, 0.36 * len(pivot.index) + 1.8)), constrained_layout=True)
                    vmax = float(np.nanmax(np.abs(pivot.to_numpy(dtype=float)))) if np.isfinite(pivot.to_numpy(dtype=float)).any() else 1.0
                    im = ax.imshow(pivot.to_numpy(dtype=float), cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
                    ax.set_xticks(np.arange(len(pivot.columns)))
                    ax.set_xticklabels(pivot.columns, rotation=25, ha="right")
                    ax.set_yticks(np.arange(len(pivot.index)))
                    ax.set_yticklabels(pivot.index)
                    ax.set_title("Net FF5 + Momentum Factor Loadings")
                    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
                    cbar.set_label("Beta")
                    _save_all(fig, fig_dir, "factor_exposure_loadings", outputs)
                    plt.close(fig)

    pricing_summary_path = paths.outputs / "tables" / "pricing_error_summary.parquet"
    pricing_alpha_path = paths.outputs / "tables" / "pricing_error_asset_alphas.parquet"
    if pricing_summary_path.exists() and pricing_alpha_path.exists():
        pricing_summary = pd.read_parquet(pricing_summary_path)
        pricing_alpha = pd.read_parquet(pricing_alpha_path)
        req_summary = {"weighting", "spec", "mean_abs_alpha_annualized", "grs_p_value"}
        req_alpha = {"weighting", "test_asset", "spec", "size_bucket", "bm_bucket", "alpha_annualized"}
        if not pricing_summary.empty and not pricing_alpha.empty and req_summary.issubset(pricing_summary.columns) and req_alpha.issubset(pricing_alpha.columns):
            order = {"capm": 0, "ff3": 1, "ff5": 2, "ff5_mom": 3}
            summary = pricing_summary.copy()
            summary["order"] = summary["spec"].map(order).fillna(99)
            summary["mean_abs_alpha_annualized"] = pd.to_numeric(summary["mean_abs_alpha_annualized"], errors="coerce")
            summary = summary.sort_values(["weighting", "order"])
            heat = pricing_alpha[
                pricing_alpha["weighting"].astype(str).eq("value_weighted") & pricing_alpha["spec"].astype(str).eq("ff5_mom")
            ].copy()
            heat["alpha_annualized"] = pd.to_numeric(heat["alpha_annualized"], errors="coerce")
            if not summary.empty and not heat.empty:
                fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), constrained_layout=True)
                x_labels = [str(x).upper().replace("_", " + ") for x in sorted(summary["spec"].dropna().unique(), key=lambda x: order.get(str(x), 99))]
                x_pos = np.arange(len(x_labels))
                width = 0.36
                for offset, (weighting, group) in zip([-width / 2, width / 2], summary.groupby("weighting", sort=False)):
                    values = group.set_index("spec").reindex([x.lower().replace(" + ", "_").lower() for x in x_labels])["mean_abs_alpha_annualized"]
                    axes[0].bar(x_pos + offset, values, width=width, label=str(weighting).replace("_", " ").title())
                axes[0].set_xticks(x_pos)
                axes[0].set_xticklabels(x_labels, rotation=15, ha="right")
                axes[0].set_title("French 25 Pricing Errors")
                axes[0].set_ylabel("Mean abs annualized alpha")
                axes[0].legend(frameon=False, fontsize=8)
                pivot = heat.pivot_table(index="size_bucket", columns="bm_bucket", values="alpha_annualized", aggfunc="mean").sort_index(ascending=False)
                vmax = float(np.nanmax(np.abs(pivot.to_numpy(dtype=float)))) if np.isfinite(pivot.to_numpy(dtype=float)).any() else 0.01
                im = axes[1].imshow(pivot.to_numpy(dtype=float), cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
                axes[1].set_xticks(np.arange(len(pivot.columns)))
                axes[1].set_xticklabels([f"B/M {int(c)}" for c in pivot.columns])
                axes[1].set_yticks(np.arange(len(pivot.index)))
                axes[1].set_yticklabels([f"Size {int(i)}" for i in pivot.index])
                axes[1].set_title("FF5 + Momentum Alpha Heatmap")
                cbar = fig.colorbar(im, ax=axes[1], fraction=0.035, pad=0.02)
                cbar.set_label("Annualized alpha")
                _save_all(fig, fig_dir, "pricing_error_diagnostics", outputs)
                plt.close(fig)

    channel_spread_path = paths.outputs / "tables" / "channel_spread_summary.parquet"
    channel_interaction_path = paths.outputs / "tables" / "channel_interaction_summary.parquet"
    if channel_spread_path.exists():
        channel_spread = pd.read_parquet(channel_spread_path)
        channel_inter = pd.read_parquet(channel_interaction_path) if channel_interaction_path.exists() else pd.DataFrame()
        if not channel_spread.empty and {"signal_label", "channel_label", "diff_annualized"}.issubset(channel_spread.columns):
            spread = channel_spread.copy()
            spread["diff_annualized"] = pd.to_numeric(spread["diff_annualized"], errors="coerce")
            spread["diff_tstat_hac"] = pd.to_numeric(spread.get("diff_tstat_hac", np.nan), errors="coerce")
            spread = spread.dropna(subset=["diff_annualized"])
            if not spread.empty:
                keep = spread.assign(abs_effect=spread["diff_annualized"].abs()).sort_values("abs_effect").tail(12).sort_values("diff_annualized")
                fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8), constrained_layout=True)
                labels = (keep["signal_label"].astype(str) + " / " + keep["channel_label"].astype(str)).map(lambda x: _wrap_axis_label(x, width=35))
                colors = np.where(keep["diff_annualized"] >= 0, "#2f6f5e", "#b35c44")
                axes[0].barh(labels, keep["diff_annualized"], color=colors)
                axes[0].axvline(0, color="black", lw=0.8)
                axes[0].set_title("Attention and Intangibility Channel Spreads")
                axes[0].set_xlabel("High-channel minus low-channel H-L return")
                xmin, xmax = axes[0].get_xlim()
                span = xmax - xmin if xmax > xmin else 1.0
                axes[0].set_xlim(xmin - 0.14 * span, xmax + 0.14 * span)
                xmin, xmax = axes[0].get_xlim()
                span = xmax - xmin if xmax > xmin else 1.0
                for y, row in enumerate(keep.itertuples(index=False)):
                    val = float(row.diff_annualized)
                    tstat = getattr(row, "diff_tstat_hac", np.nan)
                    if pd.notna(tstat):
                        axes[0].text(val + (0.015 * span if val >= 0 else -0.015 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
                if not channel_inter.empty and {"signal_label", "channel_label", "term", "annualized_coef"}.issubset(channel_inter.columns):
                    inter = channel_inter[channel_inter["term"].astype(str).eq("signal_x_channel")].copy()
                    inter["annualized_coef"] = pd.to_numeric(inter["annualized_coef"], errors="coerce")
                    inter = inter.dropna(subset=["annualized_coef"])
                    if not inter.empty:
                        inter["row"] = inter["signal_label"].astype(str).map(lambda x: _wrap_axis_label(x, width=18))
                        inter["col"] = inter["channel_label"].astype(str).map(lambda x: _wrap_axis_label(x, width=16))
                        row_order = inter.groupby("row")["annualized_coef"].mean().abs().sort_values().tail(7).index
                        pivot = inter[inter["row"].isin(row_order)].pivot_table(index="row", columns="col", values="annualized_coef", aggfunc="mean")
                        values = pivot.to_numpy(dtype=float)
                        vmax = float(np.nanmax(np.abs(values))) if np.isfinite(values).any() else 0.01
                        vmax = max(vmax, 0.01)
                        im = axes[1].imshow(values, aspect="auto", cmap="RdBu", vmin=-vmax, vmax=vmax)
                        axes[1].set_xticks(range(len(pivot.columns)))
                        axes[1].set_xticklabels(pivot.columns, rotation=25, ha="right")
                        axes[1].set_yticks(range(len(pivot.index)))
                        axes[1].set_yticklabels(pivot.index)
                        axes[1].set_title("Fama-MacBeth Interaction Slopes")
                        cbar = fig.colorbar(im, ax=axes[1], fraction=0.045, pad=0.02)
                        cbar.set_label("Annualized coefficient")
                    else:
                        axes[1].axis("off")
                else:
                    axes[1].axis("off")
                _save_all(fig, fig_dir, "channel_diagnostics", outputs)
                plt.close(fig)

    dm_path = paths.outputs / "tables" / "dm_loss_comparison.parquet"
    reality_path = paths.outputs / "tables" / "reality_check_strategies.parquet"
    reality_summary_path = paths.outputs / "tables" / "reality_check_summary.parquet"
    if dm_path.exists() or reality_path.exists():
        dm = pd.read_parquet(dm_path) if dm_path.exists() else pd.DataFrame()
        reality = pd.read_parquet(reality_path) if reality_path.exists() else pd.DataFrame()
        reality_summary = pd.read_parquet(reality_summary_path) if reality_summary_path.exists() else pd.DataFrame()
        if (not dm.empty and {"loss", "strategy_a_label", "strategy_b_label", "dm_tstat_hac"}.issubset(dm.columns)) or (
            not reality.empty and {"strategy_label", "mean_annualized"}.issubset(reality.columns)
        ):
            fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.1), constrained_layout=True)
            if not dm.empty and {"loss", "strategy_a_label", "strategy_b_label", "dm_tstat_hac"}.issubset(dm.columns):
                use = dm.copy()
                use["dm_tstat_hac"] = pd.to_numeric(use["dm_tstat_hac"], errors="coerce")
                use = use.dropna(subset=["dm_tstat_hac"]).sort_values("dm_tstat_hac", key=lambda s: s.abs()).tail(8)
                loss_labels = use["loss"].astype(str).str.replace("_error", "", regex=False).str.replace("_", " ", regex=False).str.title()
                strategy_a = use["strategy_a_label"].map(_compact_model_selection_label)
                strategy_b = use["strategy_b_label"].map(_compact_model_selection_label)
                use["plot_label"] = [
                    _wrap_axis_label(f"{loss}: {left} vs {right}", width=36)
                    for loss, left, right in zip(loss_labels, strategy_a, strategy_b)
                ]
                colors = np.where(use["dm_tstat_hac"] >= 0, "#2f6f5e", "#b35c44")
                axes[0].barh(use["plot_label"], use["dm_tstat_hac"], color=colors)
                axes[0].axvline(0, color="black", lw=0.8)
                axes[0].set_title("Diebold-Mariano Loss Difference")
                axes[0].set_xlabel("HAC t-stat")
                axes[0].tick_params(axis="y", labelsize=8)
            else:
                axes[0].axis("off")
            if not reality.empty and {"strategy_label", "mean_annualized"}.issubset(reality.columns):
                use = reality.copy()
                use["mean_annualized"] = pd.to_numeric(use["mean_annualized"], errors="coerce")
                use = use.dropna(subset=["mean_annualized"]).sort_values("mean_annualized").tail(8)
                use["plot_label"] = use["strategy_label"].map(_compact_model_selection_label).map(lambda label: _wrap_axis_label(label, width=28))
                colors = np.where(use["mean_annualized"] >= 0, "#2f6f5e", "#b35c44")
                axes[1].barh(use["plot_label"], use["mean_annualized"], color=colors)
                axes[1].axvline(0, color="black", lw=0.8)
                pvalue = None
                if not reality_summary.empty and "reality_check_p_value" in reality_summary.columns:
                    pvals = pd.to_numeric(reality_summary["reality_check_p_value"], errors="coerce").dropna()
                    pvalue = float(pvals.iloc[0]) if not pvals.empty else None
                title = f"Reality Check, p={pvalue:.2f}" if pvalue is not None else "Reality Check"
                axes[1].set_title(title)
                axes[1].set_xlabel("Annualized net return")
                axes[1].tick_params(axis="y", labelsize=8)
            else:
                axes[1].axis("off")
            _save_all(fig, fig_dir, "model_selection_diagnostics", outputs)
            plt.close(fig)

    beta_neutral_path = paths.outputs / "tables" / "beta_neutral_summary.parquet"
    if beta_neutral_path.exists():
        beta_neutral = pd.read_parquet(beta_neutral_path)
        required = {"strategy_label", "mean_net_beta_hedged_annualized", "mean_raw_hl_annualized", "mean_beta_spread"}
        if not beta_neutral.empty and required.issubset(beta_neutral.columns):
            use = beta_neutral.copy()
            use["mean_net_beta_hedged_annualized"] = pd.to_numeric(use["mean_net_beta_hedged_annualized"], errors="coerce")
            use["mean_raw_hl_annualized"] = pd.to_numeric(use["mean_raw_hl_annualized"], errors="coerce")
            use["mean_beta_spread"] = pd.to_numeric(use["mean_beta_spread"], errors="coerce")
            use = use.dropna(subset=["mean_net_beta_hedged_annualized"]).sort_values("mean_net_beta_hedged_annualized").tail(8)
            if not use.empty:
                use["plot_label"] = use["strategy_label"].map(_compact_model_selection_label).map(lambda label: _wrap_axis_label(label, width=30))
                fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6), constrained_layout=True)
                colors = np.where(use["mean_net_beta_hedged_annualized"] >= 0, "#2f6f5e", "#b35c44")
                axes[0].barh(use["plot_label"], use["mean_net_beta_hedged_annualized"], color=colors)
                axes[0].scatter(use["mean_raw_hl_annualized"], np.arange(len(use)), color="#455a64", s=24, marker="D", label="Raw H-L")
                axes[0].axvline(0, color="black", lw=0.8)
                axes[0].set_title("Market-Beta-Hedged Returns")
                axes[0].set_xlabel("Annualized net return")
                axes[0].tick_params(axis="y", labelsize=8)
                axes[0].legend(frameon=False, fontsize=8, loc="lower right")
                axes[1].barh(use["plot_label"], use["mean_beta_spread"], color=np.where(use["mean_beta_spread"] >= 0, "#2f6f5e", "#b35c44"))
                axes[1].axvline(0, color="black", lw=0.8)
                axes[1].set_title("Ex Ante Beta Spread")
                axes[1].set_xlabel("Long beta minus short beta")
                axes[1].tick_params(axis="y", labelsize=8)
                _save_all(fig, fig_dir, "beta_neutral_diagnostics", outputs)
                plt.close(fig)

    industry_neutral_path = paths.outputs / "tables" / "industry_neutral_summary.parquet"
    if industry_neutral_path.exists():
        industry = pd.read_parquet(industry_neutral_path)
        required = {"strategy_label", "spec", "net_annualized", "net_tstat_hac"}
        if not industry.empty and required.issubset(industry.columns):
            use = industry[industry["spec"].isin(["raw", "industry_score_neutral", "within_industry"])].copy()
            use["net_annualized"] = pd.to_numeric(use["net_annualized"], errors="coerce")
            raw_order = (
                use[use["spec"].eq("raw")]
                .dropna(subset=["net_annualized"])
                .sort_values("net_annualized")
                .tail(8)["strategy_label"]
                .tolist()
            )
            use = use[use["strategy_label"].isin(raw_order)].copy()
            if not use.empty:
                spec_order = {"raw": 0, "industry_score_neutral": 1, "within_industry": 2}
                label_order = {label: idx for idx, label in enumerate(raw_order)}
                use["spec_order"] = use["spec"].map(spec_order).fillna(99).astype(int)
                use["label_order"] = use["strategy_label"].map(label_order).fillna(99).astype(int)
                use["plot_label"] = use["strategy_label"].map(lambda value: _wrap_axis_label(value, width=34))
                pivot = use.pivot_table(index="plot_label", columns="spec", values="net_annualized", aggfunc="mean")
                pivot = pivot.reindex([_wrap_axis_label(label, width=34) for label in raw_order])
                fig, ax = plt.subplots(figsize=(10.4, max(4.8, 0.46 * len(pivot) + 1.6)), constrained_layout=True)
                y = np.arange(len(pivot))
                width = 0.25
                for offset, spec in enumerate(["raw", "industry_score_neutral", "within_industry"]):
                    if spec not in pivot.columns:
                        continue
                    values = pd.to_numeric(pivot[spec], errors="coerce")
                    ax.barh(y + (offset - 1) * width, values, height=width, label={"raw": "Raw", "industry_score_neutral": "Industry-score neutral", "within_industry": "Within-industry"}[spec])
                ax.axvline(0, color="black", lw=0.8)
                ax.set_yticks(y)
                ax.set_yticklabels(pivot.index)
                ax.set_title("Industry-Neutral Prediction Portfolios")
                ax.set_xlabel("Annualized net high-minus-low return")
                ax.legend(frameon=False, fontsize=8, loc="best")
                _save_all(fig, fig_dir, "industry_neutral_diagnostics", outputs)
                plt.close(fig)

    strategy_selection_path = paths.outputs / "tables" / "strategy_selection_summary.parquet"
    strategy_returns_path = paths.outputs / "tables" / "strategy_selection_returns.parquet"
    if strategy_selection_path.exists() and strategy_returns_path.exists():
        strategy_summary = pd.read_parquet(strategy_selection_path)
        strategy_returns = pd.read_parquet(strategy_returns_path)
        required_summary = {"period", "strategy", "strategy_label", "net_beta_hedged_annualized"}
        required_returns = {"strategy", "month", "net_beta_hedged"}
        if not strategy_summary.empty and not strategy_returns.empty and required_summary.issubset(strategy_summary.columns) and required_returns.issubset(strategy_returns.columns):
            holdout = strategy_summary[strategy_summary["period"].astype(str).eq("holdout")].copy()
            selected = strategy_summary[strategy_summary["period"].astype(str).eq("selection")].copy()
            if not holdout.empty and not selected.empty:
                selected = selected.sort_values(["net_beta_hedged_tstat_hac", "net_beta_hedged_annualized"], ascending=False).head(1)
                selected_strategy = str(selected["strategy"].iloc[0])
                ret = strategy_returns[strategy_returns["strategy"].astype(str).eq(selected_strategy)].copy()
                ret["month"] = pd.to_datetime(ret["month"], errors="coerce")
                ret["net_beta_hedged"] = pd.to_numeric(ret["net_beta_hedged"], errors="coerce")
                ret = ret.dropna(subset=["month", "net_beta_hedged"]).sort_values("month")
                holdout["net_beta_hedged_annualized"] = pd.to_numeric(holdout["net_beta_hedged_annualized"], errors="coerce")
                holdout = holdout.dropna(subset=["net_beta_hedged_annualized"]).sort_values("net_beta_hedged_annualized").tail(8)
                if not ret.empty and not holdout.empty:
                    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)
                    ret["cum_net"] = (1 + ret["net_beta_hedged"].fillna(0)).cumprod() - 1
                    axes[0].plot(ret["month"], ret["cum_net"], color="#2f6f5e", lw=2)
                    holdout_start = pd.to_datetime(strategy_summary[strategy_summary["period"].eq("holdout")]["start_month"], errors="coerce").min()
                    if pd.notna(holdout_start):
                        axes[0].axvline(holdout_start, color="#455a64", lw=1.0, ls="--", label="Holdout starts")
                        axes[0].legend(frameon=False, loc="best", fontsize=8)
                    axes[0].axhline(0, color="black", lw=0.8)
                    axes[0].set_title("Pre-Selected Strategy Net Cumulative Return")
                    axes[0].set_ylabel("Cumulative net beta-hedged return")
                    labels = holdout["strategy_label"].map(_compact_model_selection_label).map(lambda label: _wrap_axis_label(label, width=28))
                    colors = np.where(holdout["net_beta_hedged_annualized"] >= 0, "#2f6f5e", "#b35c44")
                    axes[1].barh(labels, holdout["net_beta_hedged_annualized"], color=colors)
                    axes[1].axvline(0, color="black", lw=0.8)
                    axes[1].set_title("Holdout Strategy Leaderboard")
                    axes[1].set_xlabel("Annualized net beta-hedged return")
                    axes[1].tick_params(axis="y", labelsize=8)
                    _save_all(fig, fig_dir, "strategy_selection_diagnostics", outputs)
                    plt.close(fig)

    ablation_path = paths.outputs / "tables" / "feature_ablation_summary.parquet"
    if ablation_path.exists():
        ablation = pd.read_parquet(ablation_path)
        required = {"model", "feature_group", "mean_monthly_rank_ic", "annualized_high_low"}
        if not ablation.empty and required.issubset(ablation.columns):
            order = {"controls_only": 0, "wrds_patent": 1, "semantic_patent": 2, "full": 3}
            use = ablation.copy()
            use["order"] = use["feature_group"].map(order).fillna(99).astype(int)
            use["plot_label"] = use["model"].map(_model_label) + " / " + use["feature_group"].map(_pretty_label)
            use = use.sort_values(["model", "order"])

            fig, ax = plt.subplots(figsize=(8.8, max(4.4, 0.36 * len(use) + 1.4)), constrained_layout=True)
            colors = np.where(pd.to_numeric(use["mean_monthly_rank_ic"], errors="coerce").fillna(0) >= 0, "#2f6f5e", "#b35c44")
            ax.barh(use["plot_label"], use["mean_monthly_rank_ic"], color=colors)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_title("Feature Ablation: Walk-Forward Rank IC")
            ax.set_xlabel("Mean monthly Spearman IC")
            if "monthly_rank_ic_tstat" in use.columns:
                xmin, xmax = ax.get_xlim()
                span = xmax - xmin if xmax > xmin else 1.0
                ax.set_xlim(xmin - 0.16 * span, xmax + 0.16 * span)
                xmin, xmax = ax.get_xlim()
                span = xmax - xmin
                for y, row in enumerate(use.itertuples(index=False)):
                    val = float(row.mean_monthly_rank_ic) if pd.notna(row.mean_monthly_rank_ic) else 0.0
                    tstat = getattr(row, "monthly_rank_ic_tstat", np.nan)
                    if pd.notna(tstat):
                        ax.text(val + (0.018 * span if val >= 0 else -0.018 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
            _save_all(fig, fig_dir, "feature_ablation_rank_ic", outputs)
            plt.close(fig)

            spread = use.dropna(subset=["annualized_high_low"]).copy()
            if not spread.empty:
                fig, ax = plt.subplots(figsize=(8.8, max(4.4, 0.36 * len(spread) + 1.4)), constrained_layout=True)
                colors = np.where(spread["annualized_high_low"] >= 0, "#2f6f5e", "#b35c44")
                ax.barh(spread["plot_label"], spread["annualized_high_low"], color=colors)
                ax.axvline(0, color="black", lw=0.8)
                ax.set_title("Feature Ablation: High-minus-Low Return")
                ax.set_xlabel("Annualized high-minus-low return")
                if "high_low_tstat" in spread.columns:
                    xmin, xmax = ax.get_xlim()
                    span = xmax - xmin if xmax > xmin else 1.0
                    ax.set_xlim(xmin - 0.16 * span, xmax + 0.16 * span)
                    xmin, xmax = ax.get_xlim()
                    span = xmax - xmin
                    for y, row in enumerate(spread.itertuples(index=False)):
                        val = float(row.annualized_high_low)
                        tstat = getattr(row, "high_low_tstat", np.nan)
                        if pd.notna(tstat):
                            ax.text(val + (0.018 * span if val >= 0 else -0.018 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
                _save_all(fig, fig_dir, "feature_ablation_high_low", outputs)
                plt.close(fig)

    ablation_cost_path = paths.outputs / "tables" / "feature_ablation_costs.parquet"
    if ablation_cost_path.exists():
        costs = pd.read_parquet(ablation_cost_path)
        required = {"model", "feature_group", "cost_bps_one_way", "net_annualized_return"}
        if not costs.empty and required.issubset(costs.columns):
            order = {"controls_only": 0, "wrds_patent": 1, "semantic_patent": 2, "full": 3}
            use = costs.copy()
            use["order"] = use["feature_group"].map(order).fillna(99).astype(int)
            models = use["model"].drop_duplicates().tolist()
            fig, axes = plt.subplots(len(models), 1, figsize=(8.8, max(4.4, 3.3 * len(models))), sharex=True, constrained_layout=True)
            if len(models) == 1:
                axes = [axes]
            palette = {"controls_only": "#455a64", "wrds_patent": "#26547c", "semantic_patent": "#2f6f5e", "full": "#b35c44"}
            for ax, model in zip(axes, models):
                model_data = use[use["model"].eq(model)].sort_values(["order", "cost_bps_one_way"])
                for feature_group, group in model_data.groupby("feature_group", sort=False):
                    ax.plot(
                        group["cost_bps_one_way"],
                        group["net_annualized_return"],
                        marker="o",
                        lw=1.8,
                        label=_pretty_label(str(feature_group)),
                        color=palette.get(str(feature_group)),
                    )
                ax.axhline(0, color="black", lw=0.8)
                ax.set_title(f"{_model_label(model)} net high-minus-low")
                ax.set_ylabel("Annualized net return")
                ax.legend(frameon=False, fontsize=8, loc="best")
            axes[-1].set_xlabel("One-way transaction cost, bps")
            fig.suptitle("Feature Ablation: Transaction-Cost Frontier", y=1.02, fontsize=12)
            _save_all(fig, fig_dir, "feature_ablation_costs", outputs)
            plt.close(fig)

    ablation_alpha_path = paths.outputs / "tables" / "feature_ablation_alpha.parquet"
    if ablation_alpha_path.exists():
        alpha = pd.read_parquet(ablation_alpha_path)
        required = {"model", "feature_group", "spec", "alpha_annualized"}
        if not alpha.empty and required.issubset(alpha.columns):
            spec_order = ["ff5_mom", "ff5", "ff3", "capm"]
            use = alpha[alpha["spec"].isin(spec_order)].copy()
            if not use.empty:
                use["spec_order"] = use["spec"].map({spec: idx for idx, spec in enumerate(spec_order)})
                use = use.sort_values(["model", "feature_group", "spec_order"]).drop_duplicates(["model", "feature_group"])
                order = {"controls_only": 0, "wrds_patent": 1, "semantic_patent": 2, "full": 3}
                use["order"] = use["feature_group"].map(order).fillna(99).astype(int)
                use["plot_label"] = use["model"].map(_model_label) + " / " + use["feature_group"].map(_pretty_label)
                use = use.sort_values(["model", "order"])
                fig, ax = plt.subplots(figsize=(8.8, max(4.4, 0.38 * len(use) + 1.5)), constrained_layout=True)
                values = pd.to_numeric(use["alpha_annualized"], errors="coerce")
                colors = np.where(values.fillna(0) >= 0, "#2f6f5e", "#b35c44")
                ax.barh(use["plot_label"], values, color=colors)
                ax.axvline(0, color="black", lw=0.8)
                spec_label = _pretty_label(str(use["spec"].iloc[0])) if use["spec"].nunique() == 1 else "Best available"
                ax.set_title(f"Feature Ablation: {spec_label} Alpha")
                ax.set_xlabel("Annualized alpha")
                xmin, xmax = ax.get_xlim()
                span = xmax - xmin if xmax > xmin else 1.0
                ax.set_xlim(xmin - 0.16 * span, xmax + 0.16 * span)
                xmin, xmax = ax.get_xlim()
                span = xmax - xmin
                if "alpha_tstat_hac" in use.columns:
                    for y, row in enumerate(use.itertuples(index=False)):
                        val = float(row.alpha_annualized) if pd.notna(row.alpha_annualized) else 0.0
                        tstat = getattr(row, "alpha_tstat_hac", np.nan)
                        if pd.notna(tstat):
                            ax.text(val + (0.018 * span if val >= 0 else -0.018 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
                _save_all(fig, fig_dir, "feature_ablation_alpha", outputs)
                plt.close(fig)

    incremental_path = paths.outputs / "tables" / "feature_ablation_incremental_summary.parquet"
    incremental_alpha_path = paths.outputs / "tables" / "feature_ablation_incremental_alpha.parquet"
    if incremental_path.exists():
        incremental = pd.read_parquet(incremental_path)
        required = {"model", "feature_group", "return_type", "incremental_annualized_return", "incremental_tstat_hac"}
        if not incremental.empty and required.issubset(incremental.columns):
            use = incremental[incremental["return_type"].eq("net")].copy()
            if "cost_bps_one_way" in use.columns:
                costs = pd.to_numeric(use["cost_bps_one_way"], errors="coerce").dropna()
                if not costs.empty:
                    preferred_cost = 10 if 10 in set(costs.astype(int)) else int(costs.min())
                    use = use[pd.to_numeric(use["cost_bps_one_way"], errors="coerce").eq(preferred_cost)]
            if not use.empty:
                order = {"wrds_patent": 1, "semantic_patent": 2, "full": 3}
                use["order"] = use["feature_group"].map(order).fillna(99).astype(int)
                use["plot_label"] = use["model"].map(_model_label) + " / " + use["feature_group"].map(_pretty_label)
                use["plot_label"] = use["plot_label"].map(lambda value: _wrap_axis_label(value, width=32))
                use = use.sort_values(["model", "order"])
                alpha = pd.DataFrame()
                if incremental_alpha_path.exists():
                    alpha = pd.read_parquet(incremental_alpha_path)
                    if not alpha.empty and {"model", "feature_group", "return_type", "spec", "alpha_annualized"}.issubset(alpha.columns):
                        alpha = alpha[(alpha["return_type"].eq("net")) & (alpha["spec"].eq("ff5_mom"))].copy()
                        if "cost_bps_one_way" in alpha.columns and "cost_bps_one_way" in use.columns:
                            cost_value = pd.to_numeric(use["cost_bps_one_way"], errors="coerce").dropna()
                            if not cost_value.empty:
                                alpha = alpha[pd.to_numeric(alpha["cost_bps_one_way"], errors="coerce").eq(float(cost_value.iloc[0]))]
                fig, axes = plt.subplots(1, 2, figsize=(12.8, max(4.8, 0.44 * len(use) + 1.5)), sharey=True, constrained_layout=True)
                values = pd.to_numeric(use["incremental_annualized_return"], errors="coerce")
                colors = np.where(values.fillna(0) >= 0, "#2f6f5e", "#b35c44")
                axes[0].barh(use["plot_label"], values, color=colors)
                axes[0].axvline(0, color="black", lw=0.8)
                axes[0].set_title("Net return increment")
                axes[0].set_xlabel("Annualized return over controls")
                xmin, xmax = axes[0].get_xlim()
                span = xmax - xmin if xmax > xmin else 1.0
                axes[0].set_xlim(xmin - 0.18 * span, xmax + 0.18 * span)
                xmin, xmax = axes[0].get_xlim()
                span = xmax - xmin
                for y, row in enumerate(use.itertuples(index=False)):
                    val = float(row.incremental_annualized_return) if pd.notna(row.incremental_annualized_return) else 0.0
                    tstat = getattr(row, "incremental_tstat_hac", np.nan)
                    if pd.notna(tstat):
                        axes[0].text(val + (0.018 * span if val >= 0 else -0.018 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
                if not alpha.empty:
                    alpha_plot = use[["model", "feature_group", "plot_label", "order"]].merge(
                        alpha[["model", "feature_group", "alpha_annualized", "alpha_tstat_hac"]],
                        on=["model", "feature_group"],
                        how="left",
                    )
                    alpha_values = pd.to_numeric(alpha_plot["alpha_annualized"], errors="coerce")
                    alpha_colors = np.where(alpha_values.fillna(0) >= 0, "#2f6f5e", "#b35c44")
                    axes[1].barh(alpha_plot["plot_label"], alpha_values, color=alpha_colors)
                    axes[1].set_title("FF5 + momentum alpha increment")
                    axes[1].set_xlabel("Annualized alpha over controls")
                    xmin, xmax = axes[1].get_xlim()
                    span = xmax - xmin if xmax > xmin else 1.0
                    axes[1].set_xlim(xmin - 0.18 * span, xmax + 0.18 * span)
                    xmin, xmax = axes[1].get_xlim()
                    span = xmax - xmin
                    for y, row in enumerate(alpha_plot.itertuples(index=False)):
                        val = float(row.alpha_annualized) if pd.notna(row.alpha_annualized) else 0.0
                        tstat = getattr(row, "alpha_tstat_hac", np.nan)
                        if pd.notna(tstat):
                            axes[1].text(val + (0.018 * span if val >= 0 else -0.018 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
                else:
                    axes[1].axis("off")
                axes[1].axvline(0, color="black", lw=0.8)
                cost_label = int(pd.to_numeric(use["cost_bps_one_way"], errors="coerce").dropna().iloc[0]) if "cost_bps_one_way" in use.columns and pd.to_numeric(use["cost_bps_one_way"], errors="coerce").notna().any() else 0
                fig.suptitle(f"Patent Feature Increment Over Controls ({cost_label} bps one-way)", y=1.02, fontsize=12)
                _save_all(fig, fig_dir, "feature_ablation_incremental", outputs)
                plt.close(fig)

    robustness_path = paths.outputs / "tables" / "robustness_summary.parquet"
    if robustness_path.exists():
        robust = pd.read_parquet(robustness_path)
        if not robust.empty and {"label", "spec", "mean_annualized"}.issubset(robust.columns):
            keep_specs = [
                "all",
                "nonmicrocap",
                "mega_cap_excluded",
                "liquid_price5",
                "patent_active",
                "top_patent_stock_excluded",
                "high_rd",
                "industry_neutral",
                "delay_1m",
                "delay_2m",
            ]
            use = robust[robust["spec"].isin(keep_specs)].copy()
            if not use.empty:
                order = use.groupby("label")["mean_annualized"].mean().sort_values().index
                pivot = use.pivot_table(index="label", columns="spec", values="mean_annualized", aggfunc="mean").reindex(order)
                pivot = pivot[[c for c in keep_specs if c in pivot.columns]]
                values = pivot.to_numpy(dtype=float)
                vmax = float(np.nanmax(np.abs(values))) if np.isfinite(values).any() else 0.05
                vmax = max(0.05, min(0.30, vmax))
                fig, ax = plt.subplots(figsize=(12.8, 5.7), constrained_layout=True)
                im = ax.imshow(values, aspect="auto", cmap="RdYlGn", vmin=-vmax, vmax=vmax)
                ax.set_title("Robustness of Patent-Signal High-minus-Low Returns")
                ax.set_xticks(range(len(pivot.columns)))
                ax.set_xticklabels([_pretty_label(c) for c in pivot.columns], rotation=28, ha="right")
                ax.set_yticks(range(len(pivot.index)))
                ax.set_yticklabels(pivot.index)
                for i in range(pivot.shape[0]):
                    for j in range(pivot.shape[1]):
                        val = pivot.iat[i, j]
                        if pd.notna(val):
                            color = "white" if abs(float(val)) > 0.65 * vmax else "black"
                            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color=color)
                cbar = fig.colorbar(im, ax=ax)
                cbar.set_label("Annualized high-minus-low return")
                _save_all(fig, fig_dir, "robustness_summary", outputs)
                plt.close(fig)

    capacity_path = paths.outputs / "tables" / "capacity_summary.parquet"
    if capacity_path.exists():
        capacity = pd.read_parquet(capacity_path)
        if not capacity.empty and {"label", "liquidity_bucket", "mean_annualized"}.issubset(capacity.columns):
            order = ["low", "mid", "high"]
            pivot = capacity.pivot_table(index="label", columns="liquidity_bucket", values="mean_annualized", aggfunc="mean")
            pivot = pivot[[c for c in order if c in pivot.columns]]
            fig, ax = plt.subplots(figsize=(7.8, 4.8), constrained_layout=True)
            x = np.arange(len(pivot.index))
            width = 0.22
            colors = {"low": "#b35c44", "mid": "#7f8c8d", "high": "#2f6f5e"}
            for idx, col in enumerate(pivot.columns):
                ax.bar(x + (idx - (len(pivot.columns) - 1) / 2) * width, pivot[col], width=width, label=col.title(), color=colors.get(col, None))
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title("Capacity Check by Liquidity Bucket")
            ax.set_ylabel("Annualized high-minus-low return")
            ax.set_xticks(x)
            ax.set_xticklabels(pivot.index, rotation=15, ha="right")
            ax.legend(frameon=False, ncol=len(pivot.columns), loc="best")
            _save_all(fig, fig_dir, "capacity_by_liquidity", outputs)
            plt.close(fig)

    capacity_adv_path = paths.outputs / "tables" / "capacity_adv_summary.parquet"
    if capacity_adv_path.exists():
        capacity_adv = pd.read_parquet(capacity_adv_path)
        req = {"label", "adv_bucket", "mean_annualized_high_low", "median_capacity_at_adv_cap", "median_p95_participation_at_aum"}
        if not capacity_adv.empty and req.issubset(capacity_adv.columns):
            use = capacity_adv.copy()
            use["mean_annualized_high_low"] = pd.to_numeric(use["mean_annualized_high_low"], errors="coerce")
            use["median_capacity_mm"] = pd.to_numeric(use["median_capacity_at_adv_cap"], errors="coerce") / 1_000_000
            use["median_p95_participation_at_aum"] = pd.to_numeric(use["median_p95_participation_at_aum"], errors="coerce")
            keep = use.groupby("label")["median_capacity_mm"].median().sort_values(ascending=False).head(5).index
            use = use[use["label"].isin(keep)].copy()
            bucket_order = {"low": 0, "mid": 1, "high": 2}
            use["bucket_order"] = use["adv_bucket"].map(bucket_order).fillna(99)
            if not use.empty:
                fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), constrained_layout=True)
                pivot_ret = use.pivot_table(index="label", columns="adv_bucket", values="mean_annualized_high_low", aggfunc="mean")
                pivot_cap = use.pivot_table(index="label", columns="adv_bucket", values="median_capacity_mm", aggfunc="median")
                order_cols = [c for c in ["low", "mid", "high"] if c in pivot_cap.columns]
                order_idx = pivot_cap[order_cols].median(axis=1).sort_values().index
                pivot_ret = pivot_ret.reindex(order_idx)[order_cols]
                pivot_cap = pivot_cap.reindex(order_idx)[order_cols]
                y = np.arange(len(order_idx))
                width = 0.24
                colors = {"low": "#b35c44", "mid": "#7f8c8d", "high": "#2f6f5e"}
                for offset, bucket in zip(np.linspace(width, -width, len(order_cols)), order_cols):
                    axes[0].barh(y + offset, pivot_ret[bucket], height=width, label=bucket.title(), color=colors.get(bucket))
                    axes[1].barh(y + offset, pivot_cap[bucket], height=width, label=bucket.title(), color=colors.get(bucket))
                labels = [_wrap_axis_label(label, width=28) for label in order_idx]
                for ax in axes:
                    ax.set_yticks(y)
                    ax.set_yticklabels(labels)
                    ax.legend(frameon=False, fontsize=8, loc="best")
                axes[0].axvline(0, color="black", lw=0.8)
                axes[0].set_title("Return Spread by ADV Bucket")
                axes[0].set_xlabel("Annualized high-minus-low return")
                axes[1].set_title("Capacity by ADV Bucket")
                axes[1].set_xlabel("Median capacity at 5% ADV cap, $mm")
                _save_all(fig, fig_dir, "capacity_adv_diagnostics", outputs)
                plt.close(fig)

    bootstrap_path = paths.outputs / "tables" / "bootstrap_signal_summary.parquet"
    if bootstrap_path.exists():
        bootstrap = pd.read_parquet(bootstrap_path)
        if not bootstrap.empty and {"label", "observed_annualized", "ci5_annualized", "ci95_annualized"}.issubset(bootstrap.columns):
            use = bootstrap[bootstrap.get("n_months", pd.Series(999, index=bootstrap.index)) >= 36].copy()
            use = use.sort_values("observed_annualized")
            x = use["observed_annualized"].astype(float).to_numpy()
            if len(use):
                lower = x - use["ci5_annualized"].astype(float).to_numpy()
                upper = use["ci95_annualized"].astype(float).to_numpy() - x
                fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
                colors = np.where(x >= 0, "#2f6f5e", "#b35c44")
                ax.barh(use["label"], x, color=colors, alpha=0.8)
                ax.errorbar(x, np.arange(len(use)), xerr=np.vstack([lower, upper]), fmt="none", ecolor="#222222", elinewidth=1, capsize=3)
                ax.axvline(0, color="black", lw=0.8)
                ax.set_title("Block-Bootstrap Signal Return Inference")
                ax.set_xlabel("Annualized high-minus-low return")
                _save_all(fig, fig_dir, "bootstrap_signal_inference", outputs)
                plt.close(fig)

    placebo_path = paths.outputs / "tables" / "placebo_signal_summary.parquet"
    if placebo_path.exists():
        placebo = pd.read_parquet(placebo_path)
        if not placebo.empty and {"label", "observed_annualized", "placebo_ci5_annualized", "placebo_ci95_annualized"}.issubset(placebo.columns):
            use = placebo[placebo.get("n_months", pd.Series(999, index=placebo.index)) >= 36].copy()
            use = use.sort_values("observed_annualized")
            y = np.arange(len(use))
            if len(use):
                observed = use["observed_annualized"].astype(float).to_numpy()
                placebo_mid = use["placebo_mean_annualized"].astype(float).to_numpy()
                lower = placebo_mid - use["placebo_ci5_annualized"].astype(float).to_numpy()
                upper = use["placebo_ci95_annualized"].astype(float).to_numpy() - placebo_mid
                fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
                ax.errorbar(placebo_mid, y, xerr=np.vstack([lower, upper]), fmt="o", color="#7f8c8d", ecolor="#7f8c8d", capsize=3, label="Placebo 5-95%")
                ax.scatter(observed, y, color="#26547c", s=34, label="Observed")
                ax.axvline(0, color="black", lw=0.8)
                ax.set_yticks(y)
                ax.set_yticklabels(use["label"])
                ax.set_title("Observed Signal Returns versus Month-Shuffled Placebos")
                ax.set_xlabel("Annualized high-minus-low return")
                ax.legend(frameon=False, loc="best")
                _save_all(fig, fig_dir, "placebo_signal_summary", outputs)
                plt.close(fig)

    model_comparison_path = paths.outputs / "tables" / "model_comparison.parquet"
    if model_comparison_path.exists():
        comp = pd.read_parquet(model_comparison_path)
        if not comp.empty and {"metric", "model_a", "model_b", "mean_difference"}.issubset(comp.columns):
            use = comp.copy()
            use["plot_value"] = np.where(use["annualized_difference"].notna(), use["annualized_difference"], use["mean_difference"])
            use["plot_label"] = use["metric"].map(_pretty_label) + ": " + use["model_a"].map(_model_label) + " - " + use["model_b"].map(_model_label)
            use = use.sort_values("plot_value")
            fig, ax = plt.subplots(figsize=(8.4, 3.8), constrained_layout=True)
            colors = np.where(use["plot_value"] >= 0, "#2f6f5e", "#b35c44")
            ax.barh(use["plot_label"], use["plot_value"], color=colors)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_title("Walk-Forward Model Comparison")
            ax.set_xlabel("Difference, rank IC points or annualized return")
            if "tstat_hac" in use.columns:
                xmin, xmax = ax.get_xlim()
                span = xmax - xmin if xmax > xmin else 1.0
                ax.set_xlim(xmin - 0.12 * span, xmax + 0.12 * span)
                xmin, xmax = ax.get_xlim()
                span = xmax - xmin
                for y, row in enumerate(use.itertuples(index=False)):
                    val = float(row.plot_value)
                    tstat = getattr(row, "tstat_hac", np.nan)
                    if pd.notna(tstat):
                        ax.text(val + (0.02 * span if val >= 0 else -0.02 * span), y, f"t={tstat:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)
            _save_all(fig, fig_dir, "model_comparison", outputs)
            plt.close(fig)

    calibration_path = paths.outputs / "tables" / "walk_forward_calibration.parquet"
    if calibration_path.exists():
        calibration = pd.read_parquet(calibration_path)
        if not calibration.empty and {"model", "decile", "mean_realized"}.issubset(calibration.columns):
            fig, ax = plt.subplots(figsize=(7.8, 4.6), constrained_layout=True)
            palette = {"elastic_net": "#26547c", "lightgbm": "#06a77d"}
            for model, g in calibration.sort_values("decile").groupby("model"):
                ax.plot(g["decile"], g["mean_realized"] * 12, marker="o", lw=2, label=_model_label(model), color=palette.get(model))
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title("Walk-Forward Realized Return by Prediction Decile")
            ax.set_xlabel("Prediction decile")
            ax.set_ylabel("Annualized realized excess return")
            ax.set_xticks(sorted(calibration["decile"].dropna().unique()))
            ax.legend(frameon=False, loc="best")
            _save_all(fig, fig_dir, "walk_forward_calibration", outputs)
            plt.close(fig)

    shap_path = paths.outputs / "tables" / "shap_feature_summary.parquet"
    if shap_path.exists():
        shap = pd.read_parquet(shap_path)
        if not shap.empty and {"feature", "mean_abs_shap", "mean_shap"}.issubset(shap.columns):
            use = shap.sort_values("mean_abs_shap").tail(20).copy()
            colors = np.where(use["mean_shap"] >= 0, "#2f6f5e", "#b35c44")
            fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
            ax.barh(use["feature"].map(_pretty_label), use["mean_abs_shap"], color=colors)
            ax.set_title("LightGBM TreeSHAP Feature Attribution")
            ax.set_xlabel("Mean absolute SHAP contribution")
            _save_all(fig, fig_dir, "shap_feature_summary", outputs)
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
