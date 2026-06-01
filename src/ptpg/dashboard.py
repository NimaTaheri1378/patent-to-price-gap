from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.io import to_html

from .manifest import base_manifest, write_json
from .paths import load_paths


SIGNAL_LABELS = {
    "innovation_signal": "WRDS innovation signal",
    "wrds_patent_value_proxy": "WRDS patent-value proxy",
    "novelty_self": "Self novelty",
    "novelty_market": "Market novelty",
    "crowding_local": "Local crowding",
    "obsolescence_hazard": "Obsolescence hazard",
    "embedding_grant_value": "Embedding grant value",
    "grant_value_proxy": "Grant-value proxy",
    "queue_pendency_lfo_days": "Queue pendency",
    "pendency_residual_days": "Pendency residual",
    "pendency_days": "Own pendency",
}

FEATURE_GROUP_LABELS = {
    "controls_only": "Controls only",
    "wrds_patent": "WRDS patent + controls",
    "semantic_patent": "Semantic patent + controls",
    "full": "Full feature set",
}


def _read_table(paths, name: str) -> pd.DataFrame:
    path = paths.outputs / "tables" / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _panel_file(paths) -> Path:
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _fig_html(fig: go.Figure, include_js: bool = False, div_id: str | None = None) -> str:
    return to_html(
        fig,
        include_plotlyjs="cdn" if include_js else False,
        full_html=False,
        config={"displaylogo": False, "responsive": True},
        div_id=div_id,
    )


def _empty_card(title: str, message: str) -> str:
    return f'<section class="card"><h2>{escape(title)}</h2><p class="muted">{escape(message)}</p></section>'


def _bar_colors(values: pd.Series) -> np.ndarray:
    return np.where(pd.to_numeric(values, errors="coerce").fillna(0) >= 0, "#2f6f5e", "#b35c44")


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
        label = SIGNAL_LABELS.get(body, body.replace("_", " "))
        return f"Event {label} / {horizon}" if horizon else f"Event {label}"
    return text.replace("_", " ").title()


def _rank_ic_card(paths, include_js: bool) -> str:
    rank = _read_table(paths, "signal_rank_ic_summary")
    if rank.empty or not {"label", "mean_ic"}.issubset(rank.columns):
        return _empty_card("Signal Rank IC", "No rank-IC summary table found.")
    use = rank.sort_values("mean_ic").copy()
    fig = go.Figure(go.Bar(x=use["mean_ic"], y=use["label"], orientation="h", marker_color=_bar_colors(use["mean_ic"])))
    fig.update_layout(title="Signal Rank IC", xaxis_title="Mean IC", yaxis_title="", height=430, margin=dict(l=170, r=30, t=55, b=45))
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Signal Rank IC</h2>{_fig_html(fig, include_js, "ptpg-signal-rank-ic")}</section>'


def _bootstrap_placebo_card(paths, include_js: bool) -> str:
    bootstrap = _read_table(paths, "bootstrap_signal_summary")
    placebo = _read_table(paths, "placebo_signal_summary")
    if bootstrap.empty and placebo.empty:
        return _empty_card("Inference and Placebos", "No bootstrap or placebo tables found.")
    fig = go.Figure()
    if not bootstrap.empty and {"label", "observed_annualized", "ci5_annualized", "ci95_annualized"}.issubset(bootstrap.columns):
        use = bootstrap[bootstrap.get("n_months", pd.Series(999, index=bootstrap.index)) >= 36].sort_values("observed_annualized")
        fig.add_trace(
            go.Bar(
                name="Observed",
                x=use["observed_annualized"],
                y=use["label"],
                orientation="h",
                marker_color=_bar_colors(use["observed_annualized"]),
                error_x=dict(type="data", array=use["ci95_annualized"] - use["observed_annualized"], arrayminus=use["observed_annualized"] - use["ci5_annualized"]),
            )
        )
    if not placebo.empty and {"label", "placebo_mean_annualized", "placebo_ci5_annualized", "placebo_ci95_annualized"}.issubset(placebo.columns):
        sort_key = "observed_annualized" if "observed_annualized" in placebo.columns else "placebo_mean_annualized"
        use = placebo[placebo.get("n_months", pd.Series(999, index=placebo.index)) >= 36].sort_values(sort_key)
        fig.add_trace(
            go.Scatter(
                name="Placebo mean",
                x=use["placebo_mean_annualized"],
                y=use["label"],
                mode="markers",
                marker=dict(color="#455a64", size=8),
                error_x=dict(type="data", array=use["placebo_ci95_annualized"] - use["placebo_mean_annualized"], arrayminus=use["placebo_mean_annualized"] - use["placebo_ci5_annualized"]),
            )
        )
    fig.update_layout(title="Bootstrap and Month-Shuffled Placebos", xaxis_title="Annualized H-L return", yaxis_title="", height=460, margin=dict(l=190, r=30, t=55, b=45))
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Inference and Placebos</h2>{_fig_html(fig, include_js, "ptpg-inference-placebos")}</section>'


def _robustness_card(paths, include_js: bool) -> str:
    robust = _read_table(paths, "robustness_summary")
    if robust.empty or not {"label", "spec", "mean_annualized"}.issubset(robust.columns):
        return _empty_card("Robustness Heatmap", "No robustness summary table found.")
    specs = [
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
    spec_labels = {
        "all": "All",
        "nonmicrocap": "Ex micro",
        "mega_cap_excluded": "Ex mega",
        "liquid_price5": "Liquid",
        "patent_active": "Patent-active",
        "top_patent_stock_excluded": "Ex top patent",
        "high_rd": "High R&D",
        "industry_neutral": "Ind-neutral",
        "delay_1m": "Delay 1m",
        "delay_2m": "Delay 2m",
    }
    use = robust[robust["spec"].isin(specs)].copy()
    pivot = use.pivot_table(index="label", columns="spec", values="mean_annualized", aggfunc="mean")
    pivot = pivot[[c for c in specs if c in pivot.columns]]
    fig = go.Figure(go.Heatmap(z=pivot.to_numpy(dtype=float), x=[spec_labels.get(c, c.replace("_", " ")) for c in pivot.columns], y=pivot.index, colorscale="RdYlGn", zmid=0, colorbar_title="Annualized"))
    fig.update_layout(title="Robustness by Sample and Timing Screen", height=430, margin=dict(l=170, r=30, t=55, b=95))
    fig.update_xaxes(tickangle=-28)
    return f'<section class="card"><h2>Robustness Heatmap</h2>{_fig_html(fig, include_js, "ptpg-robustness-heatmap")}</section>'


def _walk_forward_card(paths, include_js: bool) -> str:
    deciles = _read_table(paths, "walk_forward_deciles")
    calibration = _read_table(paths, "walk_forward_calibration")
    if deciles.empty and calibration.empty:
        return _empty_card("Walk-Forward Models", "No walk-forward decile or calibration tables found.")
    fig = go.Figure()
    if not deciles.empty and {"model", "month", "cum_high_low"}.issubset(deciles.columns):
        deciles["month"] = pd.to_datetime(deciles["month"])
        for model, g in deciles.groupby("model"):
            fig.add_trace(go.Scatter(x=g["month"], y=g["cum_high_low"], name=f"{model} cumulative", mode="lines"))
    if not calibration.empty and {"model", "decile", "mean_realized"}.issubset(calibration.columns):
        for model, g in calibration.groupby("model"):
            fig.add_trace(go.Scatter(x=g["decile"], y=g["mean_realized"] * 12, name=f"{model} calibration", mode="lines+markers", visible="legendonly"))
    fig.update_layout(title="Walk-Forward Cumulative Returns and Calibration", xaxis_title="Month / decile", yaxis_title="Return", height=430, margin=dict(l=60, r=30, t=55, b=45))
    fig.add_hline(y=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Walk-Forward Models</h2>{_fig_html(fig, include_js, "ptpg-walk-forward-models")}</section>'


def _holding_period_card(paths, include_js: bool) -> str:
    holding = _read_table(paths, "holding_period_summary")
    required = {"model", "horizon_months", "annualized_high_low"}
    if holding.empty or not required.issubset(holding.columns):
        return _empty_card("Holding Periods", "No walk-forward holding-period diagnostics found.")
    use = holding.copy()
    use["horizon_months"] = pd.to_numeric(use["horizon_months"], errors="coerce")
    use["annualized_high_low"] = pd.to_numeric(use["annualized_high_low"], errors="coerce")
    use = use.dropna(subset=["horizon_months", "annualized_high_low"]).sort_values(["model", "horizon_months"])
    if use.empty:
        return _empty_card("Holding Periods", "Holding-period rows were empty after cleaning.")
    fig = go.Figure()
    for model, group in use.groupby("model"):
        custom = np.column_stack(
            [
                pd.to_numeric(group.get("high_low_tstat_hac", pd.Series(np.nan, index=group.index)), errors="coerce").fillna(np.nan),
                pd.to_numeric(group.get("n_months", pd.Series(np.nan, index=group.index)), errors="coerce").fillna(np.nan),
            ]
        )
        fig.add_trace(
            go.Scatter(
                name=str(model).replace("_", " ").title(),
                x=group["horizon_months"],
                y=group["annualized_high_low"],
                customdata=custom,
                mode="lines+markers",
                hovertemplate="%{x:.0f}m horizon<br>Annualized H-L: %{y:.2%}<br>t-stat: %{customdata[0]:.2f}<br>Months: %{customdata[1]:.0f}<extra></extra>",
            )
        )
    fig.update_layout(title="Walk-Forward Holding-Period Decay", xaxis_title="Holding horizon, months", yaxis_title="Annualized H-L return", height=430, margin=dict(l=65, r=30, t=55, b=45))
    fig.add_hline(y=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Holding Periods</h2>{_fig_html(fig, include_js, "ptpg-holding-periods")}</section>'


def _risk_diagnostics_card(paths, include_js: bool) -> str:
    risk = _read_table(paths, "portfolio_risk_summary")
    required = {"strategy_label", "net_sharpe", "net_max_drawdown", "net_annualized"}
    if risk.empty or not required.issubset(risk.columns):
        return _empty_card("Portfolio Risk", "No portfolio risk diagnostics found.")
    use = risk.copy()
    for col in ["net_sharpe", "net_max_drawdown", "net_annualized", "net_sortino", "n_periods"]:
        if col in use.columns:
            use[col] = pd.to_numeric(use[col], errors="coerce")
    use = use.dropna(subset=["net_sharpe", "net_max_drawdown", "net_annualized"])
    if use.empty:
        return _empty_card("Portfolio Risk", "Portfolio risk diagnostics have no plottable rows.")
    use["importance"] = use["net_sharpe"].abs() + use["net_annualized"].abs()
    use = use.sort_values("importance").tail(16).sort_values("net_sharpe")
    custom = np.column_stack(
        [
            pd.to_numeric(use.get("net_sortino", pd.Series(np.nan, index=use.index)), errors="coerce").fillna(np.nan),
            pd.to_numeric(use.get("n_periods", pd.Series(np.nan, index=use.index)), errors="coerce").fillna(np.nan),
            pd.to_numeric(use.get("cost_bps_one_way", pd.Series(np.nan, index=use.index)), errors="coerce").fillna(np.nan),
            pd.to_numeric(use["net_annualized"], errors="coerce").fillna(np.nan),
        ]
    )
    fig = go.Figure(
        go.Scatter(
            x=use["net_max_drawdown"],
            y=use["net_sharpe"],
            mode="markers",
            text=use["strategy_label"],
            customdata=custom,
            marker=dict(
                size=11,
                color=use["net_annualized"],
                colorscale="RdYlGn",
                cmid=0,
                line=dict(width=0.7, color="#203040"),
                colorbar=dict(title="Net return"),
            ),
            hovertemplate="%{text}<br>Net Sharpe: %{y:.2f}<br>Max drawdown: %{x:.2%}<br>Net return: %{customdata[3]:.2%}<br>Sortino: %{customdata[0]:.2f}<br>Periods: %{customdata[1]:.0f}<br>Cost: %{customdata[2]:.0f} bps<extra></extra>",
        )
    )
    fig.update_layout(title="Net Sharpe and Drawdown by Portfolio Stream", xaxis_title="Net max drawdown", yaxis_title="Net Sharpe", height=430, margin=dict(l=60, r=30, t=55, b=45))
    fig.add_hline(y=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Portfolio Risk</h2>{_fig_html(fig, include_js, "ptpg-portfolio-risk")}</section>'


def _implementation_strategy_card(paths, include_js: bool) -> str:
    summary = _read_table(paths, "implementation_strategy_summary")
    required = {
        "model",
        "feature_group",
        "quantiles",
        "top_net_excess_annualized",
        "top_net_minus_benchmark_annualized",
        "net_high_low_annualized",
        "top_net_minus_benchmark_sharpe",
        "net_high_low_sharpe",
    }
    if summary.empty or not required.issubset(summary.columns):
        return _empty_card("Implementation Strategies", "No implementation-strategy diagnostics found.")
    use = summary[summary["model"].astype(str).eq("lightgbm") & summary["quantiles"].eq(10)].copy()
    if use.empty:
        use = summary[summary["quantiles"].eq(pd.to_numeric(summary["quantiles"], errors="coerce").max())].copy()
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
    if use.empty:
        return _empty_card("Implementation Strategies", "Implementation strategy rows were not plottable.")
    labels = use["feature_group"].map(lambda x: FEATURE_GROUP_LABELS.get(str(x), str(x).replace("_", " ").title()))
    fig = go.Figure()
    custom_top = np.column_stack(
        [
            use["top_net_minus_benchmark_tstat_hac"].fillna(np.nan),
            use["top_net_minus_benchmark_sharpe"].fillna(np.nan),
            pd.to_numeric(use.get("mean_top_turnover", pd.Series(np.nan, index=use.index)), errors="coerce").fillna(np.nan),
        ]
    )
    custom_hl = np.column_stack(
        [
            use["net_high_low_tstat_hac"].fillna(np.nan),
            use["net_high_low_sharpe"].fillna(np.nan),
            pd.to_numeric(use.get("mean_long_short_turnover", pd.Series(np.nan, index=use.index)), errors="coerce").fillna(np.nan),
        ]
    )
    fig.add_trace(
        go.Bar(
            name="Top decile net",
            x=use["top_net_excess_annualized"],
            y=labels,
            orientation="h",
            marker_color="#7f8c8d",
            hovertemplate="%{y}<br>Top-decile net excess: %{x:.2%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Top minus universe",
            x=use["top_net_minus_benchmark_annualized"],
            y=labels,
            orientation="h",
            marker_color="#2f6f5e",
            customdata=custom_top,
            hovertemplate="%{y}<br>Top minus universe: %{x:.2%}<br>t-stat: %{customdata[0]:.2f}<br>Sharpe: %{customdata[1]:.2f}<br>Top turnover: %{customdata[2]:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Top minus bottom",
            x=use["net_high_low_annualized"],
            y=labels,
            orientation="h",
            marker_color="#4f7cac",
            customdata=custom_hl,
            hovertemplate="%{y}<br>Top-minus-bottom: %{x:.2%}<br>t-stat: %{customdata[0]:.2f}<br>Sharpe: %{customdata[1]:.2f}<br>Long-short turnover: %{customdata[2]:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Frozen Prediction Strategies After Trading Costs",
        xaxis_title="Annualized return",
        yaxis_title="",
        barmode="group",
        height=470,
        margin=dict(l=225, r=30, t=55, b=55),
        yaxis=dict(tickfont=dict(size=10), automargin=True),
    )
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Implementation Strategies</h2>{_fig_html(fig, include_js, "ptpg-implementation-strategies")}</section>'


def _strategy_stability_card(paths, include_js: bool) -> str:
    stability = _read_table(paths, "strategy_stability_summary")
    required = {"strategy_label", "full_net_annualized", "worst_split_net_annualized", "last_split_net_annualized", "stable_positive"}
    if stability.empty or not required.issubset(stability.columns):
        return _empty_card("Strategy Stability", "No split-sample strategy-stability diagnostics found.")
    use = stability.copy()
    for col in ["full_net_annualized", "worst_split_net_annualized", "last_split_net_annualized"]:
        use[col] = pd.to_numeric(use[col], errors="coerce")
    use = use.dropna(subset=["full_net_annualized", "worst_split_net_annualized"])
    if use.empty:
        return _empty_card("Strategy Stability", "Strategy-stability rows were not plottable.")
    use["rank_score"] = use["full_net_annualized"] + use["worst_split_net_annualized"]
    use = use.sort_values("rank_score").tail(10)
    labels = use["strategy_label"].map(_compact_model_selection_label)
    custom = np.column_stack(
        [
            use["last_split_net_annualized"].fillna(np.nan),
            pd.to_numeric(use.get("valid_split_count", pd.Series(np.nan, index=use.index)), errors="coerce").fillna(np.nan),
            use["stable_positive"].astype(bool).astype(int),
        ]
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Full OOS",
            x=use["full_net_annualized"],
            y=labels,
            orientation="h",
            marker_color=_bar_colors(use["full_net_annualized"]),
            customdata=custom,
            hovertemplate="%{y}<br>Full OOS: %{x:.2%}<br>Late split: %{customdata[0]:.2%}<br>Splits: %{customdata[1]:.0f}<br>Stable positive: %{customdata[2]}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Worst split",
            x=use["worst_split_net_annualized"],
            y=labels,
            orientation="h",
            marker_color="#7f8c8d",
            hovertemplate="%{y}<br>Worst split: %{x:.2%}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Out-of-Sample Strategy Stability Across Split Periods",
        xaxis_title="Annualized net return",
        yaxis_title="",
        barmode="group",
        height=520,
        margin=dict(l=230, r=30, t=55, b=55),
        yaxis=dict(tickfont=dict(size=10), automargin=True),
    )
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Strategy Stability</h2>{_fig_html(fig, include_js, "ptpg-strategy-stability")}</section>'


def _cost_drag_card(paths, include_js: bool) -> str:
    summary = _read_table(paths, "cost_drag_summary")
    required = {"strategy_label", "cost_model", "cost_bps", "net_return_annualized", "gross_return_annualized"}
    if summary.empty or not required.issubset(summary.columns):
        return _empty_card("Cost Drag", "No one-way and two-way cost-drag diagnostics found.")
    use = summary[summary["cost_bps"].eq(10)].copy()
    if use.empty:
        use = summary[summary["cost_bps"].eq(pd.to_numeric(summary["cost_bps"], errors="coerce").min())].copy()
    if "turnover_observed_share" in use.columns:
        use = use[pd.to_numeric(use["turnover_observed_share"], errors="coerce").fillna(0.0).gt(0)].copy()
    if use.empty:
        return _empty_card("Cost Drag", "No cost-drag rows have observed turnover.")
    use["gross_return_annualized"] = pd.to_numeric(use["gross_return_annualized"], errors="coerce")
    use["net_return_annualized"] = pd.to_numeric(use["net_return_annualized"], errors="coerce")
    top_strategies = (
        use[use["cost_model"].astype(str).eq("two_way")]
        .dropna(subset=["net_return_annualized"])
        .sort_values("net_return_annualized")
        .tail(8)["strategy"]
        .astype(str)
        .tolist()
    )
    if not top_strategies:
        return _empty_card("Cost Drag", "Cost-drag rows had no plottable two-way net returns.")
    use = use[use["strategy"].astype(str).isin(top_strategies)].copy()
    labels = use.drop_duplicates("strategy").set_index("strategy")["strategy_label"].to_dict()
    ordered = (
        use[use["cost_model"].astype(str).eq("two_way")]
        .set_index("strategy")
        .reindex(top_strategies)
        .sort_values("net_return_annualized")
        .index.tolist()
    )
    fig = go.Figure()
    gross = use.drop_duplicates("strategy").set_index("strategy").reindex(ordered)
    fig.add_trace(go.Bar(name="Gross", x=gross["gross_return_annualized"], y=[labels.get(s, s) for s in ordered], orientation="h", marker_color="#7f8c8d"))
    for model, color in [("one_way", "#2f6f5e"), ("two_way", "#b35c44")]:
        group = use[use["cost_model"].astype(str).eq(model)].set_index("strategy").reindex(ordered)
        fig.add_trace(go.Bar(name=model.replace("_", " ").title(), x=group["net_return_annualized"], y=[labels.get(s, s) for s in ordered], orientation="h", marker_color=color))
    cost = int(pd.to_numeric(use["cost_bps"], errors="coerce").dropna().iloc[0])
    fig.update_layout(title=f"One-Way versus Two-Way Cost Drag ({cost} bps)", xaxis_title="Annualized return", yaxis_title="", barmode="group", height=500, margin=dict(l=230, r=30, t=55, b=45))
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Cost Drag</h2>{_fig_html(fig, include_js, "ptpg-cost-drag")}</section>'


def _capacity_adv_card(paths, include_js: bool) -> str:
    capacity = _read_table(paths, "capacity_adv_summary")
    required = {"label", "adv_bucket", "median_capacity_at_adv_cap", "median_p95_participation_at_aum"}
    if capacity.empty or not required.issubset(capacity.columns):
        return _empty_card("ADV Capacity", "No ADV-bucket capacity diagnostics found.")
    use = capacity.copy()
    use["median_capacity_mm"] = pd.to_numeric(use["median_capacity_at_adv_cap"], errors="coerce") / 1_000_000
    use["median_p95_participation_at_aum"] = pd.to_numeric(use["median_p95_participation_at_aum"], errors="coerce")
    use = use.dropna(subset=["median_capacity_mm"])
    if use.empty:
        return _empty_card("ADV Capacity", "Capacity diagnostics had no plottable capacity estimates.")
    bucket_order = {"low": 0, "mid": 1, "high": 2}
    use["bucket_order"] = use["adv_bucket"].map(bucket_order).fillna(99)
    keep_signals = use.groupby("label")["median_capacity_mm"].median().sort_values(ascending=False).head(5).index
    use = use[use["label"].isin(keep_signals)].sort_values(["label", "bucket_order"])
    use["plot_label"] = use["label"].astype(str) + " / " + use["adv_bucket"].astype(str).str.title()
    colors = use["adv_bucket"].map({"low": "#b35c44", "mid": "#7f8c8d", "high": "#2f6f5e"}).fillna("#455a64")
    custom = np.column_stack([use["median_p95_participation_at_aum"].fillna(np.nan)])
    fig = go.Figure(
        go.Bar(
            x=use["median_capacity_mm"],
            y=use["plot_label"],
            orientation="h",
            marker_color=colors,
            customdata=custom,
            hovertemplate="%{y}<br>Median capacity: $%{x:.1f}mm<br>Median p95 participation at AUM: %{customdata[0]:.2%}<extra></extra>",
        )
    )
    fig.update_layout(title="Capacity by Average Daily Dollar Volume Bucket", xaxis_title="Median capacity at 5% ADV cap, $mm", yaxis_title="", height=500, margin=dict(l=240, r=30, t=55, b=45))
    return f'<section class="card"><h2>ADV Capacity</h2>{_fig_html(fig, include_js, "ptpg-adv-capacity")}</section>'


def _factor_exposure_card(paths, include_js: bool) -> str:
    summary = _read_table(paths, "factor_exposure_summary")
    loadings = _read_table(paths, "factor_loadings")
    required_summary = {"strategy", "strategy_label", "return_type", "spec", "alpha_annualized"}
    required_loadings = {"strategy", "return_type", "spec", "factor_label", "beta"}
    if summary.empty or loadings.empty or not required_summary.issubset(summary.columns) or not required_loadings.issubset(loadings.columns):
        return _empty_card("Factor Exposures", "No factor exposure decomposition found.")
    use_summary = summary[summary["return_type"].astype(str).eq("net") & summary["spec"].astype(str).eq("ff5_mom")].copy()
    use_loadings = loadings[loadings["return_type"].astype(str).eq("net") & loadings["spec"].astype(str).eq("ff5_mom")].copy()
    if use_summary.empty or use_loadings.empty:
        return _empty_card("Factor Exposures", "No net FF5 plus momentum exposure rows found.")
    use_summary["alpha_annualized"] = pd.to_numeric(use_summary["alpha_annualized"], errors="coerce")
    keep = use_summary.dropna(subset=["alpha_annualized"]).sort_values("alpha_annualized", key=lambda s: s.abs()).tail(10)
    use_loadings = use_loadings[use_loadings["strategy"].isin(set(keep["strategy"]))].copy()
    use_loadings["beta"] = pd.to_numeric(use_loadings["beta"], errors="coerce")
    pivot = use_loadings.pivot_table(index="strategy", columns="factor_label", values="beta", aggfunc="mean")
    labels = keep.set_index("strategy")["strategy_label"].to_dict()
    pivot = pivot.reindex(keep["strategy"].tolist())
    pivot.index = [labels.get(idx, idx) for idx in pivot.index]
    if pivot.empty:
        return _empty_card("Factor Exposures", "Factor exposure rows were empty after cleaning.")
    fig = go.Figure(go.Heatmap(z=pivot.to_numpy(dtype=float), x=pivot.columns, y=pivot.index, colorscale="RdBu", zmid=0, colorbar_title="Beta"))
    fig.update_layout(title="Net FF5 + Momentum Factor Loadings", height=max(430, 38 * len(pivot.index) + 130), margin=dict(l=260, r=30, t=55, b=75))
    return f'<section class="card"><h2>Factor Exposures</h2>{_fig_html(fig, include_js, "ptpg-factor-exposures")}</section>'


def _pricing_error_card(paths, include_js: bool) -> str:
    summary = _read_table(paths, "pricing_error_summary")
    if summary.empty or not {"weighting", "spec", "mean_abs_alpha_annualized", "grs_p_value"}.issubset(summary.columns):
        return _empty_card("Pricing Errors", "No French test-asset pricing-error diagnostics found.")
    use = summary.copy()
    use["mean_abs_alpha_annualized"] = pd.to_numeric(use["mean_abs_alpha_annualized"], errors="coerce")
    use["grs_p_value"] = pd.to_numeric(use["grs_p_value"], errors="coerce")
    use = use.dropna(subset=["mean_abs_alpha_annualized"])
    order = {"capm": 0, "ff3": 1, "ff5": 2, "ff5_mom": 3}
    use["order"] = use["spec"].map(order).fillna(99)
    fig = go.Figure()
    for weighting, group in use.sort_values("order").groupby("weighting", sort=False):
        labels = [str(x).replace("_", " ").upper() if str(x).startswith("ff") else str(x).upper() for x in group["spec"]]
        custom = np.column_stack(
            [
                pd.to_numeric(group["rms_alpha_annualized"], errors="coerce").fillna(np.nan),
                pd.to_numeric(group["grs_p_value"], errors="coerce").fillna(np.nan),
            ]
        )
        fig.add_trace(
            go.Bar(
                name=str(weighting).replace("_", " ").title(),
                x=labels,
                y=group["mean_abs_alpha_annualized"],
                customdata=custom,
                hovertemplate="%{x}<br>Mean abs alpha: %{y:.2%}<br>RMS alpha: %{customdata[0]:.2%}<br>GRS p-value: %{customdata[1]:.3f}<extra></extra>",
            )
        )
    fig.update_layout(
        title="French 25 Test-Asset Pricing Errors",
        xaxis_title="Factor specification",
        yaxis_title="Mean absolute annualized alpha",
        barmode="group",
        height=430,
        margin=dict(l=70, r=30, t=55, b=65),
    )
    return f'<section class="card"><h2>Pricing Errors</h2>{_fig_html(fig, include_js, "ptpg-pricing-errors")}</section>'


def _channel_diagnostics_card(paths, include_js: bool) -> str:
    spreads = _read_table(paths, "channel_spread_summary")
    if spreads.empty or not {"signal_label", "channel_label", "diff_annualized", "diff_tstat_hac"}.issubset(spreads.columns):
        return _empty_card("Attention Channels", "No attention or intangibility channel diagnostics found.")
    use = spreads.copy()
    use["diff_annualized"] = pd.to_numeric(use["diff_annualized"], errors="coerce")
    use["diff_tstat_hac"] = pd.to_numeric(use["diff_tstat_hac"], errors="coerce")
    use = use.dropna(subset=["diff_annualized"])
    if use.empty:
        return _empty_card("Attention Channels", "Channel diagnostics had no plottable rows.")
    use["importance"] = use["diff_annualized"].abs()
    use = use.sort_values("importance").tail(10).sort_values("diff_annualized")
    use["plot_label"] = use["signal_label"].astype(str) + " / " + use["channel_label"].astype(str)
    fig = go.Figure(
        go.Bar(
            x=use["diff_annualized"],
            y=use["plot_label"],
            orientation="h",
            marker_color=_bar_colors(use["diff_annualized"]),
            customdata=np.column_stack([use["diff_tstat_hac"].fillna(np.nan), pd.to_numeric(use.get("n_months", pd.Series(np.nan, index=use.index)), errors="coerce").fillna(np.nan)]),
            hovertemplate="%{y}<br>High-channel minus low-channel spread: %{x:.2%}<br>t-stat: %{customdata[0]:.2f}<br>Months: %{customdata[1]:.0f}<extra></extra>",
        )
    )
    fig.update_layout(title="Patent-Signal Channel Spreads", xaxis_title="Annualized difference in H-L return", yaxis_title="", height=500, margin=dict(l=250, r=30, t=55, b=45))
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Attention Channels</h2>{_fig_html(fig, include_js, "ptpg-channel-diagnostics")}</section>'


def _macro_interactions_card(paths, include_js: bool) -> str:
    macro = _read_table(paths, "macro_interaction_summary")
    required = {"signal_label", "state_label", "interaction_annualized", "interaction_tstat_hac"}
    if macro.empty or not required.issubset(macro.columns):
        return _empty_card("Macro Interactions", "No signal-by-macro interaction diagnostics found.")
    use = macro.copy()
    use["interaction_annualized"] = pd.to_numeric(use["interaction_annualized"], errors="coerce")
    use["interaction_tstat_hac"] = pd.to_numeric(use["interaction_tstat_hac"], errors="coerce")
    use = use.dropna(subset=["interaction_annualized"])
    if use.empty:
        return _empty_card("Macro Interactions", "Macro interaction rows had no plottable coefficients.")
    use["importance"] = use["interaction_tstat_hac"].abs().fillna(0) + use["interaction_annualized"].abs()
    use = use.sort_values("importance").tail(12).sort_values("interaction_annualized")
    use["plot_label"] = use["signal_label"].astype(str) + " x " + use["state_label"].astype(str)
    fig = go.Figure(
        go.Bar(
            x=use["interaction_annualized"],
            y=use["plot_label"],
            orientation="h",
            marker_color=_bar_colors(use["interaction_annualized"]),
            customdata=np.column_stack([use["interaction_tstat_hac"].fillna(np.nan)]),
            hovertemplate="%{y}<br>Interaction: %{x:.2%}<br>t-stat: %{customdata[0]:.2f}<extra></extra>",
        )
    )
    fig.update_layout(title="Signal Slopes Conditional on Macro States", xaxis_title="Annualized interaction coefficient", yaxis_title="", height=500, margin=dict(l=245, r=30, t=55, b=45))
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Macro Interactions</h2>{_fig_html(fig, include_js, "ptpg-macro-interactions")}</section>'


def _model_selection_card(paths, include_js: bool) -> str:
    dm = _read_table(paths, "dm_loss_comparison")
    reality = _read_table(paths, "reality_check_strategies")
    reality_summary = _read_table(paths, "reality_check_summary")
    if dm.empty and reality.empty:
        return _empty_card("Model Selection", "No Diebold-Mariano or Reality Check diagnostics found.")
    fig = go.Figure()
    if not dm.empty and {"loss", "strategy_a_label", "strategy_b_label", "dm_tstat_hac"}.issubset(dm.columns):
        use = dm.copy()
        use["dm_tstat_hac"] = pd.to_numeric(use["dm_tstat_hac"], errors="coerce")
        use = use.dropna(subset=["dm_tstat_hac"]).sort_values("dm_tstat_hac", key=lambda s: s.abs()).tail(6)
        loss_labels = use["loss"].astype(str).str.replace("_error", "", regex=False).str.replace("_", " ", regex=False).str.title()
        strategy_a = use["strategy_a_label"].map(_compact_model_selection_label)
        strategy_b = use["strategy_b_label"].map(_compact_model_selection_label)
        use["plot_label"] = [f"{loss}: {left} vs {right}" for loss, left, right in zip(loss_labels, strategy_a, strategy_b)]
        fig.add_trace(
            go.Bar(
                name="DM t-stat",
                x=use["dm_tstat_hac"],
                y=use["plot_label"],
                orientation="h",
                marker_color=_bar_colors(use["dm_tstat_hac"]),
                visible=True,
            )
        )
    if not reality.empty and {"strategy_label", "mean_annualized"}.issubset(reality.columns):
        use = reality.copy()
        use["mean_annualized"] = pd.to_numeric(use["mean_annualized"], errors="coerce")
        use = use.dropna(subset=["mean_annualized"]).sort_values("mean_annualized").tail(6)
        use["plot_label"] = use["strategy_label"].map(_compact_model_selection_label)
        pvalue = None
        if not reality_summary.empty and "reality_check_p_value" in reality_summary.columns:
            pvalue = pd.to_numeric(reality_summary["reality_check_p_value"], errors="coerce").dropna()
        name = f"Reality Check p={pvalue.iloc[0]:.2f}" if pvalue is not None and not pvalue.empty else "Reality Check"
        fig.add_trace(
            go.Bar(
                name=name,
                x=use["mean_annualized"],
                y=use["plot_label"],
                orientation="h",
                marker_color=_bar_colors(use["mean_annualized"]),
                visible="legendonly",
            )
        )
    fig.update_layout(
        title="Model Selection and Data-Snooping Diagnostics",
        xaxis_title="t-stat or annualized net return",
        yaxis_title="",
        height=430,
        margin=dict(l=215, r=30, t=55, b=45),
        yaxis=dict(tickfont=dict(size=10), automargin=True),
    )
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Model Selection</h2>{_fig_html(fig, include_js, "ptpg-model-selection")}</section>'


def _beta_neutral_card(paths, include_js: bool) -> str:
    summary = _read_table(paths, "beta_neutral_summary")
    required = {"strategy_label", "mean_net_beta_hedged_annualized", "mean_raw_hl_annualized", "net_beta_hedged_tstat_hac"}
    if summary.empty or not required.issubset(summary.columns):
        return _empty_card("Beta-Neutral Portfolios", "No beta-neutral portfolio diagnostics found.")
    use = summary.copy()
    use["mean_net_beta_hedged_annualized"] = pd.to_numeric(use["mean_net_beta_hedged_annualized"], errors="coerce")
    use["mean_raw_hl_annualized"] = pd.to_numeric(use["mean_raw_hl_annualized"], errors="coerce")
    use = use.dropna(subset=["mean_net_beta_hedged_annualized"]).sort_values("mean_net_beta_hedged_annualized").tail(8)
    use["plot_label"] = use["strategy_label"].map(_compact_model_selection_label)
    custom = np.column_stack(
        [
            pd.to_numeric(use["net_beta_hedged_tstat_hac"], errors="coerce").fillna(np.nan),
            pd.to_numeric(use.get("mean_beta_spread", pd.Series(np.nan, index=use.index)), errors="coerce").fillna(np.nan),
            pd.to_numeric(use.get("mean_turnover", pd.Series(np.nan, index=use.index)), errors="coerce").fillna(np.nan),
        ]
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Net beta-hedged",
            x=use["mean_net_beta_hedged_annualized"],
            y=use["plot_label"],
            orientation="h",
            marker_color=_bar_colors(use["mean_net_beta_hedged_annualized"]),
            customdata=custom,
            hovertemplate="%{y}<br>Net beta-hedged: %{x:.2%}<br>t-stat: %{customdata[0]:.2f}<br>Beta spread: %{customdata[1]:.2f}<br>Turnover: %{customdata[2]:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Raw H-L",
            x=use["mean_raw_hl_annualized"],
            y=use["plot_label"],
            mode="markers",
            marker=dict(color="#455a64", symbol="diamond", size=8),
        )
    )
    fig.update_layout(
        title="Ex Ante Market-Beta-Hedged Long-Short Returns",
        xaxis_title="Annualized return",
        yaxis_title="",
        height=430,
        margin=dict(l=215, r=30, t=55, b=55),
        yaxis=dict(tickfont=dict(size=10), automargin=True),
    )
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Beta-Neutral Portfolios</h2>{_fig_html(fig, include_js, "ptpg-beta-neutral")}</section>'


def _industry_neutral_card(paths, include_js: bool) -> str:
    summary = _read_table(paths, "industry_neutral_summary")
    required = {"strategy_label", "spec", "net_annualized", "net_tstat_hac"}
    if summary.empty or not required.issubset(summary.columns):
        return _empty_card("Industry Neutrality", "No industry-neutral prediction portfolio diagnostics found.")
    use = summary[summary["spec"].isin(["raw", "industry_score_neutral", "within_industry"])].copy()
    use["net_annualized"] = pd.to_numeric(use["net_annualized"], errors="coerce")
    raw_labels = use[use["spec"].eq("raw")].dropna(subset=["net_annualized"]).sort_values("net_annualized").tail(8)["strategy_label"].tolist()
    use = use[use["strategy_label"].isin(raw_labels)].copy()
    if use.empty:
        return _empty_card("Industry Neutrality", "Industry-neutral diagnostics had no plottable rows.")
    spec_labels = {
        "raw": "Raw",
        "industry_score_neutral": "Score-neutral",
        "within_industry": "Within-industry",
    }
    fig = go.Figure()
    for spec in ["raw", "industry_score_neutral", "within_industry"]:
        group = use[use["spec"].eq(spec)].copy()
        if group.empty:
            continue
        group["order"] = group["strategy_label"].map({label: idx for idx, label in enumerate(raw_labels)}).fillna(99)
        group = group.sort_values("order")
        custom = np.column_stack(
            [
                pd.to_numeric(group.get("net_tstat_hac", pd.Series(np.nan, index=group.index)), errors="coerce").fillna(np.nan),
                pd.to_numeric(group.get("mean_turnover", pd.Series(np.nan, index=group.index)), errors="coerce").fillna(np.nan),
            ]
        )
        fig.add_trace(
            go.Bar(
                name=spec_labels.get(spec, spec),
                x=group["net_annualized"],
                y=group["strategy_label"].map(_compact_model_selection_label),
                orientation="h",
                customdata=custom,
                hovertemplate="%{y}<br>%{fullData.name}: %{x:.2%}<br>t-stat: %{customdata[0]:.2f}<br>Turnover: %{customdata[1]:.2f}<extra></extra>",
            )
        )
    fig.update_layout(
        title="Prediction Portfolios After SIC2 Industry Controls",
        xaxis_title="Annualized net high-minus-low return",
        yaxis_title="",
        barmode="group",
        height=520,
        margin=dict(l=230, r=30, t=55, b=55),
        yaxis=dict(tickfont=dict(size=10), automargin=True),
    )
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Industry Neutrality</h2>{_fig_html(fig, include_js, "ptpg-industry-neutral")}</section>'


def _strategy_selection_card(paths, include_js: bool) -> str:
    summary = _read_table(paths, "strategy_selection_summary")
    required = {"period", "strategy_label", "net_beta_hedged_annualized", "net_beta_hedged_tstat_hac"}
    if summary.empty or not required.issubset(summary.columns):
        return _empty_card("Strategy Selection", "No pre-holdout strategy-selection diagnostics found.")
    holdout = summary[summary["period"].astype(str).eq("holdout")].copy()
    if holdout.empty:
        return _empty_card("Strategy Selection", "No holdout rows found for strategy selection.")
    holdout["net_beta_hedged_annualized"] = pd.to_numeric(holdout["net_beta_hedged_annualized"], errors="coerce")
    holdout = holdout.dropna(subset=["net_beta_hedged_annualized"]).sort_values("net_beta_hedged_annualized").tail(10)
    if holdout.empty:
        return _empty_card("Strategy Selection", "Strategy-selection holdout returns are not plottable.")
    holdout["plot_label"] = holdout["strategy_label"].map(_compact_model_selection_label)
    custom = np.column_stack(
        [
            pd.to_numeric(holdout["net_beta_hedged_tstat_hac"], errors="coerce").fillna(np.nan),
            pd.to_numeric(holdout.get("net_beta_hedged_sharpe", pd.Series(np.nan, index=holdout.index)), errors="coerce").fillna(np.nan),
            pd.to_numeric(holdout.get("median_capacity_at_adv_cap", pd.Series(np.nan, index=holdout.index)), errors="coerce").fillna(np.nan) / 1_000_000,
        ]
    )
    fig = go.Figure(
        go.Bar(
            x=holdout["net_beta_hedged_annualized"],
            y=holdout["plot_label"],
            orientation="h",
            marker_color=_bar_colors(holdout["net_beta_hedged_annualized"]),
            customdata=custom,
            hovertemplate="%{y}<br>Holdout net beta-hedged: %{x:.2%}<br>t-stat: %{customdata[0]:.2f}<br>Sharpe: %{customdata[1]:.2f}<br>Median capacity: $%{customdata[2]:.1f}mm<extra></extra>",
        )
    )
    fig.update_layout(
        title="2018-2019 Holdout After Pre-2018 Strategy Selection",
        xaxis_title="Annualized net beta-hedged return",
        yaxis_title="",
        height=460,
        margin=dict(l=235, r=30, t=55, b=55),
        yaxis=dict(tickfont=dict(size=10), automargin=True),
    )
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Strategy Selection</h2>{_fig_html(fig, include_js, "ptpg-strategy-selection")}</section>'


def _feature_ablation_card(paths, include_js: bool) -> str:
    summary = _read_table(paths, "feature_ablation_summary")
    required = {"model", "feature_group", "mean_monthly_rank_ic", "annualized_high_low"}
    if summary.empty or not required.issubset(summary.columns):
        return _empty_card("Feature Ablation", "No strict walk-forward feature-ablation summary found.")
    order = {"controls_only": 0, "wrds_patent": 1, "semantic_patent": 2, "full": 3}
    use = summary.copy()
    use["order"] = use["feature_group"].map(order).fillna(99).astype(int)
    labels = use.sort_values("order")["feature_group"].drop_duplicates().tolist()
    labels = [label for label in labels if label in set(use["feature_group"])]
    fig = go.Figure()
    for model, group in use.sort_values("order").groupby("model"):
        g = group.set_index("feature_group").reindex(labels).reset_index()
        shown_labels = [FEATURE_GROUP_LABELS.get(str(x), str(x).replace("_", " ").title()) for x in g["feature_group"]]
        custom = np.column_stack(
            [
                pd.to_numeric(g["annualized_high_low"], errors="coerce").fillna(np.nan),
                pd.to_numeric(g.get("monthly_rank_ic_tstat", pd.Series(np.nan, index=g.index)), errors="coerce").fillna(np.nan),
                pd.to_numeric(g.get("delta_mean_monthly_rank_ic_vs_controls", pd.Series(np.nan, index=g.index)), errors="coerce").fillna(np.nan),
            ]
        )
        fig.add_trace(
            go.Bar(
                name=str(model).replace("_", " ").title(),
                x=shown_labels,
                y=pd.to_numeric(g["mean_monthly_rank_ic"], errors="coerce"),
                customdata=custom,
                hovertemplate="%{x}<br>Rank IC: %{y:.4f}<br>Annualized H-L: %{customdata[0]:.2%}<br>t-stat: %{customdata[1]:.2f}<br>Delta IC vs controls: %{customdata[2]:.4f}<extra></extra>",
            )
        )
    fig.update_layout(title="Strict Walk-Forward Feature Ablation", xaxis_title="", yaxis_title="Mean monthly rank IC", barmode="group", height=430, margin=dict(l=60, r=30, t=55, b=95))
    fig.add_hline(y=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Feature Ablation</h2>{_fig_html(fig, include_js, "ptpg-feature-ablation")}</section>'


def _feature_ablation_economics_card(paths, include_js: bool) -> str:
    economics = _read_table(paths, "feature_ablation_economics")
    required = {"model", "feature_group", "net_annualized_return_preferred_cost", "preferred_cost_bps_one_way"}
    if economics.empty or not required.issubset(economics.columns):
        return _empty_card("Ablation Economics", "No feature-ablation cost or alpha table found.")
    use = economics.copy()
    order = {"controls_only": 0, "wrds_patent": 1, "semantic_patent": 2, "full": 3}
    use["order"] = use["feature_group"].map(order).fillna(99).astype(int)
    model_labels = use["model"].map({"lightgbm": "LightGBM", "elastic_net": "Elastic Net"}).fillna(use["model"].astype(str).str.replace("_", " ", regex=False).str.title())
    use["plot_label"] = model_labels + " / " + use["feature_group"].map(lambda x: FEATURE_GROUP_LABELS.get(str(x), str(x).replace("_", " ").title()))
    use["net_return"] = pd.to_numeric(use["net_annualized_return_preferred_cost"], errors="coerce")
    use = use.dropna(subset=["net_return"]).sort_values(["model", "order"])
    if use.empty:
        return _empty_card("Ablation Economics", "Feature-ablation economics table has no plottable returns.")
    cost = int(pd.to_numeric(use["preferred_cost_bps_one_way"], errors="coerce").dropna().iloc[0])
    fig = go.Figure()
    custom = np.column_stack(
        [
            pd.to_numeric(use.get("net_tstat_hac_preferred_cost", pd.Series(np.nan, index=use.index)), errors="coerce").fillna(np.nan),
            pd.to_numeric(use.get("mean_turnover", pd.Series(np.nan, index=use.index)), errors="coerce").fillna(np.nan),
        ]
    )
    fig.add_trace(
        go.Bar(
            name=f"Net, {cost} bps",
            x=use["net_return"],
            y=use["plot_label"],
            orientation="h",
            marker_color=_bar_colors(use["net_return"]),
            customdata=custom,
            hovertemplate="%{y}<br>Net return: %{x:.2%}<br>t-stat: %{customdata[0]:.2f}<br>Turnover: %{customdata[1]:.2%}<extra></extra>",
        )
    )
    if "preferred_alpha_annualized" in use.columns:
        alpha = pd.to_numeric(use["preferred_alpha_annualized"], errors="coerce")
        if alpha.notna().any():
            fig.add_trace(
                go.Scatter(
                    name="Factor alpha",
                    x=alpha,
                    y=use["plot_label"],
                    mode="markers",
                    marker=dict(color="#455a64", size=8, symbol="diamond"),
                    hovertemplate="%{y}<br>Alpha: %{x:.2%}<extra></extra>",
                )
            )
    fig.update_layout(
        title="Net Returns and Factor Alphas by Feature Set",
        xaxis_title="Annualized return",
        yaxis_title="",
        height=max(430, 52 * len(use) + 130),
        margin=dict(l=230, r=30, t=55, b=45),
    )
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Ablation Economics</h2>{_fig_html(fig, include_js, "ptpg-feature-ablation-economics")}</section>'


def _feature_increment_card(paths, include_js: bool) -> str:
    incremental = _read_table(paths, "feature_ablation_incremental_summary")
    required = {"model", "feature_group", "return_type", "incremental_annualized_return", "incremental_tstat_hac"}
    if incremental.empty or not required.issubset(incremental.columns):
        return _empty_card("Patent Increment", "No paired patent-over-controls contribution table found.")
    use = incremental[incremental["return_type"].eq("net")].copy()
    if "cost_bps_one_way" in use.columns:
        costs = pd.to_numeric(use["cost_bps_one_way"], errors="coerce").dropna()
        if not costs.empty:
            cost = 10 if 10 in set(costs.astype(int)) else int(costs.min())
            use = use[pd.to_numeric(use["cost_bps_one_way"], errors="coerce").eq(cost)]
        else:
            cost = 0
    else:
        cost = 0
    if use.empty:
        return _empty_card("Patent Increment", "Paired contribution rows had no plottable net returns.")
    order = {"wrds_patent": 1, "semantic_patent": 2, "full": 3}
    use["order"] = use["feature_group"].map(order).fillna(99).astype(int)
    model_labels = use["model"].map({"lightgbm": "LightGBM", "elastic_net": "Elastic Net"}).fillna(use["model"].astype(str).str.replace("_", " ", regex=False).str.title())
    use["plot_label"] = model_labels + " / " + use["feature_group"].map(lambda x: FEATURE_GROUP_LABELS.get(str(x), str(x).replace("_", " ").title()))
    use = use.sort_values(["model", "order"])
    custom = np.column_stack(
        [
            pd.to_numeric(use.get("incremental_tstat_hac", pd.Series(np.nan, index=use.index)), errors="coerce").fillna(np.nan),
            pd.to_numeric(use.get("group_annualized_return", pd.Series(np.nan, index=use.index)), errors="coerce").fillna(np.nan),
            pd.to_numeric(use.get("control_annualized_return", pd.Series(np.nan, index=use.index)), errors="coerce").fillna(np.nan),
        ]
    )
    values = pd.to_numeric(use["incremental_annualized_return"], errors="coerce")
    fig = go.Figure(
        go.Bar(
            x=values,
            y=use["plot_label"],
            orientation="h",
            marker_color=_bar_colors(values),
            customdata=custom,
            hovertemplate="%{y}<br>Increment: %{x:.2%}<br>t-stat: %{customdata[0]:.2f}<br>Feature return: %{customdata[1]:.2%}<br>Controls return: %{customdata[2]:.2%}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Paired Patent-Feature Increment Over Controls ({cost} bps)",
        xaxis_title="Annualized net return difference",
        yaxis_title="",
        height=max(430, 52 * len(use) + 120),
        margin=dict(l=245, r=30, t=55, b=45),
    )
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Patent Increment</h2>{_fig_html(fig, include_js, "ptpg-feature-increment")}</section>'


def _portfolio_sleeves_card(paths, include_js: bool) -> str:
    summary = _read_table(paths, "portfolio_sleeve_summary")
    costs = _read_table(paths, "portfolio_sleeve_costs")
    if summary.empty and costs.empty:
        return _empty_card("Portfolio Sleeves", "No portfolio sleeve diagnostics found.")
    fig = go.Figure()
    if not summary.empty and {"sleeve", "sleeve_type", "mean_return"}.issubset(summary.columns):
        use = summary.copy()
        annualized = pd.to_numeric(use.get("annualized_return", np.nan), errors="coerce")
        use["plot_return"] = np.where(use["sleeve_type"].eq("monthly") & annualized.notna(), annualized, pd.to_numeric(use["mean_return"], errors="coerce"))
        use["plot_label"] = use["sleeve"].map(_sleeve_label)
        use = use.sort_values("plot_return")
        fig.add_trace(go.Bar(x=use["plot_return"], y=use["plot_label"], orientation="h", marker_color=_bar_colors(use["plot_return"]), name="Gross"))
    if not costs.empty and {"sleeve", "cost_bps_one_way", "net_mean_return"}.issubset(costs.columns):
        ten = costs[costs["cost_bps_one_way"].eq(10)].copy()
        if not ten.empty:
            annualized = pd.to_numeric(ten.get("net_annualized_return", np.nan), errors="coerce")
            ten["plot_return"] = np.where(annualized.notna(), annualized, pd.to_numeric(ten["net_mean_return"], errors="coerce"))
            ten["plot_label"] = ten["sleeve"].map(_sleeve_label)
            fig.add_trace(go.Scatter(x=ten["plot_return"], y=ten["plot_label"], mode="markers", marker=dict(color="#455a64", size=8), name="Net, 10 bps"))
    if not fig.data:
        return _empty_card("Portfolio Sleeves", "Portfolio sleeve tables exist, but no plottable rows were available.")
    fig.update_layout(title="Broad, Patent-Intensive, and Event Sleeves", xaxis_title="Return", yaxis_title="", height=520, margin=dict(l=205, r=30, t=55, b=45))
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Portfolio Sleeves</h2>{_fig_html(fig, include_js, "ptpg-portfolio-sleeves")}</section>'


def _queue_timing_card(paths, include_js: bool) -> str:
    queue = _read_table(paths, "queue_event_sorts")
    first = _read_table(paths, "queue_first_stage")
    if queue.empty and first.empty:
        return _empty_card("Queue Timing", "No queue-timing diagnostics found.")
    fig = go.Figure()
    if not queue.empty and {"partition_var", "horizon", "mean_high_low"}.issubset(queue.columns):
        use = queue[queue["horizon"].astype(str).isin(["ret_20d", "ret_60d"])].copy()
        if not use.empty:
            use["label"] = use["partition_var"].map(lambda x: SIGNAL_LABELS.get(str(x), str(x).replace("_", " "))) + " / " + use["horizon"].astype(str).str.replace("ret_", "", regex=False)
            use = use.sort_values("mean_high_low")
            fig.add_trace(go.Bar(x=use["mean_high_low"], y=use["label"], orientation="h", marker_color=_bar_colors(use["mean_high_low"]), name="Event sort"))
    if not first.empty and {"coef", "tstat"}.issubset(first.columns):
        note = first.iloc[0]
        fig.add_annotation(
            text=f"First-stage coef {float(note.coef):.2f}, t={float(note.tstat):.1f}",
            xref="paper",
            yref="paper",
            x=0.02,
            y=1.12,
            showarrow=False,
            align="left",
            font=dict(size=11, color="#455a64"),
        )
    if not fig.data:
        return _empty_card("Queue Timing", "Queue first-stage table exists, but event-sort rows are unavailable.")
    fig.update_layout(title="Queue-Timing Event Sorts", xaxis_title="High-minus-low return", yaxis_title="", height=430, margin=dict(l=175, r=30, t=75, b=45))
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Queue Timing</h2>{_fig_html(fig, include_js, "ptpg-queue-timing")}</section>'


def _pretrend_card(paths, include_js: bool) -> str:
    pretrend = _read_table(paths, "event_pretrend_summary")
    if pretrend.empty or not {"horizon", "window", "mean_return"}.issubset(pretrend.columns):
        return _empty_card("Event Pre-Trends", "No event pre-trend placebo summary found.")
    use = pretrend[pretrend["window"].isin(["pre", "post", "post_minus_pre"])].copy()
    if use.empty:
        return _empty_card("Event Pre-Trends", "No pre/post event rows available.")
    labels = {"pre": "Pre-event", "post": "Post-event", "post_minus_pre": "Post minus pre"}
    colors = {"pre": "#7f8c8d", "post": "#2f6f5e", "post_minus_pre": "#b35c44"}
    horizon_order = {"5d": 1, "20d": 2, "60d": 3}
    fig = go.Figure()
    for window in ["pre", "post", "post_minus_pre"]:
        g = use[use["window"] == window].copy()
        g["horizon_order"] = g["horizon"].map(lambda x: horizon_order.get(str(x), 99))
        g = g.sort_values(["horizon_order", "horizon"])
        if g.empty:
            continue
        fig.add_trace(go.Bar(x=g["horizon"], y=g["mean_return"], name=labels[window], marker_color=colors[window]))
    fig.update_layout(title="Patent Grant Event Pre-Trend Placebo", xaxis_title="Event window", yaxis_title="Mean return", barmode="group", height=430, margin=dict(l=65, r=30, t=55, b=55))
    fig.update_xaxes(categoryorder="array", categoryarray=["5d", "20d", "60d"])
    fig.add_hline(y=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Event Pre-Trends</h2>{_fig_html(fig, include_js, "ptpg-event-pretrends")}</section>'


def _event_placebo_card(paths, include_js: bool) -> str:
    timing = _read_table(paths, "event_timing_placebo_summary")
    if timing.empty or not {"horizon", "window", "mean_return"}.issubset(timing.columns):
        return _empty_card("Fake Grant Dates", "No fake grant-date placebo summary found.")
    use = timing[timing["window"].isin(["actual", "lag_180d", "lag_365d"])].copy()
    if use.empty:
        return _empty_card("Fake Grant Dates", "No actual or fake-date event rows available.")
    labels = {"actual": "Actual grant", "lag_180d": "Fake -180d", "lag_365d": "Fake -365d"}
    colors = {"actual": "#2f6f5e", "lag_180d": "#7f8c8d", "lag_365d": "#b35c44"}
    horizon_order = {"5d": 1, "20d": 2, "60d": 3}
    fig = go.Figure()
    for window in ["actual", "lag_180d", "lag_365d"]:
        g = use[use["window"] == window].copy()
        g["horizon_order"] = g["horizon"].map(lambda x: horizon_order.get(str(x), 99))
        g = g.sort_values(["horizon_order", "horizon"])
        if g.empty:
            continue
        fig.add_trace(go.Bar(x=g["horizon"], y=g["mean_return"], name=labels[window], marker_color=colors[window]))
    fig.update_layout(title="Fake Grant-Date Event Placebos", xaxis_title="Event window", yaxis_title="Mean post-event return", barmode="group", height=430, margin=dict(l=65, r=30, t=55, b=55))
    fig.update_xaxes(categoryorder="array", categoryarray=["5d", "20d", "60d"])
    fig.add_hline(y=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Fake Grant Dates</h2>{_fig_html(fig, include_js, "ptpg-fake-grant-dates")}</section>'


def _within_firm_event_card(paths, include_js: bool) -> str:
    within = _read_table(paths, "event_within_firm_summary")
    if within.empty or not {"signal", "horizon", "mean_slope"}.issubset(within.columns):
        return _empty_card("Within-Firm Events", "No within-firm event validation summary found.")
    use = within[within["horizon"].astype(str).isin(["20d", "60d"])].copy()
    if use.empty:
        return _empty_card("Within-Firm Events", "Within-firm event rows were too sparse for the selected horizons.")
    use["label"] = use["signal"].map(lambda x: SIGNAL_LABELS.get(str(x), str(x).replace("_", " "))) + " / " + use["horizon"].astype(str)
    use = use.sort_values("mean_slope")
    fig = go.Figure(go.Bar(x=use["mean_slope"], y=use["label"], orientation="h", marker_color=_bar_colors(use["mean_slope"])))
    if "tstat_hac" in use.columns:
        for row in use.itertuples(index=False):
            if pd.notna(row.tstat_hac):
                fig.add_annotation(x=row.mean_slope, y=row.label, text=f"t={row.tstat_hac:.2f}", showarrow=False, xshift=28 if row.mean_slope >= 0 else -28, font=dict(size=10, color="#455a64"))
    fig.update_layout(title="Within-Firm Patent Grant Event Slopes", xaxis_title="Return per within-firm signal SD", yaxis_title="", height=500, margin=dict(l=190, r=30, t=55, b=45))
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Within-Firm Events</h2>{_fig_html(fig, include_js, "ptpg-within-firm-events")}</section>'


def _read_panel_columns(panel_path: Path, columns: list[str]) -> pd.DataFrame:
    try:
        return pd.read_parquet(panel_path, columns=columns)
    except Exception:
        panel = pd.read_parquet(panel_path)
        keep = [c for c in columns if c in panel.columns]
        return panel[keep].copy()


def _sector_summary(panel: pd.DataFrame, signal: str) -> pd.DataFrame:
    needed = {"sic2", "month", "excess_next_ret", signal}
    if panel.empty or not needed.issubset(panel.columns):
        return pd.DataFrame()
    use = panel.dropna(subset=["sic2", "month", "excess_next_ret", signal]).copy()
    if use.empty:
        return pd.DataFrame()
    use[signal] = pd.to_numeric(use[signal], errors="coerce")
    use["excess_next_ret"] = pd.to_numeric(use["excess_next_ret"], errors="coerce")
    use = use.dropna(subset=["excess_next_ret", signal])
    rows: list[dict[str, Any]] = []
    for (sic2, month), group in use.groupby(["sic2", "month"], observed=True):
        if len(group) < 30 or group[signal].nunique() < 5:
            continue
        try:
            ranked = group.copy()
            ranked["bucket"] = pd.qcut(ranked[signal].rank(method="first"), 5, labels=False) + 1
        except ValueError:
            continue
        means = ranked.groupby("bucket", observed=True)["excess_next_ret"].mean()
        rows.append({"sic2": str(int(sic2)), "month": month, "high_low": means.get(5, np.nan) - means.get(1, np.nan), "n": len(group)})
    summary = pd.DataFrame(rows)
    if summary.empty:
        return pd.DataFrame()
    out = summary.groupby("sic2", as_index=False).agg(
        mean_annualized=("high_low", lambda x: float(pd.to_numeric(x, errors="coerce").mean() * 12)),
        months=("month", "nunique"),
        mean_n=("n", "mean"),
    )
    out = out[out["months"] >= 24].copy()
    if out.empty:
        return out
    selected = out["mean_annualized"].abs().sort_values().tail(18).index
    return out.loc[selected].sort_values("mean_annualized")


def _sector_card(paths, include_js: bool) -> str:
    panel_path = _panel_file(paths)
    if not panel_path.exists():
        return _empty_card("Industry View", "No monthly panel found for industry summaries.")
    signal_cols = ["novelty_self", "novelty_market", "crowding_local", "obsolescence_hazard", "embedding_grant_value", "innovation_signal"]
    cols = ["month", "siccd", "excess_next_ret", *signal_cols]
    panel = _read_panel_columns(panel_path, cols)
    if panel.empty or not {"siccd", "excess_next_ret"}.issubset(panel.columns):
        return _empty_card("Industry View", "No SIC and return columns are available.")
    panel["sic2"] = pd.to_numeric(panel["siccd"], errors="coerce").floordiv(100).astype("Int64")
    traces = []
    labels = []
    for signal in signal_cols:
        if signal not in panel.columns:
            continue
        out = _sector_summary(panel, signal)
        if out.empty:
            continue
        labels.append(SIGNAL_LABELS.get(signal, signal.replace("_", " ").title()))
        traces.append(
            go.Bar(
                x=out["mean_annualized"],
                y="SIC " + out["sic2"],
                orientation="h",
                visible=len(traces) == 0,
                marker_color=_bar_colors(out["mean_annualized"]),
                customdata=np.column_stack([out["months"], out["mean_n"].round(0)]),
                hovertemplate="%{y}<br>Annualized H-L: %{x:.2%}<br>Months: %{customdata[0]}<br>Avg firms/month: %{customdata[1]:.0f}<extra></extra>",
                name=labels[-1],
            )
        )
    if not traces:
        return _empty_card("Industry View", "Industry groups were too sparse for available patent signals.")
    fig = go.Figure(traces)
    buttons = []
    for i, label in enumerate(labels):
        visible = [j == i for j in range(len(labels))]
        buttons.append(dict(label=label, method="update", args=[{"visible": visible}, {"title": f"Sector View by SIC2: {label}"}]))
    fig.update_layout(
        title=f"Sector View by SIC2: {labels[0]}",
        xaxis_title="Annualized H-L return",
        yaxis_title="",
        height=500,
        margin=dict(l=100, r=30, t=95, b=45),
        updatemenus=[dict(buttons=buttons, direction="down", x=1, xanchor="right", y=1.22, yanchor="top")],
    )
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Industry View</h2>{_fig_html(fig, include_js, "ptpg-industry-view")}</section>'


def _subperiod_slider_card(paths, include_js: bool) -> str:
    sub = _read_table(paths, "subperiod_signal_summary")
    required = {"label", "subperiod", "mean_annualized", "tstat_hac", "n_months"}
    if sub.empty or not required.issubset(sub.columns):
        return _empty_card("Subperiod Slider", "No subperiod summary table found.")
    use = sub.copy()
    use["mean_annualized"] = pd.to_numeric(use["mean_annualized"], errors="coerce")
    use["tstat_hac"] = pd.to_numeric(use["tstat_hac"], errors="coerce")
    use["n_months"] = pd.to_numeric(use["n_months"], errors="coerce")
    labels = use.groupby("label")["mean_annualized"].mean().sort_values().index.tolist()
    periods = sorted(use["subperiod"].dropna().astype(str).unique().tolist())
    if not labels or not periods:
        return _empty_card("Subperiod Slider", "Subperiod diagnostics were empty after cleaning.")

    def make_bar(period: str) -> go.Bar:
        g = use[use["subperiod"].astype(str) == period].set_index("label").reindex(labels)
        values = g["mean_annualized"].fillna(0)
        custom = np.column_stack([g["tstat_hac"].fillna(np.nan), g["n_months"].fillna(0)])
        return go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=_bar_colors(values),
            customdata=custom,
            hovertemplate="%{y}<br>Annualized H-L: %{x:.2%}<br>t-stat: %{customdata[0]:.2f}<br>Months: %{customdata[1]:.0f}<extra></extra>",
        )

    fig = go.Figure(data=[make_bar(periods[0])], frames=[go.Frame(data=[make_bar(period)], name=period) for period in periods])
    steps = [
        dict(method="animate", label=period, args=[[period], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}])
        for period in periods
    ]
    fig.update_layout(
        title=f"Subperiod Signal Spreads: {periods[0]}",
        xaxis_title="Annualized H-L return",
        yaxis_title="",
        height=430,
        margin=dict(l=170, r=30, t=55, b=95),
        sliders=[dict(active=0, currentvalue={"prefix": "Subperiod: "}, pad={"t": 38}, steps=steps)],
    )
    fig.add_vline(x=0, line_width=1, line_color="#222")
    return f'<section class="card"><h2>Subperiod Slider</h2>{_fig_html(fig, include_js, "ptpg-subperiod-slider")}</section>'


def _subperiod_table(paths) -> str:
    sub = _read_table(paths, "subperiod_signal_summary")
    if sub.empty:
        return _empty_card("Subperiod Table", "No subperiod summary table found.")
    use = sub.sort_values(["signal", "subperiod"]).copy()
    use["mean_annualized"] = use["mean_annualized"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "")
    use["tstat_hac"] = use["tstat_hac"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
    rows = "\n".join(
        f"<tr><td>{escape(str(r.label))}</td><td>{escape(str(r.subperiod))}</td><td>{r.mean_annualized}</td><td>{r.tstat_hac}</td><td>{int(r.n_months)}</td></tr>"
        for r in use.itertuples(index=False)
    )
    return f"""
    <section class="card">
      <h2>Subperiod Table</h2>
      <div class="table-wrap">
        <table><thead><tr><th>Signal</th><th>Subperiod</th><th>Annualized H-L</th><th>t-stat</th><th>Months</th></tr></thead><tbody>{rows}</tbody></table>
      </div>
    </section>
    """


def run_build_dashboard(root: str | None = None) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "build-dashboard")
    cards = [
        _rank_ic_card(paths, include_js=True),
        _bootstrap_placebo_card(paths, include_js=False),
        _robustness_card(paths, include_js=False),
        _walk_forward_card(paths, include_js=False),
        _holding_period_card(paths, include_js=False),
        _risk_diagnostics_card(paths, include_js=False),
        _implementation_strategy_card(paths, include_js=False),
        _strategy_stability_card(paths, include_js=False),
        _cost_drag_card(paths, include_js=False),
        _capacity_adv_card(paths, include_js=False),
        _factor_exposure_card(paths, include_js=False),
        _pricing_error_card(paths, include_js=False),
        _channel_diagnostics_card(paths, include_js=False),
        _macro_interactions_card(paths, include_js=False),
        _model_selection_card(paths, include_js=False),
        _beta_neutral_card(paths, include_js=False),
        _industry_neutral_card(paths, include_js=False),
        _strategy_selection_card(paths, include_js=False),
        _feature_ablation_card(paths, include_js=False),
        _feature_ablation_economics_card(paths, include_js=False),
        _feature_increment_card(paths, include_js=False),
        _portfolio_sleeves_card(paths, include_js=False),
        _queue_timing_card(paths, include_js=False),
        _pretrend_card(paths, include_js=False),
        _event_placebo_card(paths, include_js=False),
        _within_firm_event_card(paths, include_js=False),
        _sector_card(paths, include_js=False),
        _subperiod_slider_card(paths, include_js=False),
        _subperiod_table(paths),
    ]
    cards_html = "\n".join(card.strip() for card in cards)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Patent-to-Price Gap Dashboard</title>
  <style>
    :root {{ color-scheme: light; --ink:#1f2933; --muted:#667085; --line:#d7dde5; --panel:#ffffff; --bg:#f6f8fb; }}
    html, body {{ overflow-x:hidden; }}
    body {{ margin:0; font-family: Arial, Helvetica, sans-serif; color:var(--ink); background:var(--bg); }}
    header {{ padding:28px 34px 12px; border-bottom:1px solid var(--line); background:#fff; }}
    h1 {{ margin:0 0 8px; font-size:30px; font-weight:700; letter-spacing:0; }}
    h2 {{ margin:0 0 14px; font-size:18px; font-weight:700; }}
    p {{ max-width:min(980px, 100%); line-height:1.45; overflow-wrap:break-word; }}
    .muted {{ color:var(--muted); }}
    main {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap:18px; padding:22px 28px 36px; }}
    .card {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:16px; min-width:0; overflow-x:hidden; box-shadow:0 1px 2px rgba(16,24,40,.04); }}
    .card > div {{ max-width:100%; }}
    .plotly-graph-div, .js-plotly-plot, .plot-container, .svg-container {{ max-width:100% !important; }}
    .table-wrap {{ overflow-x:auto; max-height:480px; }}
    table {{ border-collapse:collapse; width:100%; font-size:13px; }}
    th,td {{ border-bottom:1px solid var(--line); padding:8px 10px; text-align:left; white-space:nowrap; }}
    th {{ background:#f2f5f9; position:sticky; top:0; }}
    @media (max-width: 700px) {{ main {{ grid-template-columns:1fr; padding:14px; }} header {{ padding:22px 18px 10px; }} .card {{ padding:12px; overflow-x:auto; }} .plotly-graph-div, .js-plotly-plot, .plot-container, .svg-container {{ min-width:640px; max-width:none !important; }} h1 {{ font-size:24px; }} }}
  </style>
</head>
<body>
  <header>
    <h1>Patent-to-Price Gap Dashboard</h1>
    <p class="muted">Interactive diagnostics from the patent-to-price gap research pipeline: signals, implementation portfolios, robustness, capacity, and model evidence.</p>
  </header>
  <main>
    {cards_html}
  </main>
</body>
</html>
"""
    out = paths.root / "docs" / "dashboard.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    manifest.update({"status": "ok", "dashboard": str(out), "cards": len(cards), "bytes": int(out.stat().st_size)})
    write_json(paths.manifests / "dashboard_manifest.json", manifest)
    return manifest
