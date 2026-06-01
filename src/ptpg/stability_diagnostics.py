from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


DEFAULT_CUTPOINTS = "2017-12-31"


def _read_table(paths, name: str) -> pd.DataFrame:
    path = paths.outputs / "tables" / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _nw_mean(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    y = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if y.empty:
        return {"mean": None, "tstat": None, "n": 0}
    if len(y) < 3 or np.isclose(float(y.std(ddof=1)), 0.0):
        return {"mean": float(y.mean()), "tstat": None, "n": int(len(y))}
    fit = sm.OLS(y.to_numpy(), np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(y) - 1)})
    return {"mean": float(fit.params[0]), "tstat": float(fit.tvalues[0]), "n": int(len(y))}


def _label_model(value: str) -> str:
    return {"lightgbm": "LightGBM", "elastic_net": "Elastic Net"}.get(str(value), str(value).replace("_", " ").title())


def _label_feature(value: str) -> str:
    labels = {
        "controls_only": "controls only",
        "wrds_patent": "WRDS patent + controls",
        "semantic_patent": "semantic patent + controls",
        "full": "full feature set",
    }
    return labels.get(str(value), str(value).replace("_", " "))


def _add_stream(
    frames: list[pd.DataFrame],
    frame: pd.DataFrame,
    source: str,
    strategy: str,
    label: str,
    gross_col: str,
    annualization_factor: float = 12.0,
    net_col: str | None = None,
    turnover_col: str | None = "turnover",
    strategy_type: str = "monthly",
    extra: dict[str, Any] | None = None,
) -> None:
    if frame.empty or "month" not in frame.columns or gross_col not in frame.columns:
        return
    keep_cols = ["month", gross_col]
    if net_col and net_col in frame.columns:
        keep_cols.append(net_col)
    if turnover_col and turnover_col in frame.columns:
        keep_cols.append(turnover_col)
    use = frame[keep_cols].copy()
    use["month"] = pd.to_datetime(use["month"], errors="coerce")
    use["gross_return"] = pd.to_numeric(use[gross_col], errors="coerce")
    if net_col and net_col in use.columns:
        use["net_return"] = pd.to_numeric(use[net_col], errors="coerce")
        use["net_return_source"] = "precomputed"
    else:
        use["net_return"] = np.nan
        use["net_return_source"] = "computed_from_turnover"
    if turnover_col and turnover_col in use.columns:
        use["turnover"] = pd.to_numeric(use[turnover_col], errors="coerce")
    else:
        use["turnover"] = np.nan
    use = use.dropna(subset=["month", "gross_return"]).sort_values("month")
    if use.empty:
        return
    use = use[["month", "gross_return", "net_return", "net_return_source", "turnover"]].copy()
    use["source"] = source
    use["strategy"] = strategy
    use["strategy_label"] = label
    use["strategy_type"] = strategy_type
    use["annualization_factor"] = float(annualization_factor)
    for key, value in (extra or {}).items():
        use[key] = value
    frames.append(use)


def _collect_streams(paths, include_selected: bool = True) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    main = _read_table(paths, "portfolio_deciles")
    _add_stream(frames, main, "main_decile", "main_portfolio_decile", "Main portfolio decile", "long_short")

    walk = _read_table(paths, "walk_forward_deciles")
    if not walk.empty and {"model", "high_low"}.issubset(walk.columns):
        for model, group in walk.groupby("model"):
            _add_stream(
                frames,
                group,
                "walk_forward",
                f"walk_forward:{model}",
                f"Walk-forward {_label_model(str(model))}",
                "high_low",
                extra={"model": str(model)},
            )

    ablation = _read_table(paths, "feature_ablation_deciles")
    if not ablation.empty and {"model", "feature_group", "high_low"}.issubset(ablation.columns):
        for (model, feature_group), group in ablation.groupby(["model", "feature_group"]):
            _add_stream(
                frames,
                group,
                "feature_ablation",
                f"feature_ablation:{model}:{feature_group}",
                f"Ablation {_label_model(str(model))} / {_label_feature(str(feature_group))}",
                "high_low",
                extra={"model": str(model), "feature_group": str(feature_group)},
            )

    sleeves = _read_table(paths, "portfolio_sleeve_returns")
    if not sleeves.empty and {"sleeve", "high_low"}.issubset(sleeves.columns):
        for sleeve, group in sleeves.groupby("sleeve"):
            sleeve_type = str(group["sleeve_type"].iloc[0]) if "sleeve_type" in group.columns else "monthly"
            annualization = 12.0 if sleeve_type == "monthly" else 1.0
            _add_stream(
                frames,
                group,
                "portfolio_sleeve",
                f"portfolio_sleeve:{sleeve}",
                str(sleeve).replace("_", " ").title(),
                "high_low",
                annualization_factor=annualization,
                strategy_type=sleeve_type,
                extra={"sleeve": str(sleeve)},
            )

    holding = _read_table(paths, "holding_period_monthly")
    if not holding.empty and {"model", "horizon_months", "high_low"}.issubset(holding.columns):
        for (model, horizon), group in holding.groupby(["model", "horizon_months"]):
            horizon_int = int(horizon)
            _add_stream(
                frames,
                group,
                "holding_period",
                f"holding_period:{model}:{horizon_int}m",
                f"Holding {_label_model(str(model))} / {horizon_int}m",
                "high_low",
                annualization_factor=12.0 / max(horizon_int, 1),
                strategy_type="overlapping_horizon",
                extra={"model": str(model), "horizon_months": horizon_int},
            )

    beta = _read_table(paths, "beta_neutral_returns")
    if not beta.empty and {"source", "strategy", "strategy_label", "beta_hedged_return", "net_beta_hedged_return"}.issubset(beta.columns):
        for (source, strategy), group in beta.groupby(["source", "strategy"]):
            _add_stream(
                frames,
                group,
                "beta_neutral",
                f"beta_neutral:{source}:{strategy}",
                f"Beta-neutral {group['strategy_label'].iloc[0]}",
                "beta_hedged_return",
                net_col="net_beta_hedged_return",
                extra={"base_source": str(source)},
            )

    industry = _read_table(paths, "industry_neutral_returns")
    if not industry.empty and {"source", "strategy", "spec", "strategy_label", "high_low", "net_high_low"}.issubset(industry.columns):
        for (source, strategy, spec), group in industry.groupby(["source", "strategy", "spec"]):
            spec_label = str(group["spec_label"].iloc[0]) if "spec_label" in group.columns else str(spec)
            _add_stream(
                frames,
                group,
                "industry_neutral",
                f"industry_neutral:{source}:{strategy}:{spec}",
                f"{group['strategy_label'].iloc[0]} / {spec_label}",
                "high_low",
                net_col="net_high_low",
                extra={"base_source": str(source), "spec": str(spec)},
            )

    selected = _read_table(paths, "strategy_selection_selected")
    selection_returns = _read_table(paths, "strategy_selection_returns")
    if include_selected and not selected.empty and not selection_returns.empty and {"strategy", "strategy_label", "beta_hedged", "net_beta_hedged"}.issubset(selection_returns.columns):
        selected_use = selected.copy()
        if "role" in selected_use.columns:
            role = selected_use["role"].astype(str)
            selected_use = selected_use[role.eq("selected_pre_holdout") | role.str.startswith("capacity_floor_")].copy()
        selected_strategies = set(selected_use["strategy"].dropna().astype(str).unique().tolist())
        if selected_strategies:
            use = selection_returns[selection_returns["strategy"].astype(str).isin(selected_strategies)].copy()
            for strategy, group in use.groupby("strategy"):
                label = str(group["strategy_label"].iloc[0]) if "strategy_label" in group.columns else str(strategy)
                _add_stream(
                    frames,
                    group,
                    "strategy_selection",
                    f"strategy_selection:{strategy}",
                    f"Selected {label}",
                    "beta_hedged",
                    net_col="net_beta_hedged",
                    extra={"selection_strategy": str(strategy)},
                )

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True, sort=False)
    out["month"] = pd.to_datetime(out["month"], errors="coerce")
    return out.dropna(subset=["month", "gross_return"]).sort_values(["source", "strategy", "month"]).reset_index(drop=True)


def _parse_cutpoints(cutpoints: str | None) -> list[pd.Timestamp]:
    if not cutpoints:
        return []
    out: list[pd.Timestamp] = []
    for item in str(cutpoints).split(","):
        item = item.strip()
        if not item:
            continue
        ts = pd.Timestamp(item)
        out.append(ts)
    return sorted(set(out))


def _period_labels(months: pd.Series, cutpoints: list[pd.Timestamp]) -> dict[int, str]:
    valid = pd.to_datetime(months, errors="coerce").dropna()
    if valid.empty:
        return {}
    start = valid.min()
    end = valid.max()
    bounds = [start, *cutpoints, end]
    labels: dict[int, str] = {}
    prior = start
    for idx in range(len(cutpoints) + 1):
        finish = cutpoints[idx] if idx < len(cutpoints) else end
        lo = prior
        hi = min(finish, end)
        if idx > 0:
            lo = (cutpoints[idx - 1] + pd.offsets.MonthEnd(1)).normalize()
        if lo.year == hi.year:
            label = str(lo.year)
        else:
            label = f"{lo.year}-{hi.year}"
        labels[idx] = label
    return labels


def _assign_periods(streams: pd.DataFrame, cutpoints: list[pd.Timestamp]) -> pd.DataFrame:
    if streams.empty:
        return streams
    data = streams.copy()
    data["period_order"] = 0
    for cutpoint in cutpoints:
        data.loc[data["month"] > cutpoint, "period_order"] += 1
    labels = _period_labels(data["month"], cutpoints)
    data["period"] = data["period_order"].map(labels).fillna(data["period_order"].astype(str))
    return data


def _risk_stats(group: pd.DataFrame, col: str) -> dict[str, Any]:
    r = pd.to_numeric(group[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    annualization = float(pd.to_numeric(group["annualization_factor"], errors="coerce").dropna().iloc[0]) if "annualization_factor" in group and group["annualization_factor"].notna().any() else 12.0
    if r.empty:
        return {"mean": None, "annualized": None, "tstat_hac": None, "volatility": None, "sharpe": None, "max_drawdown": None, "hit_rate": None, "n_periods": 0}
    nw = _nw_mean(r, maxlags=max(3, min(6, len(r) - 1)))
    vol = float(r.std(ddof=1) * np.sqrt(annualization)) if len(r) > 1 else None
    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    annualized = float(r.mean() * annualization)
    return {
        "mean": float(r.mean()),
        "annualized": annualized,
        "tstat_hac": nw["tstat"],
        "volatility": vol,
        "sharpe": float(annualized / vol) if vol and vol > 0 else None,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else None,
        "hit_rate": float((r > 0).mean()),
        "n_periods": int(len(r)),
    }


def _summarize_periods(streams: pd.DataFrame, cutpoints: list[pd.Timestamp], cost_bps: float, min_periods: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if streams.empty:
        return pd.DataFrame(), pd.DataFrame()
    data = streams.copy()
    computed = data["net_return"].isna() & data["turnover"].notna()
    data.loc[computed, "net_return"] = data.loc[computed, "gross_return"] - pd.to_numeric(data.loc[computed, "turnover"], errors="coerce") * (2.0 * float(cost_bps) / 10_000.0)
    data.loc[computed, "net_return_source"] = "computed_from_turnover"
    data["has_net_return"] = pd.to_numeric(data["net_return"], errors="coerce").notna()
    split_data = _assign_periods(data, cutpoints)
    full = data.copy()
    full["period"] = "full"
    full["period_order"] = -1
    stacked = pd.concat([full, split_data], ignore_index=True, sort=False)

    rows: list[dict[str, Any]] = []
    group_cols = ["source", "strategy", "strategy_label", "strategy_type", "period", "period_order"]
    for keys, group in stacked.groupby(group_cols, sort=True, dropna=False):
        source, strategy, label, strategy_type, period, period_order = keys
        gross = _risk_stats(group, "gross_return")
        net = _risk_stats(group, "net_return")
        row: dict[str, Any] = {
            "source": str(source),
            "strategy": str(strategy),
            "strategy_label": str(label),
            "strategy_type": str(strategy_type),
            "period": str(period),
            "period_order": int(period_order),
            "period_start": str(pd.to_datetime(group["month"]).min().date()),
            "period_end": str(pd.to_datetime(group["month"]).max().date()),
            "annualization_factor": float(pd.to_numeric(group["annualization_factor"], errors="coerce").dropna().iloc[0]) if group["annualization_factor"].notna().any() else 12.0,
            "mean_turnover": float(pd.to_numeric(group["turnover"], errors="coerce").mean()) if group["turnover"].notna().any() else None,
            "net_return_observed_share": float(pd.to_numeric(group["net_return"], errors="coerce").notna().mean()),
            "cost_bps_for_computed_net": float(cost_bps),
        }
        for prefix, stats in [("gross", gross), ("net", net)]:
            for key, value in stats.items():
                row[f"{prefix}_{key}"] = value
        for optional in ["model", "feature_group", "sleeve", "horizon_months", "spec", "base_source"]:
            if optional in group.columns and group[optional].notna().any():
                row[optional] = str(group[optional].dropna().iloc[0])
        row["passes_min_periods"] = bool(int(net["n_periods"] or 0) >= int(min_periods))
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values(["source", "strategy", "period_order"])
    stability = _stability_summary(summary, min_periods=min_periods)
    return summary, stability


def _stability_summary(summary: pd.DataFrame, min_periods: int) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    full = summary[summary["period"].eq("full")].set_index("strategy")
    split = summary[~summary["period"].eq("full")].copy()
    for strategy, group in split.groupby("strategy", sort=True):
        valid = group[pd.to_numeric(group["net_n_periods"], errors="coerce") >= int(min_periods)].copy()
        full_row = full.loc[strategy] if strategy in full.index else None
        if valid.empty or full_row is None:
            continue
        valid = valid.sort_values("period_order")
        net_values = pd.to_numeric(valid["net_annualized"], errors="coerce").dropna()
        if net_values.empty:
            continue
        first = float(net_values.iloc[0])
        last = float(net_values.iloc[-1])
        full_net = float(full_row["net_annualized"]) if pd.notna(full_row["net_annualized"]) else np.nan
        full_t = float(full_row["net_tstat_hac"]) if pd.notna(full_row["net_tstat_hac"]) else np.nan
        signs = np.sign(net_values.to_numpy())
        rows.append(
            {
                "source": str(full_row["source"]),
                "strategy": str(strategy),
                "strategy_label": str(full_row["strategy_label"]),
                "strategy_type": str(full_row["strategy_type"]),
                "full_net_annualized": full_net,
                "full_net_tstat_hac": full_t,
                "first_split_net_annualized": first,
                "last_split_net_annualized": last,
                "worst_split_net_annualized": float(net_values.min()),
                "best_split_net_annualized": float(net_values.max()),
                "split_range_net_annualized": float(net_values.max() - net_values.min()),
                "positive_split_count": int((net_values > 0).sum()),
                "valid_split_count": int(len(net_values)),
                "min_split_n_periods": int(pd.to_numeric(valid["net_n_periods"], errors="coerce").min()),
                "min_split_tstat_hac": float(pd.to_numeric(valid["net_tstat_hac"], errors="coerce").min(skipna=True)) if valid["net_tstat_hac"].notna().any() else np.nan,
                "sign_consistent": bool(np.all(signs >= 0) or np.all(signs <= 0)),
                "all_splits_positive": bool((net_values > 0).all()),
                "late_deterioration": bool(last < first),
                "stable_positive": bool(np.isfinite(full_net) and full_net > 0 and (net_values > 0).all() and len(net_values) >= 2),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["stable_positive", "full_net_annualized", "worst_split_net_annualized"], ascending=[False, False, False])


def run_strategy_stability_diagnostics(
    root: str | None = None,
    cutpoints: str = DEFAULT_CUTPOINTS,
    min_periods: int = 12,
    cost_bps: float = 10.0,
    include_selected: bool = True,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "strategy-stability-diagnostics")
    streams = _collect_streams(paths, include_selected=include_selected)
    cuts = _parse_cutpoints(cutpoints)
    summary, stability = _summarize_periods(streams, cutpoints=cuts, cost_bps=cost_bps, min_periods=min_periods)

    outputs = {
        "strategy_subperiod_returns": paths.outputs / "tables" / "strategy_subperiod_returns.parquet",
        "strategy_subperiod_summary": paths.outputs / "tables" / "strategy_subperiod_summary.parquet",
        "strategy_stability_summary": paths.outputs / "tables" / "strategy_stability_summary.parquet",
    }
    split_returns = _assign_periods(streams, cuts) if not streams.empty else pd.DataFrame()
    if not split_returns.empty:
        computed = split_returns["net_return"].isna() & split_returns["turnover"].notna()
        split_returns.loc[computed, "net_return"] = split_returns.loc[computed, "gross_return"] - pd.to_numeric(split_returns.loc[computed, "turnover"], errors="coerce") * (2.0 * float(cost_bps) / 10_000.0)
    write_parquet(split_returns, outputs["strategy_subperiod_returns"])
    write_parquet(summary, outputs["strategy_subperiod_summary"])
    write_parquet(stability, outputs["strategy_stability_summary"])

    top_stable = stability[stability["stable_positive"].eq(True)].head(12) if not stability.empty and "stable_positive" in stability else pd.DataFrame()
    top_full = stability.sort_values("full_net_annualized", ascending=False).head(12) if not stability.empty else pd.DataFrame()
    manifest.update(
        {
            "status": "ok" if not stability.empty else "no_results",
            "cutpoints": [str(c.date()) for c in cuts],
            "min_periods": int(min_periods),
            "cost_bps_for_computed_net": float(cost_bps),
            "include_selected": bool(include_selected),
            "stream_rows": int(len(streams)),
            "subperiod_return_rows": int(len(split_returns)),
            "summary_rows": int(len(summary)),
            "stability_rows": int(len(stability)),
            "stable_positive_count": int(stability["stable_positive"].sum()) if not stability.empty and "stable_positive" in stability else 0,
            "top_stable_positive": top_stable.to_dict(orient="records") if not top_stable.empty else [],
            "top_full_net": top_full.to_dict(orient="records") if not top_full.empty else [],
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "strategy_stability_manifest.json", manifest)
    return manifest
