from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .beta_neutral import _load_betas
from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


FACTOR_COLS = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
FILTER_LABELS = {
    "all": "All stocks",
    "nonmicrocap": "Exclude microcaps",
    "large_liquid": "Large liquid",
    "high_adv": "High ADV",
    "patent_active": "Patent active",
    "high_rd": "High R&D",
    "high_analyst_dispersion": "High analyst dispersion",
    "low_analyst_coverage": "Low analyst coverage",
    "high_intangible_gap": "High patent-accounting gap",
}


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _nw_mean(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    y = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if y.empty:
        return {"mean": None, "tstat": None, "n": 0}
    if len(y) < 3 or np.isclose(float(y.std(ddof=1)), 0.0):
        return {"mean": float(y.mean()), "tstat": None, "n": int(len(y))}
    fit = sm.OLS(y.to_numpy(), np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(y) - 1)})
    return {"mean": float(fit.params[0]), "tstat": float(fit.tvalues[0]), "n": int(len(y))}


def _perf(values: pd.Series) -> dict[str, float | None]:
    r = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if r.empty:
        return {"annualized": None, "volatility": None, "sharpe": None, "max_drawdown": None, "hit_rate": None}
    annualized = float(r.mean() * 12)
    vol = float(r.std(ddof=1) * np.sqrt(12)) if len(r) > 1 else None
    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    return {
        "annualized": annualized,
        "volatility": vol,
        "sharpe": float(annualized / vol) if vol and vol > 0 else None,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else None,
        "hit_rate": float((r > 0).mean()),
    }


def _load_predictions(paths) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    candidates = [
        ("feature_ablation", paths.outputs / "predictions" / "feature_ablation_predictions.parquet"),
        ("walk_forward", paths.outputs / "predictions" / "walk_forward_predictions.parquet"),
    ]
    for source, path in candidates:
        if not path.exists():
            continue
        pred = pd.read_parquet(path)
        required = {"gvkey", "permno", "month", "prediction", "excess_next_ret"}
        if pred.empty or not required.issubset(pred.columns):
            continue
        pred = pred.copy()
        pred["source"] = source
        pred["month"] = pd.to_datetime(pred["month"], errors="coerce")
        pred["gvkey"] = pred["gvkey"].astype(str)
        pred["permno"] = pred["permno"].astype(str)
        pred["prediction"] = pd.to_numeric(pred["prediction"], errors="coerce")
        pred["excess_next_ret"] = pd.to_numeric(pred["excess_next_ret"], errors="coerce")
        if {"model", "feature_group"}.issubset(pred.columns):
            pred["model"] = pred["model"].astype(str)
            pred["feature_group"] = pred["feature_group"].astype(str)
        elif "model" in pred.columns:
            pred["model"] = pred["model"].astype(str)
            pred["feature_group"] = "walk_forward"
        else:
            continue
        frames.append(pred[["source", "gvkey", "permno", "month", "excess_next_ret", "model", "feature_group", "prediction"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _load_panel_context(paths, beta_window: int, beta_min_periods: int) -> pd.DataFrame:
    path = _panel_file(paths)
    if not path.exists():
        return pd.DataFrame()
    cols = [
        "gvkey",
        "permno",
        "month",
        "me",
        "price",
        "mthvol",
        "patent_stock_count",
        "rd_to_assets",
        "analyst_dispersion",
        "analyst_coverage",
        "intangible_gap_proxy",
        *FACTOR_COLS,
    ]
    panel = pd.read_parquet(path)
    panel = panel[[col for col in cols if col in panel.columns]].copy()
    if panel.empty or not {"gvkey", "permno", "month"}.issubset(panel.columns):
        return pd.DataFrame()
    panel = panel.copy()
    panel["month"] = pd.to_datetime(panel["month"], errors="coerce")
    panel["gvkey"] = panel["gvkey"].astype(str)
    panel["permno"] = panel["permno"].astype(str)
    for col in [c for c in cols if c in panel.columns and c not in {"gvkey", "permno", "month"}]:
        panel[col] = pd.to_numeric(panel[col], errors="coerce")
    if {"price", "mthvol"}.issubset(panel.columns):
        panel["dollar_volume"] = panel["price"].abs() * panel["mthvol"]
    factors = panel[["month", *[col for col in FACTOR_COLS if col in panel.columns]]].drop_duplicates("month").sort_values("month")
    for col in [col for col in FACTOR_COLS if col in factors.columns]:
        factors[f"next_{col}"] = factors[col].shift(-1)
    panel = panel.merge(factors[["month", *[f"next_{col}" for col in FACTOR_COLS if f"next_{col}" in factors.columns]]], on="month", how="left")
    betas = _load_betas(paths, beta_window=beta_window, beta_min_periods=beta_min_periods)
    if not betas.empty:
        betas = betas[["permno", "month", "formation_beta"]].copy()
        betas["permno"] = pd.to_numeric(betas["permno"], errors="coerce").astype("Int64").astype(str)
        betas["month"] = pd.to_datetime(betas["month"], errors="coerce")
        panel = panel.merge(betas, on=["permno", "month"], how="left")
    return panel


def _monthly_rank_filter(data: pd.DataFrame, column: str, min_pct: float | None = None, max_pct: float | None = None) -> pd.Series:
    values = pd.to_numeric(data[column], errors="coerce")
    ranks = values.groupby(data["month"]).rank(method="first", pct=True)
    mask = pd.Series(True, index=data.index)
    if min_pct is not None:
        mask &= ranks >= min_pct
    if max_pct is not None:
        mask &= ranks <= max_pct
    return mask.fillna(False)


def _build_filter_masks(data: pd.DataFrame) -> dict[str, pd.Series]:
    masks: dict[str, pd.Series] = {"all": pd.Series(True, index=data.index)}
    if "me" in data.columns:
        masks["nonmicrocap"] = _monthly_rank_filter(data, "me", min_pct=0.20)
    if {"price", "dollar_volume"}.issubset(data.columns):
        masks["large_liquid"] = (pd.to_numeric(data["price"], errors="coerce").abs() >= 5).fillna(False) & _monthly_rank_filter(data, "dollar_volume", min_pct=0.50)
        masks["high_adv"] = _monthly_rank_filter(data, "dollar_volume", min_pct=2 / 3)
    if "patent_stock_count" in data.columns:
        masks["patent_active"] = (pd.to_numeric(data["patent_stock_count"], errors="coerce").fillna(0) > 0)
    if "rd_to_assets" in data.columns:
        masks["high_rd"] = _monthly_rank_filter(data, "rd_to_assets", min_pct=0.50)
    if "analyst_dispersion" in data.columns:
        masks["high_analyst_dispersion"] = _monthly_rank_filter(data, "analyst_dispersion", min_pct=0.50)
    if "analyst_coverage" in data.columns:
        masks["low_analyst_coverage"] = _monthly_rank_filter(data, "analyst_coverage", max_pct=0.50)
    if "intangible_gap_proxy" in data.columns:
        masks["high_intangible_gap"] = _monthly_rank_filter(data, "intangible_gap_proxy", min_pct=0.50)
    return masks


def _weight_turnover(current: dict[str, float], previous: dict[str, float] | None) -> float:
    if previous is None:
        return float(sum(abs(w) for w in current.values()))
    keys = set(current) | set(previous)
    return float(sum(abs(current.get(key, 0.0) - previous.get(key, 0.0)) for key in keys))


def _trade_participation(current: dict[str, float], previous: dict[str, float] | None, adv: dict[str, float], aum: float) -> float | None:
    previous = previous or {}
    parts: list[float] = []
    for key in set(current) | set(previous):
        delta = abs(current.get(key, 0.0) - previous.get(key, 0.0))
        adv_value = adv.get(key)
        if delta <= 0 or adv_value is None or not np.isfinite(adv_value) or adv_value <= 0:
            continue
        parts.append(float(delta * aum / adv_value))
    if not parts:
        return None
    return float(np.nanquantile(parts, 0.95))


def _strategy_key(source: str, model: str, feature_group: str, filter_name: str, quantiles: int, rebalance_months: int) -> str:
    return f"{source}:{model}:{feature_group}:{filter_name}:q{quantiles}:r{rebalance_months}"


def _strategy_label(model: str, feature_group: str, filter_name: str, quantiles: int, rebalance_months: int) -> str:
    model_label = {"lightgbm": "LightGBM", "elastic_net": "Elastic Net"}.get(str(model), str(model).replace("_", " ").title())
    group_label = str(feature_group).replace("_", " ")
    filter_label = FILTER_LABELS.get(filter_name, filter_name.replace("_", " "))
    cadence = "monthly" if int(rebalance_months) == 1 else f"{int(rebalance_months)}m rebalance"
    return f"{model_label} / {group_label} / {filter_label} / Q{quantiles} / {cadence}"


def _weighted_leg_return(frame: pd.DataFrame, weights: dict[str, float], column: str) -> float:
    if frame.empty or not weights:
        return 0.0
    values = pd.to_numeric(frame.groupby("permno", sort=False)[column].mean(), errors="coerce")
    total = 0.0
    for permno, weight in weights.items():
        value = values.get(permno)
        if pd.notna(value):
            total += float(weight) * float(value)
    return float(total)


def _weighted_beta_spread(month_data: pd.DataFrame, weights: dict[str, float]) -> float | None:
    if "formation_beta" not in month_data.columns or not weights:
        return None
    betas = pd.to_numeric(month_data.groupby("permno", sort=False)["formation_beta"].mean(), errors="coerce")
    spread = 0.0
    observed = 0
    for permno, weight in weights.items():
        beta = betas.get(permno)
        if pd.notna(beta):
            spread += float(weight) * float(beta)
            observed += 1
    return float(spread) if observed else None


def _candidate_returns(
    data: pd.DataFrame,
    min_month_obs: int,
    quantiles_grid: list[int],
    rebalance_grid: list[int],
    cost_bps: float,
    aum_millions: float,
) -> pd.DataFrame:
    if data.empty:
        return pd.DataFrame()
    masks = _build_filter_masks(data)
    rows: list[dict[str, Any]] = []
    one_way_cost = float(cost_bps) / 10_000.0
    aum = float(aum_millions) * 1_000_000.0
    grouped = data.dropna(subset=["prediction", "excess_next_ret"]).sort_values(["source", "model", "feature_group", "month"])
    for (source, model, feature_group), base_group in grouped.groupby(["source", "model", "feature_group"], sort=True):
        for filter_name, mask in masks.items():
            candidate = base_group[mask.reindex(base_group.index).fillna(False)].copy()
            if candidate.empty:
                continue
            for quantiles in quantiles_grid:
                for rebalance_months in rebalance_grid:
                    previous_weights: dict[str, float] | None = None
                    current_weights: dict[str, float] | None = None
                    months_since_rebalance = int(rebalance_months)
                    key = _strategy_key(str(source), str(model), str(feature_group), filter_name, int(quantiles), int(rebalance_months))
                    label = _strategy_label(str(model), str(feature_group), filter_name, int(quantiles), int(rebalance_months))
                    for month, month_data in candidate.groupby("month", sort=True):
                        month_data = month_data.dropna(subset=["prediction", "excess_next_ret"]).copy()
                        if len(month_data) < int(min_month_obs):
                            continue
                        do_rebalance = current_weights is None or months_since_rebalance >= int(rebalance_months)
                        if do_rebalance and month_data["prediction"].nunique(dropna=True) < int(quantiles):
                            continue
                        adv = {}
                        if "dollar_volume" in month_data.columns:
                            dv = pd.to_numeric(month_data.set_index("permno")["dollar_volume"], errors="coerce") / 21.0
                            adv = {str(k): float(v) for k, v in dv.dropna().items() if np.isfinite(v) and v > 0}
                        long_leg = pd.DataFrame()
                        short_leg = pd.DataFrame()
                        if do_rebalance:
                            try:
                                ranked = month_data.copy()
                                ranked["bucket"] = pd.qcut(ranked["prediction"].rank(method="first"), int(quantiles), labels=False) + 1
                            except ValueError:
                                continue
                            long_leg = ranked[ranked["bucket"].eq(int(quantiles))]
                            short_leg = ranked[ranked["bucket"].eq(1)]
                            if long_leg.empty or short_leg.empty:
                                continue
                            long_w = 1.0 / len(long_leg)
                            short_w = -1.0 / len(short_leg)
                            current_weights = {str(row.permno): long_w for row in long_leg.itertuples(index=False)}
                            current_weights.update({str(row.permno): short_w for row in short_leg.itertuples(index=False)})
                            turnover = _weight_turnover(current_weights, previous_weights)
                            participation = _trade_participation(current_weights, previous_weights, adv=adv, aum=aum)
                            previous_weights = current_weights.copy()
                            months_since_rebalance = 0
                        if not current_weights:
                            continue
                        long_weights = {permno: weight for permno, weight in current_weights.items() if weight > 0}
                        short_weights = {permno: weight for permno, weight in current_weights.items() if weight < 0}
                        if do_rebalance:
                            n_long = int(len(long_leg))
                            n_short = int(len(short_leg))
                        else:
                            turnover = 0.0
                            participation = None
                            present = month_data["permno"].astype(str)
                            n_long = int(present.isin(long_weights).sum())
                            n_short = int(present.isin(short_weights).sum())
                        if n_long == 0 or n_short == 0:
                            months_since_rebalance += 1
                            continue
                        raw = _weighted_leg_return(month_data, current_weights, "excess_next_ret")
                        beta_spread = _weighted_beta_spread(month_data, current_weights)
                        beta_hedged = raw
                        if beta_spread is not None and "next_mktrf" in month_data.columns:
                            next_mktrf = pd.to_numeric(month_data["next_mktrf"], errors="coerce").dropna()
                            if not next_mktrf.empty:
                                beta_hedged = float(raw - beta_spread * float(next_mktrf.iloc[0]))
                        rows.append(
                            {
                                "strategy": key,
                                "strategy_label": label,
                                "source": str(source),
                                "model": str(model),
                                "feature_group": str(feature_group),
                                "filter": filter_name,
                                "filter_label": FILTER_LABELS.get(filter_name, filter_name),
                                "quantiles": int(quantiles),
                                "rebalance_months": int(rebalance_months),
                                "month": pd.Timestamp(month),
                                "n_obs": int(len(month_data)),
                                "n_long": n_long,
                                "n_short": n_short,
                                "raw_high_low": raw,
                                "beta_spread": beta_spread,
                                "beta_hedged": beta_hedged,
                                "turnover": turnover,
                                "cost_bps_one_way": float(cost_bps),
                                "cost_drag": float(turnover * one_way_cost),
                                "net_beta_hedged": float(beta_hedged - turnover * one_way_cost),
                                "p95_participation_at_aum": participation,
                            }
                        )
                        months_since_rebalance += 1
    out = pd.DataFrame(rows)
    if not out.empty:
        out["cum_net_beta_hedged"] = out.groupby("strategy")["net_beta_hedged"].transform(lambda x: (1 + x.fillna(0)).cumprod() - 1)
    return out


def _period_label(month: pd.Timestamp, holdout_start: pd.Timestamp) -> str:
    return "holdout" if pd.Timestamp(month) >= holdout_start else "selection"


def _summaries(returns: pd.DataFrame, holdout_start: pd.Timestamp, adv_cap: float, aum_millions: float) -> pd.DataFrame:
    if returns.empty:
        return pd.DataFrame()
    data = returns.copy()
    data["period"] = data["month"].map(lambda x: _period_label(pd.Timestamp(x), holdout_start))
    frames = [data, *[g.copy() for _, g in data.groupby("period", sort=True)]]
    names = ["full", *[str(name) for name, _ in data.groupby("period", sort=True)]]
    rows: list[dict[str, Any]] = []
    for period, frame in zip(names, frames):
        for strategy, group in frame.groupby("strategy", sort=True):
            raw = _nw_mean(group["raw_high_low"])
            beta = _nw_mean(group["beta_hedged"])
            net = _nw_mean(group["net_beta_hedged"])
            net_perf = _perf(group["net_beta_hedged"])
            p95_part = pd.to_numeric(group.get("p95_participation_at_aum", pd.Series(np.nan, index=group.index)), errors="coerce")
            med_part = float(p95_part.median()) if p95_part.notna().any() else None
            capacity = float((aum_millions * 1_000_000.0) * float(adv_cap) / med_part) if med_part and med_part > 0 else None
            first = group.iloc[0]
            rows.append(
                {
                    "period": period,
                    "strategy": strategy,
                    "strategy_label": first["strategy_label"],
                    "source": first["source"],
                    "model": first["model"],
                    "feature_group": first["feature_group"],
                    "filter": first["filter"],
                    "filter_label": first["filter_label"],
                    "quantiles": int(first["quantiles"]),
                    "rebalance_months": int(first["rebalance_months"]) if "rebalance_months" in first else 1,
                    "n_months": int(len(group)),
                    "start_month": str(pd.to_datetime(group["month"]).min().date()),
                    "end_month": str(pd.to_datetime(group["month"]).max().date()),
                    "raw_annualized": None if raw["mean"] is None else float(raw["mean"] * 12),
                    "raw_tstat_hac": raw["tstat"],
                    "beta_hedged_annualized": None if beta["mean"] is None else float(beta["mean"] * 12),
                    "beta_hedged_tstat_hac": beta["tstat"],
                    "net_beta_hedged_annualized": net_perf["annualized"],
                    "net_beta_hedged_tstat_hac": net["tstat"],
                    "net_beta_hedged_sharpe": net_perf["sharpe"],
                    "net_beta_hedged_max_drawdown": net_perf["max_drawdown"],
                    "net_beta_hedged_hit_rate": net_perf["hit_rate"],
                    "mean_turnover": float(pd.to_numeric(group["turnover"], errors="coerce").mean()),
                    "mean_cost_drag_annualized": float(pd.to_numeric(group["cost_drag"], errors="coerce").mean() * 12),
                    "median_p95_participation_at_aum": med_part,
                    "median_capacity_at_adv_cap": capacity,
                    "mean_n_obs": float(pd.to_numeric(group["n_obs"], errors="coerce").mean()),
                }
            )
    out = pd.DataFrame(rows)
    return out.sort_values(["period", "net_beta_hedged_tstat_hac", "net_beta_hedged_annualized"], ascending=[True, False, False])


def _select_strategy(summary: pd.DataFrame, min_selection_months: int) -> tuple[str | None, pd.DataFrame]:
    if summary.empty:
        return None, pd.DataFrame()
    selection = summary[summary["period"].eq("selection") & (pd.to_numeric(summary["n_months"], errors="coerce") >= int(min_selection_months))].copy()
    if selection.empty:
        return None, selection
    selection["selection_score"] = pd.to_numeric(selection["net_beta_hedged_tstat_hac"], errors="coerce").fillna(-999)
    selection["selection_tiebreak"] = pd.to_numeric(selection["net_beta_hedged_annualized"], errors="coerce").fillna(-999)
    selection = selection.sort_values(["selection_score", "selection_tiebreak"], ascending=False)
    return str(selection.iloc[0]["strategy"]), selection


def _selected_table(summary: pd.DataFrame, selected_strategy: str | None) -> pd.DataFrame:
    if summary.empty or not selected_strategy:
        return pd.DataFrame()
    selected = summary[summary["strategy"].eq(selected_strategy)].copy()
    holdout = summary[summary["period"].eq("holdout")].sort_values("net_beta_hedged_annualized", ascending=False).head(10).copy()
    selected["role"] = "selected_pre_holdout"
    holdout["role"] = "holdout_leaderboard"
    return pd.concat([selected, holdout], ignore_index=True, sort=False)


def _capacity_constrained_selections(summary: pd.DataFrame, floors: list[float], min_selection_months: int) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    if summary.empty:
        return [], pd.DataFrame()
    selection = summary[summary["period"].eq("selection") & (pd.to_numeric(summary["n_months"], errors="coerce") >= int(min_selection_months))].copy()
    holdout = summary[summary["period"].eq("holdout")].copy()
    records: list[dict[str, Any]] = []
    rows: list[pd.DataFrame] = []
    for floor in floors:
        eligible = selection[pd.to_numeric(selection["median_capacity_at_adv_cap"], errors="coerce").fillna(0.0) >= float(floor)].copy()
        if eligible.empty:
            records.append({"capacity_floor": float(floor), "selected_strategy": None, "selected_holdout": None})
            continue
        eligible = eligible.sort_values(["net_beta_hedged_tstat_hac", "net_beta_hedged_annualized"], ascending=False)
        selected_row = eligible.iloc[0].copy()
        selected_strategy = str(selected_row["strategy"])
        holdout_rows = holdout[holdout["strategy"].astype(str).eq(selected_strategy)].copy()
        holdout_row = holdout_rows.iloc[0].copy() if not holdout_rows.empty else None
        selected_out = selected_row.to_frame().T
        selected_out["role"] = f"capacity_floor_{int(floor)}_selection"
        rows.append(selected_out)
        if holdout_row is not None:
            holdout_out = holdout_row.to_frame().T
            holdout_out["role"] = f"capacity_floor_{int(floor)}_holdout"
            rows.append(holdout_out)
        records.append(
            {
                "capacity_floor": float(floor),
                "selected_strategy": selected_strategy,
                "selected_selection": selected_row.to_dict(),
                "selected_holdout": holdout_row.to_dict() if holdout_row is not None else None,
            }
        )
    table = pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame()
    return records, table


def _sharp_pass(row: pd.Series | None) -> bool:
    if row is None:
        return False
    ann = pd.to_numeric(pd.Series([row.get("net_beta_hedged_annualized")]), errors="coerce").iloc[0]
    tstat = pd.to_numeric(pd.Series([row.get("net_beta_hedged_tstat_hac")]), errors="coerce").iloc[0]
    sharpe = pd.to_numeric(pd.Series([row.get("net_beta_hedged_sharpe")]), errors="coerce").iloc[0]
    capacity = pd.to_numeric(pd.Series([row.get("median_capacity_at_adv_cap")]), errors="coerce").iloc[0]
    return bool(pd.notna(ann) and pd.notna(tstat) and pd.notna(sharpe) and ann >= 0.10 and tstat >= 2.0 and sharpe >= 0.8 and (pd.isna(capacity) or capacity >= 10_000_000))


def run_strategy_selection(
    root: str | None = None,
    holdout_start: str = "2018-01-31",
    cost_bps: float = 10.0,
    quantiles: str = "5,10",
    rebalance_months: str = "1,3,6",
    min_month_obs: int = 200,
    min_selection_months: int = 24,
    beta_window: int = 36,
    beta_min_periods: int = 24,
    aum_millions: float = 100.0,
    adv_cap: float = 0.05,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "strategy-selection")
    outputs = {
        "strategy_selection_returns": paths.outputs / "tables" / "strategy_selection_returns.parquet",
        "strategy_selection_summary": paths.outputs / "tables" / "strategy_selection_summary.parquet",
        "strategy_selection_selected": paths.outputs / "tables" / "strategy_selection_selected.parquet",
    }
    preds = _load_predictions(paths)
    context = _load_panel_context(paths, beta_window=beta_window, beta_min_periods=beta_min_periods)
    qgrid = [int(x.strip()) for x in str(quantiles).split(",") if x.strip()]
    rgrid = [int(x.strip()) for x in str(rebalance_months).split(",") if x.strip()]
    if preds.empty or context.empty:
        for path in outputs.values():
            write_parquet(pd.DataFrame(), path)
        manifest.update(
            {
                "status": "missing_inputs",
                "prediction_rows": int(len(preds)),
                "context_rows": int(len(context)),
                "outputs": {name: str(path) for name, path in outputs.items()},
            }
        )
        write_json(paths.manifests / "strategy_selection_manifest.json", manifest)
        return manifest
    data = preds.merge(context, on=["gvkey", "permno", "month"], how="left")
    returns = _candidate_returns(data, min_month_obs=min_month_obs, quantiles_grid=qgrid, rebalance_grid=rgrid, cost_bps=cost_bps, aum_millions=aum_millions)
    holdout_ts = pd.Timestamp(holdout_start)
    summary = _summaries(returns, holdout_start=holdout_ts, adv_cap=adv_cap, aum_millions=aum_millions)
    selected_strategy, selection_rank = _select_strategy(summary, min_selection_months=min_selection_months)
    selected = _selected_table(summary, selected_strategy)
    capacity_floors = [1_000_000.0, 5_000_000.0, 10_000_000.0, 25_000_000.0, 100_000_000.0]
    capacity_selections, capacity_selected = _capacity_constrained_selections(summary, capacity_floors, min_selection_months=min_selection_months)
    if not capacity_selected.empty:
        selected = pd.concat([selected, capacity_selected], ignore_index=True, sort=False)
    write_parquet(returns, outputs["strategy_selection_returns"])
    write_parquet(summary, outputs["strategy_selection_summary"])
    write_parquet(selected, outputs["strategy_selection_selected"])
    holdout_row = None
    if selected_strategy and not summary.empty:
        holdout_rows = summary[summary["strategy"].eq(selected_strategy) & summary["period"].eq("holdout")]
        if not holdout_rows.empty:
            holdout_row = holdout_rows.iloc[0]
    sharp_pass = _sharp_pass(holdout_row)
    manifest.update(
        {
            "status": "ok" if not summary.empty else "no_results",
            "holdout_start": str(holdout_ts.date()),
            "cost_bps_one_way": float(cost_bps),
            "quantiles": qgrid,
            "rebalance_months": rgrid,
            "min_month_obs": int(min_month_obs),
            "min_selection_months": int(min_selection_months),
            "candidate_count": int(summary[summary["period"].eq("selection")]["strategy"].nunique()) if not summary.empty else 0,
            "return_rows": int(len(returns)),
            "summary_rows": int(len(summary)),
            "selected_strategy": selected_strategy,
            "selected_holdout": holdout_row.to_dict() if holdout_row is not None else None,
            "capacity_constrained_selections": capacity_selections,
            "sharp_empirical_pass": sharp_pass,
            "selection_leaderboard": selection_rank.head(10).to_dict(orient="records") if not selection_rank.empty else [],
            "holdout_leaderboard": summary[summary["period"].eq("holdout")].sort_values("net_beta_hedged_annualized", ascending=False).head(10).to_dict(orient="records") if not summary.empty else [],
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "strategy_selection_manifest.json", manifest)
    return manifest
