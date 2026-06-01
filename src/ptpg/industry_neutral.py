from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


SPEC_LABELS = {
    "raw": "Raw",
    "industry_score_neutral": "Industry-score neutral",
    "within_industry": "Within-industry",
}

FEATURE_GROUP_LABELS = {
    "controls_only": "Controls only",
    "wrds_patent": "WRDS patent + controls",
    "semantic_patent": "Semantic patent + controls",
    "full": "Full feature set",
}


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _model_label(value: str) -> str:
    return {"lightgbm": "LightGBM", "elastic_net": "Elastic Net"}.get(str(value), str(value).replace("_", " ").title())


def _feature_group_label(value: str) -> str:
    return FEATURE_GROUP_LABELS.get(str(value), str(value).replace("_", " ").title())


def _nw_mean(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    y = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if y.empty:
        return {"mean": None, "tstat": None, "n": 0}
    if len(y) < 3 or np.isclose(float(y.std(ddof=1)), 0.0):
        return {"mean": float(y.mean()), "tstat": None, "n": int(len(y))}
    fit = sm.OLS(y.to_numpy(), np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(y) - 1)})
    return {"mean": float(fit.params[0]), "tstat": float(fit.tvalues[0]), "n": int(len(y))}


def _load_panel_context(paths) -> pd.DataFrame:
    path = _panel_file(paths)
    if not path.exists():
        return pd.DataFrame()
    cols = ["gvkey", "permno", "month", "siccd"]
    try:
        panel = pd.read_parquet(path, columns=cols)
    except Exception:
        panel = pd.read_parquet(path)
        panel = panel[[c for c in cols if c in panel.columns]].copy()
    required = {"gvkey", "permno", "month", "siccd"}
    if panel.empty or not required.issubset(panel.columns):
        return pd.DataFrame()
    panel["gvkey"] = panel["gvkey"].astype(str)
    panel["permno"] = panel["permno"].astype(str)
    panel["month"] = pd.to_datetime(panel["month"], errors="coerce")
    panel["siccd"] = pd.to_numeric(panel["siccd"], errors="coerce")
    panel["sic2"] = np.floor(panel["siccd"] / 100).astype("float")
    panel.loc[~np.isfinite(panel["sic2"]), "sic2"] = np.nan
    return panel.dropna(subset=["gvkey", "permno", "month", "sic2"]).drop_duplicates(["gvkey", "permno", "month"])


def _normalize_predictions(path, source: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    pred = pd.read_parquet(path)
    if pred.empty:
        return pd.DataFrame()
    pred_col = "prediction"
    if pred_col not in pred.columns:
        for candidate in ["pred", "patent_set_pred", "score"]:
            if candidate in pred.columns:
                pred_col = candidate
                break
    required = {"gvkey", "permno", "month", pred_col, "excess_next_ret"}
    if not required.issubset(pred.columns):
        return pd.DataFrame()
    out = pred[["gvkey", "permno", "month", "excess_next_ret", pred_col, *[c for c in ["model", "feature_group"] if c in pred.columns]]].copy()
    out = out.rename(columns={pred_col: "prediction", "excess_next_ret": "actual"})
    out["source"] = source
    out["gvkey"] = out["gvkey"].astype(str)
    out["permno"] = out["permno"].astype(str)
    out["month"] = pd.to_datetime(out["month"], errors="coerce")
    out["prediction"] = pd.to_numeric(out["prediction"], errors="coerce")
    out["actual"] = pd.to_numeric(out["actual"], errors="coerce")
    if source == "feature_ablation" and {"model", "feature_group"}.issubset(out.columns):
        out["model"] = out["model"].astype(str)
        out["feature_group"] = out["feature_group"].astype(str)
        out["strategy"] = out["model"] + ":" + out["feature_group"]
        out["strategy_label"] = out["model"].map(_model_label) + " / " + out["feature_group"].map(_feature_group_label)
    elif "model" in out.columns:
        out["model"] = out["model"].astype(str)
        out["feature_group"] = source
        out["strategy"] = out["model"]
        out["strategy_label"] = out["model"].map(_model_label)
    else:
        out["model"] = source
        out["feature_group"] = source
        out["strategy"] = source
        out["strategy_label"] = source.replace("_", " ").title()
    keep = ["source", "strategy", "strategy_label", "model", "feature_group", "gvkey", "permno", "month", "prediction", "actual"]
    return out[keep].dropna(subset=["gvkey", "permno", "month", "prediction", "actual"])


def _prediction_sources(paths) -> pd.DataFrame:
    frames = [
        _normalize_predictions(paths.outputs / "predictions" / "walk_forward_predictions.parquet", "walk_forward"),
        _normalize_predictions(paths.outputs / "predictions" / "feature_ablation_predictions.parquet", "feature_ablation"),
        _normalize_predictions(paths.outputs / "predictions" / "patent_set_predictions.parquet", "patent_set"),
    ]
    frames = [frame for frame in frames if not frame.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _weight_turnover(current: dict[str, float], previous: dict[str, float] | None) -> float:
    if previous is None:
        return float(sum(abs(weight) for weight in current.values()))
    keys = set(current) | set(previous)
    return float(sum(abs(current.get(key, 0.0) - previous.get(key, 0.0)) for key in keys))


def _sort_weights(group: pd.DataFrame, score_col: str, quantiles: int, min_month_obs: int) -> tuple[dict[str, float], dict[str, int]] | None:
    work = group.dropna(subset=[score_col, "actual"]).copy()
    if len(work) < int(min_month_obs) or work[score_col].nunique(dropna=True) < int(quantiles):
        return None
    try:
        work["bucket"] = pd.qcut(work[score_col].rank(method="first"), int(quantiles), labels=False) + 1
    except ValueError:
        return None
    long = work[work["bucket"].eq(int(quantiles))]
    short = work[work["bucket"].eq(1)]
    if long.empty or short.empty:
        return None
    weights = {str(row.permno): 1.0 / len(long) for row in long.itertuples(index=False)}
    weights.update({str(row.permno): -1.0 / len(short) for row in short.itertuples(index=False)})
    return weights, {"n_obs": int(len(work)), "n_long": int(len(long)), "n_short": int(len(short)), "n_industries": int(work["sic2"].nunique())}


def _within_industry_weights(group: pd.DataFrame, quantiles: int, min_month_obs: int, min_industry_obs: int) -> tuple[dict[str, float], dict[str, int]] | None:
    work = group.dropna(subset=["prediction", "actual", "sic2"]).copy()
    if len(work) < int(min_month_obs):
        return None
    industry_parts: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for _, industry in work.groupby("sic2"):
        if len(industry) < int(min_industry_obs) or industry["prediction"].nunique(dropna=True) < int(quantiles):
            continue
        try:
            ranked = industry.copy()
            ranked["bucket"] = pd.qcut(ranked["prediction"].rank(method="first"), int(quantiles), labels=False) + 1
        except ValueError:
            continue
        long = ranked[ranked["bucket"].eq(int(quantiles))]
        short = ranked[ranked["bucket"].eq(1)]
        if not long.empty and not short.empty:
            industry_parts.append((long, short))
    if not industry_parts:
        return None
    weights: dict[str, float] = {}
    n_industries = len(industry_parts)
    for long, short in industry_parts:
        long_w = 1.0 / n_industries / len(long)
        short_w = -1.0 / n_industries / len(short)
        for row in long.itertuples(index=False):
            weights[str(row.permno)] = weights.get(str(row.permno), 0.0) + long_w
        for row in short.itertuples(index=False):
            weights[str(row.permno)] = weights.get(str(row.permno), 0.0) + short_w
    return weights, {
        "n_obs": int(len(work)),
        "n_long": int(sum(len(part[0]) for part in industry_parts)),
        "n_short": int(sum(len(part[1]) for part in industry_parts)),
        "n_industries": int(n_industries),
    }


def _weighted_return(group: pd.DataFrame, weights: dict[str, float]) -> float:
    returns = pd.to_numeric(group.groupby("permno", sort=False)["actual"].mean(), errors="coerce")
    total = 0.0
    observed = 0
    for permno, weight in weights.items():
        value = returns.get(permno)
        if pd.notna(value):
            total += float(weight) * float(value)
            observed += 1
    return float(total) if observed else np.nan


def _portfolio_returns(data: pd.DataFrame, quantiles: int, min_month_obs: int, min_industry_obs: int, cost_bps: float) -> pd.DataFrame:
    if data.empty:
        return pd.DataFrame()
    data = data.copy()
    data["industry_neutral_score"] = data["prediction"] - data.groupby(["month", "sic2"])["prediction"].transform("mean")
    rows: list[dict[str, Any]] = []
    one_way_cost = float(cost_bps) / 10_000
    specs = ["raw", "industry_score_neutral", "within_industry"]
    for (source, strategy), strategy_rows in data.groupby(["source", "strategy"], sort=True):
        label = str(strategy_rows["strategy_label"].iloc[0])
        model = str(strategy_rows["model"].iloc[0])
        feature_group = str(strategy_rows["feature_group"].iloc[0])
        previous: dict[str, dict[str, float] | None] = {spec: None for spec in specs}
        for month, month_data in strategy_rows.sort_values("month").groupby("month", sort=True):
            for spec in specs:
                if spec == "within_industry":
                    result = _within_industry_weights(month_data, quantiles=quantiles, min_month_obs=min_month_obs, min_industry_obs=min_industry_obs)
                else:
                    score_col = "industry_neutral_score" if spec == "industry_score_neutral" else "prediction"
                    result = _sort_weights(month_data, score_col=score_col, quantiles=quantiles, min_month_obs=min_month_obs)
                if result is None:
                    continue
                weights, meta = result
                gross = _weighted_return(month_data, weights)
                if not np.isfinite(gross):
                    continue
                turnover = _weight_turnover(weights, previous[spec])
                previous[spec] = weights
                rows.append(
                    {
                        "source": str(source),
                        "strategy": str(strategy),
                        "strategy_label": label,
                        "model": model,
                        "feature_group": feature_group,
                        "spec": spec,
                        "spec_label": SPEC_LABELS.get(spec, spec),
                        "month": pd.Timestamp(month),
                        "high_low": float(gross),
                        "turnover": float(turnover),
                        "cost_bps_one_way": float(cost_bps),
                        "cost_drag": float(turnover * one_way_cost),
                        "net_high_low": float(gross - turnover * one_way_cost),
                        **meta,
                    }
                )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["cum_net_high_low"] = out.groupby(["source", "strategy", "spec"])["net_high_low"].transform(lambda x: (1 + x.fillna(0)).cumprod() - 1)
    return out


def _summary(returns: pd.DataFrame) -> pd.DataFrame:
    if returns.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (source, strategy, spec), group in returns.groupby(["source", "strategy", "spec"], sort=True):
        gross = _nw_mean(group["high_low"])
        net = _nw_mean(group["net_high_low"])
        rows.append(
            {
                "source": str(source),
                "strategy": str(strategy),
                "strategy_label": str(group["strategy_label"].iloc[0]),
                "model": str(group["model"].iloc[0]),
                "feature_group": str(group["feature_group"].iloc[0]),
                "spec": str(spec),
                "spec_label": SPEC_LABELS.get(str(spec), str(spec)),
                "n_months": int(len(group)),
                "start_month": str(pd.to_datetime(group["month"]).min().date()),
                "end_month": str(pd.to_datetime(group["month"]).max().date()),
                "gross_annualized": None if gross["mean"] is None else float(gross["mean"] * 12),
                "gross_tstat_hac": gross["tstat"],
                "net_annualized": None if net["mean"] is None else float(net["mean"] * 12),
                "net_tstat_hac": net["tstat"],
                "mean_turnover": float(pd.to_numeric(group["turnover"], errors="coerce").mean()),
                "mean_cost_drag_annualized": float(pd.to_numeric(group["cost_drag"], errors="coerce").mean() * 12),
                "mean_n_obs": float(pd.to_numeric(group["n_obs"], errors="coerce").mean()),
                "mean_n_industries": float(pd.to_numeric(group["n_industries"], errors="coerce").mean()),
            }
        )
    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    raw = summary[summary["spec"].eq("raw")][["source", "strategy", "net_annualized", "net_tstat_hac"]].rename(
        columns={"net_annualized": "raw_net_annualized", "net_tstat_hac": "raw_net_tstat_hac"}
    )
    summary = summary.merge(raw, on=["source", "strategy"], how="left")
    summary["delta_net_annualized_vs_raw"] = pd.to_numeric(summary["net_annualized"], errors="coerce") - pd.to_numeric(summary["raw_net_annualized"], errors="coerce")
    denom = pd.to_numeric(summary["raw_net_annualized"], errors="coerce")
    summary["net_retention_ratio_vs_raw"] = np.where(denom.abs() > 1e-8, pd.to_numeric(summary["net_annualized"], errors="coerce") / denom, np.nan)
    spec_order = {"raw": 0, "industry_score_neutral": 1, "within_industry": 2}
    summary["spec_order"] = summary["spec"].map(spec_order).fillna(99).astype(int)
    return summary.sort_values(["source", "strategy", "spec_order"]).drop(columns=["spec_order"])


def run_industry_neutral_diagnostics(
    root: str | None = None,
    quantiles: int = 10,
    min_month_obs: int = 200,
    min_industry_obs: int = 30,
    cost_bps: float = 10.0,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "industry-neutral-diagnostics")
    outputs = {
        "industry_neutral_returns": paths.outputs / "tables" / "industry_neutral_returns.parquet",
        "industry_neutral_summary": paths.outputs / "tables" / "industry_neutral_summary.parquet",
    }
    predictions = _prediction_sources(paths)
    context = _load_panel_context(paths)
    if predictions.empty or context.empty:
        write_parquet(pd.DataFrame(), outputs["industry_neutral_returns"])
        write_parquet(pd.DataFrame(), outputs["industry_neutral_summary"])
        manifest.update(
            {
                "status": "missing_inputs",
                "prediction_rows": int(len(predictions)),
                "context_rows": int(len(context)),
                "outputs": {name: str(path) for name, path in outputs.items()},
            }
        )
        write_json(paths.manifests / "industry_neutral_manifest.json", manifest)
        return manifest

    data = predictions.merge(context, on=["gvkey", "permno", "month"], how="inner")
    returns = _portfolio_returns(data, quantiles=quantiles, min_month_obs=min_month_obs, min_industry_obs=min_industry_obs, cost_bps=cost_bps)
    summary = _summary(returns)
    write_parquet(returns, outputs["industry_neutral_returns"])
    write_parquet(summary, outputs["industry_neutral_summary"])
    top = summary[summary["spec"].ne("raw")].sort_values("net_annualized", ascending=False).head(12) if not summary.empty else pd.DataFrame()
    manifest.update(
        {
            "status": "ok" if not summary.empty else "no_results",
            "quantiles": int(quantiles),
            "min_month_obs": int(min_month_obs),
            "min_industry_obs": int(min_industry_obs),
            "cost_bps_one_way": float(cost_bps),
            "prediction_rows": int(len(predictions)),
            "context_rows": int(len(context)),
            "merged_rows": int(len(data)),
            "return_rows": int(len(returns)),
            "summary_rows": int(len(summary)),
            "top_industry_neutral": top.to_dict(orient="records") if not top.empty else [],
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "industry_neutral_manifest.json", manifest)
    return manifest
