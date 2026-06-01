from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


FACTOR_COLS = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
FACTOR_SPECS = {
    "capm": ["mktrf"],
    "ff3": ["mktrf", "smb", "hml"],
    "ff5": ["mktrf", "smb", "hml", "rmw", "cma"],
    "ff5_mom": ["mktrf", "smb", "hml", "rmw", "cma", "umd"],
}
FEATURE_LABELS = {
    "controls_only": "Controls only",
    "wrds_patent": "WRDS patent + controls",
    "semantic_patent": "Semantic patent + controls",
    "full": "Full feature set",
}
MODEL_LABELS = {"lightgbm": "LightGBM", "elastic_net": "Elastic Net"}
RETURN_LABELS = {
    "top_net_excess": "Long-only top decile",
    "top_net_minus_benchmark": "Top decile minus EW universe",
    "net_high_low": "Top-minus-bottom",
}


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _model_label(value: str) -> str:
    return MODEL_LABELS.get(str(value), str(value).replace("_", " ").title())


def _feature_label(value: str) -> str:
    return FEATURE_LABELS.get(str(value), str(value).replace("_", " ").title())


def _strategy_label(model: str, feature_group: str, quantiles: int) -> str:
    return f"{_model_label(model)} / {_feature_label(feature_group)} / Q{int(quantiles)}"


def _nw_mean(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    y = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if y.empty:
        return {"mean": None, "tstat": None, "n": 0}
    if len(y) < 3 or np.isclose(float(y.std(ddof=1)), 0.0):
        return {"mean": float(y.mean()), "tstat": None, "n": int(len(y))}
    fit = sm.OLS(y.to_numpy(), np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(y) - 1)})
    return {"mean": float(fit.params[0]), "tstat": float(fit.tvalues[0]), "n": int(len(y))}


def _perf(values: pd.Series) -> dict[str, float | int | None]:
    r = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    nw = _nw_mean(r)
    if r.empty:
        return {
            "mean": None,
            "annualized": None,
            "tstat_hac": None,
            "volatility": None,
            "sharpe": None,
            "max_drawdown": None,
            "hit_rate": None,
            "n_months": 0,
        }
    annualized = float(r.mean() * 12)
    vol = float(r.std(ddof=1) * np.sqrt(12)) if len(r) > 1 else None
    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    return {
        "mean": float(r.mean()),
        "annualized": annualized,
        "tstat_hac": nw["tstat"],
        "volatility": vol,
        "sharpe": float(annualized / vol) if vol and vol > 0 else None,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else None,
        "hit_rate": float((r > 0).mean()),
        "n_months": int(len(r)),
    }


def _load_predictions(paths) -> pd.DataFrame:
    path = paths.outputs / "predictions" / "feature_ablation_predictions.parquet"
    if not path.exists():
        return pd.DataFrame()
    pred = pd.read_parquet(path)
    required = {"gvkey", "permno", "month", "model", "feature_group", "prediction", "excess_next_ret"}
    if pred.empty or not required.issubset(pred.columns):
        return pd.DataFrame()
    pred = pred[list(required)].copy()
    pred["month"] = pd.to_datetime(pred["month"], errors="coerce")
    pred["gvkey"] = pred["gvkey"].astype(str)
    pred["permno"] = pred["permno"].astype(str)
    pred["model"] = pred["model"].astype(str)
    pred["feature_group"] = pred["feature_group"].astype(str)
    pred["prediction"] = pd.to_numeric(pred["prediction"], errors="coerce")
    pred["excess_next_ret"] = pd.to_numeric(pred["excess_next_ret"], errors="coerce")
    pred = pred.dropna(subset=["month", "prediction", "excess_next_ret"])
    return pred.sort_values(["model", "feature_group", "month", "permno"]).reset_index(drop=True)


def _load_next_factors(paths) -> pd.DataFrame:
    path = _panel_file(paths)
    if not path.exists():
        return pd.DataFrame()
    panel = pd.read_parquet(path)
    if panel.empty or "month" not in panel.columns:
        return pd.DataFrame()
    panel = panel.copy()
    keep = [c for c in ["month", *FACTOR_COLS] if c in panel.columns]
    panel = panel[keep].copy()
    panel["month"] = pd.to_datetime(panel["month"], errors="coerce")
    factor_cols = [c for c in FACTOR_COLS if c in panel.columns]
    if not factor_cols:
        return pd.DataFrame()
    factors = panel[["month", *factor_cols]].drop_duplicates("month").sort_values("month")
    for col in factor_cols:
        factors[f"next_{col}"] = pd.to_numeric(factors[col], errors="coerce").shift(-1)
    return factors[["month", *[f"next_{c}" for c in factor_cols]]].rename(columns={f"next_{c}": c for c in factor_cols})


def _turnover(current: set[str], previous: set[str] | None) -> float:
    if previous is None:
        return 1.0
    return float(1 - len(current & previous) / max(len(current), 1))


def _portfolio_returns(pred: pd.DataFrame, quantiles: list[int], min_month_obs: int, cost_bps: float) -> pd.DataFrame:
    if pred.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    previous_top: dict[tuple[str, str, int], set[str]] = {}
    previous_bottom: dict[tuple[str, str, int], set[str]] = {}
    one_way_cost = float(cost_bps) / 10_000.0
    grouped = pred.groupby(["model", "feature_group", "month"], sort=True)
    for (model, feature_group, month), group in grouped:
        group = group.dropna(subset=["prediction", "excess_next_ret"]).copy()
        if len(group) < int(min_month_obs):
            continue
        for q in quantiles:
            q = int(q)
            if group["prediction"].nunique(dropna=True) < q:
                continue
            try:
                group["portfolio_bin"] = pd.qcut(group["prediction"].rank(method="first"), q, labels=False) + 1
            except ValueError:
                continue
            top = group[group["portfolio_bin"].eq(q)].copy()
            bottom = group[group["portfolio_bin"].eq(1)].copy()
            if top.empty or bottom.empty:
                continue
            key = (str(model), str(feature_group), q)
            top_names = set(top["permno"].astype(str))
            bottom_names = set(bottom["permno"].astype(str))
            top_turnover = _turnover(top_names, previous_top.get(key))
            bottom_turnover = _turnover(bottom_names, previous_bottom.get(key))
            previous_top[key] = top_names
            previous_bottom[key] = bottom_names
            top_excess = float(top["excess_next_ret"].mean())
            bottom_excess = float(bottom["excess_next_ret"].mean())
            benchmark_excess = float(group["excess_next_ret"].mean())
            high_low = top_excess - bottom_excess
            top_cost_drag = float(top_turnover * one_way_cost)
            long_short_cost_drag = float((top_turnover + bottom_turnover) * one_way_cost)
            rows.append(
                {
                    "model": str(model),
                    "feature_group": str(feature_group),
                    "quantiles": q,
                    "strategy": f"{model}:{feature_group}:q{q}",
                    "strategy_label": _strategy_label(str(model), str(feature_group), q),
                    "month": pd.Timestamp(month),
                    "n_obs": int(len(group)),
                    "n_top": int(len(top)),
                    "n_bottom": int(len(bottom)),
                    "top_excess": top_excess,
                    "bottom_excess": bottom_excess,
                    "benchmark_excess": benchmark_excess,
                    "top_minus_benchmark": top_excess - benchmark_excess,
                    "high_low": high_low,
                    "top_turnover": top_turnover,
                    "bottom_turnover": bottom_turnover,
                    "long_short_turnover": float((top_turnover + bottom_turnover) / 2),
                    "cost_bps_one_way": float(cost_bps),
                    "top_cost_drag": top_cost_drag,
                    "long_short_cost_drag": long_short_cost_drag,
                    "top_net_excess": top_excess - top_cost_drag,
                    "top_net_minus_benchmark": top_excess - top_cost_drag - benchmark_excess,
                    "net_high_low": high_low - long_short_cost_drag,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["model", "feature_group", "quantiles", "month"]).reset_index(drop=True)
        for col in ["top_net_excess", "top_net_minus_benchmark", "net_high_low"]:
            out[f"cum_{col}"] = out.groupby("strategy")[col].transform(lambda x: (1 + x.fillna(0)).cumprod() - 1)
    return out


def _summarize(returns: pd.DataFrame) -> pd.DataFrame:
    if returns.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    return_cols = [
        "top_excess",
        "benchmark_excess",
        "top_minus_benchmark",
        "top_net_excess",
        "top_net_minus_benchmark",
        "high_low",
        "net_high_low",
    ]
    for strategy, group in returns.groupby("strategy", sort=True):
        first = group.iloc[0]
        row: dict[str, Any] = {
            "model": first["model"],
            "feature_group": first["feature_group"],
            "quantiles": int(first["quantiles"]),
            "strategy": strategy,
            "strategy_label": first["strategy_label"],
            "n_months": int(len(group)),
            "start_month": str(pd.to_datetime(group["month"]).min().date()),
            "end_month": str(pd.to_datetime(group["month"]).max().date()),
            "mean_n_obs": float(pd.to_numeric(group["n_obs"], errors="coerce").mean()),
            "mean_n_top": float(pd.to_numeric(group["n_top"], errors="coerce").mean()),
            "mean_top_turnover": float(pd.to_numeric(group["top_turnover"], errors="coerce").mean()),
            "mean_long_short_turnover": float(pd.to_numeric(group["long_short_turnover"], errors="coerce").mean()),
            "mean_top_cost_drag_annualized": float(pd.to_numeric(group["top_cost_drag"], errors="coerce").mean() * 12),
            "mean_long_short_cost_drag_annualized": float(pd.to_numeric(group["long_short_cost_drag"], errors="coerce").mean() * 12),
            "cost_bps_one_way": float(first["cost_bps_one_way"]),
        }
        for col in return_cols:
            stats = _perf(group[col])
            prefix = col
            row[f"{prefix}_annualized"] = stats["annualized"]
            row[f"{prefix}_tstat_hac"] = stats["tstat_hac"]
            row[f"{prefix}_sharpe"] = stats["sharpe"]
            row[f"{prefix}_max_drawdown"] = stats["max_drawdown"]
            row[f"{prefix}_hit_rate"] = stats["hit_rate"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["quantiles", "top_net_minus_benchmark_annualized"], ascending=[True, False]).reset_index(drop=True)


def _factor_alphas(returns: pd.DataFrame, factors: pd.DataFrame, min_months: int = 24) -> pd.DataFrame:
    if returns.empty or factors.empty:
        return pd.DataFrame()
    data = returns.merge(factors, on="month", how="left")
    rows: list[dict[str, Any]] = []
    return_cols = ["top_net_excess", "top_net_minus_benchmark", "net_high_low"]
    for strategy, group in data.groupby("strategy", sort=True):
        for ret_col in return_cols:
            for spec, cols in FACTOR_SPECS.items():
                available = [c for c in cols if c in group.columns]
                if len(available) != len(cols):
                    continue
                use = group[["month", "model", "feature_group", "quantiles", "strategy_label", ret_col, *available]].copy()
                use[ret_col] = pd.to_numeric(use[ret_col], errors="coerce")
                for col in available:
                    use[col] = pd.to_numeric(use[col], errors="coerce")
                use = use.dropna(subset=[ret_col, *available])
                if len(use) < int(min_months):
                    continue
                y = use[ret_col].astype(float)
                x = sm.add_constant(use[available].astype(float), has_constant="add")
                fit = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": min(6, len(use) - 1)})
                rows.append(
                    {
                        "model": str(use["model"].iloc[0]),
                        "feature_group": str(use["feature_group"].iloc[0]),
                        "quantiles": int(use["quantiles"].iloc[0]),
                        "strategy": strategy,
                        "strategy_label": str(use["strategy_label"].iloc[0]),
                        "return_type": ret_col,
                        "return_label": RETURN_LABELS.get(ret_col, ret_col),
                        "spec": spec,
                        "alpha_monthly": float(fit.params["const"]),
                        "alpha_annualized": float(fit.params["const"] * 12),
                        "alpha_tstat_hac": float(fit.tvalues["const"]),
                        "n_months": int(len(use)),
                        "r2": float(fit.rsquared),
                    }
                )
    return pd.DataFrame(rows)


def run_implementation_strategy_diagnostics(
    root: str | None = None,
    quantiles: str = "10,5",
    min_month_obs: int = 200,
    cost_bps: float = 10.0,
    min_alpha_months: int = 24,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "implementation-strategy-diagnostics")
    outputs = {
        "implementation_strategy_returns": paths.outputs / "tables" / "implementation_strategy_returns.parquet",
        "implementation_strategy_summary": paths.outputs / "tables" / "implementation_strategy_summary.parquet",
        "implementation_strategy_alphas": paths.outputs / "tables" / "implementation_strategy_alphas.parquet",
    }
    qgrid = [int(x.strip()) for x in str(quantiles).split(",") if x.strip()]
    pred = _load_predictions(paths)
    factors = _load_next_factors(paths)
    if pred.empty or not qgrid:
        for path in outputs.values():
            write_parquet(pd.DataFrame(), path)
        manifest.update(
            {
                "status": "missing_inputs",
                "prediction_rows": int(len(pred)),
                "quantiles": qgrid,
                "outputs": {name: str(path) for name, path in outputs.items()},
            }
        )
        write_json(paths.manifests / "implementation_strategy_manifest.json", manifest)
        return manifest
    returns = _portfolio_returns(pred, quantiles=qgrid, min_month_obs=min_month_obs, cost_bps=cost_bps)
    summary = _summarize(returns)
    alphas = _factor_alphas(returns, factors, min_months=min_alpha_months)
    write_parquet(returns, outputs["implementation_strategy_returns"])
    write_parquet(summary, outputs["implementation_strategy_summary"])
    write_parquet(alphas, outputs["implementation_strategy_alphas"])
    patent_q10 = summary[
        summary["feature_group"].isin(["wrds_patent", "semantic_patent", "full"])
        & summary["model"].eq("lightgbm")
        & summary["quantiles"].eq(10)
    ].copy()
    headline = None
    if not patent_q10.empty:
        headline = patent_q10.sort_values("top_net_minus_benchmark_annualized", ascending=False).iloc[0].to_dict()
    manifest.update(
        {
            "status": "ok" if not summary.empty else "no_results",
            "prediction_rows": int(len(pred)),
            "factor_rows": int(len(factors)),
            "return_rows": int(len(returns)),
            "summary_rows": int(len(summary)),
            "alpha_rows": int(len(alphas)),
            "quantiles": qgrid,
            "min_month_obs": int(min_month_obs),
            "cost_bps_one_way": float(cost_bps),
            "headline_patent_q10": headline,
            "leaderboard_q10": patent_q10.sort_values("top_net_minus_benchmark_annualized", ascending=False).head(8).to_dict(orient="records") if not patent_q10.empty else [],
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "implementation_strategy_manifest.json", manifest)
    return manifest
