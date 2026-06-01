from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


DEFAULT_COST_BPS = 10


def _read_table(paths, name: str) -> pd.DataFrame:
    path = paths.outputs / "tables" / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _feature_label(value: str) -> str:
    labels = {
        "controls_only": "controls only",
        "wrds_patent": "WRDS patent + controls",
        "semantic_patent": "semantic patent + controls",
        "full": "full feature set",
    }
    return labels.get(str(value), str(value).replace("_", " "))


def _model_label(value: str) -> str:
    labels = {"lightgbm": "LightGBM", "elastic_net": "Elastic Net"}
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
        return f"Event {body.replace('_', ' ')} / {horizon}" if horizon else f"Event {body.replace('_', ' ')}"
    return text.replace("_", " ").title()


def _add_stream(
    frames: list[pd.DataFrame],
    frame: pd.DataFrame,
    source: str,
    strategy: str,
    label: str,
    return_col: str,
    strategy_type: str = "monthly",
    annualization_factor: float = 12.0,
    turnover_col: str | None = "turnover",
    extra: dict[str, Any] | None = None,
) -> None:
    if frame.empty or return_col not in frame.columns or "month" not in frame.columns:
        return
    keep_cols = ["month", return_col]
    if turnover_col and turnover_col in frame.columns:
        keep_cols.append(turnover_col)
    use = frame[keep_cols].copy()
    use["month"] = pd.to_datetime(use["month"], errors="coerce")
    use["gross_return"] = pd.to_numeric(use[return_col], errors="coerce")
    if turnover_col and turnover_col in use.columns:
        use["turnover"] = pd.to_numeric(use[turnover_col], errors="coerce")
    else:
        use["turnover"] = np.nan
    use = use.dropna(subset=["month", "gross_return"]).sort_values("month")
    if use.empty:
        return
    use = use[["month", "gross_return", "turnover"]]
    use["source"] = source
    use["strategy"] = strategy
    use["strategy_label"] = label
    use["strategy_type"] = strategy_type
    use["annualization_factor"] = float(annualization_factor)
    for key, value in (extra or {}).items():
        use[key] = value
    frames.append(use)


def _collect_streams(paths) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    main = _read_table(paths, "portfolio_deciles")
    _add_stream(
        frames,
        main,
        source="main_decile",
        strategy="main_portfolio_decile",
        label="Main portfolio decile",
        return_col="long_short",
    )

    walk = _read_table(paths, "walk_forward_deciles")
    if not walk.empty and {"model", "high_low"}.issubset(walk.columns):
        for model, group in walk.groupby("model"):
            _add_stream(
                frames,
                group,
                source="walk_forward",
                strategy=f"walk_forward:{model}",
                label=f"Walk-forward {_model_label(model)}",
                return_col="high_low",
                extra={"model": model},
            )

    ablation = _read_table(paths, "feature_ablation_deciles")
    if not ablation.empty and {"model", "feature_group", "high_low"}.issubset(ablation.columns):
        for (model, feature_group), group in ablation.groupby(["model", "feature_group"]):
            _add_stream(
                frames,
                group,
                source="feature_ablation",
                strategy=f"feature_ablation:{model}:{feature_group}",
                label=f"Ablation {_model_label(model)} / {_feature_label(feature_group)}",
                return_col="high_low",
                extra={"model": model, "feature_group": feature_group},
            )

    sleeves = _read_table(paths, "portfolio_sleeve_returns")
    if not sleeves.empty and {"sleeve", "high_low"}.issubset(sleeves.columns):
        for sleeve, group in sleeves.groupby("sleeve"):
            sleeve_type = str(group["sleeve_type"].iloc[0]) if "sleeve_type" in group.columns else "monthly"
            annualization = 12.0 if sleeve_type == "monthly" else 1.0
            _add_stream(
                frames,
                group,
                source="portfolio_sleeve",
                strategy=f"portfolio_sleeve:{sleeve}",
                label=_sleeve_label(str(sleeve)),
                return_col="high_low",
                strategy_type=sleeve_type,
                annualization_factor=annualization,
                extra={"sleeve": sleeve},
            )

    holding = _read_table(paths, "holding_period_monthly")
    if not holding.empty and {"model", "horizon_months", "high_low"}.issubset(holding.columns):
        for (model, horizon), group in holding.groupby(["model", "horizon_months"]):
            horizon = int(horizon)
            _add_stream(
                frames,
                group,
                source="holding_period",
                strategy=f"holding_period:{model}:{horizon}m",
                label=f"Holding {_model_label(model)} / {horizon}m",
                return_col="high_low",
                strategy_type="overlapping_horizon",
                annualization_factor=12.0 / max(horizon, 1),
                extra={"model": model, "horizon_months": horizon},
            )

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True, sort=False)
    return out.sort_values(["source", "strategy", "month"]).reset_index(drop=True)


def _nw_mean(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    y = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if y.empty:
        return {"mean": None, "tstat": None, "n": 0}
    if len(y) < 3 or np.isclose(float(y.std(ddof=1)), 0.0):
        return {"mean": float(y.mean()), "tstat": None, "n": int(len(y))}
    fit = sm.OLS(y.to_numpy(), np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(y) - 1)})
    return {"mean": float(fit.params[0]), "tstat": float(fit.tvalues[0]), "n": int(len(y))}


def _risk_stats(group: pd.DataFrame, return_col: str, cost_bps: int) -> dict[str, Any]:
    r = pd.to_numeric(group[return_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    annualization = float(pd.to_numeric(group["annualization_factor"], errors="coerce").dropna().iloc[0]) if "annualization_factor" in group and group["annualization_factor"].notna().any() else 12.0
    if r.empty:
        return {
            f"{return_col}_mean": None,
            f"{return_col}_annualized": None,
            f"{return_col}_volatility": None,
            f"{return_col}_downside_volatility": None,
            f"{return_col}_sharpe": None,
            f"{return_col}_sortino": None,
            f"{return_col}_max_drawdown": None,
            f"{return_col}_calmar": None,
            f"{return_col}_hit_rate": None,
            f"{return_col}_skew": None,
            f"{return_col}_worst": None,
            f"{return_col}_best": None,
            f"{return_col}_var_5": None,
            f"{return_col}_cvar_5": None,
            f"{return_col}_tstat_hac": None,
            "n_periods": 0,
        }
    mean = float(r.mean())
    ann = float(mean * annualization)
    vol = float(r.std(ddof=1) * np.sqrt(annualization)) if len(r) > 1 else None
    downside = r[r < 0]
    downside_vol = float(downside.std(ddof=1) * np.sqrt(annualization)) if len(downside) > 1 else None
    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    max_dd = float(drawdown.min()) if len(drawdown) else None
    var_5 = float(r.quantile(0.05)) if len(r) >= 5 else None
    cvar_5 = float(r[r <= var_5].mean()) if var_5 is not None and (r <= var_5).any() else None
    nw = _nw_mean(r, maxlags=max(6, int(round(annualization))))
    return {
        f"{return_col}_mean": mean,
        f"{return_col}_annualized": ann,
        f"{return_col}_volatility": vol,
        f"{return_col}_downside_volatility": downside_vol,
        f"{return_col}_sharpe": float(ann / vol) if vol and vol > 0 else None,
        f"{return_col}_sortino": float(ann / downside_vol) if downside_vol and downside_vol > 0 else None,
        f"{return_col}_max_drawdown": max_dd,
        f"{return_col}_calmar": float(ann / abs(max_dd)) if max_dd and max_dd < 0 else None,
        f"{return_col}_hit_rate": float((r > 0).mean()),
        f"{return_col}_skew": float(r.skew()) if len(r) > 2 else None,
        f"{return_col}_worst": float(r.min()),
        f"{return_col}_best": float(r.max()),
        f"{return_col}_var_5": var_5,
        f"{return_col}_cvar_5": cvar_5,
        f"{return_col}_tstat_hac": nw["tstat"],
        "n_periods": int(len(r)),
        "cost_bps_one_way": int(cost_bps),
    }


def _summarize(risk_returns: pd.DataFrame, cost_bps: int) -> pd.DataFrame:
    if risk_returns.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for strategy, group in risk_returns.groupby("strategy"):
        gross = _risk_stats(group, "gross_return", cost_bps=cost_bps)
        net = _risk_stats(group, "net_return", cost_bps=cost_bps)
        row = {
            "source": str(group["source"].iloc[0]),
            "strategy": strategy,
            "strategy_label": str(group["strategy_label"].iloc[0]),
            "strategy_type": str(group["strategy_type"].iloc[0]),
            "annualization_factor": float(group["annualization_factor"].iloc[0]),
            "start_month": str(pd.to_datetime(group["month"]).min().date()),
            "end_month": str(pd.to_datetime(group["month"]).max().date()),
            "mean_turnover": float(pd.to_numeric(group["turnover"], errors="coerce").mean()) if group["turnover"].notna().any() else None,
        }
        for optional in ["model", "feature_group", "sleeve", "horizon_months"]:
            if optional in group.columns and group[optional].notna().any():
                row[optional] = str(group[optional].dropna().iloc[0])
        row.update(gross)
        row.update({k.replace("net_return_", "net_"): v for k, v in net.items() if k.startswith("net_return_")})
        row["cost_bps_one_way"] = int(cost_bps)
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    sort_cols = ["strategy_type", "net_sharpe", "net_annualized"]
    return out.sort_values(sort_cols, ascending=[True, False, False], na_position="last")


def run_portfolio_risk_diagnostics(root: str | None = None, cost_bps: int = DEFAULT_COST_BPS) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "portfolio-risk-diagnostics")
    streams = _collect_streams(paths)
    if streams.empty:
        outputs = {
            "portfolio_risk_returns": paths.outputs / "tables" / "portfolio_risk_returns.parquet",
            "portfolio_risk_summary": paths.outputs / "tables" / "portfolio_risk_summary.parquet",
        }
        write_parquet(pd.DataFrame(), outputs["portfolio_risk_returns"])
        write_parquet(pd.DataFrame(), outputs["portfolio_risk_summary"])
        manifest.update({"status": "no_return_streams", "cost_bps_one_way": int(cost_bps), "outputs": {name: str(path) for name, path in outputs.items()}})
        write_json(paths.manifests / "portfolio_risk_manifest.json", manifest)
        return manifest

    streams["net_return"] = streams["gross_return"] - pd.to_numeric(streams["turnover"], errors="coerce").fillna(0.0) * (2 * int(cost_bps) / 10_000)
    streams["cum_gross_return"] = streams.groupby("strategy")["gross_return"].transform(lambda x: (1 + x.fillna(0)).cumprod() - 1)
    streams["cum_net_return"] = streams.groupby("strategy")["net_return"].transform(lambda x: (1 + x.fillna(0)).cumprod() - 1)
    streams["net_drawdown"] = streams.groupby("strategy")["cum_net_return"].transform(lambda x: (1 + x) / (1 + x).cummax() - 1)
    summary = _summarize(streams, cost_bps=cost_bps)

    outputs = {
        "portfolio_risk_returns": paths.outputs / "tables" / "portfolio_risk_returns.parquet",
        "portfolio_risk_summary": paths.outputs / "tables" / "portfolio_risk_summary.parquet",
    }
    write_parquet(streams, outputs["portfolio_risk_returns"])
    write_parquet(summary, outputs["portfolio_risk_summary"])
    top = summary.sort_values("net_sharpe", ascending=False).head(12) if not summary.empty and "net_sharpe" in summary.columns else pd.DataFrame()
    manifest.update(
        {
            "status": "ok" if not summary.empty else "no_results",
            "cost_bps_one_way": int(cost_bps),
            "return_rows": int(len(streams)),
            "summary_rows": int(len(summary)),
            "sources": sorted(streams["source"].astype(str).unique().tolist()),
            "top_by_net_sharpe": top.to_dict(orient="records") if not top.empty else [],
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "portfolio_risk_manifest.json", manifest)
    return manifest
