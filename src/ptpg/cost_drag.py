from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths
from .risk_diagnostics import _collect_streams


DEFAULT_COST_BPS = [5, 10, 25, 50]
COST_MODELS = {
    "one_way": 2.0,
    "two_way": 4.0,
}


def _nw_mean(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    y = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if y.empty:
        return {"mean": None, "tstat": None, "n": 0}
    if len(y) < 3 or np.isclose(float(y.std(ddof=1)), 0.0):
        return {"mean": float(y.mean()), "tstat": None, "n": int(len(y))}
    fit = sm.OLS(y.to_numpy(), np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(y) - 1)})
    return {"mean": float(fit.params[0]), "tstat": float(fit.tvalues[0]), "n": int(len(y))}


def _return_stats(group: pd.DataFrame, return_col: str) -> dict[str, float | int | None]:
    r = pd.to_numeric(group[return_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    annualization = float(pd.to_numeric(group["annualization_factor"], errors="coerce").dropna().iloc[0]) if group["annualization_factor"].notna().any() else 12.0
    if r.empty:
        return {
            f"{return_col}_mean": None,
            f"{return_col}_annualized": None,
            f"{return_col}_volatility": None,
            f"{return_col}_sharpe": None,
            f"{return_col}_max_drawdown": None,
            f"{return_col}_tstat_hac": None,
            "n_periods": 0,
        }
    mean = float(r.mean())
    annualized = float(mean * annualization)
    vol = float(r.std(ddof=1) * np.sqrt(annualization)) if len(r) > 1 else None
    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    nw = _nw_mean(r, maxlags=max(6, int(round(annualization))))
    return {
        f"{return_col}_mean": mean,
        f"{return_col}_annualized": annualized,
        f"{return_col}_volatility": vol,
        f"{return_col}_sharpe": float(annualized / vol) if vol and vol > 0 else None,
        f"{return_col}_max_drawdown": float(drawdown.min()) if len(drawdown) else None,
        f"{return_col}_tstat_hac": nw["tstat"],
        "n_periods": int(len(r)),
    }


def _json_clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_clean(item) for item in value]
    if isinstance(value, tuple):
        return [_json_clean(item) for item in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _apply_cost_grid(streams: pd.DataFrame, cost_bps: list[int]) -> pd.DataFrame:
    if streams.empty:
        return pd.DataFrame()
    base = streams.copy()
    base["gross_return"] = pd.to_numeric(base["gross_return"], errors="coerce")
    if "turnover" in base.columns:
        base["turnover"] = pd.to_numeric(base["turnover"], errors="coerce")
    else:
        base["turnover"] = np.nan
    base["turnover_observed"] = base["turnover"].notna()
    frames: list[pd.DataFrame] = []
    for model, multiplier in COST_MODELS.items():
        for cost in cost_bps:
            use = base.copy()
            use["cost_model"] = model
            use["cost_bps"] = int(cost)
            use["cost_multiplier"] = float(multiplier)
            use["cost_drag"] = np.where(
                use["turnover_observed"],
                use["turnover"] * (float(multiplier) * int(cost) / 10_000),
                np.nan,
            )
            use["net_return"] = use["gross_return"] - use["cost_drag"]
            frames.append(use)
    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


def _tradability_status(observed_share: float) -> str:
    if np.isclose(observed_share, 1.0):
        return "turnover_observed"
    if np.isclose(observed_share, 0.0):
        return "missing_turnover"
    return "partial_turnover"


def _summarize(cost_returns: pd.DataFrame) -> pd.DataFrame:
    if cost_returns.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (strategy, cost_model, cost), group in cost_returns.groupby(["strategy", "cost_model", "cost_bps"], sort=True):
        gross = _return_stats(group, "gross_return")
        net = _return_stats(group, "net_return")
        drag = _return_stats(group, "cost_drag")
        gross_periods = int(gross.pop("n_periods", 0) or 0)
        net_periods = int(net.pop("n_periods", 0) or 0)
        drag_periods = int(drag.pop("n_periods", 0) or 0)
        turnover = pd.to_numeric(group.get("turnover", pd.Series(np.nan, index=group.index)), errors="coerce")
        observed = group.get("turnover_observed", turnover.notna())
        observed_share = float(pd.Series(observed, index=group.index).fillna(False).astype(bool).mean()) if len(group) else 0.0
        annualization = pd.to_numeric(group["annualization_factor"], errors="coerce").dropna()
        row = {
            "source": str(group["source"].iloc[0]),
            "strategy": str(strategy),
            "strategy_label": str(group["strategy_label"].iloc[0]),
            "strategy_type": str(group["strategy_type"].iloc[0]),
            "annualization_factor": float(annualization.iloc[0]) if not annualization.empty else 12.0,
            "cost_model": str(cost_model),
            "cost_bps": int(cost),
            "cost_multiplier": float(group["cost_multiplier"].iloc[0]),
            "mean_turnover": float(turnover.mean()) if turnover.notna().any() else None,
            "turnover_observed_share": observed_share,
            "tradability_status": _tradability_status(observed_share),
            "n_periods": gross_periods,
            "net_n_periods": net_periods,
            "cost_drag_n_periods": drag_periods,
        }
        for optional in ["model", "feature_group", "sleeve", "horizon_months"]:
            if optional in group.columns and group[optional].notna().any():
                row[optional] = str(group[optional].dropna().iloc[0])
        row.update(gross)
        row.update(net)
        row.update(drag)
        if row.get("gross_return_annualized") is not None and row.get("net_return_annualized") is not None:
            row["cost_drag_annualized"] = float(row["gross_return_annualized"] - row["net_return_annualized"])
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["cost_bps", "cost_model", "net_return_sharpe", "net_return_annualized"], ascending=[True, True, False, False], na_position="last")


def run_cost_drag_diagnostics(root: str | None = None, cost_bps: list[int] | None = None) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "cost-drag-diagnostics")
    cost_bps = cost_bps or DEFAULT_COST_BPS
    streams = _collect_streams(paths)
    outputs = {
        "cost_drag_returns": paths.outputs / "tables" / "cost_drag_returns.parquet",
        "cost_drag_summary": paths.outputs / "tables" / "cost_drag_summary.parquet",
    }
    if streams.empty:
        write_parquet(pd.DataFrame(), outputs["cost_drag_returns"])
        write_parquet(pd.DataFrame(), outputs["cost_drag_summary"])
        manifest.update({"status": "no_return_streams", "cost_bps": [int(x) for x in cost_bps], "outputs": {name: str(path) for name, path in outputs.items()}})
        write_json(paths.manifests / "cost_drag_manifest.json", manifest)
        return manifest
    cost_returns = _apply_cost_grid(streams, cost_bps=[int(x) for x in cost_bps])
    summary = _summarize(cost_returns)
    write_parquet(cost_returns, outputs["cost_drag_returns"])
    write_parquet(summary, outputs["cost_drag_summary"])
    preferred = summary[summary["cost_bps"].eq(10) & summary["cost_model"].eq("two_way")].copy() if not summary.empty else pd.DataFrame()
    if not preferred.empty and "turnover_observed_share" in preferred.columns:
        preferred = preferred[pd.to_numeric(preferred["turnover_observed_share"], errors="coerce").fillna(0.0).gt(0)]
    top = preferred.dropna(subset=["net_return_sharpe"]).sort_values("net_return_sharpe", ascending=False).head(12) if not preferred.empty and "net_return_sharpe" in preferred.columns else pd.DataFrame()
    turnover_share = streams.groupby("strategy")["turnover"].apply(lambda x: float(pd.to_numeric(x, errors="coerce").notna().mean())) if "turnover" in streams.columns else pd.Series(dtype=float)
    manifest.update(
        {
            "status": "ok" if not summary.empty else "no_results",
            "cost_bps": [int(x) for x in cost_bps],
            "cost_models": COST_MODELS,
            "stream_rows": int(len(streams)),
            "cost_return_rows": int(len(cost_returns)),
            "summary_rows": int(len(summary)),
            "streams_with_observed_turnover": int(turnover_share.gt(0).sum()),
            "streams_without_observed_turnover": int(turnover_share.eq(0).sum()),
            "sources": sorted(streams["source"].astype(str).unique().tolist()),
            "top_two_way_10bps": _json_clean(top.to_dict(orient="records")) if not top.empty else [],
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    clean_manifest = _json_clean(manifest)
    write_json(paths.manifests / "cost_drag_manifest.json", clean_manifest)
    return clean_manifest
