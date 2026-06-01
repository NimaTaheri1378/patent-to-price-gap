from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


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


def _rolling_beta(group: pd.DataFrame, window: int, min_periods: int) -> pd.Series:
    data = group.sort_values("month")
    excess = pd.to_numeric(data["ret"], errors="coerce") - pd.to_numeric(data["rf"], errors="coerce").fillna(0.0)
    market = pd.to_numeric(data["mktrf"], errors="coerce")
    mean_xy = (excess * market).rolling(window=window, min_periods=min_periods).mean()
    mean_x = market.rolling(window=window, min_periods=min_periods).mean()
    mean_y = excess.rolling(window=window, min_periods=min_periods).mean()
    var_x = (market * market).rolling(window=window, min_periods=min_periods).mean() - mean_x.pow(2)
    beta = (mean_xy - mean_x * mean_y) / var_x.replace(0, np.nan)
    return beta.replace([np.inf, -np.inf], np.nan)


def _load_betas(paths, beta_window: int, beta_min_periods: int) -> pd.DataFrame:
    path = _panel_file(paths)
    if not path.exists():
        return pd.DataFrame()
    cols = ["permno", "month", "ret", "rf", "mktrf"]
    try:
        panel = pd.read_parquet(path, columns=cols)
    except Exception:
        return pd.DataFrame()
    required = set(cols)
    if panel.empty or not required.issubset(panel.columns):
        return pd.DataFrame()
    panel = panel.copy()
    panel["month"] = pd.to_datetime(panel["month"], errors="coerce")
    panel["permno"] = pd.to_numeric(panel["permno"], errors="coerce")
    panel["ret"] = pd.to_numeric(panel["ret"], errors="coerce")
    panel["rf"] = pd.to_numeric(panel["rf"], errors="coerce").fillna(0.0)
    panel["mktrf"] = pd.to_numeric(panel["mktrf"], errors="coerce")
    if panel["mktrf"].abs().max(skipna=True) and panel["mktrf"].abs().max(skipna=True) > 2:
        panel["mktrf"] = panel["mktrf"] / 100
    panel = panel.dropna(subset=["permno", "month", "ret", "mktrf"]).sort_values(["permno", "month"])
    if panel.empty:
        return pd.DataFrame()
    beta_parts = [_rolling_beta(group, window=beta_window, min_periods=beta_min_periods) for _, group in panel.groupby("permno", sort=False)]
    panel["formation_beta"] = pd.concat(beta_parts).sort_index() if beta_parts else np.nan
    factors = panel[["month", "mktrf"]].dropna().drop_duplicates("month").sort_values("month")
    factors["next_mktrf"] = factors["mktrf"].shift(-1)
    out = panel[["permno", "month", "formation_beta"]].merge(factors[["month", "next_mktrf"]], on="month", how="left")
    out["formation_beta"] = out["formation_beta"].clip(-2.5, 3.5)
    return out.dropna(subset=["formation_beta", "next_mktrf"])


def _prediction_sources(paths) -> list[pd.DataFrame]:
    sources: list[pd.DataFrame] = []
    candidates = [
        ("walk_forward", paths.outputs / "predictions" / "walk_forward_predictions.parquet"),
        ("feature_ablation", paths.outputs / "predictions" / "feature_ablation_predictions.parquet"),
    ]
    for source, path in candidates:
        if not path.exists():
            continue
        pred = pd.read_parquet(path)
        required = {"permno", "month", "prediction", "excess_next_ret"}
        if pred.empty or not required.issubset(pred.columns):
            continue
        pred = pred.copy()
        pred["source"] = source
        pred["permno"] = pd.to_numeric(pred["permno"], errors="coerce")
        pred["month"] = pd.to_datetime(pred["month"], errors="coerce")
        pred["prediction"] = pd.to_numeric(pred["prediction"], errors="coerce")
        pred["actual"] = pd.to_numeric(pred["excess_next_ret"], errors="coerce")
        if source == "feature_ablation" and {"model", "feature_group"}.issubset(pred.columns):
            pred["strategy"] = pred["model"].astype(str) + ":" + pred["feature_group"].astype(str)
            pred["strategy_label"] = (
                pred["model"].astype(str).str.replace("_", " ", regex=False).str.title()
                + " / "
                + pred["feature_group"].astype(str).str.replace("_", " ", regex=False)
            )
        elif "model" in pred.columns:
            pred["strategy"] = pred["model"].astype(str)
            pred["strategy_label"] = pred["model"].astype(str).str.replace("_", " ", regex=False).str.title()
        else:
            continue
        keep = pred[["source", "strategy", "strategy_label", "permno", "month", "prediction", "actual"]].dropna(
            subset=["permno", "month", "prediction", "actual"]
        )
        sources.append(keep)
    return sources


def _weight_turnover(current: dict[int, float], previous: dict[int, float] | None) -> float:
    if previous is None:
        return float(sum(abs(w) for w in current.values()))
    keys = set(current) | set(previous)
    return float(sum(abs(current.get(key, 0.0) - previous.get(key, 0.0)) for key in keys))


def _strategy_returns(pred: pd.DataFrame, betas: pd.DataFrame, min_month_obs: int, cost_bps: float) -> pd.DataFrame:
    data = pred.merge(betas, on=["permno", "month"], how="inner")
    if data.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    labels = data.drop_duplicates("strategy").set_index("strategy")["strategy_label"].to_dict()
    one_way_cost = float(cost_bps) / 10000.0
    for (source, strategy), group in data.groupby(["source", "strategy"], sort=True):
        previous_weights: dict[int, float] | None = None
        for month, month_data in group.sort_values("month").groupby("month", sort=True):
            month_data = month_data.dropna(subset=["prediction", "actual", "formation_beta", "next_mktrf"]).copy()
            if len(month_data) < int(min_month_obs):
                continue
            ranks = month_data["prediction"].rank(method="first")
            try:
                month_data["decile"] = pd.qcut(ranks, q=10, labels=False, duplicates="drop")
            except ValueError:
                continue
            low = month_data[month_data["decile"].eq(month_data["decile"].min())]
            high = month_data[month_data["decile"].eq(month_data["decile"].max())]
            if high.empty or low.empty:
                continue
            high_w = 1.0 / len(high)
            low_w = -1.0 / len(low)
            weights = {int(row.permno): high_w for row in high.itertuples(index=False)}
            weights.update({int(row.permno): low_w for row in low.itertuples(index=False)})
            turnover = _weight_turnover(weights, previous_weights)
            previous_weights = weights
            high_ret = float(high["actual"].mean())
            low_ret = float(low["actual"].mean())
            raw_hl = high_ret - low_ret
            beta_high = float(high["formation_beta"].mean())
            beta_low = float(low["formation_beta"].mean())
            beta_spread = beta_high - beta_low
            next_mktrf = float(month_data["next_mktrf"].iloc[0])
            beta_hedged = raw_hl - beta_spread * next_mktrf
            rows.append(
                {
                    "source": str(source),
                    "strategy": str(strategy),
                    "strategy_label": labels.get(strategy, str(strategy)),
                    "month": pd.Timestamp(month),
                    "n_obs": int(len(month_data)),
                    "n_long": int(len(high)),
                    "n_short": int(len(low)),
                    "long_return": high_ret,
                    "short_return": low_ret,
                    "raw_hl_return": raw_hl,
                    "beta_high": beta_high,
                    "beta_low": beta_low,
                    "beta_spread": beta_spread,
                    "next_mktrf": next_mktrf,
                    "beta_hedge_return": float(-beta_spread * next_mktrf),
                    "beta_hedged_return": beta_hedged,
                    "turnover": turnover,
                    "cost_bps_one_way": float(cost_bps),
                    "cost_drag": turnover * one_way_cost,
                    "net_beta_hedged_return": beta_hedged - turnover * one_way_cost,
                }
            )
    return pd.DataFrame(rows)


def _summary(returns: pd.DataFrame) -> pd.DataFrame:
    if returns.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (source, strategy), group in returns.groupby(["source", "strategy"], sort=True):
        label = str(group["strategy_label"].iloc[0])
        stats_raw = _nw_mean(group["raw_hl_return"])
        stats_beta = _nw_mean(group["beta_hedged_return"])
        stats_net = _nw_mean(group["net_beta_hedged_return"])
        stats_spread = _nw_mean(group["beta_spread"])
        rows.append(
            {
                "source": str(source),
                "strategy": str(strategy),
                "strategy_label": label,
                "n_months": int(len(group)),
                "start_month": str(pd.to_datetime(group["month"]).min().date()),
                "end_month": str(pd.to_datetime(group["month"]).max().date()),
                "mean_raw_hl_annualized": None if stats_raw["mean"] is None else float(stats_raw["mean"] * 12),
                "raw_hl_tstat_hac": stats_raw["tstat"],
                "mean_beta_hedged_annualized": None if stats_beta["mean"] is None else float(stats_beta["mean"] * 12),
                "beta_hedged_tstat_hac": stats_beta["tstat"],
                "mean_net_beta_hedged_annualized": None if stats_net["mean"] is None else float(stats_net["mean"] * 12),
                "net_beta_hedged_tstat_hac": stats_net["tstat"],
                "mean_beta_spread": stats_spread["mean"],
                "beta_spread_tstat_hac": stats_spread["tstat"],
                "mean_turnover": float(group["turnover"].mean()),
                "mean_cost_drag_annualized": float(group["cost_drag"].mean() * 12),
                "mean_abs_hedge_return_annualized": float(group["beta_hedge_return"].abs().mean() * 12),
                "mean_n_obs": float(group["n_obs"].mean()),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values("mean_net_beta_hedged_annualized", ascending=False)


def run_beta_neutral_diagnostics(
    root: str | None = None,
    beta_window: int = 36,
    beta_min_periods: int = 24,
    min_month_obs: int = 200,
    cost_bps: float = 10.0,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "beta-neutral-diagnostics")
    outputs = {
        "beta_neutral_returns": paths.outputs / "tables" / "beta_neutral_returns.parquet",
        "beta_neutral_summary": paths.outputs / "tables" / "beta_neutral_summary.parquet",
    }
    betas = _load_betas(paths, beta_window=beta_window, beta_min_periods=beta_min_periods)
    return_frames = []
    if not betas.empty:
        for pred in _prediction_sources(paths):
            ret = _strategy_returns(pred, betas=betas, min_month_obs=min_month_obs, cost_bps=cost_bps)
            if not ret.empty:
                return_frames.append(ret)
    returns = pd.concat(return_frames, ignore_index=True) if return_frames else pd.DataFrame()
    summary = _summary(returns)
    write_parquet(returns, outputs["beta_neutral_returns"])
    write_parquet(summary, outputs["beta_neutral_summary"])
    manifest.update(
        {
            "status": "ok" if not summary.empty else "no_results",
            "beta_window": int(beta_window),
            "beta_min_periods": int(beta_min_periods),
            "min_month_obs": int(min_month_obs),
            "cost_bps_one_way": float(cost_bps),
            "beta_rows": int(len(betas)),
            "return_rows": int(len(returns)),
            "summary_rows": int(len(summary)),
            "top_net_beta_hedged": summary.head(10).to_dict(orient="records") if not summary.empty else [],
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "beta_neutral_manifest.json", manifest)
    return manifest
