from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


DEFAULT_HORIZONS = [1, 3, 6, 12]


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _load_panel(paths) -> pd.DataFrame:
    panel = pd.read_parquet(_panel_file(paths))
    panel["month"] = pd.to_datetime(panel["month"])
    panel["gvkey"] = panel["gvkey"].astype(str)
    panel["permno"] = panel["permno"].astype(str)
    panel["excess_next_ret"] = pd.to_numeric(panel["excess_next_ret"], errors="coerce").clip(-1.0, 1.0)
    panel = panel.dropna(subset=["gvkey", "permno", "month", "excess_next_ret"]).copy()
    return panel.sort_values(["permno", "month"])


def _load_predictions(paths) -> pd.DataFrame:
    pred_path = paths.outputs / "predictions" / "walk_forward_predictions.parquet"
    if not pred_path.exists():
        return pd.DataFrame(columns=["gvkey", "permno", "month", "model", "prediction"])
    pred = pd.read_parquet(pred_path)
    pred["month"] = pd.to_datetime(pred["month"])
    pred["gvkey"] = pred["gvkey"].astype(str)
    pred["permno"] = pred["permno"].astype(str)
    pred["prediction"] = pd.to_numeric(pred["prediction"], errors="coerce")
    return pred.dropna(subset=["gvkey", "permno", "month", "model", "prediction"]).copy()


def _forward_returns(panel: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    work = panel[["gvkey", "permno", "month", "excess_next_ret"]].copy()
    work = work.sort_values(["permno", "month"]).reset_index(drop=True)
    period = work["month"].dt.year * 12 + work["month"].dt.month
    by_permno = work.groupby("permno", sort=False)
    for horizon in horizons:
        gross = pd.Series(1.0, index=work.index)
        valid = pd.Series(True, index=work.index)
        for offset in range(int(horizon)):
            ret = by_permno["excess_next_ret"].shift(-offset)
            shifted_period = by_permno["month"].shift(-offset)
            shifted_ord = shifted_period.dt.year * 12 + shifted_period.dt.month
            valid &= shifted_ord.eq(period + offset) & ret.notna()
            gross *= 1 + ret.fillna(0.0)
        work[f"ret_{horizon}m"] = np.where(valid, gross - 1, np.nan)
    keep = ["gvkey", "permno", "month", *[f"ret_{horizon}m" for horizon in horizons]]
    return work[keep]


def _nw_summary(values: pd.Series, maxlags: int) -> dict[str, float | int | None]:
    clean = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return {"mean": None, "tstat": None, "n": 0}
    if len(clean) <= 2 or clean.std(ddof=1) <= 0:
        return {"mean": float(clean.mean()), "tstat": None, "n": int(len(clean))}
    fit = sm.OLS(clean.astype(float), np.ones((len(clean), 1))).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": min(maxlags, len(clean) - 1)},
    )
    return {"mean": float(clean.mean()), "tstat": float(fit.tvalues.iloc[0]), "n": int(len(clean))}


def _sort_horizon_returns(
    predictions: pd.DataFrame,
    forward: pd.DataFrame,
    horizons: list[int],
    quantiles: int,
    min_month_obs: int,
) -> pd.DataFrame:
    if predictions.empty or forward.empty:
        return pd.DataFrame()
    data = predictions.merge(forward, on=["gvkey", "permno", "month"], how="left")
    rows: list[dict[str, Any]] = []
    prev_sets: dict[tuple[str, int], tuple[set[str], set[str]]] = {}
    for horizon in horizons:
        ret_col = f"ret_{horizon}m"
        if ret_col not in data.columns:
            continue
        use = data.dropna(subset=["prediction", ret_col]).sort_values(["model", "month"])
        for (model, month), group in use.groupby(["model", "month"], sort=True):
            if len(group) < min_month_obs or group["prediction"].nunique() < quantiles:
                continue
            group = group.copy()
            try:
                group["bucket"] = pd.qcut(group["prediction"].rank(method="first"), quantiles, labels=False) + 1
            except ValueError:
                continue
            means = group.groupby("bucket")[ret_col].mean()
            long_names = set(group.loc[group["bucket"].eq(quantiles), "permno"].astype(str))
            short_names = set(group.loc[group["bucket"].eq(1), "permno"].astype(str))
            key = (str(model), int(horizon))
            if key not in prev_sets:
                turnover = 1.0
            else:
                prev_long, prev_short = prev_sets[key]
                long_turn = 1 - len(long_names & prev_long) / max(len(long_names), 1)
                short_turn = 1 - len(short_names & prev_short) / max(len(short_names), 1)
                turnover = float((long_turn + short_turn) / 2)
            prev_sets[key] = (long_names, short_names)
            rows.append(
                {
                    "model": model,
                    "horizon_months": int(horizon),
                    "month": month,
                    "high_low": means.get(quantiles, np.nan) - means.get(1, np.nan),
                    "high": means.get(quantiles, np.nan),
                    "low": means.get(1, np.nan),
                    "turnover": turnover,
                    "n": int(len(group)),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["cum_high_low"] = out.groupby(["model", "horizon_months"])["high_low"].transform(lambda x: (1 + x.fillna(0)).cumprod() - 1)
    return out


def _summary(monthly: pd.DataFrame) -> pd.DataFrame:
    if monthly.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (model, horizon), group in monthly.groupby(["model", "horizon_months"]):
        stats = _nw_summary(group["high_low"], maxlags=max(6, int(horizon)))
        rows.append(
            {
                "model": model,
                "horizon_months": int(horizon),
                "mean_horizon_high_low": stats["mean"],
                "annualized_high_low": float(stats["mean"] * 12 / int(horizon)) if stats["mean"] is not None else None,
                "high_low_tstat_hac": stats["tstat"],
                "n_months": stats["n"],
                "mean_turnover": float(pd.to_numeric(group["turnover"], errors="coerce").mean()),
                "mean_n": float(pd.to_numeric(group["n"], errors="coerce").mean()),
                "start_month": str(pd.to_datetime(group["month"]).min().date()),
                "end_month": str(pd.to_datetime(group["month"]).max().date()),
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "horizon_months"])


def run_holding_period_diagnostics(
    root: str | None = None,
    horizons: list[int] | None = None,
    quantiles: int = 10,
    min_month_obs: int = 30,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "holding-period-diagnostics")
    horizons = sorted({int(h) for h in (horizons or DEFAULT_HORIZONS) if int(h) > 0})
    panel = _load_panel(paths)
    predictions = _load_predictions(paths)
    forward = _forward_returns(panel, horizons)
    monthly = _sort_horizon_returns(predictions, forward, horizons=horizons, quantiles=quantiles, min_month_obs=min_month_obs)
    summary = _summary(monthly)

    outputs = {
        "holding_period_monthly": paths.outputs / "tables" / "holding_period_monthly.parquet",
        "holding_period_summary": paths.outputs / "tables" / "holding_period_summary.parquet",
    }
    write_parquet(monthly, outputs["holding_period_monthly"])
    write_parquet(summary, outputs["holding_period_summary"])

    manifest.update(
        {
            "status": "ok" if not summary.empty else "no_results",
            "panel_rows": int(len(panel)),
            "prediction_rows": int(len(predictions)),
            "horizons": horizons,
            "quantiles": int(quantiles),
            "min_month_obs": int(min_month_obs),
            "rows": {
                "holding_period_monthly": int(len(monthly)),
                "holding_period_summary": int(len(summary)),
            },
            "summary": summary.to_dict(orient="records") if not summary.empty else [],
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "holding_period_manifest.json", manifest)
    return manifest
