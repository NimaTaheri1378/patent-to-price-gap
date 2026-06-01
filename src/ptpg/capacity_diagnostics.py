from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


SIGNAL_LABELS = {
    "walk_lightgbm": "Walk-forward LightGBM",
    "innovation_signal": "Innovation signal",
    "innovation_signal_wrds_proxy": "WRDS patent-value proxy",
    "novelty_self": "Self novelty",
    "novelty_market": "Market novelty",
    "crowding_local": "Local crowding",
    "obsolescence_hazard": "Obsolescence hazard",
    "embedding_grant_value": "Embedding grant value",
    "patent_set_pred": "Patent-set encoder",
}

ADV_BUCKETS = ["low", "mid", "high"]


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, tuple):
        return [_clean(item) for item in value]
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


def _load_panel(paths) -> pd.DataFrame:
    panel = pd.read_parquet(_panel_file(paths))
    panel["month"] = pd.to_datetime(panel["month"])
    if "permno" in panel:
        panel["permno"] = panel["permno"].astype(str)
    if "gvkey" in panel:
        panel["gvkey"] = panel["gvkey"].astype(str)

    pred_path = paths.outputs / "predictions" / "walk_forward_predictions.parquet"
    if pred_path.exists() and {"gvkey", "permno", "month"}.issubset(panel.columns):
        pred = pd.read_parquet(pred_path)
        if {"gvkey", "permno", "month", "prediction", "model"}.issubset(pred.columns):
            pred["month"] = pd.to_datetime(pred["month"])
            pred["gvkey"] = pred["gvkey"].astype(str)
            pred["permno"] = pred["permno"].astype(str)
            pred = pred[pred["model"].astype(str).eq("lightgbm")].copy()
            if not pred.empty:
                pred = pred.groupby(["gvkey", "permno", "month"], as_index=False)["prediction"].mean().rename(columns={"prediction": "walk_lightgbm"})
                panel = panel.merge(pred, on=["gvkey", "permno", "month"], how="left")

    for col in [*SIGNAL_LABELS, "excess_next_ret", "price", "mthvol"]:
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    panel["adv_dollars"] = pd.to_numeric(panel.get("price", np.nan), errors="coerce").abs() * pd.to_numeric(panel.get("mthvol", np.nan), errors="coerce") / 21.0
    panel.loc[~np.isfinite(panel["adv_dollars"]) | (panel["adv_dollars"] <= 0), "adv_dollars"] = np.nan
    return _assign_adv_buckets(panel.sort_values(["month", "permno"]))


def _assign_adv_buckets(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()

    def bucket_one_month(values: pd.Series) -> pd.Series:
        labels = pd.Series(np.nan, index=values.index, dtype=object)
        valid = values.notna() & values.gt(0)
        if valid.sum() >= 30 and values[valid].nunique() >= 3:
            labels.loc[valid] = pd.qcut(values.loc[valid].rank(method="first"), 3, labels=ADV_BUCKETS).astype(str)
        return labels

    out["adv_bucket"] = out.groupby("month", group_keys=False)["adv_dollars"].apply(bucket_one_month)
    return out


def _available_signals(panel: pd.DataFrame) -> list[str]:
    return [signal for signal in SIGNAL_LABELS if signal in panel.columns and pd.to_numeric(panel[signal], errors="coerce").notna().sum() > 0]


def _nw_mean(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    y = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if y.empty:
        return {"mean": None, "tstat": None, "n": 0}
    if len(y) < 3 or np.isclose(float(y.std(ddof=1)), 0.0):
        return {"mean": float(y.mean()), "tstat": None, "n": int(len(y))}
    fit = sm.OLS(y.to_numpy(), np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(y) - 1)})
    return {"mean": float(fit.params[0]), "tstat": float(fit.tvalues[0]), "n": int(len(y))}


def _bucket_returns(panel: pd.DataFrame, signals: list[str], quantiles: int, min_bucket_obs: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base = panel.dropna(subset=["adv_bucket", "excess_next_ret"]).copy()
    for signal in signals:
        for (month, adv_bucket), group in base.dropna(subset=[signal]).groupby(["month", "adv_bucket"], observed=True):
            if len(group) < min_bucket_obs or group[signal].nunique() < quantiles:
                continue
            try:
                work = group.copy()
                work["sort_bucket"] = pd.qcut(work[signal].rank(method="first"), quantiles, labels=False) + 1
            except ValueError:
                continue
            means = work.groupby("sort_bucket", observed=True)["excess_next_ret"].mean()
            rows.append(
                {
                    "signal": signal,
                    "label": SIGNAL_LABELS.get(signal, signal),
                    "adv_bucket": str(adv_bucket),
                    "month": month,
                    "high_low": means.get(quantiles, np.nan) - means.get(1, np.nan),
                    "high": means.get(quantiles, np.nan),
                    "low": means.get(1, np.nan),
                    "n": int(len(work)),
                    "mean_adv_dollars": float(work["adv_dollars"].mean()),
                }
            )
    return pd.DataFrame(rows)


def _capacity_monthly(panel: pd.DataFrame, signals: list[str], quantiles: int, min_month_obs: int, aum_dollars: float, adv_cap: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base = panel.dropna(subset=["permno", "adv_dollars", "adv_bucket", "excess_next_ret"]).copy()
    for signal in signals:
        previous_weights: dict[str, float] = {}
        previous_meta: dict[str, tuple[float, str]] = {}
        for month, group in base.dropna(subset=[signal]).groupby("month", sort=True):
            if len(group) < min_month_obs or group[signal].nunique() < quantiles:
                continue
            try:
                work = group.copy()
                work["sort_bucket"] = pd.qcut(work[signal].rank(method="first"), quantiles, labels=False) + 1
            except ValueError:
                continue

            long = work[work["sort_bucket"].eq(quantiles)]
            short = work[work["sort_bucket"].eq(1)]
            if long.empty or short.empty:
                continue
            current_weights = {str(row.permno): 0.5 / len(long) for row in long.itertuples(index=False)}
            current_weights.update({str(row.permno): -0.5 / len(short) for row in short.itertuples(index=False)})
            current_meta = {
                str(row.permno): (float(row.adv_dollars), str(row.adv_bucket))
                for row in work[["permno", "adv_dollars", "adv_bucket"]].dropna().itertuples(index=False)
            }

            trades: list[dict[str, Any]] = []
            for permno in sorted(set(previous_weights) | set(current_weights)):
                delta = float(current_weights.get(permno, 0.0) - previous_weights.get(permno, 0.0))
                if np.isclose(delta, 0.0):
                    continue
                adv, bucket = current_meta.get(permno, previous_meta.get(permno, (np.nan, "")))
                if not np.isfinite(adv) or adv <= 0 or not bucket:
                    continue
                ratio = abs(delta) / adv
                trades.append({"adv_bucket": bucket, "abs_weight_change": abs(delta), "participation_ratio": ratio})

            total_trade = sum(row["abs_weight_change"] for row in trades)
            for bucket in ADV_BUCKETS:
                bucket_trades = [row for row in trades if row["adv_bucket"] == bucket]
                if not bucket_trades:
                    continue
                weights = np.asarray([row["abs_weight_change"] for row in bucket_trades], dtype=float)
                ratios = np.asarray([row["participation_ratio"] for row in bucket_trades], dtype=float)
                p95_ratio = float(np.nanquantile(ratios, 0.95)) if np.isfinite(ratios).any() else np.nan
                rows.append(
                    {
                        "signal": signal,
                        "label": SIGNAL_LABELS.get(signal, signal),
                        "month": month,
                        "adv_bucket": bucket,
                        "n_traded": int(len(bucket_trades)),
                        "gross_weight_traded": float(weights.sum()),
                        "trade_weight_share": float(weights.sum() / total_trade) if total_trade else None,
                        "median_participation_at_aum": float(np.nanmedian(ratios) * aum_dollars),
                        "p95_participation_at_aum": float(p95_ratio * aum_dollars) if np.isfinite(p95_ratio) else None,
                        "capacity_at_adv_cap": float(adv_cap / p95_ratio) if np.isfinite(p95_ratio) and p95_ratio > 0 else None,
                    }
                )
            previous_weights = current_weights
            previous_meta = current_meta
    return pd.DataFrame(rows)


def _summarize(bucket_returns: pd.DataFrame, capacity_monthly: pd.DataFrame) -> pd.DataFrame:
    return_rows: list[dict[str, Any]] = []
    if not bucket_returns.empty:
        for (signal, adv_bucket), group in bucket_returns.groupby(["signal", "adv_bucket"], sort=True):
            stats = _nw_mean(group["high_low"])
            return_rows.append(
                {
                    "signal": signal,
                    "label": SIGNAL_LABELS.get(signal, signal),
                    "adv_bucket": adv_bucket,
                    "mean_monthly_high_low": stats["mean"],
                    "mean_annualized_high_low": float(stats["mean"] * 12) if stats["mean"] is not None else None,
                    "high_low_tstat_hac": stats["tstat"],
                    "return_months": stats["n"],
                    "mean_bucket_n": float(pd.to_numeric(group["n"], errors="coerce").mean()),
                    "mean_adv_dollars": float(pd.to_numeric(group["mean_adv_dollars"], errors="coerce").mean()),
                }
            )
    returns = pd.DataFrame(return_rows)

    trade_rows: list[dict[str, Any]] = []
    if not capacity_monthly.empty:
        for (signal, adv_bucket), group in capacity_monthly.groupby(["signal", "adv_bucket"], sort=True):
            cap = pd.to_numeric(group["capacity_at_adv_cap"], errors="coerce")
            trade_rows.append(
                {
                    "signal": signal,
                    "label": SIGNAL_LABELS.get(signal, signal),
                    "adv_bucket": adv_bucket,
                    "trade_months": int(group["month"].nunique()),
                    "mean_n_traded": float(pd.to_numeric(group["n_traded"], errors="coerce").mean()),
                    "mean_gross_weight_traded": float(pd.to_numeric(group["gross_weight_traded"], errors="coerce").mean()),
                    "mean_trade_weight_share": float(pd.to_numeric(group["trade_weight_share"], errors="coerce").mean()),
                    "median_p95_participation_at_aum": float(pd.to_numeric(group["p95_participation_at_aum"], errors="coerce").median()),
                    "median_capacity_at_adv_cap": float(cap.median()) if cap.notna().any() else None,
                    "p25_capacity_at_adv_cap": float(cap.quantile(0.25)) if cap.notna().any() else None,
                }
            )
    trades = pd.DataFrame(trade_rows)
    if returns.empty:
        out = trades
    elif trades.empty:
        out = returns
    else:
        out = returns.merge(trades, on=["signal", "label", "adv_bucket"], how="outer")
    if out.empty:
        return out
    out["adv_bucket_order"] = out["adv_bucket"].map({name: i for i, name in enumerate(ADV_BUCKETS)})
    return out.sort_values(["signal", "adv_bucket_order"]).drop(columns=["adv_bucket_order"])


def run_capacity_diagnostics(
    root: str | None = None,
    aum_millions: float = 100.0,
    adv_cap: float = 0.05,
    quantiles: int = 10,
    min_month_obs: int = 100,
    min_bucket_obs: int = 50,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "capacity-diagnostics")
    panel_path = _panel_file(paths)
    outputs = {
        "capacity_adv_returns": paths.outputs / "tables" / "capacity_adv_returns.parquet",
        "capacity_adv_monthly": paths.outputs / "tables" / "capacity_adv_monthly.parquet",
        "capacity_adv_summary": paths.outputs / "tables" / "capacity_adv_summary.parquet",
    }
    if not panel_path.exists():
        for path in outputs.values():
            write_parquet(pd.DataFrame(), path)
        manifest.update({"status": "missing_panel", "panel_path": str(panel_path), "outputs": {name: str(path) for name, path in outputs.items()}})
        clean_manifest = _clean(manifest)
        write_json(paths.manifests / "capacity_diagnostics_manifest.json", clean_manifest)
        return clean_manifest
    panel = _load_panel(paths)
    signals = _available_signals(panel)
    aum_dollars = float(aum_millions) * 1_000_000
    bucket_returns = _bucket_returns(panel, signals, quantiles=max(3, min(5, int(quantiles))), min_bucket_obs=int(min_bucket_obs))
    capacity_monthly = _capacity_monthly(panel, signals, quantiles=int(quantiles), min_month_obs=int(min_month_obs), aum_dollars=aum_dollars, adv_cap=float(adv_cap))
    summary = _summarize(bucket_returns, capacity_monthly)

    write_parquet(bucket_returns, outputs["capacity_adv_returns"])
    write_parquet(capacity_monthly, outputs["capacity_adv_monthly"])
    write_parquet(summary, outputs["capacity_adv_summary"])
    top = summary.dropna(subset=["median_capacity_at_adv_cap"]).sort_values("median_capacity_at_adv_cap", ascending=False).head(12) if not summary.empty and "median_capacity_at_adv_cap" in summary.columns else pd.DataFrame()
    manifest.update(
        {
            "status": "ok" if not summary.empty else "no_results",
            "panel_rows": int(len(panel)),
            "signals": signals,
            "aum_millions": float(aum_millions),
            "adv_cap": float(adv_cap),
            "quantiles": int(quantiles),
            "rows": {
                "capacity_adv_returns": int(len(bucket_returns)),
                "capacity_adv_monthly": int(len(capacity_monthly)),
                "capacity_adv_summary": int(len(summary)),
            },
            "top_capacity_cells": _clean(top.to_dict(orient="records")) if not top.empty else [],
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    clean_manifest = _clean(manifest)
    write_json(paths.manifests / "capacity_diagnostics_manifest.json", clean_manifest)
    return clean_manifest
