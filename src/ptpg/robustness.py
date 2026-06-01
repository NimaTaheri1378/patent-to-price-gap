from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


SIGNAL_LABELS = {
    "innovation_signal": "Innovation signal",
    "novelty_self": "Self novelty",
    "obsolescence_hazard": "Obsolescence hazard",
    "walk_lightgbm": "Walk-forward LightGBM",
}


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _load_panel(paths) -> pd.DataFrame:
    panel = pd.read_parquet(_panel_file(paths))
    panel["month"] = pd.to_datetime(panel["month"])
    panel["permno"] = panel["permno"].astype(str)
    panel["gvkey"] = panel["gvkey"].astype(str)
    for col in [
        "innovation_signal",
        "novelty_self",
        "obsolescence_hazard",
        "excess_next_ret",
        "me",
        "price",
        "mthvol",
        "patent_stock_count",
        "patent_stock_value",
        "rd_to_assets",
        "siccd",
    ]:
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    walk_path = paths.outputs / "predictions" / "walk_forward_predictions.parquet"
    if walk_path.exists():
        walk = pd.read_parquet(walk_path)
        walk["month"] = pd.to_datetime(walk["month"])
        walk = walk[walk["model"].eq("lightgbm")].copy()
        if not walk.empty:
            walk = walk.groupby(["gvkey", "permno", "month"], as_index=False)["prediction"].mean().rename(columns={"prediction": "walk_lightgbm"})
            panel = panel.merge(walk, on=["gvkey", "permno", "month"], how="left")
    if "walk_lightgbm" in panel:
        panel["walk_lightgbm"] = pd.to_numeric(panel["walk_lightgbm"], errors="coerce")
    panel["dollar_volume"] = pd.to_numeric(panel.get("price", np.nan), errors="coerce").abs() * pd.to_numeric(panel.get("mthvol", np.nan), errors="coerce")
    panel["sic2"] = pd.to_numeric(panel.get("siccd", np.nan), errors="coerce").floordiv(100).astype("Int64")
    return panel.sort_values(["permno", "month"])


def _nw_mean(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    y = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    if y.empty:
        return {"mean": None, "tstat": None, "n": 0}
    if len(y) < 3 or np.isclose(float(y.std(ddof=1)), 0.0):
        return {"mean": float(y.mean()), "tstat": None, "n": int(len(y))}
    fit = sm.OLS(y.to_numpy(), np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(y) - 1)})
    return {"mean": float(fit.params[0]), "tstat": float(fit.tvalues[0]), "n": int(len(y))}


def _sort_returns(frame: pd.DataFrame, signal: str, quantiles: int = 10) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    use = frame.dropna(subset=[signal, "excess_next_ret"]).copy()
    for month, g in use.groupby("month"):
        if len(g) < 50 or g[signal].nunique() < quantiles:
            continue
        try:
            g = g.copy()
            g["bucket"] = pd.qcut(g[signal].rank(method="first"), quantiles, labels=False) + 1
        except ValueError:
            continue
        means = g.groupby("bucket")["excess_next_ret"].mean()
        rows.append(
            {
                "month": month,
                "high_low": means.get(quantiles, np.nan) - means.get(1, np.nan),
                "high": means.get(quantiles, np.nan),
                "low": means.get(1, np.nan),
                "n": int(len(g)),
            }
        )
    return pd.DataFrame(rows)


def _industry_neutral_signal(panel: pd.DataFrame, signal: str) -> pd.Series:
    def neutralize(group: pd.Series) -> pd.Series:
        if group.nunique(dropna=True) < 5:
            return pd.Series(np.nan, index=group.index)
        ranked = group.rank(method="first", pct=True)
        return ranked - ranked.mean()

    return panel.groupby(["month", "sic2"], group_keys=False)[signal].transform(neutralize)


def _exclude_top_monthly(panel: pd.DataFrame, column: str, top_share: float = 0.01) -> pd.DataFrame:
    values = pd.to_numeric(panel[column], errors="coerce").fillna(0.0)

    def keep_not_top(group: pd.Series) -> pd.Series:
        if group.notna().sum() < 100:
            return pd.Series(True, index=group.index)
        pct_rank = group.rank(method="first", pct=True)
        return pct_rank <= 1.0 - top_share

    mask = values.groupby(panel["month"], group_keys=False).transform(keep_not_top).fillna(True)
    return panel[mask.astype(bool)]


def _signal_variants(panel: pd.DataFrame, signal: str) -> dict[str, pd.DataFrame]:
    variants: dict[str, pd.DataFrame] = {"all": panel}
    if "me" in panel:
        me_cut = panel.groupby("month")["me"].transform(lambda x: x.quantile(0.20))
        mask = (pd.to_numeric(panel["me"], errors="coerce") >= pd.to_numeric(me_cut, errors="coerce")).fillna(False)
        variants["nonmicrocap"] = panel[mask]
        variants["mega_cap_excluded"] = _exclude_top_monthly(panel, "me")
    if "dollar_volume" in panel:
        dv_cut = panel.groupby("month")["dollar_volume"].transform(lambda x: x.quantile(0.50))
        price_ok = (pd.to_numeric(panel["price"], errors="coerce").abs() >= 5).fillna(False) if "price" in panel else pd.Series(True, index=panel.index)
        mask = (pd.to_numeric(panel["dollar_volume"], errors="coerce") >= pd.to_numeric(dv_cut, errors="coerce")).fillna(False) & price_ok
        variants["liquid_price5"] = panel[mask]
    if "patent_stock_count" in panel:
        variants["patent_active"] = panel[pd.to_numeric(panel["patent_stock_count"], errors="coerce").fillna(0) > 0]
        variants["top_patent_stock_excluded"] = _exclude_top_monthly(panel, "patent_stock_count")
    if "patent_stock_value" in panel:
        variants["top_patent_value_excluded"] = _exclude_top_monthly(panel, "patent_stock_value")
    if "rd_to_assets" in panel:
        rd_cut = panel.groupby("month")["rd_to_assets"].transform(lambda x: x.quantile(0.50))
        mask = (pd.to_numeric(panel["rd_to_assets"], errors="coerce") >= pd.to_numeric(rd_cut, errors="coerce")).fillna(False)
        variants["high_rd"] = panel[mask]
    if "sic2" in panel:
        neutral = panel.copy()
        neutral[signal] = _industry_neutral_signal(neutral, signal)
        variants["industry_neutral"] = neutral
    for lag in [1, 2]:
        delayed = panel.copy()
        delayed[signal] = delayed.groupby("permno")[signal].shift(lag)
        variants[f"delay_{lag}m"] = delayed
    return variants


def _summary(monthly: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if monthly.empty:
        return pd.DataFrame(rows)
    for (signal, spec), g in monthly.groupby(["signal", "spec"]):
        stats = _nw_mean(g["high_low"])
        rows.append(
            {
                "signal": signal,
                "label": SIGNAL_LABELS.get(signal, signal.replace("_", " ")),
                "spec": spec,
                "mean_monthly": stats["mean"],
                "mean_annualized": float(stats["mean"] * 12) if stats["mean"] is not None else None,
                "tstat_hac": stats["tstat"],
                "n_months": stats["n"],
                "mean_n": float(g["n"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["signal", "spec"])


def _capacity(panel: pd.DataFrame, signals: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "dollar_volume" not in panel:
        return pd.DataFrame(), pd.DataFrame()
    work = panel.dropna(subset=["dollar_volume", "excess_next_ret"]).copy()
    work["liquidity_bucket"] = work.groupby("month")["dollar_volume"].transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=["low", "mid", "high"]) if len(x) >= 30 and x.nunique() >= 3 else pd.Series(np.nan, index=x.index)
    )
    rows: list[dict[str, Any]] = []
    for signal in signals:
        if signal not in work:
            continue
        for (bucket, month), g in work.dropna(subset=[signal, "liquidity_bucket"]).groupby(["liquidity_bucket", "month"], observed=True):
            if len(g) < 50 or g[signal].nunique() < 5:
                continue
            try:
                g = g.copy()
                g["sort_bucket"] = pd.qcut(g[signal].rank(method="first"), 5, labels=False) + 1
            except ValueError:
                continue
            means = g.groupby("sort_bucket")["excess_next_ret"].mean()
            rows.append({"signal": signal, "label": SIGNAL_LABELS.get(signal, signal), "liquidity_bucket": str(bucket), "month": month, "high_low": means.get(5, np.nan) - means.get(1, np.nan), "n": int(len(g))})
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        return monthly, pd.DataFrame()
    summary_rows = []
    for (signal, bucket), g in monthly.groupby(["signal", "liquidity_bucket"]):
        stats = _nw_mean(g["high_low"])
        summary_rows.append(
            {
                "signal": signal,
                "label": SIGNAL_LABELS.get(signal, signal),
                "liquidity_bucket": bucket,
                "mean_monthly": stats["mean"],
                "mean_annualized": float(stats["mean"] * 12) if stats["mean"] is not None else None,
                "tstat_hac": stats["tstat"],
                "n_months": stats["n"],
                "mean_n": float(g["n"].mean()),
            }
        )
    return monthly, pd.DataFrame(summary_rows).sort_values(["signal", "liquidity_bucket"])


def run_robustness_diagnostics(root: str | None = None) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "robustness-diagnostics")
    panel = _load_panel(paths)
    signals = [signal for signal in SIGNAL_LABELS if signal in panel and panel[signal].notna().sum() > 0]
    monthly_frames: list[pd.DataFrame] = []
    for signal in signals:
        for spec, frame in _signal_variants(panel, signal).items():
            monthly = _sort_returns(frame, signal)
            if monthly.empty:
                continue
            monthly["signal"] = signal
            monthly["label"] = SIGNAL_LABELS.get(signal, signal)
            monthly["spec"] = spec
            monthly_frames.append(monthly)
    monthly_out = pd.concat(monthly_frames, ignore_index=True) if monthly_frames else pd.DataFrame()
    summary_out = _summary(monthly_out)
    capacity_monthly, capacity_summary = _capacity(panel, signals)

    outputs = {
        "robustness_monthly": paths.outputs / "tables" / "robustness_monthly.parquet",
        "robustness_summary": paths.outputs / "tables" / "robustness_summary.parquet",
        "capacity_monthly": paths.outputs / "tables" / "capacity_monthly.parquet",
        "capacity_summary": paths.outputs / "tables" / "capacity_summary.parquet",
    }
    write_parquet(monthly_out, outputs["robustness_monthly"])
    write_parquet(summary_out, outputs["robustness_summary"])
    write_parquet(capacity_monthly, outputs["capacity_monthly"])
    write_parquet(capacity_summary, outputs["capacity_summary"])

    manifest.update(
        {
            "status": "ok" if not summary_out.empty else "no_results",
            "panel_rows": int(len(panel)),
            "signals": signals,
            "rows": {
                "robustness_monthly": int(len(monthly_out)),
                "robustness_summary": int(len(summary_out)),
                "capacity_monthly": int(len(capacity_monthly)),
                "capacity_summary": int(len(capacity_summary)),
            },
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "robustness_diagnostics_manifest.json", manifest)
    return manifest
