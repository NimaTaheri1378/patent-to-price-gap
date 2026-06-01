from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .empirical_extensions import SIGNAL_CANDIDATES
from .manifest import base_manifest, write_json
from .paths import load_paths


CHANNEL_DEFINITIONS = {
    "high_rd": {
        "source": "rd_to_assets",
        "label": "High R&D intensity",
        "score_label": "R&D intensity",
        "orientation": 1.0,
    },
    "low_analyst_coverage": {
        "source": "analyst_coverage",
        "label": "Low analyst coverage",
        "score_label": "Negative analyst coverage",
        "orientation": -1.0,
    },
    "high_analyst_dispersion": {
        "source": "analyst_dispersion",
        "label": "High analyst dispersion",
        "score_label": "Analyst dispersion",
        "orientation": 1.0,
    },
    "high_intangible_gap": {
        "source": "intangible_gap_proxy",
        "label": "High patent-accounting gap",
        "score_label": "Patent-accounting gap",
        "orientation": 1.0,
    },
}

CORE_SIGNALS = [
    "novelty_self",
    "novelty_market",
    "crowding_local",
    "obsolescence_hazard",
    "embedding_grant_value",
    "innovation_signal",
    "innovation_signal_wrds_proxy",
    "patent_set_pred",
]


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _load_panel(paths) -> pd.DataFrame:
    if not _panel_file(paths).exists():
        return pd.DataFrame()
    panel = pd.read_parquet(_panel_file(paths))
    if "month" not in panel.columns:
        return pd.DataFrame()
    panel = panel.copy()
    panel["month"] = pd.to_datetime(panel["month"], errors="coerce")
    if "permno" in panel:
        panel["permno"] = panel["permno"].astype(str)
    if "gvkey" in panel:
        panel["gvkey"] = panel["gvkey"].astype(str)
    pred_path = paths.outputs / "predictions" / "patent_set_predictions.parquet"
    if pred_path.exists():
        pred = pd.read_parquet(pred_path)
        if {"gvkey", "permno", "month", "patent_set_pred"}.issubset(pred.columns):
            pred = pred.copy()
            pred["gvkey"] = pred["gvkey"].astype(str)
            pred["permno"] = pred["permno"].astype(str)
            pred["month"] = pd.to_datetime(pred["month"], errors="coerce")
            pred = pred.groupby(["gvkey", "permno", "month"], as_index=False)["patent_set_pred"].mean()
            panel = panel.merge(pred, on=["gvkey", "permno", "month"], how="left")
    for col in [*CORE_SIGNALS, *[d["source"] for d in CHANNEL_DEFINITIONS.values()], "excess_next_ret"]:
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    return panel.dropna(subset=["month"]).sort_values(["month", "permno" if "permno" in panel else "gvkey"])


def _available_signals(panel: pd.DataFrame) -> list[str]:
    return [signal for signal in CORE_SIGNALS if signal in panel.columns and panel[signal].notna().sum() > 0]


def _channel_scores(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    out = panel.copy()
    labels: dict[str, str] = {}
    for channel, meta in CHANNEL_DEFINITIONS.items():
        source = str(meta["source"])
        if source not in out.columns or out[source].notna().sum() == 0:
            continue
        score = pd.to_numeric(out[source], errors="coerce") * float(meta["orientation"])
        out[f"channel_score_{channel}"] = score
        labels[channel] = str(meta["label"])
    return out, labels


def _nw_mean(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    y = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if y.empty:
        return {"mean": None, "tstat": None, "n": 0}
    if len(y) < 3 or np.isclose(float(y.std(ddof=1)), 0.0):
        return {"mean": float(y.mean()), "tstat": None, "n": int(len(y))}
    fit = sm.OLS(y.to_numpy(), np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(y) - 1)})
    return {"mean": float(fit.params[0]), "tstat": float(fit.tvalues[0]), "n": int(len(y))}


def _zscore(values: pd.Series) -> pd.Series:
    x = pd.to_numeric(values, errors="coerce")
    std = x.std(ddof=0)
    if pd.isna(std) or std <= 0:
        return pd.Series(np.nan, index=values.index)
    return (x - x.mean()) / std


def _channel_sorts(
    panel: pd.DataFrame,
    signals: list[str],
    channels: dict[str, str],
    min_month_obs: int,
    quantiles: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    use = panel.dropna(subset=["excess_next_ret"]).copy()
    for channel, channel_label in channels.items():
        score_col = f"channel_score_{channel}"
        for signal in signals:
            for month, month_frame in use.dropna(subset=[signal, score_col]).groupby("month"):
                if len(month_frame) < 2 * min_month_obs:
                    continue
                cutoff = pd.to_numeric(month_frame[score_col], errors="coerce").median()
                month_frame = month_frame.copy()
                month_frame["channel_bucket"] = np.where(pd.to_numeric(month_frame[score_col], errors="coerce") >= cutoff, "high", "low")
                for bucket, group in month_frame.groupby("channel_bucket"):
                    if len(group) < min_month_obs or group[signal].nunique(dropna=True) < quantiles:
                        continue
                    try:
                        group = group.copy()
                        group["signal_bucket"] = pd.qcut(group[signal].rank(method="first"), quantiles, labels=False) + 1
                    except ValueError:
                        continue
                    means = group.groupby("signal_bucket")["excess_next_ret"].mean()
                    if 1 not in means.index or quantiles not in means.index:
                        continue
                    rows.append(
                        {
                            "month": month,
                            "channel": channel,
                            "channel_label": channel_label,
                            "channel_bucket": str(bucket),
                            "signal": signal,
                            "signal_label": SIGNAL_CANDIDATES.get(signal, signal.replace("_", " ")),
                            "low": means.get(1, np.nan),
                            "high": means.get(quantiles, np.nan),
                            "high_low": means.get(quantiles, np.nan) - means.get(1, np.nan),
                            "n": int(len(group)),
                        }
                    )
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        return monthly, pd.DataFrame(), pd.DataFrame()
    summary_rows = []
    for (signal, channel, bucket), group in monthly.groupby(["signal", "channel", "channel_bucket"], sort=True):
        stats = _nw_mean(group["high_low"])
        summary_rows.append(
            {
                "signal": signal,
                "signal_label": group["signal_label"].iloc[0],
                "channel": channel,
                "channel_label": group["channel_label"].iloc[0],
                "channel_bucket": bucket,
                "mean_monthly": stats["mean"],
                "mean_annualized": float(stats["mean"] * 12) if stats["mean"] is not None else None,
                "tstat_hac": stats["tstat"],
                "n_months": stats["n"],
                "mean_n": float(group["n"].mean()),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(["channel", "signal", "channel_bucket"])

    spread_rows = []
    for (signal, channel), group in monthly.groupby(["signal", "channel"], sort=True):
        pivot = group.pivot_table(index="month", columns="channel_bucket", values="high_low", aggfunc="mean")
        if not {"high", "low"}.issubset(pivot.columns):
            continue
        diff = pivot["high"] - pivot["low"]
        stats = _nw_mean(diff)
        spread_rows.append(
            {
                "signal": signal,
                "signal_label": group["signal_label"].iloc[0],
                "channel": channel,
                "channel_label": group["channel_label"].iloc[0],
                "diff_monthly": stats["mean"],
                "diff_annualized": float(stats["mean"] * 12) if stats["mean"] is not None else None,
                "diff_tstat_hac": stats["tstat"],
                "n_months": stats["n"],
                "mean_high_bucket": float(pivot["high"].mean() * 12),
                "mean_low_bucket": float(pivot["low"].mean() * 12),
            }
        )
    spreads = pd.DataFrame(spread_rows).sort_values("diff_annualized", ascending=False) if spread_rows else pd.DataFrame()
    return monthly, summary, spreads


def _channel_interactions(
    panel: pd.DataFrame,
    signals: list[str],
    channels: dict[str, str],
    min_month_obs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    use = panel.dropna(subset=["excess_next_ret"]).copy()
    for channel, channel_label in channels.items():
        score_col = f"channel_score_{channel}"
        for signal in signals:
            needed = ["month", "excess_next_ret", signal, score_col]
            for month, group in use[needed].dropna().groupby("month"):
                if len(group) < max(min_month_obs, 80) or group[signal].nunique() < 5 or group[score_col].nunique() < 2:
                    continue
                work = group.copy()
                work["signal_z"] = _zscore(work[signal])
                work["channel_z"] = _zscore(work[score_col])
                work["signal_x_channel"] = work["signal_z"] * work["channel_z"]
                reg = work[["excess_next_ret", "signal_z", "channel_z", "signal_x_channel"]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(reg) < max(min_month_obs, 80):
                    continue
                try:
                    fit = sm.OLS(
                        reg["excess_next_ret"].astype(float),
                        sm.add_constant(reg[["signal_z", "channel_z", "signal_x_channel"]].astype(float), has_constant="add"),
                    ).fit()
                except Exception:
                    continue
                for term, coef in fit.params.items():
                    rows.append(
                        {
                            "month": month,
                            "signal": signal,
                            "signal_label": SIGNAL_CANDIDATES.get(signal, signal.replace("_", " ")),
                            "channel": channel,
                            "channel_label": channel_label,
                            "term": term,
                            "coef": float(coef),
                            "n": int(len(reg)),
                            "rsq": float(fit.rsquared),
                        }
                    )
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        return monthly, pd.DataFrame()
    summary_rows = []
    for (signal, channel, term), group in monthly.groupby(["signal", "channel", "term"], sort=True):
        stats = _nw_mean(group["coef"])
        summary_rows.append(
            {
                "signal": signal,
                "signal_label": group["signal_label"].iloc[0],
                "channel": channel,
                "channel_label": group["channel_label"].iloc[0],
                "term": term,
                "mean_coef": stats["mean"],
                "annualized_coef": float(stats["mean"] * 12) if stats["mean"] is not None else None,
                "tstat_hac": stats["tstat"],
                "n_months": stats["n"],
                "mean_n": float(group["n"].mean()),
                "mean_rsq": float(group["rsq"].mean()),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(["channel", "signal", "term"])
    return monthly, summary


def run_channel_diagnostics(
    root: str | None = None,
    min_month_obs: int = 40,
    quantiles: int = 5,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "channel-diagnostics")
    panel = _load_panel(paths)
    outputs = {
        "channel_sort_monthly": paths.outputs / "tables" / "channel_sort_monthly.parquet",
        "channel_sort_summary": paths.outputs / "tables" / "channel_sort_summary.parquet",
        "channel_spread_summary": paths.outputs / "tables" / "channel_spread_summary.parquet",
        "channel_interaction_monthly": paths.outputs / "tables" / "channel_interaction_monthly.parquet",
        "channel_interaction_summary": paths.outputs / "tables" / "channel_interaction_summary.parquet",
    }
    if panel.empty:
        for path in outputs.values():
            write_parquet(pd.DataFrame(), path)
        manifest.update({"status": "missing_panel", "panel_rows": 0, "outputs": {name: str(path) for name, path in outputs.items()}})
        write_json(paths.manifests / "channel_diagnostics_manifest.json", manifest)
        return manifest
    panel, channels = _channel_scores(panel)
    signals = _available_signals(panel)
    if not signals or not channels:
        for path in outputs.values():
            write_parquet(pd.DataFrame(), path)
        manifest.update(
            {
                "status": "missing_inputs",
                "panel_rows": int(len(panel)),
                "signals": signals,
                "channels": channels,
                "outputs": {name: str(path) for name, path in outputs.items()},
            }
        )
        write_json(paths.manifests / "channel_diagnostics_manifest.json", manifest)
        return manifest

    sort_monthly, sort_summary, spread_summary = _channel_sorts(panel, signals, channels, min_month_obs, quantiles)
    interaction_monthly, interaction_summary = _channel_interactions(panel, signals, channels, min_month_obs)
    frames = {
        "channel_sort_monthly": sort_monthly,
        "channel_sort_summary": sort_summary,
        "channel_spread_summary": spread_summary,
        "channel_interaction_monthly": interaction_monthly,
        "channel_interaction_summary": interaction_summary,
    }
    for name, frame in frames.items():
        write_parquet(frame, outputs[name])
    top_spreads = []
    if not spread_summary.empty:
        top_spreads = spread_summary.sort_values("diff_annualized", key=lambda x: x.abs(), ascending=False).head(12).to_dict(orient="records")
    manifest.update(
        {
            "status": "ok" if any(not frame.empty for frame in frames.values()) else "no_results",
            "panel_rows": int(len(panel)),
            "signals": signals,
            "channels": channels,
            "min_month_obs": int(min_month_obs),
            "quantiles": int(quantiles),
            "rows": {name: int(len(frame)) for name, frame in frames.items()},
            "top_spreads": top_spreads,
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "channel_diagnostics_manifest.json", manifest)
    return manifest
