from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import read_dataset, write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


HORIZONS = (5, 20, 60)
PSEUDO_OFFSETS = (180, 365)

EVENT_SIGNAL_LABELS = {
    "grant_value_proxy": "Grant-value proxy",
    "innovation_signal": "Innovation signal",
    "novelty_self": "Self novelty",
    "novelty_market": "Market novelty",
    "crowding_local": "Local crowding",
    "obsolescence_hazard": "Obsolescence hazard",
    "embedding_grant_value": "Embedding grant value",
}


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _nw_summary(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    y = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    if y.empty:
        return {"mean": None, "se": None, "tstat": None, "n": 0}
    if len(y) < 3 or np.isclose(float(y.std(ddof=1)), 0.0):
        return {"mean": float(y.mean()), "se": None, "tstat": None, "n": int(len(y))}
    fit = sm.OLS(y.to_numpy(), np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(y) - 1)})
    return {"mean": float(fit.params[0]), "se": float(fit.bse[0]), "tstat": float(fit.tvalues[0]), "n": int(len(y))}


def _load_events(paths) -> pd.DataFrame:
    event_path = paths.processed / "event_panel.parquet"
    if not event_path.exists():
        return pd.DataFrame()
    events = pd.read_parquet(event_path)
    if events.empty:
        return events
    events["grantdate"] = pd.to_datetime(events["grantdate"], errors="coerce")
    events["month"] = events["grantdate"].dt.to_period("M").dt.to_timestamp("M")
    events["gvkey"] = events["gvkey"].astype(str)
    events["permno"] = pd.to_numeric(events["permno"], errors="coerce")
    for col in ["grant_value_proxy", *[f"ret_{h}d" for h in HORIZONS]]:
        if col in events.columns:
            events[col] = pd.to_numeric(events[col], errors="coerce")
    return events.dropna(subset=["grantdate", "month", "gvkey", "permno"]).copy()


def _load_panel_signals(paths) -> pd.DataFrame:
    panel_path = _panel_file(paths)
    if not panel_path.exists():
        return pd.DataFrame()
    panel = pd.read_parquet(panel_path)
    if panel.empty or "month" not in panel.columns:
        return pd.DataFrame()
    panel["month"] = pd.to_datetime(panel["month"])
    panel["gvkey"] = panel["gvkey"].astype(str)
    panel["permno"] = pd.to_numeric(panel["permno"], errors="coerce")
    keep = [c for c in ["gvkey", "permno", "month", *EVENT_SIGNAL_LABELS] if c in panel.columns]
    panel = panel[keep].copy()
    for col in [c for c in EVENT_SIGNAL_LABELS if c in panel.columns]:
        panel[col] = pd.to_numeric(panel[col], errors="coerce")
    return panel.dropna(subset=["gvkey", "permno", "month"]).drop_duplicates(["gvkey", "permno", "month"])


def _event_signal_panel(events: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events
    out = events.copy()
    if not panel.empty and {"gvkey", "permno", "month"}.issubset(panel.columns):
        out = out.merge(panel, on=["gvkey", "permno", "month"], how="left", suffixes=("", "_panel"))
    if "grant_value_proxy_panel" in out.columns and "grant_value_proxy" in out.columns:
        out = out.drop(columns=["grant_value_proxy_panel"])
    for col in EVENT_SIGNAL_LABELS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _daily_groups(paths) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    daily = read_dataset(paths.root, "crsp_daily")
    need = [c for c in ["permno", "dlycaldt", "dlyret"] if c in daily.columns]
    daily = daily[need].copy()
    if not {"permno", "dlycaldt", "dlyret"}.issubset(daily.columns):
        return {}
    daily["permno"] = pd.to_numeric(daily["permno"], errors="coerce")
    daily["date"] = pd.to_datetime(daily["dlycaldt"], errors="coerce")
    daily["dlyret"] = pd.to_numeric(daily["dlyret"], errors="coerce").fillna(0.0)
    daily = daily.dropna(subset=["permno", "date"]).copy()
    daily["permno"] = daily["permno"].astype("int64")
    groups: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for permno, group in daily.groupby("permno", sort=False):
        ordered = group.sort_values("date")
        groups[int(permno)] = (ordered["date"].to_numpy(dtype="datetime64[ns]"), ordered["dlyret"].to_numpy(dtype=float))
    return groups


def _forward_compound(dates: np.ndarray, returns: np.ndarray, anchor: pd.Timestamp, horizon: int) -> float:
    if pd.isna(anchor):
        return np.nan
    pos = np.searchsorted(dates, np.datetime64(anchor), side="right")
    sample = returns[pos : pos + horizon]
    if len(sample) < min(horizon, 5):
        return np.nan
    return float(np.prod(1.0 + sample) - 1.0)


def _event_timing_placebos(paths, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if events.empty:
        return pd.DataFrame(), pd.DataFrame()
    daily = _daily_groups(paths)
    rows: list[dict[str, Any]] = []
    for row in events.itertuples(index=False):
        arrays = daily.get(int(row.permno))
        rec: dict[str, Any] = {
            "patnum": getattr(row, "patnum", None),
            "gvkey": row.gvkey,
            "permno": int(row.permno),
            "grantdate": row.grantdate,
            "month": row.month,
        }
        for horizon in HORIZONS:
            rec[f"actual_ret_{horizon}d"] = getattr(row, f"ret_{horizon}d", np.nan)
            for offset in PSEUDO_OFFSETS:
                rec[f"lag_{offset}d_ret_{horizon}d"] = (
                    _forward_compound(arrays[0], arrays[1], row.grantdate - pd.Timedelta(days=offset), horizon) if arrays is not None else np.nan
                )
        rows.append(rec)
    event_returns = pd.DataFrame(rows)
    if event_returns.empty:
        return event_returns, pd.DataFrame()

    monthly_rows: list[dict[str, Any]] = []
    for month, group in event_returns.groupby("month"):
        for horizon in HORIZONS:
            actual = pd.to_numeric(group[f"actual_ret_{horizon}d"], errors="coerce")
            monthly_rows.append({"month": month, "horizon": f"{horizon}d", "window": "actual", "return": float(actual.mean()), "n": int(actual.notna().sum())})
            for offset in PSEUDO_OFFSETS:
                fake = pd.to_numeric(group[f"lag_{offset}d_ret_{horizon}d"], errors="coerce")
                label = f"lag_{offset}d"
                monthly_rows.append({"month": month, "horizon": f"{horizon}d", "window": label, "return": float(fake.mean()), "n": int(fake.notna().sum())})
                both = pd.concat([actual.rename("actual"), fake.rename("fake")], axis=1).dropna()
                if not both.empty:
                    monthly_rows.append(
                        {
                            "month": month,
                            "horizon": f"{horizon}d",
                            "window": f"actual_minus_{label}",
                            "return": float((both["actual"] - both["fake"]).mean()),
                            "n": int(len(both)),
                        }
                    )
    monthly = pd.DataFrame(monthly_rows)
    if monthly.empty:
        return event_returns, monthly
    summary_rows: list[dict[str, Any]] = []
    for (horizon, window), group in monthly.groupby(["horizon", "window"]):
        stats = _nw_summary(group["return"])
        summary_rows.append(
            {
                "horizon": horizon,
                "window": window,
                "mean_return": stats["mean"],
                "tstat_hac": stats["tstat"],
                "n_months": stats["n"],
                "mean_events_per_month": float(group["n"].mean()),
            }
        )
    return event_returns, pd.DataFrame(summary_rows).sort_values(["horizon", "window"])


def _within_firm_event_slopes(events: pd.DataFrame, min_firm_events: int, min_month_obs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if events.empty:
        return pd.DataFrame(), pd.DataFrame()
    signals = [c for c in EVENT_SIGNAL_LABELS if c in events.columns and events[c].notna().sum() > 0]
    rows: list[dict[str, Any]] = []
    for signal in signals:
        base = events[["month", "gvkey", signal, *[f"ret_{h}d" for h in HORIZONS if f"ret_{h}d" in events.columns]]].copy()
        firm_count = base.groupby("gvkey")[signal].transform("count")
        base = base[firm_count >= min_firm_events].copy()
        if base.empty:
            continue
        signal_mean = base.groupby("gvkey")[signal].transform("mean")
        signal_std = base.groupby("gvkey")[signal].transform("std").replace(0, np.nan)
        base["signal_within_z"] = (pd.to_numeric(base[signal], errors="coerce") - signal_mean) / signal_std
        for horizon in HORIZONS:
            ret_col = f"ret_{horizon}d"
            if ret_col not in base.columns:
                continue
            ret_mean = base.groupby("gvkey")[ret_col].transform("mean")
            base["ret_within"] = pd.to_numeric(base[ret_col], errors="coerce") - ret_mean
            for month, group in base.dropna(subset=["signal_within_z", "ret_within"]).groupby("month"):
                if len(group) < min_month_obs or group["signal_within_z"].nunique() < 5:
                    continue
                try:
                    fit = sm.OLS(
                        group["ret_within"].astype(float),
                        sm.add_constant(group[["signal_within_z"]].astype(float), has_constant="add"),
                    ).fit()
                except Exception:
                    continue
                rows.append(
                    {
                        "month": month,
                        "signal": signal,
                        "label": EVENT_SIGNAL_LABELS.get(signal, signal),
                        "horizon": f"{horizon}d",
                        "slope": float(fit.params.get("signal_within_z", np.nan)),
                        "n": int(len(group)),
                        "r2": float(fit.rsquared),
                    }
                )
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        return monthly, pd.DataFrame()
    summary_rows: list[dict[str, Any]] = []
    for (signal, horizon), group in monthly.groupby(["signal", "horizon"]):
        stats = _nw_summary(group["slope"])
        summary_rows.append(
            {
                "signal": signal,
                "label": EVENT_SIGNAL_LABELS.get(signal, signal),
                "horizon": horizon,
                "mean_slope": stats["mean"],
                "tstat_hac": stats["tstat"],
                "n_months": stats["n"],
                "mean_events_per_month": float(group["n"].mean()),
                "mean_r2": float(group["r2"].mean()),
            }
        )
    return monthly, pd.DataFrame(summary_rows).sort_values(["signal", "horizon"])


def run_event_validation(
    root: str | None = None,
    min_firm_events: int = 4,
    min_month_obs: int = 40,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "event-validation")
    events = _load_events(paths)
    panel = _load_panel_signals(paths)
    event_signals = _event_signal_panel(events, panel)
    placebo_returns, placebo_summary = _event_timing_placebos(paths, event_signals)
    within_monthly, within_summary = _within_firm_event_slopes(event_signals, min_firm_events=min_firm_events, min_month_obs=min_month_obs)

    table_dir = paths.outputs / "tables"
    outputs = {
        "event_timing_placebo_returns": table_dir / "event_timing_placebo_returns.parquet",
        "event_timing_placebo_summary": table_dir / "event_timing_placebo_summary.parquet",
        "event_within_firm_monthly": table_dir / "event_within_firm_monthly.parquet",
        "event_within_firm_summary": table_dir / "event_within_firm_summary.parquet",
    }
    frames = {
        "event_timing_placebo_returns": placebo_returns,
        "event_timing_placebo_summary": placebo_summary,
        "event_within_firm_monthly": within_monthly,
        "event_within_firm_summary": within_summary,
    }
    for name, frame in frames.items():
        write_parquet(frame, outputs[name])

    manifest.update(
        {
            "status": "ok" if any(not frame.empty for frame in frames.values()) else "no_results",
            "event_rows": int(len(events)),
            "event_signal_rows": int(len(event_signals)),
            "available_signals": [c for c in EVENT_SIGNAL_LABELS if c in event_signals.columns and event_signals[c].notna().sum() > 0],
            "pseudo_offsets_days": [int(x) for x in PSEUDO_OFFSETS],
            "min_firm_events": int(min_firm_events),
            "min_month_obs": int(min_month_obs),
            "rows": {name: int(len(frame)) for name, frame in frames.items()},
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "event_validation_manifest.json", manifest)
    return manifest
