from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import read_dataset, write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


HORIZONS = (5, 20, 60)


def _norm_patnum(values: pd.Series) -> pd.Series:
    out = values.astype(str).str.replace(r"\D", "", regex=True).str.lstrip("0")
    return out.mask(out == "")


def _first_cpc_section(values: pd.Series) -> pd.Series:
    out = values.fillna("").astype(str).str.extract(r"\b([A-HY])\d", expand=False)
    return out.fillna("unknown")


def _nw_summary(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    y = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    if y.empty:
        return {"mean": None, "se": None, "tstat": None, "n": 0}
    if len(y) < 3 or np.isclose(float(y.std(ddof=1)), 0.0):
        return {"mean": float(y.mean()), "se": None, "tstat": None, "n": int(len(y))}
    fit = sm.OLS(y.to_numpy(), np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(y) - 1)})
    return {"mean": float(fit.params[0]), "se": float(fit.bse[0]), "tstat": float(fit.tvalues[0]), "n": int(len(y))}


def _zscore_by_group(frame: pd.DataFrame, col: str, by: str) -> pd.Series:
    values = pd.to_numeric(frame[col], errors="coerce")
    grouped = values.groupby(frame[by])
    mean = grouped.transform("mean")
    std = grouped.transform("std").replace(0, np.nan)
    return (values - mean) / std


def _load_linked_patent_pendency(paths) -> tuple[pd.DataFrame, dict[str, Any]]:
    meta = read_dataset(paths.root, "patents_meta")
    link = read_dataset(paths.root, "patents_gvkey_linking")
    meta_cols = [c for c in ["patnum", "ptype", "grantdate", "appldate", "backward_cites", "forward_cites"] if c in meta.columns]
    link_cols = [c for c in ["patnum", "gvkey", "wrds_score", "initial_assign", "subsidiary_flag"] if c in link.columns]
    meta = meta[meta_cols].copy()
    link = link[link_cols].copy()
    meta["patnum_norm"] = _norm_patnum(meta["patnum"])
    link["patnum_norm"] = _norm_patnum(link["patnum"])
    meta = meta.dropna(subset=["patnum_norm"]).drop_duplicates("patnum_norm")
    link = link.dropna(subset=["patnum_norm", "gvkey"]).drop_duplicates(["patnum_norm", "gvkey"])
    linked = link.merge(meta.drop(columns=["patnum"]), on="patnum_norm", how="inner")
    linked["gvkey"] = linked["gvkey"].astype(str)
    linked["grantdate"] = pd.to_datetime(linked["grantdate"], errors="coerce")
    linked["appldate"] = pd.to_datetime(linked["appldate"], errors="coerce")
    linked = linked.dropna(subset=["grantdate", "appldate"]).copy()
    linked["pendency_days"] = (linked["grantdate"] - linked["appldate"]).dt.days
    linked = linked[(linked["pendency_days"] > 0) & (linked["pendency_days"] <= 365 * 25)].copy()
    linked["appl_year"] = linked["appldate"].dt.year
    linked["grant_year"] = linked["grantdate"].dt.year
    linked["ptype"] = linked.get("ptype", pd.Series("unknown", index=linked.index)).fillna("unknown").astype(str).str.lower()
    linked["cpc_section"] = "unknown"

    publication_cols: list[str] = []
    text_path = paths.root / "data" / "interim" / "patent_text.parquet"
    if text_path.exists():
        text = pd.read_parquet(text_path)
        publication_cols = [c for c in text.columns if ("pub" in c.lower() and "date" in c.lower()) or "publication" in c.lower()]
        if "cpc_group" in text.columns:
            text = text[[c for c in ["patnum", "cpc_group", *publication_cols] if c in text.columns]].copy()
            text["patnum_norm"] = _norm_patnum(text["patnum"])
            text = text.dropna(subset=["patnum_norm"]).drop_duplicates("patnum_norm")
            linked = linked.merge(text[["patnum_norm", "cpc_group"]], on="patnum_norm", how="left")
            linked["cpc_section"] = _first_cpc_section(linked["cpc_group"])

    linked["queue_cell"] = linked["ptype"] + "|" + linked["cpc_section"] + "|" + linked["appl_year"].astype(str)
    cell = linked.groupby("queue_cell", as_index=False).agg(cell_pendency_sum=("pendency_days", "sum"), cell_pendency_count=("pendency_days", "size"))
    firm_cell = linked.groupby(["queue_cell", "gvkey"], as_index=False).agg(firm_cell_pendency_sum=("pendency_days", "sum"), firm_cell_pendency_count=("pendency_days", "size"))
    linked = linked.merge(cell, on="queue_cell", how="left").merge(firm_cell, on=["queue_cell", "gvkey"], how="left")
    denom = linked["cell_pendency_count"] - linked["firm_cell_pendency_count"]
    numer = linked["cell_pendency_sum"] - linked["firm_cell_pendency_sum"]
    cell_mean = linked["cell_pendency_sum"] / linked["cell_pendency_count"].replace(0, np.nan)
    linked["queue_pendency_lfo_days"] = np.where(denom > 0, numer / denom.replace(0, np.nan), cell_mean)
    linked["pendency_residual_days"] = linked["pendency_days"] - linked["queue_pendency_lfo_days"]
    linked["queue_cell_count"] = linked["cell_pendency_count"]
    meta_info = {
        "publication_candidate_columns": publication_cols,
        "publication_date_available": bool(publication_cols),
        "linked_patent_rows": int(len(linked)),
        "queue_cell_count": int(linked["queue_cell"].nunique()),
    }
    return linked, meta_info


def _queue_feasibility(linked: pd.DataFrame, meta_info: dict[str, Any]) -> pd.DataFrame:
    rows = [
        {
            "check": "publication_stage_date",
            "status": "available" if meta_info.get("publication_date_available") else "missing",
            "n": int(len(meta_info.get("publication_candidate_columns", []))),
            "detail": ",".join(meta_info.get("publication_candidate_columns", [])) if meta_info.get("publication_candidate_columns") else "No publication-date field detected in WRDS/PatentsView-derived inputs.",
        },
        {
            "check": "application_grant_pendency",
            "status": "available" if len(linked) else "missing",
            "n": int(len(linked)),
            "detail": "Grant date and application date support pendency/backlog diagnostics.",
        },
        {
            "check": "leave_one_firm_queue_cells",
            "status": "available" if linked["queue_pendency_lfo_days"].notna().any() else "missing",
            "n": int(linked["queue_cell"].nunique()),
            "detail": "Queue cells use ptype x CPC section x application year, leave-one-firm-out.",
        },
    ]
    return pd.DataFrame(rows)


def _queue_cell_summary(linked: pd.DataFrame) -> pd.DataFrame:
    summary = (
        linked.groupby(["ptype", "cpc_section", "appl_year"], as_index=False)
        .agg(
            patents=("patnum_norm", "nunique"),
            firms=("gvkey", "nunique"),
            mean_pendency_days=("pendency_days", "mean"),
            median_pendency_days=("pendency_days", "median"),
            p90_pendency_days=("pendency_days", lambda x: float(pd.to_numeric(x, errors="coerce").quantile(0.90))),
            mean_queue_lfo_days=("queue_pendency_lfo_days", "mean"),
        )
        .sort_values(["patents", "firms"], ascending=False)
    )
    return summary


def _queue_first_stage(linked: pd.DataFrame) -> pd.DataFrame:
    use = linked[["pendency_days", "queue_pendency_lfo_days", "appl_year", "queue_cell_count"]].dropna().copy()
    use = use[use["queue_cell_count"] >= 20].copy()
    if len(use) < 30:
        return pd.DataFrame(columns=["spec", "coef", "tstat", "rsq", "n", "spearman_corr"])
    use["actual_z"] = _zscore_by_group(use, "pendency_days", "appl_year")
    use["queue_z"] = _zscore_by_group(use, "queue_pendency_lfo_days", "appl_year")
    reg = use[["actual_z", "queue_z"]].replace([np.inf, -np.inf], np.nan).dropna()
    spec = "actual_pendency_on_leave_one_firm_queue_pendency"
    if len(reg) < 30 or reg["queue_z"].nunique() < 5:
        raw = use[["pendency_days", "queue_pendency_lfo_days"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
        raw["actual_z"] = (np.log1p(raw["pendency_days"]) - np.log1p(raw["pendency_days"]).mean()) / np.log1p(raw["pendency_days"]).std(ddof=0)
        raw["queue_z"] = (np.log1p(raw["queue_pendency_lfo_days"]) - np.log1p(raw["queue_pendency_lfo_days"]).mean()) / np.log1p(raw["queue_pendency_lfo_days"]).std(ddof=0)
        reg = raw[["actual_z", "queue_z"]].replace([np.inf, -np.inf], np.nan).dropna()
        spec = "actual_log_pendency_on_leave_one_firm_queue_log_pendency"
    if len(reg) < 30 or reg["queue_z"].nunique() < 5:
        return pd.DataFrame(columns=["spec", "coef", "tstat", "rsq", "n", "spearman_corr"])
    fit = sm.OLS(reg["actual_z"].astype(float), sm.add_constant(reg[["queue_z"]].astype(float), has_constant="add")).fit(cov_type="HC1")
    return pd.DataFrame(
        [
            {
                "spec": spec,
                "coef": float(fit.params["queue_z"]),
                "tstat": float(fit.tvalues["queue_z"]),
                "rsq": float(fit.rsquared),
                "n": int(len(reg)),
                "spearman_corr": float(reg["actual_z"].corr(reg["queue_z"], method="spearman")),
            }
        ]
    )


def _load_events(paths) -> pd.DataFrame:
    event_path = paths.processed / "event_panel.parquet"
    if not event_path.exists():
        return pd.DataFrame()
    events = pd.read_parquet(event_path)
    if events.empty:
        return events
    events["patnum_norm"] = _norm_patnum(events["patnum"])
    events["gvkey"] = events["gvkey"].astype(str)
    events["grantdate"] = pd.to_datetime(events["grantdate"], errors="coerce")
    events["month"] = events["grantdate"].dt.to_period("M").dt.to_timestamp("M")
    return events


def _event_queue_sorts(events: pd.DataFrame, linked: pd.DataFrame, min_month_obs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if events.empty:
        empty = pd.DataFrame(columns=["partition_var", "horizon", "month", "high_low", "n"])
        return empty, pd.DataFrame(columns=["partition_var", "horizon", "mean_high_low", "tstat_hac", "n_months"])
    keep = ["patnum_norm", "gvkey", "pendency_days", "queue_pendency_lfo_days", "pendency_residual_days", "cpc_section", "ptype"]
    event = events.merge(linked[keep].drop_duplicates(["patnum_norm", "gvkey"]), on=["patnum_norm", "gvkey"], how="left")
    partitions = [c for c in ["queue_pendency_lfo_days", "pendency_residual_days", "pendency_days"] if c in event.columns]
    horizons = [f"ret_{h}d" for h in HORIZONS if f"ret_{h}d" in event.columns]
    rows: list[dict[str, Any]] = []
    for partition in partitions:
        for month, group in event.dropna(subset=[partition]).groupby("month"):
            if len(group) < min_month_obs or group[partition].nunique() < 3:
                continue
            group = group.copy()
            try:
                group["tercile"] = pd.qcut(pd.to_numeric(group[partition], errors="coerce").rank(method="first"), 3, labels=False) + 1
            except ValueError:
                continue
            for horizon in horizons:
                means = group.dropna(subset=[horizon]).groupby("tercile")[horizon].mean()
                if 1 in means.index and 3 in means.index:
                    rows.append(
                        {
                            "partition_var": partition,
                            "horizon": horizon,
                            "month": month,
                            "low": means.get(1, np.nan),
                            "high": means.get(3, np.nan),
                            "high_low": means.get(3, np.nan) - means.get(1, np.nan),
                            "n": int(group[horizon].notna().sum()),
                        }
                    )
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        return monthly, pd.DataFrame(columns=["partition_var", "horizon", "mean_high_low", "tstat_hac", "n_months"])
    summary_rows = []
    for (partition, horizon), group in monthly.groupby(["partition_var", "horizon"]):
        stats = _nw_summary(group["high_low"])
        summary_rows.append(
            {
                "partition_var": partition,
                "horizon": horizon,
                "mean_high_low": stats["mean"],
                "tstat_hac": stats["tstat"],
                "n_months": stats["n"],
                "mean_events_per_month": float(group["n"].mean()),
            }
        )
    return monthly, pd.DataFrame(summary_rows).sort_values(["partition_var", "horizon"])


def _pre_event_returns(paths, events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()
    daily = read_dataset(paths.root, "crsp_daily")
    daily = daily[["permno", "dlycaldt", "dlyret"]].copy()
    daily["permno"] = pd.to_numeric(daily["permno"], errors="coerce")
    daily["date"] = pd.to_datetime(daily["dlycaldt"], errors="coerce")
    daily["dlyret"] = pd.to_numeric(daily["dlyret"], errors="coerce").fillna(0)
    daily = daily.dropna(subset=["permno", "date"]).copy()
    daily["permno"] = daily["permno"].astype("int64")
    daily_groups = {
        int(permno): (
            group.sort_values("date")["date"].to_numpy(dtype="datetime64[ns]"),
            group.sort_values("date")["dlyret"].to_numpy(dtype=float),
        )
        for permno, group in daily.groupby("permno", sort=False)
    }
    rows: list[dict[str, Any]] = []
    for row in events.dropna(subset=["permno", "grantdate"]).itertuples(index=False):
        arrays = daily_groups.get(int(row.permno))
        if arrays is None:
            continue
        dates, returns = arrays
        pos = np.searchsorted(dates, np.datetime64(row.grantdate), side="left")
        rec = {
            "patnum": row.patnum,
            "gvkey": row.gvkey,
            "permno": int(row.permno),
            "grantdate": row.grantdate,
            "month": row.month,
        }
        for horizon in HORIZONS:
            sample = returns[max(0, pos - horizon) : pos]
            rec[f"pre_ret_{horizon}d"] = float(np.prod(1 + sample) - 1) if len(sample) >= min(horizon, 5) else np.nan
            post_col = f"ret_{horizon}d"
            rec[post_col] = getattr(row, post_col, np.nan)
        rows.append(rec)
    return pd.DataFrame(rows)


def _pretrend_summary(pre_events: pd.DataFrame) -> pd.DataFrame:
    if pre_events.empty:
        return pd.DataFrame(columns=["horizon", "window", "mean_return", "tstat_hac", "n_months", "mean_events_per_month"])
    monthly_rows: list[dict[str, Any]] = []
    for month, group in pre_events.groupby("month"):
        for horizon in HORIZONS:
            pre = pd.to_numeric(group.get(f"pre_ret_{horizon}d"), errors="coerce")
            post = pd.to_numeric(group.get(f"ret_{horizon}d"), errors="coerce")
            monthly_rows.append({"month": month, "horizon": f"{horizon}d", "window": "pre", "return": float(pre.mean()), "n": int(pre.notna().sum())})
            monthly_rows.append({"month": month, "horizon": f"{horizon}d", "window": "post", "return": float(post.mean()), "n": int(post.notna().sum())})
            both = pd.concat([pre.rename("pre"), post.rename("post")], axis=1).dropna()
            if not both.empty:
                monthly_rows.append({"month": month, "horizon": f"{horizon}d", "window": "post_minus_pre", "return": float((both["post"] - both["pre"]).mean()), "n": int(len(both))})
    monthly = pd.DataFrame(monthly_rows)
    summary_rows = []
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
    return pd.DataFrame(summary_rows).sort_values(["horizon", "window"])


def run_identification_diagnostics(root: str | None = None, min_month_obs: int = 40) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "identification-diagnostics")
    linked, meta_info = _load_linked_patent_pendency(paths)
    feasibility = _queue_feasibility(linked, meta_info)
    queue_cells = _queue_cell_summary(linked)
    first_stage = _queue_first_stage(linked)
    events = _load_events(paths)
    queue_monthly, queue_summary = _event_queue_sorts(events, linked, min_month_obs=min_month_obs)
    pre_events = _pre_event_returns(paths, events)
    pretrend = _pretrend_summary(pre_events)

    table_dir = paths.outputs / "tables"
    outputs = {
        "identification_feasibility": table_dir / "identification_feasibility.parquet",
        "queue_pendency_cells": table_dir / "queue_pendency_cells.parquet",
        "queue_first_stage": table_dir / "queue_first_stage.parquet",
        "queue_event_sorts_monthly": table_dir / "queue_event_sorts_monthly.parquet",
        "queue_event_sorts": table_dir / "queue_event_sorts.parquet",
        "event_pretrend_returns": table_dir / "event_pretrend_returns.parquet",
        "event_pretrend_summary": table_dir / "event_pretrend_summary.parquet",
    }
    frames = {
        "identification_feasibility": feasibility,
        "queue_pendency_cells": queue_cells,
        "queue_first_stage": first_stage,
        "queue_event_sorts_monthly": queue_monthly,
        "queue_event_sorts": queue_summary,
        "event_pretrend_returns": pre_events,
        "event_pretrend_summary": pretrend,
    }
    for name, frame in frames.items():
        write_parquet(frame, outputs[name])

    manifest.update(
        {
            "status": "ok",
            "min_month_obs": int(min_month_obs),
            **meta_info,
            "event_rows": int(len(events)),
            "rows": {name: int(len(frame)) for name, frame in frames.items()},
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "identification_diagnostics_manifest.json", manifest)
    return manifest
