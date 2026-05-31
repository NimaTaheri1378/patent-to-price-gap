from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data_io import month_end, read_dataset, to_numeric, write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


def _clean_crsp_monthly(root: Path) -> pd.DataFrame:
    crsp = read_dataset(root, "crsp_monthly")
    crsp = to_numeric(crsp, ["permno", "permco", "mthret", "mthretx", "mthcap", "mthprc", "mthvol", "shrout"])
    crsp["month"] = month_end(crsp["mthcaldt"])
    crsp = crsp.dropna(subset=["permno", "month"]).copy()
    crsp["permno"] = crsp["permno"].astype("int64")
    crsp["ret"] = crsp["mthret"]
    crsp["me"] = crsp["mthcap"].abs()
    crsp["price"] = crsp["mthprc"].abs()
    crsp = crsp[(crsp["ret"].notna()) & (crsp["price"].fillna(0) >= 1)]
    return crsp


def _load_ccm(root: Path) -> pd.DataFrame:
    ccm = read_dataset(root, "ccm_link")
    ccm = to_numeric(ccm, ["lpermno", "lpermco", "usedflag"])
    ccm = ccm.dropna(subset=["gvkey", "lpermno"]).copy()
    ccm["permno"] = ccm["lpermno"].astype("int64")
    ccm["linkdt"] = pd.to_datetime(ccm["linkdt"], errors="coerce")
    ccm["linkenddt"] = pd.to_datetime(ccm["linkenddt"], errors="coerce").fillna(pd.Timestamp("2099-12-31"))
    if "linktype" in ccm.columns:
        ccm = ccm[ccm["linktype"].isin(["LC", "LU", "LS", "LN", "LX", "LD"])].copy()
    if "linkprim" in ccm.columns:
        ccm = ccm[ccm["linkprim"].isin(["P", "C", "J", "N"])].copy()
    return ccm


def _merge_crsp_ccm(crsp: pd.DataFrame, ccm: pd.DataFrame) -> pd.DataFrame:
    merged = crsp.merge(ccm[["gvkey", "permno", "linkdt", "linkenddt", "linkprim", "linktype"]], on="permno", how="left")
    date = merged["month"]
    ok = merged["gvkey"].notna() & (date >= merged["linkdt"]) & (date <= merged["linkenddt"])
    merged = merged[ok].copy()
    merged["gvkey"] = merged["gvkey"].astype(str)
    merged = merged.sort_values(["permno", "month"])
    merged["next_ret"] = merged.groupby("permno")["ret"].shift(-1)
    merged["log_me"] = np.log(merged["me"].where(merged["me"] > 0))
    merged["momentum_12_2"] = (
        merged.groupby("permno")["ret"]
        .transform(lambda s: (1 + s.shift(2)).rolling(11, min_periods=7).apply(np.prod, raw=True) - 1)
    )
    merged["reversal_1"] = merged.groupby("permno")["ret"].shift(1)
    return merged


def _patent_shocks(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = read_dataset(root, "patents_meta")
    link = read_dataset(root, "patents_gvkey_linking")
    meta = to_numeric(meta, ["backward_cites", "forward_cites"])
    link = to_numeric(link, ["wrds_score", "multi_names_flag"])
    linked = meta.merge(link[["patnum", "gvkey", "wrds_score", "initial_assign", "subsidiary_flag"]], on="patnum", how="inner")
    linked = linked.dropna(subset=["gvkey", "grantdate"]).copy()
    linked["gvkey"] = linked["gvkey"].astype(str)
    linked["grantdate"] = pd.to_datetime(linked["grantdate"], errors="coerce")
    linked["month"] = month_end(linked["grantdate"])
    linked["forward_cites"] = linked["forward_cites"].fillna(0)
    linked["backward_cites"] = linked["backward_cites"].fillna(0)
    # Forward citations are ex-post and must not enter point-in-time predictors.
    linked["grant_value_proxy"] = np.log1p(linked["backward_cites"])
    linked["science_link_proxy"] = np.log1p(linked["backward_cites"])
    agg = (
        linked.groupby(["gvkey", "month"])
        .agg(
            grant_count=("patnum", "nunique"),
            grant_value_sum=("grant_value_proxy", "sum"),
            grant_value_mean=("grant_value_proxy", "mean"),
            backward_cites_sum=("backward_cites", "sum"),
            forward_cites_sum=("forward_cites", "sum"),
            science_link_mean=("science_link_proxy", "mean"),
            wrds_score_mean=("wrds_score", "mean"),
        )
        .reset_index()
    )
    return linked, agg


def _stock_recurrence(values: pd.Series, half_life_months: int = 60) -> pd.Series:
    decay = 0.5 ** (1 / half_life_months)
    out: list[float] = []
    stock = 0.0
    for value in values.fillna(0).to_numpy(dtype=float):
        stock = stock * decay + value
        out.append(stock)
    return pd.Series(out, index=values.index)


def _add_patent_features(panel: pd.DataFrame, shocks: pd.DataFrame) -> pd.DataFrame:
    keys = panel[["gvkey", "month"]].drop_duplicates()
    patent = keys.merge(shocks, on=["gvkey", "month"], how="left")
    fill_cols = ["grant_count", "grant_value_sum", "grant_value_mean", "backward_cites_sum", "forward_cites_sum", "science_link_mean"]
    for col in fill_cols:
        if col in patent.columns:
            patent[col] = patent[col].fillna(0)
    patent = patent.sort_values(["gvkey", "month"])
    patent["patent_stock_count"] = patent.groupby("gvkey")["grant_count"].transform(_stock_recurrence)
    patent["patent_stock_value"] = patent.groupby("gvkey")["grant_value_sum"].transform(_stock_recurrence)
    prior_mean = patent.groupby("gvkey")["grant_value_sum"].transform(lambda s: s.shift(1).rolling(24, min_periods=6).mean())
    prior_std = patent.groupby("gvkey")["grant_value_sum"].transform(lambda s: s.shift(1).rolling(24, min_periods=6).std())
    patent["grant_value_surprise"] = (patent["grant_value_sum"] - prior_mean).fillna(0)
    patent["novelty_self_proxy"] = (patent["grant_value_sum"] - prior_mean) / prior_std.replace(0, np.nan)
    patent["novelty_self_proxy"] = patent["novelty_self_proxy"].replace([np.inf, -np.inf], np.nan).fillna(0)
    month_density = patent.groupby("month")["grant_count"].transform("sum").replace(0, np.nan)
    patent["crowding_market_proxy"] = patent["grant_count"] / month_density
    patent["obsolescence_hazard_proxy"] = patent.groupby("gvkey")["patent_stock_value"].pct_change(12).mul(-1).fillna(0)
    patent["innovation_signal"] = (
        patent["grant_value_surprise"].fillna(0)
        + patent["novelty_self_proxy"].fillna(0)
        - patent["obsolescence_hazard_proxy"].fillna(0)
    )
    keep = [
        "gvkey",
        "month",
        "grant_count",
        "grant_value_sum",
        "grant_value_mean",
        "patent_stock_count",
        "patent_stock_value",
        "grant_value_surprise",
        "novelty_self_proxy",
        "crowding_market_proxy",
        "obsolescence_hazard_proxy",
        "innovation_signal",
        "science_link_mean",
    ]
    return panel.merge(patent[keep], on=["gvkey", "month"], how="left")


def _add_compustat(panel: pd.DataFrame, root: Path) -> pd.DataFrame:
    comp = read_dataset(root, "comp_funda")
    comp = to_numeric(comp, ["at", "ceq", "seq", "lt", "sale", "revt", "xrd", "capx", "ib", "oibdp", "dltt", "dlc", "che", "intan"])
    comp = comp.dropna(subset=["gvkey", "datadate"]).copy()
    comp["gvkey"] = comp["gvkey"].astype(str)
    comp["avail_month"] = month_end(pd.to_datetime(comp["datadate"], errors="coerce") + pd.DateOffset(months=6))
    comp["book_equity"] = comp["ceq"].fillna(comp["seq"])
    comp["rd_to_assets"] = comp["xrd"] / comp["at"]
    comp["profitability"] = comp["oibdp"] / comp["at"]
    comp["investment"] = comp.groupby("gvkey")["at"].pct_change(fill_method=None)
    comp["leverage"] = (comp["dltt"].fillna(0) + comp["dlc"].fillna(0)) / comp["at"]
    comp = comp.sort_values(["gvkey", "avail_month"])
    panel = panel.sort_values(["gvkey", "month"])
    merged_parts = []
    cols = ["gvkey", "avail_month", "book_equity", "rd_to_assets", "profitability", "investment", "leverage", "intan"]
    for gvkey, p in panel.groupby("gvkey", sort=False):
        c = comp[comp["gvkey"] == gvkey][cols]
        if c.empty:
            merged_parts.append(p)
            continue
        merged_parts.append(pd.merge_asof(p.sort_values("month"), c.sort_values("avail_month"), left_on="month", right_on="avail_month", by="gvkey", direction="backward"))
    out = pd.concat(merged_parts, ignore_index=True)
    out["bm"] = out["book_equity"] / out["me"]
    out["intangible_gap_proxy"] = out["patent_stock_value"].fillna(0) - out["intan"].fillna(0)
    return out


def _add_factors_macro(panel: pd.DataFrame, root: Path) -> pd.DataFrame:
    ff = read_dataset(root, "ff_fivefactors_monthly")
    ff["month"] = month_end(ff["date"])
    for col in ["mktrf", "smb", "hml", "rmw", "cma", "rf", "umd"]:
        ff[col] = pd.to_numeric(ff[col], errors="coerce")
        if ff[col].abs().max(skipna=True) and ff[col].abs().max(skipna=True) > 2:
            ff[col] = ff[col] / 100

    rates = read_dataset(root, "frb_rates_monthly")
    rates["month"] = month_end(rates["date"])
    rates = to_numeric(rates, ["gs2", "gs5", "gs10", "fii5", "fii10", "baa", "aaa", "fedfunds", "reaintratrearat10y"])
    rates["term_spread_10y2y"] = rates["gs10"] - rates["gs2"]
    rates["credit_spread_baa_aaa"] = rates["baa"] - rates["aaa"]

    out = panel.merge(ff[["month", "mktrf", "smb", "hml", "rmw", "cma", "rf", "umd"]], on="month", how="left")
    out = out.merge(rates[["month", "gs5", "gs10", "fii5", "term_spread_10y2y", "credit_spread_baa_aaa", "reaintratrearat10y"]], on="month", how="left")
    try:
        vix = read_dataset(root, "cboe_vix_daily")
        vix["month"] = month_end(vix["date"])
        vix = to_numeric(vix, ["vix", "vixo", "vixh", "vixl", "vxo"])
        vix_m = (
            vix.groupby("month")
            .agg(vix_mean=("vix", "mean"), vix_last=("vix", "last"), vix_high=("vixh", "max"))
            .reset_index()
        )
        out = out.merge(vix_m, on="month", how="left")
    except Exception:
        out["vix_mean"] = np.nan
        out["vix_last"] = np.nan
        out["vix_high"] = np.nan
    try:
        ibes = read_dataset(root, "ibes_eps_summary")
        ibes["month"] = month_end(ibes["statpers"])
        ibes = to_numeric(ibes, ["numest", "meanest", "stdev", "actual"])
        ibes["ticker_key"] = ibes["ticker"].astype(str).str.upper().str.strip()
        ibes["ibes_dispersion"] = ibes["stdev"] / ibes["meanest"].abs().replace(0, np.nan)
        ibes["ibes_surprise"] = (ibes["actual"] - ibes["meanest"]) / ibes["meanest"].abs().replace(0, np.nan)
        ibes_m = (
            ibes.groupby(["ticker_key", "month"])
            .agg(
                analyst_coverage=("numest", "max"),
                analyst_dispersion=("ibes_dispersion", "mean"),
                eps_surprise=("ibes_surprise", "last"),
            )
            .reset_index()
        )
        out["ticker_key"] = out["ticker"].astype(str).str.upper().str.strip()
        out = out.merge(ibes_m, on=["ticker_key", "month"], how="left").drop(columns=["ticker_key"])
    except Exception:
        out["analyst_coverage"] = np.nan
        out["analyst_dispersion"] = np.nan
        out["eps_surprise"] = np.nan
    out["excess_next_ret"] = out["next_ret"] - out["rf"].fillna(0)
    out["novelty_x_real_rate"] = out["novelty_self_proxy"].fillna(0) * out["fii5"].fillna(out["reaintratrearat10y"])
    out["obsolescence_x_credit"] = out["obsolescence_hazard_proxy"].fillna(0) * out["credit_spread_baa_aaa"].fillna(0)
    out["innovation_x_vix"] = out["innovation_signal"].fillna(0) * out["vix_mean"].fillna(out["vix_last"]).fillna(0)
    out["innovation_x_attention"] = out["innovation_signal"].fillna(0) * out["analyst_coverage"].fillna(0)
    return out


def _build_event_panel(root: Path, linked_patents: pd.DataFrame, ccm: pd.DataFrame, max_events: int = 150_000) -> pd.DataFrame:
    daily = read_dataset(root, "crsp_daily")
    daily = to_numeric(daily, ["permno", "dlyret"])
    daily["date"] = pd.to_datetime(daily["dlycaldt"], errors="coerce")
    daily = daily.dropna(subset=["permno", "date"]).copy()
    daily["permno"] = daily["permno"].astype("int64")
    patents = linked_patents[["patnum", "gvkey", "grantdate", "grant_value_proxy", "forward_cites", "backward_cites"]].dropna().copy()
    patents = patents.merge(ccm[["gvkey", "permno", "linkdt", "linkenddt"]], on="gvkey", how="inner")
    patents = patents[(patents["grantdate"] >= patents["linkdt"]) & (patents["grantdate"] <= patents["linkenddt"])].copy()
    patents = patents.sort_values(["permno", "grantdate"])
    daily_groups = {
        int(permno): (
            g.sort_values("date")["date"].to_numpy(dtype="datetime64[ns]"),
            g.sort_values("date")["dlyret"].fillna(0).to_numpy(dtype=float),
        )
        for permno, g in daily.groupby("permno")
    }
    patents = patents.sort_values("grant_value_proxy", ascending=False).head(max_events)
    rows: list[dict[str, Any]] = []
    for row in patents.itertuples(index=False):
        arrays = daily_groups.get(int(row.permno))
        if arrays is None:
            continue
        dates, returns = arrays
        pos = np.searchsorted(dates, np.datetime64(row.grantdate), side="right")
        future = returns[pos : pos + 60]
        if len(future) == 0:
            continue
        rec = {
            "patnum": row.patnum,
            "gvkey": row.gvkey,
            "permno": int(row.permno),
            "grantdate": row.grantdate,
            "grant_value_proxy": row.grant_value_proxy,
        }
        for horizon in (5, 20, 60):
            sample = future[:horizon]
            rec[f"ret_{horizon}d"] = float(np.prod(1 + sample) - 1) if len(sample) >= min(horizon, 5) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def run_build_panels(root: str | None = None) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "build-panels")
    crsp = _clean_crsp_monthly(paths.root)
    ccm = _load_ccm(paths.root)
    panel = _merge_crsp_ccm(crsp, ccm)
    linked_patents, shocks = _patent_shocks(paths.root)
    panel = _add_patent_features(panel, shocks)
    panel = _add_compustat(panel, paths.root)
    panel = _add_factors_macro(panel, paths.root)
    panel = panel.replace([np.inf, -np.inf], np.nan)
    panel_out = paths.processed / "monthly_panel.parquet"
    write_parquet(panel, panel_out)

    try:
        events = _build_event_panel(paths.root, linked_patents, ccm)
    except Exception as exc:
        events = pd.DataFrame({"error": [str(exc)[:500]]})
    event_out = paths.processed / "event_panel.parquet"
    write_parquet(events, event_out)

    manifest.update(
        {
            "monthly_panel": str(panel_out),
            "monthly_rows": int(len(panel)),
            "monthly_months": int(panel["month"].nunique()) if "month" in panel else 0,
            "monthly_firms": int(panel["gvkey"].nunique()) if "gvkey" in panel else 0,
            "event_panel": str(event_out),
            "event_rows": int(len(events)),
            "patent_linked_rows": int(len(linked_patents)),
        }
    )
    write_json(paths.manifests / "build_panels_manifest.json", manifest)
    return manifest
