from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


SIGNAL_CANDIDATES = {
    "innovation_signal": "Innovation signal",
    "innovation_signal_wrds_proxy": "WRDS patent-value proxy",
    "novelty_self": "Self novelty",
    "novelty_market": "Market novelty",
    "crowding_local": "Local crowding",
    "obsolescence_hazard": "Obsolescence hazard",
    "embedding_grant_value": "Embedding grant value",
    "patent_set_pred": "Patent-set encoder",
}

CONTROL_CANDIDATES = [
    "log_me",
    "bm",
    "momentum_12_2",
    "reversal_1",
    "rd_to_assets",
    "profitability",
    "investment",
    "leverage",
    "analyst_coverage",
    "analyst_dispersion",
    "vix_mean",
    "term_spread_10y2y",
    "credit_spread_baa_aaa",
]

EVENT_PARTITIONS = [
    "grant_value_proxy",
    "innovation_signal",
    "novelty_self",
    "novelty_market",
    "crowding_local",
]


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _load_panel(paths) -> pd.DataFrame:
    panel = pd.read_parquet(_panel_file(paths))
    panel["month"] = pd.to_datetime(panel["month"])
    pred_path = paths.outputs / "predictions" / "patent_set_predictions.parquet"
    if pred_path.exists():
        pred = pd.read_parquet(pred_path)
        pred["month"] = pd.to_datetime(pred["month"])
        keep = [c for c in ["gvkey", "permno", "month", "patent_set_pred"] if c in pred.columns]
        pred = pred[keep].groupby(["gvkey", "permno", "month"], as_index=False)["patent_set_pred"].mean()
        panel = panel.merge(pred[keep], on=["gvkey", "permno", "month"], how="left")
    for col in set(SIGNAL_CANDIDATES) | set(CONTROL_CANDIDATES) | {"excess_next_ret", "me", "permno"}:
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    if "patent_set_pred" in panel:
        panel["portfolio_signal"] = panel["patent_set_pred"].fillna(panel.get("innovation_signal", 0))
    else:
        panel["portfolio_signal"] = panel.get("innovation_signal", 0)
    return panel


def _available_signals(panel: pd.DataFrame) -> list[str]:
    out: list[str] = []
    for col in SIGNAL_CANDIDATES:
        if col in panel.columns and panel[col].notna().sum() > 0:
            out.append(col)
    return out


def _nw_summary(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    y = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    if y.empty:
        return {"mean": None, "se": None, "tstat": None, "n": 0}
    if len(y) < 3 or np.isclose(float(y.std(ddof=1)), 0.0):
        return {"mean": float(y.mean()), "se": None, "tstat": None, "n": int(len(y))}
    fit = sm.OLS(y.to_numpy(), np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(y) - 1)})
    return {
        "mean": float(fit.params[0]),
        "se": float(fit.bse[0]),
        "tstat": float(fit.tvalues[0]),
        "n": int(len(y)),
    }


def _perf_stats(returns: pd.Series) -> dict[str, float | None]:
    r = pd.to_numeric(returns, errors="coerce").dropna()
    if r.empty:
        return {"mean_annualized": None, "vol_annualized": None, "sharpe": None, "max_drawdown": None, "hit_rate": None}
    mean = float(r.mean() * 12)
    vol = float(r.std(ddof=1) * np.sqrt(12)) if len(r) > 1 else None
    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    return {
        "mean_annualized": mean,
        "vol_annualized": vol,
        "sharpe": float(mean / vol) if vol and vol > 0 else None,
        "max_drawdown": float(drawdown.min()),
        "hit_rate": float((r > 0).mean()),
    }


def _rank_ic(panel: pd.DataFrame, signals: list[str], min_month_obs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    use = panel.dropna(subset=["excess_next_ret"]).copy()
    for month, g in use.groupby("month"):
        if len(g) < min_month_obs:
            continue
        y = pd.to_numeric(g["excess_next_ret"], errors="coerce")
        for signal in signals:
            x = pd.to_numeric(g[signal], errors="coerce")
            reg = pd.concat([x.rename("signal"), y.rename("excess_next_ret")], axis=1).dropna()
            if len(reg) < min_month_obs or reg["signal"].nunique() < 5:
                continue
            ic = reg["signal"].corr(reg["excess_next_ret"], method="spearman")
            if pd.notna(ic) and np.isfinite(ic):
                rows.append({"month": month, "signal": signal, "label": SIGNAL_CANDIDATES[signal], "rank_ic": float(ic), "n": int(len(reg))})
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        return monthly, pd.DataFrame(columns=["signal", "label", "mean_ic", "ic_tstat", "n_months"])
    summary_rows = []
    for signal, g in monthly.groupby("signal"):
        stats = _nw_summary(g["rank_ic"])
        summary_rows.append(
            {
                "signal": signal,
                "label": SIGNAL_CANDIDATES.get(signal, signal),
                "mean_ic": stats["mean"],
                "ic_tstat": stats["tstat"],
                "n_months": stats["n"],
                "mean_monthly_n": float(g["n"].mean()),
            }
        )
    return monthly, pd.DataFrame(summary_rows).sort_values("mean_ic", ascending=False)


def _signal_sorts(panel: pd.DataFrame, signals: list[str], min_month_obs: int, quantiles: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    use = panel.dropna(subset=["excess_next_ret"]).copy()
    for signal in signals:
        prev_long: set[str] = set()
        prev_short: set[str] = set()
        for month, g in use.dropna(subset=[signal]).groupby("month"):
            if len(g) < min_month_obs or g[signal].nunique() < quantiles:
                continue
            g = g.copy()
            try:
                g["bucket"] = pd.qcut(g[signal].rank(method="first"), quantiles, labels=False) + 1
            except ValueError:
                continue
            means = g.groupby("bucket")["excess_next_ret"].mean()
            long_names = set(g.loc[g["bucket"] == quantiles, "permno"].astype(str))
            short_names = set(g.loc[g["bucket"] == 1, "permno"].astype(str))
            if not prev_long and not prev_short:
                turnover = 1.0
            else:
                long_turn = 1 - len(long_names & prev_long) / max(len(long_names), 1)
                short_turn = 1 - len(short_names & prev_short) / max(len(short_names), 1)
                turnover = float((long_turn + short_turn) / 2)
            prev_long, prev_short = long_names, short_names
            rows.append(
                {
                    "month": month,
                    "signal": signal,
                    "label": SIGNAL_CANDIDATES.get(signal, signal),
                    "low": means.get(1, np.nan),
                    "high": means.get(quantiles, np.nan),
                    "high_low": means.get(quantiles, np.nan) - means.get(1, np.nan),
                    "turnover": turnover,
                    "n": int(len(g)),
                }
            )
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        return monthly, pd.DataFrame(columns=["signal", "label", "mean_annualized", "tstat_hac", "n_months"])
    monthly["cum_high_low"] = monthly.groupby("signal")["high_low"].transform(lambda x: (1 + x.fillna(0)).cumprod() - 1)
    summary_rows = []
    for signal, g in monthly.groupby("signal"):
        nw = _nw_summary(g["high_low"])
        perf = _perf_stats(g["high_low"])
        summary_rows.append(
            {
                "signal": signal,
                "label": SIGNAL_CANDIDATES.get(signal, signal),
                **perf,
                "mean_monthly": nw["mean"],
                "tstat_hac": nw["tstat"],
                "n_months": nw["n"],
                "mean_turnover": float(pd.to_numeric(g["turnover"], errors="coerce").mean()),
            }
        )
    return monthly, pd.DataFrame(summary_rows).sort_values("mean_annualized", ascending=False)


def _monthly_zscores(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for col in cols:
        values = pd.to_numeric(out[col], errors="coerce")
        mean = values.mean()
        std = values.std(ddof=0)
        out[col] = 0.0 if pd.isna(std) or std <= 0 else (values - mean) / std
    return out


def _fmb_horse_races(panel: pd.DataFrame, signals: list[str], min_month_obs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    controls = [c for c in CONTROL_CANDIDATES if c in panel.columns]
    semantic = [c for c in ["novelty_self", "novelty_market", "crowding_local", "obsolescence_hazard", "embedding_grant_value"] if c in signals]
    specs: dict[str, list[str]] = {
        "controls_only": controls,
        "wrds_proxy_plus_controls": [c for c in ["innovation_signal_wrds_proxy", *controls] if c in panel.columns],
        "semantic_plus_controls": [*semantic, *controls],
        "horse_race": [c for c in ["innovation_signal_wrds_proxy", *semantic, *controls] if c in panel.columns],
        "patent_set_horse_race": [c for c in ["patent_set_pred", "innovation_signal_wrds_proxy", *semantic, *controls] if c in panel.columns],
    }
    specs = {name: cols for name, cols in specs.items() if cols}
    rows: list[dict[str, Any]] = []
    for month, g in panel.dropna(subset=["excess_next_ret"]).groupby("month"):
        for spec, cols in specs.items():
            needed = ["excess_next_ret", *cols]
            reg = g[needed].replace([np.inf, -np.inf], np.nan).dropna()
            if len(reg) < max(min_month_obs, len(cols) * 5) or reg["excess_next_ret"].nunique() < 5:
                continue
            xcols = [c for c in cols if reg[c].nunique(dropna=True) > 1]
            if not xcols:
                continue
            reg = _monthly_zscores(reg, xcols)
            try:
                fit = sm.OLS(reg["excess_next_ret"].astype(float), sm.add_constant(reg[xcols].astype(float), has_constant="add")).fit()
            except Exception:
                continue
            for term, coef in fit.params.items():
                rows.append({"month": month, "spec": spec, "term": term, "coef": float(coef), "n": int(len(reg)), "rsq": float(fit.rsquared)})
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        return monthly, pd.DataFrame(columns=["spec", "term", "mean_coef", "tstat_hac", "n_months"])
    summary_rows = []
    for (spec, term), g in monthly.groupby(["spec", "term"]):
        stats = _nw_summary(g["coef"])
        summary_rows.append(
            {
                "spec": spec,
                "term": term,
                "label": SIGNAL_CANDIDATES.get(term, term.replace("_", " ")),
                "mean_coef": stats["mean"],
                "tstat_hac": stats["tstat"],
                "n_months": stats["n"],
                "mean_monthly_n": float(g["n"].mean()),
                "mean_rsq": float(g["rsq"].mean()),
            }
        )
    return monthly, pd.DataFrame(summary_rows).sort_values(["spec", "term"])


def _factor_alpha_by_signal(sort_returns: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    if sort_returns.empty:
        return pd.DataFrame(columns=["signal", "label", "spec", "alpha_annualized", "alpha_tstat_hac", "n_months"])
    factor_cols = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
    if not set(["mktrf", "smb", "hml"]).issubset(panel.columns):
        return pd.DataFrame(columns=["signal", "label", "spec", "alpha_annualized", "alpha_tstat_hac", "n_months"])
    factors = panel[["month", *[c for c in factor_cols if c in panel.columns]]].drop_duplicates("month")
    specs = {
        "capm": ["mktrf"],
        "ff3": ["mktrf", "smb", "hml"],
        "ff5": ["mktrf", "smb", "hml", "rmw", "cma"],
        "ff5_mom": ["mktrf", "smb", "hml", "rmw", "cma", "umd"],
    }
    rows: list[dict[str, Any]] = []
    for signal, g in sort_returns.groupby("signal"):
        data = g.merge(factors, on="month", how="left")
        for spec, cols in specs.items():
            use_cols = [c for c in cols if c in data.columns]
            if len(use_cols) != len(cols):
                continue
            reg = data[["high_low", *use_cols]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(reg) < 24:
                continue
            fit = sm.OLS(reg["high_low"].astype(float), sm.add_constant(reg[use_cols].astype(float), has_constant="add")).fit(
                cov_type="HAC",
                cov_kwds={"maxlags": min(6, len(reg) - 1)},
            )
            rows.append(
                {
                    "signal": signal,
                    "label": SIGNAL_CANDIDATES.get(signal, signal),
                    "spec": spec,
                    "alpha_monthly": float(fit.params.get("const", np.nan)),
                    "alpha_annualized": float(fit.params.get("const", np.nan) * 12),
                    "alpha_tstat_hac": float(fit.tvalues.get("const", np.nan)),
                    "n_months": int(len(reg)),
                }
            )
    return pd.DataFrame(rows)


def _state_dependent_sorts(panel: pd.DataFrame, signal: str, min_month_obs: int) -> pd.DataFrame:
    if signal not in panel.columns:
        return pd.DataFrame(columns=["state_var", "state_bucket", "month", "high_low", "n"])
    rows: list[dict[str, Any]] = []

    macro_states = [c for c in ["vix_mean", "term_spread_10y2y", "credit_spread_baa_aaa"] if c in panel.columns]
    month_states = panel[["month", *macro_states]].drop_duplicates("month")
    for state in macro_states:
        cutoff = pd.to_numeric(month_states[state], errors="coerce").median()
        labeled = panel.merge(month_states[["month", state]], on="month", how="left", suffixes=("", "_state"))
        state_col = f"{state}_state" if f"{state}_state" in labeled.columns else state
        labeled["state_bucket"] = np.where(pd.to_numeric(labeled[state_col], errors="coerce") >= cutoff, "high", "low")
        for (month, bucket), g in labeled.dropna(subset=[signal, "excess_next_ret"]).groupby(["month", "state_bucket"]):
            if len(g) < min_month_obs or g[signal].nunique() < 5:
                continue
            try:
                g = g.copy()
                g["bucket"] = pd.qcut(g[signal].rank(method="first"), 5, labels=False) + 1
            except ValueError:
                continue
            means = g.groupby("bucket")["excess_next_ret"].mean()
            rows.append({"state_var": state, "state_bucket": bucket, "month": month, "high_low": means.get(5, np.nan) - means.get(1, np.nan), "n": int(len(g))})

    if "analyst_coverage" in panel.columns:
        for month, g in panel.dropna(subset=[signal, "excess_next_ret", "analyst_coverage"]).groupby("month"):
            cutoff = pd.to_numeric(g["analyst_coverage"], errors="coerce").median()
            for bucket, h in g.groupby(np.where(pd.to_numeric(g["analyst_coverage"], errors="coerce") >= cutoff, "high", "low")):
                if len(h) < min_month_obs or h[signal].nunique() < 5:
                    continue
                try:
                    h = h.copy()
                    h["bucket"] = pd.qcut(h[signal].rank(method="first"), 5, labels=False) + 1
                except ValueError:
                    continue
                means = h.groupby("bucket")["excess_next_ret"].mean()
                rows.append({"state_var": "analyst_coverage", "state_bucket": bucket, "month": month, "high_low": means.get(5, np.nan) - means.get(1, np.nan), "n": int(len(h))})
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        return monthly
    summary_rows = []
    for (state, bucket), g in monthly.groupby(["state_var", "state_bucket"]):
        stats = _nw_summary(g["high_low"])
        summary_rows.append(
            {
                "state_var": state,
                "state_bucket": bucket,
                "mean_monthly": stats["mean"],
                "mean_annualized": float(stats["mean"] * 12) if stats["mean"] is not None else None,
                "tstat_hac": stats["tstat"],
                "n_months": stats["n"],
                "mean_n": float(g["n"].mean()),
            }
        )
    return pd.DataFrame(summary_rows).sort_values(["state_var", "state_bucket"])


def _event_heterogeneity(paths, panel: pd.DataFrame, min_month_obs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    event_path = paths.processed / "event_panel.parquet"
    if not event_path.exists():
        empty = pd.DataFrame(columns=["partition_var", "horizon", "month", "high_low", "n"])
        return empty, pd.DataFrame(columns=["partition_var", "horizon", "mean_high_low", "tstat_hac", "n_months"])
    events = pd.read_parquet(event_path)
    if events.empty or "grantdate" not in events.columns:
        empty = pd.DataFrame(columns=["partition_var", "horizon", "month", "high_low", "n"])
        return empty, pd.DataFrame(columns=["partition_var", "horizon", "mean_high_low", "tstat_hac", "n_months"])
    events["grantdate"] = pd.to_datetime(events["grantdate"], errors="coerce")
    events["month"] = events["grantdate"].dt.to_period("M").dt.to_timestamp("M")
    event_cols = [c for c in ["patnum", "gvkey", "permno", "month", "grant_value_proxy", "ret_5d", "ret_20d", "ret_60d"] if c in events.columns]
    use = events[event_cols].copy()
    merge_cols = [c for c in ["gvkey", "permno", "month", "innovation_signal", "novelty_self", "novelty_market", "crowding_local"] if c in panel.columns]
    if {"gvkey", "permno", "month"}.issubset(merge_cols):
        use = use.merge(panel[merge_cols].drop_duplicates(["gvkey", "permno", "month"]), on=["gvkey", "permno", "month"], how="left")
    for col in set(EVENT_PARTITIONS) | {"ret_5d", "ret_20d", "ret_60d"}:
        if col in use.columns:
            use[col] = pd.to_numeric(use[col], errors="coerce")
    horizons = [c for c in ["ret_5d", "ret_20d", "ret_60d"] if c in use.columns]
    rows: list[dict[str, Any]] = []
    for partition in [c for c in EVENT_PARTITIONS if c in use.columns]:
        for month, g in use.dropna(subset=[partition]).groupby("month"):
            if len(g) < min_month_obs or g[partition].nunique() < 3:
                continue
            try:
                g = g.copy()
                g["tercile"] = pd.qcut(g[partition].rank(method="first"), 3, labels=False) + 1
            except ValueError:
                continue
            for horizon in horizons:
                means = g.dropna(subset=[horizon]).groupby("tercile")[horizon].mean()
                if 1 in means.index and 3 in means.index:
                    rows.append(
                        {
                            "partition_var": partition,
                            "horizon": horizon,
                            "month": month,
                            "low": means.get(1, np.nan),
                            "high": means.get(3, np.nan),
                            "high_low": means.get(3, np.nan) - means.get(1, np.nan),
                            "n": int(g[horizon].notna().sum()),
                        }
                    )
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        return monthly, pd.DataFrame(columns=["partition_var", "horizon", "mean_high_low", "tstat_hac", "n_months"])
    summary_rows = []
    for (partition, horizon), g in monthly.groupby(["partition_var", "horizon"]):
        stats = _nw_summary(g["high_low"])
        summary_rows.append(
            {
                "partition_var": partition,
                "label": SIGNAL_CANDIDATES.get(partition, partition.replace("_", " ")),
                "horizon": horizon,
                "mean_high_low": stats["mean"],
                "tstat_hac": stats["tstat"],
                "n_months": stats["n"],
                "mean_events_per_month": float(g["n"].mean()),
            }
        )
    return monthly, pd.DataFrame(summary_rows).sort_values(["partition_var", "horizon"])


def run_empirical_extensions(root: str | None = None, min_month_obs: int = 40, quantiles: int = 10) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "empirical-extensions")
    panel = _load_panel(paths)
    signals = _available_signals(panel)
    if not signals:
        manifest.update({"status": "no_signals", "panel_rows": int(len(panel))})
        write_json(paths.manifests / "empirical_extensions_manifest.json", manifest)
        return manifest

    rank_ic, rank_ic_summary = _rank_ic(panel, signals, min_month_obs)
    sort_returns, sort_summary = _signal_sorts(panel, signals, min_month_obs, quantiles)
    fmb_monthly, fmb_summary = _fmb_horse_races(panel, signals, min_month_obs)
    signal_alpha = _factor_alpha_by_signal(sort_returns, panel)
    state_signal = "patent_set_pred" if "patent_set_pred" in signals else "innovation_signal"
    state_sorts = _state_dependent_sorts(panel, state_signal, min_month_obs)
    event_monthly, event_summary = _event_heterogeneity(paths, panel, min_month_obs)

    table_dir = paths.outputs / "tables"
    outputs = {
        "signal_rank_ic": table_dir / "signal_rank_ic.parquet",
        "signal_rank_ic_summary": table_dir / "signal_rank_ic_summary.parquet",
        "signal_sort_returns": table_dir / "signal_sort_returns.parquet",
        "signal_sort_summary": table_dir / "signal_sort_summary.parquet",
        "signal_factor_alpha": table_dir / "signal_factor_alpha.parquet",
        "fmb_horse_race_monthly": table_dir / "fmb_horse_race_monthly.parquet",
        "fmb_horse_race": table_dir / "fmb_horse_race.parquet",
        "state_dependent_sorts": table_dir / "state_dependent_sorts.parquet",
        "event_heterogeneity_monthly": table_dir / "event_heterogeneity_monthly.parquet",
        "event_heterogeneity": table_dir / "event_heterogeneity.parquet",
    }
    for name, frame in {
        "signal_rank_ic": rank_ic,
        "signal_rank_ic_summary": rank_ic_summary,
        "signal_sort_returns": sort_returns,
        "signal_sort_summary": sort_summary,
        "signal_factor_alpha": signal_alpha,
        "fmb_horse_race_monthly": fmb_monthly,
        "fmb_horse_race": fmb_summary,
        "state_dependent_sorts": state_sorts,
        "event_heterogeneity_monthly": event_monthly,
        "event_heterogeneity": event_summary,
    }.items():
        write_parquet(frame, outputs[name])

    manifest.update(
        {
            "status": "ok",
            "panel_rows": int(len(panel)),
            "signals": signals,
            "signal_labels": {signal: SIGNAL_CANDIDATES[signal] for signal in signals},
            "min_month_obs": int(min_month_obs),
            "quantiles": int(quantiles),
            "state_signal": state_signal,
            "rows": {name: int(pd.read_parquet(path).shape[0]) for name, path in outputs.items()},
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "empirical_extensions_manifest.json", manifest)
    return manifest
