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
    "innovation_signal_wrds_proxy": "WRDS patent-value proxy",
    "novelty_self": "Self novelty",
    "novelty_market": "Market novelty",
    "crowding_local": "Local crowding",
    "obsolescence_hazard": "Obsolescence hazard",
    "embedding_grant_value": "Embedding grant value",
    "patent_set_pred": "Patent-set encoder",
    "walk_lightgbm": "Walk-forward LightGBM",
}

STATE_LABELS = {
    "vix_mean": "VIX",
    "term_spread_10y2y": "Term spread",
    "credit_spread_baa_aaa": "Credit spread",
    "fii5": "5y real yield",
    "reaintratrearat10y": "10y real rate",
    "gs5": "5y Treasury yield",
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
]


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
    pred_path = paths.outputs / "predictions" / "patent_set_predictions.parquet"
    if pred_path.exists() and {"gvkey", "permno", "month"}.issubset(panel.columns):
        pred = pd.read_parquet(pred_path)
        if {"gvkey", "permno", "month", "patent_set_pred"}.issubset(pred.columns):
            pred["month"] = pd.to_datetime(pred["month"])
            pred["gvkey"] = pred["gvkey"].astype(str)
            pred["permno"] = pred["permno"].astype(str)
            pred = pred.groupby(["gvkey", "permno", "month"], as_index=False)["patent_set_pred"].mean()
            panel = panel.merge(pred, on=["gvkey", "permno", "month"], how="left")
    walk_path = paths.outputs / "predictions" / "walk_forward_predictions.parquet"
    if walk_path.exists() and {"gvkey", "permno", "month"}.issubset(panel.columns):
        walk = pd.read_parquet(walk_path)
        if {"gvkey", "permno", "month", "model", "prediction"}.issubset(walk.columns):
            walk["month"] = pd.to_datetime(walk["month"])
            walk["gvkey"] = walk["gvkey"].astype(str)
            walk["permno"] = walk["permno"].astype(str)
            walk = walk[walk["model"].astype(str).eq("lightgbm")].copy()
            if not walk.empty:
                walk = walk.groupby(["gvkey", "permno", "month"], as_index=False)["prediction"].mean().rename(columns={"prediction": "walk_lightgbm"})
                panel = panel.merge(walk, on=["gvkey", "permno", "month"], how="left")
    for col in set(SIGNAL_LABELS) | set(STATE_LABELS) | set(CONTROL_CANDIDATES) | {"excess_next_ret"}:
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    return panel.sort_values(["month", "permno" if "permno" in panel.columns else "gvkey"])


def _available_signals(panel: pd.DataFrame) -> list[str]:
    return [col for col in SIGNAL_LABELS if col in panel.columns and pd.to_numeric(panel[col], errors="coerce").notna().sum() > 0]


def _available_states(panel: pd.DataFrame) -> list[str]:
    out: list[str] = []
    for col in STATE_LABELS:
        if col not in panel.columns:
            continue
        monthly = panel[["month", col]].drop_duplicates("month")[col]
        if pd.to_numeric(monthly, errors="coerce").notna().sum() >= 12 and pd.to_numeric(monthly, errors="coerce").nunique(dropna=True) >= 3:
            out.append(col)
    return out


def _zscore(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    std = numeric.std(ddof=0)
    if pd.isna(std) or std <= 0:
        return pd.Series(np.nan, index=values.index)
    return (numeric - numeric.mean()) / std


def _nw_ols(y: pd.Series, x: pd.DataFrame | pd.Series | None = None, maxlags: int = 6):
    yy = pd.to_numeric(y, errors="coerce").rename("y")
    if x is None:
        xx = pd.DataFrame(index=yy.index)
    elif isinstance(x, pd.Series):
        xx = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce")}, index=yy.index)
    else:
        xx = x.apply(pd.to_numeric, errors="coerce")
    reg = pd.concat([yy, xx], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if reg.empty:
        return None, reg
    xmat = sm.add_constant(reg.drop(columns=["y"]), has_constant="add")
    if len(reg) < max(3, xmat.shape[1] + 2):
        return None, reg
    fit = sm.OLS(reg["y"].astype(float), xmat.astype(float)).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(reg) - 1)})
    return fit, reg


def _monthly_signal_slopes(panel: pd.DataFrame, signals: list[str], min_month_obs: int) -> pd.DataFrame:
    controls = [col for col in CONTROL_CANDIDATES if col in panel.columns]
    rows: list[dict[str, Any]] = []
    for month, group in panel.dropna(subset=["excess_next_ret"]).groupby("month", sort=True):
        for signal in signals:
            needed = ["excess_next_ret", signal, *controls]
            reg = group[needed].replace([np.inf, -np.inf], np.nan).dropna(subset=["excess_next_ret", signal]).copy()
            if len(reg) < min_month_obs or reg[signal].nunique(dropna=True) < 5:
                continue
            xcols = [signal]
            reg[signal] = _zscore(reg[signal])
            for control in controls:
                if control in reg.columns and reg[control].notna().sum() >= min_month_obs and reg[control].nunique(dropna=True) > 1:
                    reg[control] = _zscore(reg[control])
                    xcols.append(control)
            reg = reg[["excess_next_ret", *xcols]].dropna()
            if len(reg) < max(min_month_obs, len(xcols) * 5):
                continue
            try:
                fit = sm.OLS(reg["excess_next_ret"].astype(float), sm.add_constant(reg[xcols].astype(float), has_constant="add")).fit()
            except Exception:
                continue
            rows.append(
                {
                    "month": month,
                    "signal": signal,
                    "signal_label": SIGNAL_LABELS.get(signal, signal),
                    "slope": float(fit.params.get(signal, np.nan)),
                    "n": int(len(reg)),
                    "rsq": float(fit.rsquared),
                    "n_controls": int(len(xcols) - 1),
                }
            )
    return pd.DataFrame(rows)


def _state_series(panel: pd.DataFrame, states: list[str]) -> pd.DataFrame:
    monthly = panel[["month", *states]].drop_duplicates("month").sort_values("month").copy()
    for state in states:
        monthly[state] = pd.to_numeric(monthly[state], errors="coerce")
        monthly[f"{state}_z"] = _zscore(monthly[state])
        cutoff = monthly[state].median()
        monthly[f"{state}_high"] = (monthly[state] >= cutoff).astype(float)
    return monthly


def _conditional_slope_summary(slopes: pd.DataFrame, states_monthly: pd.DataFrame, states: list[str]) -> pd.DataFrame:
    if slopes.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    data = slopes.merge(states_monthly, on="month", how="left")
    for (signal, signal_label), group in data.groupby(["signal", "signal_label"], sort=True):
        for state in states:
            state_z = f"{state}_z"
            if state_z not in group:
                continue
            fit, reg = _nw_ols(group["slope"], group[state_z], maxlags=6)
            if fit is None or "x" not in fit.params:
                continue
            rows.append(
                {
                    "signal": signal,
                    "signal_label": signal_label,
                    "state_var": state,
                    "state_label": STATE_LABELS.get(state, state),
                    "alpha_monthly": float(fit.params.get("const", np.nan)),
                    "alpha_annualized": float(fit.params.get("const", np.nan) * 12),
                    "alpha_tstat_hac": float(fit.tvalues.get("const", np.nan)),
                    "interaction_monthly": float(fit.params["x"]),
                    "interaction_annualized": float(fit.params["x"] * 12),
                    "interaction_tstat_hac": float(fit.tvalues["x"]),
                    "n_months": int(len(reg)),
                    "mean_monthly_n": float(group["n"].mean()),
                    "mean_monthly_rsq": float(group["rsq"].mean()),
                }
            )
    return pd.DataFrame(rows).sort_values(["state_var", "interaction_annualized"], ascending=[True, False]) if rows else pd.DataFrame()


def _sort_returns(panel: pd.DataFrame, signals: list[str], quantiles: int, min_month_obs: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    use = panel.dropna(subset=["excess_next_ret"]).copy()
    for signal in signals:
        for month, group in use.dropna(subset=[signal]).groupby("month", sort=True):
            if len(group) < min_month_obs or group[signal].nunique(dropna=True) < quantiles:
                continue
            try:
                work = group.copy()
                work["bucket"] = pd.qcut(work[signal].rank(method="first"), quantiles, labels=False) + 1
            except ValueError:
                continue
            means = work.groupby("bucket", observed=True)["excess_next_ret"].mean()
            rows.append(
                {
                    "month": month,
                    "signal": signal,
                    "signal_label": SIGNAL_LABELS.get(signal, signal),
                    "high_low": means.get(quantiles, np.nan) - means.get(1, np.nan),
                    "high": means.get(quantiles, np.nan),
                    "low": means.get(1, np.nan),
                    "n": int(len(work)),
                }
            )
    return pd.DataFrame(rows)


def _state_sort_summary(sort_returns: pd.DataFrame, states_monthly: pd.DataFrame, states: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if sort_returns.empty:
        return pd.DataFrame(), pd.DataFrame()
    monthly_rows: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    data = sort_returns.merge(states_monthly, on="month", how="left")
    for (signal, signal_label), group in data.groupby(["signal", "signal_label"], sort=True):
        for state in states:
            state_high = f"{state}_high"
            if state_high not in group:
                continue
            use = group.dropna(subset=["high_low", state_high]).copy()
            if use.empty:
                continue
            use["state_var"] = state
            use["state_label"] = STATE_LABELS.get(state, state)
            use["state_bucket"] = np.where(use[state_high].eq(1.0), "high", "low")
            if use["state_bucket"].nunique(dropna=True) < 2:
                continue
            monthly_rows.append(use[["signal", "signal_label", "state_var", "state_label", "state_bucket", "month", "high_low", "high", "low", "n"]])
            fit, reg = _nw_ols(use["high_low"], use[state_high], maxlags=6)
            if fit is None or "x" not in fit.params:
                continue
            bucket_means = use.groupby("state_bucket")["high_low"].mean()
            summary_rows.append(
                {
                    "signal": signal,
                    "signal_label": signal_label,
                    "state_var": state,
                    "state_label": STATE_LABELS.get(state, state),
                    "low_state_annualized": float(bucket_means.get("low", np.nan) * 12),
                    "high_state_annualized": float(bucket_means.get("high", np.nan) * 12),
                    "high_minus_low_annualized": float(fit.params["x"] * 12),
                    "high_minus_low_tstat_hac": float(fit.tvalues["x"]),
                    "n_months": int(len(reg)),
                    "mean_monthly_n": float(use["n"].mean()),
                }
            )
    monthly = pd.concat(monthly_rows, ignore_index=True) if monthly_rows else pd.DataFrame()
    summary = pd.DataFrame(summary_rows).sort_values(["state_var", "high_minus_low_annualized"], ascending=[True, False]) if summary_rows else pd.DataFrame()
    return monthly, summary


def run_macro_interaction_diagnostics(root: str | None = None, min_month_obs: int = 200, quantiles: int = 5) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "macro-interaction-diagnostics")
    outputs = {
        "macro_signal_slopes": paths.outputs / "tables" / "macro_signal_slopes.parquet",
        "macro_interaction_summary": paths.outputs / "tables" / "macro_interaction_summary.parquet",
        "macro_state_sort_returns": paths.outputs / "tables" / "macro_state_sort_returns.parquet",
        "macro_state_sort_summary": paths.outputs / "tables" / "macro_state_sort_summary.parquet",
    }
    panel_path = _panel_file(paths)
    if not panel_path.exists():
        for path in outputs.values():
            write_parquet(pd.DataFrame(), path)
        manifest.update({"status": "missing_panel", "panel_path": str(panel_path), "outputs": {name: str(path) for name, path in outputs.items()}})
        clean_manifest = _clean(manifest)
        write_json(paths.manifests / "macro_interactions_manifest.json", clean_manifest)
        return clean_manifest

    panel = _load_panel(paths)
    signals = _available_signals(panel)
    states = _available_states(panel)
    if not signals or not states:
        for path in outputs.values():
            write_parquet(pd.DataFrame(), path)
        manifest.update({"status": "missing_signals_or_states", "signals": signals, "states": states, "outputs": {name: str(path) for name, path in outputs.items()}})
        clean_manifest = _clean(manifest)
        write_json(paths.manifests / "macro_interactions_manifest.json", clean_manifest)
        return clean_manifest

    states_monthly = _state_series(panel, states)
    slopes = _monthly_signal_slopes(panel, signals, min_month_obs=int(min_month_obs))
    interaction_summary = _conditional_slope_summary(slopes, states_monthly, states)
    sort_returns = _sort_returns(panel, signals, quantiles=int(quantiles), min_month_obs=int(min_month_obs))
    state_sort_returns, state_sort_summary = _state_sort_summary(sort_returns, states_monthly, states)

    write_parquet(slopes, outputs["macro_signal_slopes"])
    write_parquet(interaction_summary, outputs["macro_interaction_summary"])
    write_parquet(state_sort_returns, outputs["macro_state_sort_returns"])
    write_parquet(state_sort_summary, outputs["macro_state_sort_summary"])
    top_interactions = (
        interaction_summary.assign(abs_interaction=interaction_summary["interaction_tstat_hac"].abs())
        .sort_values("abs_interaction", ascending=False)
        .drop(columns=["abs_interaction"])
        .head(12)
        if not interaction_summary.empty and "interaction_tstat_hac" in interaction_summary.columns
        else pd.DataFrame()
    )
    top_state_sorts = (
        state_sort_summary.assign(abs_diff=state_sort_summary["high_minus_low_tstat_hac"].abs())
        .sort_values("abs_diff", ascending=False)
        .drop(columns=["abs_diff"])
        .head(12)
        if not state_sort_summary.empty and "high_minus_low_tstat_hac" in state_sort_summary.columns
        else pd.DataFrame()
    )
    manifest.update(
        {
            "status": "ok" if not interaction_summary.empty or not state_sort_summary.empty else "no_results",
            "panel_rows": int(len(panel)),
            "signals": signals,
            "states": states,
            "min_month_obs": int(min_month_obs),
            "quantiles": int(quantiles),
            "rows": {
                "macro_signal_slopes": int(len(slopes)),
                "macro_interaction_summary": int(len(interaction_summary)),
                "macro_state_sort_returns": int(len(state_sort_returns)),
                "macro_state_sort_summary": int(len(state_sort_summary)),
            },
            "top_interactions": _clean(top_interactions.to_dict(orient="records")) if not top_interactions.empty else [],
            "top_state_sorts": _clean(top_state_sorts.to_dict(orient="records")) if not top_state_sorts.empty else [],
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    clean_manifest = _clean(manifest)
    write_json(paths.manifests / "macro_interactions_manifest.json", clean_manifest)
    return clean_manifest
