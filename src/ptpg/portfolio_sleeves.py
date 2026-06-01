from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


FACTOR_COLS = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
DEFAULT_COST_BPS = [5, 10, 25, 50]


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


def _perf_stats(returns: pd.Series, annualize: bool) -> dict[str, float | None]:
    r = pd.to_numeric(returns, errors="coerce").dropna().astype(float)
    if r.empty:
        return {"mean_return": None, "annualized_return": None, "volatility": None, "sharpe": None, "max_drawdown": None, "hit_rate": None}
    mean = float(r.mean())
    ann = float(mean * 12) if annualize else None
    vol = float(r.std(ddof=1) * np.sqrt(12)) if annualize and len(r) > 1 else None
    wealth = (1 + r.fillna(0)).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    return {
        "mean_return": mean,
        "annualized_return": ann,
        "volatility": vol,
        "sharpe": float(ann / vol) if ann is not None and vol and vol > 0 else None,
        "max_drawdown": float(drawdown.min()),
        "hit_rate": float((r > 0).mean()),
    }


def _load_panel(paths) -> pd.DataFrame:
    panel = pd.read_parquet(_panel_file(paths))
    panel["month"] = pd.to_datetime(panel["month"])
    panel["gvkey"] = panel["gvkey"].astype(str)
    panel["permno"] = panel["permno"].astype(str)

    walk_path = paths.outputs / "predictions" / "walk_forward_predictions.parquet"
    if walk_path.exists():
        walk = pd.read_parquet(walk_path)
        if not walk.empty and {"gvkey", "permno", "month", "model", "prediction"}.issubset(walk.columns):
            walk["month"] = pd.to_datetime(walk["month"])
            walk["gvkey"] = walk["gvkey"].astype(str)
            walk["permno"] = walk["permno"].astype(str)
            wide = walk.pivot_table(index=["gvkey", "permno", "month"], columns="model", values="prediction", aggfunc="mean").reset_index()
            wide = wide.rename(columns={col: f"walk_{col}" for col in wide.columns if col not in {"gvkey", "permno", "month"}})
            panel = panel.merge(wide, on=["gvkey", "permno", "month"], how="left")

    pset_path = paths.outputs / "predictions" / "patent_set_predictions.parquet"
    if pset_path.exists():
        pset = pd.read_parquet(pset_path)
        if not pset.empty and {"gvkey", "permno", "month", "patent_set_pred"}.issubset(pset.columns):
            pset["month"] = pd.to_datetime(pset["month"])
            pset["gvkey"] = pset["gvkey"].astype(str)
            pset["permno"] = pset["permno"].astype(str)
            pset = pset.groupby(["gvkey", "permno", "month"], as_index=False)["patent_set_pred"].mean()
            panel = panel.merge(pset, on=["gvkey", "permno", "month"], how="left")

    for col in panel.columns:
        if col not in {"gvkey", "permno", "month"}:
            try:
                panel[col] = pd.to_numeric(panel[col])
            except (TypeError, ValueError):
                pass
    return panel


def _long_short_by_month(frame: pd.DataFrame, signal: str, sleeve: str, quantiles: int, min_month_obs: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    use = frame.dropna(subset=[signal, "excess_next_ret"]).copy()
    prev_long: set[str] = set()
    prev_short: set[str] = set()
    for month, group in use.groupby("month"):
        if len(group) < min_month_obs or group[signal].nunique() < quantiles:
            continue
        group = group.copy()
        try:
            group["bucket"] = pd.qcut(pd.to_numeric(group[signal], errors="coerce").rank(method="first"), quantiles, labels=False) + 1
        except ValueError:
            continue
        means = group.groupby("bucket")["excess_next_ret"].mean()
        long_names = set(group.loc[group["bucket"].eq(quantiles), "permno"].astype(str))
        short_names = set(group.loc[group["bucket"].eq(1), "permno"].astype(str))
        if not prev_long and not prev_short:
            turnover = 1.0
        else:
            long_turn = 1 - len(long_names & prev_long) / max(len(long_names), 1)
            short_turn = 1 - len(short_names & prev_short) / max(len(short_names), 1)
            turnover = float((long_turn + short_turn) / 2)
        prev_long, prev_short = long_names, short_names
        rows.append(
            {
                "sleeve": sleeve,
                "sleeve_type": "monthly",
                "signal": signal,
                "month": month,
                "holding_window": "1m",
                "high": means.get(quantiles, np.nan),
                "low": means.get(1, np.nan),
                "high_low": means.get(quantiles, np.nan) - means.get(1, np.nan),
                "turnover": turnover,
                "n": int(len(group)),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["cum_high_low"] = out.groupby("sleeve")["high_low"].transform(lambda x: (1 + x.fillna(0)).cumprod() - 1)
    return out


def _monthly_sleeves(panel: pd.DataFrame, quantiles: int, min_month_obs: int) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    signal_priority = [c for c in ["walk_lightgbm", "walk_elastic_net", "patent_set_pred", "innovation_signal"] if c in panel.columns and pd.to_numeric(panel[c], errors="coerce").notna().sum() > 0]
    if signal_priority:
        main_signal = signal_priority[0]
        frames.append(_long_short_by_month(panel, main_signal, f"broad_{main_signal}", quantiles, min_month_obs))
        patent_mask = pd.Series(False, index=panel.index)
        for col in ["patent_stock_count", "grant_count", "embedded_grant_count"]:
            if col in panel.columns:
                patent_mask = patent_mask | (pd.to_numeric(panel[col], errors="coerce").fillna(0) > 0)
        if patent_mask.any():
            frames.append(_long_short_by_month(panel[patent_mask].copy(), main_signal, f"patent_intensive_{main_signal}", max(5, min(quantiles, 10)), min_month_obs))
    if "innovation_signal" in panel.columns and pd.to_numeric(panel["innovation_signal"], errors="coerce").notna().sum() > 0:
        frames.append(_long_short_by_month(panel, "innovation_signal", "broad_innovation_signal", quantiles, min_month_obs))
    return pd.concat([f for f in frames if not f.empty], ignore_index=True) if frames else pd.DataFrame()


def _load_event_signals(paths, panel: pd.DataFrame) -> pd.DataFrame:
    event_path = paths.processed / "event_panel.parquet"
    if not event_path.exists():
        return pd.DataFrame()
    events = pd.read_parquet(event_path)
    if events.empty or "grantdate" not in events.columns:
        return pd.DataFrame()
    events["grantdate"] = pd.to_datetime(events["grantdate"], errors="coerce")
    events["month"] = events["grantdate"].dt.to_period("M").dt.to_timestamp("M")
    events["gvkey"] = events["gvkey"].astype(str)
    events["permno"] = events["permno"].astype(str)
    signal_cols = [c for c in ["innovation_signal", "novelty_self", "novelty_market", "crowding_local", "obsolescence_hazard", "embedding_grant_value"] if c in panel.columns]
    if signal_cols:
        signals = panel[["gvkey", "permno", "month", *signal_cols]].drop_duplicates(["gvkey", "permno", "month"])
        events = events.merge(signals, on=["gvkey", "permno", "month"], how="left")
    for col in ["grant_value_proxy", *signal_cols, *[f"ret_{h}d" for h in (5, 20, 60)]]:
        if col in events.columns:
            events[col] = pd.to_numeric(events[col], errors="coerce")
    return events


def _event_sleeves(events: pd.DataFrame, quantiles: int, min_month_obs: int) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    event_signals = [c for c in ["grant_value_proxy", "innovation_signal", "novelty_self", "embedding_grant_value"] if c in events.columns and events[c].notna().sum() > 0]
    horizons = [h for h in [5, 20, 60] if f"ret_{h}d" in events.columns]
    event_quantiles = max(3, min(quantiles, 5))
    for signal in event_signals:
        for month, group in events.dropna(subset=[signal]).groupby("month"):
            if len(group) < min_month_obs or group[signal].nunique() < event_quantiles:
                continue
            group = group.copy()
            try:
                group["bucket"] = pd.qcut(pd.to_numeric(group[signal], errors="coerce").rank(method="first"), event_quantiles, labels=False) + 1
            except ValueError:
                continue
            for horizon in horizons:
                ret_col = f"ret_{horizon}d"
                means = group.dropna(subset=[ret_col]).groupby("bucket")[ret_col].mean()
                if 1 not in means.index or event_quantiles not in means.index:
                    continue
                rows.append(
                    {
                        "sleeve": f"event_{signal}_{horizon}d",
                        "sleeve_type": "event",
                        "signal": signal,
                        "month": month,
                        "holding_window": f"{horizon}d",
                        "high": means.get(event_quantiles, np.nan),
                        "low": means.get(1, np.nan),
                        "high_low": means.get(event_quantiles, np.nan) - means.get(1, np.nan),
                        "turnover": 1.0,
                        "n": int(group[ret_col].notna().sum()),
                    }
                )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["cum_high_low"] = out.groupby("sleeve")["high_low"].transform(lambda x: (1 + x.fillna(0)).cumprod() - 1)
    return out


def _summarize_sleeves(monthly: pd.DataFrame) -> pd.DataFrame:
    if monthly.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for sleeve, group in monthly.groupby("sleeve"):
        sleeve_type = str(group["sleeve_type"].iloc[0])
        annualize = sleeve_type == "monthly"
        nw = _nw_summary(group["high_low"])
        perf = _perf_stats(group["high_low"], annualize=annualize)
        rows.append(
            {
                "sleeve": sleeve,
                "sleeve_type": sleeve_type,
                "signal": str(group["signal"].iloc[0]),
                "holding_window": str(group["holding_window"].iloc[0]),
                **perf,
                "mean_return_hac": nw["mean"],
                "tstat_hac": nw["tstat"],
                "n_months": nw["n"],
                "mean_turnover": float(pd.to_numeric(group["turnover"], errors="coerce").mean()),
                "mean_n": float(pd.to_numeric(group["n"], errors="coerce").mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["sleeve_type", "mean_return"], ascending=[True, False])


def _factor_alpha(monthly: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    if monthly.empty or not {"month", "high_low"}.issubset(monthly.columns):
        return pd.DataFrame()
    factor_cols = [c for c in FACTOR_COLS if c in panel.columns]
    if not {"mktrf", "smb", "hml"}.issubset(set(factor_cols)):
        return pd.DataFrame()
    factors = panel[["month", *factor_cols]].drop_duplicates("month")
    specs = {
        "capm": ["mktrf"],
        "ff3": ["mktrf", "smb", "hml"],
        "ff5": ["mktrf", "smb", "hml", "rmw", "cma"],
        "ff5_mom": ["mktrf", "smb", "hml", "rmw", "cma", "umd"],
    }
    rows: list[dict[str, Any]] = []
    for sleeve, group in monthly.groupby("sleeve"):
        data = group.merge(factors, on="month", how="left")
        for spec, cols in specs.items():
            if any(c not in data.columns for c in cols):
                continue
            reg = data[["high_low", *cols]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(reg) < 24:
                continue
            fit = sm.OLS(reg["high_low"].astype(float), sm.add_constant(reg[cols].astype(float), has_constant="add")).fit(cov_type="HAC", cov_kwds={"maxlags": min(6, len(reg) - 1)})
            annualize = str(group["sleeve_type"].iloc[0]) == "monthly"
            rows.append(
                {
                    "sleeve": sleeve,
                    "sleeve_type": str(group["sleeve_type"].iloc[0]),
                    "spec": spec,
                    "alpha": float(fit.params.get("const", np.nan)),
                    "alpha_annualized": float(fit.params.get("const", np.nan) * 12) if annualize else None,
                    "alpha_tstat_hac": float(fit.tvalues.get("const", np.nan)),
                    "n_months": int(len(reg)),
                }
            )
    return pd.DataFrame(rows)


def _costs(monthly: pd.DataFrame, cost_bps: list[int]) -> pd.DataFrame:
    if monthly.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (sleeve, sleeve_type), group in monthly.groupby(["sleeve", "sleeve_type"]):
        annualize = str(sleeve_type) == "monthly"
        for cost in cost_bps:
            net = pd.to_numeric(group["high_low"], errors="coerce") - pd.to_numeric(group["turnover"], errors="coerce").fillna(0) * (2 * int(cost) / 10_000)
            nw = _nw_summary(net)
            perf = _perf_stats(net, annualize=annualize)
            rows.append(
                {
                    "sleeve": sleeve,
                    "sleeve_type": sleeve_type,
                    "cost_bps_one_way": int(cost),
                    "net_mean_return": perf["mean_return"],
                    "net_annualized_return": perf["annualized_return"],
                    "net_sharpe": perf["sharpe"],
                    "net_tstat_hac": nw["tstat"],
                    "n_months": nw["n"],
                }
            )
    return pd.DataFrame(rows)


def run_portfolio_sleeves(
    root: str | None = None,
    quantiles: int = 10,
    min_month_obs: int = 40,
    cost_bps: list[int] | None = None,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "portfolio-sleeves")
    cost_bps = cost_bps or DEFAULT_COST_BPS
    panel = _load_panel(paths)
    monthly = _monthly_sleeves(panel, quantiles=quantiles, min_month_obs=min_month_obs)
    events = _load_event_signals(paths, panel)
    event_monthly = _event_sleeves(events, quantiles=quantiles, min_month_obs=min_month_obs)
    sleeves = pd.concat([frame for frame in [monthly, event_monthly] if not frame.empty], ignore_index=True) if not monthly.empty or not event_monthly.empty else pd.DataFrame()
    summary = _summarize_sleeves(sleeves)
    alpha = _factor_alpha(sleeves, panel)
    costs = _costs(sleeves, cost_bps=cost_bps)

    table_dir = paths.outputs / "tables"
    outputs = {
        "portfolio_sleeve_returns": table_dir / "portfolio_sleeve_returns.parquet",
        "portfolio_sleeve_summary": table_dir / "portfolio_sleeve_summary.parquet",
        "portfolio_sleeve_alpha": table_dir / "portfolio_sleeve_alpha.parquet",
        "portfolio_sleeve_costs": table_dir / "portfolio_sleeve_costs.parquet",
    }
    frames = {
        "portfolio_sleeve_returns": sleeves,
        "portfolio_sleeve_summary": summary,
        "portfolio_sleeve_alpha": alpha,
        "portfolio_sleeve_costs": costs,
    }
    for name, frame in frames.items():
        write_parquet(frame, outputs[name])

    manifest.update(
        {
            "status": "ok" if not summary.empty else "no_results",
            "panel_rows": int(len(panel)),
            "event_rows": int(len(events)),
            "quantiles": int(quantiles),
            "min_month_obs": int(min_month_obs),
            "cost_bps": [int(x) for x in cost_bps],
            "sleeves": sorted(summary["sleeve"].astype(str).unique().tolist()) if not summary.empty else [],
            "rows": {name: int(len(frame)) for name, frame in frames.items()},
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "portfolio_sleeves_manifest.json", manifest)
    return manifest
