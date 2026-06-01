from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


def _panel_path(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _signal_panel(paths) -> tuple[pd.DataFrame, str]:
    panel = pd.read_parquet(_panel_path(paths))
    panel["month"] = pd.to_datetime(panel["month"])
    pred_path = paths.outputs / "predictions" / "patent_set_predictions.parquet"
    if pred_path.exists():
        pred = pd.read_parquet(pred_path)
        pred["month"] = pd.to_datetime(pred["month"])
        pred = pred.groupby(["gvkey", "permno", "month"], as_index=False)["patent_set_pred"].mean()
        panel = panel.merge(pred[["gvkey", "permno", "month", "patent_set_pred"]], on=["gvkey", "permno", "month"], how="left")
        panel["portfolio_signal"] = panel["patent_set_pred"].fillna(panel.get("innovation_signal", 0))
        return panel, "patent_set_pred"
    panel["portfolio_signal"] = panel.get("innovation_signal", 0)
    return panel, "innovation_signal"


def _decile_returns(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    use = panel.dropna(subset=["portfolio_signal", "excess_next_ret"]).copy()
    for month, g in use.groupby("month"):
        if len(g) < 30 or g["portfolio_signal"].nunique() < 10:
            continue
        g = g.copy()
        g["decile"] = pd.qcut(g["portfolio_signal"].rank(method="first"), 10, labels=False) + 1
        means = g.groupby("decile")["excess_next_ret"].mean()
        longs = set(g.loc[g["decile"] == 10, "permno"].astype(str))
        shorts = set(g.loc[g["decile"] == 1, "permno"].astype(str))
        rows.append(
            {
                "month": month,
                "long": means.get(10, np.nan),
                "short": means.get(1, np.nan),
                "long_short": means.get(10, np.nan) - means.get(1, np.nan),
                "long_names": sorted(longs),
                "short_names": sorted(shorts),
                "n": int(len(g)),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    prev_long: set[str] = set()
    prev_short: set[str] = set()
    turnover = []
    for row in out.itertuples(index=False):
        long_set = set(row.long_names)
        short_set = set(row.short_names)
        if not prev_long and not prev_short:
            turnover.append(1.0)
        else:
            long_turn = 1 - len(long_set & prev_long) / max(len(long_set), 1)
            short_turn = 1 - len(short_set & prev_short) / max(len(short_set), 1)
            turnover.append(float((long_turn + short_turn) / 2))
        prev_long, prev_short = long_set, short_set
    out["turnover"] = turnover
    out["cum_long_short"] = (1 + out["long_short"].fillna(0)).cumprod() - 1
    return out.drop(columns=["long_names", "short_names"])


def _perf_stats(returns: pd.Series) -> dict[str, float | None]:
    r = pd.to_numeric(returns, errors="coerce").dropna()
    if r.empty:
        return {"mean": None, "vol": None, "sharpe": None, "sortino": None, "max_drawdown": None, "hit_rate": None}
    mean = float(r.mean() * 12)
    vol = float(r.std(ddof=1) * np.sqrt(12)) if len(r) > 1 else None
    downside = r[r < 0].std(ddof=1) * np.sqrt(12) if (r < 0).sum() > 1 else np.nan
    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    return {
        "mean": mean,
        "vol": vol,
        "sharpe": float(mean / vol) if vol and vol > 0 else None,
        "sortino": float(mean / downside) if pd.notna(downside) and downside > 0 else None,
        "max_drawdown": float(drawdown.min()),
        "hit_rate": float((r > 0).mean()),
    }


def _factor_alpha(deciles: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    factors = panel[["month", "mktrf", "smb", "hml", "rmw", "cma", "umd"]].drop_duplicates("month")
    data = deciles.merge(factors, on="month", how="left").dropna(subset=["long_short", "mktrf", "smb", "hml", "rmw", "cma"])
    rows: list[dict[str, Any]] = []
    if len(data) < 24:
        return pd.DataFrame(rows)
    for spec, cols in {
        "capm": ["mktrf"],
        "ff3": ["mktrf", "smb", "hml"],
        "ff5": ["mktrf", "smb", "hml", "rmw", "cma"],
        "ff5_mom": ["mktrf", "smb", "hml", "rmw", "cma", "umd"],
    }.items():
        use_cols = [c for c in cols if c in data.columns and data[c].notna().all()]
        if not use_cols:
            continue
        y = pd.to_numeric(data["long_short"], errors="coerce")
        x = data[use_cols].apply(pd.to_numeric, errors="coerce")
        reg = pd.concat([y.rename("long_short"), x], axis=1).dropna()
        if len(reg) < 24:
            continue
        fit = sm.OLS(reg["long_short"].astype(float), sm.add_constant(reg[use_cols].astype(float), has_constant="add")).fit(
            cov_type="HAC",
            cov_kwds={"maxlags": 6},
        )
        rows.append(
            {
                "spec": spec,
                "alpha_monthly": float(fit.params.get("const", np.nan)),
                "alpha_annualized": float(fit.params.get("const", np.nan) * 12),
                "alpha_tstat_hac": float(fit.tvalues.get("const", np.nan)),
                "n_months": int(len(reg)),
            }
        )
    return pd.DataFrame(rows)


def _cost_frontier(deciles: pd.DataFrame, cost_bps: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if deciles.empty:
        return pd.DataFrame(rows)
    for cost in cost_bps:
        net = deciles["long_short"] - deciles["turnover"].fillna(0) * (2 * cost / 10_000)
        stats = _perf_stats(net)
        rows.append({"cost_bps_one_way": cost, "mean_net": stats["mean"], "sharpe_net": stats["sharpe"], "max_drawdown_net": stats["max_drawdown"]})
    return pd.DataFrame(rows)


def run_evaluate_portfolios(root: str | None = None, cost_bps: list[int] | None = None) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "evaluate-portfolios")
    cost_bps = cost_bps or [5, 10, 25, 50]
    panel, signal_source = _signal_panel(paths)
    deciles = _decile_returns(panel)
    cost = _cost_frontier(deciles, cost_bps)
    alpha = _factor_alpha(deciles, panel) if not deciles.empty else pd.DataFrame()
    stats = _perf_stats(deciles["long_short"]) if not deciles.empty else {}
    decile_out = paths.outputs / "tables" / "portfolio_deciles.parquet"
    cost_out = paths.outputs / "tables" / "transaction_cost_frontier.parquet"
    alpha_out = paths.outputs / "tables" / "factor_alpha.parquet"
    write_parquet(deciles, decile_out)
    write_parquet(cost, cost_out)
    write_parquet(alpha, alpha_out)
    manifest.update(
        {
            "status": "ok" if not deciles.empty else "no_decile_returns",
            "signal_source": signal_source,
            "panel_rows": int(len(panel)),
            "decile_rows": int(len(deciles)),
            "decile_output": str(decile_out),
            "cost_output": str(cost_out),
            "alpha_output": str(alpha_out),
            "gross_stats": stats,
            "cost_bps": cost_bps,
        }
    )
    write_json(paths.manifests / "evaluate_portfolios_manifest.json", manifest)
    return manifest
