from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


FACTOR_LABELS = {
    "mktrf": "Market",
    "smb": "Size",
    "hml": "Value",
    "rmw": "Profitability",
    "cma": "Investment",
    "umd": "Momentum",
}

FACTOR_SPECS = {
    "capm": ["mktrf"],
    "ff3": ["mktrf", "smb", "hml"],
    "ff5": ["mktrf", "smb", "hml", "rmw", "cma"],
    "ff5_mom": ["mktrf", "smb", "hml", "rmw", "cma", "umd"],
}


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _load_factors(paths) -> pd.DataFrame:
    if not _panel_file(paths).exists():
        return pd.DataFrame()
    panel = pd.read_parquet(_panel_file(paths))
    if "month" not in panel.columns:
        return pd.DataFrame()
    panel["month"] = pd.to_datetime(panel["month"], errors="coerce")
    factor_cols = [col for col in FACTOR_LABELS if col in panel.columns]
    if not factor_cols:
        return pd.DataFrame()
    factors = panel[["month", *factor_cols]].copy()
    for col in factor_cols:
        factors[col] = pd.to_numeric(factors[col], errors="coerce")
    return factors.dropna(subset=["month"]).groupby("month", as_index=False)[factor_cols].mean()


def _load_returns(paths) -> pd.DataFrame:
    path = paths.outputs / "tables" / "portfolio_risk_returns.parquet"
    if not path.exists():
        return pd.DataFrame()
    returns = pd.read_parquet(path)
    required = {"month", "strategy", "strategy_label", "strategy_type", "gross_return", "net_return"}
    if returns.empty or not required.issubset(returns.columns):
        return pd.DataFrame()
    returns = returns[returns["strategy_type"].astype(str).eq("monthly")].copy()
    returns["month"] = pd.to_datetime(returns["month"], errors="coerce")
    returns["gross_return"] = pd.to_numeric(returns["gross_return"], errors="coerce")
    returns["net_return"] = pd.to_numeric(returns["net_return"], errors="coerce")
    return returns.dropna(subset=["month", "strategy", "gross_return", "net_return"])


def _fit_strategy(
    data: pd.DataFrame,
    strategy: str,
    strategy_label: str,
    return_col: str,
    spec: str,
    factors: list[str],
    min_months: int,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    use = data[["month", return_col, *factors]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(use) < min_months:
        return None, []
    y = use[return_col].astype(float)
    x = sm.add_constant(use[factors].astype(float), has_constant="add")
    fit = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": min(6, len(use) - 1)})
    annualization = 12.0
    factor_means = use[factors].mean()
    contribution = {factor: float(fit.params.get(factor, np.nan) * factor_means[factor] * annualization) for factor in factors}
    alpha_monthly = float(fit.params.get("const", np.nan))
    realized = float(y.mean() * annualization)
    alpha_annualized = float(alpha_monthly * annualization)
    explained = float(sum(contribution.values()))
    summary = {
        "strategy": strategy,
        "strategy_label": strategy_label,
        "return_type": return_col.replace("_return", ""),
        "spec": spec,
        "n_months": int(len(use)),
        "start_month": str(use["month"].min().date()),
        "end_month": str(use["month"].max().date()),
        "realized_annualized": realized,
        "alpha_monthly": alpha_monthly,
        "alpha_annualized": alpha_annualized,
        "alpha_tstat_hac": float(fit.tvalues.get("const", np.nan)),
        "factor_contribution_annualized": explained,
        "pricing_error_annualized": float(realized - alpha_annualized - explained),
        "r2": float(fit.rsquared),
        "residual_vol_annualized": float(pd.Series(fit.resid).std(ddof=1) * np.sqrt(annualization)),
    }
    loadings = []
    for factor in factors:
        loadings.append(
            {
                "strategy": strategy,
                "strategy_label": strategy_label,
                "return_type": return_col.replace("_return", ""),
                "spec": spec,
                "factor": factor,
                "factor_label": FACTOR_LABELS.get(factor, factor),
                "beta": float(fit.params.get(factor, np.nan)),
                "beta_tstat_hac": float(fit.tvalues.get(factor, np.nan)),
                "mean_factor_return": float(factor_means[factor]),
                "contribution_annualized": contribution[factor],
                "n_months": int(len(use)),
            }
        )
    return summary, loadings


def run_factor_exposure_diagnostics(root: str | None = None, min_months: int = 24) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "factor-exposure-diagnostics")
    returns = _load_returns(paths)
    factors = _load_factors(paths)
    outputs = {
        "factor_exposure_summary": paths.outputs / "tables" / "factor_exposure_summary.parquet",
        "factor_loadings": paths.outputs / "tables" / "factor_loadings.parquet",
    }
    if returns.empty or factors.empty:
        write_parquet(pd.DataFrame(), outputs["factor_exposure_summary"])
        write_parquet(pd.DataFrame(), outputs["factor_loadings"])
        manifest.update(
            {
                "status": "missing_inputs",
                "return_rows": int(len(returns)),
                "factor_rows": int(len(factors)),
                "min_months": int(min_months),
                "outputs": {name: str(path) for name, path in outputs.items()},
            }
        )
        write_json(paths.manifests / "factor_exposure_manifest.json", manifest)
        return manifest

    data = returns.merge(factors, on="month", how="left")
    available = [factor for factor in FACTOR_LABELS if factor in data.columns and data[factor].notna().any()]
    summary_rows: list[dict[str, Any]] = []
    loading_rows: list[dict[str, Any]] = []
    for strategy, group in data.groupby("strategy"):
        label = str(group["strategy_label"].iloc[0])
        for return_col in ["gross_return", "net_return"]:
            for spec, factors_in_spec in FACTOR_SPECS.items():
                use_factors = [factor for factor in factors_in_spec if factor in available]
                if len(use_factors) != len(factors_in_spec):
                    continue
                summary, loadings = _fit_strategy(group, str(strategy), label, return_col, spec, use_factors, min_months=min_months)
                if summary is None:
                    continue
                summary_rows.append(summary)
                loading_rows.extend(loadings)

    summary = pd.DataFrame(summary_rows)
    loadings = pd.DataFrame(loading_rows)
    if not summary.empty:
        summary = summary.sort_values(["return_type", "spec", "alpha_annualized"], ascending=[True, True, False])
    if not loadings.empty:
        loadings = loadings.sort_values(["return_type", "spec", "strategy", "factor"])
    write_parquet(summary, outputs["factor_exposure_summary"])
    write_parquet(loadings, outputs["factor_loadings"])
    preferred = summary[(summary["return_type"].eq("net")) & (summary["spec"].eq("ff5_mom"))].copy() if not summary.empty else pd.DataFrame()
    if not preferred.empty:
        preferred = preferred.sort_values("alpha_annualized", ascending=False).head(10)
    manifest.update(
        {
            "status": "ok" if not summary.empty else "no_results",
            "return_rows": int(len(returns)),
            "factor_rows": int(len(factors)),
            "min_months": int(min_months),
            "available_factors": available,
            "summary_rows": int(len(summary)),
            "loading_rows": int(len(loadings)),
            "top_net_ff5_mom_alpha": preferred.to_dict(orient="records") if not preferred.empty else [],
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "factor_exposure_manifest.json", manifest)
    return manifest
