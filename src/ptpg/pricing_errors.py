from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from .data_io import read_dataset, write_parquet
from .factor_exposures import FACTOR_LABELS, FACTOR_SPECS
from .manifest import base_manifest, write_json
from .paths import load_paths


TEST_ASSET_BASES = [f"s{i}b{j}" for i in range(1, 6) for j in range(1, 6)]


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _load_factors(paths) -> pd.DataFrame:
    path = _panel_file(paths)
    if not path.exists():
        return pd.DataFrame()
    cols = ["month", "mktrf", "smb", "hml", "rmw", "cma", "umd", "rf"]
    try:
        panel = pd.read_parquet(path, columns=cols)
    except Exception:
        return pd.DataFrame()
    panel["month"] = pd.to_datetime(panel["month"], errors="coerce")
    for col in cols:
        if col != "month":
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    for col in [c for c in cols if c != "month"]:
        if panel[col].abs().max(skipna=True) and panel[col].abs().max(skipna=True) > 2:
            panel[col] = panel[col] / 100
    return panel.dropna(subset=["month"]).groupby("month", as_index=False)[[c for c in cols if c != "month"]].mean()


def _load_test_assets(root) -> pd.DataFrame:
    try:
        raw = read_dataset(root, "ff_portfolios25")
    except FileNotFoundError:
        return pd.DataFrame()
    if raw.empty or "date" not in raw.columns:
        return pd.DataFrame()
    raw = raw.copy()
    raw["month"] = pd.to_datetime(raw["date"], errors="coerce").dt.to_period("M").dt.to_timestamp("M")
    rows: list[dict[str, Any]] = []
    for weighting in ["vwret", "ewret"]:
        for base in TEST_ASSET_BASES:
            col = f"{base}_{weighting}"
            if col not in raw.columns:
                continue
            values = pd.to_numeric(raw[col], errors="coerce")
            if values.abs().max(skipna=True) and values.abs().max(skipna=True) > 2:
                values = values / 100
            asset = raw[["month"]].copy()
            asset["test_asset"] = base
            asset["weighting"] = "value_weighted" if weighting == "vwret" else "equal_weighted"
            asset["asset_return"] = values
            asset["size_bucket"] = int(base[1])
            asset["bm_bucket"] = int(base[3])
            rows.extend(asset.dropna(subset=["month", "asset_return"]).to_dict(orient="records"))
    return pd.DataFrame(rows)


def _fit_asset(data: pd.DataFrame, factors: list[str], min_months: int) -> tuple[dict[str, Any] | None, np.ndarray | None]:
    use = data[["excess_return", *factors]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(use) < int(min_months):
        return None, None
    y = use["excess_return"].astype(float)
    x = sm.add_constant(use[factors].astype(float), has_constant="add")
    fit = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": min(6, len(use) - 1)})
    alpha_monthly = float(fit.params.get("const", np.nan))
    rec = {
        "n_months": int(len(use)),
        "alpha_monthly": alpha_monthly,
        "alpha_annualized": alpha_monthly * 12,
        "alpha_tstat_hac": float(fit.tvalues.get("const", np.nan)),
        "r2": float(fit.rsquared),
        "residual_vol_annualized": float(pd.Series(fit.resid).std(ddof=1) * np.sqrt(12)),
    }
    for factor in factors:
        rec[f"beta_{factor}"] = float(fit.params.get(factor, np.nan))
        rec[f"beta_{factor}_tstat_hac"] = float(fit.tvalues.get(factor, np.nan))
    return rec, np.asarray(fit.resid, dtype=float)


def _grs_stat(data: pd.DataFrame, spec: str, factors: list[str], weighting: str, min_months: int) -> dict[str, Any]:
    pivot_y = data.pivot_table(index="month", columns="test_asset", values="excess_return", aggfunc="mean").sort_index()
    factor_frame = data[["month", *factors]].drop_duplicates("month").set_index("month").sort_index()
    common = pivot_y.join(factor_frame, how="inner").replace([np.inf, -np.inf], np.nan).dropna()
    asset_cols = [col for col in pivot_y.columns if col in common.columns]
    if len(asset_cols) < 2 or len(common) < max(min_months, len(asset_cols) + len(factors) + 2):
        return {
            "weighting": weighting,
            "spec": spec,
            "grs_stat": None,
            "grs_p_value": None,
            "grs_n_assets": int(len(asset_cols)),
            "grs_n_months": int(len(common)),
        }
    y = common[asset_cols].to_numpy(dtype=float)
    x = sm.add_constant(common[factors].to_numpy(dtype=float), has_constant="add")
    betas = np.linalg.lstsq(x, y, rcond=None)[0]
    alphas = betas[0, :]
    resid = y - x @ betas
    t_obs = y.shape[0]
    n_assets = y.shape[1]
    k_factors = len(factors)
    sigma = np.cov(resid, rowvar=False, ddof=k_factors + 1)
    factor_mean = common[factors].mean().to_numpy(dtype=float)
    factor_cov = np.cov(common[factors].to_numpy(dtype=float), rowvar=False, ddof=1)
    try:
        sigma_inv = np.linalg.pinv(np.atleast_2d(sigma))
        factor_cov_inv = np.linalg.pinv(np.atleast_2d(factor_cov))
        denom = 1.0 + float(factor_mean.T @ factor_cov_inv @ factor_mean)
        numer = float(alphas.T @ sigma_inv @ alphas)
        grs = ((t_obs - n_assets - k_factors) / n_assets) * (numer / denom)
        p_value = float(stats.f.sf(grs, n_assets, t_obs - n_assets - k_factors))
    except Exception:
        grs = np.nan
        p_value = np.nan
    return {
        "weighting": weighting,
        "spec": spec,
        "grs_stat": float(grs) if np.isfinite(grs) else None,
        "grs_p_value": float(p_value) if np.isfinite(p_value) else None,
        "grs_n_assets": int(n_assets),
        "grs_n_months": int(t_obs),
    }


def _summary(asset_alphas: pd.DataFrame, data: pd.DataFrame, min_months: int) -> pd.DataFrame:
    if asset_alphas.empty:
        return pd.DataFrame()
    rows = []
    for (weighting, spec), group in asset_alphas.groupby(["weighting", "spec"], sort=True):
        alpha = pd.to_numeric(group["alpha_annualized"], errors="coerce")
        tstat = pd.to_numeric(group["alpha_tstat_hac"], errors="coerce")
        grs = _grs_stat(data[data["weighting"].eq(weighting)].copy(), str(spec), FACTOR_SPECS[str(spec)], str(weighting), min_months=min_months)
        rows.append(
            {
                "weighting": str(weighting),
                "spec": str(spec),
                "n_assets": int(group["test_asset"].nunique()),
                "mean_abs_alpha_annualized": float(alpha.abs().mean()),
                "rms_alpha_annualized": float(np.sqrt(np.nanmean(np.square(alpha)))),
                "max_abs_alpha_annualized": float(alpha.abs().max()),
                "mean_abs_alpha_tstat": float(tstat.abs().mean()),
                "share_abs_t_gt_2": float((tstat.abs() > 2).mean()),
                "mean_r2": float(pd.to_numeric(group["r2"], errors="coerce").mean()),
                **grs,
            }
        )
    return pd.DataFrame(rows).sort_values(["weighting", "mean_abs_alpha_annualized"])


def run_pricing_error_diagnostics(root: str | None = None, min_months: int = 60) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "pricing-error-diagnostics")
    outputs = {
        "pricing_error_asset_alphas": paths.outputs / "tables" / "pricing_error_asset_alphas.parquet",
        "pricing_error_summary": paths.outputs / "tables" / "pricing_error_summary.parquet",
    }
    factors = _load_factors(paths)
    assets = _load_test_assets(paths.root)
    if factors.empty or assets.empty:
        write_parquet(pd.DataFrame(), outputs["pricing_error_asset_alphas"])
        write_parquet(pd.DataFrame(), outputs["pricing_error_summary"])
        manifest.update(
            {
                "status": "missing_inputs",
                "factor_rows": int(len(factors)),
                "asset_rows": int(len(assets)),
                "min_months": int(min_months),
                "outputs": {name: str(path) for name, path in outputs.items()},
            }
        )
        write_json(paths.manifests / "pricing_error_manifest.json", manifest)
        return manifest

    data = assets.merge(factors, on="month", how="inner")
    data["excess_return"] = pd.to_numeric(data["asset_return"], errors="coerce") - pd.to_numeric(data["rf"], errors="coerce").fillna(0.0)
    available = [factor for factor in FACTOR_LABELS if factor in data.columns and data[factor].notna().any()]
    rows: list[dict[str, Any]] = []
    for (weighting, asset), group in data.groupby(["weighting", "test_asset"], sort=True):
        for spec, spec_factors in FACTOR_SPECS.items():
            use_factors = [factor for factor in spec_factors if factor in available]
            if len(use_factors) != len(spec_factors):
                continue
            fit, _ = _fit_asset(group, use_factors, min_months=min_months)
            if fit is None:
                continue
            rows.append(
                {
                    "weighting": str(weighting),
                    "test_asset": str(asset),
                    "size_bucket": int(str(asset)[1]),
                    "bm_bucket": int(str(asset)[3]),
                    "spec": spec,
                    **fit,
                }
            )
    asset_alphas = pd.DataFrame(rows)
    summary = _summary(asset_alphas, data, min_months=min_months)
    write_parquet(asset_alphas, outputs["pricing_error_asset_alphas"])
    write_parquet(summary, outputs["pricing_error_summary"])
    manifest.update(
        {
            "status": "ok" if not summary.empty else "no_results",
            "factor_rows": int(len(factors)),
            "asset_rows": int(len(assets)),
            "available_factors": available,
            "min_months": int(min_months),
            "asset_alpha_rows": int(len(asset_alphas)),
            "summary_rows": int(len(summary)),
            "top_summary": summary.head(10).to_dict(orient="records") if not summary.empty else [],
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "pricing_error_manifest.json", manifest)
    return manifest
