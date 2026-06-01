from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .empirical_extensions import SIGNAL_CANDIDATES
from .manifest import base_manifest, write_json
from .paths import load_paths


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _load_panel(paths) -> pd.DataFrame:
    panel = pd.read_parquet(_panel_file(paths))
    panel["month"] = pd.to_datetime(panel["month"])
    if "permno" in panel:
        panel["permno"] = panel["permno"].astype(str)
    if "gvkey" in panel:
        panel["gvkey"] = panel["gvkey"].astype(str)
    pred_path = paths.outputs / "predictions" / "patent_set_predictions.parquet"
    if pred_path.exists():
        pred = pd.read_parquet(pred_path)
        pred["month"] = pd.to_datetime(pred["month"])
        if {"gvkey", "permno", "month", "patent_set_pred"}.issubset(pred.columns):
            pred["gvkey"] = pred["gvkey"].astype(str)
            pred["permno"] = pred["permno"].astype(str)
            pred = pred.groupby(["gvkey", "permno", "month"], as_index=False)["patent_set_pred"].mean()
            panel = panel.merge(pred, on=["gvkey", "permno", "month"], how="left")
    for col in [*SIGNAL_CANDIDATES.keys(), "excess_next_ret"]:
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    return panel


def _nw_mean(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    y = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    if y.empty:
        return {"mean": None, "tstat": None, "n": 0}
    if len(y) < 3 or np.isclose(float(y.std(ddof=1)), 0.0):
        return {"mean": float(y.mean()), "tstat": None, "n": int(len(y))}
    fit = sm.OLS(y.to_numpy(), np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(y) - 1)})
    return {"mean": float(fit.params[0]), "tstat": float(fit.tvalues[0]), "n": int(len(y))}


def _bootstrap_means(values: pd.Series, block_length: int, n_bootstrap: int, seed: int) -> np.ndarray:
    y = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(y) == 0:
        return np.array([], dtype=float)
    rng = np.random.default_rng(seed)
    block_length = max(1, min(int(block_length), len(y)))
    block_count = int(np.ceil(len(y) / block_length))
    draws = np.empty(int(n_bootstrap), dtype=float)
    offsets = np.arange(block_length)
    for draw in range(int(n_bootstrap)):
        starts = rng.integers(0, len(y), size=block_count)
        sampled = np.concatenate([y[(start + offsets) % len(y)] for start in starts])[: len(y)]
        draws[draw] = sampled.mean() * 12
    return draws


def _bootstrap_signal_returns(sort_returns: pd.DataFrame, block_length: int, n_bootstrap: int) -> pd.DataFrame:
    if sort_returns.empty or "high_low" not in sort_returns:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for signal, g in sort_returns.groupby("signal"):
        returns = pd.to_numeric(g["high_low"], errors="coerce").dropna()
        if returns.empty:
            continue
        draws = _bootstrap_means(returns, block_length=block_length, n_bootstrap=n_bootstrap, seed=1378 + len(rows))
        if draws.size == 0:
            continue
        nw = _nw_mean(returns)
        observed = float(returns.mean() * 12)
        p_value = float(2 * min((draws <= 0).mean(), (draws >= 0).mean()))
        rows.append(
            {
                "signal": signal,
                "label": g["label"].iloc[0] if "label" in g else SIGNAL_CANDIDATES.get(signal, signal),
                "observed_annualized": observed,
                "nw_tstat": nw["tstat"],
                "bootstrap_mean_annualized": float(draws.mean()),
                "ci5_annualized": float(np.quantile(draws, 0.05)),
                "ci95_annualized": float(np.quantile(draws, 0.95)),
                "bootstrap_p_value_zero": p_value,
                "n_months": int(len(returns)),
                "n_bootstrap": int(n_bootstrap),
                "block_length": int(block_length),
            }
        )
    return pd.DataFrame(rows).sort_values("observed_annualized", ascending=False) if rows else pd.DataFrame()


def _subperiod_signal_returns(sort_returns: pd.DataFrame) -> pd.DataFrame:
    if sort_returns.empty or "month" not in sort_returns:
        return pd.DataFrame()
    data = sort_returns.copy()
    data["month"] = pd.to_datetime(data["month"])
    years = sorted(int(y) for y in data["month"].dt.year.dropna().unique())
    if len(years) < 2:
        return pd.DataFrame()
    split_year = years[len(years) // 2 - 1]
    data["subperiod"] = np.where(data["month"].dt.year <= split_year, f"{years[0]}-{split_year}", f"{split_year + 1}-{years[-1]}")
    rows: list[dict[str, Any]] = []
    for (signal, subperiod), g in data.groupby(["signal", "subperiod"]):
        stats = _nw_mean(g["high_low"])
        rows.append(
            {
                "signal": signal,
                "label": g["label"].iloc[0] if "label" in g else SIGNAL_CANDIDATES.get(signal, signal),
                "subperiod": subperiod,
                "mean_annualized": float(stats["mean"] * 12) if stats["mean"] is not None else None,
                "tstat_hac": stats["tstat"],
                "n_months": stats["n"],
            }
        )
    return pd.DataFrame(rows).sort_values(["signal", "subperiod"])


def _pairwise_model_comparison(paths) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    rank_path = paths.outputs / "tables" / "walk_forward_rank_ic.parquet"
    if rank_path.exists():
        rank_ic = pd.read_parquet(rank_path)
        if not rank_ic.empty and {"model", "month", "rank_ic"}.issubset(rank_ic.columns):
            rank_ic["month"] = pd.to_datetime(rank_ic["month"])
            pivot = rank_ic.pivot_table(index="month", columns="model", values="rank_ic", aggfunc="mean")
            for model_a, model_b in combinations(sorted(pivot.columns), 2):
                diff = pivot[model_a] - pivot[model_b]
                stats = _nw_mean(diff)
                rows.append(
                    {
                        "metric": "monthly_rank_ic",
                        "model_a": model_a,
                        "model_b": model_b,
                        "mean_difference": stats["mean"],
                        "annualized_difference": None,
                        "tstat_hac": stats["tstat"],
                        "n_months": stats["n"],
                    }
                )
    decile_path = paths.outputs / "tables" / "walk_forward_deciles.parquet"
    if decile_path.exists():
        deciles = pd.read_parquet(decile_path)
        if not deciles.empty and {"model", "month", "high_low"}.issubset(deciles.columns):
            deciles["month"] = pd.to_datetime(deciles["month"])
            pivot = deciles.pivot_table(index="month", columns="model", values="high_low", aggfunc="mean")
            for model_a, model_b in combinations(sorted(pivot.columns), 2):
                diff = pivot[model_a] - pivot[model_b]
                stats = _nw_mean(diff)
                rows.append(
                    {
                        "metric": "high_low_return",
                        "model_a": model_a,
                        "model_b": model_b,
                        "mean_difference": stats["mean"],
                        "annualized_difference": float(stats["mean"] * 12) if stats["mean"] is not None else None,
                        "tstat_hac": stats["tstat"],
                        "n_months": stats["n"],
                    }
                )
    return pd.DataFrame(rows)


def _walk_forward_calibration(paths) -> pd.DataFrame:
    pred_path = paths.outputs / "predictions" / "walk_forward_predictions.parquet"
    if not pred_path.exists():
        return pd.DataFrame()
    pred = pd.read_parquet(pred_path)
    if pred.empty or not {"model", "month", "prediction", "excess_next_ret"}.issubset(pred.columns):
        return pd.DataFrame()
    pred["month"] = pd.to_datetime(pred["month"])
    rows: list[dict[str, Any]] = []
    for (model, month), g in pred.dropna(subset=["prediction", "excess_next_ret"]).groupby(["model", "month"]):
        if len(g) < 30 or g["prediction"].nunique() < 10:
            continue
        g = g.copy()
        try:
            g["decile"] = pd.qcut(g["prediction"].rank(method="first"), 10, labels=False) + 1
        except ValueError:
            continue
        for decile, h in g.groupby("decile"):
            rows.append(
                {
                    "model": model,
                    "month": month,
                    "decile": int(decile),
                    "mean_prediction": float(h["prediction"].mean()),
                    "mean_realized": float(h["excess_next_ret"].mean()),
                    "n": int(len(h)),
                }
            )
    monthly = pd.DataFrame(rows)
    if monthly.empty:
        return monthly
    return (
        monthly.groupby(["model", "decile"], as_index=False)
        .agg(
            mean_prediction=("mean_prediction", "mean"),
            mean_realized=("mean_realized", "mean"),
            realized_tstat=("mean_realized", lambda x: _nw_mean(pd.Series(x))["tstat"]),
            mean_n=("n", "mean"),
            n_months=("month", "nunique"),
        )
        .sort_values(["model", "decile"])
    )


def _placebo_signal_sorts(panel: pd.DataFrame, sort_returns: pd.DataFrame, quantiles: int, n_placebo: int, min_month_obs: int) -> pd.DataFrame:
    if panel.empty or sort_returns.empty:
        return pd.DataFrame()
    observed = (
        sort_returns.dropna(subset=["high_low"])
        .groupby(["signal", "label"], as_index=False)
        .agg(observed_annualized=("high_low", lambda x: float(pd.to_numeric(x, errors="coerce").mean() * 12)), n_months=("month", "nunique"))
    )
    if observed.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(1378)
    rows: list[dict[str, Any]] = []
    for row in observed.itertuples(index=False):
        signal = str(row.signal)
        if signal not in panel.columns:
            continue
        monthly_returns = []
        for _, g in panel.dropna(subset=[signal, "excess_next_ret"]).groupby("month"):
            if len(g) < min_month_obs or g[signal].nunique() < quantiles:
                continue
            monthly_returns.append(pd.to_numeric(g["excess_next_ret"], errors="coerce").dropna().to_numpy(dtype=float))
        if not monthly_returns:
            continue
        placebo_means = np.empty(int(n_placebo), dtype=float)
        for draw in range(int(n_placebo)):
            high_low = []
            for returns in monthly_returns:
                if len(returns) < min_month_obs:
                    continue
                perm = rng.permutation(len(returns))
                bucket_size = max(1, len(returns) // quantiles)
                low = returns[perm[:bucket_size]]
                high = returns[perm[-bucket_size:]]
                high_low.append(float(np.nanmean(high) - np.nanmean(low)))
            placebo_means[draw] = np.nanmean(high_low) * 12 if high_low else np.nan
        placebo_means = placebo_means[np.isfinite(placebo_means)]
        if placebo_means.size == 0:
            continue
        observed_value = float(row.observed_annualized)
        empirical_p = float((np.abs(placebo_means) >= abs(observed_value)).mean())
        rows.append(
            {
                "signal": signal,
                "label": str(row.label),
                "observed_annualized": observed_value,
                "placebo_mean_annualized": float(placebo_means.mean()),
                "placebo_ci5_annualized": float(np.quantile(placebo_means, 0.05)),
                "placebo_ci95_annualized": float(np.quantile(placebo_means, 0.95)),
                "empirical_p_value": empirical_p,
                "n_placebo": int(placebo_means.size),
                "n_months": int(row.n_months),
            }
        )
    return pd.DataFrame(rows).sort_values("observed_annualized", ascending=False) if rows else pd.DataFrame()


def run_statistical_validation(
    root: str | None = None,
    block_length: int = 6,
    n_bootstrap: int = 1000,
    n_placebo: int = 200,
    min_month_obs: int = 40,
    quantiles: int = 10,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "statistical-validation")
    sort_path = paths.outputs / "tables" / "signal_sort_returns.parquet"
    sort_returns = pd.read_parquet(sort_path) if sort_path.exists() else pd.DataFrame()
    if not sort_returns.empty and "month" in sort_returns:
        sort_returns["month"] = pd.to_datetime(sort_returns["month"])
    panel = _load_panel(paths) if _panel_file(paths).exists() else pd.DataFrame()

    bootstrap = _bootstrap_signal_returns(sort_returns, block_length=block_length, n_bootstrap=n_bootstrap)
    subperiod = _subperiod_signal_returns(sort_returns)
    model_comparison = _pairwise_model_comparison(paths)
    calibration = _walk_forward_calibration(paths)
    placebo = _placebo_signal_sorts(panel, sort_returns, quantiles=quantiles, n_placebo=n_placebo, min_month_obs=min_month_obs)

    outputs = {
        "bootstrap_signal_summary": paths.outputs / "tables" / "bootstrap_signal_summary.parquet",
        "subperiod_signal_summary": paths.outputs / "tables" / "subperiod_signal_summary.parquet",
        "model_comparison": paths.outputs / "tables" / "model_comparison.parquet",
        "walk_forward_calibration": paths.outputs / "tables" / "walk_forward_calibration.parquet",
        "placebo_signal_summary": paths.outputs / "tables" / "placebo_signal_summary.parquet",
    }
    frames = {
        "bootstrap_signal_summary": bootstrap,
        "subperiod_signal_summary": subperiod,
        "model_comparison": model_comparison,
        "walk_forward_calibration": calibration,
        "placebo_signal_summary": placebo,
    }
    for name, frame in frames.items():
        write_parquet(frame, outputs[name])

    manifest.update(
        {
            "status": "ok" if any(not frame.empty for frame in frames.values()) else "no_results",
            "panel_rows": int(len(panel)),
            "block_length": int(block_length),
            "n_bootstrap": int(n_bootstrap),
            "n_placebo": int(n_placebo),
            "min_month_obs": int(min_month_obs),
            "quantiles": int(quantiles),
            "rows": {name: int(len(frame)) for name, frame in frames.items()},
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "statistical_validation_manifest.json", manifest)
    return manifest
