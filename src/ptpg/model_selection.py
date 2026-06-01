from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .paths import load_paths


LOSS_FUNCTIONS = {
    "squared_error": lambda pred, actual: np.square(pred - actual),
    "absolute_error": lambda pred, actual: np.abs(pred - actual),
}


def _nw_mean(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    y = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if y.empty:
        return {"mean": None, "tstat": None, "n": 0}
    if len(y) < 3 or np.isclose(float(y.std(ddof=1)), 0.0):
        return {"mean": float(y.mean()), "tstat": None, "n": int(len(y))}
    fit = sm.OLS(y.to_numpy(), np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": min(maxlags, len(y) - 1)})
    return {"mean": float(fit.params[0]), "tstat": float(fit.tvalues[0]), "n": int(len(y))}


def _prediction_sources(paths) -> list[pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    candidates = [
        ("walk_forward", paths.outputs / "predictions" / "walk_forward_predictions.parquet"),
        ("feature_ablation", paths.outputs / "predictions" / "feature_ablation_predictions.parquet"),
    ]
    for source, path in candidates:
        if not path.exists():
            continue
        pred = pd.read_parquet(path)
        required = {"gvkey", "permno", "month", "prediction", "excess_next_ret"}
        if pred.empty or not required.issubset(pred.columns):
            continue
        pred = pred.copy()
        pred["month"] = pd.to_datetime(pred["month"], errors="coerce")
        pred["gvkey"] = pred["gvkey"].astype(str)
        pred["permno"] = pred["permno"].astype(str)
        pred["prediction"] = pd.to_numeric(pred["prediction"], errors="coerce")
        pred["actual"] = pd.to_numeric(pred["excess_next_ret"], errors="coerce")
        if source == "feature_ablation" and {"model", "feature_group"}.issubset(pred.columns):
            pred["strategy"] = pred["model"].astype(str) + ":" + pred["feature_group"].astype(str)
            pred["strategy_label"] = pred["model"].astype(str).str.replace("_", " ", regex=False).str.title() + " / " + pred["feature_group"].astype(str).str.replace("_", " ", regex=False)
        elif "model" in pred.columns:
            pred["strategy"] = pred["model"].astype(str)
            pred["strategy_label"] = pred["model"].astype(str).str.replace("_", " ", regex=False).str.title()
        else:
            continue
        pred["source"] = source
        keep = pred[["source", "strategy", "strategy_label", "gvkey", "permno", "month", "prediction", "actual"]].dropna(
            subset=["month", "prediction", "actual"]
        )
        frames.append(keep)
    return frames


def _dm_loss_comparison(paths, min_months: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for pred in _prediction_sources(paths):
        source = str(pred["source"].iloc[0])
        labels = pred.drop_duplicates("strategy").set_index("strategy")["strategy_label"].to_dict()
        strategies = sorted(pred["strategy"].astype(str).unique())
        for strategy_a, strategy_b in combinations(strategies, 2):
            a = pred[pred["strategy"].eq(strategy_a)][["gvkey", "permno", "month", "prediction", "actual"]].rename(columns={"prediction": "pred_a"})
            b = pred[pred["strategy"].eq(strategy_b)][["gvkey", "permno", "month", "prediction", "actual"]].rename(columns={"prediction": "pred_b"})
            merged = a.merge(b, on=["gvkey", "permno", "month", "actual"], how="inner")
            if merged.empty:
                continue
            for loss_name, loss_fn in LOSS_FUNCTIONS.items():
                loss_a = loss_fn(merged["pred_a"].to_numpy(dtype=float), merged["actual"].to_numpy(dtype=float))
                loss_b = loss_fn(merged["pred_b"].to_numpy(dtype=float), merged["actual"].to_numpy(dtype=float))
                monthly = pd.DataFrame({"month": merged["month"], "loss_diff": loss_b - loss_a})
                monthly = monthly.groupby("month", as_index=False).agg(loss_diff=("loss_diff", "mean"), n_obs=("loss_diff", "size"))
                stats = _nw_mean(monthly["loss_diff"])
                if int(stats["n"]) < int(min_months):
                    continue
                rows.append(
                    {
                        "source": source,
                        "loss": loss_name,
                        "strategy_a": strategy_a,
                        "strategy_b": strategy_b,
                        "strategy_a_label": labels.get(strategy_a, strategy_a),
                        "strategy_b_label": labels.get(strategy_b, strategy_b),
                        "mean_loss_b_minus_a": stats["mean"],
                        "dm_tstat_hac": stats["tstat"],
                        "n_months": stats["n"],
                        "mean_common_obs": float(monthly["n_obs"].mean()),
                        "favored_strategy": strategy_a if stats["mean"] is not None and stats["mean"] > 0 else strategy_b,
                    }
                )
    return pd.DataFrame(rows).sort_values(["source", "loss", "dm_tstat_hac"], ascending=[True, True, False]) if rows else pd.DataFrame()


def _block_indices(n_periods: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    block_length = max(1, min(int(block_length), int(n_periods)))
    n_blocks = int(np.ceil(n_periods / block_length))
    offsets = np.arange(block_length)
    starts = rng.integers(0, n_periods, size=n_blocks)
    return np.concatenate([(start + offsets) % n_periods for start in starts])[:n_periods]


def _reality_check(paths, return_col: str, min_months: int, block_length: int, n_bootstrap: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = paths.outputs / "tables" / "portfolio_risk_returns.parquet"
    if not path.exists():
        return pd.DataFrame(), pd.DataFrame()
    returns = pd.read_parquet(path)
    required = {"month", "strategy", "strategy_label", "strategy_type", return_col}
    if returns.empty or not required.issubset(returns.columns):
        return pd.DataFrame(), pd.DataFrame()
    data = returns[returns["strategy_type"].astype(str).eq("monthly")].copy()
    data["month"] = pd.to_datetime(data["month"], errors="coerce")
    data[return_col] = pd.to_numeric(data[return_col], errors="coerce")
    counts = data.dropna(subset=[return_col]).groupby("strategy")["month"].nunique()
    keep = counts[counts >= int(min_months)].index
    data = data[data["strategy"].isin(keep)]
    if data.empty or len(keep) < 2:
        return pd.DataFrame(), pd.DataFrame()
    labels = data.drop_duplicates("strategy").set_index("strategy")["strategy_label"].to_dict()
    pivot = data.pivot_table(index="month", columns="strategy", values=return_col, aggfunc="mean").sort_index().dropna(axis=0, how="any")
    if len(pivot) < int(min_months) or pivot.shape[1] < 2:
        return pd.DataFrame(), pd.DataFrame()
    values = pivot.to_numpy(dtype=float)
    means = values.mean(axis=0)
    std = values.std(axis=0, ddof=1)
    se = std / np.sqrt(len(pivot))
    tstats = np.divide(means, se, out=np.full_like(means, np.nan), where=se > 0)
    best_idx = int(np.nanargmax(means))
    finite_t = np.isfinite(tstats)
    best_t_idx = int(np.nanargmax(np.where(finite_t, tstats, -np.inf))) if finite_t.any() else best_idx
    centered = values - means
    rng = np.random.default_rng(1378)
    boot_max_mean = np.empty(int(n_bootstrap), dtype=float)
    boot_max_t = np.empty(int(n_bootstrap), dtype=float)
    for draw in range(int(n_bootstrap)):
        sampled = centered[_block_indices(len(pivot), block_length=block_length, rng=rng), :]
        draw_mean = sampled.mean(axis=0)
        draw_std = sampled.std(axis=0, ddof=1)
        draw_se = draw_std / np.sqrt(len(sampled))
        draw_t = np.divide(draw_mean, draw_se, out=np.full_like(draw_mean, np.nan), where=draw_se > 0)
        boot_max_mean[draw] = np.nanmax(draw_mean * 12)
        boot_max_t[draw] = float(np.nanmax(draw_t)) if np.isfinite(draw_t).any() else 0.0
    observed_best = float(means[best_idx] * 12)
    observed_best_t = float(tstats[best_t_idx]) if np.isfinite(tstats[best_t_idx]) else 0.0
    summary = pd.DataFrame(
        [
            {
                "return_col": return_col,
                "n_strategies": int(pivot.shape[1]),
                "n_months": int(len(pivot)),
                "block_length": int(block_length),
                "n_bootstrap": int(n_bootstrap),
                "best_strategy": str(pivot.columns[best_idx]),
                "best_strategy_label": labels.get(str(pivot.columns[best_idx]), str(pivot.columns[best_idx])),
                "best_annualized_mean": observed_best,
                "best_t_strategy": str(pivot.columns[best_t_idx]),
                "best_t_strategy_label": labels.get(str(pivot.columns[best_t_idx]), str(pivot.columns[best_t_idx])),
                "best_tstat": observed_best_t,
                "reality_check_p_value": float((boot_max_mean >= observed_best).mean()),
                "spa_t_p_value": float((boot_max_t >= observed_best_t).mean()),
                "bootstrap_max_mean_ci95": float(np.quantile(boot_max_mean, 0.95)),
                "bootstrap_max_t_ci95": float(np.quantile(boot_max_t, 0.95)),
            }
        ]
    )
    strategy_rows = []
    for idx, strategy in enumerate(pivot.columns):
        strategy_rows.append(
            {
                "return_col": return_col,
                "strategy": str(strategy),
                "strategy_label": labels.get(str(strategy), str(strategy)),
                "mean_annualized": float(means[idx] * 12),
                "tstat": float(tstats[idx]) if np.isfinite(tstats[idx]) else None,
                "n_months": int(len(pivot)),
            }
        )
    return summary, pd.DataFrame(strategy_rows).sort_values("mean_annualized", ascending=False)


def run_model_selection_diagnostics(
    root: str | None = None,
    min_months: int = 24,
    block_length: int = 6,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "model-selection-diagnostics")
    dm = _dm_loss_comparison(paths, min_months=min_months)
    reality_summary, reality_strategies = _reality_check(paths, return_col="net_return", min_months=min_months, block_length=block_length, n_bootstrap=n_bootstrap)
    outputs = {
        "dm_loss_comparison": paths.outputs / "tables" / "dm_loss_comparison.parquet",
        "reality_check_summary": paths.outputs / "tables" / "reality_check_summary.parquet",
        "reality_check_strategies": paths.outputs / "tables" / "reality_check_strategies.parquet",
    }
    write_parquet(dm, outputs["dm_loss_comparison"])
    write_parquet(reality_summary, outputs["reality_check_summary"])
    write_parquet(reality_strategies, outputs["reality_check_strategies"])
    manifest.update(
        {
            "status": "ok" if not dm.empty or not reality_summary.empty else "no_results",
            "min_months": int(min_months),
            "block_length": int(block_length),
            "n_bootstrap": int(n_bootstrap),
            "rows": {
                "dm_loss_comparison": int(len(dm)),
                "reality_check_summary": int(len(reality_summary)),
                "reality_check_strategies": int(len(reality_strategies)),
            },
            "top_dm": dm.head(10).to_dict(orient="records") if not dm.empty else [],
            "reality_check": reality_summary.to_dict(orient="records") if not reality_summary.empty else [],
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "model_selection_manifest.json", manifest)
    return manifest
