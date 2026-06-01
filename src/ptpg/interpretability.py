from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .models.baselines import FEATURES
from .paths import load_paths


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _load_panel(paths) -> tuple[pd.DataFrame, list[str]]:
    panel = pd.read_parquet(_panel_file(paths))
    panel["month"] = pd.to_datetime(panel["month"])
    xcols = [c for c in FEATURES if c in panel.columns]
    for col in [*xcols, "excess_next_ret"]:
        if col in panel:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    panel = panel.dropna(subset=["month", "excess_next_ret"]).sort_values("month").copy()
    panel["excess_next_ret"] = panel["excess_next_ret"].clip(-1.0, 1.0)
    return panel, xcols


def _matrix(frame: pd.DataFrame, xcols: list[str], medians: pd.Series | None = None) -> pd.DataFrame:
    x = frame[xcols].replace([np.inf, -np.inf], np.nan)
    if medians is None:
        medians = x.median(numeric_only=True).reindex(xcols).fillna(0.0)
    return x.fillna(medians).astype(float)


def _safe_rank_ic(pred: np.ndarray, y: np.ndarray) -> float | None:
    if len(pred) < 3:
        return None
    value = spearmanr(pred, y).statistic
    return float(value) if value is not None and np.isfinite(value) else None


def run_model_interpretability(
    root: str | None = None,
    max_train_rows: int | None = 300_000,
    max_explain_rows: int = 50_000,
    cpu_threads: int = 8,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "model-interpretability")
    panel, xcols = _load_panel(paths)
    if not xcols or len(panel) < 500:
        manifest.update({"status": "insufficient_data", "panel_rows": int(len(panel)), "features": xcols})
        write_json(paths.manifests / "model_interpretability_manifest.json", manifest)
        return manifest

    try:
        import lightgbm as lgb
    except Exception as exc:
        manifest.update({"status": "missing_lightgbm", "error": str(exc)[:500]})
        write_json(paths.manifests / "model_interpretability_manifest.json", manifest)
        return manifest

    months = sorted(panel["month"].dropna().unique())
    train_cut = months[int(len(months) * 0.6)]
    test_cut = months[int(len(months) * 0.8)]
    train = panel[panel["month"] <= train_cut].copy()
    explain = panel[panel["month"] > test_cut].copy()
    if explain.empty:
        explain = panel[panel["month"] > train_cut].copy()
    if train.empty or explain.empty:
        manifest.update({"status": "empty_split", "panel_rows": int(len(panel)), "features": xcols})
        write_json(paths.manifests / "model_interpretability_manifest.json", manifest)
        return manifest

    if max_train_rows and len(train) > max_train_rows:
        train = train.sample(int(max_train_rows), random_state=1378).sort_values("month")
    if max_explain_rows and len(explain) > max_explain_rows:
        explain = explain.sample(int(max_explain_rows), random_state=1379).sort_values("month")

    medians = train[xcols].replace([np.inf, -np.inf], np.nan).median(numeric_only=True).reindex(xcols).fillna(0.0)
    x_train = _matrix(train, xcols, medians)
    y_train = train["excess_next_ret"].astype(float)
    x_explain = _matrix(explain, xcols, medians)
    y_explain = explain["excess_next_ret"].astype(float).to_numpy()

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=200,
        random_state=1378,
        n_jobs=int(cpu_threads),
        verbose=-1,
    )
    model.fit(x_train, y_train)
    pred = model.predict(x_explain)

    contrib = model.booster_.predict(x_explain, pred_contrib=True)
    shap_values = pd.DataFrame(contrib[:, : len(xcols)], columns=xcols, index=x_explain.index)
    summary_rows: list[dict[str, Any]] = []
    denom = float(np.abs(shap_values.to_numpy()).mean(axis=0).sum())
    for feature in xcols:
        values = shap_values[feature].astype(float)
        feature_values = x_explain[feature].astype(float)
        summary_rows.append(
            {
                "feature": feature,
                "mean_abs_shap": float(values.abs().mean()),
                "mean_shap": float(values.mean()),
                "share_abs_shap": float(values.abs().mean() / denom) if denom > 0 else None,
                "feature_mean": float(feature_values.mean()),
                "feature_std": float(feature_values.std(ddof=1)),
                "direction_corr": float(feature_values.corr(values)) if feature_values.nunique(dropna=True) > 1 and values.nunique(dropna=True) > 1 else None,
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    summary["rank"] = np.arange(1, len(summary) + 1)

    sample_values = shap_values.copy()
    sample_values.insert(0, "row_id", np.arange(len(sample_values)))
    sample_values = sample_values.head(min(len(sample_values), 5000))

    outputs = {
        "shap_feature_summary": paths.outputs / "tables" / "shap_feature_summary.parquet",
        "shap_values_sample": paths.outputs / "tables" / "shap_values_sample.parquet",
    }
    write_parquet(summary, outputs["shap_feature_summary"])
    write_parquet(sample_values, outputs["shap_values_sample"])

    manifest.update(
        {
            "status": "ok",
            "panel_rows": int(len(panel)),
            "train_rows": int(len(train)),
            "explain_rows": int(len(explain)),
            "features": xcols,
            "rank_ic_explain": _safe_rank_ic(np.asarray(pred), y_explain),
            "mean_prediction": float(np.mean(pred)),
            "top_features": summary.head(10).to_dict(orient="records"),
            "outputs": {name: str(path) for name, path in outputs.items()},
        }
    )
    write_json(paths.manifests / "model_interpretability_manifest.json", manifest)
    return manifest
