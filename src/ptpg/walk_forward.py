from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNet
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .models.baselines import FEATURES
from .paths import load_paths


def _panel_file(paths):
    enriched = paths.processed / "monthly_panel_enriched.parquet"
    return enriched if enriched.exists() else paths.processed / "monthly_panel.parquet"


def _safe_rank_ic(pred: np.ndarray, y: np.ndarray) -> float | None:
    frame = pd.DataFrame({"pred": pred, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 3 or frame["pred"].nunique() < 2 or frame["y"].nunique() < 2:
        return None
    value = spearmanr(frame["pred"].to_numpy(), frame["y"].to_numpy()).statistic
    return float(value) if value is not None and np.isfinite(value) else None


def _safe_r2(y: np.ndarray, pred: np.ndarray) -> float | None:
    if len(y) < 3:
        return None
    try:
        return float(r2_score(y, pred))
    except Exception:
        return None


def _load_panel(paths) -> tuple[pd.DataFrame, list[str]]:
    panel = pd.read_parquet(_panel_file(paths))
    panel["month"] = pd.to_datetime(panel["month"])
    panel["year"] = panel["month"].dt.year
    if "permno" in panel:
        panel["permno"] = panel["permno"].astype(str)
    if "gvkey" in panel:
        panel["gvkey"] = panel["gvkey"].astype(str)
    xcols = [c for c in FEATURES if c in panel.columns]
    for col in [*xcols, "excess_next_ret", "me", "price"]:
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    panel = panel.dropna(subset=["excess_next_ret", "month"]).copy()
    panel["excess_next_ret"] = panel["excess_next_ret"].clip(-1.0, 1.0)
    return panel.sort_values(["month", "permno"]), xcols


def _prepare_matrices(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame, xcols: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.Series, pd.Series]:
    medians = train[xcols].replace([np.inf, -np.inf], np.nan).median(numeric_only=True).reindex(xcols).fillna(0.0)

    def matrix(frame: pd.DataFrame) -> np.ndarray:
        x = frame[xcols].replace([np.inf, -np.inf], np.nan).fillna(medians).astype(float)
        return np.nan_to_num(x.to_numpy(dtype="float32"), nan=0.0, posinf=0.0, neginf=0.0)

    x_train = matrix(train)
    x_valid = matrix(valid)
    x_test = matrix(test)
    y_train = train["excess_next_ret"].to_numpy(dtype="float32")
    y_valid = valid["excess_next_ret"].to_numpy(dtype="float32")
    y_test = test["excess_next_ret"].to_numpy(dtype="float32")
    return x_train, y_train, x_valid, y_valid, x_test, y_test, train[xcols].isna().mean(), medians


def _scale(train: np.ndarray, valid: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    return scaler.fit_transform(train), scaler.transform(valid), scaler.transform(test)


def _select_elastic_net(x_train: np.ndarray, y_train: np.ndarray, x_valid: np.ndarray, y_valid: np.ndarray) -> dict[str, Any]:
    x_train_s, x_valid_s, _ = _scale(x_train, x_valid, x_valid)
    candidates = [
        {"alpha": alpha, "l1_ratio": l1_ratio}
        for alpha in [1e-4, 1e-3, 1e-2, 1e-1]
        for l1_ratio in [0.05, 0.25, 0.50, 0.75, 0.95]
    ]
    best: dict[str, Any] | None = None
    for params in candidates:
        model = ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"], max_iter=4000, random_state=1378)
        model.fit(x_train_s, y_train)
        pred = model.predict(x_valid_s)
        rank_ic = _safe_rank_ic(pred, y_valid)
        score = rank_ic if rank_ic is not None else -np.inf
        candidate = {**params, "valid_rank_ic": rank_ic, "valid_r2": _safe_r2(y_valid, pred), "score": score}
        if best is None or candidate["score"] > best["score"]:
            best = candidate
    return best or {"alpha": 1e-3, "l1_ratio": 0.5, "valid_rank_ic": None, "valid_r2": None, "score": -np.inf}


def _predict_elastic_net(params: dict[str, Any], x_fit: np.ndarray, y_fit: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    scaler = StandardScaler()
    x_fit_s = scaler.fit_transform(x_fit)
    x_test_s = scaler.transform(x_test)
    model = ElasticNet(alpha=float(params["alpha"]), l1_ratio=float(params["l1_ratio"]), max_iter=4000, random_state=1378)
    model.fit(x_fit_s, y_fit)
    return model.predict(x_test_s).astype("float32")


def _lgb_candidates() -> list[dict[str, Any]]:
    return [
        {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 200, "subsample": 0.8, "colsample_bytree": 0.8},
        {"n_estimators": 350, "learning_rate": 0.02, "num_leaves": 63, "min_child_samples": 300, "subsample": 0.8, "colsample_bytree": 0.7},
        {"n_estimators": 500, "learning_rate": 0.015, "num_leaves": 127, "min_child_samples": 500, "subsample": 0.9, "colsample_bytree": 0.8},
    ]


def _select_lightgbm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    optuna_trials: int,
    cpu_threads: int,
) -> dict[str, Any]:
    try:
        import lightgbm as lgb
    except Exception as exc:
        return {"status": "missing_lightgbm", "error": str(exc)[:300], "score": -np.inf}

    def fit_score(params: dict[str, Any]) -> dict[str, Any]:
        model = lgb.LGBMRegressor(
            objective="regression",
            random_state=1378,
            n_jobs=cpu_threads,
            verbose=-1,
            **params,
        )
        model.fit(x_train, y_train)
        pred = model.predict(x_valid)
        rank_ic = _safe_rank_ic(pred, y_valid)
        return {**params, "valid_rank_ic": rank_ic, "valid_r2": _safe_r2(y_valid, pred), "score": rank_ic if rank_ic is not None else -np.inf}

    best: dict[str, Any] | None = None
    if optuna_trials > 0:
        try:
            import optuna

            def objective(trial) -> float:
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 150, 600),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
                    "num_leaves": trial.suggest_categorical("num_leaves", [31, 63, 127, 255]),
                    "min_child_samples": trial.suggest_int("min_child_samples", 100, 1000),
                    "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.95),
                }
                result = fit_score(params)
                trial.set_user_attr("result", result)
                return float(result["score"]) if np.isfinite(result["score"]) else -1.0

            sampler = optuna.samplers.TPESampler(seed=1378)
            study = optuna.create_study(direction="maximize", sampler=sampler)
            study.optimize(objective, n_trials=optuna_trials, show_progress_bar=False)
            best = study.best_trial.user_attrs.get("result")
            if best is not None:
                best["selection"] = "optuna"
                best["optuna_trials"] = int(optuna_trials)
        except Exception as exc:
            best = {"selection": "optuna_failed", "error": str(exc)[:300], "score": -np.inf}

    if best is None or not np.isfinite(best.get("score", -np.inf)):
        for params in _lgb_candidates():
            result = fit_score(params)
            result["selection"] = "grid"
            if best is None or result["score"] > best.get("score", -np.inf):
                best = result
    return best or {"status": "selection_failed", "score": -np.inf}


def _predict_lightgbm(params: dict[str, Any], x_fit: np.ndarray, y_fit: np.ndarray, x_test: np.ndarray, cpu_threads: int) -> np.ndarray:
    import lightgbm as lgb

    model_params = {k: params[k] for k in ["n_estimators", "learning_rate", "num_leaves", "min_child_samples", "subsample", "colsample_bytree"] if k in params}
    model = lgb.LGBMRegressor(objective="regression", random_state=1378, n_jobs=cpu_threads, verbose=-1, **model_params)
    model.fit(x_fit, y_fit)
    return model.predict(x_test).astype("float32")


def _decile_returns(predictions: pd.DataFrame, model_name: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    pred_col = "prediction"
    for month, g in predictions[predictions["model"].eq(model_name)].dropna(subset=[pred_col, "excess_next_ret"]).groupby("month"):
        if len(g) < 30 or g[pred_col].nunique() < 10:
            continue
        g = g.copy()
        g["decile"] = pd.qcut(g[pred_col].rank(method="first"), 10, labels=False) + 1
        means = g.groupby("decile")["excess_next_ret"].mean()
        rows.append({"model": model_name, "month": month, "high_low": means.get(10, np.nan) - means.get(1, np.nan), "high": means.get(10, np.nan), "low": means.get(1, np.nan), "n": int(len(g))})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["cum_high_low"] = out.groupby("model")["high_low"].transform(lambda x: (1 + x.fillna(0)).cumprod() - 1)
    return out


def _monthly_rank_ic(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (model, month), g in predictions.dropna(subset=["prediction", "excess_next_ret"]).groupby(["model", "month"]):
        if len(g) < 30 or g["prediction"].nunique() < 5:
            continue
        rank_ic = _safe_rank_ic(g["prediction"].to_numpy(), g["excess_next_ret"].to_numpy())
        if rank_ic is not None:
            rows.append({"model": model, "month": month, "rank_ic": rank_ic, "n": int(len(g))})
    return pd.DataFrame(rows)


def _summary(predictions: pd.DataFrame, metrics: pd.DataFrame, deciles: pd.DataFrame, rank_ic: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model, g in predictions.groupby("model"):
        y = g["excess_next_ret"].to_numpy(dtype="float32")
        pred = g["prediction"].to_numpy(dtype="float32")
        monthly = rank_ic[rank_ic["model"].eq(model)] if not rank_ic.empty else pd.DataFrame()
        dec = deciles[deciles["model"].eq(model)] if not deciles.empty else pd.DataFrame()
        rows.append(
            {
                "model": model,
                "rows": int(len(g)),
                "start_month": str(g["month"].min().date()) if len(g) else None,
                "end_month": str(g["month"].max().date()) if len(g) else None,
                "rank_ic_pooled": _safe_rank_ic(pred, y),
                "r2_pooled": _safe_r2(y, pred),
                "mean_monthly_rank_ic": float(monthly["rank_ic"].mean()) if not monthly.empty else None,
                "monthly_rank_ic_tstat": float(monthly["rank_ic"].mean() / (monthly["rank_ic"].std(ddof=1) / np.sqrt(len(monthly)))) if len(monthly) > 2 and monthly["rank_ic"].std(ddof=1) > 0 else None,
                "annualized_high_low": float(dec["high_low"].mean() * 12) if not dec.empty else None,
                "high_low_tstat": float(dec["high_low"].mean() / (dec["high_low"].std(ddof=1) / np.sqrt(len(dec)))) if len(dec) > 2 and dec["high_low"].std(ddof=1) > 0 else None,
                "target_years": sorted(int(x) for x in metrics.loc[metrics["model"].eq(model), "target_year"].unique()),
            }
        )
    return pd.DataFrame(rows)


def run_walk_forward_models(
    root: str | None = None,
    optuna_trials: int = 0,
    min_train_months: int = 36,
    models: list[str] | None = None,
    cpu_threads: int = 8,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "walk-forward-models")
    panel, xcols = _load_panel(paths)
    models = models or ["elastic_net", "lightgbm"]
    if not xcols:
        manifest.update({"status": "no_features", "panel_rows": int(len(panel))})
        write_json(paths.manifests / "walk_forward_models_manifest.json", manifest)
        return manifest

    months_by_year = panel.groupby("year")["month"].nunique()
    candidate_years = [int(year) for year in sorted(months_by_year.index) if year - 1 in months_by_year.index]
    prediction_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []

    for target_year in candidate_years:
        train = panel[panel["year"] <= target_year - 2].copy()
        valid = panel[panel["year"] == target_year - 1].copy()
        test = panel[panel["year"] == target_year].copy()
        if train["month"].nunique() < min_train_months or valid.empty or test.empty:
            continue
        x_train, y_train, x_valid, y_valid, x_test, y_test, missing_rates, medians = _prepare_matrices(train, valid, test, xcols)
        x_fit = np.vstack([x_train, x_valid])
        y_fit = np.concatenate([y_train, y_valid])

        for model_name in models:
            selected: dict[str, Any]
            pred: np.ndarray | None = None
            if model_name == "elastic_net":
                selected = _select_elastic_net(x_train, y_train, x_valid, y_valid)
                pred = _predict_elastic_net(selected, x_fit, y_fit, x_test)
            elif model_name == "lightgbm":
                selected = _select_lightgbm(x_train, y_train, x_valid, y_valid, optuna_trials=optuna_trials, cpu_threads=cpu_threads)
                if selected.get("status") != "missing_lightgbm":
                    pred = _predict_lightgbm(selected, x_fit, y_fit, x_test, cpu_threads=cpu_threads)
            else:
                selected = {"status": "unknown_model", "model": model_name}

            if pred is None:
                metric_rows.append({"model": model_name, "target_year": target_year, "status": selected.get("status", "failed"), "selection": selected})
                continue
            keep = test[["gvkey", "permno", "month", "excess_next_ret"]].copy()
            keep["model"] = model_name
            keep["target_year"] = int(target_year)
            keep["prediction"] = pred
            prediction_frames.append(keep)
            metric_rows.append(
                {
                    "model": model_name,
                    "target_year": int(target_year),
                    "status": "ok",
                    "train_start": str(train["month"].min().date()),
                    "train_end": str(train["month"].max().date()),
                    "valid_year": int(target_year - 1),
                    "test_year": int(target_year),
                    "train_rows": int(len(train)),
                    "valid_rows": int(len(valid)),
                    "test_rows": int(len(test)),
                    "test_rank_ic": _safe_rank_ic(pred, y_test),
                    "test_r2": _safe_r2(y_test, pred),
                    "selection": selected,
                    "mean_missing_rate": float(missing_rates.mean()),
                    "median_imputation_features": int(medians.shape[0]),
                }
            )

    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame(columns=["gvkey", "permno", "month", "excess_next_ret", "model", "target_year", "prediction"])
    metrics = pd.DataFrame(metric_rows)
    rank_ic = _monthly_rank_ic(predictions)
    deciles = pd.concat([_decile_returns(predictions, model) for model in sorted(predictions["model"].unique())], ignore_index=True) if not predictions.empty else pd.DataFrame()
    summary = _summary(predictions, metrics, deciles, rank_ic) if not predictions.empty else pd.DataFrame()

    output_paths = {
        "predictions": paths.outputs / "predictions" / "walk_forward_predictions.parquet",
        "metrics": paths.outputs / "tables" / "walk_forward_metrics.parquet",
        "monthly_rank_ic": paths.outputs / "tables" / "walk_forward_rank_ic.parquet",
        "deciles": paths.outputs / "tables" / "walk_forward_deciles.parquet",
        "summary": paths.outputs / "tables" / "walk_forward_summary.parquet",
    }
    write_parquet(predictions, output_paths["predictions"])
    write_parquet(metrics, output_paths["metrics"])
    write_parquet(rank_ic, output_paths["monthly_rank_ic"])
    write_parquet(deciles, output_paths["deciles"])
    write_parquet(summary, output_paths["summary"])

    manifest.update(
        {
            "status": "ok" if not predictions.empty else "no_predictions",
            "panel_rows": int(len(panel)),
            "features": xcols,
            "models": models,
            "optuna_trials": int(optuna_trials),
            "min_train_months": int(min_train_months),
            "candidate_years": candidate_years,
            "predictions_rows": int(len(predictions)),
            "metric_rows": int(len(metrics)),
            "summary": summary.to_dict(orient="records") if not summary.empty else [],
            "outputs": {name: str(path) for name, path in output_paths.items()},
        }
    )
    write_json(paths.manifests / "walk_forward_models_manifest.json", manifest)
    return manifest
