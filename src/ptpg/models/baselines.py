from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data_io import write_parquet
from ..manifest import base_manifest, write_json
from ..paths import load_paths


FEATURES = [
    "innovation_signal",
    "grant_count",
    "grant_value_surprise",
    "embedded_grant_count",
    "embedding_grant_value",
    "novelty_self",
    "novelty_market",
    "novelty_self_proxy",
    "crowding_local",
    "patent_stock_value",
    "obsolescence_hazard",
    "obsolescence_hazard_proxy",
    "cpc_breadth",
    "log_me",
    "momentum_12_2",
    "reversal_1",
    "bm",
    "rd_to_assets",
    "profitability",
    "investment",
    "leverage",
    "term_spread_10y2y",
    "credit_spread_baa_aaa",
    "vix_mean",
    "analyst_coverage",
    "analyst_dispersion",
    "novelty_x_real_rate",
    "obsolescence_x_credit",
    "innovation_x_vix",
    "innovation_x_attention",
]


def _safe_spearman(a, b) -> float | None:
    value = pd.Series(a).corr(pd.Series(b).reset_index(drop=True), method="spearman")
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def _load_panel(root) -> pd.DataFrame:
    enriched = root / "data" / "processed" / "monthly_panel_enriched.parquet"
    panel_path = enriched if enriched.exists() else root / "data" / "processed" / "monthly_panel.parquet"
    panel = pd.read_parquet(panel_path)
    panel["month"] = pd.to_datetime(panel["month"])
    for col in FEATURES + ["excess_next_ret", "next_ret"]:
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
    return panel


def _decile_backtest(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for month, g in panel.dropna(subset=["innovation_signal", "excess_next_ret"]).groupby("month"):
        if len(g) < 30 or g["innovation_signal"].nunique() < 10:
            continue
        g = g.copy()
        g["decile"] = pd.qcut(g["innovation_signal"].rank(method="first"), 10, labels=False) + 1
        ew = g.groupby("decile")["excess_next_ret"].mean()
        rows.append(
            {
                "month": month,
                "long": ew.get(10, np.nan),
                "short": ew.get(1, np.nan),
                "long_short": ew.get(10, np.nan) - ew.get(1, np.nan),
                "n": len(g),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["cum_long_short"] = (1 + out["long_short"].fillna(0)).cumprod() - 1
    return out


def _fama_macbeth(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    features = [c for c in FEATURES if c in panel.columns]
    use = ["excess_next_ret", *features]
    for month, g in panel[use + ["month"]].dropna(subset=["excess_next_ret", "innovation_signal"]).groupby("month"):
        xcols = [c for c in features if g[c].notna().sum() >= 20 and g[c].nunique(dropna=True) > 1]
        g = g.dropna(subset=xcols)
        if len(g) < max(40, len(xcols) * 4) or not xcols:
            continue
        y = g["excess_next_ret"].astype(float)
        x = sm.add_constant(g[xcols].astype(float), has_constant="add")
        try:
            fit = sm.OLS(y, x).fit()
            for name, value in fit.params.items():
                rows.append({"month": month, "term": name, "coef": float(value)})
        except Exception:
            continue
    coefs = pd.DataFrame(rows)
    if coefs.empty:
        return coefs
    summary = (
        coefs.groupby("term")["coef"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
    )
    summary["tstat"] = summary["mean"] / (summary["std"] / np.sqrt(summary["n"]))
    return summary.sort_values("term")


def _ml_models(panel: pd.DataFrame) -> dict[str, Any]:
    try:
        import lightgbm as lgb
    except Exception:
        lgb = None
    data = panel.dropna(subset=["excess_next_ret"]).copy()
    xcols = [c for c in FEATURES if c in data.columns]
    for col in xcols:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data[xcols] = data[xcols].replace([np.inf, -np.inf], np.nan).fillna(0).astype(float)
    data = data.sort_values("month")
    if len(data) < 500 or not xcols:
        return {"status": "too_few_rows", "rows": int(len(data))}
    months = sorted(data["month"].dropna().unique())
    train_cut = months[int(len(months) * 0.6)]
    test_cut = months[int(len(months) * 0.8)]
    train = data[data["month"] <= train_cut]
    valid = data[(data["month"] > train_cut) & (data["month"] <= test_cut)]
    test = data[data["month"] > test_cut]
    if len(test) < 50:
        test = valid
    def matrix(frame: pd.DataFrame) -> pd.DataFrame:
        x = frame[xcols].copy()
        for col in xcols:
            x[col] = pd.to_numeric(x[col], errors="coerce")
        return x.replace([np.inf, -np.inf], np.nan).fillna(0).astype(float)

    x_train, y_train = matrix(train), train["excess_next_ret"].astype(float)
    x_test, y_test = matrix(test), test["excess_next_ret"].astype(float)

    enet = make_pipeline(
        StandardScaler(),
        ElasticNetCV(l1_ratio=[0.05, 0.25, 0.5, 0.75, 0.95], alphas=np.logspace(-4, 1, 20), cv=5, max_iter=5000),
    )
    enet.fit(x_train, y_train)
    enet_pred = enet.predict(x_test)
    metrics: dict[str, Any] = {
        "rows": int(len(data)),
        "features": xcols,
        "elastic_net_r2": float(r2_score(y_test, enet_pred)),
        "elastic_net_rank_ic": _safe_spearman(enet_pred, y_test),
    }
    if lgb is not None:
        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=200,
            random_state=1378,
            n_jobs=8,
        )
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        metrics["lightgbm_r2"] = float(r2_score(y_test, pred))
        metrics["lightgbm_rank_ic"] = _safe_spearman(pred, y_test)
        metrics["lightgbm_feature_importance"] = dict(zip(xcols, [float(v) for v in model.feature_importances_]))
    return metrics


def run_train_baselines(root: str | None = None) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "train-baselines")
    panel = _load_panel(paths.root)
    deciles = _decile_backtest(panel)
    fmb = _fama_macbeth(panel)
    metrics = _ml_models(panel)

    decile_out = paths.outputs / "tables" / "decile_backtest.parquet"
    fmb_out = paths.outputs / "tables" / "fama_macbeth.parquet"
    write_parquet(deciles, decile_out)
    write_parquet(fmb, fmb_out)
    manifest.update(
        {
            "panel_rows": int(len(panel)),
            "decile_rows": int(len(deciles)),
            "decile_output": str(decile_out),
            "fama_macbeth_rows": int(len(fmb)),
            "fama_macbeth_output": str(fmb_out),
            "ml_metrics": metrics,
        }
    )
    write_json(paths.manifests / "train_baselines_manifest.json", manifest)
    return manifest
