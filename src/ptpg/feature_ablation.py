from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data_io import write_parquet
from .manifest import base_manifest, write_json
from .models.baselines import FEATURES
from .paths import load_paths
from .walk_forward import (
    _load_panel,
    _predict_elastic_net,
    _predict_lightgbm,
    _prepare_matrices,
    _safe_r2,
    _safe_rank_ic,
    _select_elastic_net,
    _select_lightgbm,
)


CONTROL_FEATURES = [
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
]

WRDS_PATENT_FEATURES = [
    "innovation_signal",
    "innovation_signal_wrds_proxy",
    "grant_count",
    "grant_value_sum",
    "grant_value_mean",
    "grant_value_surprise",
    "patent_stock_count",
    "patent_stock_value",
    "backward_cites_sum",
    "science_link_mean",
    "intangible_gap_proxy",
    "novelty_self_proxy",
    "crowding_market_proxy",
    "obsolescence_hazard_proxy",
]

SEMANTIC_FEATURES = [
    "embedded_grant_count",
    "embedding_grant_value",
    "novelty_self",
    "novelty_market",
    "crowding_local",
    "obsolescence_hazard",
    "cpc_breadth",
]

INTERACTION_FEATURES = [
    "novelty_x_real_rate",
    "obsolescence_x_credit",
    "innovation_x_vix",
    "innovation_x_attention",
]

FORBIDDEN_FEATURE_TOKENS = ("forward_cite", "future")
FACTOR_COLS = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
DEFAULT_COST_BPS = [5, 10, 25, 50]


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value not in seen:
            out.append(value)
            seen.add(value)
    return out


def _safe_feature(col: str) -> bool:
    low = col.lower()
    return not any(token in low for token in FORBIDDEN_FEATURE_TOKENS)


def _available(panel: pd.DataFrame, candidates: list[str]) -> list[str]:
    out: list[str] = []
    for col in candidates:
        if col in panel.columns and _safe_feature(col) and pd.to_numeric(panel[col], errors="coerce").notna().sum() > 0:
            out.append(col)
    return out


def _feature_groups(panel: pd.DataFrame) -> dict[str, list[str]]:
    controls = _available(panel, CONTROL_FEATURES)
    wrds = _available(panel, WRDS_PATENT_FEATURES)
    semantic = _available(panel, SEMANTIC_FEATURES)
    interactions = _available(panel, INTERACTION_FEATURES)
    full_candidates = _dedupe([*FEATURES, *CONTROL_FEATURES, *WRDS_PATENT_FEATURES, *SEMANTIC_FEATURES, *INTERACTION_FEATURES])
    groups = {
        "controls_only": controls,
        "wrds_patent": _dedupe([*controls, *wrds]),
        "semantic_patent": _dedupe([*controls, *semantic]),
        "full": _available(panel, full_candidates),
    }
    return {name: cols for name, cols in groups.items() if cols and (name == "controls_only" or len(cols) > len(controls))}


def _model_group_key(model: str, feature_group: str) -> str:
    return f"{model}:{feature_group}"


def _monthly_rank_ic(predictions: pd.DataFrame, min_month_obs: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if predictions.empty:
        return pd.DataFrame()
    for (model, feature_group, month), g in predictions.dropna(subset=["prediction", "excess_next_ret"]).groupby(["model", "feature_group", "month"]):
        if len(g) < min_month_obs or g["prediction"].nunique() < 5:
            continue
        rank_ic = _safe_rank_ic(g["prediction"].to_numpy(), g["excess_next_ret"].to_numpy())
        if rank_ic is not None:
            rows.append(
                {
                    "model": model,
                    "feature_group": feature_group,
                    "model_group": _model_group_key(model, feature_group),
                    "month": month,
                    "rank_ic": rank_ic,
                    "n": int(len(g)),
                }
            )
    return pd.DataFrame(rows)


def _decile_returns(predictions: pd.DataFrame, min_month_obs: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if predictions.empty:
        return pd.DataFrame()
    prev_sets: dict[tuple[str, str], tuple[set[str], set[str]]] = {}
    use = predictions.dropna(subset=["prediction", "excess_next_ret"]).sort_values(["model", "feature_group", "month"])
    for (model, feature_group, month), g in use.groupby(["model", "feature_group", "month"], sort=True):
        if len(g) < min_month_obs or g["prediction"].nunique() < 10:
            continue
        g = g.copy()
        try:
            g["decile"] = pd.qcut(g["prediction"].rank(method="first"), 10, labels=False) + 1
        except ValueError:
            continue
        means = g.groupby("decile")["excess_next_ret"].mean()
        long_names = set(g.loc[g["decile"].eq(10), "permno"].astype(str))
        short_names = set(g.loc[g["decile"].eq(1), "permno"].astype(str))
        key = (str(model), str(feature_group))
        if key not in prev_sets:
            turnover = 1.0
        else:
            prev_long, prev_short = prev_sets[key]
            long_turn = 1 - len(long_names & prev_long) / max(len(long_names), 1)
            short_turn = 1 - len(short_names & prev_short) / max(len(short_names), 1)
            turnover = float((long_turn + short_turn) / 2)
        prev_sets[key] = (long_names, short_names)
        rows.append(
            {
                "model": model,
                "feature_group": feature_group,
                "model_group": _model_group_key(model, feature_group),
                "month": month,
                "high_low": means.get(10, np.nan) - means.get(1, np.nan),
                "high": means.get(10, np.nan),
                "low": means.get(1, np.nan),
                "turnover": turnover,
                "n": int(len(g)),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["cum_high_low"] = out.groupby(["model", "feature_group"])["high_low"].transform(lambda x: (1 + x.fillna(0)).cumprod() - 1)
    return out


def _tstat(values: pd.Series) -> float | None:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if len(clean) <= 2 or clean.std(ddof=1) <= 0:
        return None
    return float(clean.mean() / (clean.std(ddof=1) / np.sqrt(len(clean))))


def _nw_summary(values: pd.Series, maxlags: int = 6) -> dict[str, float | int | None]:
    clean = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return {"mean": None, "tstat": None, "n": 0}
    if len(clean) <= 2 or clean.std(ddof=1) <= 0:
        return {"mean": float(clean.mean()), "tstat": None, "n": int(len(clean))}
    fit = sm.OLS(clean.astype(float), np.ones((len(clean), 1))).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": min(maxlags, len(clean) - 1)},
    )
    return {"mean": float(clean.mean()), "tstat": float(fit.tvalues.iloc[0]), "n": int(len(clean))}


def _perf_stats(returns: pd.Series) -> dict[str, float | None]:
    r = pd.to_numeric(returns, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if r.empty:
        return {"mean_return": None, "annualized_return": None, "volatility": None, "sharpe": None, "max_drawdown": None}
    mean = float(r.mean())
    ann = float(mean * 12)
    vol = float(r.std(ddof=1) * np.sqrt(12)) if len(r) > 1 else None
    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    return {
        "mean_return": mean,
        "annualized_return": ann,
        "volatility": vol,
        "sharpe": float(ann / vol) if vol and vol > 0 else None,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else None,
    }


def _costs(deciles: pd.DataFrame, cost_bps: list[int]) -> pd.DataFrame:
    if deciles.empty or not {"high_low", "turnover"}.issubset(deciles.columns):
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (model, feature_group), group in deciles.groupby(["model", "feature_group"]):
        for cost in cost_bps:
            net = pd.to_numeric(group["high_low"], errors="coerce") - pd.to_numeric(group["turnover"], errors="coerce").fillna(0) * (2 * int(cost) / 10_000)
            nw = _nw_summary(net)
            perf = _perf_stats(net)
            rows.append(
                {
                    "model": model,
                    "feature_group": feature_group,
                    "model_group": _model_group_key(str(model), str(feature_group)),
                    "cost_bps_one_way": int(cost),
                    "net_mean_return": perf["mean_return"],
                    "net_annualized_return": perf["annualized_return"],
                    "net_sharpe": perf["sharpe"],
                    "net_max_drawdown": perf["max_drawdown"],
                    "net_tstat_hac": nw["tstat"],
                    "n_months": nw["n"],
                    "mean_turnover": float(pd.to_numeric(group["turnover"], errors="coerce").mean()),
                }
            )
    return pd.DataFrame(rows)


def _factor_alpha(deciles: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    if deciles.empty or not {"month", "high_low"}.issubset(deciles.columns):
        return pd.DataFrame()
    factor_cols = [col for col in FACTOR_COLS if col in panel.columns]
    if "mktrf" not in factor_cols:
        return pd.DataFrame()
    factors = panel[["month", *factor_cols]].drop_duplicates("month")
    specs = {
        "capm": ["mktrf"],
        "ff3": ["mktrf", "smb", "hml"],
        "ff5": ["mktrf", "smb", "hml", "rmw", "cma"],
        "ff5_mom": ["mktrf", "smb", "hml", "rmw", "cma", "umd"],
    }
    rows: list[dict[str, Any]] = []
    for (model, feature_group), group in deciles.groupby(["model", "feature_group"]):
        data = group.merge(factors, on="month", how="left")
        for spec, cols in specs.items():
            if any(col not in data.columns for col in cols):
                continue
            reg = data[["high_low", *cols]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(reg) < 24:
                continue
            fit = sm.OLS(reg["high_low"].astype(float), sm.add_constant(reg[cols].astype(float), has_constant="add")).fit(
                cov_type="HAC",
                cov_kwds={"maxlags": min(6, len(reg) - 1)},
            )
            rows.append(
                {
                    "model": model,
                    "feature_group": feature_group,
                    "model_group": _model_group_key(str(model), str(feature_group)),
                    "spec": spec,
                    "alpha_monthly": float(fit.params.get("const", np.nan)),
                    "alpha_annualized": float(fit.params.get("const", np.nan) * 12),
                    "alpha_tstat_hac": float(fit.tvalues.get("const", np.nan)),
                    "n_months": int(len(reg)),
                }
            )
    return pd.DataFrame(rows)


def _incremental_returns(deciles: pd.DataFrame, cost_bps: list[int]) -> pd.DataFrame:
    required = {"model", "feature_group", "month", "high_low", "turnover"}
    if deciles.empty or not required.issubset(deciles.columns):
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    use = deciles.copy()
    use["month"] = pd.to_datetime(use["month"])
    for model, model_rows in use.groupby("model"):
        controls = model_rows[model_rows["feature_group"].eq("controls_only")][["month", "high_low", "turnover"]].copy()
        if controls.empty:
            continue
        controls = controls.rename(columns={"high_low": "control_high_low", "turnover": "control_turnover"})
        for feature_group, group in model_rows[~model_rows["feature_group"].eq("controls_only")].groupby("feature_group"):
            paired = group.merge(controls, on="month", how="inner")
            if paired.empty:
                continue
            group_gross = pd.to_numeric(paired["high_low"], errors="coerce")
            control_gross = pd.to_numeric(paired["control_high_low"], errors="coerce")
            group_turn = pd.to_numeric(paired["turnover"], errors="coerce").fillna(0.0)
            control_turn = pd.to_numeric(paired["control_turnover"], errors="coerce").fillna(0.0)
            gross_diff = group_gross - control_gross
            for row_idx, row in enumerate(paired.itertuples(index=False)):
                rows.append(
                    {
                        "model": str(model),
                        "feature_group": str(feature_group),
                        "base_feature_group": "controls_only",
                        "comparison": f"{feature_group}_minus_controls",
                        "month": pd.Timestamp(row.month),
                        "return_type": "gross",
                        "cost_bps_one_way": np.nan,
                        "group_return": float(group_gross.iloc[row_idx]) if pd.notna(group_gross.iloc[row_idx]) else np.nan,
                        "control_return": float(control_gross.iloc[row_idx]) if pd.notna(control_gross.iloc[row_idx]) else np.nan,
                        "incremental_return": float(gross_diff.iloc[row_idx]) if pd.notna(gross_diff.iloc[row_idx]) else np.nan,
                        "group_turnover": float(group_turn.iloc[row_idx]),
                        "control_turnover": float(control_turn.iloc[row_idx]),
                        "incremental_turnover": float(group_turn.iloc[row_idx] - control_turn.iloc[row_idx]),
                    }
                )
            for cost in cost_bps:
                drag = 2 * int(cost) / 10_000
                group_net = group_gross - group_turn * drag
                control_net = control_gross - control_turn * drag
                net_diff = group_net - control_net
                for row_idx, row in enumerate(paired.itertuples(index=False)):
                    rows.append(
                        {
                            "model": str(model),
                            "feature_group": str(feature_group),
                            "base_feature_group": "controls_only",
                            "comparison": f"{feature_group}_minus_controls",
                            "month": pd.Timestamp(row.month),
                            "return_type": "net",
                            "cost_bps_one_way": int(cost),
                            "group_return": float(group_net.iloc[row_idx]) if pd.notna(group_net.iloc[row_idx]) else np.nan,
                            "control_return": float(control_net.iloc[row_idx]) if pd.notna(control_net.iloc[row_idx]) else np.nan,
                            "incremental_return": float(net_diff.iloc[row_idx]) if pd.notna(net_diff.iloc[row_idx]) else np.nan,
                            "group_turnover": float(group_turn.iloc[row_idx]),
                            "control_turnover": float(control_turn.iloc[row_idx]),
                            "incremental_turnover": float(group_turn.iloc[row_idx] - control_turn.iloc[row_idx]),
                        }
                    )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["cum_incremental_return"] = out.groupby(["model", "feature_group", "return_type", "cost_bps_one_way"], dropna=False)["incremental_return"].transform(lambda x: (1 + x.fillna(0)).cumprod() - 1)
    return out


def _incremental_summary(incremental: pd.DataFrame) -> pd.DataFrame:
    if incremental.empty or "incremental_return" not in incremental.columns:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    group_cols = ["model", "feature_group", "comparison", "return_type", "cost_bps_one_way"]
    for keys, group in incremental.groupby(group_cols, dropna=False):
        model, feature_group, comparison, return_type, cost = keys
        inc = pd.to_numeric(group["incremental_return"], errors="coerce")
        stats = _nw_summary(inc)
        perf = _perf_stats(inc)
        rows.append(
            {
                "model": str(model),
                "feature_group": str(feature_group),
                "base_feature_group": "controls_only",
                "comparison": str(comparison),
                "return_type": str(return_type),
                "cost_bps_one_way": None if pd.isna(cost) else int(cost),
                "n_months": stats["n"],
                "start_month": str(pd.to_datetime(group["month"]).min().date()),
                "end_month": str(pd.to_datetime(group["month"]).max().date()),
                "group_annualized_return": float(pd.to_numeric(group["group_return"], errors="coerce").mean() * 12),
                "control_annualized_return": float(pd.to_numeric(group["control_return"], errors="coerce").mean() * 12),
                "incremental_annualized_return": perf["annualized_return"],
                "incremental_tstat_hac": stats["tstat"],
                "incremental_sharpe": perf["sharpe"],
                "incremental_max_drawdown": perf["max_drawdown"],
                "mean_group_turnover": float(pd.to_numeric(group["group_turnover"], errors="coerce").mean()),
                "mean_control_turnover": float(pd.to_numeric(group["control_turnover"], errors="coerce").mean()),
                "mean_incremental_turnover": float(pd.to_numeric(group["incremental_turnover"], errors="coerce").mean()),
            }
        )
    order = {"wrds_patent": 1, "semantic_patent": 2, "full": 3}
    summary = pd.DataFrame(rows)
    summary["feature_group_order"] = summary["feature_group"].map(order).fillna(99).astype(int)
    summary["cost_order"] = pd.to_numeric(summary["cost_bps_one_way"], errors="coerce").fillna(-1).astype(int)
    return summary.sort_values(["model", "feature_group_order", "return_type", "cost_order"]).drop(columns=["feature_group_order", "cost_order"])


def _incremental_alpha(incremental: pd.DataFrame, panel: pd.DataFrame, min_months: int = 24) -> pd.DataFrame:
    if incremental.empty or "incremental_return" not in incremental.columns:
        return pd.DataFrame()
    factor_cols = [col for col in FACTOR_COLS if col in panel.columns]
    if "mktrf" not in factor_cols:
        return pd.DataFrame()
    factors = panel[["month", *factor_cols]].drop_duplicates("month")
    specs = {
        "capm": ["mktrf"],
        "ff3": ["mktrf", "smb", "hml"],
        "ff5": ["mktrf", "smb", "hml", "rmw", "cma"],
        "ff5_mom": ["mktrf", "smb", "hml", "rmw", "cma", "umd"],
    }
    rows: list[dict[str, Any]] = []
    data = incremental.merge(factors, on="month", how="left")
    group_cols = ["model", "feature_group", "comparison", "return_type", "cost_bps_one_way"]
    for keys, group in data.groupby(group_cols, dropna=False):
        model, feature_group, comparison, return_type, cost = keys
        for spec, cols in specs.items():
            if any(col not in group.columns for col in cols):
                continue
            reg = group[["incremental_return", *cols]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(reg) < min_months:
                continue
            fit = sm.OLS(reg["incremental_return"].astype(float), sm.add_constant(reg[cols].astype(float), has_constant="add")).fit(
                cov_type="HAC",
                cov_kwds={"maxlags": min(6, len(reg) - 1)},
            )
            rows.append(
                {
                    "model": str(model),
                    "feature_group": str(feature_group),
                    "base_feature_group": "controls_only",
                    "comparison": str(comparison),
                    "return_type": str(return_type),
                    "cost_bps_one_way": None if pd.isna(cost) else int(cost),
                    "spec": spec,
                    "alpha_monthly": float(fit.params.get("const", np.nan)),
                    "alpha_annualized": float(fit.params.get("const", np.nan) * 12),
                    "alpha_tstat_hac": float(fit.tvalues.get("const", np.nan)),
                    "n_months": int(len(reg)),
                }
            )
    return pd.DataFrame(rows)


def _summary(predictions: pd.DataFrame, metrics: pd.DataFrame, deciles: pd.DataFrame, rank_ic: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (model, feature_group), g in predictions.groupby(["model", "feature_group"]):
        y = g["excess_next_ret"].to_numpy(dtype="float32")
        pred = g["prediction"].to_numpy(dtype="float32")
        monthly = rank_ic[(rank_ic["model"].eq(model)) & (rank_ic["feature_group"].eq(feature_group))] if not rank_ic.empty else pd.DataFrame()
        dec = deciles[(deciles["model"].eq(model)) & (deciles["feature_group"].eq(feature_group))] if not deciles.empty else pd.DataFrame()
        years = metrics.loc[(metrics["model"].eq(model)) & (metrics["feature_group"].eq(feature_group)) & (metrics["status"].eq("ok")), "target_year"].unique()
        rows.append(
            {
                "model": model,
                "feature_group": feature_group,
                "model_group": _model_group_key(model, feature_group),
                "feature_count": int(len(groups.get(feature_group, []))),
                "features_csv": ",".join(groups.get(feature_group, [])),
                "rows": int(len(g)),
                "start_month": str(g["month"].min().date()) if len(g) else None,
                "end_month": str(g["month"].max().date()) if len(g) else None,
                "rank_ic_pooled": _safe_rank_ic(pred, y),
                "r2_pooled": _safe_r2(y, pred),
                "mean_monthly_rank_ic": float(monthly["rank_ic"].mean()) if not monthly.empty else None,
                "monthly_rank_ic_tstat": _tstat(monthly["rank_ic"]) if not monthly.empty else None,
                "annualized_high_low": float(dec["high_low"].mean() * 12) if not dec.empty else None,
                "high_low_tstat": _tstat(dec["high_low"]) if not dec.empty else None,
                "mean_turnover": float(pd.to_numeric(dec["turnover"], errors="coerce").mean()) if not dec.empty and "turnover" in dec else None,
                "target_years": sorted(int(x) for x in years),
            }
        )
    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    for col in ["rank_ic_pooled", "r2_pooled", "mean_monthly_rank_ic", "annualized_high_low"]:
        summary[f"delta_{col}_vs_controls"] = np.nan
    for model, idx in summary.groupby("model").groups.items():
        model_rows = summary.loc[list(idx)]
        base = model_rows[model_rows["feature_group"].eq("controls_only")]
        if base.empty:
            continue
        base_row = base.iloc[0]
        for col in ["rank_ic_pooled", "r2_pooled", "mean_monthly_rank_ic", "annualized_high_low"]:
            summary.loc[list(idx), f"delta_{col}_vs_controls"] = pd.to_numeric(model_rows[col], errors="coerce") - pd.to_numeric(pd.Series([base_row[col]]), errors="coerce").iloc[0]
    order = {"controls_only": 0, "wrds_patent": 1, "semantic_patent": 2, "full": 3}
    summary["feature_group_order"] = summary["feature_group"].map(order).fillna(99).astype(int)
    return summary.sort_values(["model", "feature_group_order"]).drop(columns=["feature_group_order"])


def _economics_summary(summary: pd.DataFrame, costs: pd.DataFrame, alpha: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    econ = summary[
        [
            "model",
            "feature_group",
            "model_group",
            "annualized_high_low",
            "high_low_tstat",
            "mean_turnover",
            "mean_monthly_rank_ic",
            "monthly_rank_ic_tstat",
        ]
    ].copy()
    if not costs.empty and {"cost_bps_one_way", "net_annualized_return"}.issubset(costs.columns):
        preferred_cost = 10 if 10 in set(costs["cost_bps_one_way"].astype(int)) else int(costs["cost_bps_one_way"].astype(int).min())
        net = costs[costs["cost_bps_one_way"].astype(int).eq(preferred_cost)][
            ["model", "feature_group", "net_annualized_return", "net_tstat_hac", "net_sharpe", "cost_bps_one_way"]
        ].copy()
        net = net.rename(
            columns={
                "net_annualized_return": "net_annualized_return_preferred_cost",
                "net_tstat_hac": "net_tstat_hac_preferred_cost",
                "net_sharpe": "net_sharpe_preferred_cost",
                "cost_bps_one_way": "preferred_cost_bps_one_way",
            }
        )
        econ = econ.merge(net, on=["model", "feature_group"], how="left")
    if not alpha.empty and {"spec", "alpha_annualized"}.issubset(alpha.columns):
        spec_order = ["ff5_mom", "ff5", "ff3", "capm"]
        use = alpha[alpha["spec"].isin(spec_order)].copy()
        if not use.empty:
            use["spec_order"] = use["spec"].map({spec: idx for idx, spec in enumerate(spec_order)})
            use = use.sort_values(["model", "feature_group", "spec_order"]).drop_duplicates(["model", "feature_group"])
            use = use[["model", "feature_group", "spec", "alpha_annualized", "alpha_tstat_hac"]].rename(
                columns={"spec": "alpha_spec", "alpha_annualized": "preferred_alpha_annualized", "alpha_tstat_hac": "preferred_alpha_tstat_hac"}
            )
            econ = econ.merge(use, on=["model", "feature_group"], how="left")
    order = {"controls_only": 0, "wrds_patent": 1, "semantic_patent": 2, "full": 3}
    econ["feature_group_order"] = econ["feature_group"].map(order).fillna(99).astype(int)
    return econ.sort_values(["model", "feature_group_order"]).drop(columns=["feature_group_order"])


def _json_selection(selected: dict[str, Any]) -> str:
    return json.dumps(selected, sort_keys=True, default=str)


def run_feature_ablation(
    root: str | None = None,
    optuna_trials: int = 0,
    min_train_months: int = 36,
    models: list[str] | None = None,
    cpu_threads: int = 8,
    min_month_obs: int = 30,
    cost_bps: list[int] | None = None,
) -> dict[str, Any]:
    paths = load_paths(root)
    manifest = base_manifest(paths.root, "feature-ablation")
    panel, _ = _load_panel(paths)
    models = models or ["elastic_net", "lightgbm"]
    cost_bps = cost_bps or DEFAULT_COST_BPS
    groups = _feature_groups(panel)
    if not groups:
        manifest.update({"status": "no_features", "panel_rows": int(len(panel))})
        write_json(paths.manifests / "feature_ablation_manifest.json", manifest)
        return manifest

    months_by_year = panel.groupby("year")["month"].nunique()
    candidate_years = [int(year) for year in sorted(months_by_year.index) if year - 1 in months_by_year.index]
    prediction_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []

    for feature_group, xcols in groups.items():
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
                    metric_rows.append(
                        {
                            "model": model_name,
                            "feature_group": feature_group,
                            "target_year": int(target_year),
                            "status": selected.get("status", "failed"),
                            "selection_json": _json_selection(selected),
                            "feature_count": int(len(xcols)),
                        }
                    )
                    continue
                keep = test[["gvkey", "permno", "month", "excess_next_ret"]].copy()
                keep["model"] = model_name
                keep["feature_group"] = feature_group
                keep["model_group"] = _model_group_key(model_name, feature_group)
                keep["target_year"] = int(target_year)
                keep["prediction"] = pred
                prediction_frames.append(keep)
                metric_rows.append(
                    {
                        "model": model_name,
                        "feature_group": feature_group,
                        "model_group": _model_group_key(model_name, feature_group),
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
                        "selection_json": _json_selection(selected),
                        "feature_count": int(len(xcols)),
                        "features_csv": ",".join(xcols),
                        "mean_missing_rate": float(missing_rates.mean()),
                        "median_imputation_features": int(medians.shape[0]),
                    }
                )

    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame(columns=["gvkey", "permno", "month", "excess_next_ret", "model", "feature_group", "model_group", "target_year", "prediction"])
    metrics = pd.DataFrame(metric_rows)
    rank_ic = _monthly_rank_ic(predictions, min_month_obs=min_month_obs)
    deciles = _decile_returns(predictions, min_month_obs=min_month_obs)
    costs = _costs(deciles, cost_bps=cost_bps)
    alpha = _factor_alpha(deciles, panel)
    incremental = _incremental_returns(deciles, cost_bps=cost_bps)
    incremental_summary = _incremental_summary(incremental)
    incremental_alpha = _incremental_alpha(incremental, panel)
    summary = _summary(predictions, metrics, deciles, rank_ic, groups) if not predictions.empty else pd.DataFrame()
    economics = _economics_summary(summary, costs, alpha) if not summary.empty else pd.DataFrame()

    output_paths = {
        "predictions": paths.outputs / "predictions" / "feature_ablation_predictions.parquet",
        "metrics": paths.outputs / "tables" / "feature_ablation_metrics.parquet",
        "monthly_rank_ic": paths.outputs / "tables" / "feature_ablation_rank_ic.parquet",
        "deciles": paths.outputs / "tables" / "feature_ablation_deciles.parquet",
        "costs": paths.outputs / "tables" / "feature_ablation_costs.parquet",
        "alpha": paths.outputs / "tables" / "feature_ablation_alpha.parquet",
        "incremental_returns": paths.outputs / "tables" / "feature_ablation_incremental_returns.parquet",
        "incremental_summary": paths.outputs / "tables" / "feature_ablation_incremental_summary.parquet",
        "incremental_alpha": paths.outputs / "tables" / "feature_ablation_incremental_alpha.parquet",
        "summary": paths.outputs / "tables" / "feature_ablation_summary.parquet",
        "economics": paths.outputs / "tables" / "feature_ablation_economics.parquet",
    }
    write_parquet(predictions, output_paths["predictions"])
    write_parquet(metrics, output_paths["metrics"])
    write_parquet(rank_ic, output_paths["monthly_rank_ic"])
    write_parquet(deciles, output_paths["deciles"])
    write_parquet(costs, output_paths["costs"])
    write_parquet(alpha, output_paths["alpha"])
    write_parquet(incremental, output_paths["incremental_returns"])
    write_parquet(incremental_summary, output_paths["incremental_summary"])
    write_parquet(incremental_alpha, output_paths["incremental_alpha"])
    write_parquet(summary, output_paths["summary"])
    write_parquet(economics, output_paths["economics"])

    manifest.update(
        {
            "status": "ok" if not predictions.empty else "no_predictions",
            "panel_rows": int(len(panel)),
            "feature_groups": groups,
            "models": models,
            "optuna_trials": int(optuna_trials),
            "min_train_months": int(min_train_months),
            "min_month_obs": int(min_month_obs),
            "cost_bps": [int(x) for x in cost_bps],
            "candidate_years": candidate_years,
            "predictions_rows": int(len(predictions)),
            "metric_rows": int(len(metrics)),
            "cost_rows": int(len(costs)),
            "alpha_rows": int(len(alpha)),
            "incremental_rows": int(len(incremental)),
            "incremental_summary_rows": int(len(incremental_summary)),
            "incremental_alpha_rows": int(len(incremental_alpha)),
            "economics_rows": int(len(economics)),
            "incremental_summary": incremental_summary.to_dict(orient="records") if not incremental_summary.empty else [],
            "summary": summary.to_dict(orient="records") if not summary.empty else [],
            "outputs": {name: str(path) for name, path in output_paths.items()},
        }
    )
    write_json(paths.manifests / "feature_ablation_manifest.json", manifest)
    return manifest
