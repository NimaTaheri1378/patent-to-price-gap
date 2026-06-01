from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .pipeline import write_stage_placeholder
from .public_check import run_public_check
from .schema_audit import run_schema_audit
from .smoke_pull import run_smoke_pull
from .source_profile import run_source_profile
from .extract_wrds import run_extract_test_assets, run_extract_wrds
from .build_panels import run_build_panels
from .models.baselines import run_train_baselines
from .models.gpu_encoder import run_train_gpu_encoder
from .models.patent_set_encoder import run_train_patent_set_encoder
from .patent_enrichment import run_enrich_patents
from .embeddings import run_embed_patents
from .technology_features import run_build_technology_features
from .evaluation import run_evaluate_portfolios
from .empirical_extensions import run_empirical_extensions
from .factor_exposures import run_factor_exposure_diagnostics
from .feature_ablation import run_feature_ablation
from .holding_period import run_holding_period_diagnostics
from .risk_diagnostics import run_portfolio_risk_diagnostics
from .walk_forward import run_walk_forward_models
from .robustness import run_robustness_diagnostics
from .statistical_validation import run_statistical_validation
from .interpretability import run_model_interpretability
from .model_selection import run_model_selection_diagnostics
from .beta_neutral import run_beta_neutral_diagnostics
from .industry_neutral import run_industry_neutral_diagnostics
from .stability_diagnostics import run_strategy_stability_diagnostics
from .implementation_strategies import run_implementation_strategy_diagnostics
from .pricing_errors import run_pricing_error_diagnostics
from .channel_diagnostics import run_channel_diagnostics
from .cost_drag import run_cost_drag_diagnostics
from .capacity_diagnostics import run_capacity_diagnostics
from .macro_interactions import run_macro_interaction_diagnostics
from .strategy_selection import run_strategy_selection
from .odp_download import run_download_odp_product
from .viz.figures import run_make_figures


SENSITIVE_KEY_TOKENS = ("PASSWORD", "SECRET", "TOKEN", "API_KEY")


def _redact_payload(value):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if any(token in str(key).upper() for token in SENSITIVE_KEY_TOKENS):
                out[key] = "***REDACTED***"
            else:
                out[key] = _redact_payload(item)
        return out
    if isinstance(value, list):
        return [_redact_payload(item) for item in value]
    return value


def _print(payload: dict) -> None:
    print(json.dumps(_redact_payload(payload), indent=2, sort_keys=True, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(prog="ptpg", description="Patent-to-Price Gap pipeline")
    parser.add_argument("--root", default=None, help="Project root. Defaults to current directory.")
    root_parent = argparse.ArgumentParser(add_help=False)
    root_parent.add_argument("--root", default=argparse.SUPPRESS, help="Project root. Defaults to current directory.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("schema-audit", parents=[root_parent], help="Audit WRDS schemas/tables/columns and write schema_map.yml")
    sub.add_parser("profile-sources", parents=[root_parent], help="Count rows and date coverage for canonical source tables")

    smoke = sub.add_parser("smoke-pull", parents=[root_parent], help="Pull tiny WRDS samples from top candidate tables")
    smoke.add_argument("--limit", type=int, default=5)

    extract = sub.add_parser("extract-wrds", parents=[root_parent], help="Extract WRDS source data to sharded Parquet")
    extract.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    extract.add_argument("--start-year", type=int, default=1982)
    extract.add_argument("--end-year", type=int, default=2026)
    extract.add_argument("--limit", type=int, default=None)
    test_assets = sub.add_parser("extract-test-assets", parents=[root_parent], help="Extract small French benchmark test-asset portfolios")
    test_assets.add_argument("--start-year", type=int, default=1989)
    test_assets.add_argument("--end-year", type=int, default=2026)

    sub.add_parser("build-panels", parents=[root_parent], help="Build monthly firm panel and patent grant event panel")

    enrich = sub.add_parser("enrich-patents", parents=[root_parent], help="Enrich WRDS patent IDs with public title, abstract, and CPC fields")
    enrich.add_argument("--mode", choices=["auto", "bulk", "api"], default="auto")
    enrich.add_argument("--max-patents", type=int, default=50_000)
    enrich.add_argument("--all-linked", action="store_true", help="Ignore --max-patents and enrich all linked patents")
    enrich.add_argument("--chunksize", type=int, default=250_000)
    enrich.add_argument("--api-endpoint", default="https://api.patentsview.org/patents/query")

    odp = sub.add_parser("download-odp-product", parents=[root_parent], help="Download USPTO ODP product files with USPTO_ODP_API_KEY")
    odp.add_argument("--product-id", default="pvgpatdis")
    odp.add_argument("--start-year", type=int, default=2011)
    odp.add_argument("--end-year", type=int, default=2019)
    odp.add_argument("--max-files", type=int, default=None)
    odp.add_argument("--include-pattern", default=None, help="Regex matched against ODP file names/URLs before download")
    odp.add_argument("--api-base", default="https://api.uspto.gov/api/v1/datasets/products")

    embed = sub.add_parser("embed-patents", parents=[root_parent], help="Embed enriched patent text with PatentSBERTa or a deterministic fallback")
    embed.add_argument("--model-name", default=None)
    embed.add_argument("--max-patents", type=int, default=None)
    embed.add_argument("--batch-size", type=int, default=256)
    embed.add_argument("--no-hash-fallback", action="store_true")

    tech = sub.add_parser("build-technology-features", parents=[root_parent], help="Build technology-space novelty, crowding, and obsolescence features")
    tech.add_argument("--trailing-months", type=int, default=60)

    sub.add_parser("train-baselines", parents=[root_parent], help="Run sorts, Fama-MacBeth, Elastic Net, and LightGBM")
    gpu = sub.add_parser("train-gpu-encoder", parents=[root_parent], help="Train GPU patent-state model")
    gpu.add_argument("--epochs", type=int, default=20)
    gpu.add_argument("--batch-size", type=int, default=4096)

    pset = sub.add_parser("train-patent-set-encoder", parents=[root_parent], help="Train a GPU model over active patent embedding sets")
    pset.add_argument("--epochs", type=int, default=12)
    pset.add_argument("--batch-size", type=int, default=512)
    pset.add_argument("--max-patents-per-set", type=int, default=64)
    pset.add_argument("--hidden-dim", type=int, default=128)
    pset.add_argument("--max-rows", type=int, default=None)

    sub.add_parser("backtest", parents=[root_parent], help="Alias for train-baselines")
    evaluate = sub.add_parser("evaluate-portfolios", parents=[root_parent], help="Compute cost-aware portfolio and factor-alpha diagnostics")
    evaluate.add_argument("--cost-bps", default="5,10,25,50")
    sleeves = sub.add_parser("portfolio-sleeves", parents=[root_parent], help="Run broad, patent-intensive, and event-sleeve portfolio diagnostics")
    sleeves.add_argument("--cost-bps", default="5,10,25,50")
    sleeves.add_argument("--min-month-obs", type=int, default=40)
    sleeves.add_argument("--quantiles", type=int, default=10)
    empirical = sub.add_parser("empirical-extensions", parents=[root_parent], help="Run robustness, horse-race, state, and event-heterogeneity tests")
    empirical.add_argument("--min-month-obs", type=int, default=40)
    empirical.add_argument("--quantiles", type=int, default=10)
    walk = sub.add_parser("walk-forward-models", parents=[root_parent], help="Run strict annual walk-forward Elastic Net and LightGBM horse races")
    walk.add_argument("--optuna-trials", type=int, default=0)
    walk.add_argument("--min-train-months", type=int, default=36)
    walk.add_argument("--models", default="elastic_net,lightgbm")
    walk.add_argument("--cpu-threads", type=int, default=8)
    ablation = sub.add_parser("feature-ablation", parents=[root_parent], help="Run strict walk-forward controls/WRDS/semantic feature ablations")
    ablation.add_argument("--optuna-trials", type=int, default=0)
    ablation.add_argument("--min-train-months", type=int, default=36)
    ablation.add_argument("--models", default="elastic_net,lightgbm")
    ablation.add_argument("--cpu-threads", type=int, default=8)
    ablation.add_argument("--min-month-obs", type=int, default=30)
    ablation.add_argument("--cost-bps", default="5,10,25,50")
    holding = sub.add_parser("holding-period-diagnostics", parents=[root_parent], help="Evaluate walk-forward scores over multi-month holding windows")
    holding.add_argument("--horizons", default="1,3,6,12")
    holding.add_argument("--quantiles", type=int, default=10)
    holding.add_argument("--min-month-obs", type=int, default=30)
    risk = sub.add_parser("portfolio-risk-diagnostics", parents=[root_parent], help="Summarize portfolio Sharpe, Sortino, drawdown, and tail risk")
    risk.add_argument("--cost-bps", type=int, default=10)
    cost_drag = sub.add_parser("cost-drag-diagnostics", parents=[root_parent], help="Run one-way and two-way transaction-cost drag diagnostics")
    cost_drag.add_argument("--cost-bps", default="5,10,25,50")
    exposure = sub.add_parser("factor-exposure-diagnostics", parents=[root_parent], help="Decompose portfolio returns into factor loadings and alphas")
    exposure.add_argument("--min-months", type=int, default=24)
    capacity = sub.add_parser("capacity-diagnostics", parents=[root_parent], help="Run ADV-bucket capacity and participation diagnostics")
    capacity.add_argument("--aum-millions", type=float, default=100.0)
    capacity.add_argument("--adv-cap", type=float, default=0.05)
    capacity.add_argument("--quantiles", type=int, default=10)
    capacity.add_argument("--min-month-obs", type=int, default=100)
    capacity.add_argument("--min-bucket-obs", type=int, default=50)
    macro = sub.add_parser("macro-interactions", parents=[root_parent], help="Run signal x macro-state interaction diagnostics")
    macro.add_argument("--min-month-obs", type=int, default=200)
    macro.add_argument("--quantiles", type=int, default=5)
    strategy = sub.add_parser("strategy-selection", parents=[root_parent], help="Run pre-holdout strategy selection and holdout evaluation diagnostics")
    strategy.add_argument("--holdout-start", default="2018-01-31")
    strategy.add_argument("--cost-bps", type=float, default=10.0)
    strategy.add_argument("--quantiles", default="5,10")
    strategy.add_argument("--rebalance-months", default="1,3,6")
    strategy.add_argument("--min-month-obs", type=int, default=200)
    strategy.add_argument("--min-selection-months", type=int, default=24)
    strategy.add_argument("--beta-window", type=int, default=36)
    strategy.add_argument("--beta-min-periods", type=int, default=24)
    strategy.add_argument("--aum-millions", type=float, default=100.0)
    strategy.add_argument("--adv-cap", type=float, default=0.05)
    sub.add_parser("robustness-diagnostics", parents=[root_parent], help="Run microcap, liquidity, delay, industry-neutral, and capacity diagnostics")
    stats = sub.add_parser("statistical-validation", parents=[root_parent], help="Run bootstrap, subperiod, placebo, model-comparison, and calibration diagnostics")
    stats.add_argument("--block-length", type=int, default=6)
    stats.add_argument("--n-bootstrap", type=int, default=1000)
    stats.add_argument("--n-placebo", type=int, default=200)
    stats.add_argument("--min-month-obs", type=int, default=40)
    stats.add_argument("--quantiles", type=int, default=10)
    model_select = sub.add_parser("model-selection-diagnostics", parents=[root_parent], help="Run Diebold-Mariano and Reality Check model-selection diagnostics")
    model_select.add_argument("--min-months", type=int, default=24)
    model_select.add_argument("--block-length", type=int, default=6)
    model_select.add_argument("--n-bootstrap", type=int, default=1000)
    beta_neutral = sub.add_parser("beta-neutral-diagnostics", parents=[root_parent], help="Run ex ante market-beta-hedged portfolio diagnostics")
    beta_neutral.add_argument("--beta-window", type=int, default=36)
    beta_neutral.add_argument("--beta-min-periods", type=int, default=24)
    beta_neutral.add_argument("--min-month-obs", type=int, default=200)
    beta_neutral.add_argument("--cost-bps", type=float, default=10.0)
    industry_neutral = sub.add_parser("industry-neutral-diagnostics", parents=[root_parent], help="Run raw, industry-score-neutral, and within-industry prediction portfolio diagnostics")
    industry_neutral.add_argument("--quantiles", type=int, default=10)
    industry_neutral.add_argument("--min-month-obs", type=int, default=200)
    industry_neutral.add_argument("--min-industry-obs", type=int, default=30)
    industry_neutral.add_argument("--cost-bps", type=float, default=10.0)
    stability = sub.add_parser("strategy-stability-diagnostics", parents=[root_parent], help="Run split-sample stability diagnostics for implementable strategy streams")
    stability.add_argument("--cutpoints", default="2017-12-31")
    stability.add_argument("--min-periods", type=int, default=12)
    stability.add_argument("--cost-bps", type=float, default=10.0)
    stability.add_argument("--exclude-selected", action="store_true", help="Do not include pre-holdout selected strategy streams")
    implementation = sub.add_parser("implementation-strategy-diagnostics", parents=[root_parent], help="Run long-only, benchmark-relative, and long-short implementation diagnostics from frozen predictions")
    implementation.add_argument("--quantiles", default="10,5")
    implementation.add_argument("--min-month-obs", type=int, default=200)
    implementation.add_argument("--cost-bps", type=float, default=10.0)
    implementation.add_argument("--min-alpha-months", type=int, default=24)
    pricing = sub.add_parser("pricing-error-diagnostics", parents=[root_parent], help="Run French test-asset pricing-error diagnostics")
    pricing.add_argument("--min-months", type=int, default=60)
    channel = sub.add_parser("channel-diagnostics", parents=[root_parent], help="Run attention and intangibility channel diagnostics")
    channel.add_argument("--min-month-obs", type=int, default=40)
    channel.add_argument("--quantiles", type=int, default=5)
    ident = sub.add_parser("identification-diagnostics", parents=[root_parent], help="Run queue-timing and event pre-trend identification diagnostics")
    ident.add_argument("--min-month-obs", type=int, default=40)
    event_val = sub.add_parser("event-validation", parents=[root_parent], help="Run fake grant-date and within-firm event validation diagnostics")
    event_val.add_argument("--min-firm-events", type=int, default=4)
    event_val.add_argument("--min-month-obs", type=int, default=40)
    interp = sub.add_parser("model-interpretability", parents=[root_parent], help="Train LightGBM and export TreeSHAP-style feature attribution diagnostics")
    interp.add_argument("--max-train-rows", type=int, default=300_000)
    interp.add_argument("--max-explain-rows", type=int, default=50_000)
    interp.add_argument("--cpu-threads", type=int, default=8)
    sub.add_parser("build-dashboard", parents=[root_parent], help="Build public-safe interactive HTML dashboard under docs/")
    sub.add_parser("make-figures", parents=[root_parent], help="Generate static figure pack")

    sub.add_parser("public-check", parents=[root_parent], help="Scan tracked-size text files for likely secrets")

    args = parser.parse_args()
    root = str(Path(args.root).resolve()) if args.root else None
    if args.cmd == "schema-audit":
        _print(run_schema_audit(root))
    elif args.cmd == "profile-sources":
        _print(run_source_profile(root))
    elif args.cmd == "smoke-pull":
        _print(run_smoke_pull(root, limit=args.limit))
    elif args.cmd == "extract-wrds":
        _print(run_extract_wrds(root, mode=args.mode, start_year=args.start_year, end_year=args.end_year, limit=args.limit))
    elif args.cmd == "extract-test-assets":
        _print(run_extract_test_assets(root, start_year=args.start_year, end_year=args.end_year))
    elif args.cmd == "build-panels":
        _print(run_build_panels(root))
    elif args.cmd == "enrich-patents":
        _print(
            run_enrich_patents(
                root,
                mode=args.mode,
                max_patents=None if args.all_linked else args.max_patents,
                chunksize=args.chunksize,
                api_endpoint=args.api_endpoint,
            )
        )
    elif args.cmd == "download-odp-product":
        _print(
            run_download_odp_product(
                root,
                product_id=args.product_id,
                start_year=args.start_year,
                end_year=args.end_year,
                max_files=args.max_files,
                include_pattern=args.include_pattern,
                api_base=args.api_base,
            )
        )
    elif args.cmd == "embed-patents":
        _print(
            run_embed_patents(
                root,
                model_name=args.model_name,
                max_patents=args.max_patents,
                batch_size=args.batch_size,
                allow_hash_fallback=not args.no_hash_fallback,
            )
        )
    elif args.cmd == "build-technology-features":
        _print(run_build_technology_features(root, trailing_months=args.trailing_months))
    elif args.cmd in {"train-baselines", "backtest"}:
        _print(run_train_baselines(root))
    elif args.cmd == "train-gpu-encoder":
        _print(run_train_gpu_encoder(root, epochs=args.epochs, batch_size=args.batch_size))
    elif args.cmd == "train-patent-set-encoder":
        _print(
            run_train_patent_set_encoder(
                root,
                epochs=args.epochs,
                batch_size=args.batch_size,
                max_patents_per_set=args.max_patents_per_set,
                hidden_dim=args.hidden_dim,
                max_rows=args.max_rows,
            )
        )
    elif args.cmd == "evaluate-portfolios":
        costs = [int(x.strip()) for x in args.cost_bps.split(",") if x.strip()]
        _print(run_evaluate_portfolios(root, cost_bps=costs))
    elif args.cmd == "portfolio-sleeves":
        from .portfolio_sleeves import run_portfolio_sleeves

        costs = [int(x.strip()) for x in args.cost_bps.split(",") if x.strip()]
        _print(run_portfolio_sleeves(root, quantiles=args.quantiles, min_month_obs=args.min_month_obs, cost_bps=costs))
    elif args.cmd == "empirical-extensions":
        _print(run_empirical_extensions(root, min_month_obs=args.min_month_obs, quantiles=args.quantiles))
    elif args.cmd == "walk-forward-models":
        models = [x.strip() for x in args.models.split(",") if x.strip()]
        _print(run_walk_forward_models(root, optuna_trials=args.optuna_trials, min_train_months=args.min_train_months, models=models, cpu_threads=args.cpu_threads))
    elif args.cmd == "feature-ablation":
        models = [x.strip() for x in args.models.split(",") if x.strip()]
        costs = [int(x.strip()) for x in args.cost_bps.split(",") if x.strip()]
        _print(run_feature_ablation(root, optuna_trials=args.optuna_trials, min_train_months=args.min_train_months, models=models, cpu_threads=args.cpu_threads, min_month_obs=args.min_month_obs, cost_bps=costs))
    elif args.cmd == "holding-period-diagnostics":
        horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
        _print(run_holding_period_diagnostics(root, horizons=horizons, quantiles=args.quantiles, min_month_obs=args.min_month_obs))
    elif args.cmd == "portfolio-risk-diagnostics":
        _print(run_portfolio_risk_diagnostics(root, cost_bps=args.cost_bps))
    elif args.cmd == "cost-drag-diagnostics":
        costs = [int(x.strip()) for x in args.cost_bps.split(",") if x.strip()]
        _print(run_cost_drag_diagnostics(root, cost_bps=costs))
    elif args.cmd == "factor-exposure-diagnostics":
        _print(run_factor_exposure_diagnostics(root, min_months=args.min_months))
    elif args.cmd == "capacity-diagnostics":
        _print(run_capacity_diagnostics(root, aum_millions=args.aum_millions, adv_cap=args.adv_cap, quantiles=args.quantiles, min_month_obs=args.min_month_obs, min_bucket_obs=args.min_bucket_obs))
    elif args.cmd == "macro-interactions":
        _print(run_macro_interaction_diagnostics(root, min_month_obs=args.min_month_obs, quantiles=args.quantiles))
    elif args.cmd == "strategy-selection":
        _print(
            run_strategy_selection(
                root,
                holdout_start=args.holdout_start,
                cost_bps=args.cost_bps,
                quantiles=args.quantiles,
                rebalance_months=args.rebalance_months,
                min_month_obs=args.min_month_obs,
                min_selection_months=args.min_selection_months,
                beta_window=args.beta_window,
                beta_min_periods=args.beta_min_periods,
                aum_millions=args.aum_millions,
                adv_cap=args.adv_cap,
            )
        )
    elif args.cmd == "robustness-diagnostics":
        _print(run_robustness_diagnostics(root))
    elif args.cmd == "statistical-validation":
        _print(
            run_statistical_validation(
                root,
                block_length=args.block_length,
                n_bootstrap=args.n_bootstrap,
                n_placebo=args.n_placebo,
                min_month_obs=args.min_month_obs,
                quantiles=args.quantiles,
            )
        )
    elif args.cmd == "model-selection-diagnostics":
        _print(run_model_selection_diagnostics(root, min_months=args.min_months, block_length=args.block_length, n_bootstrap=args.n_bootstrap))
    elif args.cmd == "beta-neutral-diagnostics":
        _print(
            run_beta_neutral_diagnostics(
                root,
                beta_window=args.beta_window,
                beta_min_periods=args.beta_min_periods,
                min_month_obs=args.min_month_obs,
                cost_bps=args.cost_bps,
            )
        )
    elif args.cmd == "industry-neutral-diagnostics":
        _print(
            run_industry_neutral_diagnostics(
                root,
                quantiles=args.quantiles,
                min_month_obs=args.min_month_obs,
                min_industry_obs=args.min_industry_obs,
                cost_bps=args.cost_bps,
            )
        )
    elif args.cmd == "strategy-stability-diagnostics":
        _print(
            run_strategy_stability_diagnostics(
                root,
                cutpoints=args.cutpoints,
                min_periods=args.min_periods,
                cost_bps=args.cost_bps,
                include_selected=not args.exclude_selected,
            )
        )
    elif args.cmd == "implementation-strategy-diagnostics":
        _print(
            run_implementation_strategy_diagnostics(
                root,
                quantiles=args.quantiles,
                min_month_obs=args.min_month_obs,
                cost_bps=args.cost_bps,
                min_alpha_months=args.min_alpha_months,
            )
        )
    elif args.cmd == "pricing-error-diagnostics":
        _print(run_pricing_error_diagnostics(root, min_months=args.min_months))
    elif args.cmd == "channel-diagnostics":
        _print(run_channel_diagnostics(root, min_month_obs=args.min_month_obs, quantiles=args.quantiles))
    elif args.cmd == "identification-diagnostics":
        from .identification import run_identification_diagnostics

        _print(run_identification_diagnostics(root, min_month_obs=args.min_month_obs))
    elif args.cmd == "event-validation":
        from .event_validation import run_event_validation

        _print(run_event_validation(root, min_firm_events=args.min_firm_events, min_month_obs=args.min_month_obs))
    elif args.cmd == "model-interpretability":
        _print(
            run_model_interpretability(
                root,
                max_train_rows=args.max_train_rows,
                max_explain_rows=args.max_explain_rows,
                cpu_threads=args.cpu_threads,
            )
        )
    elif args.cmd == "build-dashboard":
        from .dashboard import run_build_dashboard

        _print(run_build_dashboard(root))
    elif args.cmd == "make-figures":
        _print(run_make_figures(root))
    elif args.cmd == "public-check":
        _print(run_public_check(root))
    else:
        _print(write_stage_placeholder(args.cmd, root))


if __name__ == "__main__":
    main()
