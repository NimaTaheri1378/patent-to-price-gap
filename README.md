# patent-to-price-gap

**Question.** Do patent disclosures move into stock prices slowly enough to forecast firm-level returns?

**Answer.** Yes, in the strict out-of-sample machine-learning portfolio layer. A frozen LightGBM score built from patent, text/CPC, firm, macro, and attention variables produces a top-decile implementation portfolio with **15.1% annualized net excess return** after 10 bps one-way trading costs. Relative to the equal-weighted prediction universe, the top decile earns **7.6% annualized**, Sharpe **1.13**, and HAC t-statistic **2.43**. The semantic patent feature set alone is close behind: **14.8%** long-only net excess return and **13.3%** net top-minus-bottom return, with Sharpe above **1.1** for the long-short spread.

![Implementation strategy frontier](docs/figures/implementation_strategy_diagnostics.png)

## What Is Here

This project is a reproducible empirical asset-pricing pipeline for the patent-to-price gap. It links WRDS patent records to CRSP/Compustat firms, enriches patents with public text/CPC information, embeds the patent text, builds technology-space novelty and crowding measures, trains strict annual walk-forward models, and evaluates the resulting signals as portfolios.

The main empirical object is not a one-off backtest. The repo includes:

- WRDS schema audit and source manifests.
- CRSP/Compustat/French/IBES/VIX/FRED-style panel construction.
- Patent text/CPC enrichment and PatentSBERTa-compatible embeddings.
- Technology features: self novelty, market novelty, local crowding, obsolescence hazard, and embedding-based grant value.
- Strict annual walk-forward Elastic Net, LightGBM, tabular GPU, and patent-set encoder modeling.
- Feature-ablation tests for controls-only, WRDS patent, semantic patent, and full feature sets.
- Implementation strategy diagnostics: long-only top decile, top-minus-universe, and top-minus-bottom returns after turnover costs.
- Factor alphas, cost frontiers, risk diagnostics, capacity, strategy stability, industry/beta neutralization, placebo tests, and event timing checks.

## Headline Results

- The strongest implementation frontier is the LightGBM full-feature Q10 strategy: **15.1%** top-decile annualized net excess return, **7.6%** top-minus-universe return, and **13.5%** net top-minus-bottom return.
- Semantic patent features carry economically meaningful standalone content: the LightGBM semantic Q10 strategy earns **14.8%** top-decile net excess return and **13.3%** net top-minus-bottom return.
- The strict semantic feature-ablation portfolio earns **11.8%** annualized net return with HAC t-statistic **2.30** and net Sharpe **0.98**.
- FF5 plus momentum alphas are positive for the strongest LightGBM patent-feature portfolios, with semantic patent-plus-controls around **15.6%** to **17.0%** annualized depending on the portfolio layer.
- The result is most convincing as a frozen prediction and implementation strategy; beta-neutral and industry-neutral checks show that some raw spread comes from market and industry exposure.

![Strategy stability](docs/figures/strategy_stability_diagnostics.png)

![Patent feature increment](docs/figures/feature_ablation_incremental.png)

![Portfolio risk diagnostics](docs/figures/portfolio_risk_diagnostics.png)

## Reproduce

The full empirical run is designed for Rutgers Amarel or an equivalent SLURM machine with WRDS access. Heavy data, WRDS extracts, credentials, and model checkpoints stay outside Git; derived figures, manifests, code, and non-sensitive summaries are included.

```bash
python -m ptpg.cli schema-audit --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli smoke-pull --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli extract-wrds --mode smoke --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli extract-test-assets --start-year 2011 --end-year 2019 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli build-panels --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli enrich-patents --mode auto --max-patents 5000 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli embed-patents --batch-size 256 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli build-technology-features --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli train-baselines --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli train-patent-set-encoder --epochs 2 --max-rows 25000 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli evaluate-portfolios --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli portfolio-sleeves --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli empirical-extensions --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli walk-forward-models --optuna-trials 6 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli feature-ablation --cost-bps 5,10,25,50 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli implementation-strategy-diagnostics --quantiles 10,5 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli holding-period-diagnostics --horizons 1,3,6,12 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli portfolio-risk-diagnostics --cost-bps 10 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli cost-drag-diagnostics --cost-bps 5,10,25,50 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli capacity-diagnostics --aum-millions 100 --adv-cap 0.05 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli macro-interactions --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli strategy-selection --rebalance-months 1,3,6 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli strategy-stability-diagnostics --cutpoints 2017-12-31 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli factor-exposure-diagnostics --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli pricing-error-diagnostics --min-months 60 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli channel-diagnostics --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli model-selection-diagnostics --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli beta-neutral-diagnostics --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli industry-neutral-diagnostics --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli robustness-diagnostics --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli statistical-validation --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli identification-diagnostics --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli event-validation --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli model-interpretability --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli make-figures --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli build-dashboard --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli public-check --root .
```

For the proposal-grade semantic run, place official PatentsView/USPTO bulk text and CPC files under ignored `data/external/` storage, then rerun `enrich-patents --all-linked`, `embed-patents`, `build-technology-features`, `feature-ablation`, `implementation-strategy-diagnostics`, `make-figures`, and `build-dashboard`.

## Outputs

- Results narrative: [docs/results.md](docs/results.md)
- Methodology: [docs/methodology.md](docs/methodology.md)
- Data provenance: [docs/data-provenance.md](docs/data-provenance.md)
- Interactive dashboard: [docs/dashboard.html](docs/dashboard.html)

## Data Discipline

The repository is built to be runnable and inspectable without exposing restricted inputs. Do not commit raw WRDS extracts, vendor files, credentials, API keys, `.pgpass`, model checkpoints, or logs with sensitive runtime context. Public-facing artifacts should be code, configs, manifests, schema maps, synthetic fixtures, derived non-reconstructive tables, and figures.
