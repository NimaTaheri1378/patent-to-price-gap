# Patent-to-Price Gap

Point-in-time asset-pricing research pipeline for technological novelty, patent-stock obsolescence, and market underreaction.

This repository is designed to be public-safe. It contains code, configuration templates, schema/manifests, tests, and small synthetic fixtures only. Raw WRDS/vendor data, API keys, passwords, logs with sensitive runtime context, and model weights must stay out of Git.

## Execution Model

- Local project root: `F:\Github\Patent-to-Price Gap`
- Amarel project root: `/scratch/nt612/Github/Patent-to-Price Gap`
- Active allocation: `55330454`
- Remote execution happens through SLURM on the existing allocation, with every command explicitly running from the Amarel project root.

## First Commands

```bash
python -m ptpg.cli schema-audit --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli smoke-pull --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli extract-wrds --mode smoke --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli extract-test-assets --start-year 2011 --end-year 2019 --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli build-panels --root /scratch/nt612/Github/Patent-to-Price\ Gap
# Optional when a USPTO ODP key is available in the environment.
# Keep the key outside Git and target only the required files:
# USPTO_ODP_API_KEY=... python -m ptpg.cli --root /scratch/nt612/Github/Patent-to-Price\ Gap download-odp-product --product-id pvgpatdis --include-pattern '^(g_patent|g_patent_abstract|g_cpc_current)\.tsv\.zip$'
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

For a full proposal run, keep PatentsView ODP bulk tables such as `g_patent`, `g_patent_abstract`, and `g_cpc_current` under ignored `data/external/` storage on Amarel, then rerun `enrich-patents --all-linked`, `embed-patents`, `build-technology-features`, `train-patent-set-encoder`, `evaluate-portfolios`, `portfolio-sleeves`, `empirical-extensions`, `walk-forward-models`, `feature-ablation`, `holding-period-diagnostics`, `portfolio-risk-diagnostics`, `cost-drag-diagnostics`, `capacity-diagnostics`, `macro-interactions`, `strategy-selection --rebalance-months 1,3,6`, `strategy-stability-diagnostics`, `factor-exposure-diagnostics`, `extract-test-assets`, `pricing-error-diagnostics`, `channel-diagnostics`, `model-selection-diagnostics`, `beta-neutral-diagnostics`, `industry-neutral-diagnostics`, `robustness-diagnostics`, `statistical-validation`, `identification-diagnostics`, `event-validation`, `model-interpretability`, `make-figures`, and `build-dashboard`.

## Pipeline Stages

- WRDS audit and extraction: freezes table names, coverage, row counts, and source manifests.
- Core panel build: monthly firm panel, patent grant event panel, CRSP/Compustat/French/FRB/VIX/IBES controls.
- Patent enrichment: title, abstract, and CPC ingestion from PatentsView/USPTO bulk files or a working public API endpoint.
- Patent embeddings: PatentSBERTa on GPU when available, with a deterministic text-hash fallback for smoke tests.
- Technology-space features: `novelty_self`, `novelty_market`, `crowding_local`, `obsolescence_hazard`, and embedding-based grant value.
- Model ladder: sorts, Fama-MacBeth, Elastic Net, LightGBM, tabular GPU net, and patent-set encoder.
- Evaluation: strict annual walk-forward predictions, controls/WRDS/semantic feature ablations with cost, factor-alpha, and paired patent-over-controls increment diagnostics, holding-period decay over 1/3/6/12 month outcome windows, Sharpe/Sortino/drawdown risk diagnostics, split-sample strategy stability, one-way and two-way cost-drag diagnostics, ADV-bucket capacity and participation diagnostics, macro-state interaction diagnostics, leakage-controlled pre-holdout strategy selection across rebalance frequencies and capacity floors, FF factor exposure decompositions, French 25 test-asset pricing-error and GRS diagnostics, attention/intangibility channel diagnostics, ex ante market-beta-hedged and industry-neutral long-short diagnostics, Diebold-Mariano loss tests, Reality Check data-snooping diagnostics, rank IC, OOS R2, factor-adjusted alpha, turnover, transaction-cost frontier, broad/patent-intensive/event portfolio sleeves, Fama-MacBeth horse races, state/event heterogeneity, microcap/liquidity/dominant-firm/delay robustness, capacity diagnostics, block-bootstrap inference, placebo tests, queue-timing, fake-date, pre-trend, and within-firm event validation diagnostics, model comparison, calibration, TreeSHAP-style interpretability, publication-quality figures, and a public-safe interactive dashboard.

## Data Policy

Do not commit:

- raw WRDS extracts,
- vendor data,
- API keys,
- WRDS credentials,
- `.pgpass`,
- model checkpoints,
- logs that contain secrets,
- redistributable data whose license is unclear.

The public release should include only reproducible code, non-sensitive manifests, schema maps, synthetic fixtures, and non-reconstructive sample outputs.
