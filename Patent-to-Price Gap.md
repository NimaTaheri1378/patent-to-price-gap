# Patent-to-Price Gap

## Executive summary

The strongest single project I recommend is a **point-in-time equity asset-pricing study of technological novelty, obsolescence, and market underreaction built from the WRDS Patent Database**. I would title it **Patent-to-Price Gap: Asset Pricing with Technological Novelty, Obsolescence, and Grant-Timing Frictions**. The projectâ€™s central idea is to reconstruct each firmâ€™s **knowledge stock** from patents, embed patents in a **technology space**, measure how far new grants move a firmâ€™s portfolio relative to its own history and to rivals, and test whether the resulting **innovation revaluation signal** predicts future returns beyond standard characteristics and benchmark factors. This is a serious asset-pricing question rather than a generic â€œalt-dataâ€ exercise, because it asks whether difficult-to-process public information about innovation enters prices slowly, and whether some of that effect is state-dependent through rates and financing conditions. The main intellectual anchors are Kogan, Papanikolaou, Seru, and Stoffmanâ€™s patent-value framework, evidence that citation dynamics contain economic information, and the newer literature showing that text- and embedding-based patent features materially improve valuation and timing signals. îˆ€citeîˆ‚turn23view0îˆ‚turn9academia0îˆ‚turn12academia0îˆ

This project is also **meaningfully distinct** from the ideas already covered in the attached materials. Your uploaded reports already span as-filed fundamentals, option-implied tail risk, option-surface geometry, insider filings, geographic segment macro exposure, SEC Item 1A risk disclosures, multiple TRACE/corporate-bond ideas, production networks, and 13F ownership networks. A patent-based knowledge-space project is therefore orthogonal to the existing agenda rather than a variation on it. îˆ€fileciteîˆ‚turn0file0îˆ îˆ€fileciteîˆ‚turn0file1îˆ îˆ€fileciteîˆ‚turn0file2îˆ îˆ€fileciteîˆ‚turn0file3îˆ îˆ€fileciteîˆ‚turn0file4îˆ îˆ€fileciteîˆ‚turn0file5îˆ îˆ€fileciteîˆ‚turn0file6îˆ îˆ€fileciteîˆ‚turn0file7îˆ îˆ€fileciteîˆ‚turn0file8îˆ îˆ€fileciteîˆ‚turn0file9îˆ îˆ€fileciteîˆ‚turn0file10îˆ

The recommended implementation is a **hybrid monthly-plus-event architecture**. Build a patent-derived monthly panel for expected-return tests, and a patent-grant event panel for clean timing and identification. The headline model stack should be: portfolio sorts and Famaâ€“MacBeth for interpretability; Elastic Net and LightGBM for strong tabular baselines; and a GPU-enabled **patent-set encoder** that pools patent embeddings into firm-month representations and feeds them into a conditional asset-pricing model. That ladder is defensible academically and legible to a hiring quant employer. LightGBM is explicitly designed for efficient tree-based learning with GPU support, while Optuna is built for define-by-run hyperparameter search, pruning, and parallelisation. îˆ€citeîˆ‚turn19view0îˆ‚turn33view1îˆ‚turn25academia0îˆ‚turn35academia1îˆ

My recommended default live sample is **1990â€“2025** for headline estimation, with **1982â€“1989** as a feature warm-up for patent-stock construction and **2026 year-to-date** held back as an untouched demonstration window. That balance is pragmatic: it is long enough for serious asset-pricing inference, modern enough for robust patent text and portfolio construction, and still leaves a clean forward-looking holdout for the final GitHub release. The exact lower-bound can be shifted after the schema audit if the patent text fields available in your access are richer earlier or later; that detail is presently **unspecified** and should be resolved empirically rather than assumed. îˆ€citeîˆ‚turn23view0îˆ‚turn18view1îˆ‚turn32view0îˆ

## Why this project is the right one

The economic thesis is simple and strong: **public innovation information is hard to translate into tradable expected returns**. Standard accounting variables mostly see innovation through R&D expense, book intangibles, or coarse patent counts, but they do not describe where a firm sits in technology space, how novel its new grants are relative to its existing knowledge stock, or how much of its installed patent portfolio is being displaced by nearby rival innovation. Kogan et al. show that patent-level stock-market reactions contain economically meaningful information, and later work shows that text embeddings can extract materially more predictive information from patents than cruder count-based alternatives. îˆ€citeîˆ‚turn23view0îˆ‚turn12academia0îˆ

The project therefore asks one sharp question:

> **Do point-in-time patent-space innovations and patent-stock obsolescence exposures predict the cross-section of future equity returns after controlling for standard factors and characteristics?** îˆ€citeîˆ‚turn23view0îˆ‚turn18view1îˆ

The most useful hypotheses are these.

| Hypothesis | Statement | Main test |
|---|---|---|
| Novelty underreaction | Firms receiving economically important, semantically novel patent grants earn positive subsequent abnormal returns because the market underreacts to complex innovation news | Grant-event studies and next-month cross-sectional regressions |
| Obsolescence drag | Firms whose legacy patent stock is concentrated in rapidly bypassed or crowded technology regions underperform | Monthly sorts and Famaâ€“MacBeth |
| Interaction with financing states | Innovation-related return predictability is stronger when real rates are high, the yield curve is restrictive, or credit conditions are tight | Signal Ã— macro interactions |
| Attention/intangibility channel | Effects are stronger in high-R&D, low-analyst-coverage, and harder-to-value firms | Triple sorts and interaction regressions |
| Nonlinearity | Tree-based and patent-set deep models outperform linear models because valuation of innovation is inherently state-dependent and nonlinear | Strict walk-forward horse race |

This is precisely the kind of project that can look excellent to a systematic-equity or multi-asset employer. It combines difficult data engineering, unconventional but economically grounded features, event cleanliness, publication-quality visuals, modern ML, and realistic backtesting. It also has a strong â€œshow your workâ€ advantage on GitHub, because the repo can display patent maps, technology frontier movement, feature attribution, patent-event drift, and cost-aware portfolio analytics in a way that is both rigorous and visually memorable. îˆ€citeîˆ‚turn19view2îˆ‚turn33view2îˆ‚turn20view0îˆ‚turn34view4îˆ

## Research design and data architecture

The minimum viable WRDS stack should be:

| Layer | Source | Role | Status |
|---|---|---|---|
| Patent core | `wrdsapps_patents` | Patent identifiers, assignees, dates, citations, likely links to firms | Required |
| Equity returns | `crsp_a_stock` | Daily and monthly returns, prices, shares, delistings | Required |
| Fundamentals and links | `comp_na_daily_all`, `crsp_a_ccm` | Firm characteristics and historical linking | Required |
| Benchmark factors | `ff_all` and French library | FF3/FF5/momentum/research portfolios for alpha and pricing errors | Required |
| Rates and macro | `frb_all`, `crsp_a_treasuries`, FRED/ALFRED | Real rates, term structure, macro state, vintage discipline | Required |
| Attention controls | `tr_ibes` | Analyst coverage, dispersion, revisions | Recommended |
| Volatility state | `cboe_all` | VIX-like uncertainty controls | Optional but useful |
| External patent enrichment | USPTO open-data portal / XML resources / classification resources | Patent text, abstracts, CPC/classification enrichment if not fully present in WRDS | Recommended if needed |

The official external infrastructure is strong enough to support this cleanly. Kenneth Frenchâ€™s Data Library documents both the current factor files and the post-December-2024 move from CRSPâ€™s legacy FIZ files to CIZ flat files, including the change in monthly-return construction. The St. Louis Fedâ€™s API stack explicitly provides FRED, ALFRED, and a release calendar, which is ideal for real-time macro conditioning. The USPTO explicitly exposes an **Open Data Portal**, **XML resources**, and **classification** resources on its publications-and-data pages, which is sufficient to justify a reproducible external text/classification enrichment layer if the WRDS patent objects do not already carry everything you need. îˆ€citeîˆ‚turn18view1îˆ‚turn33view0îˆ‚turn32view0îˆ

Two details should be treated as **explicitly unspecified** until the first schema audit is completed: the exact physical table names and column names inside `wrdsapps_patents`, and whether the entitled version includes full patent abstracts/claims or only lighter bibliographic and citation fields. Because WRDS delivery layers can differ by account and product vintage, the very first artefact in the repo should be a deterministic schema audit that freezes a `schema_map.yml` before any modelling code is written. That is a reproducibility requirement, not a convenience. îˆ€citeîˆ‚turn20view0îˆ‚turn34view4îˆ

A clean data-flow blueprint is below.

```mermaid
flowchart LR
    A[Schema audit on WRDS] --> B[Pull patent core on WRDS]
    A --> C[Pull CRSP, Compustat, CCM, FF, FRB]
    A --> D[Optional USPTO text and classification enrichment]

    B --> E[Patent-level cleaning and assignee normalisation]
    D --> E
    E --> F[Patent embedding and citation feature builder]

    C --> G[Monthly stock universe and standard controls]
    F --> H[Firm-month patent state]
    G --> I[Merge to monthly return panel]

    H --> I
    I --> J[Econometric baselines]
    I --> K[ML and deep patent-set models]
    J --> L[Backtests and pricing tests]
    K --> L
    L --> M[Figures, paper, docs site, GitHub release]
```

The project should use **two panels** from the start. The first is a **monthly stock-month panel** for expected-return and factor-pricing work. The second is a **grant-event panel** centred on patent grant dates for identification, timing, and abnormal-return drift. If the exact public dissemination timestamp of grant information is not available in your entitled fields or the USPTO feed, treat that timing as **unspecified** and use the next trading dayâ€™s open as the default tradability convention, with same-day-close as an explicitly more aggressive robustness check. îˆ€citeîˆ‚turn23view0îˆ‚turn32view0îˆ

## Feature engineering and model stack

The innovation features should be **structured and finite**, not a new factor zoo. I would target roughly **40â€“70 engineered features** plus an optional learned embedding branch.

The main feature blocks should be:

| Block | Feature examples | Economic interpretation |
|---|---|---|
| Grant innovation shock | grant count surprise, grant-value shock, grant-value / market-cap, grant novelty shock | New technology information entering prices |
| Knowledge-stock quality | citation-weighted patent stock, science-link quality, patent stock half-life, renewal/age mix | Installed innovation capital |
| Technology-space novelty | distance from firmâ€™s own past patent centroid, distance from industry centroid, class-jump measure, frontier reach | How much a new grant changes the firmâ€™s innovation map |
| Crowding and obsolescence | local technology density, rival encroachment, citation diversion, declining relative centrality, ageing-adjusted obsolescence hazard | Risk of being left behind |
| Macro interactions | novelty Ã— real-rate level, obsolescence Ã— credit spread, innovation shock Ã— VIX, novelty Ã— term spread | State-dependent valuation of long-duration innovation |
| Standard controls | size, book-to-market, momentum, reversal, profitability, investment, leverage, issuance, analyst coverage, idio-vol, liquidity | Standard asset-pricing discipline |

Kogan et al. justify using grant reactions and future citations as economically meaningful patent-level value information. Citation-ageing work justifies explicit decay and obsolescence modelling rather than static patent counts. Recent embedding-based patent work supports the use of semantic features rather than relying only on classifications and counts. îˆ€citeîˆ‚turn23view0îˆ‚turn9academia0îˆ‚turn12academia0îˆ

The most important **novel firm-level characteristics** I would pre-register are these.

| Characteristic | Construction | Comment |
|---|---|---|
| `novelty_self` | Mean cosine distance between a firmâ€™s newly granted patents in month *t* and the centroid of its own patent embeddings over the trailing 5 years | Measures genuine technological departure |
| `novelty_market` | Distance between new grants and the industry-year technology centroid | Measures frontier expansion rather than internal re-labelling |
| `crowding_local` | Kernel density of rival patents near the firmâ€™s knowledge centroid | Measures patent-thicket / congestion pressure |
| `obsolescence_hazard` | Share of the installed patent stock whose relative citation share is falling versus nearby rival patents, with age correction | Measures displacement risk |
| `grant_value_surprise` | Sum of event-estimated grant-value proxies minus model-implied expected grant value for the firm-month | Measures innovation revaluation shock |
| `intangible_gap` | Patent-implied innovation capital minus an accounting-based intangible proxy built from R&D/book intangibles | Measures mismatch between knowledge stock and standard financial representation |

The monthly macro block should be deliberately small and official: **real 5-year Treasury yield or TIPS proxy, 2yâ€“10y slope, corporate credit spread proxy from FRED, VIX or market-volatility proxy, and a recession/financial conditions control if needed**. FRED and ALFRED are the cleanest external sources because they provide programmatic access and vintage-aware historical data. The repo should freeze both series names and transformation rules in `configs/macro.yml`. îˆ€citeîˆ‚turn33view0îˆ

The model ladder should be disciplined.

| Model | Role | Keep in headline paper |
|---|---|---|
| Univariate and double sorts | Economic intuition and monotonicity | Yes |
| Famaâ€“MacBeth | Canonical asset-pricing benchmark | Yes |
| Elastic Net | Sparse linear benchmark | Yes |
| LightGBM | Main nonlinear tabular benchmark | Yes |
| Patent-set encoder | Signature GPU model | Yes |
| Conditional asset-pricing head | Stretch but highly attractive | Yes, if stable |

The **patent-set encoder** is what makes the project genuinely distinctive. For each firm-month, represent the active patent stock as a set of patent embeddings plus citation/age/class side features. Pool them with attention or a Deep Sets-style architecture into a firm-month vector, concatenate standard controls and macro states, and feed the result into either a return-prediction head or a conditional factor/SDF head. This respects the variable-cardinality structure of patent portfolios and uses your 40 GB GPU for something economically meaningful rather than decorative. The broad empirical asset-pricing literature increasingly supports ML when the signal is nonlinear and high-dimensional, and Chen, Pelger, and Zhu provide the clearest deep asset-pricing reference if you want the final layer to target pricing errors rather than just forecasting. îˆ€citeîˆ‚turn25academia0îˆ‚turn35academia1îˆ‚turn21view3îˆ

A clean default modelling specification is:

\[
\widehat{r}^{e}_{i,t+1} = f\big(Z^{\text{std}}_{i,t},\, Z^{\text{patent}}_{i,t},\, M_t\big)
\]

where \(Z^{\text{std}}_{i,t}\) are standard characteristics, \(Z^{\text{patent}}_{i,t}\) are patent-state features or the patent-set embedding, and \(M_t\) is the macro state vector. For the deep version, let the patent branch produce \(h^{\text{pat}}_{i,t}\), then use either a direct regression/classification head or a conditional pricing head \(\beta_{i,t}^{\top}\lambda_{t+1}\). îˆ€citeîˆ‚turn25academia0îˆ‚turn19view0îˆ

Recommended hyperparameter ranges:

| Component | Conservative range |
|---|---|
| Elastic Net | `alpha` \(10^{-4}\)â€“\(10^{1}\), `l1_ratio` 0.05â€“0.95 |
| LightGBM | `num_leaves` 31â€“255, `max_depth` 3â€“10, `learning_rate` 0.01â€“0.05, `min_data_in_leaf` 200â€“3000, `feature_fraction` 0.4â€“0.9 |
| Patent-set encoder | embedding dim 256â€“768, pooling dim 64â€“256, 2â€“4 attention blocks, dropout 0.05â€“0.20 |
| Training controls | AdamW, lr \(10^{-4}\)â€“\(3\times10^{-3}\), batch size by patent-token budget, early stopping 8â€“15 epochs |
| HPO | Optuna study with pruning and parallel workers |

Optuna is the right search engine here because its define-by-run API handles conditional search spaces naturally, and its pruning/parallelisation support matters when different windows need separate tuning. LightGBM is the right main tabular benchmark because it is explicitly optimised for efficient, large-scale, GPU-capable tree learning. îˆ€citeîˆ‚turn33view1îˆ‚turn19view0îˆ

## Identification, validation and backtesting

The identification strategy should be framed honestly as **public-information incorporation**, not as a grand causal claim about innovation in the abstract.

The strongest identification layers are the following.

| Layer | Design | Purpose |
|---|---|---|
| Grant-event timing | Use patent grant availability, not application date or fiscal date | Clean public-information clock |
| Within-firm heterogeneity | Compare high- and low-novelty grants within the same firm over time | Reduces static firm heterogeneity |
| Queue-timing instrument | Use art-unit or class-year pendency/backlog conditions as an instrument for grant timing where feasible | Separates timing from firm news |
| Placebo timing | Use fake grant dates, lagged pseudo-events, and pre-trend windows | Leakage and anticipation audit |
| Publication versus grant comparison | Where publication data are available, compare publication-stage and grant-stage information | Clarifies which stage the market underreacts to |

Kogan et al. already show that patent grant events carry stock-market information, which makes an event-study layer particularly appropriate. Separately, the fact that the USPTO exposes open data, classification resources, and XML resources makes a rigorous, point-in-time public-information design feasible. îˆ€citeîˆ‚turn23view0îˆ‚turn32view0îˆ

The validation design should be **strict walk-forward only**. I recommend:

| Split component | Default |
|---|---|
| Warm-up for patent stock | 1982â€“1989 |
| Initial train | 1990â€“2004 |
| Validation | 2005â€“2009 |
| Rolling out-of-sample | 2010â€“2025 |
| Untouched showcase holdout | 2026 YTD |
| Primary horizons | next month; event 5/20/60 trading days |
| Main score | mean monthly Spearman rank IC |
| Secondary scores | out-of-sample \(R^2\), decile monotonicity, calibration, alpha net of costs |

Never use random folds. All feature standardisation must be month-by-month and strictly backward-looking. For accounting controls, keep disclosure lags conservative. For patent features, activate only after the public event convention chosen in advance. For macro variables, use vintage-aware series where revisions matter. FRED and ALFRED are specifically built for this sort of discipline. îˆ€citeîˆ‚turn33view0îˆ

The economic and statistical evaluation stack should be richer than a single Sharpe ratio.

| Family | Metrics |
|---|---|
| Forecasting | Spearman IC, ICIR, OOS \(R^2\), hit rate, calibration by prediction decile |
| Portfolio economics | gross/net return, Sharpe, Sortino, max drawdown, turnover, holding period |
| Asset pricing | FF3/FF5/momentum alpha, pricing errors on French portfolios, factor load decompositions |
| Trading realism | one-way and two-way cost drag, delay assumptions, capacity by ADV bucket |
| Statistical significance | Neweyâ€“West t-stats, moving-block bootstrap, Dieboldâ€“Mariano for model comparison, SPA/Reality Check if you try many model families |
| Robustness | subperiods, industry neutralisation, exclusion of top tech firms, microcap exclusion, lag conventions, alternative signal construction |

The natural portfolio design is a **monthly market-neutral or beta-neutral longâ€“short** strategy sorted on predicted expected return. I would recommend three sleeves. First, a broad cross-sectional sleeve over the main implementation universe. Second, a patent-intensive sleeve restricted to firms above an R&D or patent-activity threshold. Third, an event sleeve that opens after major grant-value shocks and holds 5 or 20 trading days. Alpha should always be reported in gross and net terms against French benchmark factors. The French library explicitly provides both factor returns and a large menu of benchmark portfolios appropriate for spanning and pricing-error tests. îˆ€citeîˆ‚turn18view1îˆ

A useful reporting hierarchy is:

1. **Economic intuition**: sorts, monotonicity, event drift.
2. **Canonical inference**: Famaâ€“MacBeth and factor-adjusted alphas.
3. **ML horse race**: Elastic Net vs LightGBM vs patent-set encoder.
4. **Implementation realism**: turnover, capacity, cost drag, delay sensitivity.
5. **Interpretability**: SHAP for LightGBM, attention maps or ablations for the patent-set branch. SHAP is game-theoretic and natively supports local and global explanation workflows for model outputs. îˆ€citeîˆ‚turn19view1îˆ‚turn19view0îˆ

## Reproducible implementation and GitHub delivery

The repository should be designed as a **research product**, not a notebook archive. I recommend this layout:

```text
patent-to-price-gap/
â”œâ”€â”€ README.md
â”œâ”€â”€ LICENSE
â”œâ”€â”€ CITATION.cff
â”œâ”€â”€ environment.yml
â”œâ”€â”€ Dockerfile
â”œâ”€â”€ .gitignore
â”œâ”€â”€ .gitattributes
â”œâ”€â”€ .github/
â”‚   â””â”€â”€ workflows/
â”‚       â”œâ”€â”€ ci.yml
â”‚       â”œâ”€â”€ docs.yml
â”‚       â””â”€â”€ lint.yml
â”œâ”€â”€ configs/
â”‚   â”œâ”€â”€ schema_map.yml
â”‚   â”œâ”€â”€ data_sources.yml
â”‚   â”œâ”€â”€ macro.yml
â”‚   â”œâ”€â”€ model.yml
â”‚   â””â”€â”€ plotting.yml
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ manifests/
â”‚   â”œâ”€â”€ synthetic/
â”‚   â””â”€â”€ sample_outputs/
â”œâ”€â”€ docs/
â”‚   â”œâ”€â”€ index.md
â”‚   â”œâ”€â”€ methodology.md
â”‚   â”œâ”€â”€ data-provenance.md
â”‚   â”œâ”€â”€ results.md
â”‚   â””â”€â”€ figures/
â”œâ”€â”€ notebooks/
â”‚   â”œâ”€â”€ 00_schema_audit.ipynb
â”‚   â”œâ”€â”€ 01_data_validation.ipynb
â”‚   â”œâ”€â”€ 02_feature_audit.ipynb
â”‚   â”œâ”€â”€ 03_baselines.ipynb
â”‚   â”œâ”€â”€ 04_ml_horse_race.ipynb
â”‚   â””â”€â”€ 05_figure_pack.ipynb
â”œâ”€â”€ paper/
â”‚   â”œâ”€â”€ manuscript.qmd
â”‚   â”œâ”€â”€ references.bib
â”‚   â””â”€â”€ figures/
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ extract/
â”‚   â”œâ”€â”€ clean/
â”‚   â”œâ”€â”€ features/
â”‚   â”œâ”€â”€ models/
â”‚   â”œâ”€â”€ backtest/
â”‚   â”œâ”€â”€ evaluation/
â”‚   â”œâ”€â”€ viz/
â”‚   â””â”€â”€ utils/
â””â”€â”€ tests/
    â”œâ”€â”€ test_links.py
    â”œâ”€â”€ test_features.py
    â”œâ”€â”€ test_no_lookahead.py
    â”œâ”€â”€ test_backtest_costs.py
    â””â”€â”€ test_reproducibility.py
```

For documentation and public review, put the narrative site on **GitHub Pages** and automate docs/CI with **GitHub Actions**. GitHub explicitly documents that Pages can turn a repository into a live website and that Actions can automate and execute customised software-development workflows directly in the repository. Use Mermaid inside the docs because Mermaid is explicitly designed to create diagrams from Markdown-inspired text definitions, which is ideal for transparent research workflow charts. îˆ€citeîˆ‚turn20view0îˆ‚turn34view4îˆ‚turn21view0îˆ

For environment management, keep **both** `environment.yml` and a `Dockerfile`. Conda documents environment files and environment creation from `environment.yml`, while Docker documents the Dockerfile as the text file containing image-build instructions. In practice, the combination is excellent for candidates interviewing with employers who care about both local reproducibility and containerised deployment. îˆ€citeîˆ‚turn34view0îˆ‚turn34view1îˆ‚turn34view2îˆ‚turn34view3îˆ

For figures, standardise quality from the start. Matplotlib explicitly supports style sheets and `rcParams`, and Plotly explicitly supports writing publication outputs to **PNG, SVG, and PDF** through `write_image`. I would therefore make **SVG/PDF** the default for paper figures and **HTML + SVG/PDF** the default for interactive and static releases. îˆ€citeîˆ‚turn19view2îˆ‚turn33view2îˆ

A sensible publication-quality Matplotlib boilerplate is:

```python
import matplotlib as mpl
mpl.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none"
})
```

And the corresponding Plotly export pattern is:

```python
fig.write_image("paper/figures/technology_map.svg")
fig.write_image("paper/figures/technology_map.pdf")
fig.write_html("docs/figures/technology_map.html", include_plotlyjs="cdn")
```

The report and repo should explicitly require the following figure pack.

| Figure | Type | Why it matters |
|---|---|---|
| Technology-space map | UMAP or t-SNE scatter of patent embeddings by firm/industry | Shows knowledge-space structure visually |
| Patent frontier drift | Animated or faceted technology-centroid movement by firm | Shows innovation dynamics |
| Grant-event drift | Event-study CAR/BHAR lines with confidence bands | Clean timing evidence |
| Decile return plot | Cumulative longâ€“short P&L for main signal | Headline economic result |
| Factor alpha attribution | Waterfall chart of gross to net to factor-adjusted performance | Hiring-manager friendly |
| SHAP summary | Global feature-importance beeswarm for LightGBM | Interpretability |
| Attention heatmap | Patent-set branch attention over active patents | Deep-model interpretability |
| Robustness forest | Coefficient/effect-size forest across specifications | Research credibility |
| Transaction-cost frontier | Alpha versus turnover/cost parameter grid | Implementation realism |
| Interactive dashboard | HTML with slider-driven subperiods and sector views | Portfolio polish |

The workflow itself should be shown in the docs.

```mermaid
flowchart TD
    A[Schema audit] --> B[Raw extraction]
    B --> C[Cleaning and linkage]
    C --> D[Patent embeddings and citation features]
    D --> E[Firm-month feature store]
    E --> F[Baselines]
    E --> G[ML and deep models]
    F --> H[Backtests]
    G --> H
    H --> I[Figure pack]
    I --> J[Paper and docs]
    J --> K[GitHub release]
```

For a professional public push, the repository should contain **no raw WRDS data** and no redistributable vendor extracts unless your agreements clearly permit it. Publish code, synthetic fixtures, data manifests, schema maps, and non-reconstructive small samples only. I recommend an **MIT** or **BSD-3-Clause** licence for code and a separate note in the README that data access requires the userâ€™s own WRDS and external entitlements. That is cleaner for hiring reviewers than a vague or ambiguous data policy.

A minimal Git workflow is:

```bash
git init
git checkout -b main
git add .
git commit -m "Initial commit: schema audit, ETL, baseline models, docs"
git remote add origin git@github.com:YOUR_USERNAME/patent-to-price-gap.git
git push -u origin main
```

If you use the GitHub CLI:

```bash
gh repo create patent-to-price-gap --public --source=. --remote=origin --push
```

And the minimum CI should run, on every push and pull request:

- formatting and linting,
- unit tests,
- a synthetic end-to-end smoke test,
- docs build,
- figure-regeneration checksum test for deterministic outputs.

## Timeline and compute budget

This project is feasible on your hardware if you keep the ETL disciplined and do not treat every stage as deep learning. The heavy stages are patent text processing, embedding generation, and repeated walk-forward training; the rest is largely CPU- and I/O-bound.

| Stage | Main resource | Estimated wall time on your hardware | Deliverable |
|---|---|---:|---|
| Schema audit and table validation | CPU / I/O | 0.5â€“1 day | `schema_map.yml`, field inventory |
| Initial WRDS extraction | CPU / RAM / I/O | 1â€“2 days | raw Parquet partitions + manifests |
| Patent cleaning and linkage QA | CPU / RAM | 1â€“2 days | validated patentâ€“firm panel |
| Optional USPTO enrichment | CPU / I/O | 0.5â€“1.5 days | text/classification augmentation |
| Patent embeddings | GPU | 0.5â€“2 days | patent embedding store |
| Feature store build | CPU / RAM | 0.5â€“1 day | firm-month and event panels |
| Econometric baselines | CPU | 0.5â€“1 day | first working results |
| LightGBM tuning + walk-forward | CPU / optional GPU | 1â€“2 days | production benchmark |
| Patent-set encoder tuning | GPU | 2â€“5 days | signature deep model |
| Backtests, costs, robustness | CPU | 1â€“3 days | final economic tables |
| Figure pack and paper | CPU | 1â€“2 days | polished visuals + manuscript |
| GitHub/docs/CI hardening | CPU | 1 day | public release candidate |

A realistic milestone plan is:

```mermaid
gantt
    title Patent-to-Price Gap implementation schedule
    dateFormat  YYYY-MM-DD
    section Foundations
    Schema audit and reproducibility scaffold :a1, 2026-05-28, 3d
    WRDS extracts and manifests              :a2, after a1, 5d
    section Data engineering
    Patent cleaning and firm linkage         :b1, after a2, 6d
    Optional USPTO enrichment                :b2, after b1, 4d
    Embedding store and feature builder      :b3, after b2, 6d
    section Modelling
    Baselines and factor tests               :c1, after b3, 5d
    LightGBM plus Optuna                     :c2, after c1, 5d
    Patent-set encoder                       :c3, after c2, 7d
    section Evaluation
    Backtests and transaction-cost layer     :d1, after c3, 5d
    Robustness and significance testing      :d2, after d1, 4d
    section Presentation
    Figure pack and paper                    :e1, after d2, 5d
    Docs site, CI, and GitHub release        :e2, after e1, 3d
```

In calendar terms, that is roughly a **six- to eight-week full-time build** or a **ten- to twelve-week evenings/weekends build**. The critical path is not coding complexity but linkage cleanliness and leakage control.

## Recommended sources and limitations

The core primary sources I would actively cite in the manuscript and README are:

| Category | Source | Why it belongs |
|---|---|---|
| Patent value | Kogan, Papanikolaou, Seru, Stoffman, *Technological Innovation, Resource Allocation, and Growth* | Patent-event valuation anchor îˆ€citeîˆ‚turn23view0îˆ |
| Citation ageing | Higham, Governale, Jaffe, ZÃ¼licke, *Fame and Obsolescence* | Obsolescence dynamics for citation decay îˆ€citeîˆ‚turn9academia0îˆ |
| Embedding-based patent valuation | Yang, *Predictive Patentomics* | Justifies text/embedding augmentation îˆ€citeîˆ‚turn12academia0îˆ |
| Science links and patent value | Poege et al., *Science Quality and the Value of Inventions* | Quality layer for patent interpretation îˆ€citeîˆ‚turn11academia5îˆ |
| Deep asset pricing | Chen, Pelger, Zhu, *Deep Learning in Asset Pricing* | Optional conditional pricing layer îˆ€citeîˆ‚turn25academia0îˆ |
| Factor benchmark | Kenneth French Data Library | Alpha, pricing errors, test assets, CIZ transition îˆ€citeîˆ‚turn18view1îˆ |
| Macro vintages | FRED / ALFRED API docs | Real-time macro series and vintage discipline îˆ€citeîˆ‚turn33view0îˆ |
| Patent data infrastructure | USPTO data/statistics pages | Open data portal, XML resources, classification resources îˆ€citeîˆ‚turn32view0îˆ |
| Tabular ML | LightGBM docs | Main production model justification îˆ€citeîˆ‚turn19view0îˆ |
| HPO | Optuna docs | Pruning and parallel tuning rationale îˆ€citeîˆ‚turn33view1îˆ |
| Interpretability | SHAP docs | Explainability workflow îˆ€citeîˆ‚turn19view1îˆ |
| Visual export | Matplotlib and Plotly docs | Publication-quality figure workflow îˆ€citeîˆ‚turn19view2îˆ‚turn33view2îˆ |
| Documentation and CI | GitHub Pages, GitHub Actions, Mermaid, Docker, Conda docs | Public research product delivery îˆ€citeîˆ‚turn20view0îˆ‚turn34view4îˆ‚turn21view0îˆ‚turn34view2îˆ‚turn34view1îˆ |

A few details are **intentionally marked unspecified** and should remain so until the first implementation week: the exact `wrdsapps_patents` table names and field coverage available in your account, the precise patent-text coverage inside the WRDS entitlement, and the final activation convention if grant-event timestamps are only available at date level rather than intraday level. Those are not weaknesses in the plan; they are the right places to insist on empirical confirmation rather than assumption. îˆ€citeîˆ‚turn32view0îˆ

The bottom-line recommendation is therefore clear: **build Patent-to-Price Gap**. It is distinct from your current material, hard enough to be respected, grounded enough to be publishable, visual enough to be memorable, and practical enough to ship as a polished GitHub research flagship. îˆ€fileciteîˆ‚turn0file0îˆ îˆ€fileciteîˆ‚turn0file1îˆ îˆ€fileciteîˆ‚turn0file2îˆ îˆ€fileciteîˆ‚turn0file3îˆ îˆ€fileciteîˆ‚turn0file4îˆ îˆ€fileciteîˆ‚turn0file5îˆ îˆ€fileciteîˆ‚turn0file6îˆ îˆ€fileciteîˆ‚turn0file7îˆ îˆ€fileciteîˆ‚turn0file8îˆ îˆ€fileciteîˆ‚turn0file9îˆ îˆ€fileciteîˆ‚turn0file10îˆ
