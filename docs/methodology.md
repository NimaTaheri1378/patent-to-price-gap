# Methodology

## Units and Timing

The main expected-return panel is firm-month. Patent grants are activated by grant month, with event studies using the next trading day after the grant date. Accounting controls use a six-month disclosure lag. Forecast targets are next-month excess returns.

## Main Characteristics

- `novelty_self`: cosine distance between new patent embeddings and the firm's trailing five-year patent centroid.
- `novelty_market`: cosine distance between new patent embeddings and the contemporaneous industry technology centroid.
- `crowding_local`: local rival patent density near the firm's new grants.
- `obsolescence_hazard`: similarity between the firm's installed knowledge stock and rival patent activity in crowded regions.
- `grant_value_surprise`: current grant-value proxy less the firm's trailing expected grant value.
- `intangible_gap_proxy`: patent-implied innovation stock less accounting intangibles.

## Models

The model ladder is deliberately ordered from interpretable to flexible: portfolio sorts, Fama-MacBeth regressions, Elastic Net, LightGBM, tabular GPU net, and a patent-set encoder. The patent-set encoder pools active patent embeddings with attention, then combines that learned patent representation with standard firm characteristics and macro states.

The strict walk-forward stage predicts each target year using only earlier information. For target year `Y`, the model selection window trains through `Y-2`, validates on `Y-1`, refits through `Y-1`, and predicts all firm-months in `Y`. The current WRDS entitlement begins in 2011, so the realized annual OOS window is 2015-2019 rather than the longer 1990-2025 design in the original proposal.

The feature-ablation stage applies the same target-year split to four nested information sets: standard firm/macro/attention controls, controls plus WRDS patent proxies, controls plus semantic patent features, and the full feature set. This keeps the incremental patent-feature comparison on the same out-of-sample footing as the main walk-forward models. The same ablation portfolios are also evaluated with monthly turnover, net returns under one-way transaction-cost grids, and HAC factor alphas against CAPM, FF3, FF5, and FF5 plus momentum factors.

The paired incremental feature-ablation layer compares each patent-augmented feature set with the controls-only strategy in the same model-months. It reports gross and net patent-over-controls return differences, HAC t-statistics, turnover differences, and factor-alpha increments. This test asks whether patent information adds economically useful content beyond standard controls without letting different sample months or model families drive the comparison.

The holding-period diagnostics reuse the frozen annual walk-forward scores and evaluate them over 1, 3, 6, and 12 month compounded forward excess-return windows. The code requires consecutive firm-month observations before compounding, sorts stocks into prediction deciles within month and model, and reports high-minus-low returns with horizon-aware HAC standard errors.

The portfolio-risk diagnostics consolidate the out-of-sample return streams from the main decile backtest, strict walk-forward models, feature ablations, portfolio sleeves, and holding-period tests. For each stream, the diagnostics report gross and 10 bps one-way net annualized returns, volatility, Sharpe, Sortino, maximum drawdown, hit rate, tail loss, and HAC t-statistics.

The implementation-strategy diagnostics reuse the frozen strict feature-ablation prediction files. Within each model and feature group, the stage forms monthly top-decile long-only portfolios, equal-weight prediction-universe benchmarks, and top-minus-bottom portfolios. It charges one-way turnover costs on the long-only top leg and both legs of the long-short spread, then reports net excess returns, benchmark-relative returns, Sharpe ratios, drawdowns, HAC t-statistics, and CAPM/FF factor alphas. No model is retrained in this stage.

The cost-drag diagnostics rerun the same out-of-sample return streams through a full transaction-cost grid under one-way and two-way conventions. The one-way convention charges both long and short legs once on observed turnover; the two-way convention doubles that drag as a stricter round-trip stress test. Streams without observed turnover are flagged as missing-turnover streams rather than treated as free to trade. This separates signal quality from implementation fragility.

The ADV-capacity diagnostics sort the implementation universe into month-specific average daily dollar volume buckets using lagged month-end price and volume. For each signal, the stage reconstructs equal-weight long-short rebalance trades, reports return spreads within ADV buckets, and estimates median capacity at a 5% ADV participation cap for a 100 million dollar reference strategy.

The macro-interaction diagnostics test whether patent signals are priced differently across volatility, credit, term-spread, and real-rate states. The first step estimates month-by-month cross-sectional signal slopes after standard controls, then regresses those monthly slopes on standardized macro states with HAC inference. A companion sort test compares each signal's high-minus-low return in high-state months versus low-state months, requiring both state buckets before reporting a differential.

The factor-exposure diagnostics regress monthly gross and net return streams on CAPM, FF3, FF5, and FF5 plus momentum factors. The output decomposes realized returns into annualized alpha, factor contributions, residual volatility, R2, HAC t-statistics, and individual factor betas.

The pricing-error diagnostics use the French 25 size/book-to-market test assets from WRDS. Value- and equal-weighted test-asset excess returns are regressed on CAPM, FF3, FF5, and FF5 plus momentum factors, then summarized as asset-level alphas, HAC alpha t-statistics, R2, and GRS-style joint alpha tests. This stage checks whether the factor benchmark itself prices standard test assets before the patent-signal alphas are interpreted.

The channel-diagnostics layer tests the proposal's attention and intangibility mechanism directly. Within each month, it splits firms by high R&D intensity, low analyst coverage, high analyst dispersion, and high patent-accounting intangible gap; then it re-sorts patent signals inside each channel bucket and reports the difference between high-channel and low-channel high-minus-low returns. A companion Fama-MacBeth interaction regression uses monthly z-scored signal, channel, and signal-by-channel terms.

The model-selection diagnostics compare frozen out-of-sample forecasts using Diebold-Mariano loss tests on monthly mean loss differentials. The same stage runs a block-bootstrap Reality Check over monthly net return streams, which keeps the best observed strategy from being interpreted without accounting for the number of tried model families and sleeves.

The strategy-selection diagnostics take the frozen out-of-sample prediction files as inputs, define a transparent grid of model, feature-group, liquidity, patent-activity, attention, quantile-width, and rebalance-frequency portfolio rules, select rules using only pre-holdout months, and then report 2018-2019 holdout returns. The reported holdout series subtracts one-way turnover costs, hedges ex ante market-beta spread using rolling betas available at formation, and reports ADV-based participation capacity for a 100 million dollar reference strategy. A companion capacity-constrained selection pass repeats the pre-holdout selection after requiring the selected rule's median ADV capacity to clear fixed investability floors.

The strategy-stability diagnostics split frozen return streams into pre-2018 and 2018-2019 periods by default. The stage covers walk-forward models, feature ablations, portfolio sleeves, holding-period streams, beta-neutral and industry-neutral portfolios, and only those strategy-selection rules that were selected before the holdout or by the pre-specified capacity-floor selector. It reports full-sample, early-period, and late-period net returns, HAC t-statistics, worst-split returns, sign consistency, and a stable-positive flag.

The beta-neutral diagnostics estimate stock-level market betas from rolling monthly return histories available by each formation month. They then evaluate the frozen prediction scores as high-minus-low portfolios, subtract the ex ante beta spread times the next month's market factor return, and apply one-way turnover costs. This separates raw spread evidence from returns that depend on systematic market-beta tilts.

The industry-neutral prediction diagnostics reuse the frozen walk-forward and feature-ablation prediction files. They report three portfolio specifications for each model stream: the raw prediction sort, an industry-score-neutral sort that demeans scores within SIC2 industry-month before forming global long-short portfolios, and a within-industry sort that forms long and short legs inside SIC2 industries before aggregating across industries. This test separates broad industry composition from residual stock selection inside industries.

## Empirical Extensions

The robustness, validation, and interpretability layers now report signal-by-signal monthly rank IC, high-minus-low portfolio returns, factor alphas by signal, Fama-MacBeth horse races with z-scored point-in-time predictors, state-dependent sorts, grant-event heterogeneity, sample screens, dominant-firm exclusions, signal delays, industry-neutral sorts, liquidity-capacity splits, block-bootstrap confidence intervals, month-shuffled placebo sorts, walk-forward model-comparison differences, strict feature-ablation differences, prediction-decile calibration, and TreeSHAP-style LightGBM feature attribution. The event heterogeneity tests form terciles within grant month and summarize high-minus-low post-grant returns with HAC time-series inference over calendar months.

The identification-diagnostics layer uses WRDS application and grant dates to construct patent pendency and leave-one-firm-out patent-examiner queue cells. Queue cells are defined by patent type, first CPC section when available, and application year. The diagnostics report a first-stage regression of realized pendency on leave-one-firm-out queue pendency, grant-event sorts by queue pendency and residual pendency, and pre-event return placebos that compare post-grant drift with the same stock's return before the grant date. Publication-stage timing tests are reported as infeasible unless a publication-date field is present in the available patent inputs.

The event-validation layer adds two tighter timing checks. First, it computes returns after fake grant dates 180 and 365 calendar days before the actual grant date using the same stock's CRSP daily returns, then compares actual and fake event means by calendar month with HAC time-series inference. Second, it estimates within-firm event slopes by demeaning patent signals and event-window returns within firm, then summarizing monthly cross-sectional slopes over time.

The portfolio-sleeves layer implements the proposal's broad, patent-intensive, and event-sleeve reporting hierarchy. Monthly sleeves sort stocks on the strict walk-forward prediction when available and report broad-universe and patent-active variants with turnover, cost drag, and factor alpha. Event sleeves sort patent grants by grant value or patent signals and report high-minus-low event-window returns over 5, 20, and 60 trading days.

## Evaluation

The evaluation stack reports rank IC, OOS R2, decile monotonicity, implementation top-decile and top-minus-universe returns, factor-adjusted alpha, paired patent-over-controls alpha increments, factor load decomposition, French 25 pricing-error diagnostics, attention/intangibility channel diagnostics, turnover, one-way and two-way transaction-cost drag, sleeve-level and feature-ablation economics, macro-state signal interactions, pre-holdout strategy selection with rebalance-frequency and capacity-constrained holdout validation, split-sample strategy stability, holding-period decay, Sharpe, Sortino, maximum drawdown, ex ante market-beta-hedged and industry-neutral portfolio returns, Diebold-Mariano forecast-loss comparisons, Reality Check data-snooping diagnostics, event drift, robustness by sample, controls, timing, and dominant-firm exclusions, capacity by dollar-volume tercile, ADV-bucket participation capacity, bootstrap uncertainty, placebo fit, calibration, interpretability, and visual diagnostics. Random cross-validation is not used.
