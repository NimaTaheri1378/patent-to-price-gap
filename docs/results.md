# Results Snapshot

Core WRDS-linked sample: 2011-2019.

Current no-leakage run, refreshed after the full text/CPC enrichment:

- Monthly panel: 765,936 firm-month rows.
- Linked patent rows: 1,558,883.
- Patent grant event panel: 148,528 event rows.
- USPTO/PatentsView ODP text/CPC match: 1,371,777 linked patents, 94.2% of linked candidate patents.
- Full PatentSBERTa-compatible embedding run: 768-dimensional sentence-transformer vectors on CUDA, no hash fallback.
- Technology feature coverage: 218,297 linked embedding patent-months and 79,352 nonzero enriched firm-month rows.
- GPU models: CUDA enabled, 2 A100 GPUs visible.

Headline diagnostics:

- The grant-event drift is positive over 5, 20, and 60 trading days.
- Text/CPC semantic signals have positive monthly rank ICs: local crowding 0.0147, embedding grant value 0.0145, obsolescence hazard 0.0142, market novelty 0.0139, and self novelty 0.0133, all with HAC t-statistics around 2.8 to 3.2.
- Those semantic signals do not yet translate into strong tradable monthly spreads: annualized high-minus-low returns are positive but small, about 1.2% to 1.9%, with HAC t-statistics below 1.1.
- The WRDS-only innovation signal remains negative in monthly portfolio tests: -6.65% annualized, HAC t-statistic -3.98.
- The patent-set encoder has held-out rank IC 0.1082 in the model manifest, but its current sparse monthly portfolio implementation is negative and should not be used as a trading result.
- LightGBM rank IC is 0.1099 and the tabular GPU model rank IC is 0.1202; both OOS R2 values remain negative.
- The evaluated patent-set portfolio has negative factor-adjusted alpha, roughly -3.1% to -4.1% annualized across CAPM/FF specifications.
- Portfolio sleeve diagnostics now separate broad monthly, patent-intensive monthly, and grant-event sleeves. The broad walk-forward LightGBM sleeve earns 9.59% annualized gross with HAC t-statistic 1.50; after 10 bps one-way costs it falls to 8.21%, and after 50 bps it falls to 2.72%.
- The patent-intensive walk-forward LightGBM sleeve is positive but weaker: 8.98% annualized gross, HAC t-statistic 1.18, and 7.58% after 10 bps one-way costs.
- Event sleeves are mixed. Sorting grant events by grant-value proxy is positive over 20 and 60 trading days, with mean high-minus-low returns of 0.26% and 0.42%; event sleeves sorted on the WRDS innovation signal are negative, especially over 60 trading days.
- Strict annual walk-forward validation now covers 2015-2019. Elastic Net has mean monthly rank IC 0.0068 and an economically flat high-minus-low return. Optuna-selected LightGBM has pooled rank IC 0.0483 and a 9.68% annualized high-minus-low return, but its mean monthly rank IC is -0.0103 and OOS R2 remains negative.
- Strict feature ablations now compare controls-only, WRDS patent-plus-controls, semantic patent-plus-controls, and full feature sets using the same annual walk-forward split. In LightGBM, patent features add economically meaningful portfolio spread relative to controls: WRDS patent-plus-controls earns 11.89% annualized high-minus-low with t-statistic 2.08, and semantic patent-plus-controls earns 13.23% with t-statistic 2.45, versus 8.07% for controls only. The monthly rank-IC evidence remains weaker and negative for LightGBM, so this is portfolio-spread evidence rather than a clean rank-IC dominance result. Elastic Net does not show a robust economic gain from the added patent features.
- The feature-ablation economics layer adds turnover, transaction-cost frontiers, and factor alphas to the same out-of-sample portfolios. At 10 bps one-way costs, LightGBM controls-only earns 6.71% annualized net, WRDS patent-plus-controls earns 10.51% with HAC t-statistic 1.90, semantic patent-plus-controls earns 11.84% with t-statistic 2.30, and the full feature set earns 8.99%. FF5 plus momentum alphas are also positive for the LightGBM ablations, with semantic patent-plus-controls at 16.95% annualized and HAC t-statistic 3.30. Average monthly turnover is high, around 57%-58% for LightGBM, so implementation realism remains central.
- Paired incremental feature-ablation diagnostics compare each patent feature set with the controls-only strategy in the same model-months. At 10 bps one-way costs, LightGBM semantic patent features add 5.13% annualized net return over controls with HAC t-statistic 1.33, WRDS patent features add 3.80% with t-statistic 1.25, and the full feature set adds 2.29% with t-statistic 1.23. FF5 plus momentum alpha increments are also positive, 4.30% for semantic patent features and 3.77% for WRDS patent features, but their t-statistics remain below 1.4. This supports incremental patent content in the nonlinear model while keeping the claim short of a statistically sharp standalone anomaly.
- Holding-period diagnostics evaluate the frozen walk-forward scores over 1, 3, 6, and 12 month outcome windows. LightGBM is strongest at short horizons: 7.00% annualized high-minus-low at 1 month with HAC t-statistic 1.50 and 7.65% at 3 months with t-statistic 2.01, then decays to 3.91% at 6 months and 2.28% at 12 months. Elastic Net remains economically flat. Average LightGBM turnover is around 55%-57%, so longer-horizon implementation still faces high turnover.
- Portfolio-risk diagnostics now consolidate 34 gross and net return streams from 2,667 monthly or event-window observations. The best 10 bps net risk-adjusted stream is LightGBM semantic patent-plus-controls, with 11.84% annualized net return, net Sharpe 0.98, net Sortino 1.81, maximum drawdown -11.34%, and HAC t-statistic 2.75. WRDS patent-plus-controls is next at 10.51% annualized net, net Sharpe 0.82, and maximum drawdown -12.23%. The broad implemented LightGBM sleeve is still positive after costs but carries a lower net Sharpe of 0.54 and maximum drawdown -24.31%.
- Implementation-strategy diagnostics sharpen the tradable layer by using frozen out-of-sample prediction scores to form top-decile long-only, top-minus-universe, and top-minus-bottom portfolios. At 10 bps one-way costs, the LightGBM full-feature Q10 top decile earns 15.11% annualized net excess return, 7.55% relative to the equal-weighted prediction universe with Sharpe 1.13 and HAC t-statistic 2.43, and 13.50% net top-minus-bottom with Sharpe 1.18 and t-statistic 2.72. The semantic patent Q10 strategy earns 14.84% top-decile net excess return, 7.29% top-minus-universe with Sharpe 1.00 and t-statistic 2.08, and 13.27% net top-minus-bottom with Sharpe 1.13 and t-statistic 2.66.
- One-way and two-way cost-drag diagnostics apply 5, 10, 25, and 50 bps grids to 2,667 out-of-sample stream observations and 272 stream-cost cells; 32 streams have observed turnover and 2 are flagged as missing-turnover rather than treated as free to trade. At 10 bps two-way costs, LightGBM semantic patent-plus-controls falls from 13.23% gross to 10.45% net annualized with HAC t-statistic 2.43, WRDS patent-plus-controls falls from 11.89% to 9.13% with t-statistic 1.87, and the broad LightGBM sleeve falls from 9.59% to 6.84% with t-statistic 1.12.
- Factor-exposure diagnostics decompose 936 monthly portfolio observations into 112 CAPM/FF3/FF5/FF5 plus momentum regressions and 420 factor loadings. The LightGBM semantic patent-plus-controls stream has 15.55% FF5 plus momentum net alpha with HAC t-statistic 3.03; its realized 11.84% net return combines positive alpha with a -3.71% annualized factor contribution. WRDS patent-plus-controls has 15.02% net alpha with t-statistic 2.89. The broad walk-forward LightGBM stream has 11.75% net alpha with t-statistic 2.41 and low FF5 plus momentum R2 of 9.5%, so the main positive LightGBM portfolio evidence is not simply a standard-factor loading.
- French 25 pricing-error diagnostics add 108 months of WRDS/French test-asset returns, 25 size/book-to-market assets, two weighting schemes, and four factor specifications, for 200 alpha cells. CAPM leaves large pricing errors: equal-weighted mean absolute alpha is 4.65% annualized with GRS p-value 0.043, and value-weighted mean absolute alpha is 3.86% with GRS p-value 0.116. FF5 plus momentum lowers mean absolute alpha to 1.47% equal-weighted and 1.08% value-weighted, with GRS p-values 0.161 and 0.179. This validates the factor benchmark with standard test assets before interpreting patent-signal alphas.
- Attention/intangibility channel diagnostics add 6,023 signal-channel sort months, 32 high-versus-low channel spread cells, and 128 Fama-MacBeth interaction summaries. Semantic patent signals are strongest in high analyst-dispersion firms: self novelty, market novelty, obsolescence hazard, and local crowding have high-minus-low channel differences of 5.4% to 5.9% annualized, with HAC t-statistics from 2.80 to 3.25. The patent-set encoder is stronger in high-R&D firms by 13.1% annualized, but that estimate uses only 25 months. WRDS-only innovation signals are weaker in low-coverage and high-intangible-gap firms, so the channel evidence supports the semantic layer more than the WRDS count/value proxy.
- Model-selection diagnostics add 58 Diebold-Mariano loss-comparison cells and a block-bootstrap Reality Check over 14 monthly net return streams. Elastic Net variants beat LightGBM variants on absolute-error forecast loss, with the largest HAC t-statistics around 2.6 to 2.8, even though LightGBM has stronger portfolio economics. The best net-return stream remains LightGBM semantic patent-plus-controls at 11.84% annualized; the Reality Check p-value is 0.095 and the SPA-style max-t p-value is 0.066, so multiple-testing adjustment weakens but does not erase the economic evidence.
- Strategy-selection diagnostics evaluate 540 pre-specified model/filter/quantile/rebalance rules using frozen out-of-sample predictions, choose rules using only 2015-2017, and then test them in 2018-2019. The unconstrained pre-holdout winner is LightGBM walk-forward in high-R&D stocks with quintile sorting and monthly rebalancing: 11.86% annualized net beta-hedged return in selection, HAC t-statistic 3.33. In holdout it falls to -8.78%, with t-statistic -3.05, Sharpe -0.99, and about $1.10 million median capacity at a 5% ADV cap. Capacity-constrained selectors do not rescue the result: the $5 million floor selects a nonmicrocap LightGBM decile strategy with 3-month rebalancing and 3.92% holdout return, t-statistic 0.92; the $10 million floor selects a nonmicrocap quintile strategy with 0.75%, t-statistic 0.17; the $100 million floor selects a high-ADV Elastic Net decile strategy with -1.65%, t-statistic -0.50. A high-ADV LightGBM decile rule with 6-month rebalancing earns 11.27% in the holdout with t-statistic 2.38 and roughly $171 million capacity, but it is a holdout-only winner rather than an ex ante selected strategy. The sharp-strategy flag is therefore false.
- Strategy-stability diagnostics split 5,399 frozen strategy-month observations into 2015-2017 and 2018-2019 periods across 80 strategy streams. Twenty-four streams are positive in both splits. The cleanest stable result is LightGBM semantic patent-plus-controls in the strict feature-ablation portfolio: 11.84% full-sample annualized net return, 11.48% in 2015-2017, 12.37% in 2018-2019, and worst-split t-statistic 1.59. WRDS patent-plus-controls is also positive in both periods at 10.51% full-sample net return and 9.36% in the late split, but the full-feature LightGBM ablation decays from 13.19% before 2018 to 2.70% after 2017. Broad walk-forward sleeves also deteriorate sharply, and the patent-intensive sleeve and 3-month holding-period stream turn negative in 2018-2019.
- Beta-neutral diagnostics estimate ex ante rolling market betas for 520,117 firm-months and evaluate 590 strategy-month portfolio observations. The raw LightGBM full-feature high-minus-low spread is 13.61% annualized with HAC t-statistic 2.74, but after market-beta hedging and 10 bps one-way turnover costs it falls to 5.49% with t-statistic 1.10. Semantic-patent LightGBM falls from 12.44% raw to 3.16% net beta-hedged, with t-statistic 0.59. The sign remains positive for LightGBM, but this layer makes clear that beta exposure and turnover explain a material part of the raw portfolio evidence.
- Industry-neutral prediction diagnostics evaluate 4,352,308 frozen prediction rows and 1,845 strategy-months. LightGBM full-feature portfolios earn 10.88% annualized net with HAC t-statistic 2.22 before industry controls, 8.71% with t-statistic 2.03 after SIC2 score neutralization, and 4.14% with t-statistic 1.01 inside industries. Semantic-patent LightGBM falls from 10.20% raw net to 6.22% score-neutral and 3.65% within-industry, with within-industry t-statistic 1.04. The residual sign is positive, but industry composition explains a material part of the raw machine-learning spread.
- Robustness diagnostics now cover 44 signal-specification cells and 4,170 signal-month cells, adding exclusions of the top 1% market-cap firms and top 1% patent-stock firms within each month. Self novelty remains positive at 5.16% annualized in all stocks, 4.93% after excluding mega-cap firms, and 4.30% after excluding top patent-stock firms; obsolescence hazard is similarly stable at 5.13%, 5.00%, and 4.44%. The effects still disappear after within-industry neutralization and among patent-active firms.
- The WRDS innovation signal is consistently negative across the main robustness screens: -5.6% annualized in all stocks, -4.9% excluding microcaps, -4.2% in the liquid price-at-least-5 screen, -7.9% excluding mega-cap firms, -7.7% excluding top patent-stock firms, and nearly zero after industry neutralization. The walk-forward LightGBM spread is not mechanically driven by dominant firms: it is 9.59% annualized in all stocks, 9.68% excluding mega-cap firms, and 9.86% excluding top patent-stock firms, with HAC t-statistics around 1.5.
- Capacity diagnostics split signals into monthly dollar-volume and ADV buckets. The walk-forward LightGBM spread is concentrated in low-ADV stocks at 13.38% annualized with HAC t-statistic 3.85, but that bucket has only about $0.8 million median capacity at a 5% ADV cap and would require roughly 600% p95 participation for a $100 million reference strategy. High-ADV LightGBM is negative at -2.16% annualized. Semantic patent signals are economically smaller but more scalable in high-ADV names: local crowding, obsolescence hazard, market novelty, self novelty, and embedding grant value earn about 2.5% to 3.1% annualized in high-ADV stocks, with median 5% ADV capacity around $856 million to $906 million and $100 million p95 participation below 0.6%.
- Macro-state interaction diagnostics add 482 month-signal cross-sectional slope estimates, 54 signal-state interaction regressions, and 52 valid high-versus-low state-sort comparisons. The cleanest semantic interaction is self novelty with credit spreads: a one-standard-deviation higher credit spread raises the annualized cross-sectional self-novelty slope by 0.70 percentage points, with HAC t-statistic 2.45. Embedding grant value is weaker when rates are high: its interactions with 5-year Treasury yields, 10-year real rates, and 5-year real yields are -0.45, -0.34, and -0.33 percentage points annualized, with HAC t-statistics from -2.26 to -2.13. Patent-set encoder macro interactions are larger but use only 25 months, so they are reported as exploratory rather than a headline pricing result.
- Block-bootstrap inference confirms the conservative interpretation: semantic high-minus-low spreads are positive but their 5%-95% bootstrap intervals include zero, while the WRDS innovation signal and WRDS patent-value proxy are reliably negative.
- Month-shuffled placebos put the negative WRDS innovation signal well outside the placebo range. Semantic signals are positive relative to placebo means, but their empirical placebo p-values remain too large for a strong anomaly claim.
- Walk-forward model comparison is mixed. Elastic Net has a higher mean monthly rank IC than LightGBM by 0.0171, HAC t-statistic 1.22, while LightGBM has a higher annualized high-minus-low return by 10.2 percentage points, HAC t-statistic 1.56 in the opposite direction.
- Walk-forward calibration is not monotonic enough for a clean pricing claim. LightGBM's top prediction decile has the highest realized return, about 14.0% annualized, but middle deciles are noisy; Elastic Net is flatter.
- TreeSHAP-style LightGBM attribution on 50,000 held-out explanation rows shows that VIX, term spread, momentum, credit spread, reversal, value, R&D intensity, size, leverage, and profitability dominate the flexible model. Patent variables and patent-macro interactions contribute, but they are not the main drivers of the LightGBM score in this run.
- Queue-timing diagnostics are feasible with WRDS grant/application dates. Leave-one-firm-out application queue pendency strongly predicts realized patent pendency, with a standardized first-stage coefficient of 0.2217, t-statistic 318.90, R2 0.0492, and 1,469,437 patents.
- Queue-sorted grant-event returns do not support a clean positive underreaction mechanism. High-minus-low returns by leave-one-firm-out queue pendency are -0.05% over 5 trading days, -0.04% over 20 trading days, and -0.51% over 60 trading days, with the 60-day HAC t-statistic equal to -2.22.
- Event pre-trend placebos are important. Mean post-grant returns are positive over 5, 20, and 60 trading days, but matched pre-grant returns are also positive; post-minus-pre differences are small and statistically weak across all three windows.
- Fake grant-date placebos reinforce the timing caution. Actual grant-date mean returns are 0.32%, 1.16%, and 3.21% over 5, 20, and 60 trading days, but pseudo-events 365 days earlier are 0.36%, 1.24%, and 3.37%; actual-minus-fake differences are small with HAC t-statistics between -0.23 and -0.12.
- Within-firm event validation does not rescue a positive underreaction claim. Grant-value proxy slopes are near zero, while the WRDS innovation signal is negative within firm at 20 and 60 trading days, with HAC t-statistics -1.97 and -2.61.
- No publication-date field is detected in the WRDS/PatentsView-derived inputs used by the current run, so publication-stage timing tests remain infeasible without another publication-date source.

Interpretation: the semantic layer is empirically useful for cross-sectional ranking, and the strongest current claim is an implementable frozen prediction strategy rather than a pure one-variable patent anomaly. The top-decile implementation frontier is now sharp enough to lead the repo, while the beta-neutral, industry-neutral, capacity, and holdout-selection checks keep the economic interpretation disciplined.

Interactive dashboard: [docs/dashboard.html](dashboard.html).

The proposal-grade enrichment/modeling path now includes:

- public patent text and CPC ingestion,
- PatentSBERTa-compatible embedding generation,
- technology-space novelty/crowding/obsolescence features,
- a GPU patent-set encoder over active patent portfolios,
- strict annual walk-forward Elastic Net and Optuna-LightGBM horse races,
- IBES attention controls and VIX state interactions,
- factor-alpha, transaction-cost, broad/patent-intensive/event sleeves, state-dependent, event-heterogeneity, queue-timing identification, pre-trend and fake-date placebos, within-firm event validation, robustness, capacity, bootstrap, placebo, calibration, TreeSHAP-style interpretability, and Fama-MacBeth horse-race diagnostics,
- strict controls/WRDS/semantic feature-ablation diagnostics,
- long-only, top-minus-universe, and top-minus-bottom implementation strategy diagnostics,
- paired incremental patent-feature contribution diagnostics,
- holding-period decay diagnostics,
- portfolio Sharpe, Sortino, drawdown, and tail-risk diagnostics,
- one-way and two-way transaction-cost drag diagnostics,
- ADV-bucket capacity and participation diagnostics,
- macro-state interaction diagnostics,
- factor exposure and alpha decomposition diagnostics,
- French 25 pricing-error and GRS diagnostics,
- attention/intangibility channel diagnostics,
- Diebold-Mariano and Reality Check model-selection diagnostics,
- ex ante market-beta-hedged long-short diagnostics,
- industry-neutral prediction portfolio diagnostics,
- split-sample strategy-stability diagnostics,
- pre-holdout strategy-selection, rebalance-frequency, capacity-constrained selection, and 2018-2019 holdout diagnostics,
- expanded static figure pack and interactive dashboard.

![Strict walk-forward rank IC](figures/walk_forward_rank_ic.png)

![Strict walk-forward cumulative return](figures/walk_forward_cumulative.png)

![Robustness summary](figures/robustness_summary.png)

![Capacity by liquidity](figures/capacity_by_liquidity.png)

![ADV capacity diagnostics](figures/capacity_adv_diagnostics.png)

![Macro interaction diagnostics](figures/macro_interactions.png)

![Block-bootstrap signal inference](figures/bootstrap_signal_inference.png)

![Month-shuffled placebo summary](figures/placebo_signal_summary.png)

![Walk-forward model comparison](figures/model_comparison.png)

![Walk-forward calibration](figures/walk_forward_calibration.png)

![Feature ablation rank IC](figures/feature_ablation_rank_ic.png)

![Feature ablation high-minus-low](figures/feature_ablation_high_low.png)

![Feature ablation transaction-cost frontier](figures/feature_ablation_costs.png)

![Feature ablation factor alpha](figures/feature_ablation_alpha.png)

![Paired patent-feature increment over controls](figures/feature_ablation_incremental.png)

![Holding-period decay](figures/holding_period_decay.png)

![Portfolio risk diagnostics](figures/portfolio_risk_diagnostics.png)

![Implementation strategy diagnostics](figures/implementation_strategy_diagnostics.png)

![Strategy-stability diagnostics](figures/strategy_stability_diagnostics.png)

![Cost-drag diagnostics](figures/cost_drag_diagnostics.png)

![Factor exposure loadings](figures/factor_exposure_loadings.png)

![Pricing-error diagnostics](figures/pricing_error_diagnostics.png)

![Attention and intangibility channel diagnostics](figures/channel_diagnostics.png)

![Model-selection diagnostics](figures/model_selection_diagnostics.png)

![Beta-neutral diagnostics](figures/beta_neutral_diagnostics.png)

![Industry-neutral prediction diagnostics](figures/industry_neutral_diagnostics.png)

![Strategy selection diagnostics](figures/strategy_selection_diagnostics.png)

![Portfolio sleeve summary](figures/portfolio_sleeve_summary.png)

![Portfolio sleeve cost frontier](figures/portfolio_sleeve_costs.png)

![LightGBM TreeSHAP feature attribution](figures/shap_feature_summary.png)

![Queue-timing event sorts](figures/queue_timing_event_sorts.png)

![Patent grant event pre-trend placebo](figures/event_pretrend_placebo.png)

![Fake grant-date event placebos](figures/event_timing_placebos.png)

![Within-firm patent grant event slopes](figures/event_within_firm_slopes.png)

![Signal rank IC](figures/signal_rank_ic.png)

![Signal sort summary](figures/signal_sort_summary.png)

![Fama-MacBeth horse race](figures/fmb_horse_race.png)

![Patent grant event heterogeneity](figures/event_heterogeneity.png)

![Patent-set attention concentration](figures/attention_heatmap.png)

![Technology-space map](figures/technology_space_map.png)

![Patent frontier drift](figures/frontier_drift.png)

![Patent grant event drift](figures/event_drift.png)

![Innovation signal long-short](figures/decile_long_short.png)

![Factor alpha](figures/factor_alpha.png)

![Transaction-cost frontier](figures/transaction_cost_frontier.png)

![Patent citation-space map](figures/patent_citation_map.png)

![Feature importance](figures/feature_importance.png)
