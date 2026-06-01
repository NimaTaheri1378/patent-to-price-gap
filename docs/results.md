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
- Strict annual walk-forward validation now covers 2015-2019. Elastic Net has mean monthly rank IC 0.0068 and an economically flat high-minus-low return. Optuna-selected LightGBM has pooled rank IC 0.0483 and a 9.68% annualized high-minus-low return, but its mean monthly rank IC is -0.0103 and OOS R2 remains negative.

Interpretation: the semantic layer is empirically useful for cross-sectional ranking, and the grant-event layer remains promising. The monthly portfolio evidence is still not strong enough to claim a tradable patent underreaction anomaly.

The proposal-grade enrichment/modeling path now includes:

- public patent text and CPC ingestion,
- PatentSBERTa-compatible embedding generation,
- technology-space novelty/crowding/obsolescence features,
- a GPU patent-set encoder over active patent portfolios,
- strict annual walk-forward Elastic Net and Optuna-LightGBM horse races,
- IBES attention controls and VIX state interactions,
- factor-alpha, transaction-cost, state-dependent, event-heterogeneity, and Fama-MacBeth horse-race diagnostics,
- expanded static figure pack.

![Strict walk-forward rank IC](figures/walk_forward_rank_ic.png)

![Strict walk-forward cumulative return](figures/walk_forward_cumulative.png)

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
