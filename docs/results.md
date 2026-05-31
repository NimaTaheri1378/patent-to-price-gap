# Results Snapshot

Core WRDS-linked sample: 2011-2019.

Current no-leakage run:

- Monthly panel: 765,936 firm-month rows.
- Linked patent rows: 1,558,883.
- Patent grant event panel: 148,528 event rows.
- GPU model: CUDA enabled, 2 A100 GPUs visible.
- Added controls: VIX state variables and IBES analyst coverage/dispersion where matched.

Headline diagnostics:

- The grant-event drift is positive over 5, 20, and 60 trading days.
- The first monthly long-short signal is negative over the full 2011-2019 core sample.
- LightGBM rank IC is 0.0968 after adding VIX/IBES controls, but OOS R2 remains negative.
- The GPU patent-state model uses CUDA with 2 visible A100 GPUs and reaches test rank IC 0.1374, but OOS R2 remains negative.

Interpretation: the event layer is promising, but the monthly expected-return signal needs richer patent text/classification enrichment before it should be described as evidence of patent-space underreaction.

The second-stage implementation now includes the proposal-grade enrichment/modeling path:

- public patent text and CPC ingestion,
- PatentSBERTa-compatible embedding generation,
- technology-space novelty/crowding/obsolescence features,
- a GPU patent-set encoder over active patent portfolios,
- IBES attention controls and VIX state interactions,
- factor-alpha and transaction-cost diagnostics,
- expanded static figure pack.

The WRDS-only results below remain the current validated empirical snapshot until the external patent text/CPC layer is populated on Amarel and the full enrichment run completes. The legacy PatentsView API currently returns HTML rather than JSON from this environment; the code therefore supports PatentsView ODP bulk tables and USPTO grant XML archives under ignored external-data folders.

![Innovation signal long-short](figures/decile_long_short.png)

![Patent grant event drift](figures/event_drift.png)

![Patent citation-space map](figures/patent_citation_map.png)

![Transaction-cost frontier](figures/transaction_cost_frontier.png)

![Factor alpha](figures/factor_alpha.png)

![Feature importance](figures/feature_importance.png)
