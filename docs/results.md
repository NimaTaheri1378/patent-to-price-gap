# Results Snapshot

Core WRDS-linked sample: 2011-2019.

Current no-leakage run:

- Monthly panel: 765,936 firm-month rows.
- Linked patent rows: 1,558,883.
- Patent grant event panel: 148,528 event rows.
- GPU model: CUDA enabled, 2 A100 GPUs visible.

Headline diagnostics:

- The grant-event drift is positive over 5, 20, and 60 trading days.
- The first monthly long-short signal is negative over the full 2011-2019 core sample.
- LightGBM and the GPU patent-state model do not yet produce strong out-of-sample monthly return forecasts from WRDS citation/linkage proxies alone.

Interpretation: the event layer is promising, but the monthly expected-return signal needs richer patent text/classification enrichment before it should be described as evidence of patent-space underreaction.

![Innovation signal long-short](figures/decile_long_short.png)

![Patent grant event drift](figures/event_drift.png)

![Patent citation-space map](figures/patent_citation_map.png)
