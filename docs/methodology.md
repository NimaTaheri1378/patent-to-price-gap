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

## Evaluation

The evaluation stack reports rank IC, OOS R2, decile monotonicity, factor-adjusted alpha, turnover, transaction-cost sensitivity, event drift, and robustness by sample and controls. Random cross-validation is not used.
