# Data Provenance

This project uses WRDS as the canonical source for the current implementation.

The WRDS schema audit on 2026-05-31 found that the available `wrdsapps_patents` entitlement contains:

- `uspatents_meta`: 2,792,128 patent grant rows, 2011-01-04 through 2019-12-31.
- `uspatents_citations`: 54,367,816 citation rows, 2011-01-04 through 2019-12-31.
- `uspatents_gvkey_linking`: 1,471,276 patent-firm link rows.

The current public-safe output uses only point-in-time patent fields for predictors. Forward citations are treated as ex-post diagnostics only and are not used in the predictive signal.

Raw WRDS data, Parquet extracts, model checkpoints, credentials, and logs remain on scratch storage and are not part of the public repository.
