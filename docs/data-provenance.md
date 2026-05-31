# Data Provenance

This project uses WRDS as the canonical source for the current implementation.

The WRDS schema audit on 2026-05-31 found that the available `wrdsapps_patents` entitlement contains:

- `uspatents_meta`: 2,792,128 patent grant rows, 2011-01-04 through 2019-12-31.
- `uspatents_citations`: 54,367,816 citation rows, 2011-01-04 through 2019-12-31.
- `uspatents_gvkey_linking`: 1,471,276 patent-firm link rows.

The current public-safe output uses only point-in-time patent fields for predictors. Forward citations are treated as ex-post diagnostics only and are not used in the predictive signal.

Raw WRDS data, Parquet extracts, model checkpoints, credentials, and logs remain on scratch storage and are not part of the public repository.

## External Patent Enrichment

The proposal requires patent text and classification fields for PatentSBERTa embeddings and technology-space features. The audited WRDS entitlement does not include those fields, so the implemented enrichment layer reads public PatentsView/USPTO files from `data/external/patentsview/` or `data/external/uspto/`.

Supported inputs include CSV, TSV, TXT, Parquet, and ZIP archives containing PatentsView-style tables. The normalizer looks for patent identifiers plus title, abstract, grant date, and CPC fields. It writes only derived, local research artifacts under ignored folders. Public Git history contains no raw PatentsView/USPTO bulk files.

If a working public API endpoint is available, `ptpg enrich-patents --mode api` can fetch small batches conservatively. As of the 2026-05-31 implementation, USPTO states that PatentsView bulk downloads and dictionaries are hosted in ODP's Bulk Data Directory, and the legacy API transition is still moving; bulk files are therefore the preferred full-scale route.

When a USPTO ODP API key is available outside Git, `ptpg download-odp-product` can list and download official ODP product files into `data/external/uspto/odp/`. The manifest records file counts and checksums but never stores the key.

## Point-In-Time Discipline

Patent features activate at the grant month using the next-trading-day convention for event returns. Accounting variables enter with a six-month lag. Macro and factor controls are monthly and merged by observation month. Forward citations remain excluded from predictive signals and are used only as an ex-post diagnostic or validation variable.
