# Data Provenance

This project uses WRDS as the canonical source for the current implementation.

The WRDS schema audit on 2026-05-31 found that the available `wrdsapps_patents` entitlement contains:

- `uspatents_meta`: 2,792,128 patent grant rows, 2011-01-04 through 2019-12-31.
- `uspatents_citations`: 54,367,816 citation rows, 2011-01-04 through 2019-12-31.
- `uspatents_gvkey_linking`: 1,471,276 patent-firm link rows.

The current public-safe output uses only point-in-time patent fields for predictors. Forward citations are treated as ex-post diagnostics only and are not used in the predictive signal.

The WRDS grant and application dates support patent-pendency and queue-timing diagnostics. The current audited inputs do not expose a publication-date field, so publication-stage tests are recorded as infeasible in the identification manifest rather than approximated with grant timing.

Raw WRDS data, Parquet extracts, model checkpoints, credentials, and logs remain on scratch storage and are not part of the public repository.

## External Patent Enrichment

The proposal requires patent text and classification fields for PatentSBERTa embeddings and technology-space features. The audited WRDS entitlement does not include those fields, so the implemented enrichment layer reads public PatentsView/USPTO files from `data/external/patentsview/` or `data/external/uspto/`.

Supported inputs include CSV, TSV, TXT, Parquet, and ZIP archives containing PatentsView-style tables. The normalizer looks for patent identifiers plus title, abstract, grant date, and CPC fields. It writes only derived, local research artifacts under ignored folders. Public Git history contains no raw PatentsView/USPTO bulk files.

If a working public API endpoint is available, `ptpg enrich-patents --mode api` can fetch small batches conservatively. As of the 2026-05-31 implementation, USPTO states that PatentsView bulk downloads and dictionaries are hosted in ODP's Bulk Data Directory, and the legacy API transition is still moving; bulk files are therefore the preferred full-scale route.

On 2026-06-01, a USPTO ODP key was used ephemerally on Amarel to download only the required PatentsView ODP files from product `pvgpatdis`: `g_patent.tsv.zip`, `g_patent_abstract.tsv.zip`, and `g_cpc_current.tsv.zip`. The files are cached under ignored scratch storage at `data/external/uspto/odp/pvgpatdis/`; the public repository stores only the manifest with file names, byte counts, and checksums.

The full linked enrichment pass matched 1,371,777 patent text/CPC rows out of 1,455,860 linked candidate patents, for 94.2% coverage. The full PatentSBERTa-compatible embedding run completed on CUDA with 768-dimensional vectors and no hash fallback. The resulting embedding Parquet and model checkpoints remain outside Git under ignored scratch folders.

## Point-In-Time Discipline

Patent features activate at the grant month using the next-trading-day convention for event returns. Accounting variables enter with a six-month lag. Macro and factor controls are monthly and merged by observation month. Forward citations remain excluded from predictive signals and are used only as an ex-post diagnostic or validation variable.
