# Patent-to-Price Gap

This repository implements a point-in-time asset-pricing pipeline for technological novelty, patent-stock obsolescence, and market underreaction.

The public repo is code-first and data-safe. Raw WRDS extracts, public patent bulk files, model checkpoints, and credentials stay out of Git. Reproducibility is carried through schema maps, manifests, command-line stages, synthetic tests, and non-sensitive figures.

## Workflow

```mermaid
flowchart TD
    A["WRDS schema audit"] --> B["Raw WRDS extraction"]
    B --> C["Monthly and event panels"]
    C --> D["Patent text and CPC enrichment"]
    D --> E["Patent embeddings"]
    E --> F["Technology-space features"]
    F --> G["Baselines and ML"]
    F --> H["Patent-set encoder"]
    G --> I["Backtests and factor alpha"]
    H --> I
    I --> J["Portfolio sleeves"]
    I --> K["Strict feature ablations"]
    J --> L["Identification diagnostics"]
    K --> L
    L --> M["Event validation"]
    M --> N["Figure pack, dashboard, and docs"]
```

## Current Empirical Boundary

WRDS patent coverage available in this account is 2011-2019 and does not include patent text or CPC fields. The semantic technology-space tests therefore use external USPTO/PatentsView ODP bulk files cached outside Git on Amarel. The public repository contains code, manifests, and non-sensitive figures, but not raw WRDS extracts, patent bulk files, embeddings, credentials, or model checkpoints.
