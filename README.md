# Patent-to-Price Gap

Point-in-time asset-pricing research pipeline for technological novelty, patent-stock obsolescence, and market underreaction.

This repository is designed to be public-safe. It contains code, configuration templates, schema/manifests, tests, and small synthetic fixtures only. Raw WRDS/vendor data, API keys, passwords, logs with sensitive runtime context, and model weights must stay out of Git.

## Execution Model

- Local project root: `F:\Github\Patent-to-Price Gap`
- Amarel project root: `/scratch/nt612/Github/Patent-to-Price Gap`
- Active allocation: `55330454`
- Remote execution happens through SLURM on the existing allocation, with every command explicitly running from the Amarel project root.

## First Commands

```bash
python -m ptpg.cli schema-audit --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli smoke-pull --root /scratch/nt612/Github/Patent-to-Price\ Gap
python -m ptpg.cli public-check --root .
```

## Data Policy

Do not commit:

- raw WRDS extracts,
- vendor data,
- API keys,
- WRDS credentials,
- `.pgpass`,
- model checkpoints,
- logs that contain secrets,
- redistributable data whose license is unclear.

The public release should include only reproducible code, non-sensitive manifests, schema maps, synthetic fixtures, and non-reconstructive sample outputs.
