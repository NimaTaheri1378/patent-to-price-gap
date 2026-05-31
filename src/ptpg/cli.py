from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .pipeline import write_stage_placeholder
from .public_check import run_public_check
from .schema_audit import run_schema_audit
from .smoke_pull import run_smoke_pull
from .source_profile import run_source_profile
from .extract_wrds import run_extract_wrds
from .build_panels import run_build_panels
from .models.baselines import run_train_baselines
from .models.gpu_encoder import run_train_gpu_encoder
from .viz.figures import run_make_figures


def _print(payload: dict) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _redact_env() -> None:
    for key in list(os.environ):
        if any(token in key.upper() for token in ("PASSWORD", "SECRET", "TOKEN", "API_KEY")):
            os.environ[key] = "***REDACTED_IN_PROCESS***"


def main() -> None:
    parser = argparse.ArgumentParser(prog="ptpg", description="Patent-to-Price Gap pipeline")
    parser.add_argument("--root", default=None, help="Project root. Defaults to current directory.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("schema-audit", help="Audit WRDS schemas/tables/columns and write schema_map.yml")
    sub.add_parser("profile-sources", help="Count rows and date coverage for canonical source tables")

    smoke = sub.add_parser("smoke-pull", help="Pull tiny WRDS samples from top candidate tables")
    smoke.add_argument("--limit", type=int, default=5)

    extract = sub.add_parser("extract-wrds", help="Extract WRDS source data to sharded Parquet")
    extract.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    extract.add_argument("--start-year", type=int, default=1982)
    extract.add_argument("--end-year", type=int, default=2026)
    extract.add_argument("--limit", type=int, default=None)

    sub.add_parser("build-panels", help="Build monthly firm panel and patent grant event panel")
    sub.add_parser("train-baselines", help="Run sorts, Fama-MacBeth, Elastic Net, and LightGBM")
    gpu = sub.add_parser("train-gpu-encoder", help="Train GPU patent-state model")
    gpu.add_argument("--epochs", type=int, default=20)
    gpu.add_argument("--batch-size", type=int, default=4096)
    sub.add_parser("backtest", help="Alias for train-baselines")
    sub.add_parser("make-figures", help="Generate static figure pack")

    sub.add_parser("public-check", help="Scan tracked-size text files for likely secrets")

    args = parser.parse_args()
    root = str(Path(args.root).resolve()) if args.root else None
    if args.cmd == "schema-audit":
        _print(run_schema_audit(root))
    elif args.cmd == "profile-sources":
        _print(run_source_profile(root))
    elif args.cmd == "smoke-pull":
        _print(run_smoke_pull(root, limit=args.limit))
    elif args.cmd == "extract-wrds":
        _print(run_extract_wrds(root, mode=args.mode, start_year=args.start_year, end_year=args.end_year, limit=args.limit))
    elif args.cmd == "build-panels":
        _print(run_build_panels(root))
    elif args.cmd in {"train-baselines", "backtest"}:
        _print(run_train_baselines(root))
    elif args.cmd == "train-gpu-encoder":
        _print(run_train_gpu_encoder(root, epochs=args.epochs, batch_size=args.batch_size))
    elif args.cmd == "make-figures":
        _print(run_make_figures(root))
    elif args.cmd == "public-check":
        _print(run_public_check(root))
    else:
        _print(write_stage_placeholder(args.cmd, root))


if __name__ == "__main__":
    main()
