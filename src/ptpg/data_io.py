from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_dataset(root: Path, label: str) -> pd.DataFrame:
    base = root / "data" / "raw" / "wrds" / label
    files = sorted(base.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files found for {label} under {base}")
    return pd.concat((pd.read_parquet(path) for path in files), ignore_index=True)


def month_end(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, errors="coerce").dt.to_period("M").dt.to_timestamp("M")


def to_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
