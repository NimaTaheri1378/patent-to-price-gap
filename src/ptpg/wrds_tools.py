from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pandas as pd


def assert_pgpass_safe() -> dict[str, str | bool]:
    pgpass = Path.home() / ".pgpass"
    exists = pgpass.exists()
    perms = oct(pgpass.stat().st_mode)[-3:] if exists else "missing"
    return {
        "pgpass_exists": exists,
        "pgpass_permissions": perms,
        "pgpass_secure": bool(exists and perms == "600"),
    }


@contextmanager
def wrds_connection() -> Iterator[object]:
    import wrds

    kwargs = {}
    user = os.environ.get("WRDS_USERNAME")
    if user:
        kwargs["wrds_username"] = user
    db = wrds.Connection(**kwargs)
    try:
        yield db
    finally:
        try:
            db.close()
        except Exception:
            pass


def raw_sql(db: object, sql: str) -> pd.DataFrame:
    return db.raw_sql(sql)  # type: ignore[attr-defined]


def quote_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def quote_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def relation(schema: str, table: str) -> str:
    return f"{quote_ident(schema)}.{quote_ident(table)}"
