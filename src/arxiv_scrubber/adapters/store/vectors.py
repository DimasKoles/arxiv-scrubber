"""Small, deliberately constrained helpers around sqlite-vec virtual tables."""

from __future__ import annotations

import struct
from collections.abc import Sequence

import sqlite_vec  # type: ignore[import-untyped]
from sqlalchemy.orm import Session

VectorKey = int | str

_TABLE_KEYS = {"vec_profile_items": "item_key", "vec_papers": "paper_id"}


def _key_column(table: str) -> str:
    try:
        return _TABLE_KEYS[table]
    except KeyError as error:
        raise ValueError(f"Unsupported vector table: {table}") from error


def upsert_vector(session: Session, table: str, key: VectorKey, vector: Sequence[float]) -> None:
    """Insert or replace one vector in a known sqlite-vec table.

    sqlite-vec ``vec0`` tables reject ``INSERT OR REPLACE`` for an existing key, so the old row is deleted first.
    """
    key_column = _key_column(table)
    connection = session.connection()
    connection.exec_driver_sql(f"DELETE FROM {table} WHERE {key_column} = ?", (key,))  # noqa: S608
    connection.exec_driver_sql(
        f"INSERT INTO {table} ({key_column}, embedding) VALUES (?, ?)",  # noqa: S608
        (key, sqlite_vec.serialize_float32(list(vector))),
    )


def nearest(session: Session, table: str, vector: Sequence[float], k: int) -> list[tuple[VectorKey, float]]:
    """Return at most ``k`` keys ordered by sqlite-vec distance."""
    if k < 1:
        return []
    key_column = _key_column(table)
    rows = session.connection().exec_driver_sql(
        f"SELECT {key_column}, distance FROM {table} WHERE embedding MATCH ? AND k = ? ORDER BY distance",  # noqa: S608
        (sqlite_vec.serialize_float32(list(vector)), k),
    )
    return [(key, float(distance)) for key, distance in rows]


def delete_vector(session: Session, table: str, key: VectorKey) -> None:
    """Remove one vector from a known sqlite-vec table."""
    key_column = _key_column(table)
    statement = f"DELETE FROM {table} WHERE {key_column} = ?"  # noqa: S608
    session.connection().exec_driver_sql(statement, (key,))


def get_vectors(session: Session, table: str, keys: Sequence[VectorKey]) -> dict[VectorKey, list[float]]:
    """Read the stored vectors for the given keys; missing keys are absent from the result."""
    key_column = _key_column(table)
    found: dict[VectorKey, list[float]] = {}
    for start in range(0, len(keys), 500):
        chunk = keys[start : start + 500]
        placeholders = ",".join("?" * len(chunk))
        rows = session.connection().exec_driver_sql(
            f"SELECT {key_column}, embedding FROM {table} WHERE {key_column} IN ({placeholders})",  # noqa: S608
            tuple(chunk),
        )
        for key, blob in rows:
            found[key] = list(struct.unpack(f"{len(blob) // 4}f", blob))
    return found


def all_vectors(session: Session, table: str) -> dict[VectorKey, list[float]]:
    """Read every vector of a known sqlite-vec table."""
    key_column = _key_column(table)
    rows = session.connection().exec_driver_sql(f"SELECT {key_column}, embedding FROM {table}")  # noqa: S608
    return {key: list(struct.unpack(f"{len(blob) // 4}f", blob)) for key, blob in rows}
