"""Postgres + pgvector access: schema creation and the queries the API and jobs need.

Tables (schema `ops`):
  samples        training data as vectors (the store retraining reads from)
  predictions    every prediction the API makes, with its vector
  model_versions every model version the service has loaded
The `dw` schema (warehouse star schema) is created empty here and filled in week 3.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable, Sequence

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS ops;
CREATE SCHEMA IF NOT EXISTS dw;

CREATE TABLE IF NOT EXISTS ops.model_versions (
    version       text PRIMARY KEY,
    embedding_tag text NOT NULL,
    created_at    timestamptz NOT NULL DEFAULT now(),
    metrics       jsonb
);

CREATE TABLE IF NOT EXISTS ops.samples (
    id         bigserial PRIMARY KEY,
    split      text NOT NULL,
    text       text NOT NULL,
    intent     text NOT NULL,
    origin     text NOT NULL DEFAULT 'dataset',
    embedding  vector({dim}) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS samples_split_text_uq ON ops.samples (split, md5(text));

CREATE TABLE IF NOT EXISTS ops.predictions (
    id               bigserial PRIMARY KEY,
    created_at       timestamptz NOT NULL DEFAULT now(),
    text             text NOT NULL,
    embedding        vector({dim}) NOT NULL,
    predicted_intent text NOT NULL,
    confidence       real NOT NULL,
    auto_routed      boolean NOT NULL,
    model_version    text NOT NULL,
    latency_ms       real
);
CREATE INDEX IF NOT EXISTS predictions_created_idx ON ops.predictions (created_at);
-- Week 3: which traffic batch a prediction belongs to (NULL = live traffic).
-- ADD COLUMN IF NOT EXISTS upgrades a week-2 database in place.
ALTER TABLE ops.predictions ADD COLUMN IF NOT EXISTS batch_id text;
"""

# Simulation bookkeeping, written by the replay job (never by the api). Kept in its own
# constant because the warehouse ETL also needs these tables to exist.
REPLAY_SQL = """
CREATE SCHEMA IF NOT EXISTS ops;
-- one row per replayed batch: how much drift it was built with
CREATE TABLE IF NOT EXISTS ops.replay_batches (
    batch_id     text PRIMARY KEY,
    future_share real NOT NULL,      -- planned share of tickets from unseen intents
    style_level  real NOT NULL,      -- 0 = original wording ... 1 = heavily perturbed
    n_tickets    integer NOT NULL,
    seed         integer NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT now()
);
-- labels bought for retraining: one row per labeled prediction (week 4)
CREATE TABLE IF NOT EXISTS ops.labels (
    prediction_id bigint PRIMARY KEY,
    intent        text NOT NULL,      -- the label (may be wrong: weak label)
    labeler       text NOT NULL,      -- e.g. simulated(error=0.10) or bedrock:<model id>
    strategy      text NOT NULL,      -- how the ticket was selected
    round_id      text NOT NULL,      -- which retraining round bought it
    created_at    timestamptz NOT NULL DEFAULT now()
);
-- ground truth for replayed predictions (live traffic has none)
CREATE TABLE IF NOT EXISTS ops.replay_truth (
    prediction_id bigint PRIMARY KEY,
    true_intent   text NOT NULL,
    original_text text NOT NULL      -- the dataset text before perturbation
);
"""

INSERT_SAMPLE_SQL = """
INSERT INTO ops.samples (split, text, intent, origin, embedding)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (split, md5(text)) DO NOTHING
"""


def as_array(v) -> np.ndarray:
    """A vector read from Postgres as float32 numpy (newer pgvector returns a Vector object)."""
    return np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v, dtype=np.float32)


class SchemaMismatch(RuntimeError):
    """The tables exist with a different vector size than the current embedding model."""


def wait_for_db(url: str, timeout: float = 60.0) -> None:
    """Block until Postgres accepts connections (it may still be starting)."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            with psycopg.connect(url, connect_timeout=3):
                return
        except psycopg.OperationalError as err:
            if time.monotonic() > deadline:
                raise
            log.info("waiting for database: %s", str(err).strip().splitlines()[0])
            time.sleep(2)


def _existing_dim(conn: psycopg.Connection, table: str) -> int | None:
    row = conn.execute(
        "SELECT atttypmod FROM pg_attribute "
        "WHERE attrelid = %s::regclass AND attname = 'embedding'",
        (table,),
    ).fetchone()
    return None if row is None else int(row[0])


def ensure_schema(url: str, dim: int) -> None:
    """Create everything that is missing. Safe to run on every start."""
    if not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"dim must be a positive integer, got {dim!r}")
    with psycopg.connect(url, autocommit=True, connect_timeout=5) as conn:
        conn.execute(SCHEMA_SQL.format(dim=dim))
        conn.execute(REPLAY_SQL)
        for table in ("ops.samples", "ops.predictions"):
            existing = _existing_dim(conn, table)
            if existing != dim:
                raise SchemaMismatch(
                    f"{table}.embedding has size {existing} but the embedding model produces "
                    f"{dim}. You switched embedding models: either switch back, or drop the "
                    "ops schema and reload (DROP SCHEMA ops CASCADE)."
                )


def make_pool(url: str, max_size: int = 5) -> ConnectionPool:
    """Connection pool whose connections understand the pgvector type.

    Call ensure_schema() first: register_vector needs the extension to exist.
    """
    pool = ConnectionPool(
        url,
        min_size=1,
        max_size=max_size,
        kwargs={"autocommit": True, "connect_timeout": 3},
        configure=register_vector,
        open=False,
    )
    pool.open(wait=True, timeout=30)
    return pool


class Repository:
    """The few queries the service needs. Everything goes through the pool."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def close(self) -> None:
        self._pool.close()

    def ping(self) -> bool:
        try:
            with self._pool.connection() as conn:
                conn.execute("SELECT 1")
            return True
        except Exception:  # noqa: BLE001 - readiness only needs a yes/no
            return False

    def register_model(self, version: str, embedding_tag: str, metrics: dict | None) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO ops.model_versions (version, embedding_tag, metrics) "
                "VALUES (%s, %s, %s) ON CONFLICT (version) DO NOTHING",
                (version, embedding_tag, json.dumps(metrics) if metrics else None),
            )

    def log_prediction(
        self,
        *,
        text: str,
        embedding: np.ndarray,
        intent: str,
        confidence: float,
        auto_routed: bool,
        model_version: str,
        latency_ms: float,
        batch_id: str | None = None,
    ) -> int:
        with self._pool.connection() as conn:
            row = conn.execute(
                "INSERT INTO ops.predictions "
                "(text, embedding, predicted_intent, confidence, auto_routed, model_version, "
                "latency_ms, batch_id) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (text, embedding, intent, confidence, auto_routed, model_version, latency_ms,
                 batch_id),
            ).fetchone()
        return int(row[0])

    def insert_samples(self, rows: Iterable[Sequence]) -> None:
        """rows: (split, text, intent, origin, embedding). Duplicates are skipped."""
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(INSERT_SAMPLE_SQL, list(rows))

    def record_batch(
        self, batch_id: str, future_share: float, style_level: float, n_tickets: int, seed: int
    ) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO ops.replay_batches "
                "(batch_id, future_share, style_level, n_tickets, seed) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (batch_id) DO NOTHING",
                (batch_id, future_share, style_level, n_tickets, seed),
            )

    def add_truth(self, rows: Iterable[Sequence]) -> None:
        """rows: (prediction_id, true_intent, original_text)."""
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO ops.replay_truth (prediction_id, true_intent, original_text) "
                    "VALUES (%s, %s, %s) ON CONFLICT (prediction_id) DO NOTHING",
                    list(rows),
                )

    def count(self, table: str) -> int:
        if table not in {
            "ops.samples", "ops.predictions", "ops.model_versions",
            "ops.replay_batches", "ops.replay_truth",
        }:
            raise ValueError(f"unknown table {table!r}")
        with self._pool.connection() as conn:
            return int(conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
