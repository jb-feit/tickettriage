"""Data warehouse (schema `dw`): a star schema loaded from the operational tables (`ops`).

Why two schemas
  ops  is written by the api, one row per request, optimised for fast inserts (OLTP).
  dw   is read by dashboards and reports, organised for questions like "auto-route rate per
       day and model version" (OLAP). The ETL job below copies ops -> dw.

Star schema
                       dim_date
                           |
  dim_intent --- fact_prediction --- dim_model_version
                           |
                       dim_batch

  fact_prediction  grain = one prediction served by the api. Measures: confidence,
                   auto_routed, latency_ms, text_length. true_intent_key is filled when the
                   ground truth is known (replayed traffic, part 2).
  dim_intent       every intent with its role: launch (trained on), future (hidden from
                   training, used to simulate drift) or unknown.
  dim_model_version every model version the api has served, with its offline test scores.
  dim_batch        where traffic came from: 'live' or a tagged replay batch.
  dim_date         calendar attributes, so reports can group by week, weekday, ...

The ETL is incremental and idempotent: each run loads only predictions that are not yet in
fact_prediction, so running it twice changes nothing, and a crashed run can simply be re-run.
Every run is logged in dw.etl_runs.

    python -m tickettriage.warehouse            # load new predictions
    python -m tickettriage.warehouse --rebuild  # empty the warehouse and load everything again
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping

import psycopg

from tickettriage.config import Settings, get_settings

DW_SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS dw;

CREATE TABLE IF NOT EXISTS dw.dim_date (
    date_key   integer PRIMARY KEY,          -- yyyymmdd, e.g. 20261128
    full_date  date NOT NULL UNIQUE,
    year       smallint NOT NULL,
    quarter    smallint NOT NULL,
    month      smallint NOT NULL,
    day        smallint NOT NULL,
    iso_week   smallint NOT NULL,
    weekday    smallint NOT NULL,            -- 1 = Monday ... 7 = Sunday
    is_weekend boolean NOT NULL
);

CREATE TABLE IF NOT EXISTS dw.dim_intent (
    intent_key  serial PRIMARY KEY,
    intent_name text NOT NULL UNIQUE,
    intent_role text NOT NULL DEFAULT 'unknown'
                CHECK (intent_role IN ('launch', 'future', 'unknown'))
);

CREATE TABLE IF NOT EXISTS dw.dim_model_version (
    model_key     serial PRIMARY KEY,
    version       text NOT NULL UNIQUE,
    embedding_tag text,
    registered_at timestamptz,
    n_classes     integer,
    test_accuracy real,
    test_macro_f1 real
);

CREATE TABLE IF NOT EXISTS dw.dim_batch (
    batch_key  serial PRIMARY KEY,
    batch_id   text NOT NULL UNIQUE,         -- 'live' for untagged traffic
    source     text NOT NULL CHECK (source IN ('live', 'replay')),
    first_seen timestamptz,
    last_seen  timestamptz
);

CREATE TABLE IF NOT EXISTS dw.fact_prediction (
    prediction_id        bigint PRIMARY KEY,  -- degenerate dimension: id in ops.predictions
    date_key             integer NOT NULL REFERENCES dw.dim_date,
    predicted_intent_key integer NOT NULL REFERENCES dw.dim_intent,
    true_intent_key      integer REFERENCES dw.dim_intent,   -- NULL = ground truth unknown
    model_key            integer NOT NULL REFERENCES dw.dim_model_version,
    batch_key            integer NOT NULL REFERENCES dw.dim_batch,
    created_at           timestamptz NOT NULL,
    confidence           real NOT NULL,
    auto_routed          boolean NOT NULL,
    latency_ms           real,
    text_length          integer NOT NULL
);
CREATE INDEX IF NOT EXISTS fact_prediction_date_idx ON dw.fact_prediction (date_key);
CREATE INDEX IF NOT EXISTS fact_prediction_batch_idx ON dw.fact_prediction (batch_key);

CREATE TABLE IF NOT EXISTS dw.etl_runs (
    run_id      serial PRIMARY KEY,
    started_at  timestamptz NOT NULL,
    finished_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    rows_loaded integer NOT NULL
);

-- KPI views: what the dashboard reads. accuracy is NULL until ground truth is known.
CREATE OR REPLACE VIEW dw.v_daily_kpis AS
SELECT d.full_date,
       m.version                                              AS model_version,
       count(*)                                               AS tickets,
       avg(f.auto_routed::int)::real                          AS auto_route_rate,
       avg(f.confidence)::real                                AS mean_confidence,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY f.latency_ms)::real AS p95_latency_ms,
       count(f.true_intent_key)                               AS tickets_with_truth,
       avg((f.predicted_intent_key = f.true_intent_key)::int)::real AS accuracy
FROM dw.fact_prediction f
JOIN dw.dim_date d          USING (date_key)
JOIN dw.dim_model_version m USING (model_key)
GROUP BY d.full_date, m.version;

CREATE OR REPLACE VIEW dw.v_batch_kpis AS
SELECT b.batch_id,
       b.source,
       min(f.created_at)                                      AS started,
       count(*)                                               AS tickets,
       avg(f.auto_routed::int)::real                          AS auto_route_rate,
       avg(f.confidence)::real                                AS mean_confidence,
       avg((f.predicted_intent_key = f.true_intent_key)::int)::real AS accuracy,
       avg((ti.intent_role = 'future')::int)::real            AS share_unseen_intents
FROM dw.fact_prediction f
JOIN dw.dim_batch b       USING (batch_key)
LEFT JOIN dw.dim_intent ti ON ti.intent_key = f.true_intent_key
GROUP BY b.batch_id, b.source;

CREATE OR REPLACE VIEW dw.v_intent_mix AS
SELECT d.full_date,
       i.intent_name                                          AS predicted_intent,
       i.intent_role,
       count(*)                                               AS tickets,
       (count(*)::real / sum(count(*)) OVER (PARTITION BY d.full_date))::real AS share
FROM dw.fact_prediction f
JOIN dw.dim_date d   USING (date_key)
JOIN dw.dim_intent i ON i.intent_key = f.predicted_intent_key
GROUP BY d.full_date, i.intent_name, i.intent_role;
"""

# --- ETL steps. Each reads the temp table `new_preds` (predictions not yet loaded). -----------
_NEW_PREDS = """
CREATE TEMP TABLE new_preds ON COMMIT DROP AS
SELECT p.id, p.created_at, p.text, p.predicted_intent, p.confidence, p.auto_routed,
       p.model_version, p.latency_ms, coalesce(p.batch_id, 'live') AS batch_id,
       (p.created_at AT TIME ZONE 'UTC')::date AS day
FROM ops.predictions p
WHERE NOT EXISTS (SELECT 1 FROM dw.fact_prediction f WHERE f.prediction_id = p.id)
"""

_UPSERT_ROLE = """
INSERT INTO dw.dim_intent (intent_name, intent_role) VALUES (%s, %s)
ON CONFLICT (intent_name) DO UPDATE SET intent_role = EXCLUDED.intent_role
"""

_LOAD_INTENTS = """
INSERT INTO dw.dim_intent (intent_name)
SELECT DISTINCT predicted_intent FROM new_preds
ON CONFLICT (intent_name) DO NOTHING
"""

_LOAD_MODELS = """
INSERT INTO dw.dim_model_version
       (version, embedding_tag, registered_at, n_classes, test_accuracy, test_macro_f1)
SELECT version, embedding_tag, created_at,
       (metrics->>'n_classes')::int,
       (metrics->'test'->>'accuracy')::real,
       (metrics->'test'->>'macro_f1')::real
FROM ops.model_versions
ON CONFLICT (version) DO NOTHING;

-- a version that was never registered still gets a row, so no fact is ever dropped
INSERT INTO dw.dim_model_version (version)
SELECT DISTINCT model_version FROM new_preds
ON CONFLICT (version) DO NOTHING;
"""

_LOAD_DATES = """
INSERT INTO dw.dim_date
SELECT to_char(day, 'YYYYMMDD')::int, day,
       extract(year FROM day), extract(quarter FROM day), extract(month FROM day),
       extract(day FROM day), extract(week FROM day), extract(isodow FROM day),
       extract(isodow FROM day) IN (6, 7)
FROM (SELECT DISTINCT day FROM new_preds) d
ON CONFLICT (date_key) DO NOTHING
"""

_LOAD_BATCHES = """
INSERT INTO dw.dim_batch (batch_id, source, first_seen, last_seen)
SELECT batch_id, CASE WHEN batch_id = 'live' THEN 'live' ELSE 'replay' END,
       min(created_at), max(created_at)
FROM new_preds GROUP BY batch_id
ON CONFLICT (batch_id) DO UPDATE
   SET first_seen = least(dw.dim_batch.first_seen, EXCLUDED.first_seen),
       last_seen  = greatest(dw.dim_batch.last_seen, EXCLUDED.last_seen)
"""

_LOAD_FACTS = """
INSERT INTO dw.fact_prediction
       (prediction_id, date_key, predicted_intent_key, model_key, batch_key, created_at,
        confidence, auto_routed, latency_ms, text_length)
SELECT n.id, to_char(n.day, 'YYYYMMDD')::int, i.intent_key, m.model_key, b.batch_key,
       n.created_at, n.confidence, n.auto_routed, n.latency_ms, length(n.text)
FROM new_preds n
JOIN dw.dim_intent i        ON i.intent_name = n.predicted_intent
JOIN dw.dim_model_version m ON m.version = n.model_version
JOIN dw.dim_batch b         ON b.batch_id = n.batch_id
ON CONFLICT (prediction_id) DO NOTHING
"""


def ensure_warehouse(url: str) -> None:
    """Create the dw tables and views. Safe to run every time."""
    with psycopg.connect(url, autocommit=True, connect_timeout=5) as conn:
        conn.execute(DW_SCHEMA_SQL)


def intent_roles(s: Settings) -> dict[str, str]:
    """intent -> 'launch' | 'future', from the meta.json written by `tickettriage.data`."""
    meta_file = s.data_dir / "processed" / "meta.json"
    if not meta_file.exists():
        return {}
    meta = json.loads(meta_file.read_text())
    roles = {name: "launch" for name in meta.get("launch_intents", [])}
    roles.update({name: "future" for name in meta.get("future_intents", [])})
    return roles


def run_etl(url: str, roles: Mapping[str, str] | None = None, rebuild: bool = False) -> int:
    """Load predictions that are not in the warehouse yet. Returns the number of new facts.

    Everything happens in one transaction: either the whole batch lands or nothing does.
    """
    ensure_warehouse(url)
    with psycopg.connect(url, connect_timeout=5) as conn:
        with conn.transaction():
            started = conn.execute("SELECT now()").fetchone()[0]
            if rebuild:
                conn.execute(
                    "TRUNCATE dw.fact_prediction, dw.dim_date, dw.dim_intent, "
                    "dw.dim_model_version, dw.dim_batch RESTART IDENTITY"
                )
            conn.execute(_NEW_PREDS)
            if roles:
                with conn.cursor() as cur:
                    cur.executemany(_UPSERT_ROLE, list(roles.items()))
            for step in (_LOAD_INTENTS, _LOAD_MODELS, _LOAD_DATES, _LOAD_BATCHES):
                conn.execute(step)
            loaded = conn.execute(_LOAD_FACTS).rowcount
            conn.execute(
                "INSERT INTO dw.etl_runs (started_at, rows_loaded) VALUES (%s, %s)",
                (started, loaded),
            )
    return loaded


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Load new predictions into the warehouse.")
    parser.add_argument("--rebuild", action="store_true", help="empty dw and reload everything")
    args = parser.parse_args(argv)
    s = get_settings()
    loaded = run_etl(s.database_url, intent_roles(s), rebuild=args.rebuild)
    with psycopg.connect(s.database_url, connect_timeout=5) as conn:
        total = conn.execute("SELECT count(*) FROM dw.fact_prediction").fetchone()[0]
    print(f"loaded {loaded} new predictions; dw.fact_prediction now holds {total} rows")


if __name__ == "__main__":
    main()
