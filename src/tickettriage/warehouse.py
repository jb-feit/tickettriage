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

from tickettriage import db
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
-- the model's expected behaviour on the frozen test set: the reference live traffic is
-- compared against (a drop in auto-route rate means little without knowing the normal value)
ALTER TABLE dw.dim_model_version ADD COLUMN IF NOT EXISTS test_auto_route_rate real;
ALTER TABLE dw.dim_model_version ADD COLUMN IF NOT EXISTS test_mean_confidence real;

CREATE TABLE IF NOT EXISTS dw.dim_batch (
    batch_key  serial PRIMARY KEY,
    batch_id   text NOT NULL UNIQUE,         -- 'live' for untagged traffic
    source     text NOT NULL CHECK (source IN ('live', 'replay')),
    first_seen timestamptz,
    last_seen  timestamptz
);
-- how much drift a replay batch was built with (NULL for live traffic)
ALTER TABLE dw.dim_batch ADD COLUMN IF NOT EXISTS future_share real;
ALTER TABLE dw.dim_batch ADD COLUMN IF NOT EXISTS style_level real;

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
-- Views hold no data, so they are dropped and recreated (lets their columns change).
DROP VIEW IF EXISTS dw.v_daily_kpis, dw.v_batch_kpis, dw.v_intent_mix;

CREATE VIEW dw.v_daily_kpis AS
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

CREATE VIEW dw.v_batch_kpis AS
SELECT b.batch_id,
       b.source,
       min(f.created_at)                                      AS started,
       count(*)                                               AS tickets,
       b.future_share,                                        -- planned drift
       b.style_level,
       avg((ti.intent_role = 'future')::int)::real            AS share_unseen_intents,
       count(f.true_intent_key)                               AS tickets_with_truth,
       avg((f.predicted_intent_key = f.true_intent_key)::int)::real AS accuracy,
       -- accuracy on intents the model knows: isolates the effect of wording drift,
       -- because unseen-intent tickets are always wrong
       avg((f.predicted_intent_key = f.true_intent_key)::int)
           FILTER (WHERE ti.intent_role = 'launch')::real     AS accuracy_known_intents,
       avg(f.confidence)::real                                AS mean_confidence,
       avg(f.auto_routed::int)::real                          AS auto_route_rate,
       -- among auto-routed tickets, how many were right (the cost of a wrong auto-route)
       avg((f.predicted_intent_key = f.true_intent_key)::int)
           FILTER (WHERE f.auto_routed)::real                 AS accuracy_when_auto_routed,
       min(m.version)                                         AS model_version,
       min(m.test_auto_route_rate)                            AS reference_auto_route_rate,
       min(m.test_mean_confidence)                            AS reference_mean_confidence
FROM dw.fact_prediction f
JOIN dw.dim_batch b          USING (batch_key)
JOIN dw.dim_model_version m  USING (model_key)
LEFT JOIN dw.dim_intent ti ON ti.intent_key = f.true_intent_key
GROUP BY b.batch_id, b.source, b.future_share, b.style_level;

CREATE VIEW dw.v_intent_mix AS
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
       p.model_version, p.latency_ms,
       -- live traffic is cut into one batch per UTC day, so a drift check looks at recent
       -- traffic instead of everything since day one
       coalesce(p.batch_id, 'live-' || to_char(p.created_at AT TIME ZONE 'UTC', 'YYYY-MM-DD'))
           AS batch_id,
       CASE WHEN p.batch_id IS NULL THEN 'live' ELSE 'replay' END AS source,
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
       (version, embedding_tag, registered_at, n_classes, test_accuracy, test_macro_f1,
        test_auto_route_rate, test_mean_confidence)
SELECT version, embedding_tag, created_at,
       (metrics->>'n_classes')::int,
       (metrics->'test'->>'accuracy')::real,
       (metrics->'test'->>'macro_f1')::real,
       (metrics->'test'->>'auto_route_rate')::real,
       (metrics->'test'->>'mean_confidence')::real
FROM ops.model_versions
ON CONFLICT (version) DO UPDATE SET            -- fills rows created before these columns existed
    embedding_tag        = coalesce(dw.dim_model_version.embedding_tag, EXCLUDED.embedding_tag),
    registered_at        = coalesce(dw.dim_model_version.registered_at, EXCLUDED.registered_at),
    n_classes            = coalesce(dw.dim_model_version.n_classes, EXCLUDED.n_classes),
    test_accuracy        = coalesce(dw.dim_model_version.test_accuracy, EXCLUDED.test_accuracy),
    test_macro_f1        = coalesce(dw.dim_model_version.test_macro_f1, EXCLUDED.test_macro_f1),
    test_auto_route_rate = EXCLUDED.test_auto_route_rate,
    test_mean_confidence = EXCLUDED.test_mean_confidence;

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
SELECT batch_id, min(source), min(created_at), max(created_at)
FROM new_preds GROUP BY batch_id
ON CONFLICT (batch_id) DO UPDATE
   SET first_seen = least(dw.dim_batch.first_seen, EXCLUDED.first_seen),
       last_seen  = greatest(dw.dim_batch.last_seen, EXCLUDED.last_seen);

-- drift settings of replayed batches (written by the replay job)
UPDATE dw.dim_batch b
   SET future_share = r.future_share, style_level = r.style_level
  FROM ops.replay_batches r
 WHERE r.batch_id = b.batch_id AND b.future_share IS NULL;
"""

# Ground truth may arrive after a fact was loaded, so this looks at every fact still missing it,
# not only the new ones.
_LOAD_TRUTH = """
INSERT INTO dw.dim_intent (intent_name)
SELECT DISTINCT true_intent FROM ops.replay_truth
ON CONFLICT (intent_name) DO NOTHING;

UPDATE dw.fact_prediction f
   SET true_intent_key = i.intent_key
  FROM ops.replay_truth t
  JOIN dw.dim_intent i ON i.intent_name = t.true_intent
 WHERE t.prediction_id = f.prediction_id AND f.true_intent_key IS NULL;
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
        conn.execute(db.REPLAY_SQL)  # the ETL reads ops.replay_*, even before any replay ran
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
            conn.execute(_LOAD_TRUTH)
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
    # wait for the database first: in Kubernetes a new pod may be refused for a few
    # seconds (dependencies start in any order; the network policy lands just after start)
    db.wait_for_db(s.database_url)
    loaded = run_etl(s.database_url, intent_roles(s), rebuild=args.rebuild)
    with psycopg.connect(s.database_url, connect_timeout=5) as conn:
        total = conn.execute("SELECT count(*) FROM dw.fact_prediction").fetchone()[0]
    print(f"loaded {loaded} new predictions; dw.fact_prediction now holds {total} rows")


if __name__ == "__main__":
    main()
