"""Read-only queries over the warehouse (dw) for the monitoring dashboard.

Each function returns a pandas DataFrame, so the Streamlit page only draws and never holds SQL.
Run the ETL first (`make etl`, or the replay does it); these functions never write.
"""

from __future__ import annotations

import pandas as pd
import psycopg

# replay batch ids look like "<run name>-b03": split them into run + batch number
BATCH_KPIS_SQL = """
SELECT CASE WHEN source = 'replay' THEN regexp_replace(batch_id, '-b[0-9]+$', '')
            ELSE batch_id END                                     AS run,
       CASE WHEN batch_id ~ '-b[0-9]+$'
            THEN substring(batch_id from '-b([0-9]+)$')::int END  AS batch_no,
       *
FROM dw.v_batch_kpis
ORDER BY started
"""

UNSEEN_ROUTING_SQL = """
SELECT ti.intent_name AS true_intent, pi.intent_name AS predicted_intent,
       count(*) AS tickets, avg(f.auto_routed::int)::real AS auto_route_rate
FROM dw.fact_prediction f
JOIN dw.dim_batch b   USING (batch_key)
JOIN dw.dim_intent ti ON ti.intent_key = f.true_intent_key
JOIN dw.dim_intent pi ON pi.intent_key = f.predicted_intent_key
WHERE ti.intent_role = 'future'
  AND (%(run)s::text IS NULL OR b.batch_id LIKE %(run)s::text || '-b%%')
GROUP BY 1, 2
ORDER BY tickets DESC
"""

MODEL_VERSIONS_SQL = """
SELECT m.version, m.registered_at, m.n_classes, m.test_accuracy, m.test_macro_f1,
       m.test_auto_route_rate, m.test_mean_confidence, count(f.prediction_id) AS predictions_served
FROM dw.dim_model_version m
LEFT JOIN dw.fact_prediction f USING (model_key)
GROUP BY m.model_key
ORDER BY m.registered_at NULLS LAST
"""


def _frame(url: str, sql: str, params: dict | None = None) -> pd.DataFrame:
    with psycopg.connect(url, connect_timeout=5) as conn:
        cur = conn.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


def warehouse_exists(url: str) -> bool:
    with psycopg.connect(url, connect_timeout=5) as conn:
        return conn.execute("SELECT to_regclass('dw.v_batch_kpis') IS NOT NULL").fetchone()[0]


def batch_kpis(url: str) -> pd.DataFrame:
    return _frame(url, BATCH_KPIS_SQL)


def daily_kpis(url: str) -> pd.DataFrame:
    return _frame(url, "SELECT * FROM dw.v_daily_kpis ORDER BY full_date, model_version")


def unseen_routing(url: str, run: str | None = None) -> pd.DataFrame:
    """Where tickets of unseen (future) intents ended up, optionally for one replay run."""
    return _frame(url, UNSEEN_ROUTING_SQL, {"run": run})


def model_versions(url: str) -> pd.DataFrame:
    return _frame(url, MODEL_VERSIONS_SQL)


def drift_checks(url: str) -> pd.DataFrame:
    """Latest drift check per batch (empty frame if monitoring never ran)."""
    with psycopg.connect(url, connect_timeout=5) as conn:
        exists = conn.execute("SELECT to_regclass('dw.v_latest_drift_check') IS NOT NULL")
        if not exists.fetchone()[0]:
            return pd.DataFrame()
    return _frame(url, "SELECT * FROM dw.v_latest_drift_check ORDER BY checked_at")


MODEL_EVALS_SQL = """
SELECT e.evaluated_at, e.round_id, e.strategy, e.labels_added, e.labeler, e.label_accuracy,
       cur.version AS current_version, cand.version AS candidate_version,
       e.current_test_macro_f1, e.candidate_test_macro_f1,
       e.current_holdout_accuracy, e.candidate_holdout_accuracy,
       e.worst_intent, e.worst_intent_f1_drop, e.decision, e.reasons
FROM dw.fact_model_eval e
JOIN dw.dim_model_version cand ON cand.model_key = e.candidate_model_key
JOIN dw.dim_model_version cur  ON cur.model_key  = e.current_model_key
ORDER BY e.evaluated_at
"""


def model_evals(url: str) -> pd.DataFrame:
    """Every evaluation-gate decision (empty frame if no retraining round ran yet)."""
    with psycopg.connect(url, connect_timeout=5) as conn:
        if conn.execute("SELECT to_regclass('dw.fact_model_eval')").fetchone()[0] is None:
            return pd.DataFrame()
    return _frame(url, MODEL_EVALS_SQL)


def etl_runs(url: str, limit: int = 10) -> pd.DataFrame:
    return _frame(
        url, "SELECT * FROM dw.etl_runs ORDER BY run_id DESC LIMIT %(n)s", {"n": limit}
    )
