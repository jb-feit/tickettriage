"""Warehouse ETL against a real Postgres. Skipped unless TEST_DATABASE_URL is set.

These tests DROP the ops and dw schemas: point TEST_DATABASE_URL at a throwaway database.
"""

import os

import numpy as np
import psycopg
import pytest

from tickettriage import db, warehouse

URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")

ROLES = {"get_refund": "launch", "track_order": "launch", "cancel_order": "future"}


@pytest.fixture
def repo():
    with psycopg.connect(URL, autocommit=True, connect_timeout=5) as conn:
        conn.execute("DROP SCHEMA IF EXISTS dw CASCADE")
        conn.execute("DROP SCHEMA IF EXISTS ops CASCADE")
    db.ensure_schema(URL, 4)
    repository = db.Repository(db.make_pool(URL))
    repository.register_model(
        "baseline-aaaa",
        "local__fake",
        {"n_classes": 2, "test": {"accuracy": 0.97, "macro_f1": 0.96}},
    )
    yield repository
    repository.close()


def log(repo, intent="get_refund", confidence=0.9, batch_id=None, model="baseline-aaaa"):
    return repo.log_prediction(
        text=f"ticket about {intent}", embedding=np.ones(4, dtype=np.float32), intent=intent,
        confidence=confidence, auto_routed=confidence >= 0.7, model_version=model,
        latency_ms=10.0, batch_id=batch_id,
    )


def scalar(sql):
    with psycopg.connect(URL, connect_timeout=5) as conn:
        return conn.execute(sql).fetchone()[0]


def test_etl_loads_facts_and_dimensions(repo):
    log(repo, "get_refund", 0.9)
    log(repo, "track_order", 0.5)
    log(repo, "get_refund", 0.8, batch_id="replay-001")

    assert warehouse.run_etl(URL, ROLES) == 3
    assert scalar("SELECT count(*) FROM dw.fact_prediction") == 3
    assert scalar("SELECT count(*) FROM dw.dim_batch") == 2
    assert scalar("SELECT source FROM dw.dim_batch WHERE batch_id = 'replay-001'") == "replay"
    assert scalar("SELECT intent_role FROM dw.dim_intent WHERE intent_name = 'cancel_order'") \
        == "future"
    assert scalar("SELECT test_accuracy FROM dw.dim_model_version") == pytest.approx(0.97)
    assert scalar("SELECT count(*) FROM dw.dim_date") == 1


def test_etl_is_incremental_and_idempotent(repo):
    log(repo)
    assert warehouse.run_etl(URL, ROLES) == 1
    assert warehouse.run_etl(URL, ROLES) == 0          # nothing new: nothing loaded
    log(repo)
    log(repo)
    assert warehouse.run_etl(URL, ROLES) == 2          # only the new rows
    assert scalar("SELECT count(*) FROM dw.fact_prediction") == 3
    assert scalar("SELECT count(*) FROM dw.etl_runs") == 3
    assert warehouse.run_etl(URL, ROLES, rebuild=True) == 3
    assert scalar("SELECT count(*) FROM dw.fact_prediction") == 3


def test_unregistered_model_version_is_not_dropped(repo):
    log(repo, model="baseline-never-registered")
    assert warehouse.run_etl(URL) == 1
    assert scalar(
        "SELECT count(*) FROM dw.dim_model_version WHERE version = 'baseline-never-registered'"
    ) == 1


def test_kpi_views(repo):
    log(repo, "get_refund", 0.9)
    log(repo, "get_refund", 0.9)
    log(repo, "track_order", 0.4)
    log(repo, "track_order", 0.4)
    warehouse.run_etl(URL, ROLES)
    with psycopg.connect(URL, connect_timeout=5) as conn:
        tickets, rate, acc = conn.execute(
            "SELECT tickets, auto_route_rate, accuracy FROM dw.v_daily_kpis"
        ).fetchone()
        shares = conn.execute("SELECT sum(share) FROM dw.v_intent_mix").fetchone()[0]
    assert tickets == 4 and rate == pytest.approx(0.5)
    assert acc is None                                 # no ground truth yet
    assert shares == pytest.approx(1.0)
