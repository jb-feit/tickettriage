"""Runs against a real Postgres with pgvector. Skipped unless TEST_DATABASE_URL is set.

    TEST_DATABASE_URL=postgresql://postgres:test@localhost/tickettriage_test \\
        pytest tests/test_db_integration.py

CI starts a pgvector container and sets the variable, so these always run there.
"""

import os

import numpy as np
import psycopg
import pytest

from tickettriage import db

URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")

DIM = 4


@pytest.fixture
def repo():
    with psycopg.connect(URL, connect_timeout=5, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS ops CASCADE")
    db.ensure_schema(URL, DIM)
    repository = db.Repository(db.make_pool(URL))
    yield repository
    repository.close()


def test_ensure_schema_is_idempotent_and_detects_a_different_dimension(repo):
    db.ensure_schema(URL, DIM)  # second run changes nothing
    with pytest.raises(db.SchemaMismatch, match="embedding model"):
        db.ensure_schema(URL, DIM + 1)


def test_ping(repo):
    assert repo.ping() is True


def test_log_prediction_stores_row_and_vector(repo):
    vec = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    pid = repo.log_prediction(
        text="where is my refund", embedding=vec, intent="get_refund", confidence=0.93,
        auto_routed=True, model_version="baseline-abc", latency_ms=12.5,
    )
    assert pid == 1 and repo.count("ops.predictions") == 1
    with psycopg.connect(URL, connect_timeout=5) as conn:
        row = conn.execute(
            "SELECT predicted_intent, confidence, auto_routed, embedding::text "
            "FROM ops.predictions WHERE id = %s", (pid,),
        ).fetchone()
    assert row[0] == "get_refund" and row[2] is True
    assert row[1] == pytest.approx(0.93, abs=1e-6)
    assert row[3].startswith("[0.1,0.2")


def test_insert_samples_skips_duplicates(repo):
    v = np.zeros(DIM, dtype=np.float32)
    rows = [
        ("train", "hello", "greeting", "dataset", v),
        ("train", "bye", "farewell", "dataset", v),
    ]
    repo.insert_samples(rows)
    repo.insert_samples(rows)  # again: nothing new
    repo.insert_samples([("val", "hello", "greeting", "dataset", v)])  # same text, other split
    assert repo.count("ops.samples") == 3


def test_register_model_is_idempotent(repo):
    repo.register_model("v1", "tag", {"test": {"accuracy": 0.9}})
    repo.register_model("v1", "tag", None)
    assert repo.count("ops.model_versions") == 1


def test_similarity_search_finds_nearest_vector(repo):
    rows = [
        ("train", "a", "x", "dataset", np.array([1, 0, 0, 0], dtype=np.float32)),
        ("train", "b", "y", "dataset", np.array([0, 1, 0, 0], dtype=np.float32)),
        ("train", "c", "z", "dataset", np.array([0, 0, 1, 0], dtype=np.float32)),
    ]
    repo.insert_samples(rows)
    query = np.array([0.1, 0.9, 0, 0], dtype=np.float32)
    with db.psycopg.connect(URL, connect_timeout=5) as conn:
        from pgvector.psycopg import register_vector

        register_vector(conn)
        top = conn.execute(
            "SELECT text FROM ops.samples ORDER BY embedding <=> %s LIMIT 1", (query,)
        ).fetchone()
    assert top[0] == "b"
