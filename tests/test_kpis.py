"""KPI queries over the warehouse. Skipped unless TEST_DATABASE_URL is set (drops ops and dw)."""

import os

import numpy as np
import psycopg
import pytest

from tickettriage import db, kpis, warehouse

URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
ROLES = {"get_refund": "launch", "track_order": "launch", "cancel_order": "future"}


@pytest.fixture
def loaded():
    with psycopg.connect(URL, autocommit=True, connect_timeout=5) as conn:
        conn.execute("DROP SCHEMA IF EXISTS dw CASCADE")
        conn.execute("DROP SCHEMA IF EXISTS ops CASCADE")
    db.ensure_schema(URL, 4)
    repo = db.Repository(db.make_pool(URL))
    repo.register_model("baseline-aaaa", "local__fake", {
        "n_classes": 2,
        "test": {"accuracy": 0.97, "macro_f1": 0.96, "auto_route_rate": 0.95,
                 "mean_confidence": 0.93},
    })
    # (batch, true intent, predicted intent, confidence)
    rows = [
        ("run1-b01", "get_refund", "get_refund", 0.9),
        ("run1-b01", "track_order", "track_order", 0.9),
        ("run1-b02", "get_refund", "get_refund", 0.8),
        ("run1-b02", "cancel_order", "track_order", 0.4),
        ("run2-b01", "cancel_order", "get_refund", 0.5),
        (None, None, "get_refund", 0.9),  # live traffic: no truth
    ]
    repo.record_batch("run1-b01", 0.0, 0.0, 2, 1)
    repo.record_batch("run1-b02", 0.5, 0.5, 2, 1)
    truth = []
    for batch, true_intent, predicted, conf in rows:
        pid = repo.log_prediction(
            text=f"t{len(truth)} {predicted}", embedding=np.ones(4, dtype=np.float32),
            intent=predicted, confidence=conf, auto_routed=conf >= 0.7,
            model_version="baseline-aaaa", latency_ms=5.0, batch_id=batch,
        )
        if true_intent:
            truth.append((pid, true_intent, "original"))
    repo.add_truth(truth)
    repo.close()
    warehouse.run_etl(URL, ROLES)
    return URL


def test_batch_kpis_split_run_and_batch_number(loaded):
    df = kpis.batch_kpis(loaded).set_index("batch_id")
    assert df.loc["run1-b02", "run"] == "run1" and df.loc["run1-b02", "batch_no"] == 2
    live = df[df["source"] == "live"].index[0]      # one batch per UTC day: live-YYYY-MM-DD
    assert live.startswith("live-") and df.loc[live, "run"] == live
    assert df.loc["run1-b01", "accuracy"] == pytest.approx(1.0)
    assert df.loc["run1-b02", "accuracy"] == pytest.approx(0.5)
    assert df.loc["run1-b02", "accuracy_known_intents"] == pytest.approx(1.0)
    assert df.loc["run1-b02", "future_share"] == pytest.approx(0.5)
    assert df.loc["run1-b02", "reference_auto_route_rate"] == pytest.approx(0.95)
    assert df.loc[live, "accuracy"] is None or np.isnan(df.loc[live, "accuracy"])


def test_unseen_routing_filters_by_run(loaded):
    everything = kpis.unseen_routing(loaded)
    assert everything["tickets"].sum() == 2
    one_run = kpis.unseen_routing(loaded, "run1")
    assert list(one_run["predicted_intent"]) == ["track_order"]
    assert one_run["true_intent"].tolist() == ["cancel_order"]


def test_model_versions_daily_and_etl_runs(loaded):
    mv = kpis.model_versions(loaded)
    assert mv.loc[0, "predictions_served"] == 6
    assert mv.loc[0, "test_mean_confidence"] == pytest.approx(0.93)
    assert kpis.daily_kpis(loaded)["tickets"].sum() == 6
    assert len(kpis.etl_runs(loaded)) == 1
    assert kpis.warehouse_exists(loaded)
