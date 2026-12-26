import os
from dataclasses import replace

import numpy as np
import pandas as pd
import psycopg
import pytest
from conftest import FakeEmbedder

from tickettriage import db, load_vectors, model_store, monitoring, replay, retrain, warehouse
from tickettriage.data import make_splits, save_splits, split_intents
from tickettriage.embeddings import embed_all
from tickettriage.train import train_baseline


def metrics(test_f1, per_intent, holdout):
    return {"test": {"macro_f1": test_f1, "per_intent_f1": per_intent},
            "future_holdout": None if holdout is None else {"accuracy": holdout}}


def test_gate_promotes_a_better_candidate():
    cur = metrics(0.98, {"a": 0.98, "b": 0.98}, 0.0)
    cand = metrics(0.975, {"a": 0.97, "b": 0.98}, 0.80)
    ok, detail = retrain.gate(cand, cur)
    assert ok and "holdout accuracy 0.000 -> 0.800" in detail["reasons"]


def test_gate_rejects_when_known_intents_get_worse():
    cur = metrics(0.98, {"a": 0.98, "b": 0.98}, 0.0)
    ok, detail = retrain.gate(metrics(0.90, {"a": 0.98, "b": 0.82}, 0.9), cur)
    assert not ok
    assert "macro-F1" in detail["reasons"] and detail["worst_intent"] == "b"


def test_gate_rejects_without_holdout_gain():
    cur = metrics(0.98, {"a": 0.98}, 0.50)
    ok, detail = retrain.gate(metrics(0.98, {"a": 0.98}, 0.505), cur)
    assert not ok and "not better" in detail["reasons"]


URL = os.getenv("TEST_DATABASE_URL")


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
def test_round_learns_unseen_intents_and_promotes(settings, synthetic_df, monkeypatch):
    """Baseline never saw the future intents; one round of labels should fix that."""
    monkeypatch.setenv("LABELER", "simulated")
    monkeypatch.setenv("LABEL_ERROR_RATE", "0.1")
    s = replace(settings, database_url=URL)
    launch, future = split_intents(synthetic_df["intent"].unique(), 0.75, s.seed)
    save_splits(make_splits(synthetic_df, launch, s.seed), s, launch, future)
    embedder = FakeEmbedder()
    embed_all(s, embedder)
    train_baseline(s)

    with psycopg.connect(URL, autocommit=True, connect_timeout=5) as conn:
        conn.execute("DROP SCHEMA IF EXISTS dw CASCADE")
        conn.execute("DROP SCHEMA IF EXISTS ops CASCADE")
    load_vectors.load(s)

    # simulated traffic: replayable future tickets, served by the baseline
    baseline = model_store.resolve(s)
    clf = model_store.load_bundle(baseline)["model"]
    replayable, _ = replay.split_future(
        pd.read_parquet(s.data_dir / "processed" / "future.parquet"), s.seed)
    repo = db.Repository(db.make_pool(URL))
    repo.register_model(baseline.version, baseline.embedding_tag, baseline.metrics)
    truth = []
    for text, intent in zip(replayable["text"], replayable["intent"], strict=True):
        vec = embedder.embed([text])[0]
        p = clf.predict_proba(vec.reshape(1, -1))[0]
        pid = repo.log_prediction(
            text=text, embedding=vec, intent=str(clf.classes_[p.argmax()]),
            confidence=float(p.max()), auto_routed=bool(p.max() >= 0.7),
            model_version=baseline.version, latency_ms=1.0, batch_id="r1-b01")
        truth.append((pid, intent, text))
    repo.add_truth(truth)
    repo.close()

    result = retrain.run_round(s, "low_confidence", budget=80, run="r1", api_url=None)

    assert result["labels_added"] == 80
    assert 0.75 <= result["label_accuracy"] <= 1.0              # ~10% simulated label errors
    assert result["decision"] == "promoted", result["reasons"]
    assert result["candidate_metrics"]["future_holdout"]["accuracy"] > 0.5
    assert result["current_metrics"]["future_holdout"]["accuracy"] == 0.0
    assert model_store.resolve(s).version == result["candidate"]    # now serving

    with psycopg.connect(URL, connect_timeout=5) as conn:
        assert conn.execute("SELECT count(*) FROM ops.samples WHERE split = 'labeled'"
                            ).fetchone()[0] == 80
        assert conn.execute("SELECT decision FROM dw.fact_model_eval").fetchone()[0] \
            == "promoted"
    # a second round selects only tickets not labeled yet
    again = retrain.run_round(s, "low_confidence", budget=80, run="r1", api_url=None)
    assert again["labels_added"] == 80
    with psycopg.connect(URL, connect_timeout=5) as conn:
        assert conn.execute("SELECT count(DISTINCT prediction_id) FROM ops.labels"
                            ).fetchone()[0] == 160
    assert np.isfinite(again["candidate_metrics"]["test"]["macro_f1"])

    # guards for unattended runs (scheduler / CronJob)
    warehouse.run_etl(URL, warehouse.intent_roles(s))
    monitoring.build_reference(URL, baseline.version, clf)
    checks = {c["batch_id"]: c for c in monitoring.check_batches(URL)}
    assert checks["r1-b01"]["status"] == "retrain"        # baseline did badly on unseen intents

    go, reason, _ = retrain.should_retrain(s, "r1", 300, retrain.LoopGuard(cooldown_minutes=60))
    assert not go and "cooldown" in reason                 # a round just ran
    go, reason, _ = retrain.should_retrain(
        s, "r1", 300, retrain.LoopGuard(cooldown_minutes=0, labels_per_day=100))
    assert not go and "budget" in reason                   # 160 labels bought today
    go, reason, _ = retrain.should_retrain(
        s, "r1", 300, retrain.LoopGuard(cooldown_minutes=0, labels_per_day=10_000))
    assert not go and "waiting for fresh traffic" in reason  # r1 was served by the old model
