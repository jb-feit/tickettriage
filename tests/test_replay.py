import os
from dataclasses import replace

import numpy as np
import pandas as pd
import psycopg
import pytest

from tickettriage import db, replay
from tickettriage.data import make_splits, save_splits, split_intents


def frame(intents, per_intent, prefix):
    return pd.DataFrame(
        [
            {"text": f"{prefix} {k} ticket {i}", "intent": k}
            for k in intents
            for i in range(per_intent)
        ]
    )


def test_split_future_holds_out_part_of_every_intent_deterministically():
    future = frame(["a", "b", "c"], 20, "f")
    rep1, hold1 = replay.split_future(future, seed=1)
    rep2, hold2 = replay.split_future(future, seed=1)
    assert hold1.equals(hold2) and rep1.equals(rep2)
    assert set(rep1["text"]).isdisjoint(hold1["text"])
    assert len(rep1) + len(hold1) == len(future)
    assert (hold1["intent"].value_counts() == 6).all()  # 30% of 20, for every intent


def test_plan_batches_follows_schedule_without_reusing_tickets():
    stream = frame(["x", "y"], 100, "s")
    future = frame(["a", "b"], 50, "f")
    schedule = [(0.0, 0.0), (0.2, 0.5), (0.5, 1.0)]
    batches = replay.plan_batches(stream, future, schedule, batch_size=40, seed=3)

    assert [len(b.rows) for b in batches] == [40, 40, 40]
    future_counts = [b.rows["intent"].isin(["a", "b"]).sum() for b in batches]
    assert future_counts == [0, 8, 20]
    originals = pd.concat([b.rows["original_text"] for b in batches])
    assert originals.is_unique                                      # no ticket sent twice
    assert (batches[0].rows["text"] == batches[0].rows["original_text"]).all()  # no drift
    assert (batches[2].rows["text"] != batches[2].rows["original_text"]).any()


def test_plan_batches_refuses_when_tickets_run_out():
    with pytest.raises(ValueError, match="Not enough tickets"):
        replay.plan_batches(frame(["x"], 10, "s"), frame(["a"], 10, "f"), [(0.0, 0.0)], 50, 0)


def test_parse_schedule():
    assert replay.parse_schedule("0:0,0.1:0.3") == [(0.0, 0.0), (0.1, 0.3)]


URL = os.getenv("TEST_DATABASE_URL")


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
def test_run_end_to_end_fills_truth_and_batch_kpis(settings, synthetic_df):
    """Replay with a fake api: perfect on known intents, always wrong on unseen ones."""
    s = replace(settings, database_url=URL)
    launch, future = split_intents(synthetic_df["intent"].unique(), 0.75, s.seed)
    save_splits(make_splits(synthetic_df, launch, s.seed), s, launch, future)

    with psycopg.connect(URL, autocommit=True, connect_timeout=5) as conn:
        conn.execute("DROP SCHEMA IF EXISTS dw CASCADE")
        conn.execute("DROP SCHEMA IF EXISTS ops CASCADE")
    db.ensure_schema(URL, 4)
    api_repo = db.Repository(db.make_pool(URL))
    true_intent_of = {}  # the fake model "knows" the truth only for launch intents

    def fake_sender(text, batch_id):
        intent = true_intent_of[text]
        predicted = intent if intent in launch else launch[0]
        pid = api_repo.log_prediction(
            text=text, embedding=np.ones(4, dtype=np.float32), intent=predicted,
            confidence=0.9 if intent in launch else 0.4, auto_routed=intent in launch,
            model_version="baseline-fake", latency_ms=1.0, batch_id=batch_id,
        )
        return {"prediction_id": pid}

    schedule = [(0.0, 0.0), (0.5, 0.5)]
    processed = s.data_dir / "processed"
    stream = pd.read_parquet(processed / "stream.parquet")
    future_rows = replay.split_future(pd.read_parquet(processed / "future.parquet"), s.seed)[0]
    for b in replay.plan_batches(stream, future_rows, schedule, 20, s.seed):
        true_intent_of.update(dict(zip(b.rows["text"], b.rows["intent"], strict=True)))

    try:
        results = replay.run(s, fake_sender, schedule, batch_size=20, run_name="t")
    finally:
        api_repo.close()

    first, second = results
    assert first["tickets"] == second["tickets"] == 20
    assert first["accuracy"] == pytest.approx(1.0) and first["auto_route_rate"] == 1.0
    assert second["share_unseen_intents"] == pytest.approx(0.5)
    assert second["accuracy"] == pytest.approx(0.5)            # unseen half is always wrong
    assert second["accuracy_known_intents"] == pytest.approx(1.0)
    assert second["future_share"] == pytest.approx(0.5) and second["style_level"] == 0.5
