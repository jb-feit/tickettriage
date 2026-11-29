import os

import numpy as np
import psycopg
import pytest
from sklearn.linear_model import LogisticRegression

from tickettriage import db, monitoring, warehouse
from tickettriage.monitoring import Thresholds, decide, psi

# --- pure functions ----------------------------------------------------------------------------


def test_psi_is_zero_for_identical_and_grows_with_shift():
    ref = {"a": 0.5, "b": 0.5}
    assert psi(ref, ref) == pytest.approx(0.0)
    small = psi(ref, {"a": 0.55, "b": 0.45})
    big = psi(ref, {"a": 0.9, "b": 0.1})
    assert 0 < small < 0.1 < big


def test_psi_handles_buckets_missing_on_one_side():
    assert psi({"a": 1.0}, {"a": 0.5, "new": 0.5}) > 0.2  # an unseen bucket is a big shift


def test_confidence_shares_sum_to_one_and_include_exact_one():
    shares = monitoring.confidence_shares(np.array([0.2, 0.75, 0.99, 1.0]))
    assert sum(shares.values()) == pytest.approx(1.0)
    assert shares["0.98-1.00"] == pytest.approx(0.5)


def test_decide_statuses():
    t = Thresholds()
    assert decide(10, 0.9, 0.95, 0.0, 0.0, t)[0] == "insufficient_data"
    assert decide(300, 0.9, 0.95, None, None, t)[0] == "no_reference"
    assert decide(300, 0.94, 0.95, 0.02, 0.03, t)[0] == "ok"
    status, reasons = decide(300, 0.94, 0.95, 0.15, 0.03, t)
    assert status == "warning" and "confidence PSI" in reasons[0]
    status, reasons = decide(300, 0.80, 0.95, 0.05, 0.03, t)  # 15 pp drop: business feels it
    assert status == "retrain" and "auto-route" in reasons[0]


def test_confidence_psi_alone_only_warns():
    # A: PSI far above 0.2, but the model still auto-routes as usual -> just a warning
    status, reasons = decide(300, 0.95, 0.96, 0.9, 0.03, Thresholds())
    assert status == "warning" and "auto-routing still normal" in reasons[0]
    # same PSI with auto-routing already 7 pp down -> retrain
    status, reasons = decide(300, 0.89, 0.96, 0.9, 0.03, Thresholds())
    assert status == "retrain" and any("auto-routing falling" in r for r in reasons)


def test_psi_is_ignored_on_small_batches():
    # B: 75 tickets, PSI 0.37 (noise-sized batch), auto-routing normal -> ok, PSI noted only
    status, reasons = decide(75, 0.97, 0.99, 0.37, 0.43, Thresholds())
    assert status == "ok" and "PSI not judged" in reasons[-1]
    # a big auto-route drop still counts on a small batch
    assert decide(75, 0.69, 0.99, 2.0, 2.3, Thresholds())[0] == "retrain"


def test_intent_mix_alone_never_triggers_retraining():
    status, reasons = decide(300, 0.95, 0.95, 0.02, 2.5, Thresholds())  # huge mix shift only
    assert status == "warning" and "composition only" in reasons[0]


# --- against Postgres --------------------------------------------------------------------------
URL = os.getenv("TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
ROLES = {"a": "launch", "b": "launch", "z": "future"}


@needs_db
def test_reference_and_check_flag_the_drifted_batch():
    rng = np.random.default_rng(0)
    centers = {"a": np.array([3, 0, 0, 0.0]), "b": np.array([0, 3, 0, 0.0])}

    def vectors(intent, n, spread=0.5):
        return [centers[intent] + rng.normal(0, spread, 4) for _ in range(n)]

    with psycopg.connect(URL, autocommit=True, connect_timeout=5) as conn:
        conn.execute("DROP SCHEMA IF EXISTS dw CASCADE")
        conn.execute("DROP SCHEMA IF EXISTS ops CASCADE")
    db.ensure_schema(URL, 4)
    repo = db.Repository(db.make_pool(URL))
    test_rows = [("test", f"t{i}{k}", k, "dataset", v.astype(np.float32))
                 for k in ("a", "b") for i, v in enumerate(vectors(k, 100))]
    repo.insert_samples(test_rows)
    X = np.vstack([r[4] for r in test_rows])
    clf = LogisticRegression().fit(X, [r[2] for r in test_rows])
    repo.register_model("m1", "fake", {"test": {"auto_route_rate": 0.98}})

    def serve(batch, vecs):
        for v in vecs:
            p = clf.predict_proba(v.reshape(1, -1))[0]
            repo.log_prediction(text=f"{batch}{rng.random()}", embedding=v.astype(np.float32),
                                intent=str(clf.classes_[p.argmax()]), confidence=float(p.max()),
                                auto_routed=bool(p.max() >= 0.7), model_version="m1",
                                latency_ms=1.0, batch_id=batch)

    serve("clean", vectors("a", 60) + vectors("b", 60))
    # drift: tickets between the two clusters, the model is unsure about them
    serve("drifted", [rng.normal(1.5, 0.3, 4) * np.array([1, 1, 0, 0]) for _ in range(120)])
    serve("tiny", vectors("a", 5))
    repo.close()

    warehouse.run_etl(URL, ROLES)
    assert monitoring.build_reference(URL, "m1", clf) == 200
    results = {r["batch_id"]: r for r in monitoring.check_batches(URL)}

    assert results["clean"]["status"] == "ok"
    assert results["drifted"]["status"] == "retrain"
    assert results["drifted"]["confidence_psi"] > 0.2 > results["clean"]["confidence_psi"]
    assert results["tiny"]["status"] == "insufficient_data"
    assert monitoring.check_batches(URL) == []                 # nothing new: nothing checked
    assert len(monitoring.check_batches(URL, all_batches=True)) == 3
    # --only-if-triggered reads the NEWEST batch's status, even though every batch was checked
    # at the same moment (the bug found in the first real run)
    from tickettriage.retrain import latest_status

    assert latest_status(URL, None) == "insufficient_data"       # 'tiny' was served last
    assert latest_status(URL, "drifted") == "retrain"
    with psycopg.connect(URL, connect_timeout=5) as conn:
        assert conn.execute("SELECT count(*) FROM dw.fact_drift_check").fetchone()[0] == 6
        assert conn.execute("SELECT count(*) FROM dw.v_latest_drift_check").fetchone()[0] == 3
