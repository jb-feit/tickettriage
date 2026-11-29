import numpy as np
import pytest
from fastapi.testclient import TestClient

from tickettriage.api.app import create_app
from tickettriage.api.predictor import Prediction


class FakePredictor:
    version = "baseline-test1234"
    embedding_tag = "local__fake"
    n_labels = 3
    threshold = 0.7
    dim = 4

    def __init__(self, confidence: float = 0.9) -> None:
        self.confidence = confidence

    def predict(self, text: str) -> Prediction:
        top = [("get_refund", self.confidence), ("cancel_order", 0.05), ("track_order", 0.02)]
        return Prediction("get_refund", self.confidence, top, np.ones(4, dtype=np.float32))


class FakeRepo:
    def __init__(self, fail_logging: bool = False, healthy: bool = True) -> None:
        self.rows: list[dict] = []
        self.fail_logging, self.healthy = fail_logging, healthy

    def ping(self) -> bool:
        return self.healthy

    def log_prediction(self, **row) -> int:
        if self.fail_logging:
            raise RuntimeError("db down")
        self.rows.append(row)
        return len(self.rows)

    def close(self) -> None:
        pass


def make_client(settings, predictor=None, repo=None, **overrides):
    from dataclasses import replace

    s = replace(settings, **overrides)
    app = create_app(s, predictor or FakePredictor(), repo or FakeRepo())
    return TestClient(app)


def test_health_and_model(settings):
    with make_client(settings) as client:
        assert client.get("/health").json() == {"status": "ok"}
        body = client.get("/model").json()
        assert body["version"] == "baseline-test1234" and body["intents"] == 3


def test_predict_routes_confident_ticket_and_logs_it(settings):
    repo = FakeRepo()
    with make_client(settings, repo=repo) as client:
        r = client.post("/predict", json={"text": "  where is my refund  "})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "get_refund" and body["auto_routed"] is True
    assert body["logged"] is True and body["prediction_id"] == 1
    assert len(body["top"]) == 3
    assert repo.rows[0]["text"] == "where is my refund"  # stripped
    assert repo.rows[0]["model_version"] == "baseline-test1234"
    assert repo.rows[0]["embedding"].shape == (4,)


def test_low_confidence_is_not_auto_routed(settings):
    with make_client(settings, predictor=FakePredictor(confidence=0.4)) as client:
        body = client.post("/predict", json={"text": "hmm"}).json()
    assert body["auto_routed"] is False


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   "}, {}, {"text": "x" * 2001}])
def test_invalid_input_is_rejected(settings, payload):
    with make_client(settings) as client:
        assert client.post("/predict", json=payload).status_code == 422


def test_logging_failure_does_not_break_the_answer(settings):
    with make_client(settings, repo=FakeRepo(fail_logging=True)) as client:
        r = client.post("/predict", json={"text": "refund please"})
    assert r.status_code == 200
    assert r.json()["logged"] is False and r.json()["prediction_id"] is None


def test_ready_reflects_database_health(settings):
    with make_client(settings, repo=FakeRepo(healthy=True)) as client:
        assert client.get("/ready").status_code == 200
    with make_client(settings, repo=FakeRepo(healthy=False)) as client:
        r = client.get("/ready")
        assert r.status_code == 503 and r.json()["ready"] is False


def test_api_key_is_enforced_when_configured(settings):
    with make_client(settings, api_key="s3cret") as client:
        assert client.post("/predict", json={"text": "hi"}).status_code == 401
        bad = client.post("/predict", json={"text": "hi"}, headers={"X-API-Key": "nope"})
        good = client.post("/predict", json={"text": "hi"}, headers={"X-API-Key": "s3cret"})
        assert bad.status_code == 401 and good.status_code == 200
        assert client.get("/health").status_code == 200  # probes need no key


def test_no_prometheus_endpoint(settings):
    # decided: monitoring lives in the warehouse + drift check, not in Prometheus
    with make_client(settings) as client:
        assert client.get("/metrics").status_code == 404


def test_predict_passes_batch_id_and_rejects_bad_ones(settings):
    repo = FakeRepo()
    with make_client(settings, repo=repo) as client:
        assert client.post("/predict", json={"text": "hi"}).status_code == 200
        ok = client.post("/predict", json={"text": "hi", "batch_id": "replay-001"})
        bad = client.post("/predict", json={"text": "hi", "batch_id": "bad id;"})
    assert ok.status_code == 200 and bad.status_code == 422
    assert [r["batch_id"] for r in repo.rows] == [None, "replay-001"]


def test_admin_reload_swaps_model_and_registers_it(settings):
    class NewPredictor(FakePredictor):
        version = "retrain-new12345"

    registered = []

    class Repo(FakeRepo):
        def register_model(self, version, tag, metrics):
            registered.append(version)

    new = NewPredictor()
    new.metrics = None
    app = create_app(settings, FakePredictor(), Repo(), loader=lambda current: new)
    with TestClient(app) as client:
        assert client.get("/model").json()["version"] == "baseline-test1234"
        body = client.post("/admin/reload").json()
        assert body == {"reloaded": True, "previous": "baseline-test1234",
                        "version": "retrain-new12345"}
        assert client.get("/model").json()["version"] == "retrain-new12345"
        assert client.post("/admin/reload").json()["reloaded"] is False   # already current
        assert client.get("/ready").json()["model_version"] == "retrain-new12345"
    assert registered == ["retrain-new12345"]


def test_admin_reload_needs_the_api_key(settings):
    with make_client(settings, api_key="secret") as client:
        assert client.post("/admin/reload").status_code == 401
