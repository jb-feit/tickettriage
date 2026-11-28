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
        metrics = client.get("/metrics").text
    assert r.status_code == 200
    assert r.json()["logged"] is False and r.json()["prediction_id"] is None
    assert "tickettriage_log_failures_total 1.0" in metrics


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


def test_metrics_endpoint_counts_predictions(settings):
    with make_client(settings) as client:
        client.post("/predict", json={"text": "hello"})
        text = client.get("/metrics").text
    assert 'tickettriage_predictions_total{auto_routed="true",intent="get_refund"} 1.0' in text
    assert 'tickettriage_model_info{version="baseline-test1234"} 1.0' in text
    assert "tickettriage_predict_latency_seconds_count 1.0" in text


def test_predict_passes_batch_id_and_rejects_bad_ones(settings):
    repo = FakeRepo()
    with make_client(settings, repo=repo) as client:
        assert client.post("/predict", json={"text": "hi"}).status_code == 200
        ok = client.post("/predict", json={"text": "hi", "batch_id": "replay-001"})
        bad = client.post("/predict", json={"text": "hi", "batch_id": "bad id;"})
    assert ok.status_code == 200 and bad.status_code == 422
    assert [r["batch_id"] for r in repo.rows] == [None, "replay-001"]
