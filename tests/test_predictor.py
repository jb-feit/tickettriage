from dataclasses import replace

import joblib
import pytest
from conftest import FakeEmbedder
from sklearn.linear_model import LogisticRegression

from tickettriage import model_store
from tickettriage.api import predictor as predictor_module
from tickettriage.api.predictor import Predictor, TagMismatch, build_predictor
from tickettriage.config import embedding_tag


def trained_bundle(tag):
    emb = FakeEmbedder()
    texts = [f"intent_{k} example number {i}" for k in range(3) for i in range(40)]
    labels = [f"intent_{k}" for k in range(3) for _ in range(40)]
    clf = LogisticRegression(max_iter=500).fit(emb.embed(texts), labels)
    return {"model": clf, "labels": list(clf.classes_), "embedding_tag": tag}


def test_predictor_returns_intent_confidence_and_top3():
    p = Predictor(FakeEmbedder(), trained_bundle("t"), "v1", 0.7)
    pred = p.predict("intent_1 example number 999")
    assert pred.intent == "intent_1"
    assert 0.0 <= pred.confidence <= 1.0
    assert [name for name, _ in pred.top][0] == "intent_1" and len(pred.top) == 3
    assert pred.embedding.shape == (p.dim,)


def test_build_predictor_refuses_embedding_mismatch(settings, monkeypatch):
    path = model_store.local_model_path(settings)
    path.parent.mkdir(parents=True)
    joblib.dump(trained_bundle("some-other-embedding-tag"), path)
    monkeypatch.setattr(predictor_module, "get_embedder", lambda s: FakeEmbedder())
    with pytest.raises(TagMismatch, match="some-other-embedding-tag"):
        build_predictor(settings)


def test_build_predictor_happy_path(settings, monkeypatch):
    path = model_store.local_model_path(settings)
    path.parent.mkdir(parents=True)
    joblib.dump(trained_bundle(embedding_tag(settings)), path)
    monkeypatch.setattr(predictor_module, "get_embedder", lambda s: FakeEmbedder())
    p = build_predictor(replace(settings, auto_route_threshold=0.55))
    assert p.threshold == 0.55 and p.version.startswith("baseline-") and p.n_labels == 3
