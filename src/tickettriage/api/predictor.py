"""Embeds a ticket and predicts its intent. No web or database code in here."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tickettriage import model_store
from tickettriage.config import Settings, embedding_tag
from tickettriage.embeddings import get_embedder


@dataclass(frozen=True)
class Prediction:
    intent: str
    confidence: float
    top: list[tuple[str, float]]
    embedding: np.ndarray


class TagMismatch(RuntimeError):
    pass


class Predictor:
    def __init__(self, embedder, bundle: dict, version: str, threshold: float, metrics=None):
        self.embedder = embedder
        self.classifier = bundle["model"]
        self.embedding_tag = bundle["embedding_tag"]
        self.version = version
        self.threshold = threshold
        self.metrics = metrics
        self.dim = int(embedder.dim)

    @property
    def n_labels(self) -> int:
        return len(self.classifier.classes_)

    def predict(self, text: str) -> Prediction:
        vec = np.asarray(self.embedder.embed([text])[0], dtype=np.float32)
        proba = self.classifier.predict_proba(vec.reshape(1, -1))[0]
        order = np.argsort(-proba)[:3]
        top = [(str(self.classifier.classes_[i]), float(proba[i])) for i in order]
        return Prediction(intent=top[0][0], confidence=top[0][1], top=top, embedding=vec)


def build_predictor(s: Settings, embedder=None) -> Predictor:
    """Load the current model and the embedder, and check they belong together.

    Vectors from different embedding models must never be mixed, so a model trained on one
    embedding tag refuses to run with another.
    """
    ref = model_store.resolve(s)
    bundle = model_store.load_bundle(ref)
    if bundle["embedding_tag"] != embedding_tag(s):
        raise TagMismatch(
            f"The model was trained with embeddings '{bundle['embedding_tag']}' but this service "
            f"is configured for '{embedding_tag(s)}'. Check EMBEDDING_BACKEND."
        )
    embedder = embedder or get_embedder(s)  # reuse on reload: only the classifier changes
    return Predictor(embedder, bundle, ref.version, s.auto_route_threshold, ref.metrics)
