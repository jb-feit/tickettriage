"""Which tickets are worth labeling? Selection strategies over ops.predictions, using pgvector.

Labels cost money (an LLM call each), so a retraining round buys a fixed BUDGET of labels and
the strategy decides which tickets get them:

  random          baseline: every unlabeled ticket equally likely
  low_confidence  the model was unsure (uncertainty sampling)
  novelty         the ticket is far from everything the model was trained on: cosine distance
                  to its nearest training sample, answered by pgvector with an HNSW index.
                  New intents and new wording land here first.

Comparing the strategies at the same budget is one of the experiments for the report.
Only tickets that are not labeled yet are considered.
"""

from __future__ import annotations

from collections.abc import Sequence

import psycopg
from pgvector.psycopg import register_vector

from tickettriage.db import as_array

STRATEGIES = ("random", "low_confidence", "novelty")

# Approximate nearest-neighbour index on the training-data store. Without it, the novelty
# query compares every candidate with every training row (exact, but slow as data grows).
INDEX_SQL = """
CREATE INDEX IF NOT EXISTS samples_embedding_hnsw
    ON ops.samples USING hnsw (embedding vector_cosine_ops)
"""

_CANDIDATES = """
SELECT p.id, p.text, p.embedding, p.confidence, p.predicted_intent, p.batch_id
FROM ops.predictions p
WHERE NOT EXISTS (SELECT 1 FROM ops.labels l WHERE l.prediction_id = p.id)
  AND (%(prefix)s::text IS NULL OR p.batch_id LIKE %(prefix)s::text || '%%')
  AND (NOT %(need_truth)s OR EXISTS (SELECT 1 FROM ops.replay_truth t
                                    WHERE t.prediction_id = p.id))
"""

_ORDER = {
    "random": "ORDER BY md5(p.id::text || %(seed)s::text)",
    "low_confidence": "ORDER BY p.confidence ASC, p.id",
    # distance to the nearest sample the current training set contains
    "novelty": """ORDER BY (SELECT s.embedding <=> p.embedding FROM ops.samples s
                            WHERE s.split IN ('train', 'labeled')
                            ORDER BY s.embedding <=> p.embedding LIMIT 1) DESC, p.id""",
}


def ensure_index(url: str) -> None:
    with psycopg.connect(url, autocommit=True, connect_timeout=5) as conn:
        conn.execute(INDEX_SQL)


def select(
    url: str,
    strategy: str,
    budget: int,
    batch_prefix: str | None = None,
    need_truth: bool = False,
    seed: int = 0,
) -> list[dict]:
    """Up to `budget` unlabeled predictions, best first according to `strategy`.

    batch_prefix: only tickets whose batch_id starts with it (e.g. one replay run).
    need_truth:   only replayed tickets (the simulated labeler needs their ground truth).
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
    if strategy == "novelty":
        ensure_index(url)
    sql = f"{_CANDIDATES} {_ORDER[strategy]} LIMIT %(budget)s"
    params = {"prefix": batch_prefix, "need_truth": need_truth, "seed": seed, "budget": budget}
    with psycopg.connect(url, connect_timeout=5) as conn:
        register_vector(conn)
        rows = conn.execute(sql, params).fetchall()
    return [
        {"prediction_id": r[0], "text": r[1], "embedding": as_array(r[2]), "confidence": r[3],
         "predicted_intent": r[4], "batch_id": r[5]}
        for r in rows
    ]


def summary(selected: Sequence[dict]) -> dict:
    if not selected:
        return {"n": 0}
    conf = [t["confidence"] for t in selected]
    return {"n": len(selected), "mean_confidence": sum(conf) / len(conf)}
