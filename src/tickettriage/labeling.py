"""Labelers: given selected tickets, return an intent label for each.

All labelers share one interface, so the retraining job does not care where labels come from:

    labeler.name                       e.g. "simulated(error=0.10)"
    labeler.label(tickets) -> [intent or None]   tickets: list of dicts with prediction_id, text

  simulated  a simulated human annotator (the labeling queue a support team would work
             through). It looks up the TRUE intent of a replayed ticket (ops.replay_truth)
             and, with probability `error_rate`, returns a wrong intent instead, imitating an
             annotator who makes mistakes. Can only label replayed tickets (live ones have no
             truth) -> returns None for those.

Labels from any labeler are WEAK labels: they are used for training, never for evaluation.
Evaluation always uses the dataset's ground truth (frozen test set, future holdout).

Configure with LABELER=simulated and LABEL_ERROR_RATE=0.1 in .env.
"""

from __future__ import annotations

import os
import random
from collections.abc import Sequence

import psycopg


class SimulatedLabeler:
    def __init__(self, url: str, intents: Sequence[str], error_rate: float = 0.1, seed: int = 0):
        if not 0 <= error_rate < 1:
            raise ValueError("error_rate must be in [0, 1)")
        self.url = url
        self.intents = sorted(set(intents))
        self.error_rate = error_rate
        self.rng = random.Random(seed)
        self.name = f"simulated(error={error_rate:.2f})"

    def label(self, tickets: Sequence[dict]) -> list[str | None]:
        ids = [t["prediction_id"] for t in tickets]
        with psycopg.connect(self.url, connect_timeout=5) as conn:
            truth = dict(conn.execute(
                "SELECT prediction_id, true_intent FROM ops.replay_truth "
                "WHERE prediction_id = ANY(%s)", (ids,),
            ).fetchall())
        out = []
        for pid in ids:
            true_intent = truth.get(pid)
            if true_intent is None:
                out.append(None)  # no ground truth (live ticket): cannot simulate a label
            elif self.rng.random() < self.error_rate:
                out.append(self.rng.choice([i for i in self.intents if i != true_intent]))
            else:
                out.append(true_intent)
        return out


def get_labeler(url: str, intents: Sequence[str], seed: int = 0):
    kind = os.getenv("LABELER", "simulated").lower()
    if kind == "simulated":
        return SimulatedLabeler(url, intents, float(os.getenv("LABEL_ERROR_RATE", "0.1")), seed)
    raise ValueError(f"LABELER must be 'simulated', got {kind!r}")
