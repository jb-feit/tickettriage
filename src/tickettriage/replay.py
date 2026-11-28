"""Replay held-out tickets through the api as simulated traffic, with drift that grows per batch.

Where the tickets come from
  stream  launch-intent tickets never used for training (set aside by `tickettriage.data`)
  future  tickets from intents the model has never seen. 30% of every future intent is kept
          OUT of the replay forever (`split_future`): week 4 needs untouched unseen-intent
          tickets to test a retrained model honestly.

Drift per batch (DEFAULT_SCHEDULE): a growing share of future-intent tickets (concept drift:
new kinds of requests) and a growing style level (data drift: same requests, different wording,
see drift.py). The first batch has no drift and is the reference.

Each ticket is sent to POST /predict over HTTP with a batch_id, exactly like a client would.
The true intent is stored in ops.replay_truth, then the warehouse ETL runs and the batch's
KPIs are printed. The drift is SIMULATED; the report must say so.

    python -m tickettriage.replay                       # 6 batches x 300 tickets
    python -m tickettriage.replay --batches 3 --batch-size 100
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd
import psycopg

from tickettriage import db, monitoring, warehouse
from tickettriage.config import Settings, get_settings
from tickettriage.drift import perturb

# (share of unseen-intent tickets, style level) per batch
DEFAULT_SCHEDULE: list[tuple[float, float]] = [
    (0.00, 0.0),
    (0.05, 0.2),
    (0.10, 0.3),
    (0.20, 0.5),
    (0.30, 0.7),
    (0.40, 0.9),
]
FUTURE_HOLDOUT_FRAC = 0.3

Sender = Callable[[str, str], dict]  # (text, batch_id) -> /predict response


@dataclass
class Batch:
    index: int
    future_share: float
    style_level: float
    rows: pd.DataFrame  # columns: text (as sent), intent (truth), original_text


def split_future(
    future: pd.DataFrame, seed: int, holdout_frac: float = FUTURE_HOLDOUT_FRAC
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(replayable, holdout): holdout_frac of EVERY future intent is never replayed.

    Deterministic for a given seed, so week 4 recomputes exactly the same holdout.
    """
    holdout = future.groupby("intent", group_keys=False).sample(
        frac=holdout_frac, random_state=seed
    )
    replayable = future.drop(index=holdout.index)
    return replayable.reset_index(drop=True), holdout.reset_index(drop=True)


def plan_batches(
    stream: pd.DataFrame,
    future: pd.DataFrame,
    schedule: Sequence[tuple[float, float]],
    batch_size: int,
    seed: int,
) -> list[Batch]:
    """Build every batch up front. No ticket is used twice within a run."""
    stream_pool = stream.sample(frac=1, random_state=seed).reset_index(drop=True)
    future_pool = future.sample(frac=1, random_state=seed).reset_index(drop=True)
    n_future_total = sum(round(batch_size * share) for share, _ in schedule)
    n_stream_total = len(schedule) * batch_size - n_future_total
    if n_stream_total > len(stream_pool) or n_future_total > len(future_pool):
        raise ValueError(
            f"Not enough tickets: need {n_stream_total} stream + {n_future_total} future, "
            f"have {len(stream_pool)} + {len(future_pool)} unused. Use fewer or smaller "
            "batches (--batch-size 150)."
        )

    batches, s_pos, f_pos = [], 0, 0
    for i, (share, style) in enumerate(schedule, start=1):
        n_future = round(batch_size * share)
        n_stream = batch_size - n_future
        part = pd.concat(
            [stream_pool.iloc[s_pos : s_pos + n_stream], future_pool.iloc[f_pos : f_pos + n_future]]
        ).sample(frac=1, random_state=seed + i)
        s_pos, f_pos = s_pos + n_stream, f_pos + n_future

        rng = random.Random(seed * 1000 + i)
        rows = pd.DataFrame({
            "text": [perturb(t, style, rng) for t in part["text"]],
            "intent": part["intent"].to_numpy(),
            "original_text": part["text"].to_numpy(),
        })
        batches.append(Batch(i, share, style, rows))
    return batches


def http_sender(api_url: str, api_key: str = "", timeout: float = 30) -> Sender:
    """POST /predict with the standard library (no extra dependency)."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key

    def send(text: str, batch_id: str) -> dict:
        body = json.dumps({"text": text, "batch_id": batch_id}).encode()
        req = urllib.request.Request(f"{api_url}/predict", body, headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())

    return send


def check_api(api_url: str) -> None:
    try:
        with urllib.request.urlopen(f"{api_url}/ready", timeout=10) as resp:
            info = json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError) as err:
        raise SystemExit(
            f"The api is not reachable at {api_url} ({err}). Start it first: make api"
        ) from err
    if not info.get("ready"):
        raise SystemExit(f"The api is up but not ready: {info}")
    print(f"api ready, serving model {info['model_version']}")


BATCH_KPIS_SQL = """
SELECT batch_id, tickets, future_share, share_unseen_intents, style_level, accuracy,
       accuracy_known_intents, mean_confidence, auto_route_rate
FROM dw.v_batch_kpis WHERE batch_id = %s
"""


def run(
    s: Settings,
    sender: Sender,
    schedule: Sequence[tuple[float, float]] = DEFAULT_SCHEDULE,
    batch_size: int = 300,
    seed: int | None = None,
    run_name: str | None = None,
) -> list[dict]:
    """Send every batch, store the truth, load the warehouse. Returns one KPI dict per batch."""
    seed = s.seed if seed is None else seed
    run_name = run_name or "replay-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    processed = s.data_dir / "processed"
    stream = pd.read_parquet(processed / "stream.parquet")
    future, _holdout = split_future(pd.read_parquet(processed / "future.parquet"), s.seed)

    db.wait_for_db(s.database_url)
    with psycopg.connect(s.database_url, autocommit=True, connect_timeout=5) as conn:
        conn.execute(db.REPLAY_SQL)
        # fresh traffic only: a ticket replayed before may have been labeled and trained on,
        # so sending it again would overstate how well a retrained model does
        seen = {r[0] for r in conn.execute("SELECT original_text FROM ops.replay_truth")}
    if seen:
        stream = stream[~stream["text"].isin(seen)]
        future = future[~future["text"].isin(seen)]
        print(f"skipping {len(seen)} tickets replayed in earlier runs; "
              f"{len(stream)} stream + {len(future)} future tickets left")
    batches = plan_batches(stream, future, schedule, batch_size, seed)
    repo = db.Repository(db.make_pool(s.database_url))
    roles = warehouse.intent_roles(s)
    results = []
    try:
        for b in batches:
            batch_id = f"{run_name}-b{b.index:02d}"
            repo.record_batch(batch_id, b.future_share, b.style_level, len(b.rows), seed)
            truth, not_logged = [], 0
            for text, intent, original in b.rows.itertuples(index=False):
                resp = sender(text, batch_id)
                if resp.get("prediction_id") is None:
                    not_logged += 1
                    continue
                truth.append((resp["prediction_id"], intent, original))
            repo.add_truth(truth)
            warehouse.run_etl(s.database_url, roles)
            checks = {c["batch_id"]: c for c in monitoring.check_batches(s.database_url)}

            with psycopg.connect(s.database_url, connect_timeout=5) as conn:
                cur = conn.execute(BATCH_KPIS_SQL, (batch_id,))
                kpis = dict(zip([c.name for c in cur.description], cur.fetchone(), strict=True))
            kpis["not_logged"] = not_logged
            kpis["drift_status"] = checks.get(batch_id, {}).get("status")
            results.append(kpis)
            print(_format_row(kpis, header=b.index == 1))
    finally:
        repo.close()
    return results


_COLS = [
    ("batch_id", "batch", "{}"),
    ("future_share", "unseen", "{:.0%}"),
    ("style_level", "style", "{:.1f}"),
    ("accuracy", "accuracy", "{:.1%}"),
    ("accuracy_known_intents", "acc(known)", "{:.1%}"),
    ("mean_confidence", "confidence", "{:.3f}"),
    ("auto_route_rate", "auto-routed", "{:.1%}"),
    ("drift_status", "drift", "{}"),
]


def _format_row(kpis: dict, header: bool = False) -> str:
    cells = [
        (fmt.format(kpis[key]) if kpis.get(key) is not None else "-").rjust(
            28 if key == "batch_id" else 11
        )
        for key, _, fmt in _COLS
    ]
    line = " ".join(cells)
    if header:
        head = " ".join(t.rjust(28 if k == "batch_id" else 11) for k, t, _ in _COLS)
        return f"{head}\n{line}"
    return line


def parse_schedule(text: str) -> list[tuple[float, float]]:
    """'0:0,0.1:0.3,0.3:0.7' -> [(0.0, 0.0), (0.1, 0.3), (0.3, 0.7)]"""
    pairs = []
    for item in text.split(","):
        share, style = item.split(":")
        pairs.append((float(share), float(style)))
    return pairs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Replay tickets through the api with drift.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--batch-size", type=int, default=300)
    parser.add_argument("--batches", type=int, default=None, help="use only the first N batches")
    parser.add_argument(
        "--schedule", default=None,
        help="custom drift per batch as share:style pairs, e.g. 0:0,0.1:0.3,0.3:0.7",
    )
    parser.add_argument("--seed", type=int, default=None, help="default: SEED from .env")
    parser.add_argument("--run-name", default=None, help="prefix for the batch ids")
    args = parser.parse_args(argv)

    s = get_settings()
    schedule = parse_schedule(args.schedule) if args.schedule else DEFAULT_SCHEDULE
    if args.batches:
        schedule = schedule[: args.batches]
    check_api(args.api_url)
    version = monitoring.build_current_reference(s)
    print(f"drift reference built for {version} (frozen test set)")
    run(s, http_sender(args.api_url, s.api_key), schedule, args.batch_size, args.seed,
        args.run_name)
    print("\nAll batches: SELECT * FROM dw.v_batch_kpis ORDER BY started;  (make db-psql)")


if __name__ == "__main__":
    main()
