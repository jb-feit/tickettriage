"""One retraining round: select -> label -> retrain -> evaluation gate -> promote -> reload.

    python -m tickettriage.retrain                                   # newest replay run
    python -m tickettriage.retrain --strategy novelty --budget 300
    python -m tickettriage.retrain --only-if-triggered               # only if drift said so

1. SELECT   `budget` unlabeled tickets with a strategy (selection.py, pgvector).
2. LABEL    with the configured labeler (labeling.py). Labels are WEAK: the simulated labeler
            is wrong `LABEL_ERROR_RATE` of the time, as a human annotator sometimes is.
3. TRAIN    a candidate on ops.samples: the original training split + every labeled ticket so
            far (split='labeled'). Read from Postgres: the database is the training-data store.
4. GATE     candidate vs. the serving model, on data no labeler ever touched:
              frozen test set     (ground truth, launch intents): macro-F1 must not drop more
                                  than max_f1_drop, and no single intent's F1 more than
                                  max_intent_drop
              future holdout      (ground truth, 30% of every unseen intent, never replayed):
                                  accuracy must improve by at least min_holdout_gain
5. PROMOTE  only if the gate passes: registry pointer moves, the api is told to reload, and the
            drift reference for the new model is built. Every decision, promoted or not, is a
            row in dw.fact_model_eval.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import psycopg
from pgvector.psycopg import register_vector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from tickettriage import db, model_store, monitoring, selection, warehouse
from tickettriage.config import Settings, embedding_tag, get_settings
from tickettriage.labeling import get_labeler
from tickettriage.replay import split_future


@dataclass(frozen=True)
class GateConfig:
    max_f1_drop: float = 0.01        # frozen test macro-F1 may drop at most this much
    max_intent_drop: float = 0.05    # ... and no single intent's F1 more than this
    min_holdout_gain: float = 0.01   # future-holdout accuracy must improve at least this much


DEFAULT_GATE = GateConfig()

EVAL_SQL = """
CREATE TABLE IF NOT EXISTS dw.fact_model_eval (
    eval_id                    serial PRIMARY KEY,
    evaluated_at               timestamptz NOT NULL DEFAULT now(),
    date_key                   integer NOT NULL REFERENCES dw.dim_date,
    round_id                   text NOT NULL,
    candidate_model_key        integer NOT NULL REFERENCES dw.dim_model_version,
    current_model_key          integer NOT NULL REFERENCES dw.dim_model_version,
    strategy                   text NOT NULL,
    budget                     integer NOT NULL,
    labels_added               integer NOT NULL,
    labeler                    text NOT NULL,
    label_accuracy             real,       -- share of labels equal to the truth (replay only)
    candidate_test_macro_f1    real NOT NULL,
    current_test_macro_f1      real NOT NULL,
    candidate_holdout_accuracy real,
    current_holdout_accuracy   real,
    worst_intent_f1_drop       real NOT NULL,
    worst_intent               text,
    decision                   text NOT NULL CHECK (decision IN ('promoted', 'rejected')),
    reasons                    text NOT NULL,
    gate_config                jsonb NOT NULL
);
"""


# --- data ------------------------------------------------------------------------------------
def _vectors(url: str, sql: str, params=None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with psycopg.connect(url, connect_timeout=5) as conn:
        register_vector(conn)
        rows = conn.execute(sql, params).fetchall()
    if not rows:
        return np.empty((0, 0), dtype=np.float32), np.array([]), []
    X = np.vstack([db.as_array(r[0]) for r in rows])
    return X, np.array([r[1] for r in rows]), [r[2] for r in rows]


def training_set(url: str) -> tuple[np.ndarray, np.ndarray]:
    X, y, _ = _vectors(url, "SELECT embedding, intent, text FROM ops.samples "
                            "WHERE split IN ('train', 'labeled') ORDER BY id")
    return X, y


def eval_sets(s: Settings) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Ground-truth sets no labeler ever sees: the frozen test split and the future holdout."""
    url = s.database_url
    test = _vectors(url, "SELECT embedding, intent, text FROM ops.samples "
                         "WHERE split = 'test' ORDER BY id")
    future = pd.read_parquet(s.data_dir / "processed" / "future.parquet")
    _, holdout = split_future(future, s.seed)
    hold = _vectors(url, "SELECT embedding, intent, text FROM ops.samples "
                         "WHERE split = 'future' AND text = ANY(%s) ORDER BY id",
                    (list(holdout["text"]),))
    return {"test": test[:2], "future_holdout": hold[:2]}


# --- model -----------------------------------------------------------------------------------
def train(X: np.ndarray, y: np.ndarray, c: float = 10.0) -> LogisticRegression:
    return LogisticRegression(C=c, max_iter=2000).fit(X, y)


def evaluate(clf, sets: dict, threshold: float) -> dict:
    out: dict = {"n_classes": int(len(clf.classes_))}
    for name, (X, y) in sets.items():
        if len(y) == 0:
            out[name] = None
            continue
        proba = clf.predict_proba(X)
        pred = clf.classes_[proba.argmax(axis=1)]
        conf = proba.max(axis=1)
        labels = sorted(set(y))
        out[name] = {
            "n": int(len(y)),
            "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
            "mean_confidence": float(conf.mean()),
            "auto_route_rate": float((conf >= threshold).mean()),
            "per_intent_f1": dict(zip(labels, map(float, f1_score(
                y, pred, labels=labels, average=None, zero_division=0)), strict=True)),
        }
    return out


def gate(candidate: dict, current: dict, cfg: GateConfig = DEFAULT_GATE) -> tuple[bool, dict]:
    """Promote only if the candidate is not worse on known intents and better on unseen ones."""
    ct, cu = candidate["test"], current["test"]
    drops = {i: cu["per_intent_f1"][i] - ct["per_intent_f1"].get(i, 0.0)
             for i in cu["per_intent_f1"]}
    worst_intent = max(drops, key=drops.get)
    hold_c = (candidate.get("future_holdout") or {}).get("accuracy")
    hold_u = (current.get("future_holdout") or {}).get("accuracy")

    reasons, ok = [], True
    if ct["macro_f1"] < cu["macro_f1"] - cfg.max_f1_drop:
        ok = False
        reasons.append(f"test macro-F1 {ct['macro_f1']:.4f} < {cu['macro_f1']:.4f} "
                       f"- {cfg.max_f1_drop}")
    if drops[worst_intent] > cfg.max_intent_drop:
        ok = False
        reasons.append(f"F1 of {worst_intent} dropped {drops[worst_intent]:.3f} "
                       f"> {cfg.max_intent_drop}")
    if hold_c is None or hold_u is None:
        ok = False
        reasons.append("no future holdout to compare on")
    elif hold_c < hold_u + cfg.min_holdout_gain:
        ok = False
        reasons.append(f"holdout accuracy {hold_c:.3f} not better than {hold_u:.3f} "
                       f"+ {cfg.min_holdout_gain}")
    if ok:
        reasons.append(f"test macro-F1 {cu['macro_f1']:.4f} -> {ct['macro_f1']:.4f}, "
                       f"holdout accuracy {hold_u:.3f} -> {hold_c:.3f}")
    return ok, {"worst_intent": worst_intent, "worst_intent_f1_drop": drops[worst_intent],
                "reasons": "; ".join(reasons)}


# --- storage ---------------------------------------------------------------------------------
def store_labels(url: str, tickets: list[dict], labels: list[str | None], labeler: str,
                 strategy: str, round_id: str) -> int:
    rows = [(t, lab) for t, lab in zip(tickets, labels, strict=True) if lab is not None]
    with psycopg.connect(url, connect_timeout=5) as conn, conn.transaction():
        register_vector(conn)
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO ops.labels (prediction_id, intent, labeler, strategy, round_id) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (prediction_id) DO NOTHING",
                [(t["prediction_id"], lab, labeler, strategy, round_id) for t, lab in rows],
            )
            # the labeled ticket becomes training data (same vector the api computed)
            cur.executemany(db.INSERT_SAMPLE_SQL,
                            [("labeled", t["text"], lab, labeler, t["embedding"])
                             for t, lab in rows])
    return len(rows)


def label_accuracy(url: str, round_id: str) -> float | None:
    with psycopg.connect(url, connect_timeout=5) as conn:
        row = conn.execute(
            "SELECT avg((l.intent = t.true_intent)::int) FROM ops.labels l "
            "JOIN ops.replay_truth t USING (prediction_id) WHERE l.round_id = %s", (round_id,),
        ).fetchone()
    return None if row[0] is None else float(row[0])


def _model_key(conn, version: str, tag: str, metrics: dict | None) -> int:
    test = (metrics or {}).get("test") or {}
    conn.execute(
        "INSERT INTO dw.dim_model_version (version, embedding_tag, registered_at, n_classes, "
        "test_accuracy, test_macro_f1, test_auto_route_rate, test_mean_confidence) "
        "VALUES (%s, %s, now(), %s, %s, %s, %s, %s) ON CONFLICT (version) DO NOTHING",
        (version, tag, (metrics or {}).get("n_classes"), test.get("accuracy"),
         test.get("macro_f1"), test.get("auto_route_rate"), test.get("mean_confidence")),
    )
    return conn.execute("SELECT model_key FROM dw.dim_model_version WHERE version = %s",
                        (version,)).fetchone()[0]


def log_eval(url: str, row: dict, cfg: GateConfig) -> None:
    warehouse.ensure_warehouse(url)
    monitoring.ensure_today(url)
    with psycopg.connect(url, connect_timeout=5) as conn, conn.transaction():
        conn.execute(EVAL_SQL)
        cand = _model_key(conn, row["candidate_version"], row["tag"], row["candidate_metrics"])
        cur = _model_key(conn, row["current_version"], row["tag"], row["current_metrics"])
        c, u = row["candidate_metrics"], row["current_metrics"]
        conn.execute(
            "INSERT INTO dw.fact_model_eval (date_key, round_id, candidate_model_key, "
            "current_model_key, strategy, budget, labels_added, labeler, label_accuracy, "
            "candidate_test_macro_f1, current_test_macro_f1, candidate_holdout_accuracy, "
            "current_holdout_accuracy, worst_intent_f1_drop, worst_intent, decision, reasons, "
            "gate_config) VALUES (to_char(now() AT TIME ZONE 'UTC', 'YYYYMMDD')::int, "
            "%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (row["round_id"], cand, cur, row["strategy"], row["budget"], row["labels_added"],
             row["labeler"], row["label_accuracy"], c["test"]["macro_f1"],
             u["test"]["macro_f1"], (c.get("future_holdout") or {}).get("accuracy"),
             (u.get("future_holdout") or {}).get("accuracy"), row["worst_intent_f1_drop"],
             row["worst_intent"], row["decision"], row["reasons"], json.dumps(asdict(cfg))),
        )


def notify_api(api_url: str, api_key: str = "") -> str:
    headers = {"X-API-Key": api_key} if api_key else {}
    req = urllib.request.Request(f"{api_url}/admin/reload", b"", headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read())
        return f"api now serving {body['version']}"
    except (urllib.error.URLError, TimeoutError) as err:
        return f"api not reachable ({err}); it loads the new model on its next start"


# --- one round -------------------------------------------------------------------------------
def newest_replay_run(url: str) -> str | None:
    with psycopg.connect(url, connect_timeout=5) as conn:
        row = conn.execute(
            "SELECT regexp_replace(batch_id, '-b[0-9]+$', '') FROM ops.replay_batches "
            "ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    return row[0] if row else None


def run_round(
    s: Settings,
    strategy: str = "low_confidence",
    budget: int = 300,
    run: str | None = None,
    api_url: str | None = "http://127.0.0.1:8000",
    cfg: GateConfig = DEFAULT_GATE,
    promote: bool = True,
) -> dict:
    url = s.database_url
    round_id = "round-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    roles = warehouse.intent_roles(s)
    labeler = get_labeler(url, list(roles), seed=s.seed)
    need_truth = labeler.name.startswith("simulated")

    # 1-2: select and label
    tickets = selection.select(url, strategy, budget, run, need_truth, seed=s.seed)
    labels = labeler.label(tickets)
    added = store_labels(url, tickets, labels, labeler.name, strategy, round_id)
    lab_acc = label_accuracy(url, round_id)
    print(f"{round_id}: {strategy} selected {len(tickets)} tickets from "
          f"{run or 'all traffic'}, labeled {added} with {labeler.name}"
          + (f" (label accuracy {lab_acc:.1%})" if lab_acc is not None else ""))

    # 3: train a candidate on everything labeled so far
    X, y = training_set(url)
    clf = train(X, y)
    sets = eval_sets(s)

    # 4: gate against the serving model, on ground truth only
    current_ref = model_store.resolve(s)
    current = model_store.load_bundle(current_ref)["model"]
    cand_m = evaluate(clf, sets, s.auto_route_threshold)
    cur_m = evaluate(current, sets, s.auto_route_threshold)
    passed, detail = gate(cand_m, cur_m, cfg)

    meta = {"embedding_tag": embedding_tag(s), "n_train": int(len(y)), "C": 10.0,
            "confidence_threshold": s.auto_route_threshold, "seed": s.seed,
            "created": datetime.now(timezone.utc).isoformat(), "parent": current_ref.version,
            "round_id": round_id, "strategy": strategy, "labels_added": added}
    bundle = {"model": clf, "labels": list(clf.classes_), "embedding_tag": embedding_tag(s),
              "created": meta["created"]}
    cand_ref = model_store.save_candidate(s, bundle, {**meta, **cand_m})
    decision = "promoted" if passed and promote else "rejected"

    log_eval(url, {
        "round_id": round_id, "tag": embedding_tag(s), "strategy": strategy, "budget": budget,
        "labels_added": added, "labeler": labeler.name, "label_accuracy": lab_acc,
        "candidate_version": cand_ref.version, "current_version": current_ref.version,
        "candidate_metrics": cand_m, "current_metrics": cur_m, "decision": decision,
        **detail, "reasons": detail["reasons"] + ("" if promote else "; dry run"),
    }, cfg)
    outcome = ("PASSED -> promoted" if decision == "promoted"
               else "PASSED, not promoted (dry run)" if passed else "FAILED -> rejected")
    print(f"gate {outcome}: {cand_ref.version} vs {current_ref.version}: {detail['reasons']}")

    # 5: promote
    if decision == "promoted":
        model_store.promote_local(s, cand_ref.version)
        monitoring.build_reference(url, cand_ref.version, clf, embedding_tag(s))
        if api_url:
            print(notify_api(api_url, s.api_key))
    return {"round_id": round_id, "decision": decision, "candidate": cand_ref.version,
            "current": current_ref.version, "labels_added": added, "label_accuracy": lab_acc,
            "candidate_metrics": cand_m, "current_metrics": cur_m, **detail}


def latest_check(url: str, run: str | None) -> dict | None:
    """Drift check of the NEWEST batch (by its traffic), optionally within one run.

    Not "the newest check row": one drift-check run checks many batches at the same moment.
    """
    with psycopg.connect(url, connect_timeout=5) as conn:
        if conn.execute("SELECT to_regclass('dw.v_latest_drift_check')").fetchone()[0] is None:
            return None
        row = conn.execute(
            "SELECT c.status, c.model_version, c.batch_id FROM dw.v_latest_drift_check c "
            "JOIN dw.dim_batch b USING (batch_id) "
            "WHERE %s::text IS NULL OR c.batch_id LIKE %s::text || '%%' "
            "ORDER BY b.last_seen DESC, c.batch_id DESC LIMIT 1", (run, run),
        ).fetchone()
    return None if row is None else {"status": row[0], "model_version": row[1],
                                     "batch_id": row[2]}


def latest_status(url: str, run: str | None) -> str | None:
    check = latest_check(url, run)
    return None if check is None else check["status"]


# --- guards for running unattended (scheduler / Kubernetes CronJob) ----------------------------
@dataclass(frozen=True)
class LoopGuard:
    cooldown_minutes: float = 60     # at most one round per cooldown
    labels_per_day: int = 1000       # label budget per UTC day (annotator capacity)
    min_round: int = 50              # a round smaller than this is not worth training

    @classmethod
    def from_env(cls) -> LoopGuard:
        import os

        return cls(float(os.getenv("RETRAIN_COOLDOWN_MINUTES", cls.cooldown_minutes)),
                   int(os.getenv("LABEL_BUDGET_PER_DAY", cls.labels_per_day)))


DEFAULT_GUARD = LoopGuard()


def should_retrain(
    s: Settings, run: str | None, budget: int, guard: LoopGuard = DEFAULT_GUARD
) -> tuple[bool, str, int]:
    """Decide whether an unattended round may start. Returns (go, reason, labels allowed)."""
    url = s.database_url
    with psycopg.connect(url, connect_timeout=5) as conn:
        has_evals = conn.execute("SELECT to_regclass('dw.fact_model_eval')").fetchone()[0]
        minutes_since = None
        if has_evals:
            minutes_since = conn.execute(
                "SELECT extract(epoch FROM now() - max(evaluated_at)) / 60 "
                "FROM dw.fact_model_eval").fetchone()[0]
        labels_today = conn.execute(
            "SELECT count(*) FROM ops.labels "
            "WHERE created_at >= date_trunc('day', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'"
        ).fetchone()[0]

    # 1. cooldown: give the last round's model time to see traffic
    if minutes_since is not None and float(minutes_since) < guard.cooldown_minutes:
        return False, (f"cooldown: last round {float(minutes_since):.0f} min ago "
                       f"(< {guard.cooldown_minutes:.0f})"), 0
    # 2. label budget for today
    allowed = min(budget, guard.labels_per_day - labels_today)
    if allowed < guard.min_round:
        return False, (f"daily label budget used: {labels_today} of {guard.labels_per_day} "
                       "labels today"), 0
    # 3. the drift check must say retrain ...
    check = latest_check(url, run)
    if check is None:
        return False, "no drift check yet", 0
    if check["status"] != "retrain":
        return False, f"newest batch {check['batch_id']} is {check['status']!r}", 0
    # 4. ... about the model that is serving NOW. Right after a promotion the newest batch
    #    was still served by the old model: wait for fresh traffic and a fresh check.
    serving = model_store.resolve(s).version
    if check["model_version"] != serving:
        return False, (f"newest batch {check['batch_id']} was served by "
                       f"{check['model_version']}, now serving {serving}: waiting for fresh "
                       "traffic"), 0
    return True, f"newest batch {check['batch_id']} says retrain", allowed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="One retraining round with an evaluation gate.")
    parser.add_argument("--strategy", choices=selection.STRATEGIES, default="low_confidence")
    parser.add_argument("--budget", type=int, default=300, help="labels to buy this round")
    parser.add_argument("--run", default=None,
                        help="select from this replay run (default: the newest); 'all' = any")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--only-if-triggered", action="store_true",
                        help="unattended mode: run only if the newest batch (served by the "
                             "current model) says 'retrain', outside the cooldown and within "
                             "today's label budget")
    parser.add_argument("--dry-run", action="store_true", help="evaluate but never promote")
    args = parser.parse_args(argv)

    s = get_settings()
    # wait for the database first: in Kubernetes a new pod may be refused for a few
    # seconds (dependencies start in any order; the network policy lands just after start)
    db.wait_for_db(s.database_url)
    run = None if args.run == "all" else (args.run or newest_replay_run(s.database_url))
    budget = args.budget
    if args.only_if_triggered:
        go, reason, budget = should_retrain(s, run, args.budget, LoopGuard.from_env())
        print(f"{'retraining' if go else 'no retraining'}: {reason}")
        if not go:
            return
    run_round(s, args.strategy, budget, run, args.api_url, promote=not args.dry_run)


if __name__ == "__main__":
    main()
