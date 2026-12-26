"""Drift detection: a drift score per traffic batch, a trigger rule, and a log of every decision.

Label-free on purpose: everything here works on live traffic, where nobody knows the right
answer. Ground-truth accuracy (replay only) is used to *validate* these signals, not to compute
them.

1. Reference (per model version): how the model behaves on the frozen test set, i.e. what
   "normal" looks like: its confidence distribution and its predicted-intent mix. Built from the
   test vectors in ops.samples, stored in dw.model_reference.
2. Drift score: PSI (Population Stability Index) of a batch against that reference,
       PSI = sum over buckets of (actual% - expected%) * ln(actual% / expected%)
   Rule of thumb: < 0.1 stable, 0.1-0.2 moderate shift, > 0.2 significant shift.
   Computed twice: on the confidence distribution and on the predicted-intent mix.
3. Trigger: compare against thresholds -> status ok / warning / retrain, with the reasons.
   "retrain" needs a drop the business feels: the auto-route rate falls > 10 pp below the
   model's reference, or confidence PSI > 0.2 while auto-routing already fell > 5 pp.
   Confidence PSI alone only warns: new wording can lower confidence while the model is still
   right. The intent-mix PSI only warns: a different mix of requests is not a model failure.
   PSI is judged only on batches of >= 200 tickets; below that it is mostly sampling noise
   (measured in notebooks/03: with zero drift, 75-ticket batches exceed 0.2 in ~15% of cases).
4. Every check is a row in dw.fact_drift_check (grain: one check of one batch x model), so the
   history of decisions stays auditable. dw.v_latest_drift_check shows the newest per batch.

    python -m tickettriage.monitoring                  # reference for the current model + check
    python -m tickettriage.monitoring --all            # re-check every batch, not only new ones
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from tickettriage import db, model_store, warehouse
from tickettriage.config import Settings, get_settings

# Confidence buckets: finer near 1.0, where a healthy model puts most of its predictions.
CONF_EDGES = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0000001]
EPS = 1e-4  # stands in for an empty bucket, so ln(0) never happens


@dataclass(frozen=True)
class Thresholds:
    min_tickets: int = 50               # fewer tickets: too noisy to judge at all
    min_tickets_psi: int = 200          # fewer tickets: PSI is mostly sampling noise
    psi_warning: float = 0.1
    psi_retrain: float = 0.2
    auto_route_drop_warning: float = 0.05   # 5 percentage points below the reference
    auto_route_drop_retrain: float = 0.10


DEFAULT_THRESHOLDS = Thresholds()


MONITORING_SQL = """
CREATE TABLE IF NOT EXISTS dw.model_reference (
    model_key integer NOT NULL REFERENCES dw.dim_model_version,
    kind      text NOT NULL CHECK (kind IN ('confidence', 'intent')),
    bucket    text NOT NULL,          -- confidence bucket label or intent name
    share     real NOT NULL,
    PRIMARY KEY (model_key, kind, bucket)
);

CREATE TABLE IF NOT EXISTS dw.fact_drift_check (
    check_id        serial PRIMARY KEY,
    checked_at      timestamptz NOT NULL DEFAULT now(),
    date_key        integer NOT NULL REFERENCES dw.dim_date,
    batch_key       integer NOT NULL REFERENCES dw.dim_batch,
    model_key       integer NOT NULL REFERENCES dw.dim_model_version,
    tickets         integer NOT NULL,
    mean_confidence real,
    auto_route_rate real,
    reference_auto_route_rate real,
    confidence_psi  real,             -- NULL when the model has no reference
    intent_psi      real,
    status          text NOT NULL CHECK (status IN
                        ('ok', 'warning', 'retrain', 'insufficient_data', 'no_reference')),
    reasons         text NOT NULL,
    thresholds      jsonb NOT NULL
);

DROP VIEW IF EXISTS dw.v_latest_drift_check;
CREATE VIEW dw.v_latest_drift_check AS
SELECT DISTINCT ON (c.batch_key, c.model_key)
       b.batch_id, b.source, m.version AS model_version, c.checked_at, c.tickets,
       c.mean_confidence, c.auto_route_rate, c.reference_auto_route_rate,
       c.confidence_psi, c.intent_psi, c.status, c.reasons
FROM dw.fact_drift_check c
JOIN dw.dim_batch b         USING (batch_key)
JOIN dw.dim_model_version m USING (model_key)
ORDER BY c.batch_key, c.model_key, c.checked_at DESC, c.check_id DESC;
"""


def ensure_monitoring(url: str) -> None:
    warehouse.ensure_warehouse(url)
    with psycopg.connect(url, autocommit=True, connect_timeout=5) as conn:
        conn.execute(MONITORING_SQL)


# --- pure functions (no database) -------------------------------------------------------------
def bucket_labels() -> list[str]:
    return [f"{lo:.2f}-{min(hi, 1.0):.2f}" for lo, hi in zip(CONF_EDGES, CONF_EDGES[1:],
                                                               strict=False)]


def confidence_shares(confidence: np.ndarray) -> dict[str, float]:
    counts, _ = np.histogram(np.asarray(confidence, dtype=float), bins=CONF_EDGES)
    total = max(int(counts.sum()), 1)
    return {label: c / total for label, c in zip(bucket_labels(), counts, strict=True)}


def category_shares(values) -> dict[str, float]:
    values = list(values)
    if not values:
        return {}
    uniq, counts = np.unique(np.asarray(values, dtype=str), return_counts=True)
    return {str(u): c / len(values) for u, c in zip(uniq, counts, strict=True)}


def psi(expected: dict[str, float], actual: dict[str, float]) -> float:
    """Population Stability Index over the union of buckets; empty buckets count as EPS."""
    total = 0.0
    for bucket in set(expected) | set(actual):
        e = max(expected.get(bucket, 0.0), EPS)
        a = max(actual.get(bucket, 0.0), EPS)
        total += (a - e) * np.log(a / e)
    return float(total)


def decide(
    tickets: int,
    auto_route_rate: float,
    reference_auto_route_rate: float | None,
    confidence_psi: float | None,
    intent_psi: float | None,
    t: Thresholds = DEFAULT_THRESHOLDS,
) -> tuple[str, list[str]]:
    """The trigger rule. Returns (status, reasons).

    retrain  needs a drop the business feels: the auto-route rate (share of tickets handled
             without a person) falls more than auto_route_drop_retrain below the model's
             reference, OR the confidence PSI is significant AND auto-routing already fell more
             than auto_route_drop_warning.
    warning  any signal moved: confidence PSI, intent-mix PSI or a small auto-route drop.
    PSI is only judged on batches of at least min_tickets_psi tickets: on smaller ones it is
    mostly sampling noise (with zero drift, 75-ticket batches give PSI > 0.2 in ~15% of cases).
    """
    if tickets < t.min_tickets:
        return "insufficient_data", [f"only {tickets} tickets (< {t.min_tickets})"]
    if confidence_psi is None or intent_psi is None:
        return "no_reference", ["no reference for this model version"]

    retrain, warning, notes = [], [], []
    ref_rate = reference_auto_route_rate
    drop = None if ref_rate is None else ref_rate - auto_route_rate
    psi_judged = tickets >= t.min_tickets_psi
    if not psi_judged:
        notes.append(f"PSI not judged: {tickets} tickets (< {t.min_tickets_psi})")

    # business signal: fewer tickets routed automatically -> more work for people
    if drop is not None and drop > t.auto_route_drop_retrain:
        retrain.append(f"auto-route rate {drop * 100:.1f} pp below reference")
    elif drop is not None and drop > t.auto_route_drop_warning:
        warning.append(f"auto-route rate {drop * 100:.1f} pp below reference")

    # early signal: the model is less sure than on its test set. On its own this can be
    # harmless (new wording the model still gets right), so it only escalates to retrain
    # when auto-routing has already started to fall.
    if psi_judged and confidence_psi > t.psi_retrain:
        msg = f"confidence PSI {confidence_psi:.3f} > {t.psi_retrain}"
        if drop is not None and drop > t.auto_route_drop_warning:
            retrain.append(msg + " and auto-routing falling")
        else:
            warning.append(msg + " (auto-routing still normal)")
    elif psi_judged and confidence_psi > t.psi_warning:
        warning.append(f"confidence PSI {confidence_psi:.3f} > {t.psi_warning}")

    # composition signal: customers ask about different things. Worth a look, but not a
    # model problem by itself (a retrained model that learned new intents shifts the mix
    # on purpose), so it can only ever raise a warning.
    if psi_judged and intent_psi > t.psi_warning:
        warning.append(f"intent-mix PSI {intent_psi:.3f} > {t.psi_warning} (composition only)")

    if retrain:
        return "retrain", retrain + warning + notes
    if warning:
        return "warning", warning + notes
    return "ok", ["all signals within thresholds"] + notes


# --- reference ---------------------------------------------------------------------------------
def build_reference(url: str, version: str, classifier, embedding_tag: str | None = None) -> int:
    """Store how `classifier` behaves on the frozen test set (ops.samples, split='test').

    Idempotent: rebuilding the same version overwrites its rows. Returns the number of tickets.
    """
    ensure_monitoring(url)
    with psycopg.connect(url, connect_timeout=5) as conn:
        register_vector(conn)
        rows = conn.execute(
            "SELECT embedding FROM ops.samples WHERE split = 'test' ORDER BY id"
        ).fetchall()
        if not rows:
            raise RuntimeError("ops.samples has no test rows. Run: make load-vectors")
        X = np.vstack([_as_array(r[0]) for r in rows])
        proba = classifier.predict_proba(X)
        conf = proba.max(axis=1)
        predicted = classifier.classes_[proba.argmax(axis=1)]

        with conn.transaction():
            conn.execute(
                "INSERT INTO dw.dim_model_version (version, embedding_tag) VALUES (%s, %s) "
                "ON CONFLICT (version) DO NOTHING",
                (version, embedding_tag),
            )
            key = conn.execute(
                "SELECT model_key FROM dw.dim_model_version WHERE version = %s", (version,)
            ).fetchone()[0]
            conn.execute("DELETE FROM dw.model_reference WHERE model_key = %s", (key,))
            ref = [(key, "confidence", b, s) for b, s in confidence_shares(conf).items()]
            ref += [(key, "intent", b, s) for b, s in category_shares(predicted).items()]
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO dw.model_reference (model_key, kind, bucket, share) "
                    "VALUES (%s, %s, %s, %s)",
                    ref,
                )
    return len(X)


def _as_array(v) -> np.ndarray:
    """pgvector returns a Vector object (newer versions) or a numpy array (older ones)."""
    return np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v, dtype=np.float32)


def _reference(conn, model_key: int) -> tuple[dict, dict] | None:
    rows = conn.execute(
        "SELECT kind, bucket, share FROM dw.model_reference WHERE model_key = %s", (model_key,)
    ).fetchall()
    if not rows:
        return None
    conf = {b: s for k, b, s in rows if k == "confidence"}
    intent = {b: s for k, b, s in rows if k == "intent"}
    return conf, intent


# --- checks ------------------------------------------------------------------------------------
# (batch, model) groups with facts newer than their last check; --all checks every group
_GROUPS_SQL = """
SELECT f.batch_key, f.model_key, b.batch_id, max(f.created_at) AS newest
FROM dw.fact_prediction f
JOIN dw.dim_batch b USING (batch_key)
GROUP BY f.batch_key, f.model_key, b.batch_id
HAVING %(all)s OR max(f.created_at) > coalesce(
    (SELECT max(c.checked_at) FROM dw.fact_drift_check c
      WHERE c.batch_key = f.batch_key AND c.model_key = f.model_key), '-infinity')
ORDER BY min(f.created_at)
"""

_GROUP_FACTS_SQL = """
SELECT f.confidence, f.auto_routed, i.intent_name
FROM dw.fact_prediction f JOIN dw.dim_intent i ON i.intent_key = f.predicted_intent_key
WHERE f.batch_key = %s AND f.model_key = %s
"""


def check_batches(
    url: str, t: Thresholds = DEFAULT_THRESHOLDS, all_batches: bool = False
) -> list[dict]:
    """Check every batch with new traffic. Returns one result dict per (batch, model)."""
    ensure_monitoring(url)
    ensure_today(url)
    results = []
    with psycopg.connect(url, connect_timeout=5) as conn, conn.transaction():
        groups = conn.execute(_GROUPS_SQL, {"all": all_batches}).fetchall()
        for batch_key, model_key, batch_id, _newest in groups:
            facts = conn.execute(_GROUP_FACTS_SQL, (batch_key, model_key)).fetchall()
            conf = np.array([r[0] for r in facts], dtype=float)
            auto = float(np.mean([r[1] for r in facts]))
            ref_rate = conn.execute(
                "SELECT test_auto_route_rate FROM dw.dim_model_version WHERE model_key = %s",
                (model_key,),
            ).fetchone()[0]
            ref = _reference(conn, model_key)
            conf_psi = intent_psi = None
            if ref:
                conf_psi = psi(ref[0], confidence_shares(conf))
                intent_psi = psi(ref[1], category_shares(r[2] for r in facts))
            status, reasons = decide(len(facts), auto, ref_rate, conf_psi, intent_psi, t)
            row = {
                "batch_id": batch_id, "tickets": len(facts),
                "mean_confidence": float(conf.mean()), "auto_route_rate": auto,
                "reference_auto_route_rate": ref_rate, "confidence_psi": conf_psi,
                "intent_psi": intent_psi, "status": status, "reasons": "; ".join(reasons),
            }
            conn.execute(
                "INSERT INTO dw.fact_drift_check (date_key, batch_key, model_key, tickets, "
                "mean_confidence, auto_route_rate, reference_auto_route_rate, confidence_psi, "
                "intent_psi, status, reasons, thresholds) "
                "VALUES (to_char(now() AT TIME ZONE 'UTC', 'YYYYMMDD')::int, %s, %s, %s, %s, "
                "%s, %s, %s, %s, %s, %s, %s)",
                (batch_key, model_key, row["tickets"], row["mean_confidence"], auto, ref_rate,
                 conf_psi, intent_psi, status, row["reasons"], json.dumps(asdict(t))),
            )
            results.append(row)
    return results


def ensure_today(url: str) -> None:
    """fact_drift_check references dim_date for the day of the check."""
    with psycopg.connect(url, autocommit=True, connect_timeout=5) as conn:
        conn.execute(
            "INSERT INTO dw.dim_date SELECT to_char(d, 'YYYYMMDD')::int, d, extract(year FROM d),"
            " extract(quarter FROM d), extract(month FROM d), extract(day FROM d),"
            " extract(week FROM d), extract(isodow FROM d), extract(isodow FROM d) IN (6, 7)"
            " FROM (SELECT (now() AT TIME ZONE 'UTC')::date AS d) x ON CONFLICT DO NOTHING"
        )


def run(s: Settings, t: Thresholds = DEFAULT_THRESHOLDS, all_batches: bool = False) -> list[dict]:
    """Reference for the model currently configured, then check batches with new traffic."""
    version = build_current_reference(s)
    print(f"reference built for {version} (frozen test set)")
    return check_batches(s.database_url, t, all_batches)


def build_current_reference(s: Settings) -> str:
    """Reference for the model this configuration serves (what the api loads). Returns version."""
    ref = model_store.resolve(s)
    build_reference(s.database_url, ref.version, model_store.load_bundle(ref)["model"],
                    ref.embedding_tag)
    return ref.version


def format_result(r: dict) -> str:
    def f(v, spec):
        return "-" if v is None else format(v, spec)

    return (f"{r['batch_id']:>28} {r['tickets']:>6} {f(r['confidence_psi'], '.3f'):>9} "
            f"{f(r['intent_psi'], '.3f'):>9} {r['status']:>17}  {r['reasons']}")


HEADER = f"{'batch':>28} {'tickets':>6} {'conf PSI':>9} {'mix PSI':>9} {'status':>17}  reasons"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Drift check: PSI per batch + trigger rule.")
    parser.add_argument("--all", action="store_true", help="re-check every batch")
    parser.add_argument("--psi-warning", type=float, default=Thresholds.psi_warning)
    parser.add_argument("--psi-retrain", type=float, default=Thresholds.psi_retrain)
    parser.add_argument("--min-tickets", type=int, default=Thresholds.min_tickets)
    parser.add_argument("--min-tickets-psi", type=int, default=Thresholds.min_tickets_psi,
                        help="smallest batch on which PSI counts (default 200)")
    args = parser.parse_args(argv)
    t = Thresholds(min_tickets=args.min_tickets, min_tickets_psi=args.min_tickets_psi,
                   psi_warning=args.psi_warning, psi_retrain=args.psi_retrain)
    s = get_settings()
    # wait for the database first: in Kubernetes a new pod may be refused for a few
    # seconds (dependencies start in any order; the network policy lands just after start)
    db.wait_for_db(s.database_url)
    warehouse.run_etl(s.database_url, warehouse.intent_roles(s))
    results = run(s, t, args.all)
    print(HEADER)
    for r in results:
        print(format_result(r))
    if not results:
        print("no batches with new traffic (use --all to re-check everything)")


if __name__ == "__main__":
    main()
