"""The self-maintaining loop: ETL -> drift check -> retrain only if needed, unattended.

    python -m tickettriage.loop                 # one cycle
    python -m tickettriage.loop --every 10      # a cycle every 10 minutes until Ctrl+C

One cycle:
  1. ETL           new predictions -> warehouse
  2. drift check   reference for the serving model, PSI + trigger for batches with new traffic
  3. retrain       only if retrain.should_retrain() says go: the newest batch says 'retrain',
                   it was served by the model in use now, the cooldown has passed and today's
                   label budget is not used up. Then: select, label, train, gate, promote, reload.

In Kubernetes the same steps run as CronJobs (k8s/), so no process has to stay alive; this
command is the local equivalent. Guards come from .env: RETRAIN_COOLDOWN_MINUTES (default 60),
LABEL_BUDGET_PER_DAY (default 1000).
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime

from tickettriage import db, monitoring, retrain, selection, warehouse
from tickettriage.config import Settings, get_settings


def run_once(s: Settings, api_url: str, strategy: str = "low_confidence",
             budget: int = 300, guard: retrain.LoopGuard | None = None) -> dict:
    stamp = datetime.now().strftime("%H:%M:%S")
    loaded = warehouse.run_etl(s.database_url, warehouse.intent_roles(s))
    checks = monitoring.run(s)
    flagged = sum(c["status"] == "retrain" for c in checks)
    print(f"[{stamp}] etl: {loaded} new predictions | drift check: {len(checks)} batch(es), "
          f"{flagged} say retrain")

    run = retrain.newest_replay_run(s.database_url)
    guard = guard or retrain.LoopGuard.from_env()
    go, reason, allowed = retrain.should_retrain(s, run, budget, guard)
    print(f"[{stamp}] {'retraining' if go else 'no retraining'}: {reason}")
    result = None
    if go:
        result = retrain.run_round(s, strategy, allowed, run, api_url)
    return {"loaded": loaded, "checked": len(checks), "retrained": go, "reason": reason,
            "result": result}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ETL -> drift check -> retrain if needed.")
    parser.add_argument("--every", type=float, default=0,
                        help="minutes between cycles; 0 = run one cycle and stop")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--strategy", choices=selection.STRATEGIES, default="low_confidence")
    parser.add_argument("--budget", type=int, default=300, help="labels per round (at most)")
    args = parser.parse_args(argv)

    s = get_settings()
    # wait for the database first: in Kubernetes a new pod may be refused for a few
    # seconds (dependencies start in any order; the network policy lands just after start)
    db.wait_for_db(s.database_url)
    while True:
        try:
            run_once(s, args.api_url, args.strategy, args.budget)
        except Exception as err:  # noqa: BLE001 - one failed cycle must not stop the loop
            print(f"cycle failed: {type(err).__name__}: {err}")
            if not args.every:
                raise
        if not args.every:
            return
        time.sleep(args.every * 60)


if __name__ == "__main__":
    main()
