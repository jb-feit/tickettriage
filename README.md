# TicketTriage

A support-ticket router that **maintains itself**: it classifies tickets, watches its own
quality with label-free drift signals, and, when quality drops, selects the tickets worth
labeling, retrains, and promotes a new model **only if it beats the current one**. The whole
loop runs unattended as Kubernetes CronJobs.

Built for two master's courses: **virtualization / DevOps / MLOps** and **data warehousing**.

> **Status:** weeks 1-5 done locally: prediction service, warehouse + ETL, drift detection,
> retraining loop with an evaluation gate, and the self-maintaining loop on a local Kubernetes
> cluster (k3d). Not done: deployment to AWS (see [Roadmap](#roadmap)).

## How it works

```
 tickets ─► API ─► Postgres/pgvector (ops) ─► ETL ─► warehouse (dw, star schema)
                                                        │
                                   drift check (PSI, auto-route drop) ─► ok / warning / retrain
                                                        │ retrain (and the guards agree)
            select tickets (pgvector) ─► label ─► train ─► evaluation gate ─► promote ─► API reloads
```

1. **Predict.** `POST /predict` embeds the ticket (MiniLM), predicts an **intent** with a
   **confidence**, and logs ticket, vector and prediction to `ops.predictions`.
2. **Warehouse.** An incremental ETL loads predictions into a star schema
   (`fact_prediction` + date, intent, model-version and batch dimensions) with KPI views.
3. **Detect drift without labels.** Each traffic batch is compared with the serving model's
   behaviour on the frozen test set: auto-route rate drop and confidence/intent-mix PSI.
   *Retrain* needs a drop the business feels (fewer tickets auto-routed); PSI is only judged
   on batches of at least 200 tickets.
4. **Guards.** A round starts only if the newest batch says *retrain*, was served by the model
   in use now, the cooldown has passed and today's label budget is not used up.
5. **Select and label.** pgvector picks the tickets most worth a label (`low_confidence`,
   `novelty` = far from all training data via an HNSW index, or `random`). A simulated
   annotator labels them (the true intent, wrong 10% of the time).
6. **Retrain and gate.** A new classifier is trained on the original data plus all labels.
   It is promoted only if it is not worse on the frozen test set and better on a holdout of
   unseen intents. Every decision is logged in `dw.fact_model_eval`.
7. **Switch live.** The registry pointer moves and `POST /admin/reload` swaps the model in the
   API without a restart.

**Model:** logistic regression on frozen sentence embeddings (`all-MiniLM-L6-v2`). Small and
fast to retrain (seconds on a CPU), which is what makes an automatic loop practical.

## Results (simulated drift, real data)

| unseen intents in traffic | baseline | after 1 retraining round | after 2 rounds |
|---|---|---|---|
| 0% | 99.0% | 99.3% | 98.7% |
| 20% | 79.7% | 92.7% | 97.3% |
| 40% | 56.7% | 86.0% | 89.3% |

Accuracy on fresh tickets at each drift level; 300 labels per round, 10% of them wrong. The
frozen test set stayed at ~99.5% throughout. With only 100 labels, choosing low-confidence
tickets taught the model 3x more about the new intents than choosing at random.

## Kubernetes (local k3d cluster)

| Object | Role |
|---|---|
| Deployment `api` + NodePort Service | the API on http://127.0.0.1:8001, startup/readiness/liveness probes, rolling updates |
| StatefulSet `postgres` + ClusterIP Service | pgvector database with a persistent volume, not reachable from outside |
| CronJob `drift-check` (every 10 min) | ETL + drift check |
| CronJob `retrain` (every 30 min) | the guarded retraining round |
| CronJobs `replay`, `load-vectors` (suspended) | templates started on demand |
| ConfigMap + Secret | settings; the Secret is generated from `.env`, never committed |
| ServiceAccounts + Role | no workload gets a Kubernetes API token; an `operator` role may run jobs but not read Secrets |
| NetworkPolicies | default deny; only labelled pods reach Postgres, only jobs reach the API |

Every pod runs as non-root with a read-only filesystem and resource limits. These properties
are checked by `tests/test_k8s_manifests.py` in CI.

## Quickstart (Windows / PowerShell)

Requires Python 3.11+, Docker Desktop and GNU Make (`winget install ezwinports.make`).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt -r requirements-local-embeddings.txt -r requirements-explore.txt
Copy-Item .env.example .env          # set POSTGRES_PASSWORD

make data; make embed; make train    # dataset split, embeddings, baseline model
make db-up; make load-vectors        # Postgres + pgvector, training vectors into ops.samples
make api                             # http://127.0.0.1:8000/docs  (keep running)
```

In a second terminal:

```powershell
make replay                          # simulated traffic with growing drift
make drift-check                     # ETL + drift decision per batch
make retrain                         # retrains only if the drift check says so
make loop ARGS="--every 10"          # all three, unattended, every 10 minutes
make dashboard                       # Streamlit: KPIs, drift, retraining rounds, data explorer
```

macOS / Linux: the same `make` targets work; activate with `source .venv/bin/activate`.

### On Kubernetes

Requires k3d (`winget install k3d.k3d`) and kubectl (comes with Docker Desktop).

```powershell
make k8s-up                          # cluster, image, secret, manifests, training vectors
make k8s-replay                      # drifted traffic through the cluster
make k8s-status                      # pods, CronJobs, recent jobs
make k8s-logs JOB=retrain            # what the last retrain run decided
make k8s-down                        # delete the cluster
```

### Tests

```powershell
make test        # database tests run only with TEST_DATABASE_URL set (a throwaway database!)
make lint
```

## Make targets

| Target | Does |
|---|---|
| `data`, `embed`, `train` | dataset split, embeddings, baseline model |
| `api`, `db-up`, `load-vectors` | run the prediction service and its database |
| `etl`, `drift-check`, `replay`, `retrain`, `loop` | the pipeline; extra options via `ARGS="..."` |
| `dashboard`, `notebook` | Streamlit dashboard, Jupyter notebooks |
| `k8s-up`, `k8s-image`, `k8s-deploy`, `k8s-status`, `k8s-logs`, `k8s-replay`, `k8s-drift-check`, `k8s-retrain`, `k8s-down` | the local Kubernetes cluster |
| `test`, `lint` | tests and ruff |

## Repository layout

```
src/tickettriage/       data prep, embeddings, training, model registry, database access
  api/                  FastAPI service (/predict, /health, /ready, /model, /admin/reload)
  warehouse.py          star schema + incremental ETL + KPI views
  replay.py, drift.py   simulated traffic with growing drift
  monitoring.py         drift check: PSI, trigger rule, decision log
  selection.py          which tickets to label (pgvector)
  labeling.py           simulated annotator
  retrain.py            retraining round, evaluation gate, unattended guards
  loop.py               ETL -> drift check -> retrain, on a schedule
  kpis.py               queries behind the dashboard
k8s/                    Kubernetes manifests (+ make_secret.py)
dashboard/              Streamlit dashboard
docker/                 Dockerfiles (api image also runs the jobs; training image)
deploy/, .github/       CI (tests, lint, image build) and the earlier EC2 deploy scripts
tests/                  unit, API, database and manifest tests
data/, artifacts/       generated locally, never committed (artifacts/registry = model versions)
```

## Data

[Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
(27 intents, roughly 27,000 utterances), released under CDLA-Sharing 1.0. Keep the
attribution, and share derivatives under the same license.

Intents are split into **launch** intents (20, used to train the first model) and **future**
intents (7, hidden from training; they are the drift). Launch rows become
`train / val / test / stream`: `test` is frozen for the evaluation gate, `stream` is replayed
as traffic. 30% of every future intent is a holdout that is never replayed, so the gate can
test what a retrained model learned.

## Limitations (stated in the report)

- The dataset is template-generated, so baseline accuracy is very high. The interesting
  results come after the simulated drift, not from the baseline number.
- Drift is **simulated** (unseen intents mixed in, rule-based wording changes), not observed.
- Labels come from a **simulated annotator** standing in for a human labeling queue; they are
  weak labels. Evaluation always uses the dataset's ground truth.
- The intent list is fixed (27 intents): the system learns intents the business already
  defined, it does not invent new ones.
- The cluster is a single node: automation, declarative configuration and security, not scale.

## Windows notes

Smart App Control blocks some brand-new native libraries. Two versions are pinned for that:
`pyarrow<25` and `psycopg[binary]==3.3.10`. If an import fails with *"An Application Control
policy has blocked this file"*, the CodeIntegrity event log names the file.

## Roadmap

| Week | Focus | Status |
|---|---|---|
| 1 | Dataset split, embeddings, baseline in Docker, CI | done |
| 2 | FastAPI service, prediction logging to pgvector | done |
| 3 | Warehouse + ETL, traffic replay, drift detection, Streamlit dashboard | done |
| 4 | Sample selection, labeling, retraining, evaluation gate, model registry, live reload | done |
| 5 | Unattended loop with guards, Kubernetes (k3d) with Secrets, RBAC, NetworkPolicies | done |
| 6 | Deployment to AWS (k3s on EC2, models in S3, deploy from CI), experiments, report, demo | open |

Removed from scope: Amazon Bedrock (LLM labeling and judging; access unavailable on the AWS
free trial), Prometheus/Grafana (monitoring lives in the warehouse and the dashboard).
