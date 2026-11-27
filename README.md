# TicketTriage

An evaluation-gated MLOps pipeline that classifies support tickets, watches its own
quality with an LLM judge, and retrains on vector data when quality drops.

Built as a 4-5 week project for two master's courses:
**virtualization / DevOps / MLOps** and **data warehousing**.

> **Status:** Week 2, the prediction service. See [docs/WEEK1.md](docs/WEEK1.md) and
> [docs/WEEK2.md](docs/WEEK2.md).
>
> This README describes the 5-week scope. The uncut end goal is in
> [README_FULL.md](README_FULL.md).

## What it does

A ticket comes in ("my order never arrived"). The API returns an **intent**, a
**confidence score** and the team to route it to. Every prediction is logged with its
embedding to Postgres (pgvector) and loaded into a small warehouse. A worker samples
predictions, asks an LLM (Amazon Bedrock) whether each one is correct, and tracks that
estimated accuracy over time. When quality drops, tickets that the model is unsure about
are selected by vector similarity, labeled, and used to retrain. A new model is deployed
**only if it beats the current one** on a frozen test set (the evaluation gate).

## Architecture (target)

```mermaid
flowchart LR
  push[Git push] --> ci[GitHub Actions]
  ci --> ecr[(ECR images)]
  ci -->|deploy| host
  subgraph host[EC2 instance, Docker Compose]
    api[api] --> db[(Postgres + pgvector + warehouse)]
    worker[worker: drift, judge, retrain] --> db
    dash[dashboard] --> db
  end
  api --> bedrock[[Bedrock: embeddings]]
  worker --> bedrock
  worker --> s3[(S3: model versions)]
  api --> s3
```

## Scope

| Core (must finish) | Stretch (only if ahead) |
|---|---|
| Classifier on embeddings, in Docker | Retraining in a Lambda container image |
| CI/CD with GitHub Actions, images in ECR | Terraform for the AWS resources |
| Postgres + pgvector, small star schema + ETL | Second drift stage with brand-new intents |
| Dashboard on the warehouse | LLM zero-shot baseline comparison |
| LLM judge, validated against ground truth | |
| Vector-based sample selection, labeling, retraining | |
| Evaluation gate, model versions in S3 | |

Deliberately out of scope: Kubernetes, Jenkins, Ansible, MLflow. They are discussed in the
report instead.

## Repository layout

```
src/tickettriage/     config, data prep, embeddings, baseline training, explore helpers
src/tickettriage/api/ prediction service (FastAPI), predictor
deploy/               EC2 compose file, deploy script, instance setup script
notebooks/            step-by-step exploration notebook
dashboard/            Streamlit data and model explorer
tests/                unit tests (run without AWS or downloads)
docker/               Dockerfile for the training job
db/init.sql           enables pgvector, creates the ops and dw schemas
docs/                 week plans and manual AWS setup
.github/workflows/    CI (tests, lint, image build)
data/, artifacts/     generated locally, not committed
```

## Quickstart (local, no AWS needed)

Requires Python 3.11+ and Docker.

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only PyTorch
pip install -r requirements-dev.txt -r requirements-local-embeddings.txt
cp .env.example .env                 # then edit values if needed

make test                            # unit tests
make data                            # download, clean, split
make embed                           # embed all splits (local model)
make train                           # baseline model + metrics
```

**Windows (PowerShell)** - no `make` needed

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt -r requirements-local-embeddings.txt
Copy-Item .env.example .env          # then edit values if needed

python -m pytest -q                  # unit tests
python -m tickettriage.data          # download, clean, split
python -m tickettriage.embeddings    # embed all splits (local model)
python -m tickettriage.train         # baseline model + metrics
```

Results land in `artifacts/baseline/<embedding-tag>/` (`metrics.json`, `report.txt`,
`model.joblib`).

### Explore the data (notebook and dashboard)

After `data`, `embeddings` and `train` have run, you can look at everything step by step.
Run these **inside the activated virtualenv** so the notebook can import the project:

```bash
pip install -r requirements-explore.txt
make notebook        # Jupyter: notebooks/01_explore_data_and_baseline.ipynb
make dashboard       # Streamlit in your browser at http://localhost:8501
```

Windows (PowerShell):

```powershell
pip install -r requirements-explore.txt
jupyter lab notebooks/
streamlit run dashboard/app.py
```

- **Test notebook:** `notebooks/02_test_pipeline_steps.ipynb` calls the functions in `data.py`,
  `embeddings.py` and `train.py` one at a time, in a safe scratch space.
- **Explore notebook:** 12 steps from "how was the data split" through embeddings, nearest
  neighbours, baseline metrics, confusion, and the confidence signal. Each step says what to
  look for.
- **Dashboard:** overview, ticket browser with filters, distributions, an interactive
  embedding map, baseline results with a threshold slider, and a "try your own ticket" page.

### Run the prediction service (week 2)

```bash
docker compose up -d db                       # Postgres + pgvector
python -m tickettriage.load_vectors           # dataset vectors into ops.samples
python -m uvicorn --factory tickettriage.api.app:create_app --reload
```

Open http://localhost:8000/docs. Each `POST /predict` returns an intent and a confidence, and
logs the ticket and its vector to `ops.predictions`. With Docker instead:
`docker compose up -d --build`. Deploying to AWS: [docs/DEPLOY_AWS.md](docs/DEPLOY_AWS.md).

### Run it in Docker

```bash
make docker-train      # builds the image and trains, writing into ./artifacts
make db-up             # Postgres + pgvector on 127.0.0.1:5432
make db-psql           # then: \dx   (should list "vector")
```

Windows (PowerShell) equivalents:

```powershell
docker build -f docker/Dockerfile.train -t tickettriage-train:dev .
docker run --rm --env-file .env -v "${PWD}/data:/app/data" -v "${PWD}/artifacts:/app/artifacts" tickettriage-train:dev
docker compose up -d db
docker compose exec db psql -U tickettriage -d tickettriage     # then: \dx
docker compose down
```

To reach Bedrock from the container (only with `EMBEDDING_BACKEND=bedrock`), also add
`-v "$env:USERPROFILE\.aws:/root/.aws:ro"` to the `docker run` command.

### Use Amazon Bedrock embeddings instead

Follow [docs/AWS_SETUP.md](docs/AWS_SETUP.md), set `EMBEDDING_BACKEND=bedrock` in `.env`,
run `make check-bedrock`, then `make embed`. Vectors from different models are stored in
separate folders and must never be mixed, so pick one model for the whole project.

## Data

[Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
(27 intents, roughly 27,000 utterances), released under CDLA-Sharing 1.0. Keep the
attribution, and share derivatives under the same license.

Intents are split into **launch** intents (about 75%, used to train the first model) and
**future** intents. Launch rows become `train / val / test / stream`: `test` is frozen for
the evaluation gate, and `stream` is replayed as simulated production traffic.

## Limitations to state in the report

- The dataset is template-generated, so baseline accuracy will be very high. The interesting
  results come after the simulated drift, not from the baseline number.
- Drift is **simulated** (LLM-paraphrased tickets in a different style), not observed.
- The judge is validated against the dataset's ground-truth labels, which the live system
  never sees.

## Roadmap

| Week | Focus |
|---|---|
| 1 | AWS basics, dataset split, baseline in Docker, repo + CI skeleton |
| 2 | FastAPI service, prediction logging to pgvector, vectors in Postgres, deploy to EC2 from CI (done in [docs/WEEK2.md](docs/WEEK2.md)) |
| 3 | Warehouse schema + ETL, traffic replay, LLM judge, dashboard |
| 4 | Sample selection, labeling, retraining job, evaluation gate, model versions |
| 5 | Experiments, report, demo, tear down AWS resources |
