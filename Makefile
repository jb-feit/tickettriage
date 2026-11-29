# Uses the project's .venv if it exists (activated or not), otherwise `python` on PATH.
# Tools are started as `python -m <tool>`: no reliance on PATH or on .exe launchers
# (Windows Application Control can block freshly installed ones).
VENV_PY := $(firstword $(wildcard .venv/Scripts/python.exe .venv/bin/python))
PY ?= $(if $(VENV_PY),$(VENV_PY),python)
export PYTHONPATH := $(CURDIR)/src

# Extra arguments for any pipeline job: make retrain ARGS="--strategy novelty --budget 200"

.PHONY: data embed train all test lint check-bedrock notebook dashboard api load-vectors etl replay drift-check retrain publish-model up down docker-build docker-train db-up db-down db-psql

data:            ## download + clean + split the dataset
	$(PY) -m tickettriage.data

embed:           ## embed every split with the backend chosen in .env
	$(PY) -m tickettriage.embeddings

train:           ## train and evaluate the baseline classifier
	$(PY) -m tickettriage.train

all: data embed train

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

notebook:        ## open the step-by-step exploration notebook
	$(PY) -m jupyterlab notebooks/

dashboard:       ## local data + model explorer in the browser
	$(PY) -m streamlit run dashboard/app.py

api:             ## run the prediction API locally (http://localhost:8000/docs)
	$(PY) -m uvicorn --factory tickettriage.api.app:create_app --reload

load-vectors:    ## load the dataset's vectors into Postgres (ops.samples)
	$(PY) -m tickettriage.load_vectors $(ARGS)

etl:             ## load new predictions from ops into the warehouse (dw star schema)
	$(PY) -m tickettriage.warehouse $(ARGS)

replay:          ## send stream/future tickets through the running api with growing drift
	$(PY) -m tickettriage.replay $(ARGS)

drift-check:     ## ETL, reference for the current model, PSI + trigger for batches with new traffic
	$(PY) -m tickettriage.monitoring $(ARGS)

retrain:         ## only if the newest batch says retrain: select, label, train, gate, promote, reload
	$(PY) -m tickettriage.retrain --only-if-triggered $(ARGS)

publish-model:   ## upload the trained model to S3 (needs S3_BUCKET in .env)
	$(PY) -m tickettriage.model_store publish

up:              ## start database + api in Docker
	docker compose up -d --build

down:
	docker compose down

check-bedrock:   ## smoke-test Bedrock access (embeddings; add --judge for an LLM)
	$(PY) -m tickettriage.check_bedrock

docker-build:
	docker build -f docker/Dockerfile.train -t tickettriage-train:dev .

# Mounts data/ and artifacts/ so results land on your machine.
# Mounts ~/.aws read-only so the container can reach Bedrock if EMBEDDING_BACKEND=bedrock.
docker-train: docker-build
	docker run --rm --env-file .env \
	  -v "$(CURDIR)/data:/app/data" -v "$(CURDIR)/artifacts:/app/artifacts" \
	  -v "$(HOME)/.aws:/root/.aws:ro" \
	  tickettriage-train:dev

db-up:
	docker compose up -d db

db-down:
	docker compose down

db-psql:
# 	docker compose exec db psql -U $${POSTGRES_USER:-tickettriage} -d $${POSTGRES_DB:-tickettriage}
	docker compose exec db sh -c "psql -U $$POSTGRES_USER -d $$POSTGRES_DB"
