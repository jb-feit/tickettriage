# Uses the project's .venv if it exists (activated or not), otherwise `python` on PATH.
# Tools are started as `python -m <tool>`: no reliance on PATH or on .exe launchers
# (Windows Application Control can block freshly installed ones).
VENV_PY := $(firstword $(wildcard .venv/Scripts/python.exe .venv/bin/python))
ifeq ($(OS),Windows_NT)
# cmd.exe (used for recipes with pipes or quotes) reads "/Scripts" as a switch: use backslashes
VENV_PY := $(subst /,\,$(VENV_PY))
endif
PY ?= $(if $(VENV_PY),$(VENV_PY),python)
export PYTHONPATH := $(CURDIR)/src

# Extra arguments for any pipeline job: make retrain ARGS="--strategy novelty --budget 200"

.PHONY: data embed train all test lint notebook dashboard api load-vectors etl replay drift-check retrain loop k8s-up k8s-cluster k8s-image k8s-deploy k8s-load-vectors k8s-replay k8s-drift-check k8s-retrain k8s-status k8s-logs k8s-down aws-plan aws-setup aws-upload aws-status aws-start aws-stop aws-shell aws-api aws-teardown publish-model up down docker-build docker-train db-up db-down db-psql

data:            ## download + clean + split the dataset
	$(PY) -m tickettriage.data

embed:           ## embed every split with the local model (LOCAL_EMBED_MODEL)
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

loop:            ## unattended loop: ETL -> drift check -> retrain if needed (ARGS="--every 10")
	$(PY) -m tickettriage.loop $(ARGS)

publish-model:   ## upload the trained model to S3 (needs S3_BUCKET in .env)
	$(PY) -m tickettriage.model_store publish

up:              ## start database + api in Docker
	docker compose up -d --build

down:
	docker compose down

docker-build:
	docker build -f docker/Dockerfile.train -t tickettriage-train:dev .

# Mounts data/ and artifacts/ so results land on your machine.
docker-train: docker-build
	docker run --rm --env-file .env \
	  -v "$(CURDIR)/data:/app/data" -v "$(CURDIR)/artifacts:/app/artifacts" \
	  tickettriage-train:dev

db-up:
	docker compose up -d db

db-down:
	docker compose down

db-psql:
# 	docker compose exec db psql -U $${POSTGRES_USER:-tickettriage} -d $${POSTGRES_DB:-tickettriage}
	docker compose exec db sh -c "psql -U $$POSTGRES_USER -d $$POSTGRES_DB"

# --- Kubernetes (local k3d cluster "tickettriage"; api on http://127.0.0.1:8001) -------------
# First time:  make k8s-up            (cluster + image + secret + manifests + training vectors)
# Afterwards:  make k8s-replay, make k8s-status, make k8s-logs JOB=retrain, make k8s-down
K3D ?= k3d
KNS := kubectl -n tickettriage
STAMP = $(shell $(PY) -c "import time; print(int(time.time()))")

k8s-up: k8s-cluster k8s-image k8s-deploy k8s-load-vectors

k8s-cluster:     ## create the local cluster (mounts ./data and ./artifacts into the node)
	$(K3D) cluster create tickettriage --servers 1 --agents 0 	  --volume "$(CURDIR)/data:/mnt/tickettriage/data@server:0" 	  --volume "$(CURDIR)/artifacts:/mnt/tickettriage/artifacts@server:0" 	  --port "8001:30080@server:0" --k3s-arg "--disable=traefik@server:0" --wait

k8s-image:       ## build the api image and load it into the cluster (after code changes)
	docker build -f docker/Dockerfile.api -t tickettriage-api:local .
	$(K3D) image import tickettriage-api:local -c tickettriage

k8s-deploy:      ## secret from .env + all manifests, wait until database and api are ready
	kubectl apply -f k8s/namespace.yaml
	$(PY) k8s/make_secret.py | kubectl apply -f -
	kubectl apply -k k8s/
	$(KNS) rollout restart deployment/api
	$(KNS) rollout status statefulset/postgres --timeout=180s
	$(KNS) rollout status deployment/api --timeout=300s

k8s-load-vectors: ## one-off job: training vectors into the cluster database
	$(KNS) create job --from=cronjob/load-vectors load-vectors-$(STAMP)

k8s-replay:      ## one-off job: simulated drifted traffic through the cluster api
	$(KNS) create job --from=cronjob/replay replay-$(STAMP)

k8s-drift-check: ## run the drift-check CronJob now instead of waiting for its schedule
	$(KNS) create job --from=cronjob/drift-check drift-check-$(STAMP)

k8s-retrain:     ## run the retrain CronJob now (the guards still decide whether it retrains)
	$(KNS) create job --from=cronjob/retrain retrain-$(STAMP)

k8s-status:      ## pods, cronjobs and recent jobs
	$(KNS) get pods,cronjobs,jobs

k8s-logs:        ## logs of the newest job of one kind: make k8s-logs JOB=retrain
	$(PY) -c "import subprocess as s; n=[l for l in s.run(['kubectl','-n','tickettriage','get','jobs','--sort-by=.metadata.creationTimestamp','-o','name'],capture_output=True,text=True).stdout.split() if '/$(JOB)' in l]; print(s.run(['kubectl','-n','tickettriage','logs',n[-1]],capture_output=True,text=True).stdout if n else 'no job named $(JOB)*')"

k8s-down:        ## delete the cluster (and its database)
	$(K3D) cluster delete tickettriage

# --- AWS (k3s on one EC2 instance; resources created by deploy/aws_setup.py) ----------------
# First time:  make aws-plan, make aws-setup, make aws-upload, then set the GitHub variables it
# prints and push to main (CI builds the image and deploys). Access only through SSM.
AWS_SETUP := $(PY) deploy/aws_setup.py

aws-plan:        ## show which AWS resources exist / would be created (changes nothing)
	$(AWS_SETUP) plan

aws-setup:       ## create the missing AWS resources (bucket, ECR, secrets, roles, instance)
	$(AWS_SETUP) setup

aws-upload:      ## upload data/ and the model registry (artifacts/) to the S3 bucket
	aws s3 sync data s3://$(shell $(AWS_SETUP) bucket)/data --only-show-errors
	aws s3 sync artifacts s3://$(shell $(AWS_SETUP) bucket)/artifacts --only-show-errors

aws-status:      ## resources and instance state
	$(AWS_SETUP) status

aws-start:       ## start the instance (k3s and the CronJobs resume by themselves)
	$(AWS_SETUP) start

aws-stop:        ## stop the instance when you are not using it (disk and data are kept)
	$(AWS_SETUP) stop

aws-shell:       ## terminal on the instance through SSM (then: sudo k3s kubectl -n tickettriage get pods)
	aws ssm start-session --target $(shell $(AWS_SETUP) instance-id)

aws-api:         ## tunnel the cloud api to http://127.0.0.1:8002 through SSM (keep it open)
	aws ssm start-session --target $(shell $(AWS_SETUP) instance-id) --document-name AWS-StartPortForwardingSession --parameters "portNumber=30080,localPortNumber=8002"

aws-teardown:    ## delete every AWS resource of the project (asks for --yes)
	$(AWS_SETUP) teardown
