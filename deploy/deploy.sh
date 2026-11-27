#!/usr/bin/env bash
# Runs ON the EC2 instance. CI starts it through AWS Systems Manager (no SSH needed):
#   AWS_REGION=... BUCKET=... IMAGE=<ecr-uri>:<tag> [EMBEDDING_BACKEND=local] bash deploy.sh
# Re-running it with an older IMAGE tag is the rollback.
set -euo pipefail
export HOME="${HOME:-/root}"

: "${AWS_REGION:?AWS_REGION is required}"
: "${BUCKET:?BUCKET is required}"
: "${IMAGE:?IMAGE is required}"
EMBEDDING_BACKEND="${EMBEDDING_BACKEND:-local}"

APP_DIR=/opt/tickettriage
mkdir -p "$APP_DIR"
cd "$APP_DIR"

param() {
  aws ssm get-parameter --name "$1" --with-decryption \
    --query Parameter.Value --output text --region "$AWS_REGION"
}

echo "== fetching compose file and secrets"
aws s3 cp "s3://${BUCKET}/deploy/docker-compose.prod.yml" docker-compose.yml \
  --region "$AWS_REGION" --only-show-errors
POSTGRES_PASSWORD="$(param /tickettriage/postgres_password)"
API_KEY="$(param /tickettriage/api_key 2>/dev/null || true)"   # optional

umask 077   # the .env file holds secrets: owner-only
cat > .env <<ENVFILE
IMAGE=${IMAGE}
POSTGRES_USER=tickettriage
POSTGRES_PASSWORD=${POSTGRES_PASSWORD}
POSTGRES_DB=tickettriage
POSTGRES_HOST=db
EMBEDDING_BACKEND=${EMBEDDING_BACKEND}
AWS_REGION=${AWS_REGION}
MODEL_SOURCE=s3
S3_BUCKET=${BUCKET}
API_KEY=${API_KEY}
ENVFILE

echo "== pulling ${IMAGE}"
aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "${IMAGE%%/*}"
docker compose pull api
docker compose up -d --remove-orphans

echo "== waiting for the api to become ready"
for _ in $(seq 1 40); do
  if curl -fsS http://localhost:8000/ready >/dev/null 2>&1; then
    echo "api is ready:"
    curl -fsS http://localhost:8000/model
    echo
    docker image prune -f >/dev/null
    exit 0
  fi
  sleep 3
done

echo "api did not become ready in time" >&2
docker compose logs --tail 80 api >&2
exit 1
