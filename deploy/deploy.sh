#!/usr/bin/env bash
# Runs ON the EC2 instance as root. CI starts it through AWS Systems Manager (no SSH):
#   AWS_REGION=... BUCKET=... IMAGE=<ecr-uri>:<tag> bash deploy.sh
# Re-running it with an older IMAGE tag is the rollback.
#
#   1. wait for k3s          2. manifests + data from S3     3. image from ECR
#   4. Secret from SSM       5. apply manifests, wait         6. first deploy: training vectors
#   7. back up the model registry to S3
set -euo pipefail
export HOME="${HOME:-/root}"
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml

: "${AWS_REGION:?AWS_REGION is required}"
: "${BUCKET:?BUCKET is required}"
: "${IMAGE:?IMAGE is required}"

K="k3s kubectl"
NS=tickettriage
WORK=/opt/tickettriage/deploy
DATA=/mnt/tickettriage/data
ARTIFACTS=/mnt/tickettriage/artifacts

echo "== 1. waiting for k3s"
for _ in $(seq 1 60); do $K get nodes >/dev/null 2>&1 && break; sleep 5; done
$K get nodes

echo "== 2. manifests and data from s3://${BUCKET}"
rm -rf "$WORK" && mkdir -p "$WORK"
aws s3 sync "s3://${BUCKET}/deploy/" "$WORK" --region "$AWS_REGION" --only-show-errors
aws s3 sync "s3://${BUCKET}/data/" "$DATA" --region "$AWS_REGION" --only-show-errors
if [ -z "$(ls -A "$ARTIFACTS" 2>/dev/null)" ]; then
  echo "   first deploy: model registry from S3"
  aws s3 sync "s3://${BUCKET}/artifacts/" "$ARTIFACTS" --region "$AWS_REGION" --only-show-errors
fi
chown -R 10001:10001 "$ARTIFACTS"     # the retrain job (uid 10001) writes the registry

echo "== 3. image ${IMAGE}"
TOKEN="$(aws ecr get-login-password --region "$AWS_REGION")"
k3s ctr -n k8s.io images pull --user "AWS:${TOKEN}" "$IMAGE" >/dev/null
unset TOKEN

echo "== 4. secret from SSM Parameter Store"
param() {
  aws ssm get-parameter --name "$1" --with-decryption --region "$AWS_REGION" \
    --query Parameter.Value --output text
}
$K apply -f "$WORK/k8s/namespace.yaml"
ENVFILE="$(mktemp)"; chmod 600 "$ENVFILE"
{ echo "POSTGRES_PASSWORD=$(param /tickettriage/postgres_password)"
  echo "API_KEY=$(param /tickettriage/api_key)"; } > "$ENVFILE"
$K -n "$NS" create secret generic tickettriage-secrets --from-env-file="$ENVFILE" \
  --dry-run=client -o yaml | $K apply -f -
rm -f "$ENVFILE"

echo "== 5. manifests (image ${IMAGE})"
sed -i -e "s|IMAGE_NAME_PLACEHOLDER|${IMAGE%:*}|" -e "s|IMAGE_TAG_PLACEHOLDER|${IMAGE##*:}|" \
  "$WORK/k8s-aws/kustomization.yaml"
$K apply -k "$WORK/k8s-aws"
$K -n "$NS" rollout status statefulset/postgres --timeout=300s
$K -n "$NS" rollout status deployment/api --timeout=600s

echo "== 6. training vectors (first deploy only)"
if ! $K -n "$NS" get job load-vectors-initial >/dev/null 2>&1; then
  $K -n "$NS" create job --from=cronjob/load-vectors load-vectors-initial
  $K -n "$NS" wait --for=condition=complete job/load-vectors-initial --timeout=900s
  $K -n "$NS" logs job/load-vectors-initial --tail=7
fi

echo "== 7. model registry backup -> s3://${BUCKET}/artifacts"
aws s3 sync "$ARTIFACTS" "s3://${BUCKET}/artifacts" --region "$AWS_REGION" --only-show-errors
k3s crictl rmi --prune >/dev/null 2>&1 || true      # free the disk from old images

echo "== deployed"
$K -n "$NS" get pods,cronjobs
curl -fsS http://127.0.0.1:30080/model && echo
