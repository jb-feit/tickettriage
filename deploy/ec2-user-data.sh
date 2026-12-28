#!/bin/bash
# EC2 user data: runs once, on the first boot of the instance (Amazon Linux 2023, x86_64).
# deploy/aws_setup.py fills in __BUCKET__ and __REGION__. The SSM agent and the AWS CLI come
# preinstalled, so the instance is reachable through Systems Manager without SSH.
#
# Installs k3s (single-node Kubernetes, the same distribution as k3d locally), prepares the
# folders the manifests mount, and backs the model registry up to S3 every hour.
set -euxo pipefail

# k3s without Traefik (no ingress needed); kubeconfig readable by root only
curl -sfL https://get.k3s.io | INSTALL_K3S_EXEC="--disable=traefik --write-kubeconfig-mode 600" sh -

# the host folders the manifests mount (same paths as in the local k3d cluster)
mkdir -p /mnt/tickettriage/data /mnt/tickettriage/artifacts /opt/tickettriage
# the jobs run as uid 10001 and write the model registry
chown -R 10001:10001 /mnt/tickettriage/artifacts

# hourly backup of the model registry (retrained models, current.json) to S3
cat > /etc/systemd/system/tickettriage-backup.service <<'UNIT'
[Unit]
Description=Back up the TicketTriage model registry to S3
[Service]
Type=oneshot
ExecStart=/usr/bin/aws s3 sync /mnt/tickettriage/artifacts s3://__BUCKET__/artifacts --region __REGION__ --only-show-errors
UNIT
cat > /etc/systemd/system/tickettriage-backup.timer <<'UNIT'
[Unit]
Description=Hourly backup of the TicketTriage model registry
[Timer]
OnCalendar=hourly
Persistent=true
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now tickettriage-backup.timer

echo "user data done: $(k3s --version | head -1)"
