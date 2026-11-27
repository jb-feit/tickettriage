#!/bin/bash
# Paste into "User data" when launching the EC2 instance (Amazon Linux 2023, x86_64).
# Installs Docker and the Compose plugin. The AWS CLI and the SSM agent come preinstalled.
set -euxo pipefail

dnf install -y docker
systemctl enable --now docker

mkdir -p /usr/local/lib/docker/cli-plugins
curl -fsSL \
  https://github.com/docker/compose/releases/latest/download/docker-compose-linux-x86_64 \
  -o /usr/local/lib/docker/cli-plugins/docker-compose
chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
docker compose version
