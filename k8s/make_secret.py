"""Print the Kubernetes Secret for TicketTriage, built from .env (never commit the output).

    python k8s/make_secret.py | kubectl apply -f -

Only the two secret values go in: POSTGRES_PASSWORD and API_KEY. Everything else is in the
ConfigMap (k8s/config.yaml). Kubernetes stores Secret values base64-encoded; that is encoding,
not encryption: access to Secrets is what RBAC restricts (k8s/rbac.yaml).
"""

from __future__ import annotations

import base64
import os
import sys

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def b64(value: str) -> str:
    return base64.b64encode(value.encode()).decode()


def main() -> None:
    password = os.getenv("POSTGRES_PASSWORD")
    if not password:
        sys.exit("POSTGRES_PASSWORD is not set (.env)")
    api_key = os.getenv("API_KEY", "")
    print(f"""apiVersion: v1
kind: Secret
metadata:
  name: tickettriage-secrets
  namespace: tickettriage
type: Opaque
data:
  POSTGRES_PASSWORD: {b64(password)}
  API_KEY: {b64(api_key)}""")


if __name__ == "__main__":
    main()
