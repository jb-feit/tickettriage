"""The Kubernetes manifests keep their security properties (no cluster needed).

If someone edits k8s/*.yaml and drops a security setting, these tests fail in CI.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

K8S = Path(__file__).resolve().parents[1] / "k8s"


def docs():
    out = []
    for path in sorted(K8S.glob("*.yaml")):
        if path.name == "kustomization.yaml":
            continue
        out += [d for d in yaml.safe_load_all(path.read_text()) if d]
    return out


def pod_specs():
    """(name, pod spec, pod labels) for every workload: Deployment, StatefulSet, CronJob."""
    for d in docs():
        kind, name = d["kind"], d["metadata"]["name"]
        if kind in ("Deployment", "StatefulSet"):
            tpl = d["spec"]["template"]
        elif kind == "CronJob":
            tpl = d["spec"]["jobTemplate"]["spec"]["template"]
        else:
            continue
        yield name, tpl["spec"], tpl["metadata"].get("labels", {})


def test_kustomization_lists_every_manifest():
    listed = set(yaml.safe_load((K8S / "kustomization.yaml").read_text())["resources"])
    on_disk = {p.name for p in K8S.glob("*.yaml")} - {"kustomization.yaml"}
    assert listed == on_disk


def test_everything_is_in_the_tickettriage_namespace():
    for d in docs():
        if d["kind"] != "Namespace":
            assert d["metadata"]["namespace"] == "tickettriage", d["metadata"]["name"]


@pytest.mark.parametrize("name,spec,labels", list(pod_specs()), ids=lambda v: str(v)[:20])
def test_pods_are_hardened(name, spec, labels):
    assert spec["automountServiceAccountToken"] is False          # no Kubernetes API token
    assert spec["serviceAccountName"] in {"api", "jobs", "postgres"}
    assert spec["securityContext"]["runAsNonRoot"] is True
    for c in spec["containers"]:
        sc = c["securityContext"]
        assert sc["allowPrivilegeEscalation"] is False
        assert sc["capabilities"]["drop"] == ["ALL"]
        assert "memory" in c["resources"]["limits"], f"{name}: no memory limit"
        if c["image"].startswith("tickettriage-api"):
            assert sc["readOnlyRootFilesystem"] is True
        for ref in c.get("envFrom", []):                       # secrets only via the Secret
            assert set(ref) <= {"configMapRef", "secretRef"}


def test_only_db_clients_may_reach_postgres():
    policies = {d["metadata"]["name"]: d for d in docs() if d["kind"] == "NetworkPolicy"}
    deny = policies["default-deny-all"]["spec"]
    assert deny["podSelector"] == {} and set(deny["policyTypes"]) == {"Ingress", "Egress"}
    allow = policies["postgres-from-db-clients"]["spec"]["ingress"][0]["from"][0]
    assert allow["podSelector"]["matchLabels"] == {"db-access": "true"}
    # the workloads that need the database carry the label, postgres itself does not
    labels = {name: lab for name, _, lab in pod_specs()}
    assert labels["api"]["db-access"] == "true"
    assert all(labels[j]["db-access"] == "true"
               for j in ("drift-check", "retrain", "replay", "load-vectors"))
    assert "db-access" not in labels["postgres"]


def test_operator_role_cannot_read_secrets_or_change_rbac():
    role = next(d for d in docs() if d["kind"] == "Role" and d["metadata"]["name"] == "operator")
    resources = {r for rule in role["rules"] for r in rule["resources"]}
    assert "secrets" not in resources
    assert not resources & {"roles", "rolebindings", "clusterroles", "networkpolicies"}


def test_database_is_not_exposed_outside_the_cluster():
    svc = next(d for d in docs() if d["kind"] == "Service" and d["metadata"]["name"] == "postgres")
    assert svc["spec"]["type"] == "ClusterIP"


def test_loop_cronjobs_never_overlap_and_retrain_is_guarded():
    cron = {d["metadata"]["name"]: d for d in docs() if d["kind"] == "CronJob"}
    for name in ("drift-check", "retrain"):
        assert cron[name]["spec"]["concurrencyPolicy"] == "Forbid"
        assert not cron[name]["spec"].get("suspend", False)
    cmd = cron["retrain"]["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][0]
    assert "--only-if-triggered" in cmd["command"]
    assert cron["replay"]["spec"]["suspend"] is True        # simulated traffic only by hand


def test_make_secret_puts_only_the_two_secrets_in(monkeypatch):
    env = {"POSTGRES_PASSWORD": "pw-123", "API_KEY": "key-456", "PATH": ""}
    out = subprocess.run([sys.executable, str(K8S / "make_secret.py")], capture_output=True,
                         text=True, env=env, cwd=K8S, check=True).stdout
    secret = yaml.safe_load(out)
    assert secret["kind"] == "Secret" and set(secret["data"]) == {"POSTGRES_PASSWORD", "API_KEY"}
