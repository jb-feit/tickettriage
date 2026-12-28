"""The AWS policies stay least-privilege, and the deploy files fit together (no AWS needed)."""

import importlib.util
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("aws_setup", ROOT / "deploy" / "aws_setup.py")
aws_setup = importlib.util.module_from_spec(spec)
sys.modules["aws_setup"] = aws_setup          # dataclasses look their module up here
spec.loader.exec_module(aws_setup)

N = aws_setup.Names(account="123456789012", region="eu-north-1", repo="someone/tickettriage")


def statements(policy):
    return policy["Statement"]


def test_names():
    assert N.bucket == "tickettriage-123456789012-eu-north-1"
    assert N.oidc_arn.endswith("oidc-provider/token.actions.githubusercontent.com")


def test_github_can_only_deploy_from_this_repos_main_branch():
    cond = statements(aws_setup.github_trust_policy(N))[0]["Condition"]["StringEquals"]
    assert cond["token.actions.githubusercontent.com:sub"] == \
        "repo:someone/tickettriage:ref:refs/heads/main"
    assert cond["token.actions.githubusercontent.com:aud"] == "sts.amazonaws.com"


def test_deploy_role_is_limited_to_one_image_one_prefix_one_instance():
    policy = aws_setup.deploy_policy(N, "i-0abc")
    by_sid = {s["Sid"]: s for s in statements(policy)}
    assert by_sid["EcrPush"]["Resource"] == N.ecr_arn
    assert by_sid["DeployFiles"]["Resource"] == f"arn:aws:s3:::{N.bucket}/deploy/*"
    assert "arn:aws:ec2:eu-north-1:123456789012:instance/i-0abc" in \
        by_sid["RunDeployOnInstance"]["Resource"]
    # wildcards only where AWS offers no resource-level permission
    wild = {s["Sid"] for s in statements(policy) if s["Resource"] == "*"}
    assert wild == {"EcrLogin", "ReadCommandResult"}
    text = json.dumps(policy)
    assert "iam:" not in text and "ec2:" not in text.replace("arn:aws:ec2:", "")


def test_instance_role_only_touches_its_bucket_and_parameters():
    policy = aws_setup.instance_policy(N)
    resources = [s["Resource"] for s in statements(policy)]
    assert f"arn:aws:s3:::{N.bucket}" in resources
    assert f"arn:aws:s3:::{N.bucket}/*" in resources
    assert "arn:aws:ssm:eu-north-1:123456789012:parameter/tickettriage/*" in resources
    decrypt = next(s for s in statements(policy) if s["Sid"] == "DecryptSecrets")
    assert decrypt["Condition"]["StringEquals"]["kms:ViaService"] == "ssm.eu-north-1.amazonaws.com"


def test_user_data_gets_bucket_and_region_filled_in():
    text = aws_setup.user_data(N)
    assert "__BUCKET__" not in text and "__REGION__" not in text
    assert f"s3://{N.bucket}/artifacts" in text and "get.k3s.io" in text
    assert "chown -R 10001:10001 /mnt/tickettriage/artifacts" in text


def test_aws_overlay_only_swaps_the_image():
    overlay = yaml.safe_load((ROOT / "k8s-aws/kustomization.yaml").read_text())
    assert overlay["resources"] == ["../k8s"]
    (img,) = overlay["images"]
    assert img == {"name": "tickettriage-api", "newName": "IMAGE_NAME_PLACEHOLDER",
                   "newTag": "IMAGE_TAG_PLACEHOLDER"}
    deploy = (ROOT / "deploy/deploy.sh").read_text()
    assert "IMAGE_NAME_PLACEHOLDER" in deploy and "IMAGE_TAG_PLACEHOLDER" in deploy
    assert "k8s-aws" in deploy


def test_deploy_script_is_strict_and_keeps_secrets_out_of_files():
    deploy = (ROOT / "deploy/deploy.sh").read_text()
    assert "set -euo pipefail" in deploy
    assert "\r\n" not in (ROOT / "deploy/deploy.sh").read_bytes().decode()
    assert 'rm -f "$ENVFILE"' in deploy and "chmod 600" in deploy
