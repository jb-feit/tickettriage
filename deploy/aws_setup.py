"""Create, inspect and remove the AWS resources of TicketTriage (one region, one instance).

    python deploy/aws_setup.py plan            # what would be created (no changes)
    python deploy/aws_setup.py setup           # create everything that is missing (idempotent)
    python deploy/aws_setup.py status          # what exists, instance state
    python deploy/aws_setup.py github-vars     # the repository variables for the CI deploy job
    python deploy/aws_setup.py start | stop    # start / stop the instance (stop when idle!)
    python deploy/aws_setup.py instance-id     # for scripts (make aws-shell, make aws-api)
    python deploy/aws_setup.py bucket          # for scripts (make aws-upload)
    python deploy/aws_setup.py teardown --yes  # delete everything again (after grading)

Uses the AWS credentials and region configured on this machine (aws configure).

What gets created, and why it is safe:
  S3 bucket         private (public access blocked), versioned, encrypted: data files, the model
                    registry backup and the deploy files
  ECR repository    the api/jobs image, scanned on push, only the last 10 images kept
  SSM parameters    database password and API key (SecureString), generated here, never in Git
  EC2 role          SSM access, read/write on this one bucket, pull from ECR, read the two
                    parameters. Nothing else.
  GitHub OIDC +     GitHub Actions gets short-lived credentials (no stored keys), only for this
  deploy role       repository's main branch, and may only push this image, upload deploy
                    files and run a command on this one instance
  security group    NO inbound rules: no SSH, no open ports. Access only through SSM.
  EC2 instance      Amazon Linux 2023, m7i-flex.large (free-tier eligible, 8 GB), encrypted 30 GB
                    disk, IMDSv2 only; the user data installs k3s
"""

from __future__ import annotations

import argparse
import json
import re
import secrets
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "tickettriage"
INSTANCE_TYPE = "m7i-flex.large"
DISK_GB = 30
AMI_PARAMETER = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
GITHUB_OIDC_URL = "token.actions.githubusercontent.com"
GITHUB_THUMBPRINT = "6938fd4d98bab03faadb97b34396831e3780aea1"
PARAM_PASSWORD = f"/{PROJECT}/postgres_password"
PARAM_API_KEY = f"/{PROJECT}/api_key"
INSTANCE_ROLE = f"{PROJECT}-ec2"
DEPLOY_ROLE = f"{PROJECT}-github-deploy"
SECURITY_GROUP = f"{PROJECT}-sg"
ECR_REPO = PROJECT
TAGS = [{"Key": "Project", "Value": PROJECT}]


# --- names and policies: pure functions (tested without AWS) -----------------------------------
@dataclass(frozen=True)
class Names:
    account: str
    region: str
    repo: str  # GitHub "owner/name"

    @property
    def bucket(self) -> str:
        return f"{PROJECT}-{self.account}-{self.region}"

    @property
    def oidc_arn(self) -> str:
        return f"arn:aws:iam::{self.account}:oidc-provider/{GITHUB_OIDC_URL}"

    @property
    def ecr_arn(self) -> str:
        return f"arn:aws:ecr:{self.region}:{self.account}:repository/{ECR_REPO}"


def ec2_trust_policy() -> dict:
    return {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"},
        "Action": "sts:AssumeRole"}]}


def instance_policy(n: Names) -> dict:
    """The instance may: use this bucket, read the two parameters. (SSM agent + ECR pull come
    from the AWS managed policies attached next to it.)"""
    return {"Version": "2012-10-17", "Statement": [
        {"Sid": "ListBucket", "Effect": "Allow", "Action": "s3:ListBucket",
         "Resource": f"arn:aws:s3:::{n.bucket}"},
        {"Sid": "ReadWriteObjects", "Effect": "Allow",
         "Action": ["s3:GetObject", "s3:PutObject"],
         "Resource": f"arn:aws:s3:::{n.bucket}/*"},
        {"Sid": "ReadSecrets", "Effect": "Allow", "Action": ["ssm:GetParameter"],
         "Resource": f"arn:aws:ssm:{n.region}:{n.account}:parameter/{PROJECT}/*"},
        {"Sid": "DecryptSecrets", "Effect": "Allow", "Action": "kms:Decrypt", "Resource": "*",
         "Condition": {"StringEquals": {"kms:ViaService": f"ssm.{n.region}.amazonaws.com"}}},
    ]}


def github_trust_policy(n: Names) -> dict:
    """Only GitHub Actions runs of this repository's main branch may assume the deploy role."""
    return {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow",
        "Principal": {"Federated": n.oidc_arn},
        "Action": "sts:AssumeRoleWithWebIdentity",
        "Condition": {
            "StringEquals": {f"{GITHUB_OIDC_URL}:aud": "sts.amazonaws.com",
                             f"{GITHUB_OIDC_URL}:sub": f"repo:{n.repo}:ref:refs/heads/main"},
        }}]}


def deploy_policy(n: Names, instance_id: str) -> dict:
    """CI may: push this one image, write deploy files, run a command on this one instance."""
    return {"Version": "2012-10-17", "Statement": [
        {"Sid": "EcrLogin", "Effect": "Allow", "Action": "ecr:GetAuthorizationToken",
         "Resource": "*"},
        {"Sid": "EcrPush", "Effect": "Allow", "Resource": n.ecr_arn, "Action": [
            "ecr:BatchCheckLayerAvailability", "ecr:InitiateLayerUpload",
            "ecr:UploadLayerPart", "ecr:CompleteLayerUpload", "ecr:PutImage",
            "ecr:BatchGetImage"]},
        {"Sid": "DeployFiles", "Effect": "Allow",
         "Action": ["s3:PutObject", "s3:GetObject", "s3:DeleteObject"],
         "Resource": f"arn:aws:s3:::{n.bucket}/deploy/*"},
        {"Sid": "ListDeployFiles", "Effect": "Allow", "Action": "s3:ListBucket",
         "Resource": f"arn:aws:s3:::{n.bucket}",
         "Condition": {"StringLike": {"s3:prefix": ["deploy/*"]}}},
        {"Sid": "RunDeployOnInstance", "Effect": "Allow", "Action": "ssm:SendCommand",
         "Resource": [f"arn:aws:ec2:{n.region}:{n.account}:instance/{instance_id}",
                      f"arn:aws:ssm:{n.region}::document/AWS-RunShellScript"]},
        {"Sid": "ReadCommandResult", "Effect": "Allow",
         "Action": ["ssm:GetCommandInvocation", "ssm:ListCommandInvocations"],
         "Resource": "*"},
    ]}


def user_data(n: Names) -> str:
    text = (ROOT / "deploy" / "ec2-user-data.sh").read_text()
    return text.replace("__BUCKET__", n.bucket).replace("__REGION__", n.region)


def github_repo() -> str:
    """owner/name of the 'origin' remote."""
    url = subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True, text=True,
                         cwd=ROOT, check=True).stdout.strip()
    m = re.search(r"github\.com[:/](.+?)(\.git)?$", url)
    if not m:
        sys.exit(f"origin is not a GitHub repository: {url}")
    return m.group(1)


# --- AWS --------------------------------------------------------------------------------------
class Aws:
    def __init__(self) -> None:
        import boto3

        self.session = boto3.session.Session()
        self.region = self.session.region_name
        if not self.region:
            sys.exit("No AWS region configured (aws configure).")
        account = self.session.client("sts").get_caller_identity()["Account"]
        self.n = Names(account, self.region, github_repo())

    def c(self, name):
        return self.session.client(name)

    # each find_* returns the existing resource or None, so plan/status/setup share them
    def find_bucket(self):
        try:
            self.c("s3").head_bucket(Bucket=self.n.bucket)
            return self.n.bucket
        except Exception:  # noqa: BLE001
            return None

    def find_ecr(self):
        try:
            return self.c("ecr").describe_repositories(
                repositoryNames=[ECR_REPO])["repositories"][0]["repositoryUri"]
        except Exception:  # noqa: BLE001
            return None

    def find_param(self, name):
        try:
            self.c("ssm").get_parameter(Name=name)
            return name
        except Exception:  # noqa: BLE001
            return None

    def find_role(self, name):
        try:
            return self.c("iam").get_role(RoleName=name)["Role"]["Arn"]
        except Exception:  # noqa: BLE001
            return None

    def find_oidc(self):
        arns = [p["Arn"] for p in self.c("iam").list_open_id_connect_providers()
                ["OpenIDConnectProviderList"]]
        return self.n.oidc_arn if self.n.oidc_arn in arns else None

    def default_vpc(self):
        vpcs = self.c("ec2").describe_vpcs(
            Filters=[{"Name": "isDefault", "Values": ["true"]}])["Vpcs"]
        if not vpcs:
            sys.exit("This region has no default VPC. Create one: aws ec2 create-default-vpc")
        return vpcs[0]["VpcId"]

    def find_sg(self):
        groups = self.c("ec2").describe_security_groups(
            Filters=[{"Name": "group-name", "Values": [SECURITY_GROUP]}])["SecurityGroups"]
        return groups[0]["GroupId"] if groups else None

    def find_instance(self):
        res = self.c("ec2").describe_instances(Filters=[
            {"Name": "tag:Name", "Values": [PROJECT]},
            {"Name": "instance-state-name",
             "Values": ["pending", "running", "stopping", "stopped"]}])["Reservations"]
        inst = [i for r in res for i in r["Instances"]]
        return inst[0] if inst else None

    # --- create -------------------------------------------------------------------------------
    def create_bucket(self):
        s3 = self.c("s3")
        kw = {"Bucket": self.n.bucket}
        if self.region != "us-east-1":
            kw["CreateBucketConfiguration"] = {"LocationConstraint": self.region}
        s3.create_bucket(**kw)
        s3.put_public_access_block(Bucket=self.n.bucket, PublicAccessBlockConfiguration={
            "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True})
        s3.put_bucket_versioning(Bucket=self.n.bucket,
                                 VersioningConfiguration={"Status": "Enabled"})
        s3.put_bucket_lifecycle_configuration(Bucket=self.n.bucket, LifecycleConfiguration={
            "Rules": [{"ID": "old-versions", "Status": "Enabled", "Filter": {},
                       "NoncurrentVersionExpiration": {"NoncurrentDays": 30}}]})
        s3.put_bucket_tagging(Bucket=self.n.bucket, Tagging={"TagSet": TAGS})

    def create_ecr(self):
        ecr = self.c("ecr")
        ecr.create_repository(repositoryName=ECR_REPO, tags=TAGS,
                              imageScanningConfiguration={"scanOnPush": True})
        ecr.put_lifecycle_policy(repositoryName=ECR_REPO, lifecyclePolicyText=json.dumps({
            "rules": [{"rulePriority": 1, "description": "keep the last 10 images",
                       "selection": {"tagStatus": "any", "countType": "imageCountMoreThan",
                                     "countNumber": 10},
                       "action": {"type": "expire"}}]}))

    def create_param(self, name, description):
        self.c("ssm").put_parameter(Name=name, Description=description, Type="SecureString",
                                    Value=secrets.token_urlsafe(24), Tags=TAGS)

    def create_instance_role(self):
        iam = self.c("iam")
        iam.create_role(RoleName=INSTANCE_ROLE, Tags=TAGS,
                        AssumeRolePolicyDocument=json.dumps(ec2_trust_policy()),
                        Description="TicketTriage EC2 instance: SSM, its bucket, ECR pull")
        for arn in ("arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore",
                    "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly"):
            iam.attach_role_policy(RoleName=INSTANCE_ROLE, PolicyArn=arn)
        iam.put_role_policy(RoleName=INSTANCE_ROLE, PolicyName=f"{PROJECT}-instance",
                            PolicyDocument=json.dumps(instance_policy(self.n)))
        iam.create_instance_profile(InstanceProfileName=INSTANCE_ROLE)
        iam.add_role_to_instance_profile(InstanceProfileName=INSTANCE_ROLE,
                                         RoleName=INSTANCE_ROLE)

    def create_sg(self):
        ec2 = self.c("ec2")
        sg = ec2.create_security_group(
            GroupName=SECURITY_GROUP, VpcId=self.default_vpc(),
            Description="TicketTriage: no inbound rules, access only through SSM",
            TagSpecifications=[{"ResourceType": "security-group", "Tags": TAGS}])["GroupId"]
        return sg  # a new group has no inbound rules and allows all outbound: what we want

    def create_instance(self, sg_id):
        ec2 = self.c("ec2")
        ami = self.c("ssm").get_parameter(Name=AMI_PARAMETER)["Parameter"]["Value"]
        for attempt in range(12):  # a fresh instance profile needs a few seconds to propagate
            try:
                return ec2.run_instances(
                    ImageId=ami, InstanceType=INSTANCE_TYPE, MinCount=1, MaxCount=1,
                    IamInstanceProfile={"Name": INSTANCE_ROLE}, SecurityGroupIds=[sg_id],
                    UserData=user_data(self.n),
                    MetadataOptions={"HttpTokens": "required", "HttpEndpoint": "enabled",
                                     "HttpPutResponseHopLimit": 1},
                    BlockDeviceMappings=[{"DeviceName": "/dev/xvda", "Ebs": {
                        "VolumeSize": DISK_GB, "VolumeType": "gp3", "Encrypted": True,
                        "DeleteOnTermination": True}}],
                    TagSpecifications=[{"ResourceType": "instance",
                                        "Tags": TAGS + [{"Key": "Name", "Value": PROJECT}]}],
                )["Instances"][0]
            except Exception as err:  # noqa: BLE001
                if "instance profile" not in str(err).lower() or attempt == 11:
                    raise
                time.sleep(5)

    def create_oidc(self):
        self.c("iam").create_open_id_connect_provider(
            Url=f"https://{GITHUB_OIDC_URL}", ClientIDList=["sts.amazonaws.com"],
            ThumbprintList=[GITHUB_THUMBPRINT], Tags=TAGS)

    def create_deploy_role(self, instance_id):
        iam = self.c("iam")
        iam.create_role(RoleName=DEPLOY_ROLE, Tags=TAGS,
                        AssumeRolePolicyDocument=json.dumps(github_trust_policy(self.n)),
                        Description=f"GitHub Actions deploy for {self.n.repo} (main only)")
        self.put_deploy_policy(instance_id)

    def put_deploy_policy(self, instance_id):
        self.c("iam").put_role_policy(RoleName=DEPLOY_ROLE, PolicyName=f"{PROJECT}-deploy",
                                      PolicyDocument=json.dumps(
                                          deploy_policy(self.n, instance_id)))


# --- commands ---------------------------------------------------------------------------------
def inventory(a: Aws) -> list[tuple[str, str, str | None]]:
    inst = a.find_instance()
    return [
        ("S3 bucket", a.n.bucket, a.find_bucket()),
        ("ECR repository", ECR_REPO, a.find_ecr()),
        ("SSM parameter", PARAM_PASSWORD, a.find_param(PARAM_PASSWORD)),
        ("SSM parameter", PARAM_API_KEY, a.find_param(PARAM_API_KEY)),
        ("IAM role (instance)", INSTANCE_ROLE, a.find_role(INSTANCE_ROLE)),
        ("security group", SECURITY_GROUP, a.find_sg()),
        ("EC2 instance", f"{PROJECT} ({INSTANCE_TYPE})",
         None if inst is None else f"{inst['InstanceId']} {inst['State']['Name']}"),
        ("GitHub OIDC provider", GITHUB_OIDC_URL, a.find_oidc()),
        ("IAM role (deploy)", f"{DEPLOY_ROLE} -> repo:{a.n.repo}:main", a.find_role(DEPLOY_ROLE)),
    ]


def show(a: Aws, header: str) -> None:
    print(f"{header}  (account {a.n.account}, region {a.region}, repo {a.n.repo})")
    for kind, name, found in inventory(a):
        print(f"  {'exists ' if found else 'MISSING'}  {kind:<22} {name}")


def setup(a: Aws) -> None:
    def step(label, found, create):
        if found:
            print(f"  exists   {label}")
            return found
        print(f"  creating {label} ...", flush=True)
        return create() or True

    step(f"S3 bucket {a.n.bucket}", a.find_bucket(), a.create_bucket)
    step(f"ECR repository {ECR_REPO}", a.find_ecr(), a.create_ecr)
    step(PARAM_PASSWORD, a.find_param(PARAM_PASSWORD),
         lambda: a.create_param(PARAM_PASSWORD, "TicketTriage database password"))
    step(PARAM_API_KEY, a.find_param(PARAM_API_KEY),
         lambda: a.create_param(PARAM_API_KEY, "TicketTriage API key"))
    step(f"IAM role {INSTANCE_ROLE}", a.find_role(INSTANCE_ROLE), a.create_instance_role)
    sg = step(f"security group {SECURITY_GROUP}", a.find_sg(), a.create_sg)
    inst = a.find_instance()
    if inst is None:
        print(f"  creating EC2 instance ({INSTANCE_TYPE}) ...", flush=True)
        inst = a.create_instance(sg)
    else:
        print(f"  exists   EC2 instance {inst['InstanceId']} ({inst['State']['Name']})")
    step("GitHub OIDC provider", a.find_oidc(), a.create_oidc)
    if a.find_role(DEPLOY_ROLE):
        print(f"  exists   IAM role {DEPLOY_ROLE} (policy refreshed for this instance)")
        a.put_deploy_policy(inst["InstanceId"])
    else:
        print(f"  creating IAM role {DEPLOY_ROLE} ...", flush=True)
        a.create_deploy_role(inst["InstanceId"])
    print("\nDone. The instance installs k3s on its first boot (about 3 minutes).")
    github_vars(a)


def github_vars(a: Aws) -> None:
    inst = a.find_instance()
    role = a.find_role(DEPLOY_ROLE)
    print("\nGitHub -> repository Settings -> Secrets and variables -> Actions -> Variables:")
    print(f"  AWS_ROLE_ARN     = {role or '(run setup first)'}")
    print(f"  AWS_REGION       = {a.region}")
    print(f"  S3_BUCKET        = {a.n.bucket}")
    print(f"  EC2_INSTANCE_ID  = {inst['InstanceId'] if inst else '(run setup first)'}")


def instance_cmd(a: Aws, action: str) -> None:
    inst = a.find_instance()
    if inst is None:
        sys.exit("No instance. Run: python deploy/aws_setup.py setup")
    iid = inst["InstanceId"]
    if action == "instance-id":
        print(iid)
        return
    ec2 = a.c("ec2")
    if action == "start":
        ec2.start_instances(InstanceIds=[iid])
        ec2.get_waiter("instance_running").wait(InstanceIds=[iid])
    else:
        ec2.stop_instances(InstanceIds=[iid])
        ec2.get_waiter("instance_stopped").wait(InstanceIds=[iid])
    print(f"{iid}: {action}ed")


def teardown(a: Aws) -> None:
    ec2, iam = a.c("ec2"), a.c("iam")
    inst = a.find_instance()
    if inst:
        print(f"  terminating {inst['InstanceId']} ...", flush=True)
        ec2.terminate_instances(InstanceIds=[inst["InstanceId"]])
        ec2.get_waiter("instance_terminated").wait(InstanceIds=[inst["InstanceId"]])
    if (sg := a.find_sg()):
        print(f"  deleting security group {sg}")
        ec2.delete_security_group(GroupId=sg)
    if a.find_role(DEPLOY_ROLE):
        print(f"  deleting role {DEPLOY_ROLE}")
        for p in iam.list_role_policies(RoleName=DEPLOY_ROLE)["PolicyNames"]:
            iam.delete_role_policy(RoleName=DEPLOY_ROLE, PolicyName=p)
        iam.delete_role(RoleName=DEPLOY_ROLE)
    if a.find_oidc():
        print("  deleting GitHub OIDC provider")
        iam.delete_open_id_connect_provider(OpenIDConnectProviderArn=a.n.oidc_arn)
    if a.find_role(INSTANCE_ROLE):
        print(f"  deleting role + instance profile {INSTANCE_ROLE}")
        try:
            iam.remove_role_from_instance_profile(InstanceProfileName=INSTANCE_ROLE,
                                                  RoleName=INSTANCE_ROLE)
            iam.delete_instance_profile(InstanceProfileName=INSTANCE_ROLE)
        except Exception:  # noqa: BLE001
            pass
        for p in iam.list_attached_role_policies(RoleName=INSTANCE_ROLE)["AttachedPolicies"]:
            iam.detach_role_policy(RoleName=INSTANCE_ROLE, PolicyArn=p["PolicyArn"])
        for p in iam.list_role_policies(RoleName=INSTANCE_ROLE)["PolicyNames"]:
            iam.delete_role_policy(RoleName=INSTANCE_ROLE, PolicyName=p)
        iam.delete_role(RoleName=INSTANCE_ROLE)
    for name in (PARAM_PASSWORD, PARAM_API_KEY):
        if a.find_param(name):
            print(f"  deleting {name}")
            a.c("ssm").delete_parameter(Name=name)
    if a.find_ecr():
        print(f"  deleting ECR repository {ECR_REPO} (with its images)")
        a.c("ecr").delete_repository(repositoryName=ECR_REPO, force=True)
    if a.find_bucket():
        print(f"  emptying and deleting bucket {a.n.bucket}")
        bucket = a.session.resource("s3").Bucket(a.n.bucket)
        bucket.object_versions.delete()
        bucket.delete()
    print("Done. Also delete your laptop's access key when the project is over (IAM -> Users).")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["plan", "setup", "status", "github-vars", "start",
                                            "stop", "instance-id", "bucket", "teardown"])
    parser.add_argument("--yes", action="store_true", help="confirm teardown")
    args = parser.parse_args(argv)
    a = Aws()
    if args.command in ("plan", "status"):
        show(a, "Plan" if args.command == "plan" else "Status")
        if args.command == "plan":
            print("\nNothing was changed. Create the missing resources with: make aws-setup")
    elif args.command == "setup":
        setup(a)
    elif args.command == "bucket":
        print(a.n.bucket)
    elif args.command == "github-vars":
        github_vars(a)
    elif args.command in ("start", "stop", "instance-id"):
        instance_cmd(a, args.command)
    elif args.command == "teardown":
        if not args.yes:
            sys.exit("This deletes the instance, its database, the bucket and the images. "
                     "Re-run with --yes.")
        teardown(a)


if __name__ == "__main__":
    main()
