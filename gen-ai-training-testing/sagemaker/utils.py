"""Helpers for pipeline.py: AWS context, FSx for Lustre detection, Hugging Face model snapshots in S3, and the
SageMaker training image in ECR. Adapted from the distributed-training-pipeline example in amazon-sagemaker-examples.
"""
import base64
import hashlib
import os
import re
import subprocess
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # gen-ai-training-testing
CONTAINERS = ROOT / "containers"

# Python environment the framework image's packages live in (Dockerfile.sagemaker PYTHON build arg)
FRAMEWORK_PYTHON = {"nemo2": "/opt/venv/bin/python"}


def log(msg):
    print(f"[pipeline] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# AWS context
# ---------------------------------------------------------------------------------------------------------------------

def region() -> str:
    """AWS_REGION / AWS_DEFAULT_REGION / the AWS config, else the EC2 instance's region (IMDSv2)."""
    r = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or boto3.session.Session().region_name
    if not r:
        tok = urllib.request.urlopen(urllib.request.Request(
            "http://169.254.169.254/latest/api/token", method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"}), timeout=3).read().decode()
        r = urllib.request.urlopen(urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/placement/region",
            headers={"X-aws-ec2-metadata-token": tok}), timeout=3).read().decode()
    os.environ.setdefault("AWS_DEFAULT_REGION", r)
    return r


def role_arn(session) -> str:
    """$desktop_role_arn (desktop CloudFormation stack), else the IAM role of the current credentials."""
    arn = os.environ.get("desktop_role_arn") or os.environ.get("DESKTOP_ROLE_ARN")
    if arn:
        return arn
    caller = session.client("sts").get_caller_identity()["Arn"]
    if ":assumed-role/" not in caller:
        raise RuntimeError(f"cannot derive an IAM role from {caller}; pass --role or set desktop_role_arn")
    prefix, rest = caller.split(":assumed-role/", 1)
    return prefix.replace(":sts:", ":iam:") + ":role/" + rest.split("/", 1)[0]


def git_commit(path: Path) -> str:
    """Short commit of the repo, with -dirty if `path` has uncommitted changes (the staged code is the working tree)."""
    try:
        commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain", "--", "."], text=True).strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return ""


# ---------------------------------------------------------------------------------------------------------------------
# FSx for Lustre: used when the desktop mounts one (its data repository is assumed to be linked to the S3 bucket, so
# s3://<bucket>/<path> is /<mount name>/<path> on the file system), else S3
# ---------------------------------------------------------------------------------------------------------------------

def detect_fsx(session):
    """{'file_system_id', 'mount_name', 'subnets', 'security_group_ids'} of the FSx for Lustre file system mounted on
    this machine (df shows <ip>@tcp:/<mount name>), or None."""
    df = subprocess.run(["df", "-P"], capture_output=True, text=True).stdout
    mounts = re.findall(r"^\S+@tcp:/(\w+)\s", df, re.M)
    if not mounts:
        return None
    fsx = session.client("fsx")
    for page in fsx.get_paginator("describe_file_systems").paginate():
        for fs in page["FileSystems"]:
            mount_name = fs.get("LustreConfiguration", {}).get("MountName")
            if mount_name in mounts:
                enis = session.client("ec2").describe_network_interfaces(
                    NetworkInterfaceIds=fs["NetworkInterfaceIds"][:1])["NetworkInterfaces"]
                return {"file_system_id": fs["FileSystemId"], "mount_name": mount_name,
                        "subnets": sorted(set(fs["SubnetIds"])),
                        "security_group_ids": sorted({g["GroupId"] for g in enis[0]["Groups"]})}
    log(f"FSx for Lustre mount(s) {mounts} not found in this account/region; using S3")
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Hugging Face models: snapshots stored in S3 in the Hugging Face hub cache layout
#   s3://<bucket>/<prefix>/huggingface/hub/models--<org>--<name>/{refs/main, snapshots/<revision>/...}
# so a job copies them into $HF_HOME/hub and the training scripts load the same model ids as locally.
# ---------------------------------------------------------------------------------------------------------------------

def hub_folder(model_id: str) -> str:
    return "models--" + model_id.replace("/", "--")


def models_of(spec: dict) -> list:
    """[{'model', 'revision'}] from pipeline.yaml's huggingface: {model, revision} or {models: [...]}"""
    if not spec:
        return []
    models = spec.get("models") or ([{"model": spec["model"], "revision": spec.get("revision")}] if spec.get("model") else [])
    for m in models:
        assert m.get("model") and m.get("revision"), f"huggingface model and revision are required: {m}"
    return models


def _hf_token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    f = Path.home() / ".hf_token"
    return f.read_text().strip() if f.is_file() else None


def _local_snapshot(model_id, revision, cache_dirs):
    from huggingface_hub import snapshot_download
    for d in cache_dirs:
        if d and (Path(d) / hub_folder(model_id) / "snapshots" / revision).is_dir():
            try:
                return snapshot_download(model_id, revision=revision, cache_dir=str(d), local_files_only=True)
            except Exception as e:
                log(f"{model_id}@{revision[:8]} in {d} is incomplete ({type(e).__name__}); not using it")
    return None


def snapshot_models_to_s3(session, models: list, bucket: str, prefix: str, cache_dirs: list) -> str:
    """Upload each model's snapshot (from a local Hugging Face cache if it is there, else downloaded) to the hub-layout
    S3 prefix, once per revision. Returns s3://<bucket>/<prefix>/huggingface/hub."""
    from boto3.s3.transfer import TransferConfig
    s3 = session.client("s3")
    hub_prefix = f"{prefix}/huggingface/hub"
    for m in models:
        model_id, revision = m["model"], m["revision"]
        folder = f"{hub_prefix}/{hub_folder(model_id)}"
        marker = f"{folder}/.uploaded-{revision}"
        try:
            s3.head_object(Bucket=bucket, Key=marker)
            log(f"{model_id}@{revision[:8]} already in s3://{bucket}/{folder}")
            continue
        except ClientError:
            pass
        with tempfile.TemporaryDirectory(prefix="hf-snapshot-") as tmp:
            path = _local_snapshot(model_id, revision, cache_dirs)
            if path is None:
                from huggingface_hub import snapshot_download
                log(f"downloading {model_id}@{revision[:8]} from the Hugging Face Hub")
                path = snapshot_download(model_id, revision=revision, cache_dir=tmp, token=_hf_token(),
                                         ignore_patterns=["*.msgpack", "*.h5", "*.ot"])
            files = [p for p in Path(path).rglob("*") if p.is_file()]
            total = sum(p.stat().st_size for p in files)
            log(f"uploading {model_id}@{revision[:8]} ({len(files)} files, {total / 2**30:.1f} GiB) to s3://{bucket}/{folder}")
            cfg = TransferConfig(multipart_chunksize=64 * 2**20, max_concurrency=8)

            def put(p):
                s3.upload_file(str(p), bucket, f"{folder}/snapshots/{revision}/{p.relative_to(path)}", Config=cfg)
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(put, files))
        s3.put_object(Bucket=bucket, Key=f"{folder}/refs/main", Body=revision.encode())
        s3.put_object(Bucket=bucket, Key=marker, Body=b"")
    return f"s3://{bucket}/{hub_prefix}"


# ---------------------------------------------------------------------------------------------------------------------
# Training image: containers/Dockerfile.<framework> + containers/Dockerfile.sagemaker, pushed to ECR as
# gen-ai-training-<framework>:<hash of the two Dockerfiles>; skipped if that tag is already in ECR.
# ---------------------------------------------------------------------------------------------------------------------

def _run(cmd, logfile, **kw):
    with open(logfile, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, **kw)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd[:3])} ... failed (exit {r.returncode}); see {logfile}")


def ensure_image(session, framework: str, logfile: Path, force_build: bool = False, push: bool = True) -> str:
    """ECR URI of the framework's SageMaker image, built and pushed if ECR does not have it (push=False: built
    locally only, for pipeline.py run --local)."""
    dockerfile = CONTAINERS / f"Dockerfile.{framework}"
    sm_dockerfile = CONTAINERS / "Dockerfile.sagemaker"
    tag = hashlib.sha256(dockerfile.read_bytes() + sm_dockerfile.read_bytes()).hexdigest()[:12]
    account = session.client("sts").get_caller_identity()["Account"]
    registry = f"{account}.dkr.ecr.{session.region_name}.amazonaws.com"
    repo = f"gen-ai-training-{framework}"
    uri = f"{registry}/{repo}:{tag}"
    ecr = session.client("ecr")
    try:
        ecr.describe_repositories(repositoryNames=[repo])
    except ecr.exceptions.RepositoryNotFoundException:
        log(f"creating ECR repository {repo}")
        ecr.create_repository(repositoryName=repo)
    if not push and not force_build and subprocess.run(["docker", "image", "inspect", uri], capture_output=True).returncode == 0:
        return uri
    if push and not force_build:
        try:
            ecr.describe_images(repositoryName=repo, imageIds=[{"imageTag": tag}])
            log(f"image {repo}:{tag} already in ECR")
            return uri
        except ecr.exceptions.ImageNotFoundException:
            pass
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as ctx:  # the Dockerfiles copy nothing from the build context
        log(f"building {framework}:latest ({dockerfile.name}); log: {logfile}")
        _run(["docker", "buildx", "build", "--output", "type=docker", "-t", f"{framework}:latest", "-f", str(dockerfile), ctx], logfile)
        log(f"building {repo}:{tag} ({sm_dockerfile.name} on {framework}:latest)")
        args = ["--build-arg", f"BASE_IMAGE={framework}:latest"]
        if framework in FRAMEWORK_PYTHON:
            args += ["--build-arg", f"PYTHON={FRAMEWORK_PYTHON[framework]}"]
        _run(["docker", "buildx", "build", "--output", "type=docker", *args, "-t", uri, "-f", str(sm_dockerfile), ctx], logfile)
    if not push:
        return uri
    auth = ecr.get_authorization_token()["authorizationData"][0]
    password = base64.b64decode(auth["authorizationToken"]).decode().split(":", 1)[1]
    with open(logfile, "a") as f:
        subprocess.run(["docker", "login", "--username", "AWS", "--password-stdin", registry], input=password,
                       text=True, stdout=f, stderr=subprocess.STDOUT, check=True)
    log(f"pushing {repo}:{tag} to ECR (first push of an image takes a while)")
    _run(["docker", "push", uri], logfile)
    return uri
