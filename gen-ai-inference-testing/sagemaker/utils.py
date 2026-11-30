"""Helpers for endpoint.py: AWS context, model snapshots in S3 and the SageMaker hosting image in ECR.

Model snapshots use the same S3 layout as gen-ai-training-testing/sagemaker (the Hugging Face hub cache layout under
s3://<bucket>/llm-training/huggingface/hub/), so a model uploaded for training is served without another copy, and a
model fine-tuned by a SageMaker training pipeline is served from its run's S3 work area.
"""
import base64
import hashlib
import os
import subprocess
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # gen-ai-inference-testing
CONTAINERS = ROOT / "containers"
HUB_PREFIX = "llm-training/huggingface/hub"   # shared with the training pipelines


def log(msg):
    print(f"[endpoint] {msg}", flush=True)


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


def session():
    return boto3.session.Session(region_name=region())


def bucket() -> str:
    b = os.environ.get("desktop_s3_bucket") or os.environ.get("DESKTOP_S3_BUCKET")
    if not b:
        raise SystemExit("no S3 bucket: set desktop_s3_bucket (desktop CloudFormation stack) or pass --s3_bucket")
    return b


def role_arn(sess) -> str:
    """$desktop_role_arn (desktop CloudFormation stack), else the IAM role of the current credentials."""
    arn = os.environ.get("desktop_role_arn") or os.environ.get("DESKTOP_ROLE_ARN")
    if arn:
        return arn
    caller = sess.client("sts").get_caller_identity()["Arn"]
    if ":assumed-role/" not in caller:
        raise RuntimeError(f"cannot derive an IAM role from {caller}; pass --role or set desktop_role_arn")
    prefix, rest = caller.split(":assumed-role/", 1)
    return prefix.replace(":sts:", ":iam:") + ":role/" + rest.split("/", 1)[0]


def git_commit(path: Path) -> str:
    try:
        commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain", "--", "."], text=True).strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return ""


# ---------------------------------------------------------------------------------------------------------------------
# Models in S3
# ---------------------------------------------------------------------------------------------------------------------

def hub_folder(model_id: str) -> str:
    return "models--" + model_id.replace("/", "--")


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


def _upload_dir(s3, path, bucket_name, prefix):
    from boto3.s3.transfer import TransferConfig
    files = [p for p in Path(path).rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    log(f"uploading {len(files)} files ({total / 2**30:.1f} GiB) to s3://{bucket_name}/{prefix}")
    cfg = TransferConfig(multipart_chunksize=64 * 2**20, max_concurrency=8)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda p: s3.upload_file(str(p), bucket_name, f"{prefix}/{p.relative_to(path)}", Config=cfg), files))


def hub_model_s3_uri(sess, model_id: str, revision: str, bucket_name: str, cache_dirs: list) -> str:
    """S3 prefix (ending in /) holding the files of model_id@revision, uploaded once per revision in the layout the
    training pipelines use; from a local Hugging Face cache if it is there, else downloaded."""
    s3 = sess.client("s3")
    folder = f"{HUB_PREFIX}/{hub_folder(model_id)}"
    snapshot = f"{folder}/snapshots/{revision}"
    try:
        s3.head_object(Bucket=bucket_name, Key=f"{folder}/.uploaded-{revision}")
        log(f"{model_id}@{revision[:8]} already in s3://{bucket_name}/{snapshot}/")
    except ClientError:
        with tempfile.TemporaryDirectory(prefix="hf-snapshot-") as tmp:
            path = _local_snapshot(model_id, revision, cache_dirs)
            if path is None:
                from huggingface_hub import snapshot_download
                log(f"downloading {model_id}@{revision[:8]} from the Hugging Face Hub")
                path = snapshot_download(model_id, revision=revision, cache_dir=tmp, token=_hf_token(),
                                         ignore_patterns=["*.msgpack", "*.h5", "*.ot", "original/*"])
            _upload_dir(s3, path, bucket_name, snapshot)
        s3.put_object(Bucket=bucket_name, Key=f"{folder}/refs/main", Body=revision.encode())
        s3.put_object(Bucket=bucket_name, Key=f"{folder}/.uploaded-{revision}", Body=b"")
    return f"s3://{bucket_name}/{snapshot}/"


def local_model_s3_uri(sess, path: Path, bucket_name: str, name: str) -> str:
    """Upload a local model directory (e.g. a merged fine-tuned model) to s3://<bucket>/llm-inference/models/<name>/."""
    prefix = f"llm-inference/models/{name}"
    _upload_dir(sess.client("s3"), path, bucket_name, prefix)
    return f"s3://{bucket_name}/{prefix}/"


def check_model_prefix(sess, uri: str):
    """The S3 prefix must hold a Hugging Face model (config.json and weights) at its top level, which SageMaker copies
    to /opt/ml/model."""
    b, _, key = uri[5:].partition("/")
    keys = {o["Key"][len(key):] for o in sess.client("s3").list_objects_v2(Bucket=b, Prefix=key, Delimiter="/")
            .get("Contents", [])}
    if "config.json" not in keys or not any(k.endswith(".safetensors") for k in keys):
        raise SystemExit(f"{uri} has no config.json and *.safetensors at its top level; point --model at the model "
                         f"directory (e.g. .../results/checkpoint-500.hf_model/)")


# ---------------------------------------------------------------------------------------------------------------------
# Hosting image: the server image (containers/<server>-<engine>-<device>/, built as launch.sh does) plus
# containers/sagemaker/Dockerfile with the server's run script, pushed to ECR as
# gen-ai-inference-<server>-<engine>-<device>:<hash of everything that goes into it>
# ---------------------------------------------------------------------------------------------------------------------

def image_inputs(server: str, engine: str, device: str):
    name = f"{server}-{engine}-{device}"
    base_dir = CONTAINERS / name
    run_script = ROOT / server / engine / "run.sh"
    layer = CONTAINERS / "sagemaker"
    for p in (base_dir, run_script, layer / "Dockerfile", layer / "sagemaker-serve"):
        if not p.exists():
            raise SystemExit(f"{p} not found: {server}/{engine}/{device} has no SageMaker hosting support yet")
    files = sorted(p for p in base_dir.rglob("*") if p.is_file()) + [run_script, layer / "Dockerfile", layer / "sagemaker-serve"]
    tag = hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()[:12]
    return name, base_dir, run_script, layer, tag


def _run(cmd, logfile, **kw):
    with open(logfile, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, **kw)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd[:3])} ... failed (exit {r.returncode}); see {logfile}")


def ensure_image(sess, server: str, engine: str, device: str, logfile: Path, push: bool = True,
                 force_build: bool = False) -> str:
    """ECR URI of the hosting image, built and pushed if ECR does not have its tag (push=False: built locally only,
    for endpoint.py deploy --local)."""
    name, base_dir, run_script, layer, tag = image_inputs(server, engine, device)
    account = sess.client("sts").get_caller_identity()["Account"]
    registry = f"{account}.dkr.ecr.{sess.region_name}.amazonaws.com"
    repo = f"gen-ai-inference-{name}"
    uri = f"{registry}/{repo}:{tag}"
    if not push and not force_build and subprocess.run(["docker", "image", "inspect", uri], capture_output=True).returncode == 0:
        return uri
    ecr = sess.client("ecr")
    if push:
        try:
            ecr.describe_repositories(repositoryNames=[repo])
        except ecr.exceptions.RepositoryNotFoundException:
            log(f"creating ECR repository {repo}")
            ecr.create_repository(repositoryName=repo)
        if not force_build:
            try:
                d = ecr.describe_images(repositoryName=repo, imageIds=[{"imageTag": tag}])["imageDetails"][0]
                if d.get("imageManifestMediaType") == "application/vnd.docker.distribution.manifest.v2+json":
                    log(f"image {repo}:{tag} already in ECR")
                    return uri
                log(f"image {repo}:{tag} in ECR has manifest type {d.get('imageManifestMediaType')}, which SageMaker "
                    f"hosting rejects; pushing it again")
            except ecr.exceptions.ImageNotFoundException:
                pass
    logfile.parent.mkdir(parents=True, exist_ok=True)
    base_image = f"{server}-{engine}:{device}"        # the name launch.sh uses
    log(f"building {base_image} ({base_dir.name}); log: {logfile}")
    _run(["docker", "buildx", "build", "--output", "type=docker", "-t", base_image, str(base_dir)], logfile)
    with tempfile.TemporaryDirectory() as ctx:
        import shutil
        shutil.copy2(run_script, Path(ctx) / "run.sh")
        shutil.copy2(layer / "sagemaker-serve", Path(ctx) / "sagemaker-serve")
        log(f"building {repo}:{tag} (SageMaker layer on {base_image})")
        build = ["docker", "buildx", "build", "--provenance=false", "--sbom=false",
                 "--build-arg", f"BASE_IMAGE={base_image}", "-f", str(layer / "Dockerfile")]
        _run(build + ["--output", "type=docker", "-t", uri, ctx], logfile)
        if not push:
            return uri
        auth = ecr.get_authorization_token()["authorizationData"][0]
        password = base64.b64decode(auth["authorizationToken"]).decode().split(":", 1)[1]
        with open(logfile, "a") as f:
            subprocess.run(["docker", "login", "--username", "AWS", "--password-stdin", registry], input=password,
                           text=True, stdout=f, stderr=subprocess.STDOUT, check=True)
        # SageMaker hosting accepts only Docker v2 manifests: an OCI image index (BuildKit's provenance attestation)
        # or an OCI image manifest (what `docker push` sends from the containerd image store) fails CreateModel with
        # "Unsupported manifest media type". buildx pushes Docker media types with oci-mediatypes=false.
        log(f"pushing {repo}:{tag} to ECR (first push of an image takes a while)")
        _run(build + ["--output", f"type=image,name={uri},push=true,oci-mediatypes=false", ctx], logfile)
    media = ecr.describe_images(repositoryName=repo, imageIds=[{"imageTag": tag}])["imageDetails"][0].get("imageManifestMediaType", "")
    if media != "application/vnd.docker.distribution.manifest.v2+json":
        raise RuntimeError(f"{repo}:{tag} was pushed as {media}; SageMaker hosting needs a Docker v2 manifest")
    return uri
