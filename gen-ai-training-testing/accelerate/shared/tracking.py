"""Experiment tracking for the training scripts: MLflow (SageMaker managed or local SQLite), TensorBoard or W&B.

--tracking selects the backend:

  tensorboard  (default) TensorBoard event files only, as before.
  sagemaker    MLflow on an Amazon SageMaker managed MLflow App. The app is found by name (--mlflow_app_name,
               default "gen-ai-training-mlflow") or created on first use, with its artifact store in
               s3://<bucket>/mlflow, where <bucket> is MLFLOW_S3_URI's bucket or $desktop_s3_bucket (set by the
               desktop CloudFormation template), and the instance role ($desktop_role_arn) as its execution role.
               If no bucket is known or SageMaker refuses, it falls back to local SQLite and says why.
  mlflow       MLflow at $MLFLOW_TRACKING_URI if set, else local SQLite.
  mlflow-local MLflow in sqlite:///$HOME/mlflow/mlflow.db (browse with: mlflow ui --backend-store-uri <that URI>).
  wandb        Weights & Biases (--use_wandb is an alias).
  none         no tracking.

Every MLflow run gets standard tags (framework, script, model, dataset, per-GPU batch x accumulation, GPU, git commit
and image when passed as GIT_COMMIT / TRAINING_IMAGE, and any TRACKING_TAGS="k=v,k=v") and the script's config as params. The run id is written to
<output_dir>/mlflow_run.json so the checkpoint test scripts can add their evaluation (e.g. BERTScore) to the same run.
Checkpoints are recorded as paths, not uploaded.

  python tracking.py url       print a URL for the MLflow UI (presigned for SageMaker; the sqlite command otherwise)
"""
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

CHOICES = ("tensorboard", "sagemaker", "mlflow", "mlflow-local", "wandb", "none")
DEFAULT_APP_NAME = "gen-ai-training-mlflow"
RUN_FILE = "mlflow_run.json"


def _log(msg):
    print(f"[tracking] {msg}", flush=True)


def _rank() -> int:
    # RANK (torchrun / accelerate), SLURM_PROCID, else LOCAL_RANK (Lightning's single-node launcher sets only that)
    for k in ("RANK", "SLURM_PROCID", "LOCAL_RANK"):
        if os.environ.get(k, "").isdigit():
            return int(os.environ[k])
    return 0


def local_uri() -> str:
    d = Path.home() / "mlflow"
    d.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{d / 'mlflow.db'}"


def normalize(tracking: Optional[str], use_wandb: bool = False) -> str:
    """The backend to use; --use_wandb is an alias for --tracking wandb."""
    if use_wandb and tracking in (None, "", "tensorboard"):
        return "wandb"
    tracking = (tracking or "tensorboard").lower()
    if tracking not in CHOICES:
        raise ValueError(f"--tracking must be one of {CHOICES}, got {tracking!r}")
    return tracking


def is_mlflow(tracking: str) -> bool:
    return tracking in ("sagemaker", "mlflow", "mlflow-local")


# ---------------------------------------------------------------------------------------------------------------------
# SageMaker managed MLflow App
# ---------------------------------------------------------------------------------------------------------------------

def _bucket_uri() -> Optional[str]:
    uri = os.environ.get("MLFLOW_S3_URI")
    if uri:
        return uri.rstrip("/")
    bucket = os.environ.get("desktop_s3_bucket") or os.environ.get("DESKTOP_S3_BUCKET")
    return f"s3://{bucket}/mlflow" if bucket else None


def _region() -> str:
    """AWS region: AWS_REGION / AWS_DEFAULT_REGION, else the EC2 instance's (IMDSv2). Exported for boto3 and the
    sagemaker-mlflow plugin (training containers have no ~/.aws/config)."""
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    if not region:
        import urllib.request
        tok = urllib.request.urlopen(urllib.request.Request(
            "http://169.254.169.254/latest/api/token", method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"}), timeout=3).read().decode()
        region = urllib.request.urlopen(urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/placement/region",
            headers={"X-aws-ec2-metadata-token": tok}), timeout=3).read().decode()
    os.environ.setdefault("AWS_DEFAULT_REGION", region)
    return region


def _role_arn(session) -> str:
    arn = os.environ.get("desktop_role_arn") or os.environ.get("DESKTOP_ROLE_ARN")
    if arn:
        return arn
    # arn:aws:sts::<acct>:assumed-role/<role>/<session> -> arn:aws:iam::<acct>:role/<role>
    caller = session.client("sts").get_caller_identity()["Arn"]
    if ":assumed-role/" not in caller:
        raise RuntimeError(f"cannot derive an IAM role from {caller}; set desktop_role_arn")
    prefix, rest = caller.split(":assumed-role/", 1)
    return prefix.replace(":sts:", ":iam:") + ":role/" + rest.split("/", 1)[0]


def ensure_sagemaker_app(name: str = DEFAULT_APP_NAME, wait_minutes: int = 45) -> str:
    """ARN of the MLflow App called `name`, created (and waited for) if it does not exist."""
    import boto3
    artifact_uri = _bucket_uri()
    if not artifact_uri:
        raise RuntimeError("no S3 bucket: set desktop_s3_bucket (desktop CloudFormation stack) or MLFLOW_S3_URI")
    session = boto3.session.Session(region_name=_region())
    sm = session.client("sagemaker")
    arn = None
    kwargs = {}
    while True:
        page = sm.list_mlflow_apps(**kwargs)
        for app in page.get("Summaries", []):
            if app.get("Name") == name and app.get("Status") not in ("Deleting", "Deleted", "CreateFailed", "DeleteFailed"):
                arn = app["Arn"]
        if arn or not page.get("NextToken"):
            break
        kwargs["NextToken"] = page["NextToken"]
    if arn is None:
        role = _role_arn(session)
        _log(f"creating SageMaker MLflow App '{name}' (artifacts {artifact_uri}, role {role.split('/')[-1]}); this is "
             f"a one-time step and is billed while the app exists. Delete it with: aws sagemaker delete-mlflow-app "
             f"--arn <arn>")
        arn = sm.create_mlflow_app(Name=name, ArtifactStoreUri=artifact_uri, RoleArn=role)["Arn"]
    deadline = time.time() + wait_minutes * 60
    while True:
        status = sm.describe_mlflow_app(Arn=arn)["Status"]
        if status in ("Created", "Updated"):
            return arn
        if status.endswith("Failed") or status in ("Deleting", "Deleted"):
            raise RuntimeError(f"MLflow App {name} is {status}")
        if time.time() > deadline:
            raise TimeoutError(f"MLflow App {name} still {status} after {wait_minutes} min")
        _log(f"MLflow App {name}: {status}; waiting")
        time.sleep(30)


def _with_lock(fn):
    """Run fn() in one process at a time (all ranks of a job may resolve concurrently); others wait."""
    import fcntl
    lock = Path.home() / "mlflow" / ".setup.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            return fn()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def resolve_uri(tracking: str, app_name: Optional[str] = None) -> tuple:
    """(tracking_uri, fallback_reason or None) for an MLflow backend. SageMaker failures fall back to local SQLite."""
    if tracking == "mlflow-local":
        return local_uri(), None
    if tracking == "mlflow":
        return os.environ.get("MLFLOW_TRACKING_URI") or local_uri(), None
    cache = Path.home() / "mlflow" / f"sagemaker-{app_name or DEFAULT_APP_NAME}.arn"

    def find_or_create():
        if cache.exists():
            return cache.read_text().strip()
        arn = ensure_sagemaker_app(app_name or DEFAULT_APP_NAME)
        cache.write_text(arn)
        return arn
    try:
        _region()  # before the plugin import: it creates boto3 clients, which need a region
        import sagemaker_mlflow  # noqa: F401  (registers the arn:aws:sagemaker tracking-URI scheme)
        return _with_lock(find_or_create), None
    except Exception as e:  # missing bucket, permissions, plugin, ...
        reason = f"{type(e).__name__}: {e}"
        _log(f"SageMaker MLflow unavailable ({reason}); falling back to local SQLite {local_uri()}")
        return local_uri(), reason


# ---------------------------------------------------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------------------------------------------------

def standard_tags(framework: str, model: str = None, dataset: str = None, per_device_batch=None, accumulation=None,
                  extra: dict = None) -> dict:
    tags = {"framework": framework, "script": Path(sys.argv[0]).name}
    for k, v in (("model", model), ("dataset", dataset), ("git_commit", os.environ.get("GIT_COMMIT")),
                 ("image", os.environ.get("TRAINING_IMAGE"))):
        if v:
            tags[k] = str(v)
    if per_device_batch is not None:
        tags["batch"] = f"{per_device_batch} x {accumulation or 1}"
    try:
        import torch
        if torch.cuda.is_available():
            tags["gpu"] = f"{torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    tags.update({k: str(v) for k, v in (extra or {}).items() if v is not None})
    # TRACKING_TAGS="k=v,k=v": set by sagemaker/pipeline.py (pipeline, pipeline run, SageMaker training job)
    for item in os.environ.get("TRACKING_TAGS", "").split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            tags[k.strip()] = v.strip()
    return tags


def _flat_params(config) -> dict:
    d = config if isinstance(config, dict) else getattr(config, "__dict__", {})
    out = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        if hasattr(v, "__dataclass_fields__"):
            for kk, vv in vars(v).items():
                if not callable(vv):
                    out[f"cfg.{k}.{kk}"] = str(vv)[:500]
        elif not callable(v):
            out[f"cfg.{k}"] = str(v)[:500]
    return out


class Run:
    """A started MLflow run (rank 0); no-op object on other ranks or when tracking is not MLflow."""

    def __init__(self, run_id=None, uri=None):
        self.run_id, self.uri = run_id, uri

    def __bool__(self):
        return self.run_id is not None

    def log_metrics(self, metrics: dict, step: int = None):
        if self:
            import mlflow
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None}, step=step, run_id=self.run_id)

    def set_tags(self, tags: dict):
        if self:
            import mlflow
            from mlflow.tracking import MlflowClient
            client = MlflowClient()
            for k, v in tags.items():
                client.set_tag(self.run_id, k, str(v))

    def end(self, status: str = "FINISHED"):
        if self:
            from mlflow.tracking import MlflowClient
            MlflowClient().set_terminated(self.run_id, status=status)


def start_run(tracking: str, experiment: str, run_name: str, config=None, tags: dict = None,
              output_dir: str = None, app_name: str = None, rank: int = None) -> Run:
    """Start an MLflow run on rank 0 and record its id in <output_dir>/mlflow_run.json. Returns a Run (falsy if
    tracking is not MLflow or this is not rank 0). Pass `rank` where RANK is not in the environment (Ray workers)."""
    if not is_mlflow(tracking) or (_rank() if rank is None else rank) != 0:
        return Run()
    import mlflow
    uri, fallback = resolve_uri(tracking, app_name)
    mlflow.set_tracking_uri(uri)
    exp = mlflow.set_experiment(experiment)
    client = mlflow.tracking.MlflowClient()
    all_tags = dict(tags or {})
    all_tags["tracking_backend"] = "sagemaker" if uri.startswith("arn:") else "sqlite" if uri.startswith("sqlite") else uri.split(":")[0]
    if fallback:
        all_tags["tracking_fallback"] = fallback[:500]
    if output_dir:
        all_tags["output_dir"] = str(output_dir)
    run = client.create_run(exp.experiment_id, run_name=run_name, tags=all_tags)
    params = _flat_params(config) if config is not None else {}
    items = list(params.items())
    for i in range(0, len(items), 100):  # MLflow limits a batch to 100 params
        client.log_batch(run.info.run_id, params=[mlflow.entities.Param(k, v) for k, v in items[i:i + 100]])
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / RUN_FILE).write_text(json.dumps(
            {"tracking_uri": uri, "experiment": experiment, "run_id": run.info.run_id}))
    _log(f"MLflow run {run.info.run_id} in experiment '{experiment}' ({all_tags['tracking_backend']})")
    return Run(run.info.run_id, uri)


def hf_report_to(tracking: str, experiment: str, run_name: str, config=None, tags: dict = None,
                 output_dir: str = None, app_name: str = None, rank: int = None) -> tuple:
    """report_to list for transformers' TrainingArguments, and the Run (rank 0). For MLflow the run is created here
    and handed to transformers' MLflowCallback through MLFLOW_RUN_ID, so it carries our tags and params too."""
    if tracking == "none":
        return [], Run()
    if tracking == "tensorboard":
        return ["tensorboard"], Run()
    if tracking == "wandb":
        return ["wandb", "tensorboard"], Run()
    run = start_run(tracking, experiment, run_name, config, tags, output_dir, app_name, rank)
    if run:
        os.environ["MLFLOW_TRACKING_URI"] = run.uri
        os.environ["MLFLOW_RUN_ID"] = run.run_id
        os.environ["MLFLOW_EXPERIMENT_NAME"] = experiment
        os.environ["HF_MLFLOW_LOG_ARTIFACTS"] = "FALSE"  # never upload checkpoints
        os.environ["MLFLOW_FLATTEN_PARAMS"] = "TRUE"
    return ["mlflow", "tensorboard"], run


def find_run_file(path) -> Optional[Path]:
    """mlflow_run.json in `path` or one of its parents (a checkpoint dir sits inside the training output dir)."""
    p = Path(path).resolve()
    for d in [p] + list(p.parents):
        f = d / RUN_FILE
        if f.is_file():
            return f
    return None


def log_eval(checkpoint_path, metrics: dict, tags: dict = None) -> bool:
    """Add evaluation metrics to the training run that produced `checkpoint_path`, if it was tracked with MLflow."""
    f = find_run_file(checkpoint_path) if checkpoint_path else None
    if f is None:
        return False
    try:
        info = json.loads(f.read_text())
        import mlflow
        if info["tracking_uri"].startswith("arn:"):
            import sagemaker_mlflow  # noqa: F401
            os.environ.setdefault("AWS_DEFAULT_REGION", info["tracking_uri"].split(":")[3])
        mlflow.set_tracking_uri(info["tracking_uri"])
        run = Run(info["run_id"], info["tracking_uri"])
        run.log_metrics(metrics)
        run.set_tags(dict(tags or {}, evaluated_checkpoint=str(checkpoint_path)))
        _log(f"logged {sorted(metrics)} to MLflow run {info['run_id']}")
        return True
    except Exception as e:
        _log(f"could not log evaluation to MLflow ({type(e).__name__}: {e})")
        return False


def add_cli_args(parser):
    """--tracking / --mlflow_experiment / --mlflow_app_name for argparse-based scripts."""
    parser.add_argument("--tracking", type=str, default="tensorboard", choices=CHOICES,
                        help="Experiment tracking backend (see tracking.py)")
    parser.add_argument("--mlflow_experiment", type=str, default=None, help="MLflow experiment name")
    parser.add_argument("--mlflow_app_name", type=str, default=None,
                        help=f"SageMaker MLflow App name (default {DEFAULT_APP_NAME})")
    return parser


def _url():
    tracking = os.environ.get("TRACKING", "sagemaker")
    uri, fallback = resolve_uri(tracking)
    if uri.startswith("arn:"):
        import boto3
        print(boto3.client("sagemaker", region_name=uri.split(":")[3]).create_presigned_mlflow_app_url(Arn=uri)["AuthorizedUrl"])
    else:
        print(f"mlflow ui --backend-store-uri {uri}" + (f"   (SageMaker unavailable: {fallback})" if fallback else ""))


if __name__ == "__main__":
    if sys.argv[1:2] == ["url"]:
        _url()
    else:
        print(__doc__)
