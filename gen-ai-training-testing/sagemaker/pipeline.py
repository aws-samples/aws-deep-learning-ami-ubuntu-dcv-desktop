"""Run the gen-ai-training-testing training flows as Amazon SageMaker Pipelines, with the same code as locally.

A recipe (examples/<framework>/<recipe>/pipeline.yaml) lists steps; each step's YAML (instance type, the command and
its arguments) is rendered into a shell script (templates/train_script.j2) and runs as a SageMaker training job, in
order, on the framework's image (containers/Dockerfile.<framework> + Dockerfile.sagemaker, pushed to ECR).

Storage, as in the distributed-training-pipeline example in amazon-sagemaker-examples: if this desktop mounts an FSx for
Lustre file system, the jobs mount it (in its VPC) for the Hugging Face models and for the run's work area; otherwise
the models and work area live in S3 (s3://$desktop_s3_bucket/llm-training/) and SageMaker syncs the work area into
each step at /opt/ml/checkpoints. Steps share data and checkpoints through $WORK_DIR either way.

  python pipeline.py run    <pipeline.yaml> [--instance_type T] [--steps a,b] [--args step="--flag v"] [--follow]
  python pipeline.py run    <pipeline.yaml> --local          # the same step scripts in docker on this desktop
  python pipeline.py render <pipeline.yaml>                  # stage the code and write the step scripts only
  python pipeline.py status [pipeline]                       # steps of the latest (or --execution) run
  python pipeline.py logs   [pipeline] [--step s] [--follow] # CloudWatch logs of the run's training jobs
  python pipeline.py list                                    # pipelines and their latest runs
  python pipeline.py stop   [pipeline]

[pipeline] is a pipeline.yaml path or a pipeline name; it defaults to the last one run from this desktop.
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

import utils
from utils import HERE, ROOT, log

BUILD = HERE / "build"
LAST = BUILD / "last_pipeline"
DEFAULT_PREFIX = "llm-training"
# not staged with the framework code: local datasets, results, caches (see ../.gitignore)
STAGE_IGNORE = shutil.ignore_patterns(".cache", "datasets", "results", "__pycache__", ".triton", ".config", ".local",
                                      ".cometml-runs", "mlruns", "wandb", "runs", "*.log", ".ipynb_checkpoints")
TERMINAL = {"Succeeded", "Failed", "Stopped", "Completed"}


# ---------------------------------------------------------------------------------------------------------------------
# Recipe -> staged source directory with one script per step
# ---------------------------------------------------------------------------------------------------------------------

def load_recipe(path):
    path = Path(path).resolve()
    spec = yaml.safe_load(path.read_text())
    p = spec["pipeline"]
    for k in ("name", "version", "framework", "steps"):
        assert p.get(k), f"pipeline.{k} is required in {path}"
    steps = []
    for s in p["steps"]:
        cfg = yaml.safe_load((path.parent / s["config"]).read_text())
        steps.append(dict(s, cfg=cfg))
    return spec, steps, path.parent


def parse_step_args(items, step_names):
    out = {}
    for item in items or []:
        name, _, value = item.partition("=")
        assert name in step_names and value, f"--args expects <step>=\"<args>\" with a step in {step_names}: {item}"
        out[name] = (out.get(name, "") + " " + value).strip()
    return out


def stage(spec, steps, recipe_dir, out_dir, extra_args):
    """Copy the framework code, launch.py and helpers into out_dir and render each step's script there."""
    import jinja2
    framework = spec["pipeline"]["framework"]
    src = ROOT / framework
    assert src.is_dir(), f"framework directory {src} not found"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(src, out_dir, ignore=STAGE_IGNORE)
    for f in ("launch.py", "sm_accelerate_config.py"):
        shutil.copy2(HERE / f, out_dir / f)
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(HERE / "templates"), keep_trailing_newline=True)
    template = env.get_template("train_script.j2")
    for s in steps:
        cfg = s["cfg"]
        cfg.setdefault("train", {})
        if cfg.get("accelerate_config"):
            assert (out_dir / cfg["accelerate_config"]).is_file(), f"{cfg['accelerate_config']} not in {src}"
        script = template.render(step_name=s["name"], step_config=s["config"], extra_args=extra_args.get(s["name"], ""), **cfg)
        s["script"] = f"sm_step_{s['name']}.sh"
        (out_dir / s["script"]).write_text(script)
        (out_dir / s["script"]).chmod(0o755)
    return out_dir


# ---------------------------------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------------------------------

def cmd_render(a):
    spec, steps, recipe_dir = load_recipe(a.pipeline)
    steps = select_steps(steps, a.steps)
    out = stage(spec, steps, recipe_dir, BUILD / release_name(spec) / "render" / "code",
                parse_step_args(a.args, [s["name"] for s in steps]))
    for s in steps:
        print(f"==> {out / s['script']}")
        print((out / s["script"]).read_text())


def release_name(spec):
    return f"{spec['pipeline']['name']}-{spec['pipeline']['version']}"


def select_steps(steps, names):
    if not names:
        return steps
    wanted = names.split(",")
    unknown = set(wanted) - {s["name"] for s in steps}
    assert not unknown, f"unknown steps {unknown}; the recipe has {[s['name'] for s in steps]}"
    return [s for s in steps if s["name"] in wanted]


def cmd_run(a):
    import boto3
    spec, steps, recipe_dir = load_recipe(a.pipeline)
    steps = select_steps(steps, a.steps)
    framework = spec["pipeline"]["framework"]
    name = release_name(spec)
    session = boto3.session.Session(region_name=utils.region())
    bucket = a.s3_bucket or os.environ.get("desktop_s3_bucket") or os.environ.get("DESKTOP_S3_BUCKET")
    assert bucket, "no S3 bucket: pass --s3_bucket or set desktop_s3_bucket (desktop CloudFormation stack)"
    prefix = a.s3_prefix.strip("/")
    run_ts = a.from_run or datetime.now(timezone.utc).strftime("%Y-%m-%d-%H-%M-%S")
    run_path = f"{prefix}/runs/{name}/{run_ts}"
    log(f"pipeline {name}, run {run_ts}: steps {[s['name'] for s in steps]}")

    for s in steps:
        res = s["cfg"].setdefault("resources", {})
        if a.instance_type and str(res.get("instance_type", "")).startswith(("ml.g", "ml.p")):
            res["instance_type"] = a.instance_type

    fsx = None
    if not a.local and a.storage in ("auto", "fsx"):
        fsx = utils.detect_fsx(session)
        assert fsx or a.storage == "auto", "--storage fsx: no FSx for Lustre file system is mounted on this desktop"
    storage = "fsx" if fsx else "s3"
    multi = [s["name"] for s in steps if int(s["cfg"]["resources"].get("instance_count", 1)) > 1]
    assert not (multi and storage == "s3"), (
        f"steps {multi} run on several nodes, which need a shared file system for the data that rank 0 prepares and for "
        f"sharded checkpoints: mount an FSx for Lustre file system on this desktop, or use instance_count 1")
    log(f"storage: {'FSx for Lustre ' + fsx['file_system_id'] if fsx else 's3://' + bucket + '/' + run_path}")

    build_dir = BUILD / name / run_ts
    code_dir = stage(spec, steps, recipe_dir, build_dir / "code", parse_step_args(a.args, [s["name"] for s in steps]))
    image = spec["pipeline"].get("image") or utils.ensure_image(session, framework, build_dir / "docker-build.log", a.rebuild_image, push=not a.local)
    log(f"image: {image.split('/')[-1]}")

    models = utils.models_of(spec.get("huggingface"))
    cache_dirs = [a.hf_cache, os.environ.get("HF_HUB_CACHE"), os.environ.get("HF_HOME") and Path(os.environ["HF_HOME"]) / "hub",
                  ROOT / framework / ".cache/huggingface/hub", Path.home() / ".cache/huggingface/hub"]
    s3_hub = utils.snapshot_models_to_s3(session, models, bucket, prefix, cache_dirs) if models else None

    environment = {
        "TRACKING": a.tracking,
        "MLFLOW_EXPERIMENT": a.mlflow_experiment or spec["pipeline"]["name"],
        "TRACKING_TAGS": f"pipeline={name},pipeline_run={run_ts}",
        "HF_MODELS": " ".join(utils.hub_folder(m["model"]) for m in models),
        "GIT_COMMIT": utils.git_commit(ROOT / framework),
        "TRAINING_IMAGE": image,
        "AWS_DEFAULT_REGION": session.region_name,
        "desktop_s3_bucket": bucket,
        "desktop_role_arn": a.role or utils.role_arn(session),
        **{k: str(v) for k, v in (spec["pipeline"].get("environment") or {}).items()},
        **dict(e.split("=", 1) for e in a.env or []),
    }
    if s3_hub and not fsx:
        environment["S3_HF_HUB"] = s3_hub
    LAST.parent.mkdir(parents=True, exist_ok=True)
    LAST.write_text(name)
    (build_dir / "run.json").write_text(json.dumps({"pipeline": name, "run": run_ts, "storage": storage,
                                                    "work": f"s3://{bucket}/{run_path}/work", "image": image}, indent=2))
    if a.local:
        return run_local(steps, code_dir, image, environment, build_dir, a.local_dir)
    pipeline = define_pipeline(session, a, name, run_ts, run_path, bucket, steps, code_dir, image, environment, fsx, prefix)
    execution = pipeline.start()
    arn = execution.arn
    log(f"started execution {arn.split('/')[-1]}")
    print(f"  status: python pipeline.py status {name}\n  logs:   python pipeline.py logs {name} --follow\n"
          f"  Studio: Pipelines > {name}")
    if a.follow:
        follow(session, arn)


def define_pipeline(session, a, name, run_ts, run_path, bucket, steps, code_dir, image, environment, fsx, prefix):
    os.environ.setdefault("SAGEMAKER_SUPPRESS_V2_WARNING", "1")
    import logging
    import warnings
    logging.getLogger("sagemaker").setLevel(logging.ERROR)  # config / telemetry / TrainingJobName notices per step
    warnings.filterwarnings("ignore", module="sagemaker")
    from sagemaker.estimator import Estimator
    from sagemaker.inputs import FileSystemInput
    from sagemaker.workflow.pipeline import Pipeline
    from sagemaker.workflow.pipeline_context import PipelineSession
    from sagemaker.workflow.steps import TrainingStep

    role = environment["desktop_role_arn"]
    psession = PipelineSession(boto_session=session, default_bucket=bucket)
    inputs = None
    if fsx:
        root = f"/{fsx['mount_name']}"
        inputs = {"work": FileSystemInput(fsx["file_system_id"], "FSxLustre", f"{root}/{run_path}/work", "rw")}
        if environment["HF_MODELS"]:
            inputs["hf_hub"] = FileSystemInput(fsx["file_system_id"], "FSxLustre", f"{root}/{prefix}/huggingface/hub", "ro")
    else:
        # the work prefix must exist for SageMaker to sync it into the first step
        session.client("s3").put_object(Bucket=bucket, Key=f"{run_path}/work/.keep", Body=b"")
    tags = [{"Key": "pipeline", "Value": name}, {"Key": "pipeline-run", "Value": run_ts},
            {"Key": "created-by", "Value": "gen-ai-training-testing/sagemaker"}]
    sm_steps = []
    for s in steps:
        cfg, res = s["cfg"], s["cfg"]["resources"]
        train = cfg.get("train", {})
        estimator = Estimator(
            image_uri=image, role=role, entry_point="launch.py", source_dir=str(code_dir),
            instance_count=int(res.get("instance_count", 1)), instance_type=res.get("instance_type", "ml.g6e.48xlarge"),
            volume_size=int(res.get("volume_size", 500)), max_run=int(train.get("max_run", 432000)),
            hyperparameters={"script_file": s["script"],
                             "torch_distributed": "true" if train.get("distribution") == "torch" else "false"},
            environment=environment,
            subnets=fsx["subnets"] if fsx else None, security_group_ids=fsx["security_group_ids"] if fsx else None,
            output_path=f"s3://{bucket}/{run_path}/outputs", code_location=f"s3://{bucket}/{run_path}/code",
            checkpoint_s3_uri=None if fsx else f"s3://{bucket}/{run_path}/work",
            keep_alive_period_in_seconds=a.warm_pool_minutes * 60 if a.warm_pool_minutes else None,
            disable_profiler=True, debugger_hook_config=False, tags=tags, sagemaker_session=psession,
            base_job_name=f"{name}-{s['name']}"[:63])
        sm_steps.append(TrainingStep(name=s["name"], description=s.get("description", "")[:3072],
                                     step_args=estimator.fit(inputs=inputs),
                                     depends_on=sm_steps[-1:] or None))
    pipeline = Pipeline(name=name, steps=sm_steps, sagemaker_session=psession)
    pipeline.upsert(role_arn=role, description=f"gen-ai-training-testing {name}", tags=tags[:1] + tags[2:])
    (code_dir.parent / "definition.json").write_text(json.dumps(json.loads(pipeline.definition()), indent=2))
    log(f"pipeline {name} created/updated; definition: {code_dir.parent / 'definition.json'}")
    return pipeline


def _gpu_count():
    try:
        return len(subprocess.check_output(["nvidia-smi", "-L"], text=True).strip().splitlines())
    except Exception:
        return 0


def run_local(steps, code_dir, image, environment, build_dir, a_local_dir):
    """Run the step scripts in order in the SageMaker image with docker on this desktop: SageMaker's directory layout
    (/opt/ml/code; /opt/ml/checkpoints is the run's work area, kept in <--local_dir>/<pipeline>/<run>/work), host name algo-1 and environment,
    all GPUs of this machine, one node. Models come from S3 as in a SageMaker job."""
    # work area and HOME (models, caches) on local disk, not with the staged code (the repo may be on EFS)
    local = Path(a_local_dir) / build_dir.parent.name / build_dir.name
    work, output, home = local / "work", local / "output", local / "home"
    gpus = _gpu_count()
    for s in steps:
        for d in (work, output / s["name"], home):
            d.mkdir(parents=True, exist_ok=True)
        sm_env = {"hyperparameters": {"script_file": s["script"], "torch_distributed":
                                      "true" if s["cfg"].get("train", {}).get("distribution") == "torch" else "false"},
                  "hosts": ["algo-1"], "current_host": "algo-1", "master_hostname": "algo-1",
                  "num_gpus": gpus, "num_neurons": 0, "job_name": f"local-{build_dir.name}-{s['name']}"}
        env = dict(environment, SM_TRAINING_ENV=json.dumps(sm_env), SM_OUTPUT_DATA_DIR="/opt/ml/output/data")
        cmd = ["docker", "run", "--rm", "--name", f"sm-local-{s['name']}", "--gpus", "all", "--shm-size=32g",
               "--ulimit", "memlock=-1", "--network", "host", "--add-host", "algo-1:127.0.0.1",
               "-v", f"{code_dir}:/opt/ml/code", "-v", f"{work}:/opt/ml/checkpoints",
               "-v", f"{output / s['name']}:/opt/ml/output/data", "-v", f"{home}:/opt/ml/input/home"]
        for k, v in env.items():
            cmd += ["-e", f"{k}={v}"]
        cmd += [image, "python", "/opt/ml/code/launch.py"]
        log(f"local step {s['name']} ({s['script']}); work area {work}")
        t0 = time.time()
        rc = subprocess.call(cmd)
        log(f"local step {s['name']}: exit {rc} after {(time.time() - t0) / 60:.1f} min")
        if rc:
            sys.exit(rc)


# ---------------------------------------------------------------------------------------------------------------------
# status / logs / list / stop
# ---------------------------------------------------------------------------------------------------------------------

def _sm():
    import boto3
    return boto3.session.Session(region_name=utils.region())


def _pipeline_name(arg):
    if arg and arg.endswith((".yaml", ".yml")):
        return release_name(yaml.safe_load(Path(arg).read_text()))
    if arg:
        return arg
    assert LAST.is_file(), "no pipeline given and none run from this desktop yet"
    return LAST.read_text().strip()


def _execution(sm, name, arn=None):
    if arn:
        return arn
    ex = sm.list_pipeline_executions(PipelineName=name, SortOrder="Descending", MaxResults=1)["PipelineExecutionSummaries"]
    assert ex, f"pipeline {name} has no executions"
    return ex[0]["PipelineExecutionArn"]


def _steps(sm, arn):
    steps = sm.list_pipeline_execution_steps(PipelineExecutionArn=arn, SortOrder="Ascending")["PipelineExecutionSteps"]
    return steps


def _fmt_time(t0, t1=None):
    if not t0:
        return ""
    sec = ((t1 or datetime.now(timezone.utc)) - t0).total_seconds()
    return f"{int(sec // 3600)}:{int(sec % 3600 // 60):02d}:{int(sec % 60):02d}"


def print_status(sm, arn):
    ex = sm.describe_pipeline_execution(PipelineExecutionArn=arn)
    print(f"{ex['PipelineArn'].split('/')[-1]}  execution {arn.split('/')[-1]}  {ex['PipelineExecutionStatus']}  "
          f"started {ex['CreationTime']:%Y-%m-%d %H:%M} UTC" + (f"  ({ex['FailureReason']})" if ex.get("FailureReason") else ""))
    for st in _steps(sm, arn):
        job = st.get("Metadata", {}).get("TrainingJob", {}).get("Arn", "").split("/")[-1]
        line = f"  {st['StepName']:<12} {st['StepStatus']:<10} {_fmt_time(st.get('StartTime'), st.get('EndTime')):>8}  {job}"
        if job:
            d = sm.describe_training_job(TrainingJobName=job)
            line += f"  [{d.get('SecondaryStatus', '')}]"
        if st.get("FailureReason"):
            line += f"\n      {st['FailureReason'][:400]}"
        print(line)
    return ex["PipelineExecutionStatus"]


def cmd_status(a):
    session = _sm()
    sm = session.client("sagemaker")
    print_status(sm, _execution(sm, _pipeline_name(a.pipeline), a.execution))


def _tail(logs, job, tokens, since_ms=None):
    """Print new log events of every log stream of training job `job`; returns the number printed."""
    n = 0
    streams = logs.describe_log_streams(logGroupName="/aws/sagemaker/TrainingJobs", logStreamNamePrefix=f"{job}/")["logStreams"]
    multi = len(streams) > 1
    for st in streams:
        name = st["logStreamName"]
        while True:
            kw = {"nextToken": tokens[name]} if name in tokens else {"startFromHead": True}
            r = logs.get_log_events(logGroupName="/aws/sagemaker/TrainingJobs", logStreamName=name, **kw)
            for e in r["events"]:
                print((f"[{name.split('/')[1]}] " if multi else "") + e["message"].rstrip())
                n += 1
            done = r["nextForwardToken"] == tokens.get(name)
            tokens[name] = r["nextForwardToken"]
            if done or not r["events"]:
                break
    sys.stdout.flush()
    return n


def follow(session, arn, step=None):
    """Stream the logs of the run's training jobs as the steps run, until the execution ends."""
    sm, logs = session.client("sagemaker"), session.client("logs")
    tokens, announced = {}, set()
    while True:
        status = sm.describe_pipeline_execution(PipelineExecutionArn=arn)["PipelineExecutionStatus"]
        for st in _steps(sm, arn):
            if step and st["StepName"] != step:
                continue
            job = st.get("Metadata", {}).get("TrainingJob", {}).get("Arn", "").split("/")[-1]
            key = (st["StepName"], st["StepStatus"])
            if key not in announced:
                announced.add(key)
                print(f"===== step {st['StepName']}: {st['StepStatus']} {job}" +
                      (f" ({st['FailureReason'][:300]})" if st.get("FailureReason") else ""), flush=True)
            if job:
                try:
                    _tail(logs, job, tokens)
                except logs.exceptions.ResourceNotFoundException:
                    pass
        if status in TERMINAL:
            print_status(sm, arn)
            return status
        time.sleep(20)


def cmd_logs(a):
    session = _sm()
    sm = session.client("sagemaker")
    arn = _execution(sm, _pipeline_name(a.pipeline), a.execution)
    if a.follow:
        follow(session, arn, a.step)
        return
    for st in _steps(sm, arn):
        if a.step and st["StepName"] != a.step:
            continue
        job = st.get("Metadata", {}).get("TrainingJob", {}).get("Arn", "").split("/")[-1]
        print(f"===== step {st['StepName']}: {st['StepStatus']} {job}")
        if job:
            _tail(session.client("logs"), job, {})


def cmd_list(a):
    sm = _sm().client("sagemaker")
    for page in sm.get_paginator("list_pipelines").paginate(SortBy="CreationTime", SortOrder="Descending"):
        for p in page["PipelineSummaries"]:
            ex = sm.list_pipeline_executions(PipelineName=p["PipelineName"], SortOrder="Descending", MaxResults=1)["PipelineExecutionSummaries"]
            last = f"{ex[0]['PipelineExecutionStatus']:<10} {ex[0]['StartTime']:%Y-%m-%d %H:%M} UTC" if ex else "no runs"
            print(f"{p['PipelineName']:<45} {last}")


def cmd_stop(a):
    sm = _sm().client("sagemaker")
    arn = _execution(sm, _pipeline_name(a.pipeline), a.execution)
    sm.stop_pipeline_execution(PipelineExecutionArn=arn)
    log(f"stopping {arn.split('/')[-1]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "render"):
        p = sub.add_parser(name)
        p.add_argument("pipeline", help="examples/<framework>/<recipe>/pipeline.yaml")
        p.add_argument("--steps", help="comma-separated subset of the recipe's steps (default: all)")
        p.add_argument("--args", action="append", metavar='STEP="ARGS"',
                       help="extra arguments for a step's command, after the recipe's (later ones win); repeatable")
        if name == "render":
            continue
        p.add_argument("--env", action="append", metavar="K=V",
                       help="extra environment variable for every step, e.g. NCCL_DEBUG=INFO; repeatable")
        p.add_argument("--instance_type", help="override the instance type of every GPU step, e.g. ml.p4d.24xlarge")
        p.add_argument("--storage", choices=("auto", "fsx", "s3"), default="auto",
                       help="auto: FSx for Lustre if this desktop mounts one, else S3")
        p.add_argument("--from_run", metavar="RUN",
                       help="reuse the work area (data, checkpoints) of an earlier run of this pipeline, e.g. to rerun "
                            "--steps test; RUN is its timestamp (pipeline.py status shows it as pipeline-run)")
        p.add_argument("--tracking", default="sagemaker", help="--tracking of the training scripts (default sagemaker)")
        p.add_argument("--mlflow_experiment", help="MLflow experiment (default: the pipeline name)")
        p.add_argument("--s3_bucket", help="default: $desktop_s3_bucket")
        p.add_argument("--s3_prefix", default=DEFAULT_PREFIX)
        p.add_argument("--role", help="SageMaker execution role ARN (default: $desktop_role_arn)")
        p.add_argument("--hf_cache", help="local Hugging Face hub cache to upload model snapshots from")
        p.add_argument("--rebuild_image", action="store_true", help="build and push the image even if ECR has its tag")
        p.add_argument("--warm_pool_minutes", type=int, default=0,
                       help="keep each step's instances warm for the next step (needs SageMaker warm pool quota)")
        p.add_argument("--local", action="store_true", help="run the steps with docker on this desktop instead")
        p.add_argument("--follow", action="store_true", help="stream the steps' logs until the run ends")
        p.add_argument("--local_dir", default=str(Path.home() / "sagemaker-local"),
                       help="--local: where each run's work area and HOME go (default ~/sagemaker-local)")
    for name in ("status", "logs", "stop"):
        p = sub.add_parser(name)
        p.add_argument("pipeline", nargs="?", help="pipeline.yaml or pipeline name (default: the last one run)")
        p.add_argument("--execution", help="execution ARN (default: the latest)")
        if name == "logs":
            p.add_argument("--step", help="only this step")
            p.add_argument("--follow", action="store_true")
    sub.add_parser("list")
    a = ap.parse_args()
    {"run": cmd_run, "render": cmd_render, "status": cmd_status, "logs": cmd_logs, "list": cmd_list, "stop": cmd_stop}[a.cmd](a)


if __name__ == "__main__":
    main()
