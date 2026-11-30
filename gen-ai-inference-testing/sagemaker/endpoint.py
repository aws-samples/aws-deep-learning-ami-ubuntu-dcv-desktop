"""Deploy the inference servers of this directory as Amazon SageMaker real-time endpoints and test them with the same
tools as local servers.

A deployment config (examples/<server>-<engine>/<model>.yaml) names the model, the server and its settings (the
environment launch.sh passes: TENSOR_PARALLEL_SIZE, MAX_MODEL_LEN, MAX_NUM_SEQS, ...) and the endpoint's instances.
The hosting image is the server's own image plus containers/sagemaker/ (its run script, started the way SageMaker
starts a container), pushed to ECR. The model comes from S3, which SageMaker copies to /opt/ml/model: a Hugging Face
snapshot (uploaded once, shared with the training pipelines), or any model directory, e.g. a model fine-tuned by a
SageMaker training pipeline.

  python endpoint.py deploy <config.yaml> [--model s3://.../ | <dir>] [--instance_type T] [--env K=V] [--local]
  python endpoint.py status [endpoint]          python endpoint.py logs [endpoint] [--follow]
  python endpoint.py invoke [endpoint] [--prompt ...] [--stream]
  python endpoint.py proxy  [endpoint] [--port 8081]      # OpenAI-compatible localhost front (see proxy.py)
  python endpoint.py bench  [endpoint] <run-name> [-e SHAPES=... -e CONCURRENCIES=...]   # bench/run_vllm_bench.sh
  python endpoint.py list                       python endpoint.py delete [endpoint]

[endpoint] defaults to the last one deployed from this desktop.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml

import utils
from utils import HERE, ROOT, log

STATE = HERE / "build"
LAST = STATE / "last_endpoint"
CREATED_BY = "gen-ai-inference-testing/sagemaker"


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    for k in ("model", "server", "endpoint"):
        assert cfg.get(k), f"'{k}' is required in {path}"
    assert cfg["endpoint"].get("name") and cfg["endpoint"].get("instance_type"), "endpoint.name and instance_type are required"
    return cfg


def _endpoint_name(arg):
    if arg:
        return arg
    assert LAST.is_file(), "no endpoint given and none deployed from this desktop yet"
    return LAST.read_text().strip()


def _hf_caches():
    return [os.environ.get("HF_HUB_CACHE"), os.environ.get("HF_HOME") and Path(os.environ["HF_HOME"]) / "hub",
            Path.home() / "snapshots/huggingface/hub", Path.home() / ".cache/huggingface/hub"]


# ---------------------------------------------------------------------------------------------------------------------
# deploy
# ---------------------------------------------------------------------------------------------------------------------

def cmd_deploy(a):
    cfg = load_config(a.config)
    srv, ep, mdl = cfg["server"], cfg["endpoint"], cfg["model"]
    name = a.name or ep["name"]
    sess = utils.session()
    bucket = a.s3_bucket or utils.bucket()
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    build = STATE / name / ts
    build.mkdir(parents=True, exist_ok=True)

    server, engine, device = srv["inference_server"], srv["inference_engine"], srv.get("device", "cuda")
    image = srv.get("image") or utils.ensure_image(sess, server, engine, device, build / "docker-build.log",
                                                   push=not a.local, force_build=a.rebuild_image)
    log(f"image: {image.split('/')[-1]}")

    if a.model and a.model.startswith("s3://"):
        model_uri = a.model.rstrip("/") + "/"
        utils.check_model_prefix(sess, model_uri)
        served = a.served_model_name or name
    elif a.model:
        model_uri = utils.local_model_s3_uri(sess, Path(a.model), bucket, name)
        served = a.served_model_name or name
    else:
        assert mdl.get("id") and mdl.get("revision"), "model.id and model.revision are required (or pass --model)"
        model_uri = utils.hub_model_s3_uri(sess, mdl["id"], mdl["revision"], bucket, _hf_caches())
        served = a.served_model_name or mdl["id"]
    log(f"model: {model_uri} (served as {served})")

    env = {k: str(v) for k, v in (srv.get("env") or {}).items()}
    env.update(dict(e.split("=", 1) for e in a.env or []))
    env.update({"SERVED_MODEL_NAME": served, "DEVICE": device})
    instance_type = a.instance_type or ep["instance_type"]
    instance_count = int(a.instance_count or ep.get("instance_count", 1))

    STATE.mkdir(parents=True, exist_ok=True)
    LAST.write_text(name)
    (build / "deploy.json").write_text(json.dumps({"endpoint": name, "image": image, "model": model_uri,
                                                   "served_model_name": served, "instance_type": instance_type,
                                                   "instance_count": instance_count, "env": env}, indent=2))
    if a.local:
        return deploy_local(name, image, model_uri, env, sess)

    sm = sess.client("sagemaker")
    tags = [{"Key": "created-by", "Value": CREATED_BY}, {"Key": "endpoint", "Value": name},
            {"Key": "git-commit", "Value": utils.git_commit(ROOT) or "unknown"}]
    model_name = f"{name}-{ts}"[-63:].lstrip("-")
    sm.create_model(ModelName=model_name, ExecutionRoleArn=a.role or utils.role_arn(sess), Tags=tags,
                    PrimaryContainer={"Image": image, "Environment": env, "ModelDataSource": {"S3DataSource": {
                        "S3Uri": model_uri, "S3DataType": "S3Prefix", "CompressionType": "None"}}})
    variant = {"VariantName": "main", "ModelName": model_name, "InstanceType": instance_type,
               "InitialInstanceCount": instance_count,
               "ModelDataDownloadTimeoutInSeconds": int(ep.get("model_data_download_timeout", 1800)),
               "ContainerStartupHealthCheckTimeoutInSeconds": int(ep.get("container_startup_health_check_timeout", 1800)),
               "RoutingConfig": {"RoutingStrategy": ep.get("routing", "LEAST_OUTSTANDING_REQUESTS")}}
    if ep.get("volume_size_gb"):   # only for instance types without local NVMe storage
        variant["VolumeSizeInGB"] = int(ep["volume_size_gb"])
    sm.create_endpoint_config(EndpointConfigName=model_name, ProductionVariants=[variant], Tags=tags)
    try:
        old = sm.describe_endpoint(EndpointName=name)
        log(f"updating endpoint {name} ({old['EndpointStatus']}) to {instance_count} x {instance_type}")
        sm.update_endpoint(EndpointName=name, EndpointConfigName=model_name)
    except sm.exceptions.ClientError as e:
        if "Could not find endpoint" not in str(e):
            raise
        old = None
        log(f"creating endpoint {name}: {instance_count} x {instance_type}")
        sm.create_endpoint(EndpointName=name, EndpointConfigName=model_name, Tags=tags)
    if a.no_wait:
        print(f"  status: python endpoint.py status {name}\n  logs:   python endpoint.py logs {name} --follow")
        return
    status = wait_endpoint(sm, name)
    if status == "InService" and old:
        _delete_config_and_model(sm, old["EndpointConfigName"])
    if status == "InService":
        print(f"  test:  python endpoint.py invoke {name}\n  proxy: python endpoint.py proxy {name}  "
              f"(then BASE_URL=http://localhost:8081)\n  bench: python endpoint.py bench {name} <run-name>")
    else:
        sys.exit(1)


def wait_endpoint(sm, name, timeout_min=90):
    t0, last = time.time(), None
    while True:
        d = sm.describe_endpoint(EndpointName=name)
        st = d["EndpointStatus"]
        if st != last:
            log(f"{name}: {st} after {(time.time() - t0) / 60:.1f} min" + (f" ({d['FailureReason']})" if d.get("FailureReason") else ""))
            last = st
        if st in ("InService", "Failed", "OutOfService") or (st == "UpdateRollbackFailed"):
            if st != "InService":
                print(f"  logs: python endpoint.py logs {name}")
            return st
        if time.time() - t0 > timeout_min * 60:
            log(f"{name} still {st} after {timeout_min} min; check python endpoint.py status/logs {name}")
            return st
        time.sleep(30)


def _delete_config_and_model(sm, config_name):
    try:
        cfg = sm.describe_endpoint_config(EndpointConfigName=config_name)
        sm.delete_endpoint_config(EndpointConfigName=config_name)
        for v in cfg["ProductionVariants"]:
            sm.delete_model(ModelName=v["ModelName"])
        log(f"deleted endpoint config and model {config_name}")
    except sm.exceptions.ClientError as e:
        log(f"could not delete {config_name}: {e}")


def deploy_local(name, image, model_uri, env, sess):
    """Run the hosting image the way SageMaker does (entry point, /opt/ml/model, port 8080) on this desktop."""
    model_dir = Path.home() / "sagemaker-local" / "models" / model_uri[5:].strip("/").replace("/", "_")
    if not (model_dir / "config.json").exists():
        log(f"copying {model_uri} to {model_dir}")
        model_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["aws", "s3", "sync", "--only-show-errors", model_uri, str(model_dir)], check=True)
    container = f"sm-endpoint-{name}"[:63]
    subprocess.run(["docker", "rm", "-f", container], capture_output=True)
    cmd = ["docker", "run", "-d", "--name", container, "--gpus", "all", "--shm-size=32g", "--network", "host",
           "-v", f"{model_dir}:/opt/ml/model:ro"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    subprocess.run(cmd + [image, "serve"], check=True, stdout=subprocess.DEVNULL)
    log(f"started {container}; waiting for http://localhost:8080/ping (logs: docker logs -f {container})")
    t0 = time.time()
    while time.time() - t0 < 1800:
        try:
            if urllib.request.urlopen("http://localhost:8080/ping", timeout=5).status == 200:
                log(f"ready after {(time.time() - t0) / 60:.1f} min: http://localhost:8080 (/ping, /invocations, /v1/...)")
                return
        except Exception:
            pass
        if subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", container], capture_output=True,
                          text=True).stdout.strip() != "true":
            sys.exit(f"{container} exited; docker logs {container}")
        time.sleep(10)
    sys.exit("not ready after 30 min")


# ---------------------------------------------------------------------------------------------------------------------
# status / logs / list / invoke / delete
# ---------------------------------------------------------------------------------------------------------------------

def describe(sess, name):
    sm = sess.client("sagemaker")
    d = sm.describe_endpoint(EndpointName=name)
    cfg = sm.describe_endpoint_config(EndpointConfigName=d["EndpointConfigName"])
    v = cfg["ProductionVariants"][0]
    model = sm.describe_model(ModelName=v["ModelName"])
    return d, v, model


def cmd_status(a):
    sess = utils.session()
    name = _endpoint_name(a.endpoint)
    d, v, model = describe(sess, name)
    c = model["PrimaryContainer"]
    rv = (d.get("ProductionVariants") or [{}])[0]
    print(f"{name}: {d['EndpointStatus']}" + (f" ({d['FailureReason']})" if d.get("FailureReason") else ""))
    print(f"  instances: {rv.get('CurrentInstanceCount', '?')} x {v['InstanceType']} (desired "
          f"{rv.get('DesiredInstanceCount', v['InitialInstanceCount'])})")
    print(f"  model:     {c.get('ModelDataSource', {}).get('S3DataSource', {}).get('S3Uri')} "
          f"(served as {c.get('Environment', {}).get('SERVED_MODEL_NAME')})")
    print(f"  image:     {c['Image'].split('/')[-1]}")
    print(f"  settings:  " + " ".join(f"{k}={val}" for k, val in sorted(c.get("Environment", {}).items())
                                     if k not in ("SERVED_MODEL_NAME",)))
    print(f"  created {d['CreationTime']:%Y-%m-%d %H:%M} UTC, updated {d['LastModifiedTime']:%Y-%m-%d %H:%M} UTC")


def cmd_logs(a):
    logs = utils.session().client("logs")
    name = _endpoint_name(a.endpoint)
    group = f"/aws/sagemaker/Endpoints/{name}"
    tokens = {}
    while True:
        try:
            streams = logs.describe_log_streams(logGroupName=group, orderBy="LastEventTime", descending=True,
                                                limit=10)["logStreams"]
        except logs.exceptions.ResourceNotFoundException:
            streams = []
            if not a.follow:
                sys.exit(f"no logs yet ({group})")
        for st in streams[::-1]:
            s = st["logStreamName"]
            while True:
                kw = {"nextToken": tokens[s]} if s in tokens else ({"startFromHead": True} if a.follow else {"limit": a.lines})
                r = logs.get_log_events(logGroupName=group, logStreamName=s, **kw)
                for e in r["events"]:
                    print((f"[{s.split('/')[-1][-12:]}] " if len(streams) > 1 else "") + e["message"].rstrip())
                done = r["nextForwardToken"] == tokens.get(s) or not r["events"]
                tokens[s] = r["nextForwardToken"]
                if done or not a.follow:
                    break
        if not a.follow:
            return
        time.sleep(10)


def cmd_list(a):
    sm = utils.session().client("sagemaker")
    for page in sm.get_paginator("list_endpoints").paginate(SortBy="CreationTime", SortOrder="Descending"):
        for e in page["Endpoints"]:
            print(f"{e['EndpointName']:<40} {e['EndpointStatus']:<12} created {e['CreationTime']:%Y-%m-%d %H:%M} UTC")


def cmd_invoke(a):
    sess = utils.session()
    name = _endpoint_name(a.endpoint)
    _, _, model = describe(sess, name)
    served = model["PrimaryContainer"].get("Environment", {}).get("SERVED_MODEL_NAME")
    body = {"model": served, "messages": [{"role": "user", "content": a.prompt}], "max_tokens": a.max_tokens,
            "stream": a.stream}
    rt = sess.client("sagemaker-runtime")
    t0 = time.time()
    if a.stream:
        r = rt.invoke_endpoint_with_response_stream(EndpointName=name, Body=json.dumps(body), ContentType="application/json")
        first, buf = None, b""
        for ev in r["Body"]:
            buf += ev.get("PayloadPart", {}).get("Bytes", b"")
            while b"\n\n" in buf:
                line, buf = buf.split(b"\n\n", 1)
                line = line.decode().removeprefix("data: ").strip()
                if not line or line == "[DONE]":
                    continue
                delta = json.loads(line)["choices"][0].get("delta", {}).get("content") or ""
                if delta and first is None:
                    first = time.time() - t0
                print(delta, end="", flush=True)
        print(f"\n[time to first token {first:.2f} s, total {time.time() - t0:.2f} s]")
    else:
        r = json.loads(rt.invoke_endpoint(EndpointName=name, Body=json.dumps(body), ContentType="application/json")["Body"].read())
        print(r["choices"][0]["message"]["content"])
        print(f"[{r['usage']['completion_tokens']} tokens in {time.time() - t0:.2f} s]")


def cmd_delete(a):
    sm = utils.session().client("sagemaker")
    name = _endpoint_name(a.endpoint)
    d = sm.describe_endpoint(EndpointName=name)
    sm.delete_endpoint(EndpointName=name)
    log(f"deleting endpoint {name}")
    _delete_config_and_model(sm, d["EndpointConfigName"])


# ---------------------------------------------------------------------------------------------------------------------
# proxy / bench
# ---------------------------------------------------------------------------------------------------------------------

def cmd_proxy(a):
    import proxy
    proxy.serve(_endpoint_name(a.endpoint), a.port, a.host)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def cmd_bench(a):
    """bench/run_vllm_bench.sh against the endpoint through an in-process proxy, in the server image's client
    container, with results where bench/client.sh puts them and a server-context.json for bench/parse_results.py."""
    import proxy
    sess = utils.session()
    name = _endpoint_name(a.endpoint)
    d, v, model = describe(sess, name)
    env = model["PrimaryContainer"].get("Environment", {})
    port = _free_port()
    ready = threading.Event()
    threading.Thread(target=proxy.serve, args=(name, port, "127.0.0.1", ready), daemon=True).start()
    ready.wait(60)
    results = Path(a.results_root) / a.run
    results.mkdir(parents=True, exist_ok=True)
    mirror = Path(a.mirror_root) / a.run
    tp = int(env.get("TENSOR_PARALLEL_SIZE", 1))
    gpus = {"ml.g6e.xlarge": 1, "ml.g6e.2xlarge": 1, "ml.g6e.4xlarge": 1, "ml.g6e.8xlarge": 1, "ml.g6e.16xlarge": 1,
            "ml.g6e.12xlarge": 4, "ml.g6e.24xlarge": 4, "ml.g6e.48xlarge": 8, "ml.p4d.24xlarge": 8,
            "ml.p5.48xlarge": 8}.get(v["InstanceType"])
    replicas = (gpus // tp if gpus else 1) * int((d.get("ProductionVariants") or [{}])[0].get("CurrentInstanceCount", 1))
    (results / "server-context.json").write_text(json.dumps({
        "model": env.get("SERVED_MODEL_NAME"), "server_image": model["PrimaryContainer"]["Image"].split("/")[-1],
        "dtype": "auto", "tp": tp, "max_model_len": env.get("MAX_MODEL_LEN"), "max_num_seqs": env.get("MAX_NUM_SEQS"),
        "instance_type": v["InstanceType"], "lnc": None, "neuron_stack": None, "servers_running": replicas,
        "target": f"sagemaker:{name}", "replicas_loaded": replicas, "replica_slots": replicas,
        "kv_admission_cap": None}, indent=2))
    (results / "harness-rev.txt").write_text(utils.git_commit(ROOT) + "\n")
    # The client tokenizes prompts with the served model's own tokenizer: its files (everything but the weights)
    # from the endpoint's S3 model prefix, in a directory of this user's.
    model_uri = model["PrimaryContainer"].get("ModelDataSource", {}).get("S3DataSource", {}).get("S3Uri")
    tok_dir = Path.home() / "sagemaker-local" / "tokenizers" / name
    if a.tokenizer:
        tok_mount, tokenizer = [], a.tokenizer
    else:
        tok_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["aws", "s3", "sync", "--only-show-errors", model_uri, str(tok_dir), "--exclude", "*.safetensors",
                        "--exclude", "*.bin", "--exclude", "*.pt", "--exclude", "*.pth"], check=True)
        tok_mount, tokenizer = ["-v", f"{tok_dir}:/tokenizer:ro"], "/tokenizer"
    cmd = ["docker", "run", "--rm", "--network", "host", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
           "-w", "/tmp", "-v", f"{ROOT / 'bench'}:/bench:ro", "-v", f"{results}:/results", *tok_mount,
           "-e", "HF_HOME=/tmp/hf", "-e", f"BASE_URL=http://127.0.0.1:{port}",
           "-e", f"MODEL={env.get('SERVED_MODEL_NAME')}", "-e", f"TOKENIZER={tokenizer}", "-e", "RESULTS_DIR=/results"]
    if mirror.parent.is_dir():
        mirror.mkdir(parents=True, exist_ok=True)
        cmd += ["-v", f"{mirror}:/mirror", "-e", "MIRROR_DIR=/mirror"]
    for e in a.e or []:
        cmd += ["-e", e]
    cmd += ["--entrypoint", "bash", a.client_image, "/bench/run_vllm_bench.sh"]
    log(f"bench {a.run} against {name} ({replicas} replica(s) on {v['InstanceType']}); results {results}")
    with open(results / "client.log", "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    if mirror.is_dir():
        subprocess.run(["cp", "-p", str(results / "client.log"), str(results / "server-context.json"),
                        str(results / "harness-rev.txt"), str(mirror)])
    cells = sorted(p for p in results.glob("vllmbench_in*_out*_c*.json") if p.stem.rsplit("_c", 1)[-1].isdigit())
    failed = [l.split()[1] for l in (results / "client.log").read_text().splitlines() if l.startswith("WARN:") and "failed" in l]
    if failed or not cells:
        log(f"{len(failed)} cell(s) failed ({', '.join(failed) or 'no results'}); see {results / 'client.log'}")
        rc = rc or 1
    log(f"exit {rc}: {len(cells)} cell(s) in {results}; analyse: python3 bench/parse_results.py --results-dir {results}")
    sys.exit(rc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("deploy")
    p.add_argument("config", help="examples/<server>-<engine>/<model>.yaml")
    p.add_argument("--model", help="serve this model instead of the config's: an S3 prefix holding a Hugging Face "
                                   "model (e.g. a training run's .../results/checkpoint-500.hf_model/) or a local directory")
    p.add_argument("--served_model_name", help="model name clients send (default: the Hugging Face id, or the endpoint name)")
    p.add_argument("--name", help="endpoint name (default: endpoint.name of the config)")
    p.add_argument("--instance_type")
    p.add_argument("--instance_count", type=int)
    p.add_argument("--env", action="append", metavar="K=V", help="server setting, e.g. MAX_NUM_SEQS=32; repeatable")
    p.add_argument("--local", action="store_true", help="run the hosting image on this desktop (port 8080) instead")
    p.add_argument("--no_wait", action="store_true")
    p.add_argument("--rebuild_image", action="store_true")
    p.add_argument("--s3_bucket")
    p.add_argument("--role")
    for n in ("status", "delete"):
        sub.add_parser(n).add_argument("endpoint", nargs="?")
    p = sub.add_parser("logs")
    p.add_argument("endpoint", nargs="?")
    p.add_argument("--follow", action="store_true")
    p.add_argument("--lines", type=int, default=100)
    p = sub.add_parser("invoke")
    p.add_argument("endpoint", nargs="?")
    p.add_argument("--prompt", default="In two sentences, what is Amazon SageMaker?")
    p.add_argument("--max_tokens", type=int, default=256)
    p.add_argument("--stream", action="store_true")
    p = sub.add_parser("proxy")
    p.add_argument("endpoint", nargs="?")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--host", default="127.0.0.1")
    p = sub.add_parser("bench")
    p.add_argument("endpoint", nargs="?")
    p.add_argument("run", help="run name: results in <results_root>/<run>")
    p.add_argument("-e", action="append", metavar="K=V", help="run_vllm_bench.sh setting, e.g. SHAPES=4096:256")
    p.add_argument("--tokenizer", help="tokenizer for the client (default: the tokenizer files of the endpoint's model)")
    p.add_argument("--client_image", default="openai_server-vllm:cuda", help="image with vllm bench serve")
    p.add_argument("--results_root", default="/tmp/results")
    p.add_argument("--mirror_root", default=str(Path.home() / "efs/lab/results"))
    sub.add_parser("list")
    a = ap.parse_args()
    # bench takes a run name as its only positional when the endpoint is the last one deployed
    if a.cmd == "bench" and a.endpoint and a.run is None:
        a.endpoint, a.run = None, a.endpoint
    {"deploy": cmd_deploy, "status": cmd_status, "logs": cmd_logs, "list": cmd_list, "invoke": cmd_invoke,
     "proxy": cmd_proxy, "bench": cmd_bench, "delete": cmd_delete}[a.cmd](a)


if __name__ == "__main__":
    main()
