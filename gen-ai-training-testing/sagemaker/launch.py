"""SageMaker entry point for a pipeline step: runs the step's generated shell script (hyperparameter script_file).

Adapted from the distributed-training-pipeline example in amazon-sagemaker-examples. With torch_distributed=true it
exports the PET_* variables (node count, rank, master address and port, processes per node) that torchrun and the
step scripts' accelerate config use. It also exports SAGEMAKER_JOB_NAME and adds it to TRACKING_TAGS, so MLflow runs
record the training job that produced them.
"""
import json
import os
import stat
import subprocess
import sys
from pathlib import Path


def main():
    runtime_env = json.loads(os.environ["SM_TRAINING_ENV"])
    hyperparameters = runtime_env.get("hyperparameters", {})
    script_file = hyperparameters.get("script_file", "script.sh")

    if str(hyperparameters.get("torch_distributed", "false")).lower() == "true":
        hosts = runtime_env["hosts"]
        num_gpus = int(runtime_env.get("num_gpus", 0))
        num_neurons = int(runtime_env.get("num_neurons", 0))
        os.environ["PET_NNODES"] = str(len(hosts))
        os.environ["PET_NPROC_PER_NODE"] = str(num_neurons or num_gpus or 1)
        os.environ["PET_NODE_RANK"] = str(hosts.index(runtime_env["current_host"]))
        os.environ["PET_MASTER_ADDR"] = str(runtime_env["master_hostname"])
        os.environ["PET_MASTER_PORT"] = str(hyperparameters.get("master_port", 44000))

    job_name = runtime_env.get("job_name", "")
    if job_name:
        os.environ["SAGEMAKER_JOB_NAME"] = job_name
        tags = [t for t in os.environ.get("TRACKING_TAGS", "").split(",") if t]
        os.environ["TRACKING_TAGS"] = ",".join(tags + [f"sagemaker_job={job_name}"])

    base_dir = Path(__file__).resolve().parent
    script_path = base_dir / script_file
    script_path.chmod(script_path.stat().st_mode | stat.S_IEXEC)
    print(f"invoking script: {script_path}", flush=True)

    process = subprocess.Popen([str(script_path)], cwd=base_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               encoding="utf-8", errors="replace", bufsize=1)
    for line in process.stdout:
        print(line, end="", flush=True)
    exitcode = process.wait()
    if exitcode != 0:
        raise RuntimeError(f"Step script {script_file} failed with exit code {exitcode}")


if __name__ == "__main__":
    main()
