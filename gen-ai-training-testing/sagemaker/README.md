# Training pipelines on Amazon SageMaker

Run the training flows of this directory (fine-tune → convert → test, ...) as
[Amazon SageMaker Pipelines](https://docs.aws.amazon.com/sagemaker/latest/dg/pipelines.html), from the desktop, with
the same code and commands as the local runs. Each step of a pipeline runs as a SageMaker training job on its own
instances. The steps run in order and share data and checkpoints.

This is adapted from the
[distributed-training-pipeline](https://github.com/aws/amazon-sagemaker-examples/tree/default/advanced_functionality/distributed-training-pipeline)
example in amazon-sagemaker-examples: its pipeline spec, its step-script template, its `launch.py` entry point and its
storage choice of FSx for Lustre when available and S3 otherwise.

## How it works

| | |
|---|---|
| **Recipe** | `examples/<framework>/<recipe>/pipeline.yaml` names the framework and the Hugging Face models, and lists the steps. Each step's YAML gives its instance type, command and arguments. |
| **Code** | The framework directory (`../accelerate`, ...) is staged as the jobs' source directory, together with `launch.py`. Local datasets, results and caches are left out. SageMaker runs your working tree. |
| **Step scripts** | Each step's YAML is rendered into a shell script (`templates/train_script.j2`) that `launch.py` runs. `python pipeline.py render <recipe>` shows them. |
| **Image** | `containers/Dockerfile.<framework>` plus `containers/Dockerfile.sagemaker`, which adds only the SageMaker training toolkit and the AWS CLI. It is pushed to ECR as `gen-ai-training-<framework>:<hash of the two Dockerfiles>`, and the build and push are skipped while ECR has that tag. |
| **Models** | Uploaded from the desktop's Hugging Face cache (or downloaded) to `s3://<bucket>/llm-training/huggingface/hub/` in the hub cache layout, once per revision. Each job copies them into its `$HF_HOME`, so the scripts load `Qwen/Qwen3-8B` as they do locally. Gated models use `~/.hf_token` on the desktop; the token is not passed to the jobs. |
| **Storage** | If the desktop mounts an **FSx for Lustre** file system, the jobs mount it in its VPC, with the run's work area read-write and the models read-only. Otherwise the run's work area is **S3** (`s3://<bucket>/llm-training/runs/<pipeline>/<run>/work`), which SageMaker syncs into each step at `/opt/ml/checkpoints` and back. Either way a step sees it as `$WORK_DIR`. |
| **Tracking** | Steps run with `--tracking sagemaker` by default: MLflow on the SageMaker managed MLflow App, in an experiment named after the pipeline (see [Monitoring and Logging](../README.md#monitoring-and-logging)). Runs are tagged with the pipeline, the run and the training job, and the test step adds its BERTScore to the training run. |

The bucket and the SageMaker execution role are the desktop's: `$desktop_s3_bucket` and `$desktop_role_arn`, set by the
desktop CloudFormation stack. The instance role trusts SageMaker and has `AmazonSageMakerFullAccess`.

Multi-node steps (`instance_count` > 1) need FSx for Lustre: rank 0 prepares the data and every rank writes its shard
of the FSDP checkpoints into `$WORK_DIR`, which must be shared. With S3 storage, `pipeline.py` refuses multi-node steps.
An FSx file system's data repository is assumed to be linked to the bucket, so `s3://<bucket>/<path>` is
`/<mount name>/<path>` on the file system, as in the example. With FSx the jobs run in the file system's subnets, and
need a NAT gateway (or VPC endpoints) to reach the Hugging Face Hub, S3 and MLflow.

## Setup

On the desktop, once:

```bash
cd gen-ai-training-testing/sagemaker
python3 -m venv ~/.venvs/sagemaker && source ~/.venvs/sagemaker/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# create or update the pipeline and start it
python pipeline.py run examples/accelerate/qwen3-8b-sft/pipeline.yaml

# watch it
python pipeline.py status              # each step: state, duration, training job
python pipeline.py logs --follow       # stream the steps' CloudWatch logs until the run ends
python pipeline.py list                # pipelines and their latest runs
python pipeline.py stop
```

The run also appears in SageMaker Studio under **Pipelines**, with the step graph, the state of each step and its logs.
[pipeline.ipynb](pipeline.ipynb) walks through the same steps cell by cell.

Options of `run`:

| Option | |
|---|---|
| `--args STEP="ARGS"` | Extra arguments for a step's command, after the recipe's, so they override it. Repeatable, e.g. `--args finetune="--max_steps 500 --eval_steps 100"` |
| `--instance_type T` | Instance type of every GPU step, e.g. `ml.p4d.24xlarge` (default in the recipes: `ml.g6e.48xlarge`) |
| `--steps a,b` | Run only these steps of the recipe |
| `--from_run RUN` | Reuse the work area (data, checkpoints) of an earlier run, e.g. `--steps test --from_run 2026-11-28-18-02-18` to retest. `RUN` is the run timestamp that `run` prints. |
| `--local` | Run the step scripts with docker on this desktop instead: the same image, scripts, SageMaker directory layout and S3 models, with the work area under `~/sagemaker-local/<pipeline>/<run>/work` (`--local_dir`). This is a quick check of a recipe before using SageMaker instances. |
| `--follow` | After starting, stream the logs until the run ends |
| `--tracking`, `--mlflow_experiment` | `--tracking` of the training scripts (default `sagemaker`); MLflow experiment (default: the pipeline name) |
| `--storage auto\|fsx\|s3` | `auto` (default): FSx for Lustre if mounted, else S3 |
| `--warm_pool_minutes N` | Keep each step's instances for the next step (needs SageMaker warm pool quota) |
| `--rebuild_image` | Build and push the image even if ECR has its tag |
| `--s3_bucket`, `--s3_prefix`, `--role`, `--hf_cache` | Defaults: `$desktop_s3_bucket`, `llm-training`, `$desktop_role_arn`, the desktop's Hugging Face caches |

Each run writes its staged code, step scripts, pipeline definition and image build log to
`build/<pipeline>/<run>/` (git-ignored). The jobs' output (`output.tar.gz`, with each step's log) is under
`s3://<bucket>/llm-training/runs/<pipeline>/<run>/outputs`.

## Recipes

| Recipe | Steps | Instances | Tested |
|---|---|---|---|
| [accelerate/qwen3-8b-sft](examples/accelerate/qwen3-8b-sft) | `finetune`: LoRA SFT of Qwen3-8B on dolphin (`text/peft_accelerate.py`, FSDP); `convert`: merge the last checkpoint into a Hugging Face model; `test`: vLLM generation on the test split and BERTScore | 1 × `ml.g6e.48xlarge` (8× L40S 48 GB) per step; `ml.p4d.24xlarge` (8× A100 40 GB) with `--instance_type` | SageMaker `ml.g6e.48xlarge` (all three steps) and `--local` |
| [accelerate/qwen3-vl-8b-sft](examples/accelerate/qwen3-vl-8b-sft) | `finetune`: LoRA SFT of Qwen3-VL-8B-Instruct on 40,000 LLaVA-NeXT samples (`multimodal/vision_language/peft_accelerate.py`, FSDP); `test`: vLLM answers to the held-out image questions and BERTScore (`multimodal/vision_language/test_checkpoint.py`, which merges the LoRA adapter first) | as above | `--local` |
| [accelerate/qwen3.5-9b-sft](examples/accelerate/qwen3.5-9b-sft) | The same two steps for Qwen3.5-9B (natively multimodal, hybrid linear/full attention; `qwen3.5` adapter) | as above | `--local` |

The recipes use the 8× L40S batch splits from the framework READMEs, with the same effective batch as the H100
defaults: text SFT 2 sequences per GPU × 4 accumulation steps (64 per step), VLM SFT 1 × 16 (128 per step).

### Notes from testing on SageMaker

- **Same results as locally.** `accelerate/qwen3-8b-sft` with 20 fine-tuning steps gave the same eval losses on
  `ml.g6e.48xlarge` as with `--local` on 8× H100, and BERTScore 0.8374 against 0.8368. The convert and test steps found
  the fine-tune step's checkpoints and MLflow run through the S3 work area, and the test step's score was added to the
  fine-tune step's MLflow run.
- **Capacity.** Each step is a separate training job on new instances. When an instance type is scarce in the region,
  each step can wait for capacity ("Training job waiting for capacity"); in testing in us-east-2, g6e steps waited from
  25 minutes to over 2 hours. `--warm_pool_minutes` keeps a step's instances for the next step of the same type, given
  warm pool quota.
- **Slow GPU communication on `ml.g6e.48xlarge`.** In the training container the eight L40S GPUs have no peer-to-peer
  access (PCIe Gen4 ×8 links across two NUMA nodes), so NCCL goes through host memory: an 8-GPU all-reduce reaches
  about 3 GiB/s bus bandwidth (8× H100 with NVLink: 400 GiB/s). No NCCL setting tested improved it (more channels,
  `NCCL_SHM_USE_CUDA_MEMCPY`, protocol). GPU compute is normal (about 220 TFLOPS bf16 per GPU, against about
  790 on H100). FSDP all-gathers the whole model for every micro-batch, which this bandwidth slows down: LoRA SFT of Qwen3-8B at 2 × 4 ran at 44.7 s/step, against 8.0 s/step for the same split on 8× H100, about
  1.6 times what the compute difference alone predicts. Fewer, larger micro-batches reduce the communication per step.

To add a recipe, copy one and edit its YAML files. A step YAML has these keys:

```yaml
resources:                 # SageMaker instances for the step
  instance_count: 1
  instance_type: ml.g6e.48xlarge
  volume_size: 500
accelerate_config: peft_accelerate_config.yaml   # optional: adapted to the job's nodes, as $ACCELERATE_CONFIG
train:
  distribution: torch      # export PET_NNODES / PET_NODE_RANK / PET_MASTER_ADDR / ... (launch.py)
  max_run: 432000          # seconds
  env:                     # exported before the command
    - name: TOKENIZERS_PARALLELISM
      value: "false"
  command: [accelerate, launch]
  args:                    # the same arguments as locally; $WORK_DIR is shared by the run's steps
    - --config_file=$ACCELERATE_CONFIG
    - text/peft_accelerate.py
    - --output_dir=$WORK_DIR/results
pre_script: []             # shell lines before the command
post_script: []            # shell lines after it, e.g. a check that it wrote its output
```
