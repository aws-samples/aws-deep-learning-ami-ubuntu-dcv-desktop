# Gen AI Training Testing

Comprehensive fine-tuning frameworks for Large Language Models using multiple distributed training approaches on [AWS Deep Learning Desktop](https://github.com/aws-samples/aws-deep-learning-ami-ubuntu-dcv-desktop).

## Overview

This directory provides four frameworks for fine-tuning LLMs with Parameter-Efficient Fine-Tuning (PEFT) or full fine-tuning. Each framework offers unique advantages for different use cases and infrastructure setups.

**Frameworks:**
* [NeMo 2.0](./nemo2/) - NVIDIA's enterprise-grade framework with Megatron-LM
* [PyTorch Lightning (PTL)](./ptl/) - Flexible framework with FSDP and custom training loops
* [Hugging Face Accelerate](./accelerate/) - Simplified distributed training with Trainer API
* [Ray Train](./ray_train/) - Scalable training with Ray's distributed orchestration

**Common Features:**
* Parameter-Efficient Fine-Tuning (LoRA) and full fine-tuning support
* Generalized HuggingFace dataset pipeline with flexible templates
* Multi-node, multi-GPU distributed training
* Automatic checkpoint conversion to HuggingFace format
* Comprehensive testing and evaluation scripts
* Docker containerization for reproducibility
* A smoke test of every training script ([tests/smoke.sh](#smoke-test))
* Optional runs on Amazon SageMaker: each flow as a [SageMaker Pipeline](./sagemaker/) of training jobs, with the same code and commands

**Supported Hardware:**
* NVIDIA GPUs (A100, H100, etc.). None of the four frameworks supports AWS Trainium/Inferentia.

## Quick Comparison

| Framework | Best For | Key Advantage | Complexity |
|-----------|----------|---------------|------------|
| **NeMo 2.0** | Very large models (70B+), production deployments | Tensor/pipeline parallelism, Megatron optimizations | High |
| **PyTorch Lightning** | Custom training logic, research | Full control, flexible callbacks | Medium |
| **Accelerate** | Quick experiments, standard workflows | Simple API, minimal code | Low |
| **Ray Train** | Multi-cluster, fault tolerance | Distributed orchestration, auto-recovery | Medium |

## Framework Details

### [NeMo 2.0](./nemo2/)

NVIDIA's enterprise framework built on Megatron-LM for training very large models.

**Key Features:**
* Tensor and pipeline parallelism for 100B+ parameter models
* Megatron-LM optimizations for maximum performance
* Advanced memory optimizations (activation checkpointing, CPU offload)
* Comprehensive monitoring and profiling tools

**Best For:**
* Models 70B+ parameters
* Production deployments requiring maximum efficiency
* Multi-node training with complex parallelism strategies

**Documentation:** [nemo2/README.md](./nemo2/README.md)

---

### [PyTorch Lightning (PTL)](./ptl/)

Flexible framework with FSDP for custom training workflows and research.

**Key Features:**
* Full control over training loop with Lightning modules
* FSDP (Fully Sharded Data Parallel) for memory efficiency
* Flash Attention 2 for faster training
* Extensive callback system for customization
* vLLM integration for fast checkpoint testing

**Best For:**
* Research projects requiring custom training logic
* Models 8B-70B parameters
* Teams familiar with PyTorch Lightning

**Documentation:** [ptl/README.md](./ptl/README.md)

---

### [Hugging Face Accelerate](./accelerate/)

Simplified distributed training using Hugging Face Trainer API.

**Key Features:**
* Minimal code with Trainer API
* FSDP configuration via YAML
* Seamless HuggingFace ecosystem integration
* Easy multi-node setup
* Gradient checkpointing and mixed precision

**Best For:**
* Quick experiments and prototyping
* Standard fine-tuning workflows
* Teams familiar with HuggingFace ecosystem
* Models 8B-70B parameters

**Documentation:** [accelerate/README.md](./accelerate/README.md)

---

### [Ray Train](./ray_train/)

Distributed training with Ray's orchestration for fault tolerance and scalability.

**Key Features:**
* Automatic fault tolerance with configurable retries
* Ray ecosystem integration (Tune, Serve, etc.)
* Distributed checkpointing
* Flexible resource management
* FSDP support with HuggingFace Trainer

**Best For:**
* Multi-cluster deployments
* Long-running training jobs requiring fault tolerance
* Integration with Ray ecosystem (hyperparameter tuning, serving)
* Models 8B-70B parameters

**Documentation:** [ray_train/README.md](./ray_train/README.md)

## Common Workflow

All frameworks follow a similar workflow:

### 1. Dataset Preparation

Each framework uses `HFDatasetConfig` for flexible dataset loading.

Datasets are automatically:
* Downloaded from HuggingFace
* Converted to JSONL format
* Split into train/validation/test sets
* Cached in `datasets/{dataset_name}/{config}/train={%}-val={%}-test={%}/`

### 2. Training

Each framework provides CLI arguments for configuration.

### 3. Testing Checkpoints

All frameworks include testing scripts.

Tests automatically:
* Find latest checkpoint
* Load and merge LoRA weights (if applicable)
* Run inference on test set
* Evaluate with BERTScore

### 4. Converting to HuggingFace Format

All frameworks support conversion to standard HuggingFace format:

By default, LoRA weights are merged into the base model for maximum compatibility with deployment tools (vLLM, TGI, etc.).

## Docker Containers

All frameworks provide Docker containers for reproducibility.

## LoRA vs Full Fine-Tuning

All frameworks support both LoRA (Parameter-Efficient Fine-Tuning) and full fine-tuning:

### LoRA (Default)

**Advantages:**
* Significantly lower memory requirements
* Faster training
* Smaller checkpoint sizes
* Can train larger models on same hardware

### Full Fine-Tuning

**Advantages:**
* Potentially better performance
* No adapter overhead at inference
* Full model customization


**Note:** Full fine-tuning requires significantly more GPU memory and uses different learning rates.

## Checkpoint Management

### Checkpoint Formats

| Framework | Training Format | Converted Format |
|-----------|----------------|------------------|
| NeMo 2.0 | NeMo checkpoint (context/ + weights/) | HuggingFace |
| PyTorch Lightning | .ckpt (PyTorch Lightning) | HuggingFace |
| Accelerate | HuggingFace checkpoint-* | HuggingFace |
| Ray Train | HuggingFace checkpoint-* | HuggingFace |

### LoRA Merging

By default, all frameworks merge LoRA weights into the base model during conversion.

## Monitoring and Logging

Every training script takes `--tracking`, the same in all four frameworks:

| `--tracking` | Where runs go |
|---|---|
| `tensorboard` (default) | TensorBoard event files in the output directory |
| `sagemaker` | MLflow on an **Amazon SageMaker managed MLflow App**, falling back to local SQLite if it is not available |
| `mlflow` | MLflow at `$MLFLOW_TRACKING_URI` (else local SQLite) |
| `mlflow-local` | MLflow in `sqlite:///$HOME/mlflow/mlflow.db` |
| `wandb` | Weights & Biases (`--use_wandb` is an alias) |
| `none` | no tracking |

**SageMaker managed MLflow.** On first use the scripts find or create an MLflow App called `gen-ai-training-mlflow`
(`--mlflow_app_name` to change it) in the desktop's region, with its artifact store in `s3://<bucket>/mlflow` and the
desktop's instance role as its execution role. The bucket is `$desktop_s3_bucket`, which the desktop CloudFormation
template (`deep-learning-ubuntu-desktop.yaml`) sets from its `S3Bucket` parameter; `MLFLOW_S3_URI=s3://…` overrides it.
Creating the app takes several minutes once, and the app is billed while it exists (`aws sagemaker delete-mlflow-app
--arn <arn>` removes it). Requests are signed with the instance role through the `sagemaker-mlflow` plugin, so no
login is needed. If no bucket is set or SageMaker refuses, the run continues with local SQLite and records why in the
`tracking_fallback` tag.

Pass the desktop variables into the container:

```bash
docker run --gpus all -it --rm -e desktop_s3_bucket -e desktop_role_arn ... <image>
```

**What is recorded.** Each MLflow run (experiment `<framework>-<task>`, e.g. `accelerate-sft`; `--mlflow_experiment`
to change it) carries the script's configuration as params, the training and evaluation metrics, and tags for the
framework, script, model, dataset, per-GPU batch × gradient accumulation, GPUs, mode (LoRA or full), and the git commit
and image when passed as `GIT_COMMIT` / `TRAINING_IMAGE`. The run id is written to `<output_dir>/mlflow_run.json`, and
the checkpoint test scripts add their BERTScore (`eval_bertscore_f1`) to the run that produced the checkpoint.
Checkpoints are recorded as paths and never uploaded.

**Opening the UI.** `python <framework>/…/tracking.py url` prints a presigned URL for the SageMaker MLflow App (or the
`mlflow ui` command for local SQLite).

## Running on Amazon SageMaker

[sagemaker/](./sagemaker/) runs these training flows as Amazon SageMaker Pipelines from the desktop. Each step
(fine-tune, convert, test, ...) is a SageMaker training job running the framework's code and container, with the same
commands and arguments as locally:

```bash
cd sagemaker
python pipeline.py run examples/accelerate/qwen3-8b-sft/pipeline.yaml     # build/push the image, start the pipeline
python pipeline.py logs --follow
```

Steps share data and checkpoints through FSx for Lustre if the desktop mounts it, else through S3 (the desktop's
bucket). Metrics go to the SageMaker managed MLflow App. `--local` runs the same step scripts with docker on the
desktop. See [sagemaker/README.md](./sagemaker/README.md).

## Smoke Test

`tests/smoke.sh` runs every training script for a few steps in its framework's container, followed by the
checkpoint conversion and test where the framework has them: Accelerate (SFT, CPT, DPO, reward model, PPO, VLM SFT
for Qwen3-VL and Qwen3.5, VLM CPT), Ray Train (SFT, VLM SFT for Qwen3-VL and Qwen3.5), PyTorch Lightning and NeMo.
It checks that nothing is broken after an image, library or code change; it does not measure quality. It needs one
machine with 8 GPUs and the four images built as the framework READMEs describe; about 2 hours, most of it model
loading and data preparation.

```bash
tests/smoke.sh --list                  # test names
tests/smoke.sh                         # all, in order (later tests use earlier outputs: DPO the SFT model, ...)
tests/smoke.sh --only acc-vlm,acc-vlm-test
tests/smoke.sh --from ray-sft
```

`SMOKE_HOME` (default `~/smoke-home`) is the containers' `HOME` (prepared datasets, outputs and
`logs/<timestamp>/`, with one log per test and `summary.txt`); `HF_CACHE` (default `~/.cache/huggingface`) is the
Hugging Face cache, shared across runs. The exit status is the number of failed tests.

## Requirements

* AWS Deep Learning Desktop with NVIDIA GPU instances
* Docker and Docker Compose
* HuggingFace account and access token (for gated models)
* EFS mounted at `/home/ubuntu/efs` for model/dataset caching
* Sufficient GPU memory for target model size

## Additional Resources

* [NeMo 2.0 Documentation](https://docs.nvidia.com/nemo-framework/user-guide/latest/index.html)
* [PyTorch Lightning Documentation](https://lightning.ai/docs/pytorch/stable/)
* [HuggingFace Accelerate Documentation](https://huggingface.co/docs/accelerate/index)
* [Ray Train Documentation](https://docs.ray.io/en/latest/train/train.html)
* [PEFT Documentation](https://huggingface.co/docs/peft/index)
* [FSDP Documentation](https://pytorch.org/docs/stable/fsdp.html)

## Support

For framework-specific questions, refer to the individual README files:
* [NeMo 2.0 README](./nemo2/README.md)
* [PyTorch Lightning README](./ptl/README.md)
* [Accelerate README](./accelerate/README.md)
* [Ray Train README](./ray_train/README.md)
