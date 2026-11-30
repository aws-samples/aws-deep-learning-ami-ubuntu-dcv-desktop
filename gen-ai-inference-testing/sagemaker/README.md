# Inference servers on Amazon SageMaker endpoints

Deploy the inference servers of this directory as [Amazon SageMaker real-time
endpoints](https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints.html) from the desktop, and test them with
the same tools as local servers: `bench/run_vllm_bench.sh` (and the `slo-bench` skill), the Locust notebooks and
LiteLLM, through an OpenAI-compatible proxy on localhost.

Supported so far: `openai_server` with vLLM on CUDA (text and image + text models). See
[Design](#design) for how it relates to the
[large-model-inference-testing](https://github.com/aws/amazon-sagemaker-examples/tree/default/advanced_functionality/large-model-inference-testing)
example in amazon-sagemaker-examples.

## How it works

| | |
|---|---|
| **Config** | `examples/<server>-<engine>/<model>.yaml`: the model (Hugging Face id and revision), the server and its settings (the environment `launch.sh` passes: `TENSOR_PARALLEL_SIZE`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, ...) and the endpoint's instances. |
| **Image** | The server's own image (`containers/openai_server-vllm-cuda`, as `launch.sh` builds it) plus `containers/sagemaker/`, which bakes in the run script that `launch.sh` mounts and starts it the way SageMaker starts a container. Pushed to ECR as `gen-ai-inference-<server>-<engine>-<device>:<hash of its inputs>`; the build and push are skipped while ECR has that tag. |
| **Serving** | Unchanged from local runs: nginx on port 8080 in front of one vLLM server per `TENSOR_PARALLEL_SIZE` GPUs. vLLM answers SageMaker's `/ping` and `/invocations`; `/invocations` routes on the payload, so chat completions, completions and embeddings requests are sent as they are. |
| **Model** | From S3, which SageMaker copies to `/opt/ml/model` before the container starts. By default the Hugging Face snapshot, uploaded once per revision to `s3://$desktop_s3_bucket/llm-training/huggingface/hub/` (the layout the training pipelines use, so a model uploaded for training is not uploaded again). `--model` serves any Hugging Face model directory: an S3 prefix, e.g. a model fine-tuned by a [SageMaker training pipeline](../../gen-ai-training-testing/sagemaker/), or a local directory, which is uploaded. No Hugging Face token goes to the endpoint. |
| **Testing** | `proxy.py` serves an OpenAI-compatible API on localhost and forwards each request to the endpoint, signed with the desktop's credentials: streaming requests with `InvokeEndpointWithResponseStream`, passing the server-sent events through, others with `InvokeEndpoint`. Any tool that takes a base URL works unchanged. |

The endpoint runs as the desktop's instance role (`$desktop_role_arn`) and uses its bucket (`$desktop_s3_bucket`), both
set by the desktop CloudFormation stack.

## Setup

```bash
cd gen-ai-inference-testing/sagemaker
python3 -m venv ~/.venvs/sagemaker-endpoints && source ~/.venvs/sagemaker-endpoints/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python endpoint.py deploy examples/openai_server-vllm/qwen3-8b.yaml   # create (or update) the endpoint
python endpoint.py status                     # state, instances, model, image, settings
python endpoint.py logs --follow              # the server's CloudWatch logs
python endpoint.py invoke --stream            # one chat completion, with time to first token

python endpoint.py proxy --port 8081 &        # OpenAI-compatible API for the endpoint on localhost:8081
curl -s localhost:8081/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "Hello"}]}'

python endpoint.py bench my-sweep -e SHAPES="1024:128" -e CONCURRENCIES="1 4 16"   # bench/run_vllm_bench.sh
python3 ../bench/parse_results.py --results-dir /tmp/results/my-sweep

python endpoint.py list
python endpoint.py delete                     # endpoint, endpoint config and model
```

`[endpoint]` defaults to the last one deployed from this desktop. Options of `deploy`:

| Option | |
|---|---|
| `--model s3://.../ \| <dir>` | Serve this Hugging Face model directory instead of the config's model, e.g. `s3://<bucket>/llm-training/runs/<pipeline>/<run>/work/results/checkpoint-500.hf_model/` from a training pipeline |
| `--served_model_name` | The model name clients send (default: the Hugging Face id, or the endpoint name with `--model`) |
| `--name`, `--instance_type`, `--instance_count` | Override the config's endpoint |
| `--env K=V` | Server setting, e.g. `--env MAX_NUM_SEQS=32`; repeatable |
| `--local` | Run the hosting image on this desktop the way SageMaker runs it (entry point, `/opt/ml/model`, port 8080), with the model copied from S3 to `~/sagemaker-local/models/`. A quick check of an image or config before deploying. |
| `--no_wait`, `--rebuild_image`, `--s3_bucket`, `--role` | |

Deploying an existing endpoint name updates it in place: SageMaker starts the new instances, moves traffic once they
pass the health check, then removes the old ones; `endpoint.py` then deletes the superseded endpoint config and model.

`bench` runs `bench/run_vllm_bench.sh` in the server image's client container against an in-process proxy, with
results where `bench/client.sh` puts them (`/tmp/results/<run>`, mirrored to `~/efs/lab/results/<run>`) and a
`server-context.json` from the endpoint (instance type, TP, replicas) for `bench/parse_results.py`. Settings pass with
`-e`, as with `bench/client.sh`.

## Configs

| Config | Model | Instances |
|---|---|---|
| [openai_server-vllm/qwen3-8b.yaml](examples/openai_server-vllm/qwen3-8b.yaml) | Qwen3-8B | 1 × `ml.g6e.2xlarge` (1× L40S 48 GB), one vLLM server |
| [openai_server-vllm/qwen3-8b-4x.yaml](examples/openai_server-vllm/qwen3-8b-4x.yaml) | Qwen3-8B | 1 × `ml.g6e.12xlarge` (4× L40S), four vLLM servers behind nginx |
| [openai_server-vllm/qwen3-vl-8b.yaml](examples/openai_server-vllm/qwen3-vl-8b.yaml) | Qwen3-VL-8B-Instruct | 1 × `ml.g6e.2xlarge` |

## Tested

On `ml.g6e.2xlarge` (1× L40S) and `ml.g6e.12xlarge` (4× L40S) in us-east-2, with `qwen3-8b.yaml`,
`qwen3-8b-4x.yaml` and `qwen3-vl-8b.yaml`:

- `bench` sweeps (`vllm bench serve`, 1,024-token prompts, 128 output tokens, concurrency 1 to 64) with no failed
  requests, analysed by `bench/parse_results.py` unchanged; the four-replica endpoint scaled output throughput about
  3.7 times over the single replica at four times the concurrency. Measured numbers stay out of git (see
  [bench/README.md](../bench/README.md)); they are in `~/efs/lab/results/<run>`.

SageMaker's own overhead (CloudWatch `OverheadLatency`) averaged 7.3 ms per request (maximum 56 ms). Each endpoint was
InService 6 to 8.5 minutes after `deploy`, including copying the 16 GB model to the instance. Also tested: updating an
endpoint in place to a model fine-tuned by a SageMaker training pipeline (`--model .../checkpoint-20.hf_model/`), and
Qwen3-VL-8B answering an image question (base64 `image_url`) through the proxy.

## Measuring through SageMaker

- The proxy reaches only `/invocations`. vLLM's `/metrics` is not available, so `run_vllm_bench.sh` records no
  prefix-cache or preemption counters (they read 0); the endpoint's CloudWatch metrics (`ModelLatency`,
  `OverheadLatency`, GPU utilization) cover the server side.
- Latencies measured through the proxy include the network from the desktop to the endpoint and SageMaker's request
  routing (see `OverheadLatency` above).
- An endpoint serves one model: on `/invocations` vLLM's SageMaker router replaces the request's `model` field, so any
  name is answered by the endpoint's model. `/v1/models` through the proxy returns the served name.
- `run_vllm_bench.sh` probes `/tokenize` to align prompt lengths; through SageMaker it is not available, so the
  client tokenizes with the endpoint's tokenizer files (copied from its S3 model prefix to
  `~/sagemaker-local/tokenizers/<endpoint>`) and skips the alignment.

## Design

The amazon-sagemaker-examples notebook drives a YAML config through building a container, uploading a Hugging Face
snapshot, packaging a DJL `serving.properties` model archive, creating the model, endpoint config and endpoint, and
testing with its own boto3 client and Locust user. This directory keeps its config-driven deployment, the
once-per-revision model snapshot in S3 and its endpoint settings (download and health-check timeouts,
least-outstanding-requests routing), and differs where this repo already has the pieces:

- **No model archive or serving properties.** The servers here already meet SageMaker's container contract (nginx on
  8080; vLLM's `/ping` and `/invocations`), so the image only gains the run script. The model is an uncompressed S3
  prefix, which SageMaker copies faster than it extracts a `model.tar.gz` of the weights.
- **One test harness.** Instead of a separate SageMaker client, the proxy puts the endpoint behind the same
  OpenAI-compatible API as a local server, so local and SageMaker numbers come from the same tools.
- **Docker v2 image manifests.** SageMaker hosting rejects OCI image indexes and OCI image manifests (what `docker
  push` sends from Docker's containerd image store, and BuildKit's provenance attestations); the hosting image is pushed
  with `buildx --provenance=false ... oci-mediatypes=false`, and `endpoint.py` checks the manifest type in ECR.
- **A command-line tool** that can be rerun safely (deploying an existing endpoint updates it) and cleans up after
  itself, instead of notebook cells.
- **No SageMaker Python SDK**: endpoints need a few boto3 calls.
- **No Hugging Face token on the endpoint**: models come from S3.

One container per instance with this repo's nginx replicas matches the local runs. SageMaker inference components
(per-copy accelerator allocation and scaling, scale to zero) are the natural next step for serving several models or
scaling copies independently.
