# Neuron profiling for vLLM (native stack)

Scripts to serve a model with vLLM on AWS Neuron (the native TorchNeuron stack, `VLLM_NEURON_BACKEND=neuron_native`),
check its output, benchmark it, capture Neuron device and system profiles, and analyze those profiles: where a
graph run spends its time, how much HBM it reads, and how much time goes to collectives, DMA and host overhead.

They were written for a Qwen3-30B-A3B investigation on trn2.48xlarge (vLLM 0.32, SDK 2.34.1);
`examples/qwen3-30b-a3b-moe/` holds that model's settings, image and results.

## Layout

| Path | Role |
|---|---|
| `config.sh` | shared settings (model, paths, images), sourced by the shell scripts; every value can be set in the environment |
| `harness/serve.sh` | `docker run ... vllm serve` with TP/EP/async/bucket switches; `PROFILE=1` adds the profiler flags |
| `harness/wait_ready.sh` | poll `/v1/models` until ready; print the compile time or the error |
| `harness/check.py` | greedy correctness check: 4 prompts x 32 tokens against a reference (`--make-ref` writes one) |
| `harness/tiegap_cpu.py` | FP32 Hugging Face teacher-forced log-prob gap at each divergence: near-tie vs real error |
| `harness/bench.sh` | the repo's `bench/run_vllm_bench.sh` + `parse_results.py` against one server |
| `harness/bench_instance.sh` | one bench client per replica, all at once; instance throughput and worst replica p99 |
| `capture/profile_load.py` | `/start_profile`, N parallel requests, `/stop_profile`; in-flight mode for batch > 1 decode |
| `capture/capture.sh` | profile_load + profiler failure check + move the raw session to `$PROFILES_DIR/raw/<name>` |
| `capture/process_profile.sh` | `neuron-explorer view`: system JSON, summary JSON, parquet device tables |
| `analyze/prof_query.py` | one row per execution (graph run): instructions, span, HBM read; tells prefill from decode |
| `analyze/prof_decode.py` | one execution: per-engine busy time (interval union), top opcodes, top kernels/HLOs |
| `analyze/prof_kernels.py` | one execution: HBM read and union busy time per kernel family (by NKI source file) |
| `analyze/prof_overlap.py` | one execution: active, exclusive and share-weighted time per kernel family, and idle time |
| `analyze/prof_layers.py` | one execution: collectives (CcOp) and busy time of large-read custom-calls |
| `analyze/prof_spans.py` | one execution: custom-calls reading more than a threshold (MoE expert kernels), effective GB/s |
| `analyze/prof_dma.py` | one execution: compute vs DMA overlap, DMA queue concurrency, packet sizes |
| `analyze/prof_barrier.py` | a range of executions: span and barrier time (rank skew) per execution |
| `analyze/sys_timeline.py` | host submit times and period, device execution durations |
| `analyze/report.sh` | runs the main analyzers into one text report |

## Settings

Set `MODEL` (or `source examples/<model>/model.env`); the rest have defaults (`config.sh`):

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | required | served model name and Hugging Face id |
| `MODEL_PATH` | `/snapshots/huggingface/$MODEL` | checkpoint path inside the container |
| `SNAPSHOTS_DIR` | `$HOME/snapshots` | host directory mounted at `/snapshots` (as `launch.sh`) |
| `CACHE_DIR`, `CACHE_NAME` | `$HOME/cache`, none | host compile cache; `CACHE_NAME` gives this server its own subdirectory |
| `PROFILES_DIR` | `$HOME/profiles` | profiler output and analysis |
| `IMAGE` | `openai_server-vllm:neuron` | server image (`containers/openai_server-vllm-neuron`, native stack) |
| `TOOLS_IMAGE` | `openai_server-vllm:neuron` | image that runs `vllm bench` and `neuron-explorer` |

`serve.sh` also reads `MAX_MODEL_LEN`, `DTYPE`, `LNC`, `EP`, `ASYNC`, `MNBT`, `TOKB`, `SEQB`, `EXTRA_NCFG`,
`EXTRA_ENV`, `EXTRA_ARGS` and `PROFILE`; its header documents them.

**Use a separate `CACHE_NAME` for each code or kernel variant.** The compile cache key covers the model source
and the graph, not environment variables, so a variant selected only by an env var silently reuses the other
variant's graphs. `wait_ready.sh` prints the engine's `compilation:` time; a few seconds means the graphs came
from the cache.

## Workflow

```bash
cd gen-ai-inference-testing/profiling/neuron
source examples/qwen3-30b-a3b-moe/model.env          # or: export MODEL=<hf id> and the serve settings

# 1. serve and check (logical cores 0-3, port 8000)
harness/serve.sh 4 8 0-3 8000 srv && harness/wait_ready.sh srv 8000
python3 -I harness/check.py --make-ref ref.json 9000   # once, from a trusted server (e.g. vLLM on GPU)
python3 -I harness/check.py ref.json 8000 check.json   # "n/32" per prompt
# divergences: FP32 tie-gap on the host CPU (needs ~4 bytes/parameter of RAM)
docker run --rm -v $HOME/snapshots:/snapshots:ro -v $PWD:/d --entrypoint python3 $TOOLS_IMAGE \
    /d/harness/tiegap_cpu.py $MODEL_PATH /d/check.json /d/ref.json

# 2. benchmark: one server, or N replicas on ports 8000..8000+N-1
harness/bench.sh 8000 results/srv "1 2 4 8" "1024:128 4096:256"
harness/bench_instance.sh results/inst 1024:128 8 16

# 3. profile (rank 0; device + system activities), 1 user and 8 users, 12 output tokens each
PROFILE=1 CACHE_NAME=prof harness/serve.sh 4 8 0-3 8000 srv && harness/wait_ready.sh srv 8000
capture/capture.sh 8000 srv 1 12 run_c1
capture/capture.sh 8000 srv 8 200 run_c8 2.0 0.3      # in-flight: profile 0.3 s of decode, 2 s after start
capture/process_profile.sh run_c1

# 4. analyze (host venv with duckdb, pandas, pyarrow); pick execution indices from prof_query.py
python3 -m venv /tmp/analysis-venv && /tmp/analysis-venv/bin/pip install duckdb pandas pyarrow
PY=/tmp/analysis-venv/bin/python analyze/report.sh run_c1 3 0 > analysis_run_c1.txt
```

## Limits

- The device trace holds about 8.39 M events (2^23), and a 2,048-token prefill fills most of it. Use the in-flight
  capture mode (`capture.sh ... <delay> <window>`) to profile decode at batch > 1.
- `report.sh` takes the decode and prefill execution indices by hand (from the `prof_query.py` table).
- `prof_spans.py` and `prof_layers.py` select kernels by an HBM-read threshold (an argument). That finds MoE
  expert kernels in a MoE model; `prof_kernels.py` and `prof_overlap.py` classify by NKI source file instead and
  work for any model.
- The profiler needs device memory for its buffers. On a tight replica (for example Qwen3-30B-A3B at TP 4) it fails
  with "Failed to allocate ... profiler buffers"; `capture.sh` detects it. Profile at a wider TP instead.
- The container writes profiles as root, so `capture.sh` and `process_profile.sh` use `sudo` to find and chown them.
