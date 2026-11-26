# SLO benchmarking tools

For latency SLOs (time to first token, inter-token latency) rather than the throughput view of
`locust_decoder.ipynb`. The notebook's Locust user (`endpoint_user.py`) does not stream, so it cannot
measure TTFT or ITL.

| Tool | Purpose |
|---|---|
| `serve_neuron.sh` | start the Neuron vLLM server via `launch.sh` (settings as environment variables), wait for every replica |
| `client.sh` | run a client container in the server's network namespace, against nginx (`TARGET=nginx`) or one replica (`TARGET=<i>`); records the run context (`server-context.json`) |
| `run_vllm_bench.sh` | `vllm bench serve` sweep over shapes x concurrencies (source of truth); unique prompts per cell, prefix-cache and preemption counters per cell |
| `locustfile.py` | streaming Locust cross-check with a workload identical to the sweep; single-process |
| `multi_replica.sh` | load N replicas at once |
| `parse_results.py` | SLO table, steady-state percentiles, knee per metric, target feasibility, curves |
| `compare_harnesses.py` | Locust vs `vllm bench serve`, ±10% gate |
| `compare_replicas.py` | per-replica SLO under N-replica contention |

The client tools work against any OpenAI-compatible vLLM server started by `launch.sh`
(`openai_server` on Neuron or CUDA, `dynamo` on CUDA); by default the client container is the running
server's own image (set `IMAGE` to override). `client.sh` reads the replica ports from the server:
`/tmp/replica_ports` and `/tmp/replica_metrics_ports` when the server writes them (Dynamo: replica
frontends on 8000+8*i, vLLM counters on each worker's system port 9000+8*i), otherwise the nginx
upstreams (`openai_server`: 8000+128*i on Neuron, 8000+8*i on CUDA). `TARGET=nginx` is the front door on
:8080 for every server. Only `serve_neuron.sh` is Neuron-specific.

On CUDA, `parse_results.py` uses `max_num_seqs` as the admission cap: vLLM's `kv_cache_max_concurrency`
is the concurrency at the full `max_model_len`, a worst case for the paged KV cache, which admits more
shorter requests (the per-cell preemption counters show when it runs out).
`client.sh` records the run's context (model, dtype, TP, LNC, instance, stack, target and replicas
loaded) in `server-context.json`, and `parse_results.py` labels every number from it. Steady-state
figures need per-request start times, which `vllm bench serve` records from vLLM 0.16 on; with an
older client image `parse_results.py` falls back to the raw view and says so.

```bash
cd gen-ai-inference-testing
MODEL_DIR=$HOME/snapshots/Qwen3-32B MAX_MODEL_LEN=10240 MAX_NUM_SEQS=16 NUM_REPLICAS=1 bash bench/serve_neuron.sh up
TARGET=0 bash bench/client.sh vllm my-sweep -e SHAPES="4096:256" -e CONCURRENCIES="1 2 4 8"
TARGET=0 bash bench/client.sh locust my-sweep 4096 256 8 80
python3 bench/compare_harnesses.py --results-dir /tmp/results/my-sweep
python3 bench/parse_results.py --results-dir /tmp/results/my-sweep
bash bench/serve_neuron.sh down
```

Results go to `/tmp/results/<run>`, mirrored after every cell to `$HOME/efs/lab/results/<run>` when
that exists. Keep measured numbers out of git. On the Neuron native stack, read
`docs/neuron/README.md` before interpreting TTFT or ITL at concurrency > 1.

With Claude Code, the `slo-bench` skill (`../.claude/skills/slo-bench/SKILL.md`) runs this sequence,
including the multi-replica run, and summarises the results: `/slo-bench <model> shapes=... conc=...`.
