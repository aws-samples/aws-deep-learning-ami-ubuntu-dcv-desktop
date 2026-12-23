# Qwen3-30B-A3B on trn2 (vLLM native stack)

Serving [Qwen/Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) (a mixture-of-experts model: 128 experts,
8 per token, 3B active parameters) on trn2.48xlarge with vLLM 0.32 and the
[vllm-neuron](https://github.com/vllm-project/vllm-neuron) contrib plugin `contrib/models/qwen3_moe`
(PR #181, commit `e456921`), as many TP 4 replicas without expert parallelism.

| File | Role |
|---|---|
| `build.sh` | builds the repo's `openai_server-vllm-neuron` image on the SDK 2.34.1 vLLM DLC (native stack), then this folder's `Dockerfile` |
| `Dockerfile` | installs the plugin at the pinned commit, with the selective-decode patch (`SELECTIVE_DECODE=0` builds it unpatched) |
| `qwen3_moe-selective-decode.patch` | decode reads only the routed experts' weights when expert parallelism is off |
| `qwen3_moe-selective-decode-test.patch` | a batch-1 decode case in the plugin's `test_moe_block.py` that exercises that path |
| `model.env` | settings for the profiling scripts: model, image, tested serving configuration |

## The selective-decode patch

Without expert parallelism, each rank holds a slice of all 128 experts. #181 decodes with the all-expert kernel
(`is_all_expert=True`), which reads every expert's weight slice for every step and multiplies the unchosen ones
by 0: about 14.5 GB of expert weights per token, against about 0.9 GB for the 8 routed experts. The patch uses the
selective kernel when the batch routes fewer expert slots than there are local experts
(`tokens x top_k / local_experts < 1`), the same switch the GPT-OSS model in vllm-neuron uses. With expert
parallelism, the all-expert kernel stays (it needs `rank_id` to mask non-local experts), so #181's tested
configuration (TP 16 with EP 16) runs the same graphs.

## Results (one TP 4 replica, SDK 2.34.1, unpatched → patched)

Settings in `model.env`: no EP, `--max-num-batched-tokens 4096`, token buckets 1024/2048/4096, sequence buckets
1/2/4/8, async scheduling, `VLLM_NEURON_RESERVED_HEADROOM_GIB=8`. Benchmark: the repo's `bench/run_vllm_bench.sh`,
random prompts, 40 requests per point (80 at concurrency 8).

| Shape (in/out) | Concurrency | Output tok/s | p99 ITL (ms) | p99 TTFT (ms) |
|---|---|---|---|---|
| 1024/128 | 1 | 18 → 86 | 54.1 → 10.9 | 161 → 160 |
| 1024/128 | 2 | 36 → 149 | 60.3 → 15.9 | 359 → 315 |
| 1024/128 | 4 | 66 → 193 | 92.9 → 23.3 | 651 → 611 |
| 1024/128 | 8 | 129 → 232 | 60.5 → 32.0 | 1232 → 1185 |
| 4096/256 | 1 | 18 → 85 | 54.2 → 11.0 | 337 → 334 |
| 4096/256 | 2 | 36 → 148 | 54.0 → 11.5 | 696 → 650 |
| 4096/256 | 4 | 66 → 191 | 56.2 → 16.6 | 1315 → 1261 |
| 4096/256 | 8 | 128 → 228 | 53.7 → 26.0 | 2543 → 2498 |

- Decode is 1.8x to 4.7x faster; prefill is unchanged (the patch only changes decode).
- `harness/check.py` output is the same before and after: the first prompt diverges at token 14, a near-tie
  (FP32 log-prob gap < 0.5 by `harness/tiegap_cpu.py`), and the other three match all 32 tokens.
- The plugin's tests pass with the patch: the 56 CPU unit tests plus the 2 new batch-1 cases (58), and the TP 16 + EP 16
  accuracy test (`test/integration/test_model.py`), whose validation output is identical to the unpatched plugin.

## Notes

- **Headroom.** Without `VLLM_NEURON_RESERVED_HEADROOM_GIB`, the unpatched TP 4 server ran out of device memory at
  concurrency 2; with 5 GiB, at concurrency 4. The decode graphs' DMA rings grow with each sequence bucket. With
  8 GiB, the KV cache is 1.76 GiB per rank (24 GiB - 14.24 GiB weights - 8 GiB), enough for 8 sequences of 9,216 tokens.
- **Replicas.** 16 TP 4 replicas fill a trn2.48xlarge (64 logical cores at LNC 2). Start each on its own cores and
  port (`harness/serve.sh 4 8 $((4*i))-$((4*i+3)) $((8000+i)) r$i`) and measure with `harness/bench_instance.sh`.
- **Compile time.** The first start compiles the graphs for every bucket: ready after about 4 minutes at TP 4
  (169 s of compilation). Keep one `CACHE_NAME` per image, so a later start restores them.

## Reproduce

```bash
examples/qwen3-30b-a3b-moe/build.sh                                   # patched: openai_server-vllm:neuron-qwen3moe
SELECTIVE_DECODE=0 examples/qwen3-30b-a3b-moe/build.sh openai_server-vllm:neuron-qwen3moe-base
source examples/qwen3-30b-a3b-moe/model.env
CACHE_NAME=qwen3moe harness/serve.sh 4 8 0-3 8000 qwen3moe && harness/wait_ready.sh qwen3moe 8000
harness/bench.sh 8000 results/qwen3moe-tp4 "1 2 4 8" "1024:128 4096:256"
IMAGE=openai_server-vllm:neuron-qwen3moe-base CACHE_NAME=qwen3moe-base harness/serve.sh 4 8 0-3 8000 qwen3moe-base
```

The plugin's own tests, from a checkout of `contrib/models/qwen3_moe` (the image has it at `/opt/contrib-qwen3_moe`):

```bash
docker run --rm --entrypoint bash -w /opt/contrib-qwen3_moe -e VLLM_NEURON_CPU_MODE=1 -e VLLM_NEURON_BACKEND=neuron_native \
  openai_server-vllm:neuron-qwen3moe -c 'python -m pytest test/unit -v -p no:cacheprovider'
```
