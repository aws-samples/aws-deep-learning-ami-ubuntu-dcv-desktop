#!/bin/bash
# NVIDIA Dynamo + vLLM on CUDA, single node, no etcd or NATS (file-based discovery).
#
# Aggregated (default): one vLLM worker per TENSOR_PARALLEL_SIZE group of GPUs. Worker i registers in
# Dynamo namespace dynamo-r<i> and gets its own frontend on port 8000+8*i (so a single replica can be
# benchmarked, as with openai_server); the main frontend on 8080 routes across all of them.
#
# Disaggregated (DYNAMO_PREFILL_WORKERS > 0): the first DYNAMO_PREFILL_WORKERS TP groups run prefill,
# the rest decode, all in namespace dynamo-r0; KV moves from prefill to decode over NIXL. Only the
# main frontend on 8080 serves; port 8000 serves the same pool.
#
# Settings (environment):
#   MODEL_ID, DEVICE, TENSOR_PARALLEL_SIZE, MAX_MODEL_LEN, MAX_NUM_SEQS, TRUST_REMOTE_CODE  as for openai_server
#   DYNAMO_ROUTER_MODE      round-robin (default), random, least-loaded, kv
#   DYNAMO_PREFILL_WORKERS  0 (default, aggregated) or the number of prefill workers
#   NUM_REPLICAS            cap on the number of TP groups used (default: all)
#   DYNAMO_RUNTIME_THREADS  Dynamo runtime (tokio) worker threads per process (default 16; Dynamo's own
#                           default is one per core, i.e. ~200 threads in each of the ~17 processes here)
#
# Each frontend is pinned (taskset) to the CPUs of one NUMA node -- the node of its worker's first GPU,
# node 0 for the main frontend -- because Dynamo warns that a frontend spanning NUMA nodes "is known to
# cause catastrophic performance issues". The vLLM workers are not pinned, as with openai_server.
#
# Ports: frontends 8000+8*i and 8080; worker metrics (vLLM Prometheus counters) on 9000+8*i.
# /tmp/replica_ports and /tmp/replica_metrics_ports list them for bench/client.sh.

# Validation
[ ! -d /snapshots ] && echo "/snapshots dir must exist" && exit 1
[ -z "$MODEL_ID" ] && echo "MODEL_ID must be set" && exit 1
[ "$DEVICE" != "cuda" ] && echo "Dynamo is supported on CUDA only (DEVICE=$DEVICE)" && exit 1

# Defaults (same as openai_server/vllm/run.sh)
BLOCK_SIZE=${BLOCK_SIZE:-16}
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-8}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-false}
ROUTER_MODE=${DYNAMO_ROUTER_MODE:-round-robin}
export DYN_RUNTIME_NUM_WORKER_THREADS=${DYNAMO_RUNTIME_THREADS:-16}
PREFILL_WORKERS=${DYNAMO_PREFILL_WORKERS:-0}

# Single node: file-based discovery, TCP request plane, no etcd/NATS.
export DYN_DISCOVERY_BACKEND=file
export DYN_FILE_KV=/tmp/dynamo_kv
rm -rf "$DYN_FILE_KV" && mkdir -p "$DYN_FILE_KV"

# Same record of the engine settings as openai_server (bench/client.sh reads it)
cat > /tmp/config.yaml <<EOF
tokenizer: $MODEL_ID
model-impl: auto
tensor-parallel-size: $TENSOR_PARALLEL_SIZE
max-num-seqs: $MAX_NUM_SEQS
dtype: auto
max-model-len: $MAX_MODEL_LEN
max-num-batched-tokens: $MAX_MODEL_LEN
trust-remote-code: $TRUST_REMOTE_CODE
block-size: $BLOCK_SIZE
no-enable-prefix-caching: true
dynamo-router-mode: $ROUTER_MODE
dynamo-prefill-workers: $PREFILL_WORKERS
EOF

ENGINE_ARGS=(
  --tokenizer "$MODEL_ID" --model-impl auto
  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" --max-num-seqs "$MAX_NUM_SEQS"
  --dtype auto --max-model-len "$MAX_MODEL_LEN" --max-num-batched-tokens "$MAX_MODEL_LEN"
  --block-size "$BLOCK_SIZE" --no-enable-prefix-caching
)
[ "$TRUST_REMOTE_CODE" = "true" ] && ENGINE_ARGS+=(--trust-remote-code)

# GPU groups, as in openai_server's serve: one group per TENSOR_PARALLEL_SIZE devices
NUM_GPUS=$(ls /dev | grep -cE '^nvidia[0-9]+$')
N=$(( NUM_GPUS / TENSOR_PARALLEL_SIZE ))
[ -n "$NUM_REPLICAS" ] && [ "$NUM_REPLICAS" -lt "$N" ] && N=$NUM_REPLICAS
(( N < 1 )) && echo "need at least $TENSOR_PARALLEL_SIZE GPUs, found $NUM_GPUS" && exit 1
if (( PREFILL_WORKERS > 0 )) && (( PREFILL_WORKERS >= N )); then
  echo "DYNAMO_PREFILL_WORKERS=$PREFILL_WORKERS leaves no decode worker ($N TP groups)"; exit 1
fi
echo "Dynamo: $N worker(s) x TP$TENSOR_PARALLEL_SIZE on $NUM_GPUS GPUs, router $ROUTER_MODE, prefill workers $PREFILL_WORKERS, runtime threads $DYN_RUNTIME_NUM_WORKER_THREADS"

# NUMA placement: CPU list of the NUMA node a GPU is attached to (empty if unknown)
gpu_node_cpus() {
  local bus node
  bus=$(nvidia-smi -i "$1" --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null | tr 'A-Z' 'a-z')
  node=$(cat "/sys/bus/pci/devices/${bus#0000}/numa_node" 2>/dev/null)
  [[ "$node" =~ ^[0-9]+$ ]] || node=0
  cat "/sys/devices/system/node/node$node/cpulist" 2>/dev/null
}
pin() {  # pin <cpulist> <command...>: run on those CPUs, or unpinned if unknown
  local cpus=$1; shift
  if [ -n "$cpus" ] && command -v taskset >/dev/null; then taskset -c "$cpus" "$@"; else "$@"; fi
}
[ -z "$(gpu_node_cpus 0)" ] && echo "WARN: GPU NUMA placement unknown; frontends run unpinned"

pids=()
trap 'kill "${pids[@]}" 2>/dev/null; wait; exit 0' TERM INT

: > /tmp/replica_ports; : > /tmp/replica_metrics_ports
for i in $(seq 0 $((N - 1))); do
  first=$(( i * TENSOR_PARALLEL_SIZE ))
  gpus=$(seq -s, $first $(( first + TENSOR_PARALLEL_SIZE - 1 )))
  role_args=()
  if (( PREFILL_WORKERS > 0 )); then
    ns=dynamo-r0
    if (( i < PREFILL_WORKERS )); then
      role_args=(--disaggregation-mode prefill
                 --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}')
    else
      role_args=(--disaggregation-mode decode
                 --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}')
    fi
  else
    ns=dynamo-r$i
  fi
  if [ "$ROUTER_MODE" = "kv" ]; then
    kv_events="{\"publisher\":\"zmq\",\"topic\":\"kv-events\",\"endpoint\":\"tcp://*:$((20080 + i))\",\"enable_kv_cache_events\":true}"
  else
    kv_events='{"enable_kv_cache_events": false}'
  fi
  echo "worker $i: namespace $ns CUDA_VISIBLE_DEVICES=$gpus metrics :$((9000 + 8 * i)) ${role_args[1]:-aggregated}"
  CUDA_VISIBLE_DEVICES=$gpus DYN_SYSTEM_PORT=$((9000 + 8 * i)) VLLM_NIXL_SIDE_CHANNEL_PORT=$((20100 + i)) \
    python3 -m dynamo.vllm --model "$MODEL_ID" --namespace "$ns" "${ENGINE_ARGS[@]}" \
      --kv-events-config "$kv_events" "${role_args[@]}" &
  pids+=($!)
  echo $((9000 + 8 * i)) >> /tmp/replica_metrics_ports
done

# Frontends: one per aggregated replica (exact namespace), plus the main one on 8080 (namespace prefix)
if (( PREFILL_WORKERS == 0 )); then
  for i in $(seq 0 $((N - 1))); do
    pin "$(gpu_node_cpus $(( i * TENSOR_PARALLEL_SIZE )))" \
      python3 -m dynamo.frontend --http-port $((8000 + 8 * i)) --namespace dynamo-r$i --router-mode "$ROUTER_MODE" &
    pids+=($!)
    echo $((8000 + 8 * i)) >> /tmp/replica_ports
  done
else
  pin "$(gpu_node_cpus 0)" python3 -m dynamo.frontend --http-port 8000 --namespace dynamo-r0 --router-mode "$ROUTER_MODE" &
  pids+=($!)
  echo 8000 > /tmp/replica_ports
fi
pin "$(gpu_node_cpus 0)" python3 -m dynamo.frontend --http-port 8080 --namespace-prefix dynamo-r --router-mode "$ROUTER_MODE" &
pids+=($!)

# Fail fast: if any worker or frontend exits, stop the rest and exit non-zero so the container stops
wait -n "${pids[@]}"
rc=$?
echo "Dynamo process exited (rc=$rc); stopping"
kill "${pids[@]}" 2>/dev/null
wait
exit 1
