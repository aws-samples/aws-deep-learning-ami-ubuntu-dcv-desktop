#!/bin/bash
# serve.sh <TP> <MAX_NUM_SEQS> <CORES a-b> <PORT> [NAME]: start one vLLM Neuron server in a container.
# CORES are logical NeuronCore ids (NEURON_VISIBLE_DEVICES), e.g. 0-3 for a TP 4 replica on the first four.
# Model and paths come from config.sh (set MODEL, or source examples/<model>/model.env first).
# Optional env:
#   MAX_MODEL_LEN (default 4096)  DTYPE (bfloat16)  LNC (2)  EP=1 (--enable-expert-parallel)  ASYNC=1 (async scheduling)
#   MNBT  --max-num-batched-tokens and the kv segment bucket (default 2048)
#   TOKB  token buckets, comma list (default $MNBT)     SEQB  sequence buckets (default MAX_NUM_SEQS)
#   EXTRA_NCFG  more neuron_config entries, e.g. ',"k": v'
#   EXTRA_ENV   more docker -e flags, e.g. "-e VLLM_NEURON_RESERVED_HEADROOM_GIB=8"
#   EXTRA_ARGS  more vllm serve arguments
#   PROFILE=1   enable the Neuron profiler on rank 0 (device + system activities) into $PROFILES_DIR
set -e
source "$(dirname "$0")/../config.sh"
TP=${1:?TP}; SEQS=${2:?MAX_NUM_SEQS}; CORES=${3:?CORES a-b}; PORT=${4:?PORT}; NAME=${5:-vllm-neuron-tp${TP}-p${PORT}}
MNBT=${MNBT:-2048}; EPFLAG=""; [ "${EP:-0}" = 1 ] && EPFLAG="--enable-expert-parallel"
CACHE=/cache${CACHE_NAME:+/$CACHE_NAME}
PROF_ARGS=(); PCFG=""
if [ "${PROFILE:-0}" = 1 ]; then
  PROF_ARGS=(--profiler-config '{"profiler": "cuda"}')
  PCFG=', "neuron_profiler": {"activities": ["device_profile", "system_profile"], "neuron_cores": [0], "output_dir": "/profiles"}'
  mkdir -p "$PROFILES_DIR"
fi
NCFG="{\"neuron_config\": {\"num_batched_tokens_buckets\": [${TOKB:-$MNBT}], \"kv_segment_size_buckets\": [$MNBT], \"num_seqs_buckets\": [${SEQB:-$SEQS}]${EXTRA_NCFG:-}}${PCFG}}"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --privileged --network host --shm-size 32g \
  -v /dev:/dev -v "$SNAPSHOTS_DIR":/snapshots:ro -v "$CACHE_DIR":/cache -v "$PROFILES_DIR":/profiles \
  -e NEURON_VISIBLE_DEVICES=$(seq -s, ${CORES%-*} ${CORES#*-}) -e VLLM_NEURON_BACKEND=neuron_native \
  -e NEURON_LOGICAL_NC_CONFIG=${LNC:-2} -e NEURON_SKIP_EFA_AFFINITY=1 \
  -e VLLM_CACHE_ROOT=$CACHE -e NKI_COMPILE_CACHE_URL=$CACHE/nki -e OMP_NUM_THREADS=16 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 -e NEURON_LIBTORCH_COMPILATION_TIMEOUT=3600 -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
  ${EXTRA_ENV:-} \
  "$IMAGE" \
  vllm serve "$MODEL_PATH" --served-model-name "$MODEL" \
    --host 127.0.0.1 --port "$PORT" --dtype "${DTYPE:-bfloat16}" \
    --tensor-parallel-size "$TP" $EPFLAG \
    --max-model-len "${MAX_MODEL_LEN:-4096}" --max-num-batched-tokens "$MNBT" --max-num-seqs "$SEQS" \
    --no-enable-prefix-caching $( [ "${ASYNC:-0}" = 1 ] || echo --no-async-scheduling ) "${PROF_ARGS[@]}" \
    --additional-config "$NCFG" ${EXTRA_ARGS:-} >/dev/null
echo "started $NAME (image=$IMAGE model=$MODEL TP=$TP EP=${EP:-0} cores=$CORES port=$PORT cache=$CACHE profile=${PROFILE:-0} async=${ASYNC:-0})"
