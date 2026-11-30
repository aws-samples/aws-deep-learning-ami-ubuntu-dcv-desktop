#!/bin/bash

# Validation
[ ! -d /snapshots ] && echo "/snapshots dir must exist" && exit 1
[ -z "$MODEL_ID" ] && echo "MODEL_ID must be set" && exit 1
[ -z "$DEVICE" ] && echo "DEVICE must be set" && exit 1

# Defaults
BLOCK_SIZE=${BLOCK_SIZE:-16}
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-8}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-false}

# Neuron setup
if [ "$DEVICE" = "neuron" ]; then
    # trn2/trn3 images carry the native TorchNeuron stack, which has its own setup
    # (scripts/openai_server-vllm-neuron.sh chooses the stack at build time).
    [ "$(cat /opt/program/neuron-stack 2>/dev/null)" = "native" ] && exec /scripts/neuron_native.sh
    [ ! -d /cache ] && echo "/cache dir must exist" && exit 1
    CACHE_DIR=/cache
    instance_family=$(/opt/aws/neuron/bin/neuron-ls | grep instance-type | awk -F': ' '{split($2, a, "."); print a[1]}')
    export NEURON_CORES_PER_DEVICE=$(/opt/aws/neuron/bin/neuron-ls --json-output | grep nc_count | head -1 | awk -F': ' '{print $2}' | tr -d ',')
    export NEURON_CC_FLAGS="--model-type=transformer --enable-fast-loading-neuron-binaries --target=${instance_family}"
    export NEURON_COMPILE_CACHE_URL="$CACHE_DIR"
    export FI_EFA_FORK_SAFE=1
    export NEURON_COMPILED_ARTIFACTS="$CACHE_DIR/$MODEL_ID/neuron-compiled-artifacts-tp-$TENSOR_PARALLEL_SIZE"
    mkdir -p "$NEURON_COMPILED_ARTIFACTS"
    # neuronx-cc 2.26 (Neuron SDK 2.31.1) fails to compile the NxDI context-encoding
    # attention NKI kernel at logical_nc_config=1 (inf2/trn1; NCC_INLA001 in
    # checkDMATranspose), which NxDI enables once a bucket reaches 4096 tokens.
    # Disable the kernel there; remove once the compiler is fixed.
    case "$instance_family" in
        inf2|trn1) ADDITIONAL_CONFIG='additional-config: {"override_neuron_config": {"attn_kernel_enabled": false}}' ;;
    esac
fi

# Generate config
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
${SERVED_MODEL_NAME:+served-model-name: $SERVED_MODEL_NAME}
${ADDITIONAL_CONFIG:-}
EOF

# Final Execution
export VLLM_CONFIG=/tmp/config.yaml

/opt/program/serve \
&& /bin/bash -c "trap : TERM INT; sleep infinity & wait"