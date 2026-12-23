# Qwen3-30B-A3B on the vLLM native Neuron stack: the repo's openai_server-vllm-neuron image (built on the
# SDK 2.34.1 vLLM DLC by build.sh) + the vllm-neuron contrib plugin contrib/models/qwen3_moe at a pinned
# commit (PR #181), optionally with the selective-decode patch. Build with build.sh, not directly.
ARG BASE_IMAGE=openai_server-vllm:neuron-sdk2341
FROM ${BASE_IMAGE}
ARG VLLM_NEURON_COMMIT=e456921677aea78f3fcaf5ae1fa7766b3cd2ad08
ARG SELECTIVE_DECODE=1
COPY qwen3_moe-selective-decode.patch qwen3_moe-selective-decode-test.patch /tmp/patches/
RUN git clone --filter=blob:none --no-checkout https://github.com/vllm-project/vllm-neuron.git /tmp/vllm-neuron \
 && git -C /tmp/vllm-neuron checkout ${VLLM_NEURON_COMMIT} -- contrib/models/qwen3_moe \
 && cp -a /tmp/vllm-neuron/contrib/models/qwen3_moe /opt/contrib-qwen3_moe && rm -rf /tmp/vllm-neuron \
 && if [ "${SELECTIVE_DECODE}" = 1 ]; then cd /opt/contrib-qwen3_moe \
      && patch -p1 < /tmp/patches/qwen3_moe-selective-decode.patch \
      && patch -p1 < /tmp/patches/qwen3_moe-selective-decode-test.patch; fi \
 && python -m pip install --no-cache-dir --no-deps -e /opt/contrib-qwen3_moe \
 && python -c "from importlib.metadata import entry_points as e; assert any(x.name for x in e(group='vllm.general_plugins')), 'plugin not registered'"
