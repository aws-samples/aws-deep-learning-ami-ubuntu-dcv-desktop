# NVIDIA Dynamo with the vLLM engine (CUDA). The public NGC runtime image already carries
# Dynamo, vLLM, NIXL, curl and the CUDA stack; this image only pins the version.
# Dynamo 1.7.0 bundles vLLM 0.33.0. No NGC login is needed to pull it.
ARG BASE_IMAGE="nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0"
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
