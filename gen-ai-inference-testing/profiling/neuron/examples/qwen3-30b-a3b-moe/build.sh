#!/bin/bash
# build.sh [TAG]: build the Qwen3-30B-A3B server image.
#   1. the repo's containers/openai_server-vllm-neuron on the SDK 2.34.1 vLLM DLC, native stack
#   2. this folder's Dockerfile: the vllm-neuron qwen3_moe contrib plugin at PR #181 (+ selective decode)
# Env: SELECTIVE_DECODE=0 builds the plugin unpatched (the "before" of the A/B); DLC overrides the base DLC.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
TAG=${1:-openai_server-vllm:neuron-qwen3moe}
DLC=${DLC:-public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.4.0-neuronx-py314-sdk2.34.1-ubuntu26.04}
BASE=openai_server-vllm:neuron-sdk2341
docker build -t $BASE --build-arg BASE_IMAGE=$DLC --build-arg NEURON_VLLM_STACK=native \
  "$HERE/../../../../containers/openai_server-vllm-neuron"
docker build -t "$TAG" --build-arg BASE_IMAGE=$BASE --build-arg SELECTIVE_DECODE=${SELECTIVE_DECODE:-1} "$HERE"
echo "built $TAG"
