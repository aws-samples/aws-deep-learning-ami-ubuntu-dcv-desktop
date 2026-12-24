#!/bin/bash
# Shared settings for the Neuron profiling scripts. Every value can be set in the environment first;
# a model example (examples/<model>/model.env) sets the model-specific ones. Sourced, not run.
#
#   MODEL          served model name, also the Hugging Face id (required, e.g. Qwen/Qwen3-30B-A3B)
#   MODEL_PATH     checkpoint path inside the container (default /snapshots/huggingface/$MODEL)
#   TOKENIZER      tokenizer path inside the container (default $MODEL_PATH)
#   SNAPSHOTS_DIR  host directory mounted at /snapshots (default $HOME/snapshots, as launch.sh)
#   CACHE_DIR      host compile cache, mounted at /cache (default $HOME/cache)
#   CACHE_NAME     subdirectory of /cache for this server's vLLM and NKI caches (default: none).
#                  Use one per code or kernel variant: the cache key does not include env vars.
#   PROFILES_DIR   host directory for profiler output (default $HOME/profiles)
#   IMAGE          vLLM Neuron server image (default openai_server-vllm:neuron)
#   TOOLS_IMAGE    image for vllm bench and neuron-explorer (default openai_server-vllm:neuron)
#   BENCH_DIR      the repo's gen-ai-inference-testing/bench (default: found from this file)
: "${MODEL:?set MODEL (served name / Hugging Face id), or source examples/<model>/model.env}"
PROFILING_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH="${MODEL_PATH:-/snapshots/huggingface/$MODEL}"
TOKENIZER="${TOKENIZER:-$MODEL_PATH}"
SNAPSHOTS_DIR="${SNAPSHOTS_DIR:-$HOME/snapshots}"
CACHE_DIR="${CACHE_DIR:-$HOME/cache}"
CACHE_NAME="${CACHE_NAME:-}"
PROFILES_DIR="${PROFILES_DIR:-$HOME/profiles}"
IMAGE="${IMAGE:-openai_server-vllm:neuron}"
TOOLS_IMAGE="${TOOLS_IMAGE:-openai_server-vllm:neuron}"
BENCH_DIR="${BENCH_DIR:-$(cd "$PROFILING_DIR/../../bench" && pwd)}"
export MODEL MODEL_PATH TOKENIZER
