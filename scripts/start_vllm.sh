#!/usr/bin/env bash
# Serve Qwen3-8B in BF16 (unquantized) with vLLM on one GPU (compute capability >= 8.0, >= 24 GB).
# Usage: bash scripts/start_vllm.sh [model] [served-name]
#   cross-model runs: bash scripts/start_vllm.sh meta-llama/Llama-3.1-8B-Instruct llama-3.1-8b
#                     then export LT_MODEL=llama-3.1-8b
set -euo pipefail
MODEL=${1:-Qwen/Qwen3-8B}
NAME=${2:-qwen3-8b}
python -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name "$NAME" \
  --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.90 --enable-prefix-caching --port 8000
