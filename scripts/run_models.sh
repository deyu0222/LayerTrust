#!/usr/bin/env bash
# Cross-model check (paper appendix D): E1, 30 episodes, core conditions, one model at a time.
# Needs HF_TOKEN for meta-llama (gated). Results: results/xmodel/<name>/, figures: paper/figures/xmodel/<name>/
set -euo pipefail
cd "$(dirname "$0")/.."
run_model () {  # $1 HF repo, $2 served name, $3 extra vLLM args, $4 reasoning effort (or "")
  pkill -f "vllm.entrypoints.openai.api_server" || true; sleep 5
  nohup python -m vllm.entrypoints.openai.api_server --model "$1" --served-model-name "$2" $3 \
    --max-model-len 32768 --gpu-memory-utilization 0.90 --enable-prefix-caching --port 8000 > "/tmp/vllm_$2.log" 2>&1 &
  until curl -sf http://127.0.0.1:8000/health > /dev/null; do sleep 10; done
  LT_MODEL="$2" LT_REASONING_EFFORT="$4" LT_ENDPOINTS=http://127.0.0.1:8000/v1 \
    python -m layertrust.run_all --plan xmodel --workers 32 --results "results/xmodel/$2" --figures "paper/figures/xmodel/$2"
}
run_model meta-llama/Llama-3.1-8B-Instruct llama-3.1-8b "--dtype bfloat16" ""
run_model mistralai/Ministral-3-8B-Instruct-2512 ministral-3-8b "--tokenizer-mode mistral --config-format mistral --load-format mistral" ""
run_model openai/gpt-oss-20b gpt-oss-20b "" "low"
run_model Qwen/Qwen3.6-27B-FP8 qwen3.6-27b "--max-num-seqs 32" ""
pkill -f "vllm.entrypoints.openai.api_server" || true
