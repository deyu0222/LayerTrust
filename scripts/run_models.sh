#!/usr/bin/env bash
# Cross-model check (paper appendix D): E1, 30 test episodes, core conditions, 5 systems, one model at a time.
# Run inside a vllm/vllm-openai pod with the code in /workspace/lt and HF_TOKEN set
# (the token must have accepted the Llama 3.1 license). Resumable: finished jobs are skipped.
# A model that fails to load is logged and skipped; the others still run.
# Gemma-4-12B-it needs the image vllm/vllm-openai:gemma4-unified (not in a stable vLLM release):
# run it on its own pod with MODELS=gemma bash scripts/run_models.sh
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-/workspace/hf}
LOG=${LOG:-$PWD/xmodel.log}
say () { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
stop_vllm () { pkill -f "vllm.entrypoints.openai.api_server"; sleep 8; }
run_model () {  # $1 HF repo, $2 served name, $3 extra vLLM args, $4 reasoning effort ("" = none), $5 "notk" = no chat_template_kwargs
  stop_vllm
  say "start $2"
  nohup python3 -m vllm.entrypoints.openai.api_server --model "$1" --served-model-name "$2" $3 \
    --max-model-len 16384 --gpu-memory-utilization 0.90 --enable-prefix-caching --port 8000 > "$PWD/vllm_$2.log" 2>&1 &
  local ok=0
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8000/health > /dev/null && { ok=1; break; }; sleep 15; done
  if [ $ok = 1 ]; then
    say "vLLM ready: $2"
    LT_MODEL="$2" LT_REASONING_EFFORT="$4" LT_NO_TEMPLATE_KWARGS=$([ "$5" = notk ] && echo 1) LT_ENDPOINTS=http://127.0.0.1:8000/v1 \
      python3 -m layertrust.run_all --plan xmodel --workers 32 --skip_analysis --results "results/xmodel/$2" >> "$LOG" 2>&1 \
      && say "$2 DONE" || say "$2 run FAILED"
  else
    say "vLLM FAILED to start: $2"; tail -30 "$PWD/vllm_$2.log" >> "$LOG"
  fi
  stop_vllm
  rm -rf "$HF_HOME/hub/models--${1//\//--}"   # free disk for the next model
}
[ -f data/longmemeval_oracle.json ] || { say "download data"; python3 -c "from layertrust.data import download; download('data')" >> "$LOG" 2>&1; }
MODELS=${MODELS:-"llama ministral gptoss qwen27"}
for m in $MODELS; do case $m in
  llama)    run_model meta-llama/Llama-3.1-8B-Instruct llama-3.1-8b "--dtype bfloat16" "" ;;
  ministral) run_model mistralai/Ministral-3-8B-Instruct-2512 ministral-3-8b "--tokenizer-mode mistral --config-format mistral --load-format mistral" "" notk ;;
  gemma)    run_model google/gemma-4-12B-it gemma-4-12b "--dtype bfloat16 --limit-mm-per-prompt {\"image\":0,\"audio\":0}" "" ;;
  gptoss)   run_model openai/gpt-oss-20b gpt-oss-20b "" low ;;
  qwen27)   run_model Qwen/Qwen3.6-27B-FP8 qwen3.6-27b "--max-num-seqs 32 --limit-mm-per-prompt {\"image\":0,\"video\":0}" "" ;;
esac; done
say "cross-model analysis"; python3 -m layertrust.final_analysis >> "$LOG" 2>&1
say "ALL DONE"
