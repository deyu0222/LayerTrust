#!/usr/bin/env bash
# Full RQ1 run on a GPU pod (RunPod image vllm/vllm-openai). Resumable: run it again after a stop.
set -euo pipefail
cd "$(dirname "$0")/.."
pip install -q -e . huggingface_hub
python -c "from layertrust.data import download; download('data')"
nohup bash scripts/start_vllm.sh > /tmp/vllm.log 2>&1 &
until curl -sf http://127.0.0.1:8000/health > /dev/null; do sleep 10; done
export LT_ENDPOINTS=http://127.0.0.1:8000/v1
python -m layertrust.run_rq1 --split dev --n 10 --systems WB-plain --workers 32 --out results/dev_pilot.jsonl
python -m layertrust.run_all --plan "${PLAN:-full}" --workers 32
