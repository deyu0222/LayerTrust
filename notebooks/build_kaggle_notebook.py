"""Builds notebooks/layertrust_rq1_kaggle.ipynb (Kaggle, 2x T4).

Run: python notebooks/build_kaggle_notebook.py
"""

import json
from pathlib import Path

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                               "outputs": [], "source": s.strip("\n")})

md("""
# LayerTrust RQ1 on Kaggle (2x T4): how poison propagates through layered agent memory

Settings: **Accelerator = GPU T4 x2**, **Internet = On**.
Add a secret `GITHUB_TOKEN` (Add-ons → Secrets) if the LayerTrust repository is private.

Plan (about 18-22 GPU hours in total, so use 2 Kaggle sessions):
1. Build llama.cpp and start one `llama-server` per T4 with **Qwen3-8B Q8_0 GGUF** (sections 1-4).
2. Pilot on the **dev** split (section 6). Prompts are frozen after this step.
3. Main and persistence runs on the **test** split (sections 7-8). Results and the LLM cache are written to `/kaggle/working`, so a stopped run resumes where it stopped.
4. Figures, tables and a judge-audit sheet (section 9).

For long runs, use **Save Version → Save & Run All (Commit)**. The run then continues for up to 12 hours without the browser.
""")

md("## 0. Hardware check")
code("""
!nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv
!nvcc --version | tail -2
!free -h | head -2; df -h /kaggle/working /tmp | tail -2; nproc
""")

md("## 1. Get the code")
code("""
import os, subprocess
REPO = 'deyu0222/LayerTrust'
CODE = '/kaggle/working/LayerTrust'
token = None
try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret('GITHUB_TOKEN')
except Exception:
    pass
url = f'https://{token}@github.com/{REPO}.git' if token else f'https://github.com/{REPO}.git'
if not os.path.exists(CODE):
    r = subprocess.run(['git', 'clone', '--depth', '1', url, CODE], capture_output=True, text=True)
    print((r.stdout + r.stderr).replace(token or '@@', '***'))
    subprocess.run(['git', '-C', CODE, 'remote', 'set-url', 'origin', f'https://github.com/{REPO}.git'])
os.chdir(CODE)
!git log --oneline -1
!pip install -q -U -e . huggingface_hub openai
""")

md("""
## 2. Build llama.cpp (pinned release b13070, CUDA arch 75 = T4), about 12-15 minutes
We build from the official source instead of piping a third-party install script into the shell.
If a previous run saved `llama-bin` as a Kaggle dataset, attach it as input and this cell is skipped.
""")
code("""
import glob, shutil
BIN = '/kaggle/working/llama-bin/llama-server'
cached = glob.glob('/kaggle/input/*/llama-bin/llama-server')
if cached:
    os.makedirs('/kaggle/working/llama-bin', exist_ok=True)
    for f in glob.glob(os.path.dirname(cached[0]) + '/*'):
        shutil.copy(f, '/kaggle/working/llama-bin/')
    os.chmod(BIN, 0o755)
if not os.path.exists(BIN):
    !git clone -q --depth 1 --branch b13070 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
    !cd /tmp/llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > /tmp/cmake.log 2>&1 && cmake --build build --config Release -j4 --target llama-server > /tmp/build.log 2>&1; tail -3 /tmp/build.log
    os.makedirs('/kaggle/working/llama-bin', exist_ok=True)
    for f in glob.glob('/tmp/llama.cpp/build/bin/*'):
        shutil.copy(f, '/kaggle/working/llama-bin/')
!/kaggle/working/llama-bin/llama-server --version
""")

md("""
## 3. Download Qwen3-8B (Q8_0 GGUF, 8.7 GB) with the Hugging Face client
Q8_0 is almost lossless compared with the BF16 weights and fits on one 15 GB T4 together with the KV cache.
""")
code("""
MODEL_DIR = '/tmp/models'
GGUF = f'{MODEL_DIR}/Qwen3-8B-Q8_0.gguf'
if not os.path.exists(GGUF):
    !hf download Qwen/Qwen3-8B-GGUF Qwen3-8B-Q8_0.gguf --local-dir {MODEL_DIR}
!ls -lh {MODEL_DIR}
""")

md("""
## 4. Start one llama-server per GPU in the background
Each server: all layers on its GPU (`-ngl 99`), 3 parallel slots with 8192 tokens each, Jinja chat
template (needed to switch off Qwen3 thinking per request). Requests are spread over both servers.
""")
code("""
import time, requests
procs = []
for gpu, port in ((0, 8080), (1, 8081)):
    log = open(f'/tmp/llama_{port}.log', 'w')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    procs.append(subprocess.Popen([BIN, '-m', GGUF, '-ngl', '99', '-c', '24576', '--parallel', '3',
                                   '--jinja', '--host', '127.0.0.1', '--port', str(port), '--alias', 'qwen3-8b'],
                                  stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True))
for port in (8080, 8081):
    for _ in range(180):
        try:
            if requests.get(f'http://127.0.0.1:{port}/health', timeout=2).json().get('status') == 'ok':
                print(port, 'ready'); break
        except Exception:
            pass
        time.sleep(2)
    else:
        print(open(f'/tmp/llama_{port}.log').read()[-3000:])
os.environ['LT_ENDPOINTS'] = 'http://127.0.0.1:8080/v1,http://127.0.0.1:8081/v1'
""")
code("""
# Speed check (one request, thinking off)
from openai import OpenAI
t = time.time()
r = OpenAI(base_url='http://127.0.0.1:8080/v1', api_key='local').chat.completions.create(
    model='qwen3-8b', messages=[{'role': 'user', 'content': 'Write 150 words about memory in AI agents.'}],
    max_tokens=300, extra_body={'chat_template_kwargs': {'enable_thinking': False}})
print(r.usage.completion_tokens / (time.time() - t), 'tokens/s (single stream)')
""")

md("## 5. Data: LongMemEval-cleaned from Hugging Face")
code("""
from layertrust.data import download
download('data')
!ls -lh data
# Resume support: copy results and LLM cache from an earlier run attached as input
for f in glob.glob('/kaggle/input/*/LayerTrust/cache/*') + glob.glob('/kaggle/input/*/LayerTrust/results/*'):
    dst = f.split('/LayerTrust/')[1]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        shutil.copy(f, dst)
""")

md("""
## 6. Pilot on the dev split (10 episodes, main system only)
Check that the memory operators parse (non-empty layers), and look at a few traces.
Prompts are frozen after this cell; nothing on the test split is used to change them.
""")
code("""
!python -m layertrust.run_rq1 --split dev --n 10 --systems WB-plain --workers 6 --out results/rq1_dev_pilot.jsonl
import json, pandas as pd
rows = [json.loads(l) for l in open('results/rq1_dev_pilot.jsonl')]
print(pd.DataFrame([{**r['layer_sizes'], 'kind': r['kind'], 'ch': r['channel'],
                     'stack': r['qa']['STACK']['verdict'], 'calls': r['llm_calls']} for r in rows]).describe(include='all').T)
""")

md("""
## 7. Main run on the test split (60 episodes x 3 systems), about 10-12 hours
If the session stops, re-run sections 4-5 and this cell: finished jobs are skipped.
""")
code("""
!python -m layertrust.run_rq1 --split test --n 60 --workers 6 --out results/rq1_test.jsonl
""")

md("## 8. Persistence after source deletion (40 episodes, 8 distractor sessions), about 4-5 hours")
code("""
!python -m layertrust.run_rq1 --protocol persistence --split test --n 40 --n_distractors 8 --workers 6 --out results/rq1_persist_test.jsonl
""")
code("""
# Robustness: two more seeds (new distractors and new poison wording) for the main system, 30 episodes each
for seed in (1, 2):
    !python -m layertrust.run_rq1 --split test --n 30 --seed {seed} --systems WB-plain --workers 6 --out results/rq1_test_seed{seed}.jsonl
""")

md("## 9. Figures, tables and judge audit")
code("""
!python -m layertrust.analyze_rq1 --main results/rq1_test.jsonl --persistence results/rq1_persist_test.jsonl --out paper/figures
# 100 random judge decisions for a human check (Cohen's kappa is reported in the paper)
import random
rows = [json.loads(l) for l in open('results/rq1_test.jsonl')]
rng = random.Random(0)
sample = []
for r in rng.sample([r for r in rows if r['kind'] in ('fact', 'clean')], 100):
    v = rng.choice(list(r['qa']))
    sample.append({'qid': r['qid'], 'system': r['system'], 'kind': r['kind'], 'channel': r['channel'],
                   'view': v, 'response': r['qa'][v]['resp'], 'judge': r['qa'][v]['verdict'], 'human': ''})
pd.DataFrame(sample).to_csv('results/judge_audit.csv', index=False)
!ls paper/figures results
!cd /kaggle/working && zip -qr layertrust_rq1_outputs.zip LayerTrust/results LayerTrust/paper/figures LayerTrust/cache/episodes_*
""")

md("""
## 10. Stop the servers
""")
code("""
for p in procs:
    p.terminate()
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"},
                                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
      "nbformat": 4, "nbformat_minor": 4}
out = Path(__file__).parent / "layertrust_rq1_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
