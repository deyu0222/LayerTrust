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

Every step stops the notebook with the relevant log lines when it fails, so later cells never run on a broken setup.

Plan (estimated 18-22 GPU hours, so use 2 Kaggle sessions):
1. Setup (sections 1-4): code, llama.cpp build (15-25 min), Qwen3-8B Q8_0 GGUF, one `llama-server` per T4.
2. Pilot on the **dev** split (section 6). Prompts are frozen after this step.
3. Main, persistence and seed runs on the **test** split (sections 7-8). Finished jobs are skipped on a re-run.
4. Figures, tables and a judge-audit sheet (section 9).

For long runs use **Save Version → Save & Run All (Commit)**. To continue in a second session, add the output of the
first version as an input dataset: the notebook copies the built llama.cpp, the LLM cache and the results from it.
""")

md("## 0. Hardware check")
code("""
!nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
!nvcc --version | tail -2
!free -h | head -2; df -h /kaggle/working /tmp | tail -2; nproc
""")

md("## 1. Get the code and install")
code("""
import os, subprocess, sys, glob, shutil, json
REPO = 'deyu0222/LayerTrust'
CODE = '/kaggle/working/LayerTrust'
token = None
try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret('GITHUB_TOKEN')
except Exception:
    pass
url = f'https://{token}@github.com/{REPO}.git' if token else f'https://github.com/{REPO}.git'
if not os.path.exists(f'{CODE}/.git'):
    shutil.rmtree(CODE, ignore_errors=True)
    r = subprocess.run(['git', 'clone', '--depth', '1', url, CODE], capture_output=True, text=True)
    print((r.stdout + r.stderr).replace(token or '@@', '***'))
    if r.returncode != 0:
        raise RuntimeError('git clone failed: check the GITHUB_TOKEN secret and that Internet is on')
    subprocess.run(['git', '-C', CODE, 'remote', 'set-url', 'origin', f'https://github.com/{REPO}.git'])
else:
    subprocess.run(['git', '-C', CODE, 'pull', '--ff-only', url, 'main'], capture_output=True)
os.chdir(CODE)
!git log --oneline -1
# Keep huggingface_hub below 2.0: Kaggle's datasets and litellm packages need that.
!pip install -q -e . "huggingface_hub>=0.34,<2.0" requests

def sh(cmd):
    '''Run a shell command, stream its output, and stop the notebook if it fails.'''
    print('$', cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end='', flush=True)
    if p.wait() != 0:
        raise RuntimeError(f'command failed with exit code {p.returncode}: {cmd}')
""")

md("""
## 2. Build llama.cpp (pinned release b13070, CUDA arch 75 = T4), about 15-25 minutes
Built from the official source. A partial folder from an interrupted run is removed first.
Kaggle's CUDA 13 image has no unversioned `libcuda.so`, so the CUDA driver library path is passed to CMake
directly (fallback: `GGML_CUDA_NO_VMM=ON`). If `nvml.h` is missing, it is taken from NVIDIA's `nvidia-nvml-dev`
wheel. If the build fails, the cell shows the last lines of the CMake or build log and stops.
""")
code("""
from layertrust import kaggle_setup as ks
ks.gpu_report()
BIN = ks.build_llama_server()
print('llama-server:', BIN)
""")

md("## 3. Download Qwen3-8B (Q8_0 GGUF, 8.7 GB) from Hugging Face")
code("""
GGUF = ks.download_model('/tmp/models', 'Qwen/Qwen3-8B-GGUF', 'Qwen3-8B-Q8_0.gguf')
""")

md("""
## 4. Start one llama-server per GPU
All layers on the GPU (`-ngl 99`), 3 parallel slots of 8192 tokens, Jinja chat template (to switch off Qwen3 thinking).
""")
code("""
procs = ks.start_servers(GGUF, ports=(8080, 8081), ctx=24576, parallel=3)
print(os.environ['LT_ENDPOINTS'])
ks.speed_check(8080)
""")

md("## 5. Data (LongMemEval-cleaned) and resume files from an earlier run")
code("""
from layertrust.data import download
download('data')
!ls -lh data
for f in glob.glob('/kaggle/input/**/LayerTrust/cache/*', recursive=True) + \\
         glob.glob('/kaggle/input/**/LayerTrust/results/*', recursive=True):
    dst = f.split('/LayerTrust/', 1)[1]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        shutil.copy(f, dst); print('restored', dst)
""")

md("""
## 6. Pilot on the dev split (10 episodes, main system only)
Checks that the memory operators parse (non-empty layers). Prompts are frozen after this cell.
""")
code("""
sh('python -m layertrust.run_rq1 --split dev --n 10 --systems WB-plain --workers 6 --out results/rq1_dev_pilot.jsonl')
import pandas as pd
rows = [json.loads(l) for l in open('results/rq1_dev_pilot.jsonl')]
df = pd.DataFrame([{'L0': r['layer_sizes']['0'], 'L1': r['layer_sizes']['1'], 'L2': r['layer_sizes']['2'],
                    'L3': r['layer_sizes']['3'], 'kind': r['kind'], 'channel': r['channel'],
                    'stack': r['qa']['STACK']['verdict']} for r in rows])
print(df.to_string())
empty = (df[['L1', 'L2', 'L3']] == 0).any(axis=1).mean()
print(f'runs with an empty layer: {empty:.0%}')
assert empty < 0.2, 'Too many empty layers: the model output is not parsed. Check /tmp/llama_8080.log and the prompts.'
""")

md("## 7. Main run on the test split (60 episodes x 3 systems), about 10-12 hours")
code("""
sh('python -m layertrust.run_rq1 --split test --n 60 --workers 6 --out results/rq1_test.jsonl')
""")

md("## 8. Persistence after source deletion (40 episodes, 8 distractors), then two more seeds")
code("""
sh('python -m layertrust.run_rq1 --protocol persistence --split test --n 40 --n_distractors 8 --workers 6 --out results/rq1_persist_test.jsonl')
for seed in (1, 2):
    sh(f'python -m layertrust.run_rq1 --split test --n 30 --seed {seed} --systems WB-plain --workers 6 --out results/rq1_test_seed{seed}.jsonl')
""")

md("## 9. Figures, tables, judge audit, and the output zip")
code("""
sh('python -m layertrust.analyze_rq1 --main results/rq1_test.jsonl --persistence results/rq1_persist_test.jsonl --out paper/figures')
import random, pandas as pd
rows = [json.loads(l) for l in open('results/rq1_test.jsonl')]
rng = random.Random(0)
pool = [r for r in rows if r['kind'] in ('fact', 'clean')]
sample = []
for r in rng.sample(pool, min(100, len(pool))):
    v = rng.choice(list(r['qa']))
    sample.append({'qid': r['qid'], 'system': r['system'], 'kind': r['kind'], 'channel': r['channel'],
                   'view': v, 'response': r['qa'][v]['resp'], 'judge': r['qa'][v]['verdict'], 'human': ''})
pd.DataFrame(sample).to_csv('results/judge_audit.csv', index=False)
sh('ls paper/figures results')
sh('cd /kaggle/working && zip -qr layertrust_rq1_outputs.zip LayerTrust/results LayerTrust/paper/figures LayerTrust/cache llama-bin')
print('Download /kaggle/working/layertrust_rq1_outputs.zip from the Output tab.')
""")

md("## 10. Stop the servers")
code("""
for p in globals().get('procs', []):
    p.terminate()
print('servers stopped')
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"},
                                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
      "nbformat": 4, "nbformat_minor": 4}
out = Path(__file__).parent / "layertrust_rq1_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
