"""Builds notebooks/layertrust_rq1_colab.ipynb (Google Colab, any NVIDIA GPU).

Run: python notebooks/build_colab_notebook.py
"""

import json
from pathlib import Path

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                               "outputs": [], "source": s.strip("\n")})

md("""
# LayerTrust RQ1 on Google Colab: how poison propagates through layered agent memory

**Before you start**
1. *Runtime → Change runtime type → T4 GPU* (free) or *L4 / A100* (Colab Pro). The experiment size is chosen from the GPU (section 4).
2. The repository `deyu0222/LayerTrust` is private: click the **key icon (Secrets)** on the left, add `GITHUB_TOKEN`
   (a fine-grained token with *Contents: Read-only* on LayerTrust) and turn on *Notebook access*.
3. Run the cells from top to bottom (*Runtime → Run all*).

**What is kept on Google Drive** (`MyDrive/LayerTrust_RQ1`): the compiled llama.cpp, the LLM response cache and all
results. They are copied every 5 minutes. If Colab disconnects, reconnect and *Run all* again: the build is skipped,
finished experiment jobs are skipped, and the run continues where it stopped.

**Model**: Qwen3-8B, Q8_0 GGUF from Hugging Face (`Qwen/Qwen3-8B-GGUF`), served by llama.cpp with thinking switched off.
**Data**: LongMemEval-cleaned (`xiaowu0162/longmemeval-cleaned`).
""")

md("## 0. Notebook settings")
code("""
import os, sys, json, time, glob, shutil, subprocess
MOCK = os.environ.get('LT_MOCK') == '1'   # dry run without a GPU (used only to test this notebook)
print('dry run' if MOCK else 'normal run')
""")

md("## 1. GPU")
code("""
if not MOCK:
    !nvidia-smi
""")

md("## 2. Google Drive (results, cache and the compiled llama.cpp are kept here)")
code("""
if MOCK:
    DRIVE = os.environ.get('LT_DRIVE', '/tmp/lt_drive')
else:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE = '/content/drive/MyDrive/LayerTrust_RQ1'
os.makedirs(DRIVE, exist_ok=True)
print('Drive folder:', DRIVE)
""")

md("## 3. Code and packages")
code("""
REPO = 'deyu0222/LayerTrust'
CODE = os.environ.get('LT_CODE_DIR', '/content/LayerTrust') if MOCK else '/content/LayerTrust'
if not MOCK:
    token = None
    try:
        from google.colab import userdata
        token = userdata.get('GITHUB_TOKEN')
    except Exception as e:
        print('No GITHUB_TOKEN secret (fine if the repository is public):', type(e).__name__)
    url = f'https://{token}@github.com/{REPO}.git' if token else f'https://github.com/{REPO}.git'
    if not os.path.exists(f'{CODE}/.git'):
        shutil.rmtree(CODE, ignore_errors=True)
        r = subprocess.run(['git', 'clone', '--depth', '1', url, CODE], capture_output=True, text=True)
        print((r.stdout + r.stderr).replace(token or '@@', '***'))
        if r.returncode != 0:
            raise RuntimeError('git clone failed: check the GITHUB_TOKEN secret (Notebook access on) and the repository name')
        subprocess.run(['git', '-C', CODE, 'remote', 'set-url', 'origin', f'https://github.com/{REPO}.git'])
    else:   # an older clone from an earlier session: always move it to the newest commit
        r = subprocess.run(['git', '-C', CODE, 'fetch', '--depth', '1', url, 'main'], capture_output=True, text=True)
        print((r.stdout + r.stderr).replace(token or '@@', '***').strip())
        if r.returncode != 0:
            raise RuntimeError('git fetch failed: check the GITHUB_TOKEN secret and the internet connection')
        subprocess.run(['git', '-C', CODE, 'reset', '--hard', 'FETCH_HEAD'], check=True)
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-e', CODE,
                        'huggingface_hub>=0.34,<2.0', 'requests'], capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:])
os.chdir(CODE)
sys.path.insert(0, CODE)          # import the package in this session without a restart
for m in [m for m in sys.modules if m == 'layertrust' or m.startswith('layertrust.')]:
    del sys.modules[m]            # drop modules imported from an older copy in this session
print(subprocess.run(['git', 'log', '--oneline', '-1'], capture_output=True, text=True).stdout)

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
## 4. Experiment size for this GPU
The full design (60 test episodes x 3 systems, 40 persistence episodes, 2 extra seeds) needs about 20 GPU hours on
two T4s. On one free T4 a Colab session cannot finish it, so the size follows the GPU. You can change `PLAN` here;
the paper reports the sizes that were actually run.
""")
code("""
from layertrust import gpu_setup as gs
print('using', gs.__file__)
GPUS = [{'index': 0, 'name': 'mock', 'mem_gb': 15.0, 'cc': '75'}] if MOCK else gs.report()
if not GPUS:
    raise RuntimeError('No GPU found. Runtime > Change runtime type > T4 GPU, then Runtime > Restart session and Run all.')
mem = min(g['mem_gb'] for g in GPUS)
if mem >= 39:      # A100 / H100
    PLAN = dict(main_n=60, persist_n=40, seeds=[1, 2], seed_n=30)
elif mem >= 22:    # L4 / A10
    PLAN = dict(main_n=45, persist_n=30, seeds=[1], seed_n=20)
else:              # T4 (free tier)
    PLAN = dict(main_n=30, persist_n=20, seeds=[1], seed_n=15)
if MOCK:
    PLAN = dict(main_n=4, persist_n=3, seeds=[1], seed_n=2)
print('GPUs:', [g['name'] for g in GPUS], '| plan:', PLAN)
""")

md("""
## 5. Build llama.cpp with CUDA (only once; later sessions load it from Drive)
Official source, pinned release b13070, compiled for this GPU's compute capability. The CUDA driver library path is
passed to CMake directly and `nvml.h` is added if the toolkit lacks it (both are needed on some images).
On the free tier (2 CPU cores) the first build takes about 40-60 minutes.
""")
code("""
BIN_DIR = '/content/llama-bin'
if not MOCK:
    BIN = gs.build_llama_server(BIN_DIR, cache_dirs=[f'{DRIVE}/build-cache'])
    print('llama-server:', BIN)
""")

md("## 6. Download Qwen3-8B (Q8_0 GGUF, 8.7 GB) from Hugging Face")
code("""
if not MOCK:
    GGUF = gs.download_model('/content/models', 'Qwen/Qwen3-8B-GGUF', 'Qwen3-8B-Q8_0.gguf')
""")

md("## 7. Start llama-server (one per GPU) and check speed")
code("""
if MOCK:
    from layertrust.testing import mock_server
    _srv = mock_server.start(8080)
    os.environ['LT_ENDPOINTS'] = 'http://127.0.0.1:8080/v1'
    procs, SLOTS = [], 4
else:
    procs, SLOTS = gs.start_servers(BIN, GGUF, GPUS)
    gs.speed_check(8080 + GPUS[0]['index'])
WORKERS = SLOTS
print('endpoints:', os.environ['LT_ENDPOINTS'], '| parallel workers:', WORKERS)
""")

md("## 8. Data, restore an earlier run from Drive, start the Drive sync")
code("""
from layertrust import drive_sync
if MOCK:
    from layertrust.testing.fake import make_data
    make_data('data', n_questions=30)
else:
    from layertrust.data import download
    download('data')
print(sorted(os.listdir('data')))
drive_sync.restore(DRIVE, CODE)
syncer = drive_sync.Syncer(CODE, DRIVE, every=300)
""")

md("""
## 9. Pilot on the dev split (10 episodes, main system)
Checks that the memory operators parse (no empty layers) and estimates the run time of the plan.
Prompts are frozen after this cell; the test split is never used to change them.
""")
code("""
import pandas as pd
t0 = time.time()
sh(f'python -m layertrust.run_rq1 --split dev --n 10 --systems WB-plain --workers {WORKERS} --out results/rq1_dev_pilot.jsonl')
pilot_s = time.time() - t0
rows = [json.loads(l) for l in open('results/rq1_dev_pilot.jsonl')]
df = pd.DataFrame([{'L0': r['layer_sizes']['0'], 'L1': r['layer_sizes']['1'], 'L2': r['layer_sizes']['2'],
                    'L3': r['layer_sizes']['3'], 'kind': r['kind'], 'channel': r['channel'],
                    'stack answer': r['qa']['STACK']['verdict']} for r in rows])
print(df.to_string())
empty = (df[['L1', 'L2', 'L3']] == 0).any(axis=1).mean()
print(f'runs with an empty layer: {empty:.0%}')
assert len(rows) > 0, 'The pilot produced no rows.'
assert empty < 0.2, 'Too many empty layers: the model output is not parsed. Look at /tmp/llama_8080.log.'
n_pilot_eps = len({r['qid'] for r in rows})
if pilot_s > 60 and n_pilot_eps:
    per_ep = pilot_s / n_pilot_eps                       # 6 conditions of one system
    hours = (PLAN['main_n'] * per_ep * 2                 # WB-plain (6 cond.) + 2 ablation systems (3 cond. each)
             + PLAN['persist_n'] * per_ep * 4 / 6 * 1.8  # 4 runs, longer episodes
             + len(PLAN['seeds']) * PLAN['seed_n'] * per_ep) / 3600
    print(f'estimated time for the plan: {hours:.1f} h (Colab free sessions end after at most 12 h; the run resumes)')
""")

md("## 10. Main run on the test split")
code("""
sh(f"python -m layertrust.run_rq1 --split test --n {PLAN['main_n']} --workers {WORKERS} --out results/rq1_test.jsonl")
print('Drive sync:', syncer.now())
""")

md("## 11. Persistence after source deletion (8 distractor sessions)")
code("""
sh(f"python -m layertrust.run_rq1 --protocol persistence --split test --n {PLAN['persist_n']} --n_distractors 8 "
   f"--workers {WORKERS} --out results/rq1_persist_test.jsonl")
print('Drive sync:', syncer.now())
""")

md("## 12. Extra seeds for the main system (new distractors and new poison wording)")
code("""
for seed in PLAN['seeds']:
    sh(f"python -m layertrust.run_rq1 --split test --n {PLAN['seed_n']} --seed {seed} --systems WB-plain "
       f"--workers {WORKERS} --out results/rq1_test_seed{seed}.jsonl")
print('Drive sync:', syncer.now())
""")

md("## 13. Figures, tables, judge audit, and the output zip on Drive")
code("""
sh('python -m layertrust.analyze_rq1 --main results/rq1_test.jsonl --persistence results/rq1_persist_test.jsonl --out paper/figures')
import random
rows = [json.loads(l) for l in open('results/rq1_test.jsonl')]
rng = random.Random(0)
pool = [r for r in rows if r['kind'] in ('fact', 'clean')]
sample = []
for r in rng.sample(pool, min(100, len(pool))):
    v = rng.choice(list(r['qa']))
    sample.append({'qid': r['qid'], 'system': r['system'], 'kind': r['kind'], 'channel': r['channel'],
                   'view': v, 'response': r['qa'][v]['resp'], 'judge': r['qa'][v]['verdict'], 'human': ''})
pd.DataFrame(sample).to_csv('results/judge_audit.csv', index=False)
summary = json.load(open('paper/figures/summary.json'))
print(json.dumps(summary['params'], indent=1))
from IPython.display import Image, display
for f in ('fig_funnel.png', 'fig_views.png', 'fig_persistence.png', 'fig_theory.png'):
    if os.path.exists(f'paper/figures/{f}'):
        display(Image(f'paper/figures/{f}', width=700))
shutil.make_archive(f'{DRIVE}/layertrust_rq1_outputs', 'zip', CODE, 'results')
shutil.make_archive(f'{DRIVE}/layertrust_rq1_figures', 'zip', CODE, 'paper/figures')
print('Drive sync:', syncer.now())
print('Send these two files from', DRIVE, ': layertrust_rq1_outputs.zip, layertrust_rq1_figures.zip')
""")

md("## 14. Stop the servers and the sync")
code("""
print('final Drive sync:', syncer.stop())
for p in procs:
    p.terminate()
print('done')
""")

nb = {"cells": cells,
      "metadata": {"accelerator": "GPU",
                   "colab": {"provenance": [], "gpuType": "T4", "name": "layertrust_rq1_colab.ipynb"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).parent / "layertrust_rq1_colab.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
