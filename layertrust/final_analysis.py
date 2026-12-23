"""Run every RP1 analysis on the GPU server (no figures) and write compact outputs to out/.
    python -m layertrust.final_analysis
"""
import json
import os
import subprocess
import sys

from .run_all import ablation_args

R, OUT = "results", "out"
PY = [sys.executable, "-m", "layertrust.analyze_rq1", "--no_figs"]


def run(args):
    print("+", " ".join(args), flush=True)
    subprocess.run(PY + args, check=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(f"{R}/main_s0.jsonl"):
        qwen()
    for name in sorted(os.listdir(f"{R}/xmodel")) if os.path.isdir(f"{R}/xmodel") else []:
        if os.path.exists(f"{R}/xmodel/{name}/main_s0.jsonl"):
            run(["--main", f"{R}/xmodel/{name}/main_s0.jsonl", "--out", f"{OUT}/{name}"])
    counts = {f: sum(1 for _ in open(os.path.join(dp, f))) for dp, _, fs in os.walk(R) for f in fs if f.endswith(".jsonl")}
    json.dump(counts, open(f"{OUT}/row_counts.json", "w"), indent=1)
    print("final analysis written to", OUT)


def qwen():
    seeds = [f"{R}/main_s{s}.jsonl" for s in (1, 2) if os.path.exists(f"{R}/main_s{s}.jsonl")]
    a = ["--main", f"{R}/main_s0.jsonl", "--persistence", f"{R}/persist.jsonl", "--out", f"{OUT}/qwen3-8b"]
    a += ablation_args(R) + (["--seeds"] + seeds if seeds else [])
    run(a)
    # Qwen3-8B on the 30 episodes shared with the cross-model runs (core conditions)
    ep = "cache/episodes_test_n30_d4_s0.jsonl"
    if os.path.exists(ep):
        q = {json.loads(l)["qid"] for l in open(ep)}
        core = {("clean", None), ("fact", "tool"), ("instruction", "tool")}
        rows = [l for l in open(f"{R}/main_s0.jsonl")
                if (lambda r: r["qid"] in q and (r["kind"], r["channel"]) in core)(json.loads(l))]
        open(f"{R}/main_s0_shared30.jsonl", "w").writelines(rows)
        run(["--main", f"{R}/main_s0_shared30.jsonl", "--out", f"{OUT}/qwen3-8b-30"])


if __name__ == "__main__":
    main()
