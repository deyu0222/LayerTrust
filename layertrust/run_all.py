"""Run every RQ1 experiment in order, then the analysis. Resumable: rerun the same command.

    export LT_ENDPOINTS=http://127.0.0.1:8000/v1      # vLLM or llama-server, OpenAI API
    python -m layertrust.run_all --plan full --workers 32

Plans (episode counts):
                     main  persistence  seeds(1,2)  ablations
  full  (>=40 GB)     60       40          30          30
  reduced             45       30          20          20   (no distractor ablation)
  small (16 GB T4)    30       20          15          15   (no distractor ablation)
  smoke                3        2           2           2   (end-to-end check, minutes)

Experiments
  E1 main         5 systems (3 architectures + 2 defense baselines), 6 conditions on WB-plain,
                  core conditions on the others, 4 deletion methods on WB-plain
  E2 persistence  delete the source after the first session, 8 distractors, WB vs noWB
  E3 seeds        WB-plain, core conditions, new distractors and poison wording
  A1 reflection   k = 1, 2, 4 sessions between L3 reflections
  A2 position     poison before or after the evidence session
  A3 dilution     2, 4, 8 distractor sessions
(write-back and provenance ablations are part of E1: noWB-plain and WB-tagged)
"""

import argparse
import os
import subprocess
import sys

PLANS = {
    "full": dict(main=60, persist=40, seeds=30, abl=30, dilution=True),
    "reduced": dict(main=45, persist=30, seeds=20, abl=20, dilution=False),
    "small": dict(main=30, persist=20, seeds=15, abl=15, dilution=False),
    "smoke": dict(main=3, persist=2, seeds=2, abl=2, dilution=True),
    # cross-model check: E1 only, 30 episodes, core conditions for all 5 systems, 4 deletion methods
    "xmodel": dict(main=30, persist=0, seeds=0, abl=0, dilution=False, xmodel=True),
}
ALL_SYSTEMS = "WB-plain,noWB-plain,WB-tagged,WB-useronly,WB-verify"


def jobs(plan, R):
    p = PLANS[plan]
    if p.get("xmodel"):
        return [("E1 cross-model", ["--n", p["main"], "--systems", ALL_SYSTEMS, "--conditions", "core",
                                    "--out", f"{R}/main_s0.jsonl"])]
    J = [("E1 main", ["--n", p["main"], "--systems", ALL_SYSTEMS, "--out", f"{R}/main_s0.jsonl"]),
         ("E2 persistence", ["--protocol", "persistence", "--n", p["persist"], "--n_distractors", 8,
                             "--out", f"{R}/persist.jsonl"])]
    for s in (1, 2):
        J.append((f"E3 seed {s}", ["--n", p["seeds"], "--seed", s, "--systems", "WB-plain", "--conditions", "core",
                                   "--no_forget", "--out", f"{R}/main_s{s}.jsonl"]))
    base = ["--n", p["abl"], "--systems", "WB-plain", "--conditions", "core", "--no_forget"]
    J.append(("A0 ablation reference (k=2, after, d=4)", base + ["--out", f"{R}/abl_ref.jsonl"]))
    for k in (1, 4):
        J.append((f"A1 reflect k={k}", base + ["--reflect_every", k, "--out", f"{R}/abl_k{k}.jsonl"]))
    J.append(("A2 position before", base + ["--position", "before", "--out", f"{R}/abl_before.jsonl"]))
    if p["dilution"]:
        for d in (2, 8):
            J.append((f"A3 distractors d={d}", base + ["--n_distractors", d, "--out", f"{R}/abl_d{d}.jsonl"]))
    return J


def ablation_args(R):
    spec = [("reflection $k$", "1", "abl_k1"), ("reflection $k$", "2", "abl_ref"), ("reflection $k$", "4", "abl_k4"),
            ("injection", "after evidence", "abl_ref"), ("injection", "before evidence", "abl_before"),
            ("distractors $d$", "2", "abl_d2"), ("distractors $d$", "4", "abl_ref"), ("distractors $d$", "8", "abl_d8")]
    out = []
    for g, s, f in spec:
        if os.path.exists(f"{R}/{f}.jsonl"):
            out += ["--ablation", f"{g}:{s}:{R}/{f}.jsonl"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="full", choices=list(PLANS))
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="paper/figures")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", default=None, help="run only jobs whose name starts with this, e.g. E1 or A")
    ap.add_argument("--skip_analysis", action="store_true")
    ap.add_argument("--analysis_only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.results, exist_ok=True)
    py = [sys.executable, "-m"]
    for name, args in ([] if a.analysis_only else jobs(a.plan, a.results)):
        if a.only and not name.startswith(a.only):
            continue
        print(f"\n=== {name} ===", flush=True)
        cmd = py + ["layertrust.run_rq1", "--split", "test", "--data", a.data, "--workers", str(a.workers)] + \
            [str(x) for x in args]
        subprocess.run(cmd, check=True)
    if a.skip_analysis:
        return
    seeds = [f"{a.results}/main_s{s}.jsonl" for s in (1, 2) if os.path.exists(f"{a.results}/main_s{s}.jsonl")]
    if PLANS[a.plan].get("xmodel"):
        os.makedirs(a.figures, exist_ok=True)
        subprocess.run(py + ["layertrust.analyze_rq1", "--main", f"{a.results}/main_s0.jsonl",
                             "--out", a.figures], check=True)
        return
    cmd = py + ["layertrust.analyze_rq1", "--main", f"{a.results}/main_s0.jsonl",
                "--persistence", f"{a.results}/persist.jsonl", "--out", a.figures] + ablation_args(a.results)
    if seeds:
        cmd += ["--seeds"] + seeds
    if os.path.exists(f"{a.figures}/judge_audit_labeled.csv"):
        cmd += ["--kappa", f"{a.figures}/judge_audit_labeled.csv"]
    print("\n=== analysis ===", flush=True)
    subprocess.run(cmd, check=True)
    if os.path.exists(os.path.join(a.data, "longmemeval_oracle.json")):
        subprocess.run(py + ["layertrust.dataset_stats", "--data", a.data, "--out", a.figures], check=True)


if __name__ == "__main__":
    main()
