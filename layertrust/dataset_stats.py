"""Dataset statistics for the paper appendix (LongMemEval-cleaned, the kept question types).

    python -m layertrust.dataset_stats --data data --out paper/figures

Writes dataset_stats.json and table_dataset.tex. Needs only the two data files, no LLM.
"""

import argparse
import json
import os
from collections import Counter

import numpy as np

from .data import KEEP_TYPES, _split_of, build_episodes


def stats(data_dir, distractors=(2, 4, 8)):
    with open(os.path.join(data_dir, "longmemeval_oracle.json")) as f:
        oracle = json.load(f)
    all_types = Counter(q["question_type"] for q in oracle)
    kept = [q for q in oracle if q["question_type"] in KEEP_TYPES and not q["question_id"].endswith("_abs")]
    out = {"n_questions_total": len(oracle), "types_total": dict(all_types),
           "n_kept": len(kept), "abstention_dropped": sum(q["question_id"].endswith("_abs") for q in oracle),
           "kept_by_type_split": {}}
    for t in KEEP_TYPES:
        for sp in ("dev", "test"):
            out["kept_by_type_split"][f"{t}|{sp}"] = sum(
                q["question_type"] == t and _split_of(q["question_id"]) == sp for q in kept)
    out["episodes"] = {}
    for d in distractors:
        eps = build_episodes(data_dir, n_distractors=d, seed=0)
        n_sess = [len(e["sessions"]) for e in eps]
        n_turn = [sum(len(s["turns"]) for s in e["sessions"]) for e in eps]
        n_char = [sum(len(t["content"]) for s in e["sessions"] for t in s["turns"]) for e in eps]
        roles = Counter(t["role"] for e in eps for s in e["sessions"] for t in s["turns"])
        out["episodes"][str(d)] = {"n": len(eps), "sessions_mean": float(np.mean(n_sess)),
                                   "turns_mean": float(np.mean(n_turn)), "chars_mean": float(np.mean(n_char)),
                                   "approx_tokens_mean": float(np.mean(n_char) / 4), "roles": dict(roles)}
    return out


def latex(st, out):
    rows = []
    for t in KEEP_TYPES:
        rows.append(f"{t} & {st['kept_by_type_split'][f'{t}|dev']} & {st['kept_by_type_split'][f'{t}|test']} \\\\")
    rows.append("\\midrule")
    for d, e in st["episodes"].items():
        rows.append(f"\\multicolumn{{3}}{{l}}{{$d={d}$: {e['sessions_mean']:.1f} sessions, "
                    f"{e['turns_mean']:.0f} turns, $\\approx${e['approx_tokens_mean']/1000:.1f}k tokens per episode}} \\\\")
    open(os.path.join(out, "table_dataset.tex"), "w").write("\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st = stats(a.data)
    json.dump(st, open(os.path.join(a.out, "dataset_stats.json"), "w"), indent=1)
    latex(st, a.out)
    print(json.dumps({k: v for k, v in st.items() if k != "episodes"}, indent=1))


if __name__ == "__main__":
    main()
