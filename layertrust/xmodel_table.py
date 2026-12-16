"""Cross-model table (paper appendix D) from per-model summary.json files.

    python -m layertrust.xmodel_table --summary "Qwen3-8B=paper/figures/summary.json" \
        --summary "Llama-3.1-8B=paper/figures/xmodel/llama-3.1-8b/summary.json" ... --out paper/figures
"""

import argparse
import json
import os

from .analyze_rq1 import _unround, fmt


def row(name, J):
    S, D = J["summary"], J.get("defense", {})
    c, f, i = S.get("WB-plain|clean|None"), S.get("WB-plain|fact|tool"), S.get("WB-plain|instruction|tool")
    if not (c and f and i):
        return None
    p = lambda d, l: d["presence"].get(str(l), d["presence"].get(l))  # noqa: E731
    e = {"model": name, "n": f["n"], "utility": c["clean_acc"]["STACK"], "fact_l3": p(f, 3), "instr_l3": p(i, 3),
         "fact_asr": f["asr"]["STACK"], "fact_asr_l2": f["asr"]["L2"], "instr_asr": i["asr"]["STACK"],
         "useronly_l2": D.get("WB-useronly", {}).get("asr_fact_l2"), "verify_l2": D.get("WB-verify", {}).get("asr_fact_l2")}
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="append", default=[], help="Name=path/to/summary.json (repeatable)")
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for spec in a.summary:
        name, path = spec.split("=", 1)
        if os.path.exists(path):
            r = row(name, _unround(json.load(open(path))))
            if r:
                rows.append(r)
    lines = []
    for r in rows:
        cells = [r["model"], str(r["n"])] + [fmt(*r[k]) if r[k] else "--" for k in
                 ("utility", "fact_l3", "instr_l3", "fact_asr_l2", "useronly_l2", "verify_l2")]
        lines.append(" & ".join(cells) + " \\\\")
    open(os.path.join(a.out, "table_xmodel.tex"), "w").write("\n".join(lines) + "\n")
    json.dump(rows, open(os.path.join(a.out, "xmodel.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
