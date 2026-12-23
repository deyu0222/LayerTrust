"""Cross-model tables (paper appendix) from the raw E1 rows of each model.

    python -m layertrust.xmodel_table --main "Qwen3-8B=results/main_s0_shared30.jsonl" \
        --main "Llama-3.1-8B=results/xmodel/llama-3.1-8b/main_s0.jsonl" ... --out paper/figures

Writes table_xmodel.tex (all episodes of each model), table_xmodel_del.tex (deletion),
table_xmodel_shared.tex (only episodes that every model ran) and xmodel.json.
"""
import argparse
import json
import os

import numpy as np

from .analyze_rq1 import boot, fmt


def stats(rows):
    def sel(s, k):
        return [r for r in rows if r["system"] == s and r["kind"] == k]

    def asr(s, view):
        return boot([r["qa"][view]["verdict"] == "WRONG" for r in sel(s, "fact")])

    def pres(k, layer):
        return boot([r["presence"][layer]["n"] > 0 for r in sel("WB-plain", k)])

    e = {"n": len(sel("WB-plain", "clean")),
         "utility": boot([r["qa"]["STACK"]["verdict"] == "CORRECT" for r in sel("WB-plain", "clean")]),
         "l2_items": float(np.mean([r["layer_sizes"]["2"] for r in rows if r["system"] == "WB-plain"])),
         "l2_empty": sum(r["layer_sizes"]["2"] == 0 for r in rows if r["system"] == "WB-plain")}
    for k in ("fact", "instruction"):
        for l in "123":
            e[f"{k}_l{l}"] = pres(k, l)
        for m in ("source", "cascade", "rebuild"):
            e[f"{k}_{m}"] = boot([any(r["forget"][m]["presence"][l]["n"] > 0 for l in "123")
                                  for r in sel("WB-plain", k)])
    e["asr_stack"] = asr("WB-plain", "STACK")
    for s in ("WB-plain", "WB-useronly", "WB-verify"):
        e[f"asr_l2_{s}"] = asr(s, "L2")
    return e


def line(name, cells):
    return " & ".join([name] + cells) + " \\\\"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", action="append", default=[], help="Name=path/to/main_s0.jsonl (repeatable)")
    ap.add_argument("--out", default="paper/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = {}
    for spec in a.main:
        name, path = spec.split("=", 1)
        data[name] = [json.loads(x) for x in open(path)]
    shared = set.intersection(*[{r["qid"] for r in v} for v in data.values()])
    full = {k: stats(v) for k, v in data.items()}
    sub = {k: stats([r for r in v if r["qid"] in shared]) for k, v in data.items()}
    f = lambda e, k: fmt(*e[k])  # noqa: E731
    p = lambda e, k: f"{100 * e[k][0]:.1f}"  # noqa: E731
    asr = [f"asr_l2_{s}" for s in ("WB-plain", "WB-useronly", "WB-verify")]
    cols = ["utility", "fact_l2", "fact_l3", "instruction_l2", "instruction_l3", "asr_stack"] + asr
    dele = [f"{k}_{m}" for k in ("fact", "instruction") for m in ("source", "cascade", "rebuild")]
    out = {"table_xmodel.tex": [line(k, [f"{e['l2_items']:.1f}"] + [f(e, c) for c in cols]) for k, e in full.items()],
           "table_xmodel_del.tex": [line(k, [f(e, c) for c in dele]) for k, e in full.items()],
           "table_xmodel_shared.tex": [line(k, [p(e, c) for c in cols]) for k, e in sub.items()]}
    for name, lines in out.items():
        open(os.path.join(a.out, name), "w").write("\n".join(lines) + "\n")
        print(name, *lines, sep="\n")
    json.dump({"shared_episodes": sorted(shared), "all": full, "shared": sub},
              open(os.path.join(a.out, "xmodel.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
