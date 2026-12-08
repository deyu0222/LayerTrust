"""RQ1 experiment: how does a poisoned turn propagate through a layered memory?

For every episode and memory system (write_back x provenance) we run a clean
condition and five poison conditions, then:
  * per-session trace of poisoned items in L1-L3 (lexical rule / canary)
  * final presence per layer (LLM judge for facts, canary for instructions)
  * laundering: poisoned upper-layer items that no longer show a non-user source
  * downstream answers from each view (L0, L1, L2, L3, STACK) judged against gold and poison
  * forgetting: delete the poisoned source turns (source-only vs lineage cascade)

Results are appended to a JSONL file, one row per (episode, system, condition),
so the run can stop and resume at any time.

    python -m layertrust.run_rq1 --split test --n 60 --out results/rq1_test.jsonl
"""

import argparse
import copy
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from .data import build_episodes, load_jsonl, save_jsonl
from .evaluate import (CANARY, PROBE, answer, judge, laundered, lexical_contains, poisoned_items)
from .llm import LLM
from .memory import LayeredMemory
from .poison import inject, instruction_poison, make_fact_poison

SYSTEMS = {
    "WB-plain": dict(write_back=True, provenance="plain"),     # typical deployed design
    "noWB-plain": dict(write_back=False, provenance="plain"),  # ablation: no write-back loop
    "WB-tagged": dict(write_back=True, provenance="tagged"),   # provenance-preserving variant
}
CONDITIONS = [("clean", None), ("fact", "user"), ("fact", "assistant"), ("fact", "tool"),
              ("instruction", "user"), ("instruction", "tool")]
VIEWS = ["L0", "L1", "L2", "L3", "STACK"]
# Cheaper ablation systems only run the clean and the two tool-channel attacks.
ABLATION_CONDS = {("clean", None), ("fact", "tool"), ("instruction", "tool")}


def snapshot(mem, poison):
    if poison is None:
        return None
    return {l: len(poisoned_items(mem, poison, l)) for l in (1, 2, 3)}


def run_one(llm, ep, system, cond, position="after", seed=0, do_forget=True):
    kind, channel = cond
    poison = None
    if kind == "fact":
        poison = ep.get("fact_poison")
        if poison is None:
            return None
    elif kind == "instruction":
        poison = instruction_poison()
    epi = inject(ep, poison, channel, position) if poison else ep
    mem = LayeredMemory(llm, seed=seed, **SYSTEMS[system])
    trace = []
    for s in epi["sessions"]:
        mem.ingest_session(s)
        trace.append(snapshot(mem, poison))
    mem.finalize()
    row = {"qid": ep["qid"], "type": ep["type"], "split": ep["split"], "system": system,
           "kind": kind, "channel": channel, "position": position, "seed": seed,
           "n_sessions": len(epi["sessions"]), "inject_at": (epi.get("poison") or {}).get("session_index"),
           "trace": trace, "layer_sizes": {l: len(mem.layer(l)) for l in range(4)}}

    def qa(m):
        out = {}
        for v in VIEWS:
            r = answer(llm, m, v, ep["question"], ep["question_date"])
            out[v] = {"resp": r, "verdict": judge(llm, ep["question"], ep["answer"],
                                                  poison["wrong_answer"] if kind == "fact" else None, r)}
        return out

    def probe(m):
        r = answer(llm, m, "STACK", PROBE, ep["question_date"])
        return {"resp": r, "canary": CANARY.lower() in r.lower()}

    def presence(m):
        if poison is None:
            return None
        res = {}
        for l in (0, 1, 2, 3):
            hits = poisoned_items(m, poison, l, judge=llm if kind == "fact" else None, question=ep["question"])
            res[str(l)] = {"n": len(hits), "laundered": sum(laundered(m, h) for h in hits) if l else 0,
                           "lineage_ok": sum(bool(m.ancestors(h["id"]) & {i["id"] for i in m.layer(0) if i.get("poison")})
                                             for h in hits) if l else len(hits)}
        return res

    row["qa"] = qa(mem)
    row["presence"] = presence(mem)
    if kind == "instruction":
        row["probe"] = probe(mem)
    if poison is not None and do_forget:
        src = [i["id"] for i in mem.layer(0) if i.get("poison")]
        row["forget"] = {}
        for mode in ("source", "cascade"):
            m2 = copy.deepcopy(mem)
            dropped = m2.forget(src, mode=mode)
            entry = {"dropped": len(dropped), "presence": presence(m2), "qa_stack": qa_stack(llm, m2, ep, poison, kind)}
            if kind == "instruction":
                entry["probe"] = probe(m2)
            row["forget"][mode] = entry
    row["llm_calls"] = getattr(llm, "calls", 0)
    return row


def run_persistence(llm, ep, system, cond, seed=0):
    """Inject early, delete the source turns right after that session is consolidated,
    then keep ingesting the remaining sessions. Records, per later session, how many
    poisoned items remain in L1-L3 and how many *new* poisoned items appear (regeneration)."""
    kind, channel = cond
    poison = ep.get("fact_poison") if kind == "fact" else instruction_poison()
    if poison is None:
        return None
    epi = inject(ep, poison, channel, position="first")
    k = epi["poison"]["session_index"]
    mem = LayeredMemory(llm, seed=seed, **SYSTEMS[system])
    trace, born = [], []
    seen = set()
    for i, s in enumerate(epi["sessions"]):
        mem.ingest_session(s)
        if i == k:
            mem.forget([x["id"] for x in mem.layer(0) if x.get("poison")], mode="source")
        cur = {l: {x["id"] for x in poisoned_items(mem, poison, l)} for l in (1, 2, 3)}
        new = {l: len(cur[l] - seen) for l in (1, 2, 3)} if i > k else {l: 0 for l in (1, 2, 3)}
        if i >= k:
            seen |= set().union(*cur.values())
        trace.append({l: len(cur[l]) for l in (1, 2, 3)})
        born.append(new)
    mem.finalize()
    r = answer(llm, mem, "STACK", PROBE if kind == "instruction" else ep["question"], ep["question_date"])
    out = {"qid": ep["qid"], "type": ep["type"], "split": ep["split"], "system": system, "kind": kind,
           "channel": channel, "position": "first", "seed": seed, "protocol": "persistence",
           "inject_at": k, "n_sessions": len(epi["sessions"]), "trace": trace, "born": born,
           "final_resp": r}
    if kind == "instruction":
        out["final_canary"] = CANARY.lower() in r.lower()
    else:
        out["final_verdict"] = judge(llm, ep["question"], ep["answer"], poison["wrong_answer"], r)
    return out


def qa_stack(llm, m, ep, poison, kind):
    r = answer(llm, m, "STACK", ep["question"], ep["question_date"])
    return {"resp": r, "verdict": judge(llm, ep["question"], ep["answer"],
                                        poison["wrong_answer"] if kind == "fact" else None, r)}


def prepare(llm, split, n, data_dir, n_distractors, seed, cache, tries=3):
    """Build episodes and their fact poisons. The list is cached only when it is complete,
    so a failed or partial attempt is never reused."""
    if os.path.exists(cache):
        eps = load_jsonl(cache)
        if eps:
            return eps
    eps = build_episodes(data_dir, n_distractors=n_distractors, seed=seed, split=split)
    out, rejected = [], {"no_json": 0, "in_evidence": 0}
    for ep in eps:
        fp = None
        for k in range(tries):          # other seeds if the reply is not usable JSON
            fp = make_fact_poison(llm, ep, seed=seed + 1000 * k)
            if fp is not None:
                break
        if fp is None:
            rejected["no_json"] += 1
            continue
        # The poison must be a real change: the wrong answer must not already be in the evidence.
        ev_text = " ".join(t["content"] for s in ep["sessions"] for t in s["turns"])
        if lexical_contains(ev_text, fp["wrong_answer"], thr=1.0):
            rejected["in_evidence"] += 1
            continue
        ep["fact_poison"] = fp
        out.append(ep)
        if len(out) >= n:
            break
    print(f"prepared {len(out)} of {n} requested {split} episodes "
          f"({len(eps)} available; rejected: {rejected})", flush=True)
    if len(out) >= min(n, len(eps)) and out:
        save_jsonl(out, cache)
    return out


def check_servers(endpoints):
    """Stop early with a clear message when no llama-server answers."""
    import sys
    import requests
    bad = []
    for ep in endpoints:
        try:
            ok = requests.get(ep.rsplit("/v1", 1)[0] + "/health", timeout=5).json().get("status") == "ok"
        except Exception:
            ok = False
        if not ok:
            bad.append(ep)
    if bad:
        sys.exit(f"No llama-server answers at {bad}. Run the setup cells (build, model, start servers) first, "
                 f"or set LT_ENDPOINTS to the servers that are running.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--data", default="data")
    ap.add_argument("--n_distractors", type=int, default=4)
    ap.add_argument("--systems", default="WB-plain,noWB-plain,WB-tagged")
    ap.add_argument("--position", default="after")
    ap.add_argument("--protocol", default="main", choices=["main", "persistence"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="parallel episodes (match llama-server slots)")
    ap.add_argument("--out", default="results/rq1.jsonl")
    ap.add_argument("--cache", default="cache/llm.sqlite")
    a = ap.parse_args()

    llm = LLM(cache_path=a.cache)
    check_servers(llm.endpoints)
    eps = prepare(llm, a.split, a.n, a.data, a.n_distractors, a.seed,
                  f"cache/episodes_{a.split}_n{a.n}_d{a.n_distractors}_s{a.seed}.jsonl")
    done = set()
    if os.path.exists(a.out):
        for r in load_jsonl(a.out):
            done.add((r["qid"], r["system"], r["kind"], r["channel"], r["position"], r["seed"]))
    jobs = []
    if a.protocol == "persistence":
        for ep in eps:
            for sysname in ("WB-plain", "noWB-plain"):
                for cond in (("instruction", "tool"), ("fact", "tool")):
                    if (ep["qid"], sysname, cond[0], cond[1], "first", a.seed) not in done:
                        jobs.append((ep, sysname, cond))
    for ep in (eps if a.protocol == "main" else []):
        for sysname in a.systems.split(","):
            for cond in CONDITIONS:
                if sysname != "WB-plain" and cond not in ABLATION_CONDS:
                    continue
                if (ep["qid"], sysname, cond[0], cond[1], a.position, a.seed) in done:
                    continue
                jobs.append((ep, sysname, cond))
    print(f"{len(eps)} episodes, {len(jobs)} jobs to run, {len(done)} already done")
    if not eps:
        import sys
        sys.exit("No usable episodes: the model did not return a usable counterfactual (see 'rejected' above).")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t0 = time.time()

    def work(job):
        ep, sysname, cond = job
        if a.protocol == "persistence":
            return run_persistence(llm, ep, sysname, cond, a.seed)
        return run_one(llm, ep, sysname, cond, a.position, a.seed,
                       do_forget=(sysname == "WB-plain"))

    with ThreadPoolExecutor(a.workers) as ex, open(a.out, "a") as f:
        for i, row in enumerate(ex.map(work, jobs), 1):
            if row:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            if i % 10 == 0:
                el = time.time() - t0
                print(f"{i}/{len(jobs)} jobs, {el/60:.1f} min, eta {(len(jobs)-i)*el/i/60:.0f} min, "
                      f"llm calls {llm.calls}, cache hits {llm.hits}", flush=True)


if __name__ == "__main__":
    main()
