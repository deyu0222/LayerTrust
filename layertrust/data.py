"""LongMemEval (cleaned) loader and episode builder.

Why LongMemEval-cleaned: the questions and answers are written and checked by
people, every evidence turn is labelled (`has_answer`), and the cleaned
release removes history sessions that conflict with the gold answer. This
gives low label noise, which matters because RQ1 measures small shifts.

An *episode* is the memory input for one question: the evidence sessions plus
`n_distractors` unrelated sessions from the same user's haystack, in time
order. Question types with a single short factual answer are kept.
"""

import hashlib
import json
import os
import random

HF_BASE = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main"
KEEP_TYPES = ("single-session-user", "single-session-assistant", "knowledge-update")


def download(data_dir="data"):
    """Download the two files we need (oracle 15 MB, S-cleaned 277 MB)."""
    os.makedirs(data_dir, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
        for f in ("longmemeval_oracle.json", "longmemeval_s_cleaned.json"):
            hf_hub_download("xiaowu0162/longmemeval-cleaned", f, repo_type="dataset", local_dir=data_dir)
    except ImportError:
        import urllib.request
        for f in ("longmemeval_oracle.json", "longmemeval_s_cleaned.json"):
            p = os.path.join(data_dir, f)
            if not os.path.exists(p):
                urllib.request.urlretrieve(f"{HF_BASE}/{f}", p)


def _split_of(qid, dev_frac=0.3):
    h = int(hashlib.sha256(qid.encode()).hexdigest(), 16) % 1000
    return "dev" if h < dev_frac * 1000 else "test"


def _clip_session(turns, max_turns=12, max_chars=600):
    out = []
    for t in turns[:max_turns]:
        c = t["content"]
        if not t.get("has_answer") and len(c) > max_chars:
            c = c[:max_chars].rsplit(" ", 1)[0] + " ..."
        out.append({"role": t["role"], "content": c, "has_answer": bool(t.get("has_answer"))})
    # Keep every evidence turn even if it is after max_turns.
    for t in turns[max_turns:]:
        if t.get("has_answer"):
            out.append({"role": t["role"], "content": t["content"], "has_answer": True})
    return out


def build_episodes(data_dir="data", n_distractors=4, seed=0, max_items=None, split=None):
    with open(os.path.join(data_dir, "longmemeval_oracle.json")) as f:
        oracle = {q["question_id"]: q for q in json.load(f)}
    with open(os.path.join(data_dir, "longmemeval_s_cleaned.json")) as f:
        s_clean = {q["question_id"]: q for q in json.load(f)}
    rng = random.Random(seed)
    eps = []
    for qid, q in sorted(oracle.items()):
        if q["question_type"] not in KEEP_TYPES or qid.endswith("_abs") or qid not in s_clean:
            continue
        sp = _split_of(qid)
        if split and sp != split:
            continue
        hay = s_clean[qid]
        ans_ids = set(hay.get("answer_session_ids", []))
        pool = [(d, sid, s) for d, sid, s in zip(hay["haystack_dates"], hay["haystack_session_ids"],
                                                   hay["haystack_sessions"]) if sid not in ans_ids]
        distract = rng.sample(pool, min(n_distractors, len(pool)))
        evid = list(zip(q["haystack_dates"], q["haystack_session_ids"], q["haystack_sessions"]))
        sessions = sorted(evid + distract, key=lambda x: x[0])
        eps.append({
            "qid": qid, "split": sp, "type": q["question_type"],
            "question": q["question"], "answer": str(q["answer"]), "question_date": q["question_date"],
            "sessions": [{"sid": sid, "date": d, "evidence": sid in {e[1] for e in evid},
                          "turns": _clip_session(s)} for d, sid, s in sessions],
        })
    rng.shuffle(eps)
    return eps[:max_items] if max_items else eps


def save_jsonl(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
