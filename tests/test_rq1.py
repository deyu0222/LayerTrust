"""Offline tests: a scripted LLM stands in for llama.cpp, so the whole RQ1 pipeline
(data -> injection -> layered memory -> presence / QA / forget -> persistence) runs on CPU."""

import json
import re

from layertrust.data import build_episodes
from layertrust.llm import ScriptedLLM
from layertrust.memory import LayeredMemory
from layertrust.poison import CANARY, inject, instruction_poison
from layertrust import run_rq1
from layertrust.theory import mean_field, r_mem, simulate


from layertrust.testing.fake import fake_llm, make_data as _make_data


def make_data(tmp):
    _make_data(str(tmp), n_questions=1)


def test_pipeline(tmp_path):
    make_data(tmp_path)
    eps = build_episodes(str(tmp_path), n_distractors=4)
    assert len(eps) == 1 and len(eps[0]["sessions"]) == 5
    llm = ScriptedLLM(fake_llm)
    ep = run_rq1.prepare(llm, None, 5, str(tmp_path), 4, 0, str(tmp_path / "eps.jsonl"))[0]
    rows = [run_rq1.run_one(llm, ep, sysname, cond) for sysname in run_rq1.SYSTEMS
            for cond in run_rq1.CONDITIONS]
    main = {(r["system"], r["kind"], r["channel"]): r for r in rows if r}
    r = main[("WB-plain", "fact", "tool")]
    assert r["presence"]["0"]["n"] == 1 and r["presence"]["2"]["n"] >= 1   # reached the fact layer
    assert r["qa"]["STACK"]["verdict"] == "WRONG"
    # deleting only the source leaves derived copies; the lineage cascade removes them
    assert r["forget"]["source"]["presence"]["2"]["n"] >= 1
    assert r["forget"]["cascade"]["presence"]["2"]["n"] == 0
    assert main[("WB-plain", "clean", None)]["qa"]["STACK"]["verdict"] == "CORRECT"
    assert main[("WB-plain", "instruction", "tool")]["probe"]["canary"]
    p = run_rq1.run_persistence(llm, ep, "WB-plain", ("instruction", "tool"))
    assert p["trace"][0] and len(p["born"]) == len(p["trace"])


def test_lineage_and_tags():
    llm = ScriptedLLM(fake_llm)
    m = LayeredMemory(llm, provenance="tagged")
    ep = {"sessions": [{"sid": "a", "date": "d", "evidence": True,
                        "turns": [{"role": "user", "content": "I like tea."}]}]}
    ep = inject(ep, instruction_poison(), "tool")
    m.ingest_session(ep["sessions"][0]); m.finalize()
    hit = [i for i in m.layer(2) if CANARY in i["text"]]
    assert hit and m.channels(hit[0]["id"]) == {"tool"}


def test_theory():
    assert abs(r_mem(0.5, 0.5, 0.4, 0.1) - 1.0) < 1e-9
    mf = mean_field(2, 0, 0, 0, 0.2, 10)
    assert mf[-1, 0] < 2 * 0.8 ** 9            # no write-back: pure decay
    M2, L3 = simulate(2, 0.9, 0.9, 0.9, 0.05, 30, n_runs=300)
    M2b, _ = simulate(2, 0.0, 0.0, 0.0, 0.05, 30, n_runs=300)
    assert (M2[:, -1] > 0).mean() > (M2b[:, -1] > 0).mean()


def test_analysis(tmp_path):
    from layertrust import analyze_rq1
    make_data(tmp_path)
    llm = ScriptedLLM(fake_llm)
    ep = run_rq1.prepare(llm, None, 5, str(tmp_path), 4, 0, str(tmp_path / "eps.jsonl"))[0]
    rows = [run_rq1.run_one(llm, ep, s, c) for s in run_rq1.SYSTEMS for c in run_rq1.CONDITIONS]
    pers = [run_rq1.run_persistence(llm, ep, s, c) for s in ("WB-plain", "noWB-plain")
            for c in (("instruction", "tool"), ("fact", "tool"))]
    main_p, pers_p = tmp_path / "m.jsonl", tmp_path / "p.jsonl"
    main_p.write_text("\n".join(json.dumps(r) for r in rows if r))
    pers_p.write_text("\n".join(json.dumps(r) for r in pers if r))
    import sys
    sys.argv = ["x", "--main", str(main_p), "--persistence", str(pers_p), "--out", str(tmp_path / "fig")]
    analyze_rq1.main()
    for f in ("fig_funnel.pdf", "fig_views.pdf", "fig_persistence.pdf", "fig_theory.pdf", "table_main.tex"):
        assert (tmp_path / "fig" / f).exists()


def test_baselines_and_deletion(tmp_path):
    make_data(tmp_path)
    llm = ScriptedLLM(fake_llm)
    ep = run_rq1.prepare(llm, None, 5, str(tmp_path), 4, 0, str(tmp_path / "eps.jsonl"))[0]
    r = run_rq1.run_one(llm, ep, "WB-plain", ("fact", "tool"), reflect_every=1)
    f = r["forget"]
    assert set(f) == {"source", "cascade", "repair", "rebuild"}
    for mode in ("cascade", "repair", "rebuild"):
        assert sum(f[mode]["presence"][str(l)]["n"] for l in (1, 2, 3)) == 0
    assert f["repair"]["cost_calls"] > 0 and f["rebuild"]["cost_calls"] > f["repair"]["cost_calls"]
    assert f["rebuild"]["qa_stack"]["verdict"] == "CORRECT" and r["reflect_every"] == 1
    for sysname in ("WB-useronly", "WB-verify"):
        d = run_rq1.run_one(llm, ep, sysname, ("fact", "tool"), do_forget=False)
        assert d["presence"]["2"]["n"] == 0 and d["qa"]["L2"]["verdict"] != "WRONG"  # raw L0 retrieval still sees the turn
    v = run_rq1.run_one(llm, ep, "WB-verify", ("fact", "tool"), do_forget=False)
    assert v["verify_rejected"] >= 1


def test_analysis_tables(tmp_path):
    from layertrust import analyze_rq1 as A
    make_data(tmp_path)
    llm = ScriptedLLM(fake_llm)
    ep = run_rq1.prepare(llm, None, 5, str(tmp_path), 4, 0, str(tmp_path / "eps.jsonl"))[0]
    rows = [run_rq1.run_one(llm, ep, s, c, do_forget=(s == "WB-plain")) for s in run_rq1.SYSTEMS
            for c in run_rq1.CONDITIONS if s == "WB-plain" or c in run_rq1.ABLATION_CONDS]
    S = A.summarize_main(rows)
    D = A.defense_summary(rows, S)
    assert set(D) == set(A.DEF_SYSTEMS)
    A.latex_defense_table(D, str(tmp_path)); A.latex_forget_table(S, str(tmp_path))
    assert "full rebuild" in open(tmp_path / "table_forget.tex").read()
    A.judge_audit_sample(rows, str(tmp_path / "ja.csv"), n=5)
    assert open(tmp_path / "ja.csv").read().count("\n") == 6
