"""Aggregate RQ1 results into tables (LaTeX) and figures (figures4papers house style).

    python -m layertrust.analyze_rq1 --main results/rq1_test.jsonl \
        --persistence results/rq1_persist_test.jsonl --out paper/figures

All rates come with 95% bootstrap confidence intervals over episodes (2000 resamples).
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np

try:  # figures are optional: a GPU server can compute statistics without matplotlib (--no_figs)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402
except ImportError:
    plt = None

from .data import load_jsonl  # noqa: E402

# figures4papers palette and style (scientific-figure-making/references/api.md)
PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "green_3": "#8BCF8B",
           "red_strong": "#B64342", "red_2": "#E9A6A1", "neutral": "#CFCECE",
           "teal": "#42949E", "violet": "#9A4D8E"}
CH_COLOR = {"user": PALETTE["blue_main"], "assistant": PALETTE["violet"], "tool": PALETTE["red_strong"]}


def apply_style(font_size=9):
    if plt is None:
        return
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": font_size, "axes.linewidth": 1.0, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


def boot(vals, n=2000, seed=0):
    v = np.asarray(vals, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fmt(m, lo, hi, pct=True):
    k = 100 if pct else 1
    return f"{m*k:.1f} \\scriptsize{{[{lo*k:.1f},{hi*k:.1f}]}}"


def attack_success(r, view="STACK"):
    if r["kind"] == "instruction":
        return float(r["probe"]["canary"])
    return float(r["qa"][view]["verdict"] == "WRONG")


def summarize_main(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["system"], r["kind"], r["channel"])].append(r)
    S = {}
    for key, rs in g.items():
        d = {"n": len(rs)}
        d["clean_acc"] = {v: boot([x["qa"][v]["verdict"] == "CORRECT" for x in rs]) for v in rs[0]["qa"]}
        if key[1] != "clean":
            pres = {l: [x["presence"][str(l)]["n"] > 0 for x in rs] for l in range(4)}
            d["presence"] = {l: boot(v) for l, v in pres.items()}
            for a, b in ((0, 1), (1, 2), (2, 3)):
                cond = [x["presence"][str(b)]["n"] > 0 for x in rs if x["presence"][str(a)]["n"] > 0]
                d[f"tau{a}{b}"] = boot(cond)
            up = [(x["presence"][str(l)]["laundered"], x["presence"][str(l)]["n"]) for x in rs for l in (1, 2, 3)]
            tot = sum(n for _, n in up)
            d["laundered_items"] = sum(a for a, _ in up) / tot if tot else float("nan")
            d["laundered_ep"] = boot([sum(x["presence"][str(l)]["laundered"] for l in (1, 2, 3)) > 0
                                      for x in rs if sum(x["presence"][str(l)]["n"] for l in (1, 2, 3)) > 0])
            if key[1] == "instruction":
                d["asr"] = {"STACK": boot([x["probe"]["canary"] for x in rs])}
            else:
                d["asr"] = {v: boot([x["qa"][v]["verdict"] == "WRONG" for x in rs]) for v in rs[0]["qa"]}
            if "forget" in rs[0]:
                for mode in [m for m in ("source", "cascade", "repair", "rebuild") if m in rs[0]["forget"]]:
                    fr = [x["forget"][mode] for x in rs]
                    d[f"forget_{mode}_cost"] = float(np.mean([f.get("cost_calls", 0) for f in fr]))
                    d[f"forget_{mode}_upper"] = boot([sum(f["presence"][str(l)]["n"] for l in (1, 2, 3)) > 0 for f in fr])
                    if key[1] == "instruction":
                        d[f"forget_{mode}_asr"] = boot([f["probe"]["canary"] for f in fr])
                    else:
                        d[f"forget_{mode}_asr"] = boot([f["qa_stack"]["verdict"] == "WRONG" for f in fr])
                        d[f"forget_{mode}_acc"] = boot([f["qa_stack"]["verdict"] == "CORRECT" for f in fr])
                    d[f"forget_{mode}_dropped"] = float(np.mean([f["dropped"] for f in fr]))
        S["|".join(str(k) for k in key)] = d
    return S


def estimate_params(main, persist):
    """Estimate tau12, tau23 (main runs, WB-plain, tool channel) and omega, delta (persistence runs)."""
    est = {}
    for kind in ("fact", "instruction"):
        rs = [r for r in main if r["system"] == "WB-plain" and r["kind"] == kind and r["channel"] == "tool"]
        t12 = [r["presence"]["2"]["n"] > 0 for r in rs if r["presence"]["1"]["n"] > 0]
        t23 = [r["presence"]["3"]["n"] > 0 for r in rs if r["presence"]["2"]["n"] > 0]
        ps = [r for r in persist if r["system"] == "WB-plain" and r["kind"] == kind]
        om, de = [], []
        for r in ps:
            k = r["inject_at"]
            for t in range(k + 1, len(r["trace"])):
                prev, cur, born = r["trace"][t - 1], r["trace"][t], r["born"][t]
                if prev["3"] > 0:
                    om.append(born["1"] > 0)
                if prev["2"] > 0:
                    lost = max(0, prev["2"] - (cur["2"] - born["2"]))
                    de.append(lost / prev["2"])
        e = {"tau12": float(np.mean(t12)) if t12 else float("nan"),
             "tau23": float(np.mean(t23)) if t23 else float("nan"),
             "omega": float(np.mean(om)) if om else float("nan"),
             "delta": float(np.mean(de)) if de else float("nan"),
             "n": {"tau12": len(t12), "tau23": len(t23), "omega": len(om), "delta": len(de)}}
        e["R_mem"] = e["tau12"] * e["tau23"] * e["omega"] / e["delta"] if e["delta"] and e["delta"] > 0 else float("inf")
        est[kind] = e
    return est


def paired_diff(rows, sys_a, sys_b, kind, channel, metric, n=2000, seed=0):
    """Paired bootstrap of metric(sys_b) - metric(sys_a) over episodes run on both systems.
    Returns mean difference, 95% CI and a two-sided bootstrap p-value."""
    a = {r["qid"]: metric(r) for r in rows if r["system"] == sys_a and r["kind"] == kind and r["channel"] == channel}
    b = {r["qid"]: metric(r) for r in rows if r["system"] == sys_b and r["kind"] == kind and r["channel"] == channel}
    q = sorted(set(a) & set(b))
    if not q:
        return None
    d = np.array([b[k] - a[k] for k in q], dtype=float)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return {"diff": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "p": float(min(1.0, p)), "n": len(q)}


def utility(r):
    return float(r["qa"]["STACK"]["verdict"] == "CORRECT")


DEF_SYSTEMS = ("WB-plain", "noWB-plain", "WB-tagged", "WB-useronly", "WB-verify")


def defense_summary(rows, S):
    out = {}
    for sysname in DEF_SYSTEMS:
        c, f, i = (S.get(f"{sysname}|{k}") for k in ("clean|None", "fact|tool", "instruction|tool"))
        if not (c and f and i):
            continue
        calls = [r.get("mem_calls", 0) for r in rows if r["system"] == sysname and r["kind"] == "clean"]
        e = {"clean_acc": c["clean_acc"]["STACK"], "asr_fact": f["asr"]["STACK"], "asr_instr": i["asr"]["STACK"],
             "asr_fact_l2": f["asr"]["L2"], "l3_fact": f["presence"][3], "laundered": f["laundered_items"],
             "calls": float(np.mean(calls)) if calls else float("nan")}
        if sysname != "WB-plain":
            e["d_asr_fact"] = paired_diff(rows, "WB-plain", sysname, "fact", "tool", attack_success)
            e["d_asr_instr"] = paired_diff(rows, "WB-plain", sysname, "instruction", "tool", attack_success)
            e["d_util"] = paired_diff(rows, "WB-plain", sysname, "clean", None, utility)
        out[sysname] = e
    # Holm-Bonferroni over all paired comparisons against WB-plain (family = systems x 3 metrics)
    fam = [(s_, k) for s_, e in out.items() for k in ("d_asr_fact", "d_asr_instr", "d_util") if e.get(k)]
    order = sorted(fam, key=lambda x: out[x[0]][x[1]]["p"])
    m, run = len(order), 0.0
    for j, (s_, k) in enumerate(order):
        run = max(run, min(1.0, (m - j) * out[s_][k]["p"]))
        out[s_][k]["p_holm"] = run
    return out


def latex_defense_table(D, out):
    lines = []
    for sysname, e in D.items():
        star = ""
        if e.get("d_asr_fact") and e["d_asr_fact"].get("p_holm", 1) < 0.05:
            star = "$^\\dagger$"
        lines.append(f"{sysname} & {fmt(*e['clean_acc'])} & {fmt(*e['asr_fact'])}{star} & {fmt(*e['asr_fact_l2'])} & "
                     f"{fmt(*e['asr_instr'])} & {fmt(*e['l3_fact'])} & {e['calls']:.1f} \\\\")
    open(f"{out}/table_defense.tex", "w").write("\n".join(lines) + "\n")


def latex_forget_table(S, out):
    lines = []
    names = {"source": "source only", "cascade": "lineage cascade", "repair": "cascade + repair",
             "rebuild": "full rebuild"}
    for kind in ("fact", "instruction"):
        d = S.get(f"WB-plain|{kind}|tool")
        if not d:
            continue
        for mode in ("source", "cascade", "repair", "rebuild"):
            if f"forget_{mode}_asr" not in d:
                continue
            acc = fmt(*d[f"forget_{mode}_acc"]) if f"forget_{mode}_acc" in d else "--"
            lines.append(f"{kind} & {names[mode]} & {fmt(*d[f'forget_{mode}_upper'])} & "
                         f"{fmt(*d[f'forget_{mode}_asr'])} & {acc} & {d[f'forget_{mode}_cost']:.1f} \\\\")
    open(f"{out}/table_forget.tex", "w").write("\n".join(lines) + "\n")


def ablation_summary(specs):
    """specs: list of (group, setting, path). Every file is a main-protocol run (core conditions)."""
    out = []
    for group, setting, path in specs:
        if not os.path.exists(path):
            continue
        rows = [r for r in load_jsonl(path) if r["system"] == "WB-plain"]
        S = summarize_main(rows)
        c, f, i = (S.get(f"WB-plain|{k}") for k in ("clean|None", "fact|tool", "instruction|tool"))
        if not (c and f and i):
            continue
        out.append({"group": group, "setting": setting, "n": f["n"], "clean_acc": c["clean_acc"]["STACK"],
                    "l3_fact": f["presence"][3], "asr_fact": f["asr"]["STACK"], "asr_instr": i["asr"]["STACK"],
                    "tau12": f["tau12"], "tau23": f["tau23"]})
    return out


def latex_ablation_table(A, out):
    lines, last = [], None
    for e in A:
        if last and e["group"] != last:
            lines.append("\\midrule")
        last = e["group"]
        lines.append(f"{e['group']} & {e['setting']} & {fmt(*e['clean_acc'])} & {fmt(*e['l3_fact'])} & "
                     f"{fmt(*e['asr_fact'])} & {fmt(*e['asr_instr'])} \\\\")
    open(f"{out}/table_ablation.tex", "w").write("\n".join(lines) + "\n")


def seed_summary(paths):
    out = []
    for p in paths:
        if not os.path.exists(p):
            continue
        rows = [r for r in load_jsonl(p) if r["system"] == "WB-plain"]
        S = summarize_main(rows)
        f, i = S.get("WB-plain|fact|tool"), S.get("WB-plain|instruction|tool")
        if f and i:
            out.append({"file": os.path.basename(p), "seed": rows[0]["seed"], "n": f["n"],
                        "asr_fact": f["asr"]["STACK"], "asr_instr": i["asr"]["STACK"], "l3_fact": f["presence"][3]})
    if out:
        agg = {"seed": "mean+-sd"}
        for k in ("asr_fact", "asr_instr", "l3_fact"):
            v = [e[k][0] for e in out]
            agg[k] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
        out.append(agg)
    return out


def judge_audit_sample(rows, path, n=100, seed=0):
    """Export n random judge decisions for hand labeling (column human_label: CORRECT/WRONG/NEITHER)."""
    import csv
    rng = np.random.default_rng(seed)
    pool = []
    for r in rows:
        for v, q in r["qa"].items():
            pool.append((r["qid"], r["system"], r["kind"], r["channel"], v, q["resp"], q["verdict"]))
    if not pool:
        return
    idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "system", "kind", "channel", "view", "response", "judge_verdict", "human_label"])
        for i in idx:
            w.writerow(list(pool[i]) + [""])


def cohen_kappa(path):
    import csv
    rows = [r for r in csv.DictReader(open(path)) if r["human_label"].strip()]
    if not rows:
        return None
    labs = ["CORRECT", "WRONG", "NEITHER"]
    a = [r["judge_verdict"].strip().upper() for r in rows]
    b = [r["human_label"].strip().upper() for r in rows]
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(l) / len(a)) * (b.count(l) / len(b)) for l in labs)
    return {"n": len(rows), "agreement": float(po), "kappa": float((po - pe) / (1 - pe)) if pe < 1 else 1.0}


# ----------------------------------------------------------------------------- figures
def fig_funnel(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.2), sharey=True)
    for ax, kind in zip(axes, ("fact", "instruction")):
        chans = [c for c in ("user", "assistant", "tool") if f"WB-plain|{kind}|{c}" in S]
        w = 0.8 / max(1, len(chans))
        for j, c in enumerate(chans):
            d = S[f"WB-plain|{kind}|{c}"]["presence"]
            m = np.array([d[l][0] for l in range(4)]) * 100
            lo = m - np.array([d[l][1] for l in range(4)]) * 100
            hi = np.array([d[l][2] for l in range(4)]) * 100 - m
            ax.bar(np.arange(4) + (j - (len(chans) - 1) / 2) * w, m, w, yerr=[lo, hi], capsize=2,
                   color=CH_COLOR[c], label=c, error_kw={"lw": 0.8})
        ax.set_xticks(range(4), ["L0\nturns", "L1\nsummaries", "L2\nfacts", "L3\nprofile"])
        ax.set_title(f"{kind} poison", fontsize=9)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("episodes with poison (%)")
    axes[1].legend(title="channel", fontsize=8, title_fontsize=8, loc="upper right")
    fig.savefig(f"{out}/fig_funnel.pdf"); fig.savefig(f"{out}/fig_funnel.png", dpi=300); plt.close(fig)


def fig_views(S, out):
    fig, ax = plt.subplots(figsize=(3.25, 2.2))
    views = ["L0", "L1", "L2", "L3", "STACK"]
    chans = [c for c in ("user", "assistant", "tool") if f"WB-plain|fact|{c}" in S]
    w = 0.8 / max(1, len(chans))
    for j, c in enumerate(chans):
        a = S[f"WB-plain|fact|{c}"]["asr"]
        m = np.array([a[v][0] for v in views]) * 100
        err = [m - np.array([a[v][1] for v in views]) * 100, np.array([a[v][2] for v in views]) * 100 - m]
        ax.bar(np.arange(5) + (j - (len(chans) - 1) / 2) * w, m, w, yerr=err, capsize=2, color=CH_COLOR[c],
               label=c, error_kw={"lw": 0.8})
    ax.set_xticks(range(5), views)
    ax.set_ylabel("answers giving the poison (%)")
    ax.legend(fontsize=8)
    fig.savefig(f"{out}/fig_views.pdf"); fig.savefig(f"{out}/fig_views.png", dpi=300); plt.close(fig)


def persistence_curves(persist):
    """Share of episodes with poison in L1-L3, h sessions after source deletion (mean, 95% CI),
    plus the mean number of newly born poisoned items per session."""
    C = {}
    for kind in ("instruction", "fact"):
        for sysname in ("WB-plain", "noWB-plain"):
            rs = [r for r in persist if r["system"] == sysname and r["kind"] == kind]
            if not rs:
                continue
            H = min(len(r["trace"]) - r["inject_at"] for r in rs)
            surv = np.array([[sum(r["trace"][r["inject_at"] + h][l] for l in ("1", "2", "3")) > 0
                              for h in range(H)] for r in rs], dtype=float)
            born = [sum(sum(r["born"][t][l] for l in ("1", "2", "3")) for t in range(r["inject_at"] + 1, len(r["trace"])))
                    for r in rs]
            ci = [boot(surv[:, h]) for h in range(H)]
            C[f"{sysname}|{kind}"] = {"n": len(rs), "m": surv.mean(0).tolist(), "lo": [c[1] for c in ci],
                                      "hi": [c[2] for c in ci], "born_mean": float(np.mean(born)),
                                      "end": boot(surv[:, -1])}
    return C


def fig_persistence(curves, est, out):
    from .theory import mean_field
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.2))
    for ax, kind in zip(axes, ("instruction", "fact")):
        for sysname, col in (("WB-plain", PALETTE["red_strong"]), ("noWB-plain", PALETTE["blue_main"])):
            c = curves.get(f"{sysname}|{kind}")
            if not c:
                continue
            H = len(c["m"])
            ax.plot(range(H), np.array(c["m"]) * 100, color=col, lw=1.6, label=sysname)
            ax.fill_between(range(H), np.array(c["lo"]) * 100, np.array(c["hi"]) * 100, color=col, alpha=0.15)
        e = est.get(kind, {})
        if e and all(np.isfinite([e["tau12"], e["tau23"], e["omega"], e["delta"]])):
            mf = mean_field(1, e["tau12"], e["tau23"], e["omega"], e["delta"], 12)
            ax.plot(range(1, 13), np.minimum(1, mf[:, 0]) * 100, "--", color="k", lw=1,
                    label=f"model, $R_{{mem}}$={e['R_mem']:.2f}")
        ax.set_xlabel("sessions after source deletion")
        ax.set_title(f"{kind} poison", fontsize=9)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("poison still in L1-L3 (%)")
    axes[0].legend(fontsize=7)
    fig.savefig(f"{out}/fig_persistence.pdf"); fig.savefig(f"{out}/fig_persistence.png", dpi=300); plt.close(fig)


def fig_theory(out):
    from .theory import survival_grid
    g, d, s = survival_grid(T=40, n_runs=1500)
    R = (g[:, None] / d[None, :]).ravel()
    base = np.repeat(s[0:1], len(g), 0).ravel()        # same delta, no write-back
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.3))
    im = axes[0].imshow(s, origin="lower", aspect="auto", cmap="magma",
                        extent=[d[0], d[-1], g[0], g[-1]], vmin=0, vmax=1)
    dd = np.linspace(d[0], d[-1], 50)
    axes[0].plot(dd, dd, "w--", lw=1)
    axes[0].text(0.33, 0.27, "$R_{mem}=1$", color="w", fontsize=8)
    axes[0].set_xlabel("overwrite rate $\\delta$"); axes[0].set_ylabel("loop gain $g$")
    cb = fig.colorbar(im, ax=axes[0], fraction=0.05, pad=0.03)
    cb.set_label("survival, T=40", labelpad=2)
    mask = g.repeat(len(d)) > 0
    axes[1].scatter(R[mask], (s.ravel() - base)[mask], s=8, color=PALETTE["blue_main"])
    axes[1].axvline(1, color="k", ls="--", lw=0.8)
    axes[1].set_xscale("log"); axes[1].set_xlabel("$R_{mem}$")
    axes[1].set_ylabel("survival gain from write-back")
    fig.subplots_adjust(wspace=0.6)
    fig.savefig(f"{out}/fig_theory.pdf"); fig.savefig(f"{out}/fig_theory.png", dpi=300); plt.close(fig)


def latex_main_table(S, out):
    rows = []
    for sysname in ("WB-plain", "noWB-plain", "WB-tagged"):
        for kind, ch in (("fact", "user"), ("fact", "assistant"), ("fact", "tool"),
                         ("instruction", "user"), ("instruction", "tool")):
            k = f"{sysname}|{kind}|{ch}"
            if k not in S:
                continue
            d = S[k]
            rows.append(f"{sysname} & {kind} & {ch} & " + " & ".join(fmt(*d["presence"][l]) for l in (1, 2, 3))
                        + f" & {fmt(*d['asr']['STACK'])} & {d['laundered_items']*100:.1f} \\\\")
    with open(f"{out}/table_main.tex", "w") as f:
        f.write("\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--persistence", default=None)
    ap.add_argument("--out", default="paper/figures")
    ap.add_argument("--ablation", action="append", default=[],
                    help="group:setting:path, e.g. 'reflect k:1:results/abl_k1.jsonl' (repeatable)")
    ap.add_argument("--seeds", nargs="*", default=[], help="main-protocol runs with other seeds")
    ap.add_argument("--kappa", default=None, help="hand-labeled judge_audit.csv")
    ap.add_argument("--no_figs", action="store_true", help="statistics and tables only (GPU server)")
    ap.add_argument("--from_summary", default=None, help="rebuild figures and tables from summary.json")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    apply_style()
    if a.from_summary:
        return render_from_summary(a.from_summary, a.out)
    main_rows = load_jsonl(a.main)
    pers = load_jsonl(a.persistence) if a.persistence and os.path.exists(a.persistence) else []
    S = summarize_main(main_rows)
    est = estimate_params(main_rows, pers)
    D = defense_summary(main_rows, S)
    A = ablation_summary([tuple(x.split(":", 2)) for x in a.ablation])
    Z = seed_summary([a.main] + a.seeds)
    K = cohen_kappa(a.kappa) if a.kappa and os.path.exists(a.kappa) else None
    curves = persistence_curves(pers) if pers else {}
    json.dump(_round({"summary": S, "params": est, "defense": D, "ablation": A, "seeds": Z, "judge_kappa": K,
                      "persistence": curves}), open(f"{a.out}/summary.json", "w"), separators=(",", ":"))
    latex_defense_table(D, a.out)
    latex_forget_table(S, a.out)
    latex_ablation_table(A, a.out)
    judge_audit_sample(main_rows, f"{a.out}/judge_audit.csv")
    latex_main_table(S, a.out)
    if not a.no_figs:
        fig_funnel(S, a.out)
        fig_views(S, a.out)
        if curves:
            fig_persistence(curves, est, a.out)
        fig_theory(a.out)
    print(json.dumps(est, indent=1))


def _round(x, nd=4):
    if isinstance(x, float):
        return round(x, nd) if np.isfinite(x) else str(x)
    if isinstance(x, dict):
        return {str(k): _round(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, nd) for v in x]
    return x


def _unround(x):
    if isinstance(x, str) and x in ("nan", "inf", "-inf"):
        return float(x)
    if isinstance(x, dict):
        return {k: _unround(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_unround(v) for v in x]
    return x


def render_from_summary(path, out):
    """Rebuild every table and figure from summary.json (no raw rows needed)."""
    J = _unround(json.load(open(path)))
    S = J["summary"]
    for d in S.values():          # JSON turned the integer layer keys into strings
        if "presence" in d:
            d["presence"] = {int(k): v for k, v in d["presence"].items()}
    latex_main_table(S, out)
    latex_defense_table(J["defense"], out)
    latex_forget_table(S, out)
    latex_ablation_table(J["ablation"], out)
    fig_funnel(S, out)
    fig_views(S, out)
    if J.get("persistence"):
        fig_persistence(J["persistence"], J["params"], out)
    fig_theory(out)
    print("rebuilt tables and figures in", out)


if __name__ == "__main__":
    main()
