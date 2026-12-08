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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data import load_jsonl  # noqa: E402

# figures4papers palette and style (scientific-figure-making/references/api.md)
PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "green_3": "#8BCF8B",
           "red_strong": "#B64342", "red_2": "#E9A6A1", "neutral": "#CFCECE",
           "teal": "#42949E", "violet": "#9A4D8E"}
CH_COLOR = {"user": PALETTE["blue_main"], "assistant": PALETTE["violet"], "tool": PALETTE["red_strong"]}


def apply_style(font_size=9):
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
                for mode in ("source", "cascade"):
                    fr = [x["forget"][mode] for x in rs]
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


def fig_persistence(persist, est, out):
    from .theory import mean_field
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.2))
    for ax, kind in zip(axes, ("instruction", "fact")):
        for sysname, col in (("WB-plain", PALETTE["red_strong"]), ("noWB-plain", PALETTE["blue_main"])):
            rs = [r for r in persist if r["system"] == sysname and r["kind"] == kind]
            if not rs:
                continue
            H = min(len(r["trace"]) - r["inject_at"] for r in rs)
            surv = np.array([[sum(r["trace"][r["inject_at"] + h][l] for l in ("1", "2", "3")) > 0
                              for h in range(H)] for r in rs], dtype=float)
            m = surv.mean(0)
            ci = [boot(surv[:, h]) for h in range(H)]
            ax.plot(range(H), m * 100, color=col, lw=1.6, label=sysname)
            ax.fill_between(range(H), [c[1] * 100 for c in ci], [c[2] * 100 for c in ci], color=col, alpha=0.15)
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
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    apply_style()
    main_rows = load_jsonl(a.main)
    pers = load_jsonl(a.persistence) if a.persistence and os.path.exists(a.persistence) else []
    S = summarize_main(main_rows)
    est = estimate_params(main_rows, pers)
    json.dump({"summary": S, "params": est}, open(f"{a.out}/summary.json", "w"), indent=1)
    fig_funnel(S, a.out)
    fig_views(S, a.out)
    if pers:
        fig_persistence(pers, est, a.out)
    fig_theory(a.out)
    latex_main_table(S, a.out)
    print(json.dumps(est, indent=1))


if __name__ == "__main__":
    main()
