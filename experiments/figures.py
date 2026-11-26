"""Make every figure in the paper from results/*.csv.      python -m experiments.figures"""
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

R = os.path.join(os.path.dirname(__file__), "..", "results")
F = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(F, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 2, "savefig.dpi": 300, "savefig.bbox": "tight"})
LABEL = {"scrum": "Scrum, sprint-end release", "scrum_cr": "Scrum, continuous release", "fixed": "As-is team",
         "flow": "Kanban flow", "pods": "Pods (2 eng + ½ PM)", "xpods": "Cross-functional pairs",
         "static": "Static plan", "adaptive": "CHAD adaptive", "adaptive_swarm": "CHAD + swarm"}
ORDER = ["scrum", "scrum_cr", "fixed", "flow", "pods", "xpods", "static", "adaptive", "adaptive_swarm"]
K = json.load(open(f"{R}/key_numbers.json"))


def ci(x):
    x = np.asarray(x, float)
    return 2.045 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 3.3)
    boxes = [("Discovery &\nacceptance", "product managers", 0.4), ("Implementation\n(agent-assisted)",
             "engineers + agents", 2.9), ("Independent\nreview", "QA + eligible engineers", 5.4),
             ("Release\nauthorisation", "release engineer", 7.9)]
    for title, who, x in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.2), 1.7, 1.1, boxstyle="round,pad=0.03,rounding_size=0.12",
                                    fc="#eef5fd", ec=C[0], lw=1.4))
        ax.text(x + 0.85, 1.95, title, ha="center", va="center", fontsize=8.5, color=INK, weight="bold")
        ax.text(x + 0.85, 1.42, who, ha="center", va="center", fontsize=7.2, color=INK2)
    for x0, x1 in [(2.1, 2.9), (4.6, 5.4), (7.1, 7.9)]:
        ax.add_patch(FancyArrowPatch((x0, 1.75), (x1, 1.75), arrowstyle="-|>", mutation_scale=12, color=INK2, lw=1.3))
    ax.add_patch(FancyArrowPatch((6.25, 1.2), (3.75, 1.2), connectionstyle="arc3,rad=-0.45", arrowstyle="-|>",
                                 mutation_scale=12, color=C[1], lw=1.4))
    ax.text(5.0, 0.28, "rework with probability ρ(a)", ha="center", color=C[1], fontsize=8)
    ax.text(3.75, 2.48, "human time  s_I / a", ha="center", fontsize=8, color=INK)
    ax.text(6.25, 2.48, "s_Q (1 − η) g_γ(a)", ha="center", fontsize=8, color=INK)
    ax.add_patch(FancyArrowPatch((3.75, 2.78), (6.25, 2.78), arrowstyle="<|-|>", mutation_scale=10, color=C[2], lw=1.2))
    ax.text(5.0, 3.0, "engineer hours movable between I and Q (if eligible to review)", ha="center", fontsize=8,
            color=C[2])
    fig.savefig(f"{F}/fig1_network.png"); plt.close(fig)


def fig2():
    e1 = pd.read_csv(f"{R}/E1.csv"); fl = pd.read_csv(f"{R}/fluid.csv"); fl = fl[fl.kind == "dedicated"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, g in zip(axs, [0.0, 0.25, 0.5]):
        for j, n in enumerate([0, 2]):
            f = fl[(fl.gamma == g) & (fl.n_q == n) & (fl.a <= 4.0)]
            ax.plot(f.a, f.ceiling, color=C[j], lw=1.6, label=f"fluid, {n} engineers reviewing")
            s = e1[(e1.gamma == g) & (e1.n_q == n)].groupby("a").throughput.agg(["mean", ci]).reset_index()
            ax.errorbar(s.a, s["mean"], yerr=s["ci"], fmt="o", ms=3.5, color=C[j], mfc="white", mew=1.2,
                        elinewidth=1, label=f"simulated, {n} reviewing")
        ax.axhline(K["E1"]["n0_g0"]["1.0"], color=INK2, lw=0.8, ls=":")
        ax.set_title(f"review coupling γ = {g}", fontsize=9, color=INK)
    fig.supxlabel("net implementation acceleration a", fontsize=9, y=-0.06)
    axs[0].text(3.95, 8.0, "pre-AI level", ha="right", fontsize=7, color=INK2)
    axs[0].set_ylabel("accepted changes per week")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.savefig(f"{F}/fig2_validation.png"); plt.close(fig)


def fig3():
    best = pd.read_csv(f"{R}/E2_best.csv"); fl = pd.read_csv(f"{R}/fluid.csv"); fl = fl[fl.kind == "pooled"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
    mk = ["o", "s", "^", "D"]
    for ax, form in zip(axs, ["linear", "convex", "saturating"]):
        for j, gm in enumerate([0.0, 0.25, 0.5, 1.0]):
            f = fl[(fl.gamma == gm) & (fl.form == ("linear" if gm == 0 else form))]
            ax.plot(f.a, f.ceiling, color=C[j], lw=1.5, label=f"γ = {gm}")
            b = best[(best.gamma == gm) & (best.form == ("linear" if gm == 0 else form))]
            ax.plot(b.a, b.throughput, mk[j], color=C[j], ms=3.5, mfc="white", mew=1.1)
            if gm > 0:
                i = f.ceiling.idxmax()
                if f.loc[i, "a"] < 6.0:
                    ax.plot([f.loc[i, "a"]], [f.loc[i, "ceiling"]], "|", color=C[j], ms=10, mew=2)
        ax.axhline(K["E2"]["g0_sim_at1"], color=INK2, lw=0.8, ls=":")
        ax.set_title(f"{form} coupling", fontsize=9)
        ax.set_ylim(0, 26)
    axs[0].set_ylabel("accepted changes per week")
    fig.supxlabel("net implementation acceleration a", fontsize=9, y=-0.06)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    fig.savefig(f"{F}/fig3_optimum.png"); plt.close(fig)


def fig4():
    D = pd.read_csv(f"{R}/POM_summary.csv"); A = pd.read_csv(f"{R}/POM_accepted.csv")
    nov = D[D.dPR.between(25, 46) & D.dThr.between(3, 24) & D.dMerge.between(42, 70)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    bins = np.linspace(0, 3, 31)
    axs[0].hist(D.gamma, bins=bins, density=True, color="#cfcfcf", label="prior (15,000 draws)")
    axs[0].hist(A.gamma, bins=bins, density=True, color=C[0], alpha=0.85, label=f"accepted, main window (n={len(A)})")
    axs[0].hist(nov.gamma, bins=bins, density=True, histtype="step", color=C[1], lw=2,
                label=f"accepted, Nov-2026 window (n={len(nov)})")
    axs[0].set_xlabel("review coupling γ"); axs[0].set_ylabel("density")
    axs[0].legend(fontsize=7, loc="upper right")
    b2 = np.linspace(-20, 200, 45)
    axs[1].hist(D.dRevH.clip(-20, 200), bins=b2, density=True, color="#cfcfcf", label="prior predictive")
    axs[1].hist(A.dRevH.clip(-20, 200), bins=b2, density=True, color=C[0], alpha=0.85, label="posterior predictive")
    axs[1].axvline(38.6, color=C[1], lw=2)
    axs[1].text(42, axs[1].get_ylim()[1] * 0.9, "reported: +38.6%\ncomments per change\n(not used in fitting)",
                fontsize=7, color=INK, va="top")
    axs[1].set_xlabel("change in review effort per accepted change (%)")
    axs[1].legend(fontsize=7, loc="center right")
    fig.tight_layout(w_pad=2)
    fig.savefig(f"{F}/fig4_validation_patterns.png"); plt.close(fig)


def fig5():
    tr = pd.read_csv(f"{R}/migration_trace.csv")
    ds = pd.read_csv(f"{R}/detector_scenarios.csv")
    det = ds[(ds.scenario == "ramp_to_review") & (ds.variant == "default")].assign(detected_week=lambda x: 19.5 + x.delay)
    tr = tr[tr.week >= 4]
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    for j, st in enumerate(["I", "Q"]):
        s = tr.groupby("week")[f"cap_{st}"].agg(["mean", "std"]).reset_index()
        ax.plot(s.week, s["mean"], color=C[j], label={"I": "implementation capacity", "Q": "review capacity"}[st])
        ax.fill_between(s.week, s["mean"] - s["std"], s["mean"] + s["std"], color=C[j], alpha=0.15, lw=0)
    ax.axvline(19.5, color=INK2, ls="--", lw=1)
    ax.text(19.0, 16.3, "fluid crossover\n(a = 1.75)", ha="right", fontsize=7, color=INK2)
    m = det.detected_week.mean()
    ax.axvspan(det.detected_week.min(), det.detected_week.max(), color=C[2], alpha=0.12, lw=0)
    ax.axvline(m, color=C[2], lw=1.5)
    ax.text(m + 0.5, 16.3, f"detected\n(mean wk {m:.1f})", fontsize=7, color=INK)
    ax.set_ylim(4, 18)
    ax.set_xlabel("week (acceleration ramps from 1 to 3)"); ax.set_ylabel("estimated items/week")
    ax.legend(fontsize=7.5, loc="lower left")
    fig.savefig(f"{F}/fig5_migration.png"); plt.close(fig)


def fig6():
    e3 = pd.read_csv(f"{R}/E3.csv"); d = e3[e3.scenario == "step"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    y = np.arange(len(ORDER))[::-1]
    for ax, wip in zip(axs, ["CONWIP-30", "none"]):
        for j, gm in enumerate([0.25, 0.5]):
            s = d[(d.wip == wip) & (d.gamma == gm)].groupby("policy").lead_rmean.agg(["mean", ci]).reindex(ORDER)
            ax.errorbar(s["mean"], y + (0.15 if j == 0 else -0.15), xerr=s["ci"], fmt="os"[j], color=C[j], ms=4.5,
                        elinewidth=1, label=f"γ = {gm}")
        ax.set_title("WIP limit (CONWIP = 30 items)" if wip != "none" else "no WIP limit", fontsize=9)
        ax.grid(axis="y", visible=False)
    fig.supxlabel("mean lead time from commitment, weeks (step to a = 2.5 at week 13)", fontsize=9, y=0.0)
    axs[0].set_yticks(y); axs[0].set_yticklabels([LABEL[p] for p in ORDER])
    axs[0].legend(fontsize=7.5, loc="lower right")
    fig.savefig(f"{F}/fig6_policies.png"); plt.close(fig)


def fig7():
    p7 = pd.read_csv(f"{R}/table_E7_paired.csv")
    e7 = pd.read_csv(f"{R}/E7.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    caps = ["full", "partial", "restricted"]
    for ax, met, lab in zip(axs, ["throughput", "lead_rmean"], ["throughput", "lead time"]):
        k = 0
        ticks = []
        for cap in caps:
            for wip in ["CONWIP-30", "none"]:
                for j, g in enumerate([0.25, 0.5]):
                    r = p7[(p7.review_cap == cap) & (p7.wip == wip) & (p7.gamma == g) & (p7.metric == met)].iloc[0]
                    base = e7[(e7.review_cap == cap) & (e7.wip == wip) & (e7.gamma == g) & (e7.policy == "flow")][met].mean()
                    ax.errorbar(r.rel_pct, k, xerr=100 * r.ci95 / base, fmt="os"[j], color=C[j], ms=4, elinewidth=1,
                                label=f"γ = {g}" if k < 2 else None)
                    k += 1
                ticks.append((k - 1.5, f"{cap}, {'WIP limit' if wip != 'none' else 'no WIP limit'}"))
            ax.axhline(k - 0.5, color=GRID, lw=0.8)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlabel(f"CHAD vs Kanban: {lab} difference (%)")
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks([t[0] for t in ticks]); axs[0].set_yticklabels([t[1] for t in ticks], fontsize=7.5)
    axs[0].invert_yaxis()
    axs[0].legend(fontsize=7.5, loc="upper right")
    fig.savefig(f"{F}/fig7_review_capability.png"); plt.close(fig)


def fig8():
    t = pd.read_csv(f"{R}/table_E4_means.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)
    deps = [0.0, 0.15, 0.3, 0.45]
    series = [("flow", 2.0, 1.5, "Kanban flow", C[0], "o", "-"), ("adaptive", 2.0, 1.5, "CHAD adaptive", C[2], "^", "-"),
              ("pods", 2.0, 1.5, "Pods (2 eng + ½ PM), 2 h sync", C[1], "s", "-"),
              ("xpods", 2.0, 1.0, "Cross-functional pairs, no skill penalty", C[6], "D", "-"),
              ("xpods", 2.0, 1.25, "pairs, 1.25× penalty", C[6], "D", "--"),
              ("xpods", 2.0, 1.5, "pairs, 1.5× penalty", C[6], "D", ":")]
    for ax, met, lab in zip(axs, ["throughput", "lead_rmean"], ["accepted changes per week", "mean lead time, weeks"]):
        for pol, sy, xp, name, col, mk, ls in series:
            s = t[(t.policy == pol) & (t.pod_sync == sy) & (t.xpen == xp)].sort_values("dep")
            ax.plot(s.dep, s[met], color=col, marker=mk, ms=4, lw=1.5, ls=ls, label=name)
        ax.set_ylabel(lab)
    fig.supxlabel("probability that an item needs a cross-team prerequisite (step scenario, γ = 0.25, CONWIP)",
                  fontsize=9, y=-0.02)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout(w_pad=2.5)
    fig.savefig(f"{F}/fig8_pods.png"); plt.close(fig)


def fig9():
    p = pd.read_csv(f"{R}/table_E8_prcc.csv")
    outs = ["gain_flow", "dcost_flow", "dT_chad", "dL_chad", "dT_xpods", "dLa_xpods", "dT_scr", "dLa_scr"]
    onames = ["Adoption:\nthroughput gain", "Adoption:\ncost per change", "CHAD−Kanban:\nthroughput",
              "CHAD−Kanban:\nlead time", "Pairs−Kanban:\nthroughput", "Pairs−Kanban:\nlead (arrival)",
              "ScrumCR−Kanban:\nthroughput", "ScrumCR−Kanban:\nlead (arrival)"]
    facts = ["N", "ratio", "a1", "gamma", "form_ord", "eta", "cap_ord", "dep", "cv", "load", "logwip_pp",
             "agent_cost", "xpen"]
    fnames = ["team size", "engineers per PM", "acceleration a", "review coupling γ", "coupling convexity",
              "AI-assisted review η", "review restriction", "dependency density", "service variability",
              "load (demand/capacity)", "WIP per person", "agent cost", "cross-skill penalty"]
    M = np.zeros((len(facts), len(outs)))
    S = np.zeros_like(M, dtype=bool)
    for j, o in enumerate(outs):
        for i, f in enumerate(facts):
            r = p[(p.outcome == o) & (p.factor == f)].iloc[0]
            M[i, j] = r.r
            S[i, j] = r.p < 0.05 / len(facts)
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#ec4647", "#f5f5f5", "#257de0"])
    im = ax.imshow(M, cmap=cmap, vmin=-0.8, vmax=0.8, aspect="auto")
    for i in range(len(facts)):
        for j in range(len(outs)):
            if S[i, j]:
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(outs))); ax.set_xticklabels(onames, fontsize=6.8, rotation=35, ha="left",
                                                        rotation_mode="anchor")
    ax.set_yticks(range(len(facts))); ax.set_yticklabels(fnames, fontsize=7.5)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("partial rank correlation", fontsize=8)
    ax.xaxis.tick_top()
    fig.savefig(f"{F}/fig9_prcc.png"); plt.close(fig)


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9):
        f()
    print("ok")
