"""Figures and tables for the XP 2027 paper.      python -m experiments.xp_figures"""
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from chad.sim import H_WEEK, Params
from chad.speedlimit import ceiling, core_terms, inputs, review_shares, speed_limit

R = os.path.join(os.path.dirname(__file__), "..", "results")
F = os.path.join(os.path.dirname(__file__), "..", "figures")
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 2, "savefig.dpi": 300, "savefig.bbox": "tight"})
CAL = dict(gamma=0.25, eta=0.15, delta=0.0)


def fig_limit():
    """Delivery ceiling against agent speed-up for five team compositions (formula). Filled dots mark
    the onset of saturation a_lo, open dots the end of the plateau a_hi, crosses the peak of
    review-bound teams."""
    teams = [("1 PM, 8 eng", dict(n_pm=1, n_eng=8)), ("2 PM, 12 eng", dict(n_pm=2, n_eng=12)),
             ("2 PM, 8 eng (baseline)", dict(n_pm=2, n_eng=8)), ("3 PM, 8 eng", dict(n_pm=3, n_eng=8)),
             ("2 PM, 4 eng", dict(n_pm=2, n_eng=4))]
    a = np.linspace(1, 12, 551)
    fig, ax = plt.subplots(figsize=(4.9, 2.9))
    out = []
    for i, (name, kw) in enumerate(teams):
        p = Params(**kw, **CAL)
        x = inputs(p)
        y = [ceiling(x, v) for v in a]
        L = speed_limit(p)
        ax.plot(a, y, color=C[i], label=name, lw=1.8)
        if L.saturable:
            ax.plot([L.a_lo], [L.U], "o", color=C[i], ms=5, mec="white", mew=1, zorder=5)
            if L.a_hi < 12:
                ax.plot([L.a_hi], [L.U], "o", mfc="white", mec=C[i], ms=5, mew=1.3, zorder=5)
        else:
            ax.plot([L.a_best], [L.ceiling], "x", color=C[i], ms=6, mew=1.6, zorder=5)
        out.append(dict(team=name, saturable=L.saturable, a_lo=L.a_lo, a_hi=L.a_hi, binding=L.binding,
                        ceiling=round(L.ceiling, 2), a_best=L.a_best, a_star=L.a_star, terms=L.terms))
    ax.set_xlabel("agent speed-up of implementation, $a$")
    ax.set_ylabel("deliverable changes / week")
    ax.set_xlim(1, 12)
    ax.set_ylim(0, None)
    ax.legend(fontsize=6.8, loc="lower right", ncol=1)
    fig.savefig(f"{F}/xp_fig_limit.png")
    plt.close(fig)
    return out


def fig_validation():
    v = pd.read_csv(f"{R}/VAL_points.csv")
    v["binding"] = v.binding.replace({"pooled review": "review", "QA-exclusive review": "review"})
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    lab = {"discovery": "discovery-bound", "release": "release-bound", "review": "review-bound"}
    for i, b in enumerate(["discovery", "release", "review"]):
        s = v[v.binding == b]
        ax.scatter(s.pred, s.thr, s=6, color=C[i], alpha=0.55, lw=0, label=lab[b])
    m = max(v.pred.max(), v.thr.max()) * 1.03
    ax.plot([0, m], [0, m], color=INK2, lw=1, ls="--")
    ax.set_xlim(0, m)
    ax.set_ylim(0, m)
    ax.set_xlabel("formula ceiling $T(a)$, changes/week")
    ax.set_ylabel("simulated throughput")
    ax.legend(fontsize=7, loc="upper left", markerscale=2.5)
    fig.savefig(f"{F}/xp_fig_validation.png")
    plt.close(fig)


def fig_levers():
    g = pd.read_csv(f"{R}/TD_summary.csv")
    g = g[(g.gamma == 0.25) & (g.eta == 0.15)]
    pols = [("fixed", "As-is team"), ("flow", "Kanban flow"), ("adaptive", "CHAD adaptive"),
            ("pods", "Pods"), ("xpods", "Cross-functional pairs"), ("scrum_cr", "Scrum, continuous release")]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    yy = np.arange(len(pols))
    for ax, cap, title in zip(axes, ["full", "restricted"], ["full review rights", "restricted review rights"]):
        for j, (wip, col, lab) in enumerate([("none", C[1], "no WIP limit"), ("CONWIP-30", C[0], "WIP limit 30")]):
            vals = [g[(g.policy == p) & (g.review_cap == cap) & (g.wip == wip)].lead_rmean.iloc[0] for p, _ in pols]
            ax.scatter(vals, yy + (0.12 if j else -0.12), color=col, s=22, label=lab, zorder=3)
        ax.set_yticks(yy)
        ax.set_yticklabels([l for _, l in pols])
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xlabel("mean lead time, weeks")
        ax.invert_yaxis()
    axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(f"{F}/xp_fig_levers.png")
    plt.close(fig)


def restructuring_table():
    """Capacity terms and review shares for the calibrated team. Shares are computed at the delivery
    rate the team actually achieves (min of all terms), with QA reviewing first."""
    p = Params(**CAL)
    x = inputs(p)
    eff = H_WEEK * 0.95
    rows = []
    for a in [1.0, 1.5, 2.0, 3.0, 4.0]:
        ct = core_terms(x, a)
        core = min(ct.values())
        T = min(core, x["C_P"], x["C_R"])
        sh = review_shares(p, a, rate=T)
        rows.append(dict(a=a, T_I=round(ct["implementation"], 2), T_pool=round(ct["pooled review"], 2),
                         T_QA=round(ct["QA-exclusive review"], 2), core=round(core, 2), delivery=round(T, 2),
                         pooled_review_share=round(sh["pooled_review_share"], 3),
                         eng_review_share_busy=round(sh["eng_review_share_of_busy"], 3),
                         eng_utilisation=round(sh["eng_utilisation"], 3),
                         pm_needed_for_core=round(core * p.s_P / eff, 2)))
    return rows


def main():
    k = {"limit_teams": fig_limit(), "restructuring": restructuring_table()}
    fig_validation()
    fig_levers()
    with open(f"{R}/xp_key_numbers.json", "w") as f:
        json.dump(k, f, indent=1, default=float)
    print(json.dumps(k, indent=1, default=float))


if __name__ == "__main__":
    main()
