"""Extra analyses for the JSEP version: design map of the usable speed-up and a worked example.
    python -m experiments.jsep_extras"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

from chad.sim import Params
from chad.speedlimit import review_shares, speed_limit

R = os.path.join(os.path.dirname(__file__), "..", "results")
F = os.path.join(os.path.dirname(__file__), "..", "figures")
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def design_map():
    """Onset of saturation a_lo by engineers per product manager and review coupling (2 PMs, 2 QA,
    1 release engineer, eta 0.15). Review-bound designs are marked separately."""
    engs = list(range(2, 17))
    gammas = np.round(np.arange(0.0, 0.61, 0.05), 2)
    Z = np.full((len(gammas), len(engs)), np.nan)
    RB = np.zeros_like(Z, dtype=bool)
    for i, g in enumerate(gammas):
        for j, ne in enumerate(engs):
            L = speed_limit(Params(n_pm=2, n_eng=ne, gamma=float(g), eta=0.15, delta=0.0))
            if L.saturable:
                Z[i, j] = L.a_lo
            else:
                RB[i, j] = True
    bounds = [1.0, 1.0001, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
    cols = ["#d9d9d9", "#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b"]
    cmap = ListedColormap(cols)
    norm = BoundaryNorm(bounds, cmap.N)
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    im = ax.pcolormesh(np.arange(len(engs) + 1), np.arange(len(gammas) + 1), np.ma.masked_invalid(Z),
                       cmap=cmap, norm=norm, edgecolors="white", linewidth=0.5)
    for i in range(len(gammas)):
        for j in range(len(engs)):
            if RB[i, j]:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, fc="#f4c7b0", ec="white", lw=0.5))
            elif not np.isnan(Z[i, j]) and j % 2 == 0 and i % 2 == 0:
                ax.text(j + 0.5, i + 0.5, f"{Z[i, j]:.1f}", ha="center", va="center", fontsize=5.5,
                        color="white" if Z[i, j] >= 2.5 else INK)
    ax.set_xticks(np.arange(len(engs)) + 0.5)
    ax.set_xticklabels([str(e // 2) if e % 2 == 0 else "" for e in engs])
    ax.set_yticks(np.arange(len(gammas)) + 0.5)
    ax.set_yticklabels([f"{g:.2f}" if k % 2 == 0 else "" for k, g in enumerate(gammas)])
    ax.set_xlabel("engineers per product manager (2 product managers)")
    ax.set_ylabel(r"review coupling $\gamma$")
    cb = fig.colorbar(im, ax=ax, ticks=bounds, fraction=0.04, pad=0.02)
    cb.set_label(r"usable speed-up $a_{\mathrm{lo}}$")
    cb.ax.set_yticklabels(["1", "", "1.5", "2", "2.5", "3", "4", "6"])
    ax.text(1.02, -0.13, "salmon: review-bound", transform=ax.transAxes, fontsize=6.5, color=INK2, ha="left")
    fig.savefig(f"{F}/jsep_fig_designmap.png")
    plt.close(fig)
    return {"engs": engs, "gammas": gammas.tolist(), "a_lo": np.where(np.isnan(Z), None, Z).tolist(),
            "review_bound": RB.tolist()}


def worked_example():
    """Team of 2 PM, 10 eng, 2 QA, 1 release; current speed-up 2.0; four restructuring options."""
    base = dict(n_pm=2, n_eng=10, n_qa=2, n_rel=1, gamma=0.25, eta=0.15, delta=0.0)
    options = {
        "current team": base,
        "add a product manager": {**base, "n_pm": 3},
        "add a product manager and a release engineer": {**base, "n_pm": 3, "n_rel": 2},
        "move one engineer to product (2 PM -> 3 PM, 10 -> 9 eng)": {**base, "n_pm": 3, "n_eng": 9},
        "raise AI-verified share to 0.40": {**base, "eta": 0.40},
    }
    out = {}
    for name, kw in options.items():
        p = Params(**kw)
        L = speed_limit(p)
        sh = review_shares(p, 2.0)
        out[name] = dict(saturable=L.saturable, a_lo=L.a_lo, a_hi=L.a_hi, binding=L.binding, U=L.U,
                         delivered_at_2=sh["rate"], eng_review_share_busy=sh["eng_review_share_of_busy"],
                         eng_utilisation=sh["eng_utilisation"], terms=L.terms)
    return out


if __name__ == "__main__":
    res = {"design_map": design_map(), "worked_example": worked_example()}
    json.dump(res, open(f"{R}/JSEP_extras.json", "w"), indent=1, default=float)
    for k, v in res["worked_example"].items():
        print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items() if a != "terms"})
