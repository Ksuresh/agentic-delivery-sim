"""Sensitivity of the speed limit and the team-design levers to the review-coupling form (XP 2027).

Forms (as in the simulator): linear g = 1 + gamma x; convex g = 1 + gamma x|x| / 1.5 (equal to linear
at a = 2.5); saturating g = 1 + 1.5 gamma (1 - exp(-x / 1.5)) (same slope at a = 1), x = a - 1.
These are conceptual forms, not measured relationships.

Parts:
  A. saturation interval for the illustrative team, three forms x gamma band (numeric)
  B. across the 240 designs: saturable share and onset a_lo by form (numeric)
  C. simulation agreement of the numeric ceiling for convex and saturating coupling
     (240 designs x 10 speed-ups x 2 replications per form)
  D. team-design levers (WIP, review rights, CHAD vs Kanban) at gamma 0.25 under each form

Usage: python -m experiments.coupling_sensitivity
"""
import itertools
import json
import multiprocessing as mp
from dataclasses import replace

import numpy as np
import pandas as pd

from chad.sim import Params, run_one
from chad.speedlimit import ceiling_general, speed_limit_numeric
from experiments.validate_limit import A_GRID, SEED0, designs, params

FORMS = ["linear", "convex", "saturating"]
NOWIP = 100000


def _sim(args):
    d, form, a, s = args
    p = replace(params(d, a), gamma_form=form)
    out, _ = run_one(p, "flow", SEED0 + 1000 * d["design"] + s)
    return {"design": d["design"], "form": form, "a": a, "seed": s, "thr": out["throughput"],
            "pred": ceiling_general(p, a)["T"]}


def _td(args):
    form, wip, cap, pol, s = args
    p = Params(accel=("step", 1.0, 2.0, 13), gamma=0.25, gamma_form=form, delta=0.0, eta=0.15,
               wip_cap=wip, review_cap=cap)
    out, _ = run_one(p, pol, 920_000 + s, w0=19, w1=52)
    return {"form": form, "wip": "CONWIP-30" if wip == 30 else "none", "review_cap": cap, "policy": pol,
            "seed": s, "throughput": out["throughput"], "lead_rmean": out["lead_rmean"],
            "lead_arr_rmean": out["lead_arr_rmean"]}


def main():
    res = {}
    # A
    res["A"] = {f: {str(g): speed_limit_numeric(Params(gamma=g, gamma_form=f, eta=0.15, delta=0.0))
                    for g in [0.10, 0.25, 0.40]} for f in FORMS}
    # B
    D = designs(240)
    rows = []
    for d in D:
        for f in FORMS:
            n = speed_limit_numeric(replace(params(d, 1.0), gamma_form=f), a_max=20.0, step=0.01)
            rows.append({"design": d["design"], "form": f, **n})
    B = pd.DataFrame(rows)
    B.to_csv("results/COUP_designs.csv", index=False)
    res["B"] = {f: {"saturable": int(g.saturable.sum()),
                    "a_lo_median": float(g.a_lo.median()),
                    "a_lo_le2_share": float((g.a_lo <= 2).sum() / max(1, g.saturable.sum()))}
                for f, g in B.groupby("form")}
    lin = B[B.form == "linear"].set_index("design")
    for f in ["convex", "saturating"]:
        o = B[B.form == f].set_index("design")
        both = lin.saturable & o.saturable
        res["B"][f]["a_lo_abs_diff_vs_linear_median"] = float((o.a_lo[both] - lin.a_lo[both]).abs().median())
        res["B"][f]["a_lo_abs_diff_vs_linear_p90"] = float((o.a_lo[both] - lin.a_lo[both]).abs().quantile(.9))
    # C
    J = [(d, f, a, s) for d in D for f in ["convex", "saturating"] for a in A_GRID for s in range(2)]
    with mp.Pool(2) as pool:
        C = pd.DataFrame(pool.map(_sim, J, chunksize=8))
    C.to_csv("results/COUP_val_runs.csv", index=False)
    C = C.groupby(["design", "form", "a"])[["thr", "pred"]].mean().reset_index()
    C["ape"] = (C.thr / C.pred - 1).abs()
    res["C"] = {f: {"points": int(len(g)), "mape": float(g.ape.mean()), "within10": float((g.ape <= .1).mean()),
                    "ratio_min": float((g.thr / g.pred).min()), "ratio_max": float((g.thr / g.pred).max())}
                for f, g in C.groupby("form")}
    # D
    J = list(itertools.product(FORMS, [30, NOWIP], ["full", "restricted"], ["fixed", "flow", "adaptive"], range(20)))
    with mp.Pool(2) as pool:
        T = pd.DataFrame(pool.map(_td, J, chunksize=10))
    T.to_csv("results/COUP_td_runs.csv", index=False)
    m = T.groupby(["form", "wip", "review_cap", "policy"])[["throughput", "lead_rmean", "lead_arr_rmean"]].mean()
    Dres = {}
    for f in FORMS:
        x = m.loc[f]
        Dres[f] = {
            "wip_lead_ratio_asis_full": float(x.loc[("none", "full", "fixed")].lead_rmean / x.loc[("CONWIP-30", "full", "fixed")].lead_rmean),
            "wip_arrlead_ratio_asis_full": float(x.loc[("none", "full", "fixed")].lead_arr_rmean / x.loc[("CONWIP-30", "full", "fixed")].lead_arr_rmean),
            "chad_vs_kanban_full_thr_pct": float((x.loc[("CONWIP-30", "full", "adaptive")].throughput / x.loc[("CONWIP-30", "full", "flow")].throughput - 1) * 100),
            "chad_vs_kanban_restr_thr_pct": float((x.loc[("CONWIP-30", "restricted", "adaptive")].throughput / x.loc[("CONWIP-30", "restricted", "flow")].throughput - 1) * 100),
            "chad_vs_kanban_restr_lead_pct": float((x.loc[("CONWIP-30", "restricted", "adaptive")].lead_rmean / x.loc[("CONWIP-30", "restricted", "flow")].lead_rmean - 1) * 100),
        }
    res["D"] = Dres
    json.dump(res, open("results/COUP_summary.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
