"""Team-design levers under the evidence-calibrated baseline (EASE 2027 version).

Calibrated baseline (see results/CAL_summary.csv and the evidence table in the paper):
  acceleration steps 1 -> 2 at week 13; review coupling gamma = 0.25 (band 0.10-0.40);
  review rounds do not grow (delta = 0); AI-verified share eta = 0.15.

Levers compared after the step (weeks 19-52):
  operating model   fixed (as-is), flow (Kanban pull + swarming), adaptive (CHAD),
                    adaptive_swarm, pods, xpods, scrum_cr
  WIP limit         CONWIP-30 vs none
  review rights     full vs restricted
  review automation eta = 0.15 (calibrated) vs 0.40 ("route review to automation")

Usage: python -m experiments.team_design [reps]
"""
import itertools
import multiprocessing as mp
import sys

import pandas as pd

from chad.sim import Params, run_one

NOWIP = 100000
POLICIES = ["fixed", "flow", "adaptive", "adaptive_swarm", "pods", "xpods", "scrum_cr"]
GAMMA = [0.10, 0.25, 0.40]
ETA = [0.15, 0.40]
WIP = [30, NOWIP]
CAP = ["full", "restricted"]
SEED0 = 920_000
W0, W1 = 19, 52


def _job(args):
    tag, kw, pol, seed = args
    p = Params(**kw)
    out, _ = run_one(p, pol, seed, w0=W0, w1=W1)
    keep = ["throughput", "lead_rmean", "lead_rmst16", "lead_arr_rmean", "frac_done", "wait_I", "wait_Q", "impl_rate",
            "review_hours_per_change", "reviewer_fraction", "cost_per_change"]
    return {**tag, "policy": pol, "seed": seed, **{k: float(out[k]) for k in keep}}


def jobs(reps):
    J = []
    for g, e, wip, cap, pol, s in itertools.product(GAMMA, ETA, WIP, CAP, POLICIES, range(reps)):
        kw = dict(accel=("step", 1.0, 2.0, 13), gamma=g, delta=0.0, eta=e, wip_cap=wip, review_cap=cap)
        tag = {"gamma": g, "eta": e, "wip": "CONWIP-30" if wip == 30 else "none", "review_cap": cap}
        J.append((tag, kw, pol, SEED0 + s))
    return J


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    with mp.Pool(2) as pool:
        rows = pool.map(_job, jobs(reps), chunksize=20)
    df = pd.DataFrame(rows)
    df.to_csv("results/TD_runs.csv", index=False)
    g = df.groupby(["gamma", "eta", "wip", "review_cap", "policy"])[
        ["throughput", "lead_rmean", "lead_arr_rmean", "wait_Q", "cost_per_change"]].mean().reset_index()
    g.to_csv("results/TD_summary.csv", index=False)
    base = g[(g.gamma == 0.25) & (g.eta == 0.15)]
    print(base.pivot_table(index="policy", columns=["review_cap", "wip"],
                           values=["throughput", "lead_rmean"]).round(2).to_string())


if __name__ == "__main__":
    main()
