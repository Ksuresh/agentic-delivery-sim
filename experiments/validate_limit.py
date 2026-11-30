"""Validate the closed-form speed limit against the discrete-event simulator (XP 2027 version).

240 random team designs (Latin hypercube over team composition, review coupling, AI-verified
share and variability). Each design is simulated under Kanban pull with swarming (the policy
closest to the pooled assumption of the formula) over a grid of agent speed-ups, with demand
set above the upstream ceiling so the team, not demand, limits delivery.

Reported:
  - simulated throughput / formula ceiling T(a), all design-speed points
  - predicted vs simulated usable speed limit (first grid point reaching 95% of the plateau)
  - agreement on the binding stage (upstream vs review)

Usage: python -m experiments.validate_limit [n_designs] [reps]
"""
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

from chad.sim import Params, run_one
from chad.speedlimit import ceiling, inputs, speed_limit

A_GRID = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
SEED0 = 930_000


def designs(n, seed=SEED0):
    rng = np.random.default_rng(seed)
    d = 7
    u = (np.argsort(rng.random((d, n)), axis=1).T + rng.random((n, d))) / n   # Latin hypercube
    rows = []
    for i in range(n):
        x = u[i]
        rows.append(dict(
            design=i,
            n_pm=int(1 + np.floor(x[0] * 4)),            # 1-4
            n_eng=int(3 + np.floor(x[1] * 14)),          # 3-16
            n_qa=int(1 + np.floor(x[2] * 3)),            # 1-3
            n_rel=int(1 + np.floor(x[3] * 2)),           # 1-2
            gamma=round(0.6 * x[4], 3),                  # 0-0.6
            eta=round(0.4 * x[5], 3),                    # 0-0.4
            cv=round(0.25 + 0.75 * x[6], 3),             # 0.25-1.0
        ))
    return rows


def params(d, a):
    base = dict(n_pm=d["n_pm"], n_eng=d["n_eng"], n_qa=d["n_qa"], n_rel=d["n_rel"], gamma=d["gamma"],
                eta=d["eta"], cv=d["cv"], delta=0.0, accel=("const", a))
    p0 = Params(**base)
    U = speed_limit(p0).U
    hc = d["n_pm"] + d["n_eng"] + d["n_qa"] + d["n_rel"]
    return Params(**{**base, "demand": 1.3 * U, "wip_cap": 3 * hc})


def _job(args):
    d, a, s = args
    p = params(d, a)
    out, _ = run_one(p, "flow", SEED0 + 1000 * d["design"] + s)
    return {"design": d["design"], "a": a, "seed": s, "thr": out["throughput"],
            "pred": ceiling(inputs(p), a)}


def boot_ci(x, f=np.mean, n=2000, seed=7):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    st = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return float(np.quantile(st, 0.025)), float(np.quantile(st, 0.975))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 240
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    D = designs(n)
    J = [(d, a, s) for d in D for a in A_GRID for s in range(reps)]
    with mp.Pool(2) as pool:
        rows = pool.map(_job, J, chunksize=8)
    runs = pd.DataFrame(rows)
    runs.to_csv("results/VAL_runs.csv", index=False)
    df = runs.groupby(["design", "a"]).agg(thr=("thr", "mean"), thr_sd=("thr", "std"),
                                           pred=("pred", "mean")).reset_index()
    df["ratio"] = df.thr / df.pred
    df["ape"] = (df.ratio - 1).abs()            # absolute percentage error |sim / formula - 1|
    df["rep_cv"] = df.thr_sd / df.thr           # between-replication coefficient of variation
    lim = []
    for d in D:
        L = speed_limit(params(d, 1.0))
        sub = df[df.design == d["design"]].sort_values("a")
        plateau = sub.thr.max()
        a_sim = float(sub[sub.thr >= 0.95 * plateau].a.min())
        x = inputs(params(d, 1.0))
        pred_curve = [ceiling(x, a) for a in sub.a]
        pplateau = max(pred_curve)
        a_pred_grid = float(sub.a.values[[c >= 0.95 * pplateau for c in pred_curve].index(True)])
        lim.append(dict(design=d["design"], saturable=L.saturable, a_lo=L.a_lo, a_hi=L.a_hi,
                        binding=L.binding, ceiling=L.ceiling, a_best=L.a_best,
                        a_pred_grid=a_pred_grid, a_sim_grid=a_sim, sim_plateau=plateau))
    lim = pd.DataFrame(lim).merge(pd.DataFrame(D), on="design")
    df = df.merge(lim[["design", "binding", "saturable"]], on="design")
    df.to_csv("results/VAL_points.csv", index=False)
    lim.to_csv("results/VAL_designs.csv", index=False)
    # design-level clustering: bootstrap over designs, not points
    per_design = df.groupby("design").ape.mean()
    within = []
    for _, row in lim.iterrows():
        within.append(abs(A_GRID.index(row.a_pred_grid) - A_GRID.index(row.a_sim_grid)) <= 1)
    out = {
        "n_points": int(len(df)), "n_runs": int(len(runs)),
        "ratio_mean": float(df.ratio.mean()), "ratio_median": float(df.ratio.median()),
        "ratio_p5": float(df.ratio.quantile(.05)), "ratio_p95": float(df.ratio.quantile(.95)),
        "ratio_min": float(df.ratio.min()), "ratio_max": float(df.ratio.max()),
        "within5": float((df.ape <= .05).mean()), "within10": float((df.ape <= .10).mean()),
        "mape": float(df.ape.mean()), "mape_ci_designs": boot_ci(per_design.values),
        "mape_by_binding": {b: float(g.ape.mean()) for b, g in df.groupby("binding")},
        "sat_same": float((lim.a_pred_grid == lim.a_sim_grid).mean()), "sat_within1": float(np.mean(within)),
        "rep_cv_median": float(df.rep_cv.median()), "rep_cv_p90": float(df.rep_cv.quantile(.9)),
        "binding_counts": lim.binding.value_counts().to_dict(),
        "n_saturable": int(lim.saturable.sum()),
        "a_lo_median": float(lim.a_lo.median()), "a_lo_le2_share": float((lim.a_lo <= 2).sum() / lim.saturable.sum()),
    }
    import json
    json.dump(out, open("results/VAL_summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
