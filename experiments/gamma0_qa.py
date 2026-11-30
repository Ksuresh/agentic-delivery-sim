"""Corollary 1(ii) check: gamma = 0 with QA-only review capped below the pooled asymptote.
The optimum T_QA is attained at a finite speed-up a_0 and held beyond it."""
import json, multiprocessing as mp
import numpy as np
from chad.sim import Params, run_one
from chad.speedlimit import inputs, speed_limit, ceiling

BASE = dict(n_pm=4, n_eng=8, n_qa=1, n_rel=2, gamma=0.0, eta=0.15, delta=0.0, high_risk=0.5)
GRID = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]

def job(args):
    a, s = args
    p0 = Params(**BASE); U = speed_limit(p0).U
    p = Params(**{**BASE, "demand": 1.3 * U, "wip_cap": 45, "accel": ("const", a)})
    out, _ = run_one(p, "flow", 771_000 + s)
    return a, out["throughput"]

if __name__ == "__main__":
    p = Params(**BASE); x = inputs(p); L = speed_limit(p)
    H = x["H_E"] + x["H_QA"]; T_QA = x["H_QA"] / (x["h"] * x["c_QH"])
    a0 = max(1.0, T_QA * x["c_I"] / x["H_E"], x["c_I"] / (H / T_QA - x["c_Q"]))
    with mp.Pool() as pool:
        r = pool.map(job, [(a, s) for a in GRID for s in range(5)])
    sim = {a: float(np.mean([t for b, t in r if b == a])) for a in GRID}
    out = dict(U=L.U, pooled_asymptote=H / x["c_Q"], T_QA=T_QA, a0=a0, saturable=L.saturable,
               best_a=L.a_best, best_T=L.ceiling,
               formula={a: ceiling(x, a) for a in GRID}, sim=sim)
    json.dump(out, open("results/GAMMA0_summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
