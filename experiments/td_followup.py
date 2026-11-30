"""Demand-12 team-design runs (Table 7 settings, same seeds as td_arrival.py):
 (1) why throughput over weeks 19-52 exceeds demand: stock of work at the step (week 13) and
     throughput in a later window of 104-week runs;
 (2) fixed-follow-up-horizon lead times: items committed (or arriving) in weeks 19-36 followed
     for 16 weeks, lead time truncated at 16 weeks, so every item has complete follow-up.
    python -m experiments.td_followup"""
import itertools, json, multiprocessing as mp
import numpy as np, pandas as pd
from chad.sim import Params, run_one, H_WEEK

L = 16 * H_WEEK
def fixed(items, start, t0, t1):
    v = [min((it.t_ready if it.t_ready is not None else np.inf) - getattr(it, start), L)
         for it in items if getattr(it, start) is not None and t0 <= getattr(it, start) < t1 - L]
    return float(np.mean(v)) / H_WEEK if v else np.nan, float(np.mean(np.array(v) >= L - 1e-9)) if v else np.nan

def job(args):
    wk, wip, pol, cap, s = args
    p = Params(accel=("step", 1.0, 2.0, 13), gamma=0.25, delta=0.0, eta=0.15, wip_cap=wip,
               review_cap=cap, demand=12, weeks=wk)
    o, sim = run_one(p, pol, 920000 + s, w0=19, w1=52)
    t13 = 13 * H_WEEK
    stock = sum(1 for it in sim.items if it.arr < t13 and (it.t_ready is None or it.t_ready >= t13))
    r = dict(weeks=wk, wip=wip, policy=pol, cap=cap, seed=s, thr_19_52=o["throughput"], stock_w13=stock,
             lead=o["lead_rmean"], arr=o["lead_arr_rmean"])
    if wk == 104:
        r["thr_53_104"] = sim.summary(53, 104)["throughput"]
        r["backlog_end"] = o["backlog_end"]
    else:
        r["lead_fix16"], r["lead_over16"] = fixed(sim.items, "t_p", 19 * H_WEEK, 52 * H_WEEK)
        r["arr_fix16"], r["arr_over16"] = fixed(sim.items, "arr", 19 * H_WEEK, 52 * H_WEEK)
    return r

if __name__ == "__main__":
    J = list(itertools.product([52, 104], [30, 100000], ["fixed", "flow", "adaptive"], ["full", "restricted"], range(20)))
    with mp.Pool() as pool:
        d = pd.DataFrame(pool.map(job, J, chunksize=8))
    d.to_csv("results/TD_followup.csv", index=False)
    m = d.groupby(["weeks", "cap", "policy", "wip"]).mean(numeric_only=True).round(3)
    print(m.drop(columns="seed").to_string())
