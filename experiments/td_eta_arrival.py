"""AI-verified share 0.15 vs 0.40: throughput, commitment and arrival lead time (XP 2027)."""
import itertools, multiprocessing as mp
import pandas as pd
from chad.sim import Params, run_one


def job(args):
    dem, eta, wip, pol, cap, s = args
    p = Params(accel=("step", 1.0, 2.0, 13), gamma=0.25, delta=0.0, eta=eta, wip_cap=wip, review_cap=cap, demand=dem)
    o, _ = run_one(p, pol, 920000 + s, w0=19, w1=52)
    return dict(demand=dem, eta=eta, wip=wip, policy=pol, cap=cap, seed=s, thr=o["throughput"],
                lead=o["lead_rmean"], arr=o["lead_arr_rmean"])


if __name__ == "__main__":
    J = list(itertools.product([12, 16], [0.15, 0.40], [30, 100000], ["fixed", "flow", "adaptive"],
                               ["full", "restricted"], range(20)))
    with mp.Pool(2) as pool:
        d = pd.DataFrame(pool.map(job, J, chunksize=10))
    d.to_csv("results/TD_eta_arrival.csv", index=False)
    m = d.groupby(["demand", "wip", "cap", "policy", "eta"])[["thr", "lead", "arr"]].mean().unstack("eta")
    for c in ["thr", "lead", "arr"]:
        m[(c, "chg%")] = (m[(c, 0.40)] / m[(c, 0.15)] - 1) * 100
    print(m.round(2).to_string())
