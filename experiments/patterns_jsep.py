"""Pattern check (JSEP Table 4), reproducible. Kanban pull, 20 replications, pre a=1, eta=0 vs
post a=2, gamma=0.25, eta=0.15. Also decomposes review load per reviewer into
volume x effort-per-change / reviewer pool, for the baseline team (discovery-bound) and for a
variant with discovery and release capacity raised (4 PM, 2 release) so that volume is not capped."""
import json, multiprocessing as mp
import numpy as np
from chad.sim import Params, run_one

TEAMS = {"baseline": dict(n_pm=2, n_rel=1), "uncapped": dict(n_pm=4, n_rel=2),
         "restricted": dict(n_pm=2, n_rel=1, review_cap="restricted")}
REPS = 20

def job(args):
    team, phase, s = args
    kw = dict(TEAMS[team], delta=0.0, demand=32 if team == "uncapped" else 16, wip_cap=45 if team == "uncapped" else 30)
    kw.update(dict(accel=("const", 1.0), gamma=0.0, eta=0.0) if phase == "pre"
              else dict(accel=("const", 2.0), gamma=0.25, eta=0.15))
    p = Params(**kw)
    o, _ = run_one(p, "flow", 940_000 + s)
    reviewers = o["reviewer_fraction"] * p.n_eng + p.n_qa
    return dict(team=team, phase=phase, seed=s,
                prs_per_eng=o["impl_rate"] / p.n_eng, merged_share=o["impl_new_rate"] / o["impl_rate"],
                delivered=o["throughput"], effort=o["review_hours_per_change"] / (1.0 if phase == "pre" else 1.0),
                reviewers=reviewers, review_time=o["wait_Q"] + o["merge_time"],
                load=o["review_hours_per_change"] * o["throughput"] / reviewers)

if __name__ == "__main__":
    J = [(t, ph, s) for t in TEAMS for ph in ("pre", "post") for s in range(REPS)]
    with mp.Pool() as pool:
        R = pool.map(job, J)
    out = {}
    for t in TEAMS:
        pre = {k: np.mean([r[k] for r in R if r["team"] == t and r["phase"] == "pre"]) for k in R[0] if k not in ("team", "phase", "seed")}
        post = {k: np.mean([r[k] for r in R if r["team"] == t and r["phase"] == "post"]) for k in pre}
        ratio = {k: post[k] / pre[k] for k in pre}
        # paired (common seeds) 95% CI for the load ratio
        lr = [ [r for r in R if r["team"]==t and r["phase"]=="post" and r["seed"]==s][0]["load"] /
               [r for r in R if r["team"]==t and r["phase"]=="pre" and r["seed"]==s][0]["load"] for s in range(REPS)]
        out[t] = dict(pre=pre, post=post, ratio=ratio,
                      load_ratio_ci=[float(np.mean(lr) - 2.093 * np.std(lr, ddof=1) / np.sqrt(REPS)),
                                     float(np.mean(lr) + 2.093 * np.std(lr, ddof=1) / np.sqrt(REPS))],
                      check_decomp=ratio["delivered"] * ratio["effort"] / ratio["reviewers"])
    json.dump(out, open("results/PAT_summary.json", "w"), indent=1, default=float)
    for t in out:
        print(t, {k: round(v, 3) for k, v in out[t]["ratio"].items()}, out[t]["load_ratio_ci"], round(out[t]["check_decomp"],3))
        print("   pre", {k: round(v, 3) for k, v in out[t]["pre"].items()})
        print("   post", {k: round(v, 3) for k, v in out[t]["post"].items()})
