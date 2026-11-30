"""Sustained discovery rate after the step to a = 2 under overload (demand 16, no WIP limit), 104 weeks.
Shows that release throughput above the discovery ceiling over weeks 19-52 drains pre-adoption stock.
    python -m experiments.discovery_rate"""
import json

from chad.sim import H_WEEK, Params, run_one

rows = []
for pol in ["fixed", "flow", "adaptive"]:
    for s in range(5):
        p = Params(accel=("step", 1.0, 2.0, 13), gamma=0.25, delta=0.0, eta=0.15, wip_cap=100000, weeks=104)
        out, sim = run_one(p, pol, 920_000 + s, w0=19, w1=104)
        disc = sum(1 for t in sim.tele if t[1] == "P" and t[0] >= 19 * H_WEEK) / (104 - 19)
        rows.append(dict(policy=pol, seed=s, release_19_104=out["throughput"], discovery_19_104=disc,
                         release_19_52=sim.summary(19, 52)["throughput"]))
res = {pol: {k: sum(r[k] for r in rows if r["policy"] == pol) / 5 for k in
             ["release_19_104", "discovery_19_104", "release_19_52"]} for pol in ["fixed", "flow", "adaptive"]}
json.dump(res, open("results/DISC_summary.json", "w"), indent=1)
print(json.dumps(res, indent=1))
