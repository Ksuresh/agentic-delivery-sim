"""JSEP statistics: TOST with 90% CIs; paired 95% CIs for the WIP and AI-review comparisons at
demand 12 (and WIP under overload); fixed-follow-up-horizon WIP effects; experiment inventory.
    python -m experiments.jsep_stats"""
import json, numpy as np, pandas as pd
from scipy import stats

def pdiff(a, b, col, conf=0.95):
    m = a.merge(b, on="seed", suffixes=("_a", "_b"))
    x = (m[col + "_a"] / m[col + "_b"] - 1) * 100
    se = x.std(ddof=1) / np.sqrt(len(x)); t = stats.t.ppf(0.5 + conf / 2, len(x) - 1)
    return [round(float(x.mean()), 2), round(float(x.mean() - t * se), 2), round(float(x.mean() + t * se), 2)]

out = {}
# 1. TOST (overload runs, full rights, WIP 30, CHAD vs Kanban)
d = pd.read_csv("results/TD_runs.csv")
sel = lambda g, w, c, p: d[(d.gamma == g) & (d.eta == .15) & (d.wip == w) & (d.review_cap == c) & (d.policy == p)]
out["tost"] = {}
for g in [0.10, 0.25, 0.40]:
    a, b = sel(g, "CONWIP-30", "full", "adaptive"), sel(g, "CONWIP-30", "full", "flow")
    m = a.merge(b, on="seed"); x = (m.throughput_x / m.throughput_y - 1) * 100; se = x.std(ddof=1) / np.sqrt(len(x))
    p = max(1 - stats.t.cdf((x.mean() + 2) / se, len(x) - 1), stats.t.cdf((x.mean() - 2) / se, len(x) - 1))
    out["tost"][str(g)] = dict(mean=pdiff(a, b, "throughput", 0.90)[0], ci90=pdiff(a, b, "throughput", 0.90)[1:], p=float(p))
# 2. WIP limit at demand 12 (and 16), paired 95% CIs
A = pd.read_csv("results/TD_arrival.csv")
F = pd.read_csv("results/TD_followup.csv"); F = F[F.weeks == 52]
out["wip"] = {}
for dem in [12, 16]:
    for cap in ["full", "restricted"]:
        for pol in ["fixed", "flow", "adaptive"]:
            s = lambda w: A[(A.demand == dem) & (A.cap == cap) & (A.policy == pol) & (A.wip == w)]
            r = dict(thr=pdiff(s(30), s(100000), "thr"), commit=pdiff(s(30), s(100000), "lead"),
                     arrival=pdiff(s(30), s(100000), "arr"), wip=pdiff(s(30), s(100000), "wip_avg"))
            if dem == 12:
                f = lambda w: F[(F.cap == cap) & (F.policy == pol) & (F.wip == w)]
                r.update(commit_fix16=pdiff(f(30), f(100000), "lead_fix16"), arrival_fix16=pdiff(f(30), f(100000), "arr_fix16"))
            out["wip"][f"d{dem}_{cap}_{pol}"] = r
# 3. AI review: eta 0.40 vs 0.15 at demand 12
E = pd.read_csv("results/TD_eta_arrival.csv")
out["eta"] = {}
for cap in ["full", "restricted"]:
    for pol in ["fixed", "flow", "adaptive"]:
        for w in sorted(E.wip.unique()):
            s = lambda e: E[(E.demand == 12) & (E.cap == cap) & (E.policy == pol) & (E.wip == w) & (E.eta == e)]
            out["eta"][f"{cap}_{pol}_{w}"] = dict(arrival=pdiff(s(0.40), s(0.15), "arr"), thr=pdiff(s(0.40), s(0.15), "thr"))
# 4. inventory
inv = {}
for f in ["CAL_runs", "VAL_runs", "COUP_val_runs", "COUP_td_runs", "TD_runs", "TD_arrival", "TD_eta_arrival",
          "TD_followup", "CONVEX_outliers_runs"]:
    inv[f] = int(len(pd.read_csv(f"results/{f}.csv")))
inv["HOR_points_x3"] = 3 * int(len(pd.read_csv("results/HOR_points.csv")))
out["inventory"] = inv
json.dump(out, open("results/JSEP_stats.json", "w"), indent=1)
print(json.dumps(out["tost"], indent=0)); print(json.dumps(out["inventory"], indent=0))
for k, v in out["wip"].items(): print(k, v)
for k, v in out["eta"].items(): print(k, v)
