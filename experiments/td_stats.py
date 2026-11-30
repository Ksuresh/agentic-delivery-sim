"""Statistics for the team-design comparison (XP 2027): paired by seed (common random numbers).

Throughput equivalence: two one-sided t-tests (TOST) on the paired percentage difference with a
+/-2% margin. Differences: mean paired difference with 95% t-interval. Lead time: restricted mean
from commitment to release-ready, with unfinished items censored at the horizon (lead_rmean); the
16-week restricted mean (lead_rmst16) is the robustness check.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

d = pd.read_csv("results/TD_runs.csv")


def paired(a, b, col, pct=True):
    m = a.merge(b, on="seed", suffixes=("_a", "_b"))
    x = (m[col + "_a"] / m[col + "_b"] - 1) * 100 if pct else m[col + "_a"] - m[col + "_b"]
    n = len(x)
    se = x.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    return float(x.mean()), (float(x.mean() - t * se), float(x.mean() + t * se)), x


def tost(x, margin=2.0):
    n = len(x)
    se = x.std(ddof=1) / np.sqrt(n)
    p1 = 1 - stats.t.cdf((x.mean() + margin) / se, n - 1)
    p2 = stats.t.cdf((x.mean() - margin) / se, n - 1)
    return float(max(p1, p2))


def sel(g, e, wip, cap, pol):
    return d[(d.gamma == g) & (d.eta == e) & (d.wip == wip) & (d.review_cap == cap) & (d.policy == pol)]


out = {}
for g in [0.10, 0.25, 0.40]:
    r = {}
    m, ci, x = paired(sel(g, .15, "CONWIP-30", "full", "adaptive"), sel(g, .15, "CONWIP-30", "full", "flow"), "throughput")
    r["full_thr_diff"] = (m, ci, tost(x))
    m, ci, _ = paired(sel(g, .15, "CONWIP-30", "restricted", "adaptive"), sel(g, .15, "CONWIP-30", "restricted", "flow"), "throughput")
    r["restr_thr_diff"] = (m, ci)
    m, ci, _ = paired(sel(g, .15, "CONWIP-30", "restricted", "adaptive"), sel(g, .15, "CONWIP-30", "restricted", "flow"), "lead_rmean")
    r["restr_lead_diff"] = (m, ci)
    a = sel(g, .15, "none", "full", "fixed").set_index("seed")
    b = sel(g, .15, "CONWIP-30", "full", "fixed").set_index("seed")
    ratio = a.lead_rmean / b.lead_rmean
    r["wip_lead_ratio"] = (float(ratio.mean()), [float(ratio.quantile(0.025)), float(ratio.quantile(0.975))])
    r["wip_thr_diff"] = paired(sel(g, .15, "CONWIP-30", "full", "fixed"), sel(g, .15, "none", "full", "fixed"), "throughput")[:2]
    a2 = sel(g, .15, "none", "full", "fixed").set_index("seed").lead_rmst16
    b2 = sel(g, .15, "CONWIP-30", "full", "fixed").set_index("seed").lead_rmst16
    r["wip_lead_ratio_rmst16"] = float((a2 / b2).mean())
    out[str(g)] = r
json.dump(out, open("results/TD_stats.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
