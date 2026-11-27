"""Internal reproducibility audit (separately implemented; not third-party replication). Writes results/AUDIT.md.

    python -m experiments.audit

Checks
 A1  Fluid model recomputed from scratch here (no import of chad.sim formulas) and compared with fluid.csv.
 A2  Pooled ceiling solved by an LP solver and compared with the closed form in fluid.csv.
 A3  Determinism: a stratified random sample of runs from every experiment is re-executed and compared
     field by field with the stored CSV rows.
 A4  Statistics: paired t-intervals for the primary contrast re-derived with a percentile bootstrap and an
     exact Wilcoxon signed-rank test; Holm adjustment re-implemented independently.
 A5  Run counts, seed ranges and SHA-256 checksums of every CSV; software versions.
"""
import hashlib
import json
import math
import os
import platform
import random
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import scipy
from scipy import stats
from scipy.optimize import linprog

import experiments.run_all as RA
from chad.sim import Params

R = os.path.join(os.path.dirname(__file__), "..", "results")
lines = ["# Reproducibility audit", ""]
ok_all = True


def log(s=""):
    lines.append(s)


def verdict(name, ok, detail):
    global ok_all
    ok_all &= ok
    log(f"- **{name}: {'PASS' if ok else 'FAIL'}** — {detail}")


# ------------------------------------------------------------------ A1 independent fluid model
def indep_work(a, g, form="linear", s_I0=32.0, s_Q0=80 / 13, r0=.15, dl=.05, rmax=.5, kI=.3, kQ=.5, dep=.15,
               pI=.3, pQ=.5, eta=0.0):
    rho = min(rmax, r0 + dl * (a - 1))
    v = rho / (1 - rho)
    x = a - 1
    gm = {"linear": 1 + g * x, "convex": 1 + g * x * abs(x) / 1.5,
          "saturating": 1 + g * 1.5 * (1 - math.exp(-x / 1.5))}[form]
    gm = max(0.1, (1 - eta) * gm)
    return (s_I0 / a) * (1 + v * kI) * (1 + dep * pI), s_Q0 * gm * (1 + v * kQ) * (1 + dep * pQ)


fl = pd.read_csv(f"{R}/fluid.csv")
eff = 40 * 0.95
errs = []
for _, r in fl[fl.kind == "dedicated"].iterrows():
    WI, WQ = indep_work(r.a, r.gamma)
    c = min(2 * eff / (80 / 15), (8 - r.n_q) * eff / WI, (2 + r.n_q) * eff / WQ, 1 * eff / (40 / 18),
            2 * eff / (WQ * 0.3))
    errs.append(abs(c - r.ceiling))
verdict("A1 fluid (dedicated roles)", max(errs) < 1e-9, f"{len(errs)} rows, max abs diff {max(errs):.2e}")

# ------------------------------------------------------------------ A2 LP check of eq. (5)
errs = []
for _, r in fl[fl.kind == "pooled"].iterrows():
    WI, WQ = indep_work(r.a, r.gamma, r.form)
    HE, HQA = 8 * eff, 2 * eff
    A = [[WI, -1, 0, 0], [WQ, 0, -1, -1], [0.3 * WQ, 0, 0, -1], [0, 1, 1, 0], [0, 0, 0, 1]]
    lp = linprog([-1, 0, 0, 0], A_ub=A, b_ub=[0, 0, 0, HE, HQA], bounds=[(0, None)] * 4)
    v = min(-lp.fun, 6 * eff / (80 / 15), 3 * eff / (40 / 18))
    errs.append(abs(v - r.ceiling))
verdict("A2 pooled ceiling vs LP solver", max(errs) < 1e-6, f"{len(errs)} rows, max abs diff {max(errs):.2e}")

# ------------------------------------------------------------------ A3 determinism (re-execute sample)
rng = random.Random(20261126)
job_sets = {"E1": RA.e1(10), "E2": RA.e2(8), "E3": RA.e3(30), "E4": RA.e4(30), "E5": RA.e5(20),
            "E6": RA.e6(30), "E7": RA.e7(30)}
J8, _ = RA.e8(5)
job_sets["E8"] = J8
Jp, _ = RA.pom()
job_sets["POM"] = Jp
Ja, _ = RA.pom_ablation()
job_sets["POMA"] = Ja
job_sets["E1D"] = RA.e1_decomp()
checked, mism = 0, []
for name, jobs in job_sets.items():
    df = pd.read_csv(f"{R}/{name}.csv")
    if len(df) != len(jobs):
        mism.append(f"{name}: {len(df)} rows vs {len(jobs)} jobs")
        continue
    for idx in rng.sample(range(len(jobs)), 12):
        j = jobs[idx]
        out = RA._job((j[0], j[1], j[2], j[3], dict(j[4]), j[5]))
        row = df.iloc[idx]
        for k, v in out.items():
            if isinstance(v, (int, float, np.floating)) and k in row.index and not (isinstance(v, float) and math.isnan(v)):
                if not np.isclose(float(row[k]), float(v), rtol=1e-9, atol=1e-9):
                    mism.append(f"{name}[{idx}].{k}: csv {row[k]} vs rerun {v}")
        checked += 1
verdict("A3 determinism", not mism, f"{checked} runs re-executed across {len(job_sets)} experiments; "
        f"{len(mism)} mismatches" + (": " + "; ".join(mism[:5]) if mism else ""))

# ------------------------------------------------------------------ A4 statistics re-derived
e3 = pd.read_csv(f"{R}/E3.csv")
tab = pd.read_csv(f"{R}/table_E3_paired.csv")
prim = tab[tab.metric == "lead_rmean"].reset_index(drop=True)
brng = np.random.default_rng(7)
rows, agree = [], 0
for _, r in prim.iterrows():
    d = e3[(e3.wip == r.wip) & (e3.gamma == r.gamma) & (e3.scenario == r.scenario)]
    x = d[d.policy == "adaptive"].sort_values("seed").lead_rmean.values
    y = d[d.policy == "flow"].sort_values("seed").lead_rmean.values
    diff = x - y
    boot = np.array([brng.choice(diff, len(diff)).mean() for _ in range(4000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    w = stats.wilcoxon(x, y).pvalue if np.any(diff != 0) else 1.0
    tlo, thi = r["diff"] - r.ci95, r["diff"] + r.ci95
    same_sign = (lo > 0 and tlo > 0) or (hi < 0 and thi < 0) or (lo <= 0 <= hi and tlo <= 0 <= thi)
    agree += same_sign
    rows.append((r.wip, r.gamma, r.scenario, r["diff"], tlo, thi, lo, hi, r.p, w))
pv = np.array([x[8] for x in rows])
order = np.argsort(pv)
m = len(pv)
holm = np.empty(m)
cur = 0
for i, j in enumerate(order):
    cur = max(cur, min(1, (m - i) * pv[j]))
    holm[j] = cur
holm_ok = np.allclose(holm, prim.p_holm.values)
verdict("A4 primary contrast statistics", agree == len(rows) and holm_ok,
        f"t-interval and bootstrap interval agree on sign/significance in {agree}/{len(rows)} cells; "
        f"Holm adjustment reproduced: {holm_ok}")
log("")
log("| WIP | γ | scenario | diff (wk) | t 95% CI | bootstrap 95% CI | t-test p | Wilcoxon p |")
log("|---|---|---|---|---|---|---|---|")
for r in rows:
    log(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:+.3f} | [{r[4]:+.3f}, {r[5]:+.3f}] | [{r[6]:+.3f}, {r[7]:+.3f}] | "
        f"{r[8]:.2g} | {r[9]:.2g} |")
log("")

# ------------------------------------------------------------------ A5 inventory
log("## Inventory")
log("")
log("| File | Rows | SHA-256 (first 16) |")
log("|---|---|---|")
total = 0
for f in sorted(os.listdir(R)):
    if f.endswith(".csv"):
        p = f"{R}/{f}"
        n = sum(1 for _ in open(p)) - 1
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
        if f in ("E1.csv", "E2.csv", "E3.csv", "E4.csv", "E5.csv", "E6.csv", "E7.csv", "E8.csv", "POM.csv",
                 "POMA.csv", "E1D.csv"):
            total += n
        log(f"| {f} | {n} | `{h}` |")
log("")
log(f"Simulation runs in experiment CSVs: **{total}** (plus 120 ramp-trace and 150 detector-scenario runs).")
log(f"Seed bases: {json.dumps(RA.SEEDS)}")
log(f"Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}")
lines.insert(2, f"**Overall: {'ALL CHECKS PASS' if ok_all else 'FAILURES PRESENT'}**")
lines.insert(3, "")
open(f"{R}/AUDIT.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
