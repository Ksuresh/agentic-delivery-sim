"""Run every experiment in the paper (v1.1) and write CSVs to results/.

    python -m experiments.run_all [--reps 30] [--jobs 2] [--only E3,E7]

All seeds are fixed (see SEEDS); re-running reproduces the CSVs exactly.
"""
from __future__ import annotations

import argparse
import itertools
import os
import time
import warnings
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from chad.sim import H_WEEK, Params, Sim, fluid_capacities, fluid_pooled, make_team, run_one

warnings.filterwarnings("ignore")
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
BASE = Params()
SCEN = {"stable": ("const", 1.0), "step": ("step", 1.0, 2.5, 13), "ramp": ("ramp", 1.0, 3.0)}
NOWIP = 100000
SEEDS = {"E1": 1000, "E2": 2000, "E3": 3000, "E4": 4000, "E5": 5000, "E6": 6000, "E7": 7000,
         "E8": 8000, "E9": 9000, "POM": 10000, "DET": 11000}


def _job(args):
    tag, pdict, policy, seed, kw, meta = args
    p = replace(BASE, **pdict)
    w = kw.pop("_windows", None)
    if w:   # several measurement windows from one run (pre/post adoption)
        _, s = run_one(p, policy, seed, **kw)
        out = {}
        for name, (w0, w1) in w.items():
            for k, v in s.summary(w0, w1).items():
                out[f"{name}_{k}"] = v
    else:
        out, _ = run_one(p, policy, seed, **kw)
    out.update(meta)
    out.update({"exp": tag, "policy": policy, "seed": seed})
    return out


def run(jobs, n_jobs):
    with Pool(n_jobs) as pool:
        return pd.DataFrame(pool.map(_job, jobs, chunksize=4))


# ------------------------------------------------------------------ E1 validation (dedicated roles)
def e1(reps):
    J = []
    for a, g, n in itertools.product(np.round(np.arange(0.75, 4.01, 0.25), 2), [0.0, 0.25, 0.5], [0, 2]):
        for s in range(reps):
            J.append(("E1", dict(accel=("const", float(a)), gamma=g, demand=20, wip_cap=40), "dedicated",
                      SEEDS["E1"] + s, {"static_n": n}, {"a": a, "gamma": g, "n_q": n}))
    return J


# ------------------------------------------------------------------ E2 acceleration optimum
def e2(reps):
    J = []
    for a, g, form in itertools.product(np.round(np.arange(1.0, 6.01, 0.5), 2), [0.0, 0.25, 0.5, 1.0],
                                        ["linear", "convex", "saturating"]):
        if g == 0.0 and form != "linear":
            continue
        for n in range(0, 7):
            for s in range(reps):
                J.append(("E2", dict(accel=("const", float(a)), gamma=g, gamma_form=form, n_pm=6, n_rel=3,
                                     demand=40, wip_cap=60), "dedicated", SEEDS["E2"] + s, {"static_n": n},
                          {"a": a, "gamma": g, "form": form, "n_q": n}))
    return J


# ------------------------------------------------------------------ E3 operating models
E3_POL = ["scrum", "scrum_cr", "fixed", "flow", "pods", "xpods", "static", "adaptive", "adaptive_swarm"]


def e3(reps):
    J = []
    for sc, g, wip in itertools.product(SCEN, [0.25, 0.5], [30, NOWIP]):
        for pol in E3_POL:
            for s in range(reps):
                J.append(("E3", dict(accel=SCEN[sc], gamma=g, wip_cap=wip), pol, SEEDS["E3"] + s, {},
                          {"scenario": sc, "gamma": g, "wip": "CONWIP-30" if wip == 30 else "none"}))
    return J


# ------------------------------------------------------------------ E4 dependencies and pod structure
def e4(reps):
    J = []
    for d, sync, xpen in itertools.product([0.0, 0.15, 0.30, 0.45], [0.0, 2.0, 6.0], [1.0, 1.25, 1.5, 2.0]):
        for pol in ["flow", "adaptive", "pods", "xpods"]:
            if pol in ("flow", "adaptive") and (sync != 2.0 or xpen != 1.5):
                continue
            if pol == "pods" and xpen != 1.5:
                continue
            for s in range(reps):
                J.append(("E4", dict(accel=SCEN["step"], gamma=0.25, wip_cap=30, dep=d, pod_sync=sync,
                                     xpen=xpen), pol, SEEDS["E4"] + s, {},
                          {"dep": d, "pod_sync": sync, "xpen": xpen}))
    return J


# ------------------------------------------------------------------ E5 CHAD sensitivity
def e5(reps):
    J = []
    for wip in [30, NOWIP]:
        for k, th, win in itertools.product([1, 2, 3, 4], [0.0, 0.05, 0.10], [1, 2, 4]):
            for s in range(reps):
                J.append(("E5a", dict(accel=SCEN["step"], gamma=0.5, wip_cap=wip), "adaptive", SEEDS["E5"] + s,
                          {"k_persist": k, "theta": th, "window": win}, {"k": k, "theta": th, "window": win,
                                                                          "wip": wip}))
        for cv in [0.25, 0.5, 1.0]:
            for pol in ["flow", "adaptive", "fixed"]:
                for s in range(reps):
                    J.append(("E5b", dict(accel=SCEN["step"], gamma=0.5, wip_cap=wip, cv=cv), pol,
                              SEEDS["E5"] + 500 + s, {}, {"cv": cv, "wip": wip}))
    return J


# ------------------------------------------------------------------ E6 Scrum ablation
def e6(reps):
    J = []
    arms = [("scrum", 0.10, "Scrum, sprint-end release, 10%"), ("scrum", 0.05, "Scrum, sprint-end release, 5%"),
            ("scrum_cr", 0.10, "Scrum, continuous release, 10%"), ("scrum_cr", 0.05, "Scrum, continuous release, 5%"),
            ("flow", 0.10, "Kanban, 10%"), ("flow", 0.05, "Kanban, 5%")]
    for g, wip in itertools.product([0.25, 0.5], [30, NOWIP]):
        for pol, ov, name in arms:
            for s in range(reps):
                J.append(("E6", dict(accel=SCEN["step"], gamma=g, wip_cap=wip), pol, SEEDS["E6"] + s,
                          {"overhead": ov}, {"arm": name, "overhead": ov, "gamma": g,
                                             "wip": "CONWIP-30" if wip == 30 else "none"}))
    return J


# ------------------------------------------------------------------ E7 review capability (boundary test)
def e7(reps):
    J = []
    for cap, g, wip in itertools.product(["full", "partial", "restricted"], [0.25, 0.5], [30, NOWIP]):
        for pol in ["fixed", "flow", "static", "adaptive", "adaptive_swarm", "pods", "xpods"]:
            for s in range(reps):
                J.append(("E7", dict(accel=SCEN["step"], gamma=g, wip_cap=wip, review_cap=cap), pol,
                          SEEDS["E7"] + s, {}, {"review_cap": cap, "gamma": g,
                                                "wip": "CONWIP-30" if wip == 30 else "none"}))
    return J


# ------------------------------------------------------------------ E8 global sensitivity (Latin hypercube)
E8_POL = ["fixed", "flow", "adaptive", "scrum_cr", "pods", "xpods"]


def lhs(n, d, rng):
    cut = np.linspace(0, 1, n + 1)
    u = rng.random((n, d)) * (cut[1:] - cut[:-1])[:, None] + cut[:-1][:, None]
    for j in range(d):
        rng.shuffle(u[:, j])
    return u


def e8_configs(n_cfg, seed=SEEDS["E8"]):
    rng = np.random.default_rng(seed)
    U = lhs(n_cfg, 13, rng)
    rows = []
    for i, u in enumerate(U):
        N = int(round(5 + u[0] * 45))
        ratio = 2 + u[1] * 8
        team = make_team(N, ratio)
        a1 = 1.5 + u[2] * 2.5
        g = u[3] * 1.0
        form = ["linear", "convex", "saturating"][min(2, int(u[4] * 3))]
        eta = u[5] * 0.4
        cap = ["full", "partial", "restricted"][min(2, int(u[6] * 3))]
        dep = u[7] * 0.45
        cv = 0.25 + u[8] * 0.75
        load = 0.6 + u[9] * 0.7                       # demand / post-adoption pooled ceiling
        wpp = 0.5 + u[10] * 3.5                       # WIP per person; top decile = no limit
        agent_cost = u[11] * 8.0
        xpen = 1.0 + u[12] * 1.0                      # cross-skill time multiplier in 2-person pods
        p = replace(BASE, **team, gamma=g, gamma_form=form, eta=eta, review_cap=cap, dep=dep, cv=cv,
                    accel=("step", 1.0, a1, 13), agent_cost=agent_cost, xpen=xpen)
        ceil = fluid_pooled(p, a1)[0]
        demand = max(1.0, load * ceil)
        wip = NOWIP if u[10] > 0.9 else max(4, int(round(wpp * N)))
        rows.append(dict(cfg=i, N=N, ratio=ratio, **team, a1=a1, gamma=g, form=form, eta=eta, review_cap=cap,
                         dep=dep, cv=cv, load=load, demand=demand, wip=wip, nowip=int(u[10] > 0.9),
                         agent_cost=agent_cost, xpen=xpen))
    return pd.DataFrame(rows)


def e8(reps, n_cfg=240):
    cfgs = e8_configs(n_cfg)
    J = []
    win = {"pre": (6, 13), "post": (20, 52)}
    for _, c in cfgs.iterrows():
        pd_ = dict(n_pm=int(c.n_pm), n_eng=int(c.n_eng), n_qa=int(c.n_qa), n_rel=int(c.n_rel), gamma=c.gamma,
                   gamma_form=c.form, eta=c.eta, review_cap=c.review_cap, dep=c.dep, cv=c.cv,
                   accel=("step", 1.0, c.a1, 13), agent_cost=c.agent_cost, demand=c.demand, wip_cap=int(c.wip),
                   xpen=c.xpen)
        for pol in E8_POL:
            for s in range(reps):
                J.append(("E8", pd_, pol, SEEDS["E8"] + 100 * int(c.cfg) + s, {"_windows": win},
                          {"cfg": int(c.cfg)}))
    return J, cfgs


# ------------------------------------------------------------------ POM: pattern-oriented validation
def pom_draws(n, seed=SEEDS["POM"]):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        rows.append(dict(draw=i, gamma=rng.uniform(0, 3.0), delta=rng.uniform(0, 0.1), a1=rng.uniform(1.05, 2.0),
                         load=rng.uniform(0.8, 1.3), review_cap=rng.choice(["full", "partial", "restricted"]),
                         policy=rng.choice(["fixed", "flow", "scrum_cr"]), nowip=int(rng.random() < 0.5),
                         eta=rng.uniform(0, 0.3)))
    return pd.DataFrame(rows)


def pom(n_draws=15000, reps=2):
    """Each draw: a team at a = 1 and the same team at a = a1 (common random numbers), steady state."""
    d = pom_draws(n_draws)
    J = []
    for _, r in d.iterrows():
        p1 = replace(BASE, gamma=r.gamma, delta=r.delta, review_cap=r.review_cap, eta=r.eta,
                     accel=("const", r.a1))
        demand = max(1.0, r.load * fluid_pooled(p1, r.a1)[0])
        for a, tag in [(1.0, "pre"), (r.a1, "post")]:
            for s in range(reps):
                J.append(("POM", dict(gamma=r.gamma, delta=r.delta, review_cap=r.review_cap, eta=r.eta,
                                      accel=("const", float(a)), demand=demand,
                                      wip_cap=NOWIP if r.nowip else 30),
                          r.policy, SEEDS["POM"] + 10 * int(r.draw) + s, {}, {"draw": int(r.draw), "phase": tag}))
    return J, d


# ------------------------------------------------------------------ fluid tables and detector
def fluid_tables():
    rows = []
    for a, g in itertools.product(np.round(np.arange(0.75, 6.01, 0.05), 2), [0.0, 0.25, 0.5, 1.0]):
        for n in [0, 2]:
            C = fluid_capacities(replace(BASE, gamma=g), a, n)
            b = min(C, key=C.get)
            rows.append({"kind": "dedicated", "a": a, "gamma": g, "form": "linear", "n_q": n, "ceiling": C[b],
                         "binding": b, **C})
        for form in ["linear", "convex", "saturating"]:
            p2 = replace(BASE, gamma=g, gamma_form=form, n_pm=6, n_rel=3)
            val, terms = fluid_pooled(p2, a)
            rows.append({"kind": "pooled", "a": a, "gamma": g, "form": form, "ceiling": val,
                         "binding": min(terms, key=terms.get), **{f"t_{k}": v for k, v in terms.items()}})
            # system optimum with the baseline discovery and release capacity
            p3 = replace(BASE, gamma=g, gamma_form=form)
            v3, t3 = fluid_pooled(p3, a)
            rows.append({"kind": "pooled_base", "a": a, "gamma": g, "form": form, "ceiling": v3,
                         "binding": min(t3, key=t3.get)})
    return pd.DataFrame(rows)


def migration_trace(reps, n_q=1, k=2):
    rows, det = [], []
    p = replace(BASE, accel=("ramp", 1.0, 3.0), gamma=0.25, demand=20, wip_cap=40)
    avail = {"P": p.n_pm * H_WEEK, "I": (p.n_eng - n_q) * H_WEEK, "Q": (p.n_qa + n_q) * H_WEEK,
             "R": p.n_rel * H_WEEK}
    for s in range(reps):
        sim = Sim(p, "dedicated", SEEDS["DET"] + s, static_n=n_q).run()
        base, run_len, detected, false_alarms = None, 0, None, 0
        for wk in range(2, p.weeks + 1):
            lo, hi = (wk - 2) * H_WEEK, wk * H_WEEK
            rec = [r for r in sim.tele if lo <= r[0] < hi]
            cap, util = {}, {}
            for st in "PIQR":
                busy = sum(r[3] for r in rec if r[1] == st)
                passes = sum(1 for r in rec if r[1] == st and not r[4] and
                             (r[2] in ("new", "rework") if st == "Q" else r[2] == "new"))   # accepted exits
                util[st] = busy / (2 * avail[st])
                cap[st] = passes / 2 / max(util[st], 1e-6)
            cand = min(cap, key=cap.get)
            wl = sim.week_log[wk - 1]
            queue = {"P": 0, "I": wl["Iq"], "Q": wl["Qq"], "R": wl["Rq"]}
            corroborated = util[cand] >= 0.85 and queue[cand] >= max(queue[x] for x in "IQR" if x != cand)
            rows.append({"seed": s, "week": wk, "a": p.a(hi), **{f"cap_{x}": cap[x] for x in cap},
                         **{f"util_{x}": util[x] for x in util}, "Iq": wl["Iq"], "Qq": wl["Qq"],
                         "cand": cand, "corroborated": corroborated})
            if wk < p.warmup:
                continue
            if base is None:
                base = cand if corroborated else None
                continue
            if cand != base and corroborated:
                run_len += 1
                if run_len >= k and detected is None:
                    detected = wk
            else:
                if run_len > 0 and detected is None and p.a(hi) < 1.75:
                    false_alarms += 1
                run_len = 0
        det.append({"seed": s, "baseline": base, "detected_week": detected, "false_alarm_runs": false_alarms})
    return pd.DataFrame(rows), pd.DataFrame(det)


# ------------------------------------------------------------------ POM ablation: which review mechanism?
ARMS = {"none": (False, False), "gamma_only": (True, False), "delta_only": (False, True), "both": (True, True)}


def pom_ablation(n_per_arm=3000, reps=2):
    """Same design as POM, with eta = 0 and the review mechanisms switched on or off per arm:
    gamma ~ U(0, 3) when on, else 0; delta ~ U(0, 0.3) when on, else 0."""
    rng = np.random.default_rng(SEEDS["POM"] + 777)
    rows, J = [], []
    i = 0
    for arm, (g_on, d_on) in ARMS.items():
        for _ in range(n_per_arm):
            r = dict(draw=i, arm=arm, gamma=rng.uniform(0, 3.0) if g_on else 0.0,
                     delta=rng.uniform(0, 0.3) if d_on else 0.0, a1=rng.uniform(1.05, 2.0),
                     load=rng.uniform(0.8, 1.3), review_cap=str(rng.choice(["full", "partial", "restricted"])),
                     policy=str(rng.choice(["fixed", "flow", "scrum_cr"])), nowip=int(rng.random() < 0.5))
            rows.append(r)
            p1 = replace(BASE, gamma=r["gamma"], delta=r["delta"], review_cap=r["review_cap"], eta=0.0,
                         accel=("const", r["a1"]))
            demand = max(1.0, r["load"] * fluid_pooled(p1, r["a1"])[0])
            for a, tag in [(1.0, "pre"), (r["a1"], "post")]:
                for s in range(reps):
                    J.append(("POMA", dict(gamma=r["gamma"], delta=r["delta"], review_cap=r["review_cap"], eta=0.0,
                                           accel=("const", float(a)), demand=demand,
                                           wip_cap=NOWIP if r["nowip"] else 30),
                              r["policy"], SEEDS["POM"] + 500000 + 10 * i + s, {}, {"draw": i, "phase": tag}))
            i += 1
    return J, pd.DataFrame(rows)


# ------------------------------------------------------------------ E1 decomposition at a = 4 (no engineers reviewing)
def e1_decomp(reps=30):
    J = []
    for g, dl in itertools.product([0.0, 0.25], [0.0, 0.05]):
        for a in [1.0, 4.0]:
            for s in range(reps):
                J.append(("E1D", dict(accel=("const", a), gamma=g, delta=dl, demand=20, wip_cap=40), "dedicated",
                          SEEDS["E1"] + 500 + s, {"static_n": 0}, {"a": a, "gamma": g, "delta": dl}))
    return J


# ------------------------------------------------------------------ Detector scenarios
DET_SCEN = {
    # name: (params, n_q, true change week or None, expected new binding stage or None)
    "ramp_to_review": (dict(accel=("ramp", 1.0, 3.0), demand=20), 1, 19.5, "Q"),
    "step_to_review": (dict(accel=("step", 1.0, 2.5, 20), demand=20), 1, 20.0, "Q"),
    "step_to_discovery": (dict(accel=("step", 1.0, 4.0, 20), demand=20), 4, 20.0, "P"),
    "stable": (dict(accel=("const", 1.0), demand=20), 1, None, None),
    "demand_spike": (dict(accel=("const", 1.0), demand=6.9, demand_spike=(20, 24, 1.8)), 1, None, None),
}


def detect(sim, n_q, window, k, util_min=0.85, warm=6):
    p = sim.p
    avail = {"P": p.n_pm * H_WEEK, "I": (p.n_eng - n_q) * H_WEEK, "Q": (p.n_qa + n_q) * H_WEEK, "R": p.n_rel * H_WEEK}
    base, run_len, run_stage, events = None, 0, None, []
    for wk in range(window, p.weeks + 1):
        lo, hi = (wk - window) * H_WEEK, wk * H_WEEK
        rec = [r for r in sim.tele if lo <= r[0] < hi]
        cap, util = {}, {}
        for st in "PIQR":
            busy = sum(r[3] for r in rec if r[1] == st)
            passes = sum(1 for r in rec if r[1] == st and not r[4] and
                         (r[2] in ("new", "rework") if st == "Q" else r[2] == "new"))   # accepted exits
            util[st] = busy / (window * avail[st])
            cap[st] = passes / window / max(util[st], 1e-6)
        cand = min(cap, key=cap.get)
        wl = sim.week_log[wk - 1]
        queue = {"I": wl["Iq"], "Q": wl["Qq"], "R": wl["Rq"]}
        if cand == "P":   # discovery binds only if it starves downstream: busy, and committed WIP below its cap
            corr = util[cand] >= util_min and wl["wip"] < 0.9 * p.wip_cap
        else:
            corr = util[cand] >= util_min and queue[cand] >= max(queue[x] for x in "IQR" if x != cand)
        if wk < warm:
            continue
        if base is None:
            if corr:
                base = cand
            continue
        if cand != base and corr:
            if cand == run_stage:
                run_len += 1
            else:
                run_stage, run_len = cand, 1
            if run_len == k:
                events.append((wk, cand))
                base, run_len, run_stage = cand, 0, None
        else:
            run_len, run_stage = 0, None
    return base, events


def detector_scenarios(reps=30):
    rows = []
    for name, (pd_, n_q, change, expect) in DET_SCEN.items():
        p = replace(BASE, gamma=0.25, wip_cap=40, **pd_)
        for s in range(reps):
            sim = Sim(p, "dedicated", SEEDS["DET"] + 1000 + s, static_n=n_q).run()
            for variant, (window, k) in {"default": (2, 2), "fast": (1, 1)}.items():
                base, ev = detect(sim, n_q, window, k)
                early = [e for e in ev if change is None or e[0] < change]
                late = [e for e in ev if change is not None and e[0] >= change]
                first = late[0] if late else None
                rows.append({"scenario": name, "variant": variant, "seed": s, "baseline_set": base is not None,
                             "false_alarms": len(early), "detected": first is not None,
                             "correct_stage": bool(first and first[1] == expect),
                             "delay": (first[0] - change) if first else np.nan,
                             "stage": first[1] if first else None, "n_events": len(ev)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--only", type=str, default="")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    os.makedirs(OUT, exist_ok=True)

    def want(x):
        return only is None or x in only
    if want("FLUID"):
        fluid_tables().to_csv(f"{OUT}/fluid.csv", index=False)
    if want("DET"):
        tr, det = migration_trace(a.reps)
        tr.to_csv(f"{OUT}/migration_trace.csv", index=False)
        det.to_csv(f"{OUT}/migration_detect.csv", index=False)
        for k in (1, 3, 4):
            migration_trace(a.reps, k=k)[1].assign(k=k).to_csv(f"{OUT}/migration_detect_k{k}.csv", index=False)
    plan = [("E1", lambda: e1(10)), ("E2", lambda: e2(8)), ("E3", lambda: e3(a.reps)), ("E4", lambda: e4(a.reps)),
            ("E5", lambda: e5(20)), ("E6", lambda: e6(a.reps)), ("E7", lambda: e7(a.reps))]
    for name, fn in plan:
        if want(name):
            t = time.time()
            df = run(fn(), a.jobs)
            df.to_csv(f"{OUT}/{name}.csv", index=False)
            print(name, len(df), "runs", round(time.time() - t), "s", flush=True)
    if want("E8"):
        t = time.time()
        J, cfgs = e8(5)
        cfgs.to_csv(f"{OUT}/E8_configs.csv", index=False)
        run(J, a.jobs).to_csv(f"{OUT}/E8.csv", index=False)
        print("E8", len(J), "runs", round(time.time() - t), "s", flush=True)
    if want("POMA"):
        t = time.time()
        J, d = pom_ablation()
        d.to_csv(f"{OUT}/POMA_draws.csv", index=False)
        run(J, a.jobs).to_csv(f"{OUT}/POMA.csv", index=False)
        print("POMA", len(J), "runs", round(time.time() - t), "s", flush=True)
    if want("E1D"):
        run(e1_decomp(), a.jobs).to_csv(f"{OUT}/E1D.csv", index=False)
        print("E1D done", flush=True)
    if want("DETS"):
        detector_scenarios(30).to_csv(f"{OUT}/detector_scenarios.csv", index=False)
        print("DETS done", flush=True)
    if want("POM"):
        t = time.time()
        J, d = pom()
        d.to_csv(f"{OUT}/POM_draws.csv", index=False)
        run(J, a.jobs).to_csv(f"{OUT}/POM.csv", index=False)
        print("POM", len(J), "runs", round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    main()
