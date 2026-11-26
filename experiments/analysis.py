"""Compute every number quoted in the paper from results/*.csv and write results/key_numbers.json.

    python -m experiments.analysis
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

R = os.path.join(os.path.dirname(__file__), "..", "results")
K = {}


def ci(x):
    x = np.asarray(x, float)
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj


def paired(df, a, b, met, keys):
    rows = []
    for k, d in df.groupby(keys):
        x = d[d.policy == a].sort_values("seed")[met].values
        y = d[d.policy == b].sort_values("seed")[met].values
        diff = x - y
        p = stats.ttest_rel(x, y).pvalue if diff.std() > 0 else 1.0
        rows.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), "a": a, "b": b, "metric": met,
                     "diff": diff.mean(), "ci95": ci(diff), "rel_pct": 100 * diff.mean() / y.mean(), "p": p})
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p.values)
    return r


# ---------------------------------------------------------------- E1 validation
fl = pd.read_csv(f"{R}/fluid.csv")
e1 = pd.read_csv(f"{R}/E1.csv")
d = fl[fl.kind == "dedicated"]
g = e1.groupby(["a", "gamma", "n_q"]).throughput.mean().reset_index().merge(
    d[["a", "gamma", "n_q", "ceiling", "binding"]], on=["a", "gamma", "n_q"])
g["err"] = (g.throughput - g.ceiling) / g.ceiling
K["E1"] = {"cells": len(g), "err_min_pct": 100 * g.err.min(), "err_max_pct": 100 * g.err.max(),
           "err_mean_pct": 100 * g.err.mean(),
           "n0_g025": e1[(e1.n_q == 0) & (e1.gamma == 0.25)].groupby("a").throughput.mean().round(2).to_dict(),
           "n0_g0": e1[(e1.n_q == 0) & (e1.gamma == 0.0)].groupby("a").throughput.mean().round(2).to_dict(),
           "n2_g025": e1[(e1.n_q == 2) & (e1.gamma == 0.25)].groupby("a").throughput.mean().round(2).to_dict()}

# ---------------------------------------------------------------- E2 optimum (all forms) + system optimum
e2 = pd.read_csv(f"{R}/E2.csv")
b = e2.groupby(["form", "gamma", "a", "n_q"]).throughput.mean().reset_index()
best = b.loc[b.groupby(["form", "gamma", "a"]).throughput.idxmax()]
best.to_csv(f"{R}/E2_best.csv", index=False)
pool = fl[fl.kind == "pooled"]
K["E2"] = {}
for form in ["linear", "convex", "saturating"]:
    for gm in [0.25, 0.5, 1.0]:
        f = pool[(pool.form == form) & (pool.gamma == gm)]
        i = f.ceiling.idxmax()
        bb = best[(best.form == form) & (best.gamma == gm)]
        j = bb.throughput.idxmax()
        K["E2"][f"{form}_{gm}"] = {"fluid_a_opt": float(f.loc[i, "a"]), "fluid_max": float(f.loc[i, "ceiling"]),
                                   "interior": bool(f.loc[i, "a"] < 6.0 - 1e-9),
                                   "sim_best_a": float(bb.loc[j, "a"]), "sim_best": float(bb.loc[j, "throughput"]),
                                   "sim_at6": float(bb[bb.a == 6].throughput.iloc[0])}
K["E2"]["g0_sim_at1"] = float(best[(best.gamma == 0) & (best.a == 1)].throughput.iloc[0])
K["E2"]["g0_sim_at6"] = float(best[(best.gamma == 0) & (best.a == 6)].throughput.iloc[0])
pb = fl[(fl.kind == "pooled_base") & (fl.form == "linear")]
K["system_opt"] = {}
for gm in [0.25, 0.5, 1.0]:
    f = pb[pb.gamma == gm]
    mx = f.ceiling.max()
    arg = f[f.ceiling >= mx - 1e-9].a
    K["system_opt"][str(gm)] = {"max": mx, "a_lo": float(arg.min()), "a_hi": float(arg.max()),
                                "binding": f.loc[f.ceiling.idxmax(), "binding"]}
# a=1 pooled ceiling, baseline team (closed form, P/R included)
K["pooled_a1_base"] = float(fl[(fl.kind == "pooled_base") & (fl.form == "linear") & (fl.gamma == 0.25) & (fl.a == 1.0)].ceiling.iloc[0])

# ---------------------------------------------------------------- Detector
K["DET"] = {}
for k, fn in [(2, ""), (1, "_k1"), (3, "_k3"), (4, "_k4")]:
    dd = pd.read_csv(f"{R}/migration_detect{fn}.csv")
    K["DET"][str(k)] = {"mean": dd.detected_week.mean(), "sd": dd.detected_week.std(), "min": dd.detected_week.min(),
                        "max": dd.detected_week.max(), "missed": int(dd.detected_week.isna().sum()),
                        "false_alarms": int(dd.false_alarm_runs.sum())}
tr = pd.read_csv(f"{R}/migration_trace.csv")
mm = tr.groupby("week")[["cap_I", "cap_Q"]].mean()
K["DET"]["est_cross_week"] = int(mm[mm.cap_I > mm.cap_Q].index.min())
K["DET"]["fluid_cross_week"] = 19.5

# ---------------------------------------------------------------- E3 operating models
e3 = pd.read_csv(f"{R}/E3.csv")
t = e3.groupby(["wip", "gamma", "scenario", "policy"]).agg(
    thr=("throughput", "mean"), lt=("lead_rmean", "mean"), wip_avg=("wip_avg", "mean")).reset_index()
t.to_csv(f"{R}/table_E3_means.csv", index=False)
pr = pd.concat([paired(e3, "adaptive", "flow", m, ["wip", "gamma", "scenario"]) for m in ["lead_rmean", "throughput"]])
pr.to_csv(f"{R}/table_E3_paired.csv", index=False)
lt = pr[pr.metric == "lead_rmean"]
K["E3_chad_vs_flow_lead"] = {"better": int(((lt.p_holm < 0.05) & (lt["diff"] < 0)).sum()),
                             "worse": int(((lt.p_holm < 0.05) & (lt["diff"] > 0)).sum()),
                             "ns": int((lt.p_holm >= 0.05).sum()),
                             "better_range": [lt[(lt.p_holm < 0.05) & (lt["diff"] < 0)].rel_pct.min(),
                                              lt[(lt.p_holm < 0.05) & (lt["diff"] < 0)].rel_pct.max()],
                             "worse_range": [lt[(lt.p_holm < 0.05) & (lt["diff"] > 0)].rel_pct.min(),
                                             lt[(lt.p_holm < 0.05) & (lt["diff"] > 0)].rel_pct.max()]}
th = pr[pr.metric == "throughput"]
K["E3_chad_vs_flow_thr_absmax_pct"] = float(th.rel_pct.abs().max())


def T(w, gm, sc, pol, c):
    return float(t[(t.wip == w) & (t.gamma == gm) & (t.scenario == sc) & (t.policy == pol)][c].iloc[0])


K["E3"] = {}
for gm in [0.25, 0.5]:
    K["E3"][str(gm)] = {
        "flow_gain_pct": 100 * (T("CONWIP-30", gm, "step", "flow", "thr") / T("CONWIP-30", gm, "stable", "flow", "thr") - 1),
        "fixed_nowip_vs_conwip_lead_x": T("none", gm, "step", "fixed", "lt") / T("CONWIP-30", gm, "step", "fixed", "lt"),
        "fixed_nowip_vs_conwip_lead_x_ramp": T("none", gm, "ramp", "fixed", "lt") / T("CONWIP-30", gm, "ramp", "fixed", "lt"),
        "fixed_nowip_thr_loss_pct": 100 * (T("none", gm, "step", "fixed", "thr") / T("CONWIP-30", gm, "step", "fixed", "thr") - 1),
        "scrum_vs_flow_lead_x": T("CONWIP-30", gm, "step", "scrum", "lt") / T("CONWIP-30", gm, "step", "flow", "lt"),
        "scrumcr_vs_flow_lead_x": T("CONWIP-30", gm, "step", "scrum_cr", "lt") / T("CONWIP-30", gm, "step", "flow", "lt"),
        "xpods_vs_flow_thr_pct": 100 * (T("CONWIP-30", gm, "step", "xpods", "thr") / T("CONWIP-30", gm, "step", "flow", "thr") - 1),
        "pods_vs_flow_thr_pct": 100 * (T("CONWIP-30", gm, "step", "pods", "thr") / T("CONWIP-30", gm, "step", "flow", "thr") - 1),
        "wip_flow": T("CONWIP-30", gm, "step", "flow", "wip_avg"), "wip_xpods": T("CONWIP-30", gm, "step", "xpods", "wip_avg"),
    }

# ---------------------------------------------------------------- E4 dependencies / pods
e4 = pd.read_csv(f"{R}/E4.csv")
e4m = e4.groupby(["policy", "dep", "pod_sync", "xpen"])[["throughput", "lead_rmean", "wip_avg"]].mean().reset_index()
e4m.to_csv(f"{R}/table_E4_means.csv", index=False)

# ---------------------------------------------------------------- E5 sensitivity of CHAD
e5 = pd.read_csv(f"{R}/E5.csv")
a = e5[e5.exp == "E5a"]
s = a.groupby(["wip", "k", "theta", "window"])[["throughput", "lead_rmean", "switch_hours"]].mean()
K["E5"] = {str(w): {"thr": [float(s.loc[w].throughput.min()), float(s.loc[w].throughput.max())],
                    "lead": [float(s.loc[w].lead_rmean.min()), float(s.loc[w].lead_rmean.max())]}
           for w in s.index.get_level_values(0).unique()}
K["E5"]["switch_k"] = a[a.wip == 30].groupby("k").switch_hours.mean().round(1).to_dict()

# ---------------------------------------------------------------- E6 Scrum ablation
e6 = pd.read_csv(f"{R}/E6.csv")
e6m = e6.groupby(["wip", "gamma", "arm"])[["throughput", "lead_rmean", "lead_p85", "wip_avg"]].mean().reset_index()
e6m.to_csv(f"{R}/table_E6_means.csv", index=False)

# ---------------------------------------------------------------- E7 review capability
e7 = pd.read_csv(f"{R}/E7.csv")
e7m = e7.groupby(["review_cap", "wip", "gamma", "policy"])[["throughput", "lead_rmean"]].mean().reset_index()
e7m.to_csv(f"{R}/table_E7_means.csv", index=False)
p7 = pd.concat([paired(e7, "adaptive", "flow", m, ["review_cap", "wip", "gamma"]) for m in ["throughput", "lead_rmean"]])
p7.to_csv(f"{R}/table_E7_paired.csv", index=False)
K["E7"] = {cap: {m: [float(p7[(p7.review_cap == cap) & (p7.metric == m)].rel_pct.min()),
                     float(p7[(p7.review_cap == cap) & (p7.metric == m)].rel_pct.max())]
                 for m in ["throughput", "lead_rmean"]} for cap in ["full", "partial", "restricted"]}

# ---------------------------------------------------------------- E8 global sensitivity
c = pd.read_csv(f"{R}/E8_configs.csv")
e = pd.read_csv(f"{R}/E8.csv")
m = e.groupby(["cfg", "policy"])[["post_throughput", "post_lead_rmean", "post_lead_arr_rmean", "pre_throughput",
                                  "post_cost_per_change", "pre_cost_per_change", "post_wip_avg"]].mean().reset_index()
W = m.pivot(index="cfg", columns="policy")


def rel(met, x, y):
    return 100 * (W[(met, x)] / W[(met, y)] - 1)


O = pd.DataFrame({
    "dT_chad": rel("post_throughput", "adaptive", "flow"), "dL_chad": rel("post_lead_rmean", "adaptive", "flow"),
    "dT_xpods": rel("post_throughput", "xpods", "flow"), "dLa_xpods": rel("post_lead_arr_rmean", "xpods", "flow"),
    "dL_xpods": rel("post_lead_rmean", "xpods", "flow"),
    "dT_pods": rel("post_throughput", "pods", "flow"), "dT_scr": rel("post_throughput", "scrum_cr", "flow"),
    "dL_scr": rel("post_lead_rmean", "scrum_cr", "flow"), "dLa_scr": rel("post_lead_arr_rmean", "scrum_cr", "flow"),
    "dT_fixed": rel("post_throughput", "fixed", "flow"), "dLa_fixed": rel("post_lead_arr_rmean", "fixed", "flow"),
    "gain_flow": 100 * (W[("post_throughput", "flow")] / W[("pre_throughput", "flow")] - 1),
    "dcost_flow": 100 * (W[("post_cost_per_change", "flow")] / W[("pre_cost_per_change", "flow")] - 1),
}).reset_index()
X = c.copy()
X["cap_ord"] = X.review_cap.map({"full": 0, "partial": 1, "restricted": 2})
X["form_ord"] = X.form.map({"saturating": 0, "linear": 1, "convex": 2})
X["logwip_pp"] = np.where(X.nowip == 1, np.log(8), np.log(X.wip / X.N))
D = O.merge(X, on="cfg")
D["gain_per_unit_a"] = D.gain_flow / (D.a1 - 1)
D.to_csv(f"{R}/E8_summary.csv", index=False)
FACT = ["N", "ratio", "a1", "gamma", "form_ord", "eta", "cap_ord", "dep", "cv", "load", "logwip_pp", "agent_cost", "xpen"]


def prcc(df, y):
    Z = df[FACT + [y]].rank()
    out = {}
    for f in FACT:
        oth = [g for g in FACT if g != f]
        A = np.c_[np.ones(len(Z)), Z[oth].values]
        rx = Z[f] - A @ np.linalg.lstsq(A, Z[f], rcond=None)[0]
        ry = Z[y] - A @ np.linalg.lstsq(A, Z[y], rcond=None)[0]
        r, p = stats.pearsonr(rx, ry)
        out[f] = {"r": float(r), "p": float(p)}
    return out


OUTS = ["dT_chad", "dL_chad", "dT_xpods", "dLa_xpods", "dT_scr", "dLa_scr", "dT_fixed", "dLa_fixed", "gain_flow",
        "dcost_flow", "gain_per_unit_a"]
P = {y: prcc(D, y) for y in OUTS}
rows = [{"outcome": y, "factor": f, **v} for y in OUTS for f, v in P[y].items()]
pd.DataFrame(rows).to_csv(f"{R}/table_E8_prcc.csv", index=False)
alpha = 0.05 / len(FACT)
K["E8"] = {"configs": len(D), "N_range": [int(D.N.min()), int(D.N.max())],
           "medians": {y: float(D[y].median()) for y in OUTS},
           "iqr": {y: [float(D[y].quantile(.25)), float(D[y].quantile(.75))] for y in OUTS},
           "sig_prcc": {y: {f: round(v["r"], 2) for f, v in P[y].items() if v["p"] < alpha} for y in OUTS},
           "chad_within2": float((D.dT_chad.abs() < 2).mean()), "chad_gt5": float((D.dT_chad > 5).mean()),
           "chad_lt_minus5": float((D.dT_chad < -5).mean()),
           "chad_gt5_by_cap": D[D.dT_chad > 5].review_cap.value_counts().to_dict(),
           "by_cap_median": D.groupby("review_cap")[["dT_chad", "dL_chad", "dT_xpods", "dLa_xpods"]].median().round(2).to_dict(),
           "frac_adoption_lowers_thr": float((D.gain_flow < 0).mean()), "frac_cost_rises": float((D.dcost_flow > 0).mean()),
           "scrcr_lead_arr_worse_frac": float((D.dLa_scr > 0).mean()),
           "fixed_lead_arr_worse_frac": float((D.dLa_fixed > 1).mean()),
           "xpods_better_thr_frac": float((D.dT_xpods > 0).mean()),
           "xpods_better_leadarr_frac": float((D.dLa_xpods < 0).mean()),
           "xpods_good_subset": float(((D.dT_xpods > 0)[(D.xpen < 1.2) & (D.review_cap == "full")]).mean()),
           "xpods_good_subset_n": int(((D.xpen < 1.2) & (D.review_cap == "full")).sum())}

# ---------------------------------------------------------------- POM pattern-oriented validation
dr = pd.read_csv(f"{R}/POM_draws.csv")
r = pd.read_csv(f"{R}/POM.csv")
cols = ["throughput", "impl_rate", "merge_time", "review_hours_per_change", "reviewer_fraction"]
mm = r.groupby(["draw", "phase"])[cols].mean().unstack("phase")


def pct(col):
    return 100 * (mm[(col, "post")] / mm[(col, "pre")] - 1)


Dp = pd.DataFrame({"dPR": pct("impl_rate"), "dThr": pct("throughput"), "dMerge": pct("merge_time"),
                   "dRevH": pct("review_hours_per_change")}).reset_index().merge(dr, on="draw")
TOL = {"dPR": (10, 40), "dThr": (-5, 14), "dMerge": (30, 70)}


def accept(X, tol):
    return X[X.dPR.between(*tol["dPR"]) & X.dThr.between(*tol["dThr"]) & X.dMerge.between(*tol["dMerge"])]


acc = accept(Dp, TOL)
Dp.to_csv(f"{R}/POM_summary.csv", index=False)
acc.to_csv(f"{R}/POM_accepted.csv", index=False)
lo = Dp[Dp.gamma < 0.1]
K["POM"] = {"draws": len(Dp), "accepted": len(acc), "tol": TOL,
            "post_q": acc.gamma.quantile([.05, .25, .5, .75, .95]).round(2).to_dict(),
            "prior_lt01": float((Dp.gamma < 0.1).mean()), "post_lt01": float((acc.gamma < 0.1).mean()),
            "post_lt025": float((acc.gamma < 0.25).mean()),
            "lowgamma_n": len(lo), "lowgamma_joint": len(accept(lo, TOL)),
            "a1_median": float(acc.a1.median()), "a1_q": acc.a1.quantile([.05, .95]).round(2).to_dict(),
            "heldout_dRevH_q": acc.dRevH.quantile([.05, .5, .95]).round(1).to_dict(),
            "prior_dRevH_median": float(Dp.dRevH.median()),
            "heldout_in_20_50_post": float(acc.dRevH.between(20, 50).mean()),
            "heldout_in_20_50_prior": float(Dp.dRevH.between(20, 50).mean()),
            "per_visit_effort_median_pct": float((100 * ((1 - acc.eta) * (1 + acc.gamma * (acc.a1 - 1)) - 1)).median()),
            "loose": {}, "tight": {}}
for name, tol in [("loose", {"dPR": (5, 50), "dThr": (-8, 20), "dMerge": (20, 90)}),
                  ("tight", {"dPR": (15, 35), "dThr": (-3, 10), "dMerge": (35, 65)})]:
    aa = accept(Dp, tol)
    K["POM"][name] = {"n": len(aa), "median": float(aa.gamma.median()) if len(aa) else None,
                      "lt01": float((aa.gamma < 0.1).mean()) if len(aa) else None}
VERS = {"aug2026": {"dPR": (13, 33), "dThr": (-5, 10), "dMerge": (35, 63)},
        "nov2026": {"dPR": (25, 46), "dThr": (3, 24), "dMerge": (42, 70)}}
K["POM"]["versions"] = {}
for name, tol in VERS.items():
    aa = accept(Dp, tol)
    K["POM"]["versions"][name] = {"n": len(aa), "q": aa.gamma.quantile([.05, .5, .95]).round(2).to_dict(),
                                  "lt025": float((aa.gamma < 0.25).mean()),
                                  "dRevH_q": aa.dRevH.quantile([.05, .5, .95]).round(1).to_dict()}
nm = Dp[Dp.dPR.between(10, 40) & Dp.dThr.between(-5, 14)]
K["POM"]["no_merge_criterion"] = {"n": len(nm), "median": float(nm.gamma.median()), "lt01": float((nm.gamma < 0.1).mean())}

# ---------------------------------------------------------------- POM ablation (which review mechanism?)
dra = pd.read_csv(f"{R}/POMA_draws.csv")
ra = pd.read_csv(f"{R}/POMA.csv")
ma = ra.groupby(["draw", "phase"])[cols].mean().unstack("phase")
Da = pd.DataFrame({c2: 100 * (ma[(c1, "post")] / ma[(c1, "pre")] - 1) for c1, c2 in
                   [("impl_rate", "dPR"), ("throughput", "dThr"), ("merge_time", "dMerge"),
                    ("review_hours_per_change", "dRevH")]}).reset_index().merge(dra, on="draw")
Da.to_csv(f"{R}/POMA_summary.csv", index=False)
K["POMA"] = {}
for wname, tol in {"main": TOL, "nov2026": VERS["nov2026"], "aug2026": VERS["aug2026"]}.items():
    K["POMA"][wname] = {}
    for arm in ["none", "gamma_only", "delta_only", "both"]:
        X = Da[Da.arm == arm]
        A = accept(X, tol)
        k, n = len(A), len(X)
        lo, hi = stats.beta.ppf([0.025, 0.975], [k + 0.5, k + 0.5], [n - k + 0.5, n - k + 0.5])   # Jeffreys
        K["POMA"][wname][arm] = {"n": n, "k": k, "rate_pct": 100 * k / n, "ci_pct": [100 * lo, 100 * hi],
                                 "dRevH_median": float(A.dRevH.median()) if k else None}
K["POMA"]["none_arm_dRevH_median"] = float(Da[Da.arm == "none"].dRevH.median())

# ---------------------------------------------------------------- E1 decomposition at a = 4
e1d = pd.read_csv(f"{R}/E1D.csv")
K["E1D"] = {f"g{g}_d{dl}_a{a}": float(v) for (g, dl, a), v in
            e1d.groupby(["gamma", "delta", "a"]).throughput.mean().items()}

# ---------------------------------------------------------------- Detector scenarios
ds = pd.read_csv(f"{R}/detector_scenarios.csv")
K["DETS"] = {}
for (sc, var), g in ds.groupby(["scenario", "variant"]):
    K["DETS"][f"{sc}|{var}"] = {"runs": len(g), "detected": float(g.detected.mean()),
                                "correct": float(g.correct_stage.mean()),
                                "false_alarm_runs": float((g.false_alarms > 0).mean()),
                                "false_alarms": int(g.false_alarms.sum()),
                                "delay_mean": float(g.delay.mean()) if g.detected.any() else None,
                                "delay_sd": float(g.delay.std()) if g.detected.any() else None,
                                "delay_min": float(g.delay.min()) if g.detected.any() else None,
                                "delay_max": float(g.delay.max()) if g.detected.any() else None}

# ---------------------------------------------------------------- POM-A sensitivity to priors and window widths
def _scale(t, fct):
    return {k: ((lo + hi) / 2 - (hi - lo) / 2 * fct, (lo + hi) / 2 + (hi - lo) / 2 * fct) for k, (lo, hi) in t.items()}


PRI = {"as sampled (γ≤3, δ≤0.3)": (3, 0.3), "γ≤1, δ≤0.1": (1, 0.1), "γ≤1, δ≤0.3": (1, 0.3), "γ≤3, δ≤0.1": (3, 0.1)}
WIN = {"pooled": TOL, "aug2026": VERS["aug2026"], "nov2026": VERS["nov2026"]}
srows = []
for pname, (gmax, dmax) in PRI.items():
    for wname, tol in WIN.items():
        for fct in [0.75, 1.0, 1.5]:
            r = {"prior": pname, "window": wname, "width": fct}
            for arm in ["none", "gamma_only", "delta_only", "both"]:
                X = Da[(Da.arm == arm) & (Da.gamma <= gmax) & (Da.delta <= dmax)]
                r[arm] = 100 * len(accept(X, _scale(tol, fct))) / len(X)
            srows.append(r)
S = pd.DataFrame(srows)
S.to_csv(f"{R}/POMA_sensitivity.csv", index=False)
K["POMA_sens"] = {"cells": len(S),
                  "none_le_all": int((S.none <= S[["gamma_only", "delta_only", "both"]].min(axis=1)).sum()),
                  "none_lt_both": int((S.none < S.both).sum()),
                  "gamma_gt_delta": int((S.gamma_only > S.delta_only).sum()),
                  "delta_gt_gamma": int((S.delta_only > S.gamma_only).sum())}


# ---------------------------------------------------------------- Equivalence (paired TOST, 90% CI within ±margin)
def tost(x, y, margin):
    d = x - y
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    tq = stats.t.ppf(0.95, n - 1)
    lo, hi = d.mean() - tq * se, d.mean() + tq * se
    m = margin * np.mean(y)
    return bool(lo > -m and hi < m), 100 * lo / np.mean(y), 100 * hi / np.mean(y)


erows = []
for name, df, keys in [("E3", e3, ["wip", "gamma", "scenario"]), ("E7", e7, ["review_cap", "wip", "gamma"])]:
    for k, g in df.groupby(keys):
        for met in ["throughput", "lead_rmean"]:
            x = g[g.policy == "adaptive"].sort_values("seed")[met].values
            y = g[g.policy == "flow"].sort_values("seed")[met].values
            for mg in [0.02, 0.05]:
                eq, lo, hi = tost(x, y, mg)
                erows.append({"exp": name, "cell": str(k), "metric": met, "margin": mg, "equivalent": eq,
                              "ci90_lo_pct": lo, "ci90_hi_pct": hi})
E = pd.DataFrame(erows)
E.to_csv(f"{R}/table_equivalence.csv", index=False)
K["TOST"] = {f"{e}|{m}|{mg}": [int(g.equivalent.sum()), len(g)] for (e, m, mg), g in
             E[~E.cell.str.contains("restricted")].groupby(["exp", "metric", "margin"])}

# ---------------------------------------------------------------- v1.4: censoring robustness (E3, E7)
# lead_rmean: cohort committed in [warm-up, end); unfinished items censored at the run end, so the
# restriction (end - commit time) differs by item. lead_rmst16: cohort committed in [warm-up, end - 16 wk),
# every lead time truncated at 16 weeks; identical restriction and complete follow-up for every item.
CR = {}
for name, df, keys in [("E3", e3, ["wip", "gamma", "scenario"]), ("E7", pd.read_csv(f"{R}/E7.csv"), ["review_cap", "wip", "gamma"])]:
    cell = df.groupby(keys + ["policy"]).agg(fd=("frac_done", "mean"), o16=("frac_over16", "mean")).reset_index()
    pr2 = paired(df, "adaptive", "flow", "lead_rmst16", keys)
    pr1 = paired(df, "adaptive", "flow", "lead_rmean", keys)
    m = pr1.merge(pr2, on=keys, suffixes=("_c", "_f"))
    sig = lambda d, sfx: np.where(d["p_holm" + sfx] >= 0.05, 0, np.sign(d["diff" + sfx]))
    CR[name] = {"frac_done_min": float(cell.fd.min()), "frac_done_median": float(cell.fd.median()),
                "frac_done_min_conwip": float(cell[cell.wip == "CONWIP-30"].fd.min()),
                "over16_max": float(cell.o16.max()),
                "sign_agree": int((np.sign(m.diff_c) == np.sign(m.diff_f)).sum()), "cells": len(m),
                "sig_class_agree": int((sig(m, "_c") == sig(m, "_f")).sum()),
                "fixed_better": int(((pr2.p_holm < 0.05) & (pr2["diff"] < 0)).sum()),
                "fixed_worse": int(((pr2.p_holm < 0.05) & (pr2["diff"] > 0)).sum()),
                "fixed_ns": int((pr2.p_holm >= 0.05).sum()),
                "rel_range_fixed": [float(pr2.rel_pct.min()), float(pr2.rel_pct.max())],
                "rel_range_cens": [float(pr1.rel_pct.min()), float(pr1.rel_pct.max())]}
    m.to_csv(f"{R}/table_{name}_censoring_check.csv", index=False)
t16 = e3.groupby(["wip", "gamma", "scenario", "policy"]).lead_rmst16.mean()
CR["wip_x_fixed16"] = {str(g): float(t16[("none", g, "step", "fixed")] / t16[("CONWIP-30", g, "step", "fixed")]) for g in [0.25, 0.5]}
K["CENS"] = CR

# ---------------------------------------------------------------- v1.4: PRCC with indicator coding
# Ordinal codes for coupling form and review rights impose an arbitrary spacing. Re-estimate with
# one-hot indicators (reference: linear coupling; full review rights) and report stratified medians.
D2 = D.copy()
for lv in ["saturating", "convex"]:
    D2[f"form_{lv}"] = (D2.form == lv).astype(float)
for lv in ["partial", "restricted"]:
    D2[f"cap_{lv}"] = (D2.review_cap == lv).astype(float)
FACT_D = [f for f in FACT if f not in ("form_ord", "cap_ord")] + ["form_saturating", "form_convex", "cap_partial", "cap_restricted"]


def prcc2(df, y, fact):
    Z = df[fact + [y]].copy()
    for c_ in fact + [y]:
        if not c_.startswith(("form_", "cap_")):
            Z[c_] = Z[c_].rank()
    out = {}
    for f_ in fact:
        oth = [g for g in fact if g != f_]
        A = np.c_[np.ones(len(Z)), Z[oth].values]
        rx = Z[f_] - A @ np.linalg.lstsq(A, Z[f_], rcond=None)[0]
        ry = Z[y] - A @ np.linalg.lstsq(A, Z[y], rcond=None)[0]
        r, pv = stats.pearsonr(rx, ry)
        out[f_] = {"r": float(r), "p": float(pv)}
    return out


P2 = {y: prcc2(D2, y, FACT_D) for y in OUTS}
pd.DataFrame([{"outcome": y, "factor": f_, **v} for y in OUTS for f_, v in P2[y].items()]).to_csv(
    f"{R}/table_E8_prcc_indicator.csv", index=False)
a2 = 0.05 / len(FACT_D)
cont = [f_ for f_ in FACT if f_ not in ("form_ord", "cap_ord")]
same = sum(1 for y in OUTS for f_ in cont if (P[y][f_]["p"] < alpha) == (P2[y][f_]["p"] < a2)
           and (P[y][f_]["p"] >= alpha or np.sign(P[y][f_]["r"]) == np.sign(P2[y][f_]["r"])))
K["PRCC_IND"] = {"cont_agree": same, "cont_total": len(OUTS) * len(cont),
                 "max_abs_r_change": float(max(abs(P[y][f_]["r"] - P2[y][f_]["r"]) for y in OUTS for f_ in cont)),
                 "cap_restricted_dT_chad": round(P2["dT_chad"]["cap_restricted"]["r"], 2),
                 "cap_partial_dT_chad": round(P2["dT_chad"]["cap_partial"]["r"], 2),
                 "sig_indicator": {y: {f_: round(v["r"], 2) for f_, v in P2[y].items()
                                       if f_.startswith(("form_", "cap_")) and v["p"] < a2} for y in OUTS},
                 "median_by_form": D.groupby("form")[["dT_chad", "gain_flow"]].median().round(2).to_dict()}

# ---------------------------------------------------------------- v1.4: false-alarm upper bounds
# Zero false alarms in n runs bounds the per-run false-alarm probability only; exact one-sided 95%.
FA = {}
for (sc, var), g in ds.groupby(["scenario", "variant"]):
    k_ = int((g.false_alarms > 0).sum()); n_ = len(g)
    FA[f"{sc}|{var}"] = {"k": k_, "n": n_, "ub95_pct": float(100 * stats.beta.ppf(0.95, k_ + 1, n_ - k_))}
K["FA_UB"] = FA

with open(f"{R}/key_numbers.json", "w") as fh:
    json.dump(K, fh, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
print(json.dumps(K, indent=1, default=str)[:20000])
