"""Issue: under convex coupling the simulator exceeded the numerical ceiling by up to 25%.
Re-run the 30 convex design-speed points with the largest sim/formula ratio over 52, 156 and
312 weeks (warm-up 6, 26, 26) with the same seeds, and record the delivered risk mix, the
high-risk queue and the QA-only bound recomputed with the delivered high-risk share.
    python -m experiments.convex_outliers"""
import json, multiprocessing as mp
from dataclasses import replace
import numpy as np, pandas as pd
from chad.sim import run_one, H_WEEK
from chad.speedlimit import ceiling_general, inputs
from experiments.validate_limit import SEED0, designs, params

D = {d["design"]: d for d in designs(240)}
HORIZONS = [(52, 6), (156, 26), (312, 26)]

def job(args):
    k, a, s, (wk, wu) = args
    p = replace(params(D[k], a), gamma_form="convex", weeks=wk, warmup=wu)
    out, sim = run_one(p, "flow", SEED0 + 1000 * k + s)
    t0, t1 = wu * H_WEEK, wk * H_WEEK
    rel = [it for it in sim.released if t0 <= it.t_ready < t1]
    hr_share = np.mean([it.risk for it in rel]) if rel else np.nan
    open_items = [it for it in sim.items if it.t_p is not None and it.t_ready is None]
    hr_open = sum(it.risk for it in open_items)
    # high-risk items committed during the window vs released during it
    hr_in = sum(1 for it in sim.items if it.t_p is not None and t0 <= it.t_p < t1 and it.risk)
    hr_out = sum(1 for it in rel if it.risk)
    t = ceiling_general(p, a); x = inputs(p)
    g = p.review_mult(a) / max(1e-12, 1 - p.eta)
    T_QA_mix = x["H_QA"] / (hr_share * x["c_QH"] * g) if hr_share and hr_share > 0 else np.inf
    return dict(design=k, a=a, seed=s, weeks=wk, thr=out["throughput"], pred=t["T"], h=p.high_risk,
                hr_share=hr_share, hr_open_end=hr_open, open_end=len(open_items),
                hr_backlog_growth_per_wk=(hr_in - hr_out) / (wk - wu),
                T_QA_mix=min(T_QA_mix, t["U"], t["implementation"], t["pooled review"]))

if __name__ == "__main__":
    C = pd.read_csv("results/COUP_val_runs.csv")
    g = C[C.form == "convex"].groupby(["design", "a"])[["thr", "pred"]].mean().reset_index()
    g["ratio"] = g.thr / g.pred
    top = g.sort_values("ratio", ascending=False).head(30)
    J = [(int(r.design), float(r.a), s, h) for _, r in top.iterrows() for s in range(2) for h in HORIZONS]
    with mp.Pool() as pool:
        df = pd.DataFrame(pool.map(job, J, chunksize=2))
    df.to_csv("results/CONVEX_outliers_runs.csv", index=False)
    m = df.groupby(["design", "a", "weeks"]).mean(numeric_only=True).reset_index()
    m["ratio"] = m.thr / m.pred; m["ratio_mix"] = m.thr / m.T_QA_mix
    out = {}
    for wk, gg in m.groupby("weeks"):
        out[int(wk)] = dict(ratio_mean=float(gg.ratio.mean()), ratio_max=float(gg.ratio.max()),
                            share_above_1=float((gg.ratio > 1).mean()), share_above_105=float((gg.ratio > 1.05).mean()),
                            hr_share_mean=float(gg.hr_share.mean()), hr_share_min=float(gg.hr_share.min()),
                            hr_share_max=float(gg.hr_share.max()), h=float(gg.h.mean()),
                            hr_growth_per_wk_mean=float(gg.hr_backlog_growth_per_wk.mean()),
                            hr_open_end_mean=float(gg.hr_open_end.mean()),
                            ratio_vs_mix_bound_mean=float(gg.ratio_mix.mean()), ratio_vs_mix_bound_max=float(gg.ratio_mix.max()))
    out["n_points"] = int(len(top)); out["coup_max_ratio_2reps"] = float(top.ratio.max())
    json.dump(out, open("results/CONVEX_outliers_summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
