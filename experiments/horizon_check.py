"""Do finite-horizon excesses over the analytical ceiling persist over a longer horizon?
Re-runs the 30 design-speed points with the largest sim/formula ratio for 156 weeks (warm-up 26)
with the same three seeds.        python -m experiments.horizon_check"""
import json
import multiprocessing as mp
from dataclasses import replace

import pandas as pd

from chad.sim import run_one
from chad.speedlimit import ceiling, inputs
from experiments.validate_limit import SEED0, designs, params

D = {d["design"]: d for d in designs(240)}


def _job(args):
    k, a, s = args
    p = replace(params(D[k], a), weeks=156, warmup=26)
    out, _ = run_one(p, "flow", SEED0 + 1000 * k + s)
    return dict(design=k, a=a, seed=s, thr=out["throughput"], pred=ceiling(inputs(p), a))


def main():
    v = pd.read_csv("results/VAL_points.csv").sort_values("ratio", ascending=False).head(30)
    J = [(int(r.design), float(r.a), s) for _, r in v.iterrows() for s in range(3)]
    with mp.Pool(2) as pool:
        df = pd.DataFrame(pool.map(_job, J, chunksize=4))
    g = df.groupby(["design", "a"]).agg(thr=("thr", "mean"), pred=("pred", "mean")).reset_index()
    g["ratio_156"] = g.thr / g.pred
    g = g.merge(v[["design", "a", "ratio"]], on=["design", "a"])
    out = dict(n=len(g), ratio_52_mean=float(g.ratio.mean()), ratio_156_mean=float(g.ratio_156.mean()),
               ratio_52_max=float(g.ratio.max()), ratio_156_max=float(g.ratio_156.max()),
               share_156_above_1=float((g.ratio_156 > 1).mean()))
    g.to_csv("results/HOR_points.csv", index=False)
    json.dump(out, open("results/HOR_summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
