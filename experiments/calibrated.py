"""Calibration against published field evidence (EASE 2027 version).

Pre-adoption baseline: a = 1, eta = 0 (no AI review). Post-adoption: a = a1 with review
coupling gamma, rounds growth delta and AI-verified share eta. For each post configuration we
compute post/pre ratios of four observable quantities and compare them with the targets
reported by He et al. (arXiv:2607.01904) and the field pattern of Demirer et al.:

  P1  PRs per engineer (implementation visits)        target 1.46-2.09x
  P2  review hours per active reviewer                target ~2.0x (pool grew ~1.5x)
  P3  review-phase time per change (queue + rounds)   target ~1.1-1.4x (+20% review lead)
  P4  delivered changes grow less than PRs            target thr_ratio < PR ratio

Usage: python -m experiments.calibrated [reps]
"""
import itertools
import multiprocessing as mp
import sys

import pandas as pd

from chad.sim import Params, run_one

BASE = dict(demand=40, wip_cap=30)
POLICIES = ["fixed", "flow"]
A1 = [1.5, 2.0, 2.5]
GAMMA = [0.0, 0.1, 0.2, 0.3, 0.5]
ETA = [0.0, 0.2, 0.4]
DELTA = [0.0, 0.05]
SEED0 = 910_000


def observe(out, p):
    span = p.weeks - p.warmup
    q_hours_wk = out["review_hours_per_change"] * out["throughput"]
    reviewers = out["reviewer_fraction"] * p.n_eng + p.n_qa
    return {
        "pr": out["impl_rate"],
        "thr": out["throughput"],
        "rev_load": q_hours_wk / max(1e-9, reviewers),
        "reviewers": reviewers,
        "review_time": out["wait_Q"] + out["merge_time"],
        "lead": out["lead_rmean"],
        "span": span,
    }


def _job(args):
    tag, kw, pol, seed = args
    p = Params(**{**BASE, **kw})
    out, _ = run_one(p, pol, seed)
    return {**tag, "policy": pol, "seed": seed, **observe(out, p)}


def jobs(reps):
    J = []
    for pol, s in itertools.product(POLICIES, range(reps)):
        J.append(({"phase": "pre", "a1": 1.0, "gamma": 0.0, "eta": 0.0, "delta": 0.0},
                  dict(accel=("const", 1.0), gamma=0.0, eta=0.0, delta=0.0), pol, SEED0 + s))
    for a1, g, e, d, pol, s in itertools.product(A1, GAMMA, ETA, DELTA, POLICIES, range(reps)):
        J.append(({"phase": "post", "a1": a1, "gamma": g, "eta": e, "delta": d},
                  dict(accel=("const", a1), gamma=g, eta=e, delta=d), pol, SEED0 + s))
    return J


def summarise(df):
    pre = df[df.phase == "pre"].groupby("policy")[["pr", "thr", "rev_load", "reviewers", "review_time",
                                                     "lead"]].mean()
    post = df[df.phase == "post"].groupby(["policy", "a1", "gamma", "eta", "delta"])[
        ["pr", "thr", "rev_load", "reviewers", "review_time", "lead"]].mean().reset_index()
    for c in ["pr", "thr", "rev_load", "reviewers", "review_time", "lead"]:
        post[c + "_x"] = post.apply(lambda r: r[c] / pre.loc[r.policy, c], axis=1)
    post["P1"] = post.pr_x.between(1.46, 2.09)
    post["P2"] = post.rev_load_x.between(1.6, 2.4)
    post["P3"] = post.review_time_x.between(1.1, 1.4)
    post["P4"] = post.thr_x < post.pr_x
    post["n_match"] = post[["P1", "P2", "P3", "P4"]].sum(axis=1)
    return pre, post


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    J = jobs(reps)
    with mp.Pool(2) as pool:
        rows = pool.map(_job, J, chunksize=20)
    df = pd.DataFrame(rows)
    df.to_csv("results/CAL_runs.csv", index=False)
    pre, post = summarise(df)
    post.to_csv("results/CAL_summary.csv", index=False)
    print(pre.round(3))
    cols = ["policy", "a1", "gamma", "eta", "delta", "pr_x", "thr_x", "rev_load_x", "reviewers_x",
            "review_time_x", "n_match"]
    print(post.sort_values("n_match", ascending=False)[cols].head(25).round(2).to_string(index=False))
    print("\nconfigs matching all four:", int((post.n_match == 4).sum()), "of", len(post))


if __name__ == "__main__":
    main()
