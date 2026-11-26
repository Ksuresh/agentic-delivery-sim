"""Verification tests: conservation, governance rules, review capability, limiting cases,
fluid model against an LP solver, reproducibility and common random numbers."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import linprog

from chad.sim import (H_WEEK, POLICIES, Params, Sim, fluid_capacities, fluid_pooled, run_one,
                      work_per_item)

STEP = ("step", 1.0, 2.5, 13)


def _run(pol, p, seed):
    return run_one(p, pol, seed, static_n=2 if pol == "dedicated" else None)


@pytest.mark.parametrize("cap", ["full", "partial", "restricted"])
@pytest.mark.parametrize("pol", POLICIES)
def test_conservation_and_governance(pol, cap):
    p = Params(accel=STEP, dep=0.3, review_cap=cap)
    _, s = _run(pol, p, 3)
    started = [it for it in s.items if it.t_p is not None]
    released = [it for it in s.items if it.t_ready is not None]
    assert len(released) == len(s.released) > 0
    assert len({it.id for it in s.released}) == len(s.released)        # no double release
    assert sum(s.wip) == len(started) - len(released)                  # WIP accounting
    byid = {w.id: w for w in s.workers}
    for iid, author, rid, role, risk, comp in s.review_log:
        w = byid[rid]
        assert rid != author                                            # no self-review
        if risk:
            assert role == "qa"                                         # high risk -> QA only
        if role in ("eng", "x"):
            assert w.can_review                                         # capability respected
            assert w.comps is None or comp in w.comps
    for it in released:
        assert it.t_ready >= it.t_p >= it.arr - 1e-9                    # causality
        assert it.visits >= 1 and it.t_q_pass is not None               # every release reviewed


@pytest.mark.parametrize("pol", POLICIES)
def test_reproducible(pol):
    p = Params(accel=STEP)
    a, _ = _run(pol, p, 11)
    b, _ = _run(pol, p, 11)
    assert a == b


def test_common_random_numbers_across_structures():
    p = Params()
    sims = [Sim(p, pol, 5) for pol in ("flow", "pods", "xpods", "scrum")]
    for s in sims[1:]:
        assert [i.arr for i in s.items] == [i.arr for i in sims[0].items]
        assert all(np.allclose(x.m, y.m) and x.comp == y.comp and x.risk == y.risk
                   for x, y in zip(s.items, sims[0].items))


@pytest.mark.parametrize("a,n", [(1.0, 0), (1.5, 1), (2.5, 2), (4.0, 3)])
def test_deterministic_limit_matches_fluid(a, n):
    p = Params(accel=("const", a), cv=0.02, r0=0.0, delta=0.0, dep=0.0, demand=40,
               weeks=60, warmup=10, wip_cap=80, high_risk=0.0)
    out, _ = run_one(p, "dedicated", 1, static_n=n)
    ceiling = min(fluid_capacities(p, a, n).values())
    assert abs(out["throughput"] - ceiling) / ceiling < 0.04


def _lp(p, a, ov=0.05):
    eff = H_WEEK * (1 - ov)
    WI, WQ = work_per_item(p, a)
    HE, HQA, pi = p.n_eng * eff, p.n_qa * eff, p.high_risk
    A = [[WI, -1, 0, 0], [WQ, 0, -1, -1], [pi * WQ, 0, 0, -1], [0, 1, 1, 0], [0, 0, 0, 1]]
    r = linprog([-1, 0, 0, 0], A_ub=A, b_ub=[0, 0, 0, HE, HQA], bounds=[(0, None)] * 4)
    return min(-r.fun, p.n_pm * eff / p.s_P, p.n_rel * eff / p.s_R)


@pytest.mark.parametrize("g", [0.0, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("a", [0.75, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0])
def test_pooled_closed_form_equals_lp(a, g):
    p = Params(gamma=g, n_pm=6, n_rel=3)
    assert abs(fluid_pooled(p, a)[0] - _lp(p, a)) < 1e-6


@pytest.mark.parametrize("form", ["linear", "convex", "saturating"])
def test_review_forms_neutral_at_a1(form):
    p = Params(gamma=0.7, gamma_form=form)
    assert p.review_mult(1.0) == pytest.approx(1.0)
    assert p.review_mult(2.0) > 1.0


def test_agent_cost_zero_without_acceleration():
    p = Params(agent_cost=5.0)
    o, _ = run_one(p, "flow", 2)
    human = p.headcount() * H_WEEK * (p.weeks - p.warmup)
    rel = o["throughput"] * (p.weeks - p.warmup)
    assert o["cost_per_change"] == pytest.approx(human / rel)


def test_scrum_continuous_release_not_batched():
    p = Params(accel=STEP)
    _, s = run_one(p, "scrum_cr", 4)
    gaps = [it.t_ready - it.t_q_pass for it in s.released]
    assert np.median(gaps) < 2 * H_WEEK / 4     # released well before the next sprint boundary


def test_acceleration_one_ignores_gamma():
    p0, p1 = Params(gamma=0.0), Params(gamma=0.9)
    assert run_one(p0, "flow", 2)[0] == run_one(p1, "flow", 2)[0]
