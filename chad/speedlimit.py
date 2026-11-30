"""Closed-form delivery speed limit for agent-assisted teams (XP 2027 version, v2).

Notation (per accepted change, human hours; review rounds do not grow with a, i.e. delta = 0):
    c_I  = s_I0 * k_I               implementation hours at a = 1 (incl. expected rework, prerequisites)
    c_Q  = s_Q0 * k_Q * (1 - eta)   human review hours at a = 1 after AI-verified share eta
    g(a) = 1 + gamma (a - 1)        growth of review effort per change (linear coupling)
    H_E, H_Q                        weekly engineer and QA hours; H = H_E + H_Q
    U    = min(C_P, C_R)            discovery / release ceiling, changes per week
    h                               share of changes that only QA may review

Delivery ceiling: T(a) = min(U, T_I(a), T_pool(a), T_QA(a)) with
    T_I(a)    = H_E a / c_I                       (increasing in a)
    T_pool(a) = H / (c_I / a + c_Q g(a))          (unimodal in a, peak at a* = sqrt(c_I / (gamma c_Q)))
    T_QA(a)   = H_Q / (h c_QH g(a))               (decreasing in a when gamma > 0; c_QH excludes
                                                   prerequisite reviews, which are never high-risk)

Saturation set S = {a >= 1 : T(a) = U} is an interval [a_lo, a_hi] (possibly empty):
    a_lo = max(1, a_I, r_1),   a_hi = min(r_2, a_QA)
    a_I  = U c_I / H_E
    r_1, r_2 = roots of  gamma c_Q a^2 - B a + c_I = 0,  B = H / U - c_Q (1 - gamma)
    a_QA = 1 + (H_Q / (h c_QH U) - 1) / gamma     (infinite when gamma = 0)
Below a_lo agent speed still raises delivery; inside S discovery/release binds and faster agents add
nothing; above a_hi review (pooled or QA-exclusive) binds again and delivery falls.
If S is empty the team is review-bound; the delivery-maximising speed-up is the argmax of the minimum
of the three core terms, found among a* and the pairwise crossing points.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .sim import H_WEEK, Params

INF = float("inf")


@dataclass
class Limit:
    saturable: bool
    a_lo: float | None        # onset of saturation (usable speed limit)
    a_hi: float | None        # end of the plateau (review binds again beyond it)
    binding: str              # discovery | release (if saturable) else the binding core term
    ceiling: float            # maximum deliverable changes/week
    a_best: float             # delivery-maximising speed-up (a_lo if saturable)
    a_star: float | None      # peak of the pooled term only
    U: float
    budget: float
    terms: dict               # thresholds and roots


def inputs(p: Params, overhead: float = 0.05):
    if p.delta != 0.0:
        raise ValueError("closed form assumes review rounds do not grow (delta = 0)")
    eff = H_WEEK * (1 - overhead)
    fp = p.r0
    extra = fp / (1 - fp)
    k_I = (1 + extra * p.rework_I) * (1 + p.dep * p.prereq_I)
    k_Q = (1 + extra * p.rework_Q) * (1 + p.dep * p.prereq_Q)
    # QA-exclusive work covers high-risk changes only; prerequisite changes are never high-risk,
    # so the QA term excludes the prerequisite factor (1 + dep * prereq_Q).
    c_QH = p.s_Q0 * (1 + extra * p.rework_Q) * (1 - p.eta)
    return dict(c_I=p.s_I0 * k_I, c_Q=p.s_Q0 * k_Q * (1 - p.eta), c_QH=c_QH, H_E=p.n_eng * eff, H_QA=p.n_qa * eff,
                C_P=p.n_pm * eff / p.s_P, C_R=p.n_rel * eff / p.s_R, gamma=p.gamma, h=p.high_risk)


def core_terms(x, a: float) -> dict:
    g = 1 + x["gamma"] * (a - 1)
    H = x["H_E"] + x["H_QA"]
    return {"implementation": x["H_E"] * a / x["c_I"],
            "pooled review": H / (x["c_I"] / a + x["c_Q"] * g),
            "QA-exclusive review": x["H_QA"] / (x["h"] * x["c_QH"] * g) if x["h"] > 0 else INF}


def ceiling(x, a: float) -> float:
    return min(x["C_P"], x["C_R"], *core_terms(x, a).values())


def speed_limit(p: Params, overhead: float = 0.05) -> Limit:
    x = inputs(p, overhead)
    U = min(x["C_P"], x["C_R"])
    up = "discovery" if x["C_P"] <= x["C_R"] else "release"
    H = x["H_E"] + x["H_QA"]
    b = H / U
    g, cI, cQ = x["gamma"], x["c_I"], x["c_Q"]
    A, B, C = g * cQ, b - cQ * (1 - g), cI
    a_I = U * cI / x["H_E"]
    # pooled-term roots
    if A == 0:
        r1, r2 = (C / B, INF) if B > 0 else (INF, -INF)
    else:
        D = B * B - 4 * A * C
        r1, r2 = ((B - math.sqrt(D)) / (2 * A), (B + math.sqrt(D)) / (2 * A)) if (B > 0 and D >= 0) else (INF, -INF)
    # QA-exclusive threshold
    if x["h"] == 0:
        a_QA = INF
    else:
        ratio = x["H_QA"] / (x["h"] * x["c_QH"] * U)
        a_QA = INF if g == 0 and ratio >= 1 else (-INF if ratio < 1 else 1 + (ratio - 1) / g)
    a_lo, a_hi = max(1.0, a_I, r1), min(r2, a_QA)
    a_star = math.sqrt(C / A) if A > 0 else None
    terms = dict(a_I=a_I, r1=r1, r2=r2, a_QA=a_QA)
    if a_lo <= a_hi:
        return Limit(True, a_lo, a_hi, up, U, a_lo, a_star, U, b, terms)
    # review-bound: maximise min of core terms on a >= 1 (exact via candidates, then grid check)
    cands = [1.0] + ([a_star] if a_star else [])
    if A == 0 and x["h"] > 0:
        # gamma = 0: T_QA is constant; if it lies below the pooled asymptote H/c_Q the optimum
        # T_QA is attained at the finite speed-up a_0 (Corollary 1(ii)) and held for all a >= a_0
        T_QA = x["H_QA"] / (x["h"] * x["c_QH"])
        if T_QA < H / cQ:
            cands.append(max(1.0, T_QA * cI / x["H_E"], cI / (H / T_QA - cQ)))
    for lo, hi in [(1.0, 60.0)]:
        grid = [lo + i * (hi - lo) / 6000 for i in range(6001)]
        cands += grid
    best = max(cands, key=lambda a: min(core_terms(x, a).values()))
    ct = core_terms(x, best)
    bind = min(ct, key=ct.get)
    return Limit(False, None, None, bind, min(ct.values()), best, a_star, U, b, terms)


def review_shares(p: Params, a: float, rate: float | None = None, overhead: float = 0.05) -> dict:
    """Review shares when delivering `rate` changes/week at speed-up a (default: the ceiling).
    QA reviews first (QA reviews only); engineers cover the remaining review hours."""
    x = inputs(p, overhead)
    T = ceiling(x, a) if rate is None else rate
    gq = 1 + x["gamma"] * (a - 1)
    rev = T * x["c_Q"] * gq
    impl = T * x["c_I"] / a
    eng_rev = max(0.0, rev - x["H_QA"])
    return {"rate": T, "review_hours": rev, "impl_hours": impl,
            "pooled_review_share": rev / (rev + impl),
            "eng_review_hours": eng_rev,
            "eng_review_share_of_busy": eng_rev / (eng_rev + impl) if eng_rev + impl > 0 else 0.0,
            "eng_review_share_of_available": eng_rev / x["H_E"],
            "eng_utilisation": (eng_rev + impl) / x["H_E"]}


# ------------------------------------------------------------------ general coupling forms
def ceiling_general(p: Params, a: float, overhead: float = 0.05) -> dict:
    """Delivery terms for any coupling form in Params.gamma_form (linear | convex | saturating).
    Uses the simulator's own review multiplier, so (1 - eta) and the coupling form match exactly."""
    x = inputs(p, overhead)
    g = p.review_mult(a) / max(1e-12, (1 - p.eta))          # coupling factor g(a) without eta
    H = x["H_E"] + x["H_QA"]
    t = {"U": min(x["C_P"], x["C_R"]), "implementation": x["H_E"] * a / x["c_I"],
         "pooled review": H / (x["c_I"] / a + x["c_Q"] * g),
         "QA-exclusive review": x["H_QA"] / (x["h"] * x["c_QH"] * g) if x["h"] > 0 else INF}
    t["T"] = min(t.values())
    return t


def speed_limit_numeric(p: Params, a_max: float = 40.0, step: float = 0.005, tol: float = 1e-9) -> dict:
    """Saturation interval and best speed-up found on a fine grid, for any coupling form.
    For linear coupling this reproduces Proposition 2 to within the grid step."""
    grid = [1 + i * step for i in range(int((a_max - 1) / step) + 1)]
    T = [ceiling_general(p, a)["T"] for a in grid]
    U = ceiling_general(p, 1.0)["U"]
    sat = [a for a, t in zip(grid, T) if t >= U * (1 - tol)]
    i_best = max(range(len(T)), key=lambda i: T[i])
    out = {"U": U, "saturable": bool(sat), "a_lo": sat[0] if sat else None,
           "a_hi": (sat[-1] if sat and sat[-1] < a_max - step else INF) if sat else None,
           "a_best": grid[i_best], "T_best": T[i_best],
           "best_at_boundary": i_best == 0 or i_best == len(T) - 1}
    return out

