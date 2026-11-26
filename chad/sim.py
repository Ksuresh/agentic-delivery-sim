"""Discrete-event simulator of a human-agent software delivery system (v1.1).

Stages: P (discovery / acceptance definition), I (implementation, human supervision of agents),
Q (independent review / verification), R (release authorisation). Time unit: working hours;
one week = 40 working hours.

Design choices (paper Sec. 6):
* Every item's random attributes are drawn from a seed that does not depend on the policy or on
  team structure (pods are assigned from a pre-drawn uniform), so all policies are compared with
  common random numbers.
* Net implementation acceleration a(t) divides human implementation time; it is read when work
  starts.
* Review coupling: review effort per visit is s_Q0 * (1 - eta) * g(a), with g linear, convex or
  saturating in a; the review-failure (rework) probability rises with a.
* Governance invariants, identical for every policy: nobody reviews their own change; high-risk
  changes are reviewed only by QA specialists; every change passes release authorisation.
* Review capability: engineers may review everything ("full"), only half of the components
  ("partial"), or only a senior subset may review ("restricted").
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

H_WEEK = 40.0


# --------------------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Params:
    weeks: int = 52
    warmup: int = 6
    demand: float = 16.0            # arrivals per week into the product backlog
    n_pm: int = 2
    n_eng: int = 8
    n_qa: int = 2
    n_rel: int = 1
    s_P: float = 80.0 / 15.0        # mean human hours per visit at a = 1, by stage
    s_I0: float = 32.0
    s_Q0: float = 80.0 / 13.0
    s_R: float = 40.0 / 18.0
    cv: float = 0.5                 # coefficient of variation of service times
    gamma: float = 0.25             # review coupling
    gamma_form: str = "linear"      # linear | convex | saturating
    eta: float = 0.0                # share of review effort removed by AI-assisted verification
    r0: float = 0.15                # review failure probability at a = 1
    delta: float = 0.05             # growth of failure probability per unit of a
    r_max: float = 0.5
    rework_I: float = 0.30          # rework visit size, fraction of first visit
    rework_Q: float = 0.50
    dep: float = 0.15               # probability an item needs a prerequisite change
    prereq_I: float = 0.30
    prereq_Q: float = 0.50
    pod_sync: float = 2.0           # coordination hours per cross-pod prerequisite
    high_risk: float = 0.30
    wip_cap: int = 30               # CONWIP limit on items in delivery
    accel: tuple = ("const", 1.0)   # ("const", a) | ("step", a0, a1, week) | ("ramp", a0, a1)
    switch_cost: float = 4.0        # hours lost by an engineer moved between roles
    n_pods: int = 0                 # 0 = automatic (two engineers per pod)
    n_comp: int = 4                 # code components (for partial review capability)
    review_cap: str = "full"        # full | partial | restricted
    xpen: float = 1.5               # time multiplier for work outside one's primary skill (2-person pods)
    agent_cost: float = 0.0         # hour-equivalents per implementation visit per unit of (a - 1)
    demand_spike: tuple = ()        # (week_from, week_to, multiplier): temporary change in arrival rate

    def a(self, t_hours: float) -> float:
        kind = self.accel[0]
        w = t_hours / H_WEEK
        if kind == "const":
            return self.accel[1]
        if kind == "step":
            _, a0, a1, wk = self.accel
            return a0 if w < wk else a1
        if kind == "ramp":
            _, a0, a1 = self.accel
            return a0 + (a1 - a0) * min(1.0, max(0.0, w / self.weeks))
        raise ValueError(kind)

    def fail_p(self, a: float) -> float:
        return min(self.r_max, max(0.0, self.r0 + self.delta * (a - 1.0)))

    def review_mult(self, a: float) -> float:
        x = a - 1.0
        if self.gamma_form == "linear":
            g = 1.0 + self.gamma * x
        elif self.gamma_form == "convex":       # equals the linear form at a = 2.5
            g = 1.0 + self.gamma * x * abs(x) / 1.5
        elif self.gamma_form == "saturating":   # same slope at a = 1, bounded by 1 + 1.5 gamma
            g = 1.0 + self.gamma * 1.5 * (1.0 - math.exp(-x / 1.5))
        else:
            raise ValueError(self.gamma_form)
        return max(0.1, (1.0 - self.eta) * g)

    def headcount(self) -> int:
        return self.n_pm + self.n_eng + self.n_qa + self.n_rel


def make_team(n_total: int, eng_per_pm: float):
    """Team of n_total people: ~15 % QA, ~7 % release, rest split product:engineering by ratio."""
    n_qa = max(1, round(0.15 * n_total))
    n_rel = max(1, round(0.07 * n_total))
    rest = max(2, n_total - n_qa - n_rel)
    n_pm = max(1, round(rest / (1 + eng_per_pm)))
    n_eng = max(2, rest - n_pm)
    return dict(n_pm=n_pm, n_eng=n_eng, n_qa=n_qa, n_rel=n_rel)


OVERHEAD = {"dedicated": 0.05, "fixed": 0.05, "flow": 0.05, "static": 0.05, "adaptive": 0.05,
            "adaptive_swarm": 0.05, "scrum": 0.10, "scrum_cr": 0.10, "pods": 0.04, "xpods": 0.04}
POLICIES = list(OVERHEAD)


# --------------------------------------------------------------------------------------------
# Work items (common random numbers: draw order never depends on the policy)
# --------------------------------------------------------------------------------------------
class Item:
    __slots__ = ("id", "arr", "upod", "udep", "pod", "dep_pod", "comp", "risk", "m", "u", "ui",
                 "dep", "t_p", "t_ready", "author", "a_impl", "blocked", "visits", "t_q_first",
                 "t_q_pass", "wait", "is_prereq", "parent")

    def __init__(self, iid, arr, rng, p: Params):
        self.id = iid
        self.arr = arr
        self.upod = rng.random()
        self.risk = rng.random() < p.high_risk
        sig = math.sqrt(math.log(1 + p.cv ** 2))
        self.m = rng.lognormal(-sig ** 2 / 2, sig, size=4)   # P, I, Q, R multipliers, mean 1
        self.u = rng.random(12)                                # review outcome draws
        self.dep = rng.random() < p.dep
        self.udep = rng.random()
        self.comp = int(rng.random() * p.n_comp)
        self.ui = 0
        self.pod = 0
        self.dep_pod = 0
        self.t_p = None
        self.t_ready = None
        self.author = None
        self.a_impl = 1.0
        self.blocked = False
        self.visits = 0
        self.t_q_first = None
        self.t_q_pass = None
        self.wait = {"I": 0.0, "Q": 0.0, "R": 0.0}
        self.is_prereq = False
        self.parent = None


def make_items(p: Params, seed: int):
    rng = np.random.default_rng(seed)
    horizon = p.weeks * H_WEEK
    rate = p.demand / H_WEEK
    t, items = 0.0, []
    for _ in range(int(p.demand)):               # initial backlog so the system starts loaded
        items.append(Item(len(items), 0.0, rng, p))
    if not p.demand_spike:
        while True:
            t += rng.exponential(1.0 / rate)
            if t >= horizon:
                break
            items.append(Item(len(items), t, rng, p))
        return items
    w0, w1, mult = p.demand_spike                 # non-homogeneous Poisson arrivals by thinning
    rmax = rate * max(1.0, mult)
    while True:
        t += rng.exponential(1.0 / rmax)
        if t >= horizon:
            break
        r_t = rate * (mult if w0 * H_WEEK <= t < w1 * H_WEEK else 1.0)
        if rng.random() < r_t / rmax:
            items.append(Item(len(items), t, rng, p))
    return items


# --------------------------------------------------------------------------------------------
# Tasks and workers
# --------------------------------------------------------------------------------------------
class Task:
    """For implementation tasks `hours` holds human effort at a = 1 (before overhead); the
    duration is computed when work starts, with the acceleration in force at that time."""
    __slots__ = ("kind", "item", "hours", "sub", "team", "t_enq", "extra", "a")

    def __init__(self, kind, item, hours, sub, team, t_enq, extra=0.0):
        self.kind, self.item, self.hours, self.sub, self.team, self.t_enq = kind, item, hours, sub, team, t_enq
        self.extra = extra
        self.a = 0.0


class Worker:
    __slots__ = ("id", "role", "teams", "mode", "busy", "pending_switch", "hours", "can_review",
                 "comps", "mult", "origin")

    def __init__(self, wid, role, teams, mode=None, origin=None):
        self.id, self.role, self.teams, self.mode = wid, role, teams, mode
        self.origin = origin or role
        self.busy = False
        self.pending_switch = 0.0
        self.hours = {"P": 0.0, "I": 0.0, "Q": 0.0, "R": 0.0, "sw": 0.0}
        self.can_review = role in ("qa", "eng", "x")
        self.comps = None          # None = every component
        self.mult = {}


# --------------------------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------------------------
class Sim:
    def __init__(self, p: Params, policy: str, seed: int, static_n: int | None = None,
                 k_persist: int = 2, theta: float = 0.05, qlimit: int = 6, window: int = 2,
                 overhead: float | None = None):
        assert policy in OVERHEAD, policy
        self.p, self.policy, self.seed = p, policy, seed
        self.k_persist, self.theta, self.qlimit, self.window = k_persist, theta, qlimit, window
        self.ov = OVERHEAD[policy] if overhead is None else overhead
        self.items = make_items(p, seed)
        self.t, self.ev, self.seq = 0.0, [], 0
        self.scrum = policy in ("scrum", "scrum_cr")
        self.workers, wid = [], 0

        # ---- team structure
        if policy == "pods":
            T = p.n_pods if p.n_pods > 0 else max(1, p.n_eng // 2)
            for k in range(p.n_pm):
                self.workers.append(Worker(wid, "pm", [j for j in range(T) if j % p.n_pm == k] or [k % T])); wid += 1
            for i in range(p.n_eng):                          # engineers round-robin over pods
                self.workers.append(Worker(wid, "eng", [i % T], "I")); wid += 1
        elif policy == "xpods":
            people = [("pm", i) for i in range(p.n_pm)] + [("eng", i) for i in range(p.n_eng)]
            # interleave so that product managers are spread over pods
            order = []
            pms = [x for x in people if x[0] == "pm"]
            engs = [x for x in people if x[0] == "eng"]
            while pms or engs:
                if pms:
                    order.append(pms.pop(0))
                if engs:
                    order.append(engs.pop(0))
            T = max(1, len(order) // 2)
            for i, (orig, _) in enumerate(order):
                w = Worker(wid, "x", [min(i // 2, T - 1)], "I", origin=orig); wid += 1
                w.mult = {"I": p.xpen} if orig == "pm" else {"P": p.xpen}
                self.workers.append(w)
        else:
            T = 1
            for _ in range(p.n_pm):
                self.workers.append(Worker(wid, "pm", [0])); wid += 1
            for _ in range(p.n_eng):
                self.workers.append(Worker(wid, "eng", [0], "I")); wid += 1
        for _ in range(p.n_qa):
            self.workers.append(Worker(wid, "qa", list(range(T)))); wid += 1
        for _ in range(p.n_rel):
            self.workers.append(Worker(wid, "rel", list(range(T)))); wid += 1
        self.nteams = T

        # ---- review capability (identical rule for every policy)
        revs = [w for w in self.workers if w.role in ("eng", "x")]
        if p.review_cap == "partial":
            for i, w in enumerate(revs):
                w.comps = {i % p.n_comp, (i + 1) % p.n_comp}
        elif p.review_cap == "restricted":
            n_sen = max(1, round(len(revs) / 4))
            for i, w in enumerate(revs):
                w.can_review = i < n_sen
        self.engs = [w for w in self.workers if w.role == "eng"]
        self.engs.sort(key=lambda w: (not w.can_review, w.id))      # eligible reviewers first
        self.n_rev_eligible = sum(1 for w in self.engs if w.can_review)

        # ---- pods / items
        for it in self.items:
            it.pod = min(int(it.upod * T), T - 1)
            others = [k for k in range(T) if k != it.pod] or [it.pod]
            it.dep_pod = others[min(int(it.udep * len(others)), len(others) - 1)]
        self.backlog = [deque() for _ in range(T)]
        self.Iq_pri = [deque() for _ in range(T)]
        self.Iq_new = [deque() for _ in range(T)]
        self.Qq = [[] for _ in range(T)]
        self.Rq = deque()
        self.wip = [0] * T
        self.cap = [p.wip_cap] if T == 1 else [max(2, p.wip_cap // T)] * T

        # ---- allocation and policy state
        self.n_q = 0
        self.review_log = []
        if policy in ("static", "dedicated") and static_n is not None:
            self.set_nq(static_n, charge=False)
        self.pending, self.pending_count, self.alloc_log = None, 0, []
        self.sprint_len = 2 * H_WEEK
        self.refined = deque()
        self.committed_left = 0
        self.forecast = max(4, int(round(2 * min(p.demand, 0.6 * p.n_eng * H_WEEK / p.s_I0))))
        self.sprint_released, self.sprint_batch, self.sprint_count, self._hist = [], [], 0, []

        # ---- telemetry: (t_end, stage, sub, hours, failed, origin, a_at_start, worker_id)
        self.week_log, self.tele, self.released = [], [], []
        for it in self.items:
            self.push(it.arr, self.on_arrival, it)
        for w in range(1, p.weeks + 1):
            self.push(w * H_WEEK - 1e-6, self.on_week, w)
        if self.scrum:
            k = 0
            while k * self.sprint_len < p.weeks * H_WEEK:
                self.push(k * self.sprint_len, self.on_sprint, k)
                k += 1

    # ---------------------------------------------------------------- event helpers
    def push(self, t, fn, arg):
        self.seq += 1
        heapq.heappush(self.ev, (t, self.seq, fn, arg))

    def run(self):
        horizon = self.p.weeks * H_WEEK
        while self.ev:
            t, _, fn, arg = heapq.heappop(self.ev)
            if t > horizon:
                break
            self.t = t
            fn(arg)
            self.dispatch()
        return self

    def dur(self, base):
        return base / (1.0 - self.ov)

    # ---------------------------------------------------------------- allocation
    def max_nq(self):
        return max(0, min(self.n_rev_eligible, self.p.n_eng - 2))

    def set_nq(self, n, charge=True):
        if self.policy in ("pods", "xpods"):
            return
        n = max(0, min(n, self.max_nq()))
        for i, w in enumerate(self.engs):
            new_mode = "Q" if i < n else "I"
            if w.mode != new_mode:
                w.mode = new_mode
                if charge:
                    w.pending_switch += self.p.switch_cost
        self.n_q = n

    # ---------------------------------------------------------------- events
    def on_arrival(self, it):
        self.backlog[it.pod if self.nteams > 1 else 0].append(it)

    def on_sprint(self, k):
        if k > 0:
            self.sprint_count += 1
            self._hist = (self._hist + [len(self.sprint_released)])[-3:]
            if self.sprint_count >= 2:   # "yesterday's weather" after two sprints of history
                self.forecast = max(4, int(round(np.mean(self._hist))))
            if self.policy == "scrum":   # batch release of items that passed review this sprint
                for it in self.sprint_batch:
                    self.Rq.append(Task("R", it, self.dur(self.p.s_R * it.m[3]), "new", 0, self.t))
            self.sprint_released = []
        self.sprint_batch = []
        unfinished = self.committed_left
        started = 0
        for _ in range(max(0, self.forecast - unfinished)):
            if not self.refined:
                break
            self.start_impl(self.refined.popleft(), 0)
            started += 1
        self.committed_left = unfinished + started

    def on_week(self, w):
        p = self.p
        self.week_log.append({"week": w, "a": p.a(self.t), "n_q": self.n_q,
                              "Qq": sum(len(q) for q in self.Qq),
                              "Iq": sum(len(a) + len(b) for a, b in zip(self.Iq_pri, self.Iq_new)),
                              "Rq": len(self.Rq), "backlog": sum(len(b) for b in self.backlog),
                              "wip": sum(self.wip), "released": len(self.released)})
        if self.policy in ("adaptive", "adaptive_swarm"):
            self.adapt(w)

    # ---------------------------------------------------------------- CHAD adaptive policy
    def estimates(self, w):
        lo = (w - self.window) * H_WEEK
        rec = [r for r in self.tele if r[0] >= lo]
        p = self.p

        def mean(stage, sub):
            xs = [r[3] for r in rec if r[1] == stage and r[2] == sub]
            return (float(np.mean(xs)), len(xs)) if xs else (None, 0)
        sI, nI = mean("I", "new")
        sIr, _ = mean("I", "rework")
        sQ, nQ = mean("Q", "new")
        sQr, _ = mean("Q", "rework")
        revs = [r for r in rec if r[1] == "Q" and r[2] in ("new", "rework")]
        fails = sum(1 for r in revs if r[4])
        rhat = (fails + 1) / (len(revs) + 2) if revs else p.r0
        if sI is None or sQ is None:
            return None
        sIr = sIr if sIr is not None else p.rework_I * sI
        sQr = sQr if sQr is not None else p.rework_Q * sQ
        extra = rhat / max(1e-6, 1 - rhat)
        pre_I = sum(r[3] for r in rec if r[1] == "I" and r[2] == "prereq")
        pre_Q = sum(r[3] for r in rec if r[1] == "Q" and r[2] == "prereq")
        WI = sI + extra * sIr + pre_I / max(1, nI)
        WQ = sQ + extra * sQr + pre_Q / max(1, nQ)
        return WI, WQ

    def predict(self, n, WI, WQ):
        p = self.p
        C_I = (p.n_eng - n) * H_WEEK / WI          # durations already include overhead
        C_Q = (p.n_qa + n) * H_WEEK / WQ
        C_QA = p.n_qa * H_WEEK / max(1e-6, WQ * p.high_risk)
        return min(C_I, C_Q, C_QA), {"I": C_I, "Q": C_Q}

    def adapt(self, w):
        """Weekly CHAD step (rule (7)): score each feasible reviewer allocation by the throughput it
        sustains while clearing the review backlog within tau weeks; switch after k confirmations."""
        est = self.estimates(w)
        if est is None:
            return
        WI, WQ = est
        rq = sum(len(q) for q in self.Qq)
        tau = 2.0
        cand = range(0, self.max_nq() + 1)

        def score(n):
            base, caps = self.predict(n, WI, WQ)
            return min(base, caps["I"], caps["Q"] - rq / tau)
        scores = {n: score(n) for n in cand}
        best = max(cand, key=lambda n: (round(scores[n], 6), -abs(n - self.n_q)))
        cur = scores[self.n_q]
        caps = self.predict(self.n_q, WI, WQ)[1]
        binding = "I" if caps["I"] < caps["Q"] - rq / tau else "Q"
        if best != self.n_q and scores[best] - cur >= self.theta * max(abs(cur), 1e-6):
            if self.pending == best:
                self.pending_count += 1
            else:
                self.pending, self.pending_count = best, 1
            if self.pending_count >= self.k_persist:
                self.set_nq(best)
                self.pending, self.pending_count = None, 0
        else:
            self.pending, self.pending_count = None, 0
        self.alloc_log.append({"week": w, "n_q": self.n_q, "best": best, "WI": WI, "WQ": WQ,
                               "binding": binding, "rq": rq})

    # ---------------------------------------------------------------- flow helpers
    def start_impl(self, it, team):
        """Item finished discovery: create a prerequisite change if needed, then queue implementation."""
        p = self.p
        if it.dep:
            pre = Item.__new__(Item)
            pre.id, pre.arr, pre.risk, pre.m, pre.comp = -it.id - 1, self.t, False, it.m.copy(), it.comp
            pre.u, pre.ui, pre.dep, pre.t_p, pre.t_ready = it.u[::-1].copy(), 0, False, self.t, None
            pre.author, pre.blocked, pre.visits, pre.t_q_first, pre.t_q_pass = None, False, 0, None, None
            pre.wait, pre.is_prereq, pre.parent = {"I": 0, "Q": 0, "R": 0}, True, it
            pre.pod = it.dep_pod if self.nteams > 1 else 0
            pre.dep_pod, pre.upod, pre.udep, pre.a_impl = pre.pod, 0.0, 0.0, p.a(self.t)
            self.Iq_pri[pre.pod].append(Task("I", pre, p.prereq_I * p.s_I0 * it.m[1], "prereq", pre.pod,
                                             self.t, extra=(p.pod_sync if self.nteams > 1 else 0.0)))
            it.blocked = True
        else:
            self.Iq_new[team].append(Task("I", it, p.s_I0 * it.m[1], "new", team, self.t))

    def finish(self, w, task):
        p = self.p
        it = task.item
        stage = task.kind
        failed = False
        if stage == "P":
            if self.scrum:
                self.refined.append(it)
            else:
                self.start_impl(it, task.team)
        elif stage == "I":
            if task.sub in ("new", "prereq") and it.author is None:
                it.author = w.id
            sub = "prereq" if it.is_prereq else ("rework" if it.visits > 0 else "new")
            base = (p.prereq_Q if it.is_prereq else 1.0) * p.s_Q0 * it.m[2] * p.review_mult(it.a_impl)
            if it.visits > 0:
                base *= p.rework_Q
            if it.t_q_first is None:
                it.t_q_first = self.t
            self.Qq[task.team].append(Task("Q", it, self.dur(base), sub, task.team, self.t))
        elif stage == "Q":
            self.review_log.append((it.id, it.author, w.id, w.role, it.risk, it.comp))
            u = it.u[it.ui % len(it.u)]
            it.ui += 1
            it.visits += 1
            failed = u < p.fail_p(it.a_impl)
            if failed:
                base = p.rework_I * (p.prereq_I if it.is_prereq else 1.0) * p.s_I0 * it.m[1]
                self.Iq_pri[task.team].append(Task("I", it, base, "rework", task.team, self.t))
            elif it.is_prereq:
                par = it.parent
                par.blocked = False
                team = par.pod if self.nteams > 1 else 0
                self.Iq_pri[team].append(Task("I", par, p.s_I0 * par.m[1], "new", team, self.t))
            else:
                it.t_q_pass = self.t
                if self.scrum:
                    self.sprint_released.append(it)
                    self.committed_left = max(0, self.committed_left - 1)
                if self.policy == "scrum":
                    self.sprint_batch.append(it)
                else:
                    self.Rq.append(Task("R", it, self.dur(p.s_R * it.m[3]), "new", task.team, self.t))
        elif stage == "R":
            it.t_ready = self.t
            self.released.append(it)
            self.wip[it.pod if self.nteams > 1 else 0] -= 1
        self.tele.append((self.t, stage, task.sub, task.hours, failed, w.origin, task.a, w.id))

    # ---------------------------------------------------------------- dispatching
    def eligible(self, w, it):
        if it.author == w.id:
            return False
        if it.risk:
            return w.role == "qa"
        if w.role == "qa":
            return True
        if w.role in ("eng", "x"):
            return w.can_review and (w.comps is None or it.comp in w.comps)
        return False

    def take_review(self, w, teams):
        for tm in teams:
            q = self.Qq[tm]
            for i, tk in enumerate(q):
                if self.eligible(w, tk.item):
                    return q.pop(i)
        return None

    def take_impl(self, team, allow_new=True):
        if self.Iq_pri[team]:
            return self.Iq_pri[team].popleft()
        if allow_new and self.Iq_new[team]:
            return self.Iq_new[team].popleft()
        return None

    def start_discovery(self, tm):
        if self.backlog[tm] and self.wip[tm] < self.cap[tm]:
            it = self.backlog[tm].popleft()
            it.t_p = self.t
            self.wip[tm] += 1
            return Task("P", it, self.dur(self.p.s_P * it.m[0]), "new", tm, self.t)
        return None

    def choose(self, w):
        pol = self.policy
        if w.role == "rel":
            return self.Rq.popleft() if self.Rq else None
        if w.role == "qa":
            teams = list(range(self.nteams))
            for tm in teams:                       # high-risk first: only QA can take them
                q = self.Qq[tm]
                for i, tk in enumerate(q):
                    if tk.item.risk and self.eligible(w, tk.item):
                        return q.pop(i)
            return self.take_review(w, teams)
        if w.role == "pm":
            for tm in w.teams:
                if self.scrum:
                    if len(self.refined) < 2 * self.forecast and self.backlog[tm]:
                        it = self.backlog[tm].popleft()
                        it.t_p = self.t
                        self.wip[tm] += 1
                        return Task("P", it, self.dur(self.p.s_P * it.m[0]), "new", tm, self.t)
                else:
                    tk = self.start_discovery(tm)
                    if tk:
                        return tk
            return None
        tm = w.teams[0]
        if pol == "xpods":                          # finish first, then build, then discover
            return self.take_review(w, [tm]) or self.take_impl(tm) or self.start_discovery(tm)
        if pol == "pods":
            return self.take_review(w, [tm]) or self.take_impl(tm)
        if self.scrum:
            tk = self.take_impl(tm) or self.take_review(w, [tm])
            if tk is None and self.refined:         # commitment exhausted: pull in next item
                self.start_impl(self.refined.popleft(), tm)
                self.committed_left += 1
                tk = self.take_impl(tm)
            return tk
        if pol in ("flow", "adaptive_swarm"):
            if w.mode == "Q":
                return self.take_review(w, [tm]) or self.take_impl(tm)
            if len(self.Qq[tm]) >= self.qlimit:      # review WIP limit reached: swarm to finish
                return self.take_review(w, [tm]) or self.take_impl(tm, allow_new=False)
            return self.take_impl(tm) or self.take_review(w, [tm])
        if pol == "dedicated":                      # rigid roles (validation of the fluid model)
            return self.take_review(w, [tm]) if w.mode == "Q" else self.take_impl(tm)
        if w.mode == "Q":                           # fixed / static / adaptive
            return self.take_review(w, [tm]) or self.take_impl(tm)
        return self.take_impl(tm) or self.take_review(w, [tm])

    def dispatch(self):
        for w in self.workers:
            if w.busy:
                continue
            tk = self.choose(w)
            if tk is None:
                continue
            w.busy = True
            if tk.kind == "I":
                a_now = self.p.a(self.t)
                tk.a = a_now
                if tk.sub in ("new", "prereq"):
                    tk.item.a_impl = a_now
                tk.hours = self.dur(tk.hours / a_now + tk.extra)
            tk.hours *= w.mult.get(tk.kind, 1.0)
            extra = w.pending_switch
            w.pending_switch = 0.0
            w.hours[tk.kind] += tk.hours
            w.hours["sw"] += extra
            if tk.kind in ("I", "Q", "R"):
                tk.item.wait[tk.kind] += self.t - tk.t_enq
            self.push(self.t + tk.hours + extra, self._done, (w, tk))

    def _done(self, arg):
        w, tk = arg
        w.busy = False
        self.finish(w, tk)

    # ---------------------------------------------------------------- results
    def summary(self, w0: int | None = None, w1: int | None = None):
        p = self.p
        w0 = p.warmup if w0 is None else w0
        w1 = p.weeks if w1 is None else w1
        t0, t1 = w0 * H_WEEK, w1 * H_WEEK
        span = w1 - w0
        rel = [it for it in self.released if t0 <= it.t_ready < t1]
        thr = len(rel) / span
        cohort = [it for it in self.items if it.t_p is not None and t0 <= it.t_p < t1]
        done = [it for it in cohort if it.t_ready is not None]
        horizon = p.weeks * H_WEEK
        lt = np.array([(it.t_ready if it.t_ready is not None else horizon) - it.t_p for it in cohort]) / H_WEEK
        ltd = np.array([it.t_ready - it.t_p for it in done]) / H_WEEK if done else np.array([np.nan])
        win = [r for r in self.tele if t0 <= r[0] < t1]
        i_all = sum(1 for r in win if r[1] == "I")
        i_new = sum(1 for r in win if r[1] == "I" and r[2] == "new")
        q_hours = sum(r[3] for r in win if r[1] == "Q")
        eng_q = sum(r[3] for r in win if r[1] == "Q" and r[5] in ("eng", "pm"))
        eng_i = sum(r[3] for r in win if r[1] == "I" and r[5] in ("eng", "pm"))
        agent = p.agent_cost * sum(max(0.0, r[6] - 1.0) for r in win if r[1] == "I")
        merge = [it.t_q_pass - it.t_q_first for it in rel if it.t_q_pass is not None]
        # Fixed-horizon restricted mean (robustness check for censoring): only items committed early
        # enough to be followed for L weeks; each lead time is truncated at L, so every item has the
        # same restriction and complete follow-up to it.
        L = RMST_WEEKS * H_WEEK
        coh_f = [it for it in self.items if it.t_p is not None and t0 <= it.t_p < t1 - L]
        lt_f = np.array([min((it.t_ready if it.t_ready is not None else np.inf) - it.t_p, L)
                         for it in coh_f]) / H_WEEK
        arrivals = [it for it in self.items if t0 <= it.arr < t1]
        lt_arr = np.array([(it.t_ready if it.t_ready is not None else horizon) - it.arr for it in arrivals]) / H_WEEK
        wip_time = sum(max(0.0, min(it.t_ready if it.t_ready is not None else horizon, t1) - max(it.t_p, t0))
                       for it in self.items if it.t_p is not None and it.t_p < t1)
        human = p.headcount() * H_WEEK * span
        n_build = sum(1 for w in self.workers if w.origin in ("eng", "pm") and w.role != "pm")
        reviewers = {r[7] for r in win if r[1] == "Q" and r[5] in ("eng", "pm")}
        return {
            "throughput": thr,
            "lead_rmean": float(np.mean(lt)) if len(lt) else np.nan,
            "lead_rmst16": float(np.mean(lt_f)) if len(lt_f) else np.nan,
            "frac_over16": float(np.mean(lt_f >= RMST_WEEKS - 1e-9)) if len(lt_f) else np.nan,
            "lead_done_mean": float(np.nanmean(ltd)),
            "lead_p85": float(np.nanpercentile(ltd, 85)),
            "frac_done": len(done) / max(1, len(cohort)),
            "lead_arr_rmean": float(np.mean(lt_arr)) if len(lt_arr) else np.nan,   # arrival -> release-ready
            "wip_avg": wip_time / (t1 - t0),                                       # committed items in system
            "wait_I": float(np.mean([it.wait["I"] for it in done]) / H_WEEK) if done else np.nan,
            "wait_Q": float(np.mean([it.wait["Q"] for it in done]) / H_WEEK) if done else np.nan,
            "wait_R": float(np.mean([it.wait["R"] for it in done]) / H_WEEK) if done else np.nan,
            "impl_rate": i_all / span,                  # implementation visits / week (PR proxy)
            "impl_new_rate": i_new / span,
            "merge_time": float(np.mean(merge)) / H_WEEK if merge else np.nan,   # first review -> pass, weeks
            "review_hours_per_change": q_hours / max(1, len(rel)),
            "eng_review_share": eng_q / max(1e-9, eng_q + eng_i),
            "reviewer_fraction": len(reviewers) / max(1, n_build),   # builders who reviewed at least once
            "cost_per_change": (human + agent) / max(1, len(rel)),
            "switch_hours": sum(w.hours["sw"] for w in self.workers),
            "backlog_end": sum(len(b) for b in self.backlog),
            "n_q_end": self.n_q,
        }


# --------------------------------------------------------------------------------------------
# Fluid model (Sec. 4) and helpers
# --------------------------------------------------------------------------------------------
RMST_WEEKS = 16.0   # restriction horizon for lead_rmst16


def work_per_item(p: Params, a: float):
    """Expected human hours per accepted change in I and Q (before overhead), eq. (3)."""
    fp = p.fail_p(a)
    extra = fp / (1 - fp)
    WI = (p.s_I0 / a) * (1 + extra * p.rework_I) * (1 + p.dep * p.prereq_I)
    WQ = p.s_Q0 * p.review_mult(a) * (1 + extra * p.rework_Q) * (1 + p.dep * p.prereq_Q)
    return WI, WQ


def fluid_capacities(p: Params, a: float, n_q: int, overhead: float = 0.05):
    """Stage capacities (changes/week) with dedicated roles and n_q engineers reviewing, eq. (4)."""
    eff = H_WEEK * (1 - overhead)
    WI, WQ = work_per_item(p, a)
    C = {"P": p.n_pm * eff / p.s_P, "I": (p.n_eng - n_q) * eff / WI,
         "Q": (p.n_qa + n_q) * eff / WQ, "R": p.n_rel * eff / p.s_R}
    C["QA"] = p.n_qa * eff / (WQ * p.high_risk) if p.high_risk > 0 else float("inf")
    return C


def fluid_pooled(p: Params, a: float, overhead: float = 0.05):
    """Exact pooled ceiling, eq. (5): engineers split freely between I and Q, QA only reviews and
    must take every high-risk review. Closed form of the linear program (verified against an LP
    solver in tests/test_fluid.py)."""
    eff = H_WEEK * (1 - overhead)
    WI, WQ = work_per_item(p, a)
    HE, HQA = p.n_eng * eff, p.n_qa * eff
    terms = {
        "eng_impl": HE / WI,                              # all engineer hours on implementation
        "pooled": (HE + HQA) / (WI + WQ),                 # engineers + QA share review
        "qa_high_risk": HQA / (p.high_risk * WQ) if p.high_risk > 0 else float("inf"),
        "P": p.n_pm * eff / p.s_P,
        "R": p.n_rel * eff / p.s_R,
    }
    return min(terms.values()), terms


def fluid_static_n(p: Params, a: float, overhead: float = 0.05) -> int:
    """Constraint-first one-off plan: reviewers that maximise the dedicated-role ceiling at a."""
    best, bv = 0, -1.0
    for n in range(0, max(1, p.n_eng - 1)):
        v = min(fluid_capacities(p, a, n, overhead).values())
        if v > bv + 1e-12:
            best, bv = n, v
    return best


def run_one(p: Params, policy: str, seed: int, static_n=None, w0=None, w1=None, **kw):
    if policy == "static" and static_n is None:
        if p.accel[0] == "step":
            plan_a = p.accel[2]
        elif p.accel[0] == "ramp":
            plan_a = 0.5 * (p.accel[1] + p.accel[2])
        else:
            plan_a = p.accel[1]
        static_n = fluid_static_n(p, plan_a)
    s = Sim(p, policy, seed, static_n=static_n, **kw).run()
    out = s.summary(w0, w1)
    out.update({"policy": policy, "seed": seed})
    return out, s
