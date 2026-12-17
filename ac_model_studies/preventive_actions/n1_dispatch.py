#!/usr/bin/env python3
"""AC N-1 secure dispatch as a baseline for the day with the AC cascade model (IEEE 118-bus system, day 3 of stratified_sampling_day.py).

Run:   python3 -I ac_model_studies/preventive_actions/n1_dispatch.py [--procs 7] [--day 3] [--stage all|secure|second|risk|tables]
It needs dl/case118.m and the stored stages of verified_actions.py (build/day_ac/). It writes tables/summary_figure/day_ac_n1.dat and prints every
number. numpy and scipy only. Stage results are stored in build/day_ac_n1/. --day 1 and --day 2 run the design days in folders of
their own with a twentieth of the runs and write no table (day 1 has the stages secure and second only).

Question. The schedule without action of verified_actions.py has limits on the flows after branch outages in the DC model only. Nearly all
of its failures involve a voltage collapse. Would ordinary N-1 security, tested with AC power flows and a loadability margin, already
bring the cascade risk below the limit Pr(ENS > 500 MWh) <= 1e-4, and at what cost? Either answer is stated as it is.

Set on December 12, 2026, before any run of this script on day 3. Known at that time were the results of verified_actions.py for day 3 and
their section in docs/RESULTS.md, among them that all but 4 of the 2,333 failures of the verified schedules start with two outages. The
stored runs of day 3 without action were also opened for their run time and their share of runs with a collapse. No schedule, criterion,
or run was computed on day 3. The design comes from days 1 and 2 only. These tests were seen before it was set:
  - The first design chose among the settings of verified_actions.py (reserve and post-outage limit) in the order of their cost, with
    post-outage limits down to 0.50 of the trip thresholds added. On day 2, none of these 55 settings meets the criterion below at any
    hour. The best ones fail in 2 to 4 cases and cost up to 10% more, since their dispatch has no limits for outages of units. With such
    limits added and one common limit for all branches (0.90, 0.80, 0.70, 0.60), the criterion was met at 2 of 12 hours. The dispatch
    below replaced this design. It tightens only the limits that the AC solutions show to be too wide, as a security-constrained dispatch
    with an AC contingency analysis does, and it meets the criterion at more hours and at a lower cost.
  - Secure schedules exist at 12 of 24 hours of day 2 and at 18 of day 1. At the other hours, branch 77-78 is above its threshold after
    the outage of branch 79-80, since it then feeds the loads of buses 78 and 79 alone. No dispatch changes this flow. At one or two
    of these hours (17 and 18 h of day 2, 19 h of day 1), the lowest voltage after the outage of branch 75-118 is also just below 0.90 p.u.
    (0.89998 p.u. at 18 h of day 2).
  - Direct runs of the finished design on day 2 (50,000 and 20,000 at each hour) served as a test of the code and of the time needed. They
    showed risks above 1e-4 at most hours, for energy costs 4.2% and 0.3% higher. The dispatch was not changed on their basis.
  - A review of the script on day 2 then led to these changes. The voltage limit after an outage has no tolerance any more, since the
    cascade model sheds load as soon as a voltage is below 0.90 p.u. The failures that start with one outage are counted in three groups.
    The schedule branch has 100,000 runs an hour instead of 200,000, to limit the computing time. The
    changed script ran once more on day 2 (25,000 and 5,000 runs an hour) and repeated the second calculation below. Only a printed
    interval was corrected afterwards.

Security criterion. Forecast load and solar output of the hour, and the AC model of verified_actions.py with its trip thresholds. The cases
are the base case, every single branch outage that does not split the network (177), and the outage of every unit in operation. A unit
that is lost gives neither active nor reactive power, and the other units in operation take over its output in proportion to their
headroom, as in ac_cascade_model.py. No load is shed for low voltage and no branch trips in these solutions. A case fails if one of these
statements does not hold
  (a) the power flow with reactive limits has a solution at the forecast load and at MARGIN = 1.05 times it, active and reactive, without
      uncovered load (a solution is sought from the previous voltages and from a flat start, as in the cascade model),
  (b) every voltage at forecast load is at least V_POST = 0.90 p.u. after the outage, and at least V_BASE = 0.94 p.u. in the base case,
  (c) no branch exceeds its trip threshold at forecast load (apparent power at either end), and
  (d) the units in operation cover the load and the losses at forecast load, so that no load is shed.
Tolerances: 1e-5 p.u. for voltages in the base case and none after an outage, 1e-6 of a threshold, and 0.001 MW. At 105% of the load only a solution is asked for, neither a
voltage nor a loading limit.

Dispatch. The least-cost DC dispatch of verified_actions.py (reserve RESERVE = 0.10 at every unit, losses of the AC base case, 10,000 $/MWh
for a post-outage limit that cannot be met), with limits also after the outage of one unit. The output of this unit moves to the others
in the shares that their headroom had in the rounds before (average of the old and the new shares, DAMP = 0.5). In the first round,
every post-outage limit is the trip threshold (LIMIT = 1.0). In each further round, the limit of a branch after an outage is
multiplied by AIM = 0.99 over its AC loading if this loading was above 1, down to LIMIT_MIN = 0.2 of the threshold at least. The first
schedule that meets the criterion is chosen. If none does in ROUNDS = 25 rounds, the one with the fewest failed cases is taken, and the
least costly one of these. Its failed cases are stated with the branch or voltage concerned. Voltages and the loadability margin are
tested but not corrected by the dispatch. No Monte Carlo run is used in the choice. The result is the first secure schedule that this
procedure finds, not the least-cost secure schedule. Limits are only tightened and never relaxed, so its added cost is an upper value.
Two schedules are made for every hour
  n1      the criterion above, and
  branch  the same without outages of units. The cascade model starts with branch outages only, so this one is the closer comparison,
          and it shows how much of the cost comes from the outages of units.

Risk. Direct AC runs from the distribution of verified_actions.py, in batches of 100,000 an hour, five for n1 (500,000 runs) and one for
branch (100,000), which runs third. If the runs are ended earlier to limit the computing time, all complete batches are used and their
number is stated. This depends on the time only, and no result is read before the runs end. At a risk of 1e-4, 100,000 runs give a 95%
interval of about 5e-5 to 1.8e-4, so the risk of branch is an estimate only.
A failure is ENS > 500 MWh for the larger loss of the two collapse rules, and each rule is counted alone too. Intervals are exact 95%
Clopper-Pearson intervals for each hour. The numbers of hours above 1e-4 are given for the estimate and for the whole interval. The
schedule without action and the verified actions are read from the stored runs of verified_actions.py (1,000,000 and 2,000,000 an hour).
Failures are also counted by the number of initiating outages, since N-1 security covers single outages only. Those with one outage are
split by the branch concerned: it meets the criterion at that hour, it fails it, or its outage splits the network and is no case.
Cost. Energy cost, unit-hours, and start-ups between consecutive hours of the day, each against the schedule without action. The case
file has no no-load or start-up cost, so the added cost is also given with assumed values, 250 $ for each added unit-hour and, separately,
1,000 $ for each added start-up, in percent of the energy cost without action. Every hour is dispatched alone, without ramp limits.

Second calculation (--stage second, design days). A power flow with dense matrices, written anew from the case file, repeats all cases of
the schedule without action and of n1 at every third hour. On days 1 and 2, all 32 schedules had the same failed cases in both
calculations. The loadability margin decides no case on these days. In a separate trial at 18 h of day 2 with 120% to 180% of the load
in place of 105%, the first case failed test (a) at 160% and all of them at 180%, in both calculations alike.

Limits. The trip thresholds are 2.5 times the largest base-case flow of day 1 and no equipment ratings, and (c) asks for no margin below
them, whereas operators use ratings that lie below relay settings. The baseline is thus N-1 security at the trip thresholds without a
margin for forecast errors, and every conclusion is limited to it. Forecast errors can turn an outage that meets the criterion at
forecast load into one with further trips. The risk from runs with two outages alone, which N-1 security does not cover, is therefore
stated beside the total. Most of the cost of n1 comes from outages of units, which the cascade model never draws. Outages of units
without output, which still support the voltage, are no cases. One day and one test system are used, and the model is a prototype
that has not been compared with real cascades.
Seeds: [20261373, 0, batch] for n1 and [20261373, 1, batch] for branch (days 1 and 2: 20261371, 20261372).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, argparse
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
from scipy.optimize import linprog
import ac_cascade_model as acqss
import dc_cascade_model as c118
import verified_actions as A
import stratified_sampling_day as gd
from n1_dispatch_day import transfer_factors
from stratified_sampling_one_hour import family_list

MARGIN, V_BASE, V_POST, V_TOL, LOAD_TOL, SHORT_TOL = 1.05, 0.94, 0.90, 1e-5, 1e-6, 1e-3      # V_TOL in the base case only
RESERVE, LIMIT, ROUNDS, AIM, LIMIT_MIN, DAMP = 0.10, 1.0, 25, 0.99, 0.2, 0.5
N_BATCH, BATCHES, SEED = 10 ** 5, dict(n1=5, branch=1), {1: 20261371, 2: 20261372, 3: 20261373}
NO_LOAD, START_UP = 250.0, 1000.0
NAMES = dict(base="schedule without action", acc="verified action", n1="AC N-1 secure", branch="AC N-1, branches only")
TESTS = ("no solution at forecast load", "no solution at 105%", "voltage", "trip threshold", "load shed")
P = lambda *x: print(*x, flush=True)


# ------------------------------------------------------------------ security criterion
def cases_of(s, kinds):
    """Base case, single branch outages that do not split the network, and (if in kinds) outages of one unit in operation."""
    W = A.W
    if getattr(W, "factors", None) is None:
        W.factors = transfer_factors(W.g)
    return [("base", -1)] + [("branch", int(k)) for k in np.flatnonzero(~W.factors[2])] + [("unit", int(u)) for u in np.flatnonzero(s["pg"] > 1e-6) if "unit" in kinds]


def solve_case(h, st, kind, i):
    """AC solution after one outage at forecast load and at MARGIN times it, before any shedding for low voltage and any trip.
    Returns for both loads: whether a solution exists, load that the units cannot cover (MW), lowest voltage, loading of every branch."""
    ac, X = A.W.ac, A.W.forecast(h)
    st, ins, out = st.copy(), ac.status.copy(), []
    b = ac.gbus[i] if kind == "unit" else None
    if kind == "branch":
        ins[i] = False
    if kind == "unit":
        st.Pg[i], st.comm[i], st.q[b], ac.isreg[b] = 0.0, False, 0, False
    top, live = ac.topology(ins), np.ones(1, bool)
    try:
        with np.errstate(all="ignore"):
            for x in (1.0, MARGIN):
                st.Pl, st.Ql, st.Ps = x * X[0], x * X[1], X[2].copy()
                n, shed = dict.fromkeys(acqss.COUNTS, 0), np.zeros(4)
                ac.solve(top, st, live, live.copy(), n, shed, None)
                if n["collapse"]:
                    return out + [(False, 0.0, np.nan, np.zeros(ac.nl))] * (2 - len(out))
                load = np.maximum(*(np.abs(s) for s in ac.flows(st, ins, np.ones(ac.nb, bool)))) / ac.rate
                out.append((True, shed[1] * ac.base, float(st.V.min()), load))
    finally:
        if kind == "unit":
            ac.isreg[b] = True
    return out


def violations(kind, r):
    """The tests of TESTS that a case fails."""
    (ok, short, v, load), (ok2, short2, _, _) = r
    load = load.max()
    return np.array([not ok, not ok2 or short2 > SHORT_TOL, ok and v < (V_BASE - V_TOL if kind == "base" else V_POST), ok and load > 1.0 + LOAD_TOL,
                     ok and short > SHORT_TOL])


def criterion(h, key, kinds=("branch", "unit")):
    """Cases, solutions, and failed tests (cases by tests) of the schedule key."""
    st, c = A.W.state(h, key), cases_of(A.W.sched[h, key], kinds)
    r = [solve_case(h, st, *x) for x in c]
    return c, r, np.array([violations(x[0], y) for x, y in zip(c, r)])


# ------------------------------------------------------------------ dispatch
def dispatch(h, r, limit, share, w):
    """secure_dispatch of verified_actions.py with post-outage limits also for the outage of one unit. limit holds the limit of every branch
    (rows) after every outage (columns: branches, then units) in multiples of its trip threshold. After the outage of unit u its output
    moves to the other units in the shares w[:, u]. Returns output by unit and the largest excess over a post-outage limit (MW)."""
    g, (ptdf, lodf, splits) = A.W.g, A.W.factors
    net, nl, ng = (1.0 + share) * g.Pload[h] - g.Psol[h], g.nl, g.ng
    S, D = ptdf @ g.Cg.T, -ptdf @ net                                 # base-case flow = S Pg + D
    M = S @ w - S                                                    # change of flows for 1 MW of unit u that moves to the others
    cap, rows, rhs, n, known = limit * g.rating[:, None], [S, -S], [g.rating - D, g.rating + D], 0, set()
    while True:
        B = np.vstack(rows)
        E = np.zeros((B.shape[0], n)); E[2 * nl:, :] = -np.eye(n)
        res = linprog(np.concatenate([g.cost, np.full(n, A.PENALTY)]), A_ub=np.hstack([B, E]), b_ub=np.concatenate(rhs),
                      A_eq=np.concatenate([np.ones(ng), np.zeros(n)])[None, :], b_eq=[net.sum()],
                      bounds=[(0.0, (1 - r) * p) for p in g.Pmax] + [(0.0, None)] * n, method="highs")
        if res.status != 0:
            return None, None
        pg, over = res.x[:ng], res.x[ng:]
        F = S @ pg + D
        post = F[:, None] + lodf * F[None, :]
        post[:, splits] = 0.0
        np.fill_diagonal(post, 0.0)
        post = np.hstack([post, F[:, None] + M * pg])
        excess = np.abs(post) - cap
        new = [v for v in ((int(l), int(k), 1.0 if post[l, k] > 0 else -1.0) for l, k in np.argwhere(excess > 1e-5)) if v not in known]
        if not new:
            return pg, float(over.max()) if n else 0.0
        new = sorted(new, key=lambda v: -excess[v[0], v[1]])[:300]
        known.update(new); n += len(new)
        for l, k, sg in new:
            if k < nl:
                a, d = S[l] + lodf[l, k] * S[k], D[l] + lodf[l, k] * D[k]
            else:
                a, d = S[l].copy(), D[l]
                a[k - nl] += M[l, k - nl]
            rows.append(sg * a[None, :]); rhs.append([cap[l, k] - sg * d])


def shares(pg, Pmax):
    """Shares in which the AC model moves the output of unit u (column) to the other units in operation, by their headroom."""
    x = np.where(pg > 1e-6, Pmax - pg, 0.0)
    w = np.tile(x[:, None], (1, pg.size)); np.fill_diagonal(w, 0.0)
    return w / np.maximum(w.sum(0), 1e-9)


def secure_task(a):
    """AC N-1 secure schedule of one hour: dispatch, AC analysis of all cases, tighter limits where a branch is too highly loaded, and so on."""
    h, name = a
    W, kinds, t0 = A.W, ("branch", "unit") if name == "n1" else ("branch",), time.process_time()
    g, s0 = W.g, W.sched.get((h, 0))
    if s0 is None:                                                   # day 1 has no stored schedules
        s0 = W.sched[h, 0] = A.schedule_task((h, 0))[2]
    cases_of(s0, kinds)
    w, share, best, hist = shares(s0["pg"], g.Pmax), s0["share"], None, []
    limit = np.full((g.nl, g.nl + g.ng), LIMIT)
    if name != "n1":
        limit[:, g.nl:] = np.inf
    for j in range(ROUNDS):
        pg, over = dispatch(h, RESERVE, limit, share, w)
        if pg is None:
            hist.append(None)
            break
        st = W.base_case(h, pg)[1]["state"]
        used, share = share, float((st.Pg.sum() + st.Ps.sum() - st.Pl.sum()) / st.Pl.sum())
        W.sched[h, "try"] = dict(pg=pg); W.start.pop((h, "try"), None)
        c, r, bad = criterion(h, "try", kinds)
        s = dict(pg=pg, cost=float(pg @ g.cost), units=int((pg > 1e-6).sum()), over=over, share=used, gap=(share - used) * g.Pload[h].sum(), round=j + 1,
                 cases=len(c), tests=bad.sum(0), failed=[(*c[i], [(int(l), float(r[i][0][3][l])) for l in np.flatnonzero(r[i][0][3] > 1 + LOAD_TOL)],
                                                          bad[i].tolist()) for i in np.flatnonzero(bad.any(1))])
        hist.append((len(s["failed"]), s["cost"]))
        if best is None or (len(s["failed"]), s["cost"]) < (len(best["failed"]), best["cost"]):
            best = s
        if not s["failed"]:
            break
        w = (1 - DAMP) * w + DAMP * shares(pg, g.Pmax)
        for (kind, i), x in zip(c, r):
            if kind != "base":
                l, k = np.flatnonzero(x[0][3] > 1 + LOAD_TOL), i if kind == "branch" else g.nl + i
                limit[l, k] = np.maximum(limit[l, k] * AIM / x[0][3][l], LIMIT_MIN)
    return h, name, s0, dict(best, hist=hist, sec=time.process_time() - t0)


def compare_task(a):
    """Failed cases of a stored schedule under the whole criterion: by kind of outage, and by test."""
    h, key = a
    c, _, bad = criterion(h, key)
    f = bad.any(1)
    return h, key, [sum(1 for x, y in zip(c, f) if y and x[0] == k) for k in ("base", "branch", "unit")], bad.sum(0)


# ------------------------------------------------------------------ second calculation of the criterion (day 2)
class Second:
    """Own AC power flow with dense matrices, written from the case file and without the functions of ac_cascade_model.py."""

    def __init__(self):
        m = c118.parse_matpower(os.path.join(HERE, "dl", "case118.m"))
        self.bus, self.gen, self.br = m["bus"], m["gen"], m["branch"]
        num = {int(b): i for i, b in enumerate(self.bus[:, 0])}
        self.f, self.t, self.gb = ([num[int(b)] for b in x] for x in (self.br[:, 0], self.br[:, 1], self.gen[:, 0]))

    def network(self, out):
        n, Y = len(self.bus), np.diag((self.bus[:, 4] + 1j * self.bus[:, 5]) / 100.0)
        Yf, Yt = np.zeros((len(self.br), n), complex), np.zeros((len(self.br), n), complex)
        for l, b in enumerate(self.br):
            if l == out:
                continue
            y, a = 1 / (b[2] + 1j * b[3]), (b[8] or 1.0) * np.exp(1j * np.deg2rad(b[9]))
            Yf[l, [self.f[l], self.t[l]]] = (y + 0.5j * b[4]) / abs(a) ** 2, -y / a.conjugate()
            Yt[l, [self.f[l], self.t[l]]] = -y / a, y + 0.5j * b[4]
            Y[self.f[l]] += Yf[l]; Y[self.t[l]] += Yt[l]
        return Y, Yf, Yt

    def flow(self, net, pg, unit, Pl, Ql, Ps, V0=None, down=False):
        """pg in MW; the slack is shared by headroom (up) or output (down).
        Returns the voltages (None without a solution), the load that the units cannot cover (MW), the lowest voltage, and the flows."""
        Y, Yf, Yt = net
        n, on = len(self.bus), pg > 1e-6
        have = np.ones(len(pg), bool)
        if unit is not None:
            on[unit] = have[unit] = False
        vs, qx, qn, isg, p0, hd = np.ones(n), np.zeros(n), np.zeros(n), np.zeros(n, bool), Ps - Pl, np.zeros(n)
        for u, g in enumerate(self.gen):
            b = self.gb[u]
            if have[u]:
                isg[b], vs[b] = True, g[5]; qx[b] += g[3] / 100; qn[b] += g[4] / 100
            if on[u]:
                p0[b] += pg[u] / 100; hd[b] += (g[8] - pg[u]) / 100
        out = np.bincount(self.gb, np.where(on, pg, 0.0) / 100, n)
        dirn, H = (out / out.sum() if down else hd / hd.sum()), hd.sum()
        V, typ, ref, p = (vs.astype(complex) if V0 is None else V0.copy()), np.zeros(n, int), int(hd.argmax()), 0.0
        back = np.zeros(n, int)
        for _ in range(60):                                          # types of buses
            pq = np.flatnonzero(~isg | (typ != 0)); th = np.array([i for i in range(n) if i != ref])
            V = np.where(isg & (typ == 0), vs, np.abs(V)) * np.exp(1j * np.angle(V))
            q = np.where(typ > 0, qx, np.where(typ < 0, qn, 0.0)) - Ql
            for it in range(25):
                I = Y @ V
                S = V * I.conj()
                F = np.concatenate([S.real - p0 - dirn * p, (S.imag - q)[pq]])
                if not np.isfinite(F).all() or np.abs(F).max() > 1e6:
                    return None, 0.0, np.nan, None
                if np.abs(F).max() < 1e-8:
                    break
                dA = 1j * np.diag(V) @ (np.diag(I) - Y @ np.diag(V)).conj()
                dM = np.diag(V) @ (Y @ np.diag(V / np.abs(V))).conj() + np.diag(I.conj() * V / np.abs(V))
                J = np.block([[dA.real[:, th], dM.real[:, pq], -dirn[:, None]], [dA.imag[np.ix_(pq, th)], dM.imag[np.ix_(pq, pq)], np.zeros((pq.size, 1))]])
                d = np.linalg.solve(J, -F)
                a, m = np.angle(V), np.abs(V)
                a[th] += d[:th.size]; m[pq] += d[th.size:-1]; p += d[-1]
                V = m * np.exp(1j * a)
            else:
                return None, 0.0, np.nan, None
            Q = S.imag + Ql
            new = typ.copy()
            new[isg & (typ == 0) & (Q > qx + 1e-5)] = 1
            new[isg & (typ == 0) & (Q < qn - 1e-5)] = -1
            r = isg & (back < 5) & (((typ > 0) & (np.abs(V) > vs + 1e-5)) | ((typ < 0) & (np.abs(V) < vs - 1e-5)))
            new[r] = 0; back[r] += 1
            if (new == typ).all():
                if p < -1e-9 and not down:                           # surplus: the units go down in proportion to their output
                    return self.flow(net, pg, unit, Pl, Ql, Ps, V0, True)
                load = np.maximum(np.abs(V[self.f] * (Yf @ V).conj()), np.abs(V[self.t] * (Yt @ V).conj()))
                return V, max(p - H, 0.0) * 100, float(np.abs(V).min()), load
            typ = new
        return None, 0.0, np.nan, None


def second_task(a):
    """Second calculation of every case of one schedule: cases, failed cases in both, cases that differ, largest differences."""
    h, key = a
    W, S, pg = A.W, Second(), A.W.sched[h, key]["pg"]
    c, first, bad = criterion(h, key)
    (Pl, Ql, Ps), rating = W.forecast(h), W.g.rating / 100
    res, dv, dl, base = [], 0.0, 0.0, S.network(-1)
    for (kind, i), r1 in zip(c, first):
        net, u, V0, r2 = S.network(i) if kind == "branch" else base, i if kind == "unit" else None, None, []
        for x, o in zip((1.0, MARGIN), r1):
            sol = S.flow(net, pg, u, x * Pl, x * Ql, Ps)
            if sol[0] is None and V0 is not None:
                sol = S.flow(net, pg, u, x * Pl, x * Ql, Ps, V0)
            if sol[0] is None:                                       # from 70% of the load upward in steps of 1%
                V1 = None
                for y in np.append(np.arange(0.70, x - 1e-9, 0.01), x):
                    sol = S.flow(net, pg, u, y * Pl, y * Ql, Ps, V1)
                    if sol[0] is None:
                        break
                    V1 = sol[0]
            V0 = sol[0]
            r2.append((V0 is not None, sol[1], sol[2], sol[3] / rating if V0 is not None else np.zeros(rating.size)))
            if o[0] and V0 is not None and max(o[1], sol[1]) <= SHORT_TOL:
                dv, dl = max(dv, abs(o[2] - sol[2])), max(dl, np.abs(o[3] - r2[-1][3]).max())
        res.append(violations(kind, r2))
    res = np.array(res)
    return h, key, len(c), int(bad.any(1).sum()), int(res.any(1).sum()), [c[j] for j in np.flatnonzero((res != bad).any(1))], dv, dl


# ------------------------------------------------------------------ tables
def starts(pg):
    on = np.array(pg) > 1e-6
    return int((~on[:-1] & on[1:]).sum())


def pct(k, n):
    lo, hi = A.interval(k, n)
    return f"{k} of {n} ({100 * k / max(n, 1):.1f}% [{100 * lo:.1f}, {100 * (1.0 if k == n else hi):.1f}])"


def tables(sch, risk, acc, crit, day):
    H, size = range(24), np.array([len(f) for f in family_list(186)])
    g = gd.DayGrid(day)
    splits, p = transfer_factors(g)[2], lambda r, rule="max": A.count(r, A.ELL, rule) / r["n"]
    S = dict(base={h: sch[h, 0] for h in H}, acc={h: sch[h, acc[h]] for h in H}, **{v: {h: sch[h, v] for h in H} for v in ("n1", "branch")})
    P("=" * 100); P("Failed cases of the security criterion at forecast load (base case, branch outages, unit outages)")
    for v in ("base", "acc"):
        x = np.array([crit[h, 0 if v == "base" else acc[h]][0] for h in H])
        P(f"  {NAMES[v]}: hours that meet it {(x.sum(1) == 0).sum()}, its branch part {(x[:, :2].sum(1) == 0).sum()}; failed cases by hour "
          + " ".join("/".join(map(str, y)) for y in x))
        t = sum(crit[h, 0 if v == "base" else acc[h]][1] for h in H)
        P("    by test, all hours: " + ", ".join(f"{n} {y}" for n, y in zip(TESTS, t)))
    for v in ("n1", "branch"):
        P(f"  {NAMES[v]}: hours that meet it {sum(not s['failed'] for s in S[v].values())}; largest number of rounds {max(len(s['hist']) for s in S[v].values())}; "
          f"losses covered to {max(abs(s['gap']) for s in S[v].values()):.2f} MW")
        for h in H:
            for kind, i, l, t in S[v][h]["failed"]:
                P(f"    {h:2d} h, {kind} {i}: {', '.join(n for n, y in zip(TESTS, t) if y)}; branches above the threshold "
                  + (", ".join(f"{a} at {b:.3f}" for a, b in l) or "none"))
    P("-" * 100); P(f"Pr(ENS > {A.ELL:.0f} MWh), larger loss [95% interval] (uniform rule, local rule); extra energy cost; units")
    e0, rows = {h: S["base"][h]["cost"] for h in H}, []
    for h in H:
        more = {v: 100 * (S[v][h]["cost"] / e0[h] - 1) for v in S}
        P(f"  {h:2d} h  " + "; ".join(f"{v} {A.show(risk[v][h])} {more[v]:+.2f}% {S[v][h]['units']}" for v in S))
        r, q = risk["n1"][h], risk["branch"][h]
        rows.append([h, p(r), *A.interval(A.count(r, A.ELL), r["n"]), p(r, "u"), p(r, "l"), more["n1"], S["n1"][h]["units"], len(S["n1"][h]["failed"]),
                     p(q), *A.interval(A.count(q, A.ELL), q["n"]), more["branch"], S["branch"][h]["units"], len(S["branch"][h]["failed"])])
    if day == 3:
        gd.write_table(folders.table("ac_model_studies", "day_ac_n1.dat"), ["h", "risk", "risk_lo", "risk_hi", "risk_uniform", "risk_local", "added_cost_pct", "units",
                       "failed_cases", "branch_risk", "branch_lo", "branch_hi", "branch_cost_pct", "branch_units", "branch_failed"], rows)
    for v in S:
        R = risk[v]
        ci = {x: np.array([A.interval(A.count(R[h], A.ELL, x), R[h]["n"]) for h in H]) for x in ("max", "u", "l")}
        e = {x: np.array([p(R[h], x) for h in H]) for x in ci}
        P(f"{NAMES[v]} ({min(R[h]['n'] for h in H)} to {max(R[h]['n'] for h in H)} runs an hour)")
        P(f"  hours above {A.EPS:g}, estimate (whole 95% interval): larger loss {(e['max'] > A.EPS).sum()} ({(ci['max'][:, 0] > A.EPS).sum()}), uniform rule "
          f"{(e['u'] > A.EPS).sum()} ({(ci['u'][:, 0] > A.EPS).sum()}), local rule {(e['l'] > A.EPS).sum()} ({(ci['l'][:, 0] > A.EPS).sum()}), both rules "
          f"{(np.minimum(e['u'], e['l']) > A.EPS).sum()} ({(np.minimum(ci['u'][:, 0], ci['l'][:, 0]) > A.EPS).sum()}); whole interval below it, larger loss "
          f"{(ci['max'][:, 1] < A.EPS).sum()}")
        k = {x: int(e[x].argmax()) for x in e}
        P("  largest risk " + "; ".join(f"{n} {e[x][k[x]]:.2e} [{ci[x][k[x]][0]:.2e}, {ci[x][k[x]][1]:.2e}] at {k[x]} h" for n, x in (("larger loss", "max"),
          ("uniform rule", "u"), ("local rule", "l"))) + f"; smallest, larger loss {e['max'].min():.2e} at {int(e['max'].argmin())} h; mean {e['max'].mean():.2e}")
        m = [size[R[h]["fam"][np.maximum(R[h]["u"], R[h]["l"]) > A.ELL]] for h in H]
        n, part = sum(x.size for x in m), np.array([[(x == j).sum() / R[h]["n"] for j in range(3)] for h, x in zip(H, m)])
        P("  failures by initiating outages: " + ", ".join(f"{j}: {pct(sum(int((x == j).sum()) for x in m), n)}" for j in (2, 1, 0))
          + f"; hours above {A.EPS:g} from runs with two outages alone {(part[:, 2] > A.EPS).sum()}, from runs with one or none {(part[:, :2].sum(1) > A.EPS).sum()}")
        P(f"  risk from runs with two outages alone: mean {part[:, 2].mean():.2e}, largest {part[:, 2].max():.2e} at {int(part[:, 2].argmax())} h; from runs with one: "
          f"mean {part[:, 1].mean():.2e}, largest {part[:, 1].max():.2e} at {int(part[:, 1].argmax())} h")
        if v in ("n1", "branch"):
            one = [(h, int(f) - 1) for h in H for f in R[h]["fam"][np.maximum(R[h]["u"], R[h]["l"]) > A.ELL] if size[f] == 1]
            bad = {(h, x[1]) for h in H for x in S[v][h]["failed"] if x[0] == "branch"}
            kind = [2 if splits[k] else int((h, k) in bad) for h, k in one]
            P("  failures with one outage: " + ", ".join(f"{t} {pct(kind.count(j), len(one))}" for j, t in enumerate(("branch meets the criterion at that hour",
              "branch fails it", "outage splits the network"))))
            P("    by branch (failures): " + ", ".join(f"{k} ({g.bus_id[g.f[k]]}-{g.bus_id[g.t[k]]}){' splits' if splits[k] else ''} {c}" for c, k in
              sorted(((sum(y == k for _, y in one), k) for k in {y for _, y in one}), reverse=True)))
        c, u, b = sum(S[v][h]["cost"] for h in H), sum(S[v][h]["units"] for h in H), sum(e0.values())
        du, ds = u - sum(S["base"][h]["units"] for h in H), starts([S[v][h]["pg"] for h in H]) - starts([S["base"][h]["pg"] for h in H])
        P(f"  energy cost {c:,.0f} $, {100 * (c / b - 1):+.3f}% (at one hour {min(100 * (S[v][h]['cost'] / e0[h] - 1) for h in H):+.2f}% to "
          f"{max(100 * (S[v][h]['cost'] / e0[h] - 1) for h in H):+.2f}%); unit-hours {u}, added {du}; start-ups within the day "
          f"{starts([S[v][h]['pg'] for h in H])}, added {ds}; added cost with {NO_LOAD:.0f} $ for each added unit-hour {100 * ((c + NO_LOAD * du) / b - 1):+.3f}%, "
          f"with {START_UP:,.0f} $ for each added start-up {100 * ((c + START_UP * ds) / b - 1):+.3f}%")


def merge(parts):
    out = {}
    for x in parts:
        for (h, _), r in x.items():
            o = out.setdefault(h, dict(n=0, acted=0, sec=0.0, u=[], l=[], c=[], fam=[]))
            for k in o:
                o[k] = o[k] + [r[k]] if isinstance(o[k], list) else o[k] + r[k]
    return {h: {k: np.concatenate(x) if isinstance(x, list) else x for k, x in o.items()} for h, o in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=7)
    ap.add_argument("--day", type=int, default=3, choices=(1, 2, 3))
    ap.add_argument("--stage", default="all", choices=("all", "secure", "second", "risk", "tables"))
    args = ap.parse_args()
    day, t0 = args.day, time.time()
    build, old = (os.path.join(HERE, "build", x) for x in ("day_ac_n1" + ("" if day == 3 else f"_day{day}"), "day_ac" if day == 3 else "day_ac_quick"))
    os.makedirs(build, exist_ok=True)
    path = lambda n: os.path.join(build, n + ".pkl")
    stored = lambda n: gd.load(os.path.join(old, n + ".pkl"))
    sch = {k: v for k, v in stored("schedules").items() if isinstance(k[1], int)} if day > 1 else {}
    ctx = get_context("spawn")
    P("=" * 100); P(f"AC N-1 secure dispatch, day {day}{'' if day == 3 else ' (DESIGN DATA, no result)'}; stage {args.stage}")
    if not os.path.exists(path("secure")):
        with ctx.Pool(args.procs, A._init, (day, sch)) as pool:
            gd.store(path("secure"), pool.map(secure_task, [(h, v) for h in range(24) for v in ("n1", "branch")], chunksize=1))
        P(f"secure schedules stored, {time.time() - t0:.0f} s")
    for h, v, s0, s in gd.load(path("secure")):
        sch[h, v] = s; sch.setdefault((h, 0), s0)
        if day < 3:
            P(f"  {h:2d} h {v:6s} rounds {len(s['hist'])}, chosen {s['round']}, failed {[x[:3] for x in s['failed']]}, cost {100 * (s['cost'] / s0['cost'] - 1):+.2f}%, "
              f"units {s0['units']} to {s['units']}, {s['sec']:.0f} s")
    if args.stage == "secure":
        return
    if args.stage == "second":                                       # second calculation, design days only
        assert day < 3
        with ctx.Pool(args.procs, A._init, (day, sch)) as pool:
            for x in pool.imap(second_task, [(h, v) for h in range(0, 24, 3) for v in (0, "n1")], chunksize=1):
                P("  second calculation: hour {}, schedule {}, {} cases, failed {} and {}, different {}, largest differences {:.1e} p.u. and {:.1e} of a threshold"
                  .format(*x))
        return
    assert day > 1
    chain = stored("chain")
    acc = {h: (chain[h]["ver"][-1]["i"] if chain[h]["ver"] and chain[h]["ver"][-1]["state"] == "accepted" else 0) for h in range(24)}
    n = N_BATCH if day == 3 else N_BATCH // 20
    names = sorted(((v, j) for v in BATCHES for j in range(BATCHES[v])), key=lambda x: x[1] + 1.5 * (x[0] == "branch"))      # branch third
    with ctx.Pool(args.procs, A._init, (day, sch)) as pool:
        if not os.path.exists(path("stored_schedules")):
            c = sorted({(h, k) for h in range(24) for k in (0, acc[h])})
            gd.store(path("stored_schedules"), {(h, k): (x, y) for h, k, x, y in pool.imap_unordered(compare_task, c)})
        for v, j in names if args.stage in ("all", "risk") else ():
            if not os.path.exists(path(f"risk_{v}_{j}")):
                gd.store(path(f"risk_{v}_{j}"), A.direct(pool, [(h, v) for h in range(24)], n, [SEED[day], int(v == "branch"), j]))
                P(f"risk {v}, batch {j} stored, {time.time() - t0:.0f} s")
    if args.stage == "risk":
        return
    risk, b, t = {}, stored("base"), stored("truth")
    for v in BATCHES:
        j = 0
        while os.path.exists(path(f"risk_{v}_{j}")):
            j += 1
        assert j, f"schedule {v} has no complete batch; run the stage risk first"
        P(f"{NAMES[v]}: {j} of {BATCHES[v]} batches complete")
        risk[v] = merge([gd.load(path(f"risk_{v}_{i}")) for i in range(j)])
    risk["base"], risk["acc"] = {h: b[h, 0] if (h, 0) in b else t[h, 0] for h in range(24)}, {h: t[h, acc[h]] if (h, acc[h]) in t else b[h, 0] for h in range(24)}
    P("processor time of a run " + ", ".join(f"{v} {1e3 * sum(r['sec'] for r in risk[v].values()) / sum(r['n'] for r in risk[v].values()):.2f} ms" for v in BATCHES))
    tables(sch, risk, acc, gd.load(path("stored_schedules")), day)
    P(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
