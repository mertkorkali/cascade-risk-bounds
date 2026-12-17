#!/usr/bin/env python3
"""Part of the risk of a fixed AC N-1 secure dispatch that starts at inputs at which an N-1 rule would change it (IEEE 118-bus system, AC cascade
model, days 3 and 4).

Run:   python3 -I ac_model_studies/preventive_actions/risk_outside_secure_operation.py --stage runs --day 3 [--procs 6]
       the same with --day 4, then with --stage tables, with --stage repeat [--procs 6], and with --stage added
It needs dl/case118.m and the stored stages of n1_dispatch.py (build/day_ac_n1/), n1_dispatch_with_risk_limit.py (build/day_ac_n1_risk/ and
build/day_ac_n1_risk_day4/), and cvar_limit_day4.py (build/day_ac_cvar_day4/n1.pkl). The results of every hour are stored in build/day_ac_n1_outside/, so
that an interrupted run can go on. The stage tables writes tables/ac_model_studies/day_ac_n1_outside.dat, and the stage added writes
tables/ac_model_studies/day_ac_n1_outside_ratio.dat. --day 2 uses small sizes on the design day and the AC N-1 secure schedule alone, needs the runs of
n1_dispatch.py --day 2, and writes no table. numpy and scipy only.

Question. An operator who applies an N-1 rule to the actual loads changes the scheduled dispatch whenever a single outage would overload a branch. Data
from such operation contain no run of the scheduled dispatch at these inputs, so a model fitted to them cannot show its risk there without an assumption
that links these inputs to others. How large is this part of the risk in the AC cascade model?

Terms. An input is the set of random loads and the solar output of an hour. A run starts without an outage (probability 1/2), with one random branch out
of 186 (1/4), or with two (1/4). A failure is a run with an ENS above 500 MWh with the larger loss of the two collapse rules. The risk of a schedule is
the probability of a failure. The trip thresholds are those of the other scripts (2.5 times the largest base-case flow of day 1, at least 50 MW). The
policy is an N-1 rule that an operator applies to the actual loads and solar output without a tolerance (item 2).

Design.
1. Schedule. The AC N-1 secure schedule of n1_dispatch.py (10% reserve, outages of branches and of units), not changed at any input of an hour. It is the
   first secure schedule that a repeated least-cost DC dispatch with tightened limits finds, so it has no margin for forecast errors, and it is not
   the least costly secure one. At 23 of the 48 hours, the outage of branch 79-80 fails the criterion at the forecast (see item 2).
2. First definition. An input lies outside the policy if, with the unchanged schedule and the actual loads and solar output, the AC power flow without an
   outage or after one of the 177 single branch outages that do not split the network has a branch above its trip threshold or has no solution. These
   are the flows before any further trip. An operator with AC N-1 security would redispatch at such an input. Loadings that no redispatch changes are
   left out. A branch belongs to them if it alone feeds a part of the network without any unit (after the outage of branch 79-80, for example, branch 77-78
   feeds buses 78 and 79 alone). This rule uses the network only.
   Count over all branches. It takes the single outages that meet the criterion at the forecast, with all branches. At an hour at which a loading of the
   kind above lies just below its threshold at the forecast, it would count inputs as outside at which no redispatch helps. It is computed as well. On
   day 2, both gave the same share of the inputs and of the failures.
   Second definition. The whole criterion of n1_dispatch.py at the actual input. Beside the loadings, it asks for at least 0.94 p.u. without an outage and
   0.90 p.u. after one, no load that the units cannot cover, the same after the outage of each unit in operation, and a solution at 105% of the load.
   A test that a case fails at the forecast is left out, as are voltages in parts of the network that one branch feeds and that have no unit. On day 2,
   no other voltage was below 0.90 p.u. at any input, and the second definition differed from the first one only by the outages of units.
3. Share of the inputs outside. 1,500 new random inputs an hour.
4. Share of the failures that start outside. The stored direct runs of this schedule, 400,000 at each hour of both days. The inputs are drawn again from
   the stored seeds, the runs whose initiating outages belong to a stored failure of the hour are repeated, and the failures found must equal the stored
   ones in number, losses, and outages, otherwise the program ends with an error. Every hour has the same number of runs, so every failure has the same
   weight in the risk.
5. From s (share of the inputs outside) and f (share of the failures that start outside) follow
   the ratio of the risk given an input outside to the risk given an input inside, f (1 - s) / (s (1 - f)),
   the factor (1 - s) / (1 - f) by which the risk of the unchanged schedule is understated if the failure rate at the inputs inside is used for all inputs, and
   the factor 1 / (1 - f) if the inputs outside are counted as inputs without a failure.
   The pooled ratio also contains differences between the hours. The ratio within the hours (Mantel-Haenszel form) and the factor computed hour by hour
   (sum over the hours of the risk over the sum of the risk given an input inside, over the hours with at least 10 of the 1,500 inputs inside) leave
   them out.
6. Other limits. The limit on the flows after single outages at 0.95 and 0.90 of the thresholds (stricter policies) and at 1.05 and 1.10 (looser ones).
   On day 2, the schedule had 6 to 17 flows after single outages at 97% or more of their thresholds at the forecast, so nearly every input lay
   outside the stricter policies, and these numbers say little. The same numbers are therefore also computed for a schedule with room below the
   thresholds, the one of n1_dispatch_with_risk_limit.py (schedule with lower limits), whose limits after branch outages start at 0.65 to 0.90 of the
   thresholds on day 3 and at 0.75 on day 4, with its stored direct runs (500,000 to 1,000,000 an hour) and 1,000 new inputs an hour.
7. Risk with the policy. At 40 inputs an hour (two from each of 20 groups of equal probability, formed by the net load), the dispatch
   procedure of n1_dispatch.py is repeated with the actual input in place of the forecast if the input lies outside (first definition). The run without
   an outage, all 186 single outages, and 1,250 random pairs are then run with the unchanged schedule and with the schedule of the policy. The second
   risk is the one that data from this operation contain. The same inputs and outages are used for both. If no dispatch meets the criterion, the one with
   the fewest failed cases is used, as in n1_dispatch.py, and if there is no dispatch at all, the schedule stays as it is. Both are counted as inputs
   without a secure schedule.
8. Stressed hours. The hours whose forecast net load is at least 90% of the largest one of the day (16 to 22 h of day 3 and 17 to 21 h of day 4).

Intervals (95%). Shares have exact binomial intervals (Clopper-Pearson) on the pooled counts, which are conservative when the probability differs by
hour. Quotients of two shares combine the two intervals on the log scale (method of variance estimates recovery). The ratio within the hours, the factor
hour by hour, and the shares of failures when the numbers of runs differ by hour have parametric bootstrap intervals (Poisson counts of failures and
binomial counts of inputs by hour, 10,000 draws). They are given only if at least 5 failures start inside and at least 5 outside. The risks of item 7
have normal intervals from the pairs of inputs. The quotient of the risk with the policy and the risk of the direct runs has one on the log scale. All
intervals cover the random sampling on two fixed days.

Set before the run on days 3 and 4.
- Main numbers are s, f, the pooled ratio, and the pooled factor of item 5 with the first definition, for each day, both days, and the stressed hours.
  All other numbers are information. All are printed, favorable or not.
- Two statements are tested over the stressed hours of both days together. (A) At least one third of the risk of the unchanged schedule starts from inputs
  outside the policy (f). (B) The risk with the policy (item 7) is lower than that of the unchanged schedule by at least one third of it. Each is
  supported if the lower end of the 95% interval is at least one third, contradicted if the upper end is below it, and undecided otherwise.
- The numbers of runs of item 7 that have a further trip after one and after two outages, without and with the policy, are stated.
- Nothing is changed after the run has begun. A correction would be stated as such.

Known before the program was stored.
- All results of docs/RESULTS.md for both days. AC N-1 secure schedule, day 3: 2,761 failures in 9,600,000 runs (2,444 with two outages, 316 with one, 1 with
  none; 281 of the 316 start with an outage that meets the criterion at the forecast, 35 with a branch that splits the network), risk above 1e-4 at 16 hours,
  largest 7.53e-4 at 19 h. Day 4: 3,790 failures (3,143 with two outages, 647 with one), risk above 1e-4 at 21 hours, largest 2.08e-3 at 19 h. The only
  case that fails the criterion at the forecast is the loading of branch 77-78 after the outage of branch 79-80 (9 to 21 h of day 3, 8 to 13 and 17 to 20 h
  of day 4). Schedule of item 6: 373 failures on day 3 (98 of them at 12 h, whose schedule is the only one that was not verified), 421 on day 4.
- The results of the development on day 2 (200 new inputs an hour, 317 failures in 600,000 runs). 90.2% of the inputs and 97.8% of the
  failures (310 of 317) lay outside, ratio 4.8 [2.3, 12.1], factor 4.4 [2.2, 11.0]. With limits at 1.05 and 1.10, 50.4% and 17.9% of the inputs and 65.3% and
  24.0% of the failures lay outside. With the policy, the risk was 0.48 [0.39, 0.59] of that of the unchanged schedule, at the stressed hours 0.34
  [0.25, 0.46]. Both statements were thus expected to be supported, and the rule above is no strict test. With the inputs and outages of item 7
  in the sizes of the test days, the risk of the unchanged schedule on day 2 was 5.16e-4 +- 0.53e-4, against 5.28e-4 +- 0.58e-4 from the direct runs.
- No input of days 3 and 4 had been classified. For the test of the seeds, the stored failures of both schedules at 6 h of both days were found again, and
  only their equality with the stored ones was printed.

Added after the results had been read.
- Stage repeat. Item 7 with new inputs and outages, 120 inputs at each stressed hour and 40 at each other one. At the 480 inputs of the stressed hours, the
  risk of the unchanged schedule lay about 2.4 standard errors below that of the direct runs, so these inputs could have contained too few with a high risk.
- Stage added. (1) to (6) Kinds of outages and failures, another estimate of the ratio, smaller outage probabilities, and ranges by hour. (7) Ratio and
  factor at every hour. (8) The stage repeat beside item 7. The other numbers answer remarks of a second calculation with separate code. (9) Tolerances of
  1%, 2%, and 5%, and the share f that would result if the risk did not depend on the input within an hour. (10) Failures that the two schedules
  have in common. (11) The outage of branch 79-80, which the count of the 176 single outages leaves out. (12) The schedule with lower limits by day and
  without 12 h of day 3. (13) Risk by the largest loading. (14) Flows near their thresholds and failing cases at the forecast.
- For this repository, the paths, the stages, the name of the count over all branches, and the words of the output and of this text were adapted. No
  calculation of the stages runs and tables was changed for days 3 and 4. The schedule with lower limits on day 2 was left out, since no script here stores its runs.

Limits. The shares hold for an operator without a tolerance and for a schedule without a margin. They mainly measure how often the policy acts. The trip
thresholds are no equipment ratings. Operators act on ratings below them, so a real policy would redispatch at more inputs. The policy knows the actual loads
and solar output, acts before any outage, and needs no time. Its redispatch may move every unit, without ramp limits, and is again a dispatch at its
limits. A real operator also redispatches for cost at inputs inside the policy, which enlarges the part without data, and acts on a forecast some minutes
ahead, which reduces it. At an input inside the policy, none of the 176 single outages whose overloads redispatch can remove leads to a further trip, so nearly
all failures with one outage start outside by construction. The share of the inputs outside is a property of a schedule at its limits and of the forecast errors
of the model. One random branch in 25% of the hours and two in another 25% is far above real rates. Two test days and one test system are used, and
the AC model is a prototype that has not been compared with real cascades.
Seeds: 20261501 (new inputs and outages, with the day, the hour, and the kind of the runs), 20261502 (bootstrap), 990005 (stage repeat), and the stored ones
of the other scripts.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, argparse
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from collections import Counter
from multiprocessing import get_context
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import ac_cascade_model as acqss
import verified_actions as A
import n1_dispatch as N1
import n1_dispatch_with_risk_limit as B                                # sets the profile of day 4, here and in every worker
import stratified_sampling_day as gd
from n1_dispatch_day import transfer_factors
from stratified_sampling_one_hour import family_index, family_list

ELL, NL = A.ELL, 186
TOL = N1.LOAD_TOL
LIMITS = (0.90, 0.95, 1.05, 1.10)                                     # beside 1.00
SIZES = {"test": dict(n1=1500, action=1000, both=40, pairs=1250), "design": dict(n1=200, action=200, both=10, pairs=500)}
SEED, SEED_REPEAT, SEED_STORED = 20261501, 990005, {2: 20261372, 3: 20261373, 4: 20261452}
N_STORED = {2: (5, 5000), 3: (4, 100000), 4: (1, 400000)}             # batches, and runs an hour in each batch, of the stored runs of schedule n1
KEYS = {2: ("n1",), 3: ("n1", "action"), 4: ("n1", "action")}          # schedules of each day
TITLE = dict(n1="AC N-1 secure schedule", action="schedule with lower limits")
BLOCKS, STRESS, PART = 100, 0.90, 1 / 3
STRESSED, N_REPEAT = {3: range(16, 23), 4: range(17, 22)}, {True: 120, False: 40}     # item 8; inputs of the stage repeat at a stressed and at another hour
N_BOOT, N_INSIDE, K_LEAST = 10000, 10, 5
N1_CASE = 124                                                         # branch 79-80; after its outage branch 77-78 feeds buses 78 and 79 alone
FP = FB = None                                                        # parts of the network that no redispatch reaches, in every worker
say = lambda t: print(t, flush=True)
load = lambda *n: gd.load(os.path.join(HERE, "build", *n))
BUILD = os.path.join(HERE, "build", "day_ac_n1_outside")


# ------------------------------------------------------------------ network structure
def fixed_parts(g, unit):
    """After the outage of branch k (column; the last column stands for no outage), branch l feeds a part of the network without any unit alone
    (first array), and bus b lies in such a part (second array). The flow of l and the voltage of b then follow from the loads there and the
    voltage at the feeding bus, and no redispatch of the units changes the flow."""
    FP, FB, m = np.zeros((g.nl, g.nl + 1), bool), np.zeros((g.nb, g.nl + 1), bool), np.ones(g.nl, bool)

    def parts():
        return connected_components(csr_matrix((np.ones(int(m.sum())), (g.f[m], g.t[m])), shape=(g.nb, g.nb)), directed=False)

    for k in range(g.nl + 1):
        if k < g.nl:
            m[k] = False
        n0 = parts()[0]
        for l in np.flatnonzero(m):
            m[l] = False
            n, lab = parts()
            m[l] = True
            if n > n0:
                for j in (lab[g.f[l]], lab[g.t[l]]):
                    if not unit[lab == j].any():
                        FP[l, k] = True
                        FB[lab == j, k] = True
        if k < g.nl:
            m[k] = True
    return FP, FB


def _init(day, schedules, fp, fb):
    global FP, FB
    A._init(day, schedules)
    A.W.factors, A.W.reference, FP, FB = transfer_factors(A.W.g), {}, fp, fb


# ------------------------------------------------------------------ conditions after single outages at an input
def solve(st0, X, kind, i, loads=(1.0,)):
    """AC solutions after one outage, as solve_case of n1_dispatch.py, but at the loads and the solar output X and from the start st0. For each
    multiple of the load: None without a solution, else load that the units cannot cover (MW), voltages, and loading of every branch."""
    ac = A.W.ac
    st, ins, out = st0.copy(), ac.status.copy(), []
    b = int(ac.gbus[i]) if kind == "unit" else None
    if kind == "branch":
        ins[i] = False
    if kind == "unit":
        st.Pg[i], st.comm[i], st.q[b], ac.isreg[b] = 0.0, False, 0, False
    top, live = ac.topology(ins), np.ones(1, bool)
    try:
        with np.errstate(all="ignore"):
            for x in loads:
                st.Pl, st.Ql, st.Ps = x * X[0], x * X[1], X[2].copy()
                n, shed = dict.fromkeys(acqss.COUNTS, 0), np.zeros(4)
                ac.solve(top, st, live, live.copy(), n, shed, None)
                if n["collapse"]:
                    break
                out.append((shed[1] * ac.base, st.V.copy(), np.maximum(*(np.abs(s) for s in ac.flows(st, ins, np.ones(ac.nb, bool)))) / ac.rate))
    finally:
        if kind == "unit":
            ac.isreg[b] = True
    return out + [None] * (len(loads) - len(out))


def cases_of(pg):
    """Base case, the 177 branch outages that do not split the network, and the outages of the units in operation."""
    return [("base", -1)] + [("branch", int(k)) for k in np.flatnonzero(~A.W.factors[2])], [("unit", int(u)) for u in np.flatnonzero(pg > 1e-6)]


def column(kind, i):
    return i if kind == "branch" else NL


def tests(kind, i, r):
    """Tests of the criterion that a solution at 100% of the load fails, apart from loadings and voltages in parts that no redispatch reaches.
    Returns loading of the other branches (0 for the parts without a unit) and three truth values (no solution or a loading above the threshold,
    a low voltage, uncovered load)."""
    if r is None:
        return np.full(NL, np.inf), True, True, True
    short, V, x = r
    x, c = np.where(FP[:, column(kind, i)], 0.0, x), column(kind, i)
    return x, x.max() > 1.0 + TOL, V[~FB[:, c]].min() < (N1.V_BASE - N1.V_TOL if kind == "base" else N1.V_POST), short > N1.SHORT_TOL


def reference(h, key):
    """The same at the forecast: the loadings (cases by branches) and the tests that a case already fails there."""
    W = A.W
    if (h, key) not in W.reference:
        st0, X, (cs, units) = W.state(h, key), W.forecast(h), cases_of(W.sched[h, key]["pg"])
        x, t = [], []
        for kind, i in cs + units:
            a = tests(kind, i, solve(st0, X, kind, i)[0])
            x.append(a[0]); t.append(a[1:])
        W.reference[h, key] = cs, units, np.array(x)[:len(cs)] <= 1.0 + TOL, np.array(t)
    return W.reference[h, key]


def conditions(h, key, X, whole=True):
    """Where an input X of hour h lies if the schedule key is not changed. Returns
    [0] the largest loading after a single outage or without one, in multiples of the trip threshold, without the parts that no redispatch
        reaches (infinite if a power flow has no solution),
    [1] the same over all branches and over the single outages that meet the whole criterion at the forecast (count over all branches),
    [2] the lowest voltage in the parts that a redispatch reaches,
    [3] whether the input meets the whole AC N-1 criterion, apart from the parts that no redispatch reaches (0 yes; otherwise the first test that it
        fails: 1 loading after a branch outage or no solution, 2 voltage, 3 uncovered load, 4 outage of a unit, 5 no solution at 105%; -1 not computed),
    [4] outage and branch of [0], [5] number of outages without a solution, [6] net load over that of the forecast."""
    W = A.W
    st0, (cs, units, ok0, t0) = W.state(h, key), reference(h, key)
    bad0 = {x[1] for x in W.sched[h, key]["failed"] if x[0] == "branch"} if "failed" in W.sched[h, key] else set()
    top, allb, where, low, lost, short, vmin = 0.0, 0.0, (-1, -1), False, 0, False, np.inf
    for j, (kind, i) in enumerate(cs):
        r = solve(st0, X, kind, i)[0]
        x, _, v, s = tests(kind, i, r)
        if r is None:
            lost += 1; top = np.inf; where = (i, -1)
            allb = np.inf if kind == "branch" and i not in bad0 else allb
            continue
        x = np.where(ok0[j], x, 0.0)                                  # a loading above the threshold at the forecast does not count
        if x.max() > top:
            top, where = float(x.max()), (i, int(x.argmax()))
        if kind == "branch" and i not in bad0:
            allb = max(allb, float(r[2].max()))
        low |= v and not t0[j][1]; short |= s and not t0[j][2]
        vmin = min(vmin, float(r[1][~FB[:, column(kind, i)]].min()))
    f = W.forecast(h)
    net = (X[0].sum() - X[2].sum()) / (f[0].sum() - f[2].sum())
    code = -1
    if whole:
        code = 1 if top > 1.0 + TOL else 2 if low else 3 if short else 0
        for j, (kind, i) in enumerate(units if code == 0 else ()):
            r = solve(st0, X, kind, i, (1.0, N1.MARGIN))
            t = tests(kind, i, r[0])
            if any(a and not b for a, b in zip(t[1:], t0[len(cs) + j])):
                code = 4
                break
            if r[1] is None or r[1][0] > N1.SHORT_TOL:
                code = 5
                break
        for kind, i in cs if code == 0 else ():
            r = solve(st0, X, kind, i, (1.0, N1.MARGIN))
            if r[1] is None or r[1][0] > N1.SHORT_TOL:
                code = 5
                break
    return top, allb, vmin, code, where, lost, net


# ------------------------------------------------------------------ tasks
def input_task(a):
    """Conditions at n new random inputs of hour h."""
    h, key, ss, n = a
    W, t0 = A.W, time.process_time()
    X = W.inputs(h, np.random.default_rng(ss).standard_normal((n, W.g.udim)))
    return "inputs", h, key, [conditions(h, key, [x[i] for x in X], whole=key == "n1") for i in range(n)], time.process_time() - t0


def failure_task(a):
    """The failures of one stored task of n direct runs. Its inputs are drawn again from the seed, the runs whose outages belong to a stored failure of
    this hour are repeated, and the conditions at the inputs of the failures are computed."""
    h, key, ss, n, fams = a
    W, t0 = A.W, time.process_time()
    g, st, out = W.g, W.state(h, key), []
    U = np.random.default_rng(ss).standard_normal((n, g.udim))
    fam = family_index(U, g.nl)[0]
    c = np.flatnonzero(np.isin(fam, fams))
    X, o = W.inputs(h, U[c]), g.initiating(U[c])[0]
    for j, i in enumerate(c):
        x = [y[j] for y in X]
        u, l, _ = W.cascade(st, *x, np.flatnonzero(o[j]))
        if not max(u, l) <= ELL:
            out.append((float(u), float(l), int(fam[i]), conditions(h, key, x, whole=key == "n1")))
    return "failures", h, key, out, time.process_time() - t0


def redispatch(h, X, s0):
    """Dispatch procedure of n1_dispatch.py (secure_task with the outages of branches and of units) with the input X in place of the forecast, started
    from the schedule s0. Parts of the network that no redispatch reaches are left out of the tests and of the tightening."""
    W = A.W
    g, ac = W.g, W.ac
    old = g.Pload[h].copy(), g.Psol[h].copy()
    g.Pload[h], g.Psol[h] = X[0] * W.mva, X[2] * W.mva
    best = None
    try:
        w, share, limit = N1.shares(s0["pg"], g.Pmax), s0["share"], np.full((g.nl, g.nl + g.ng), N1.LIMIT)
        for j in range(N1.ROUNDS):
            pg, _ = N1.dispatch(h, N1.RESERVE, limit, share, w)
            if pg is None:
                break
            on = pg > 1e-6
            start, base = ac.base_state(np.where(on, pg, 0.0) / W.mva, on, *X)
            s = base["state"]
            share = float((s.Pg.sum() + s.Ps.sum() - s.Pl.sum()) / s.Pl.sum())
            cs, units = cases_of(pg)
            r = [tests(kind, i, solve(start, X, kind, i)[0]) for kind, i in cs + units]
            failed = sum(any(t[1:]) for t in r)
            if not failed:                                            # the solution at 105% of the load is tested last
                for kind, i in cs + units:
                    q = solve(start, X, kind, i, (1.0, N1.MARGIN))[1]
                    failed += q is None or q[0] > N1.SHORT_TOL
            if best is None or (failed, pg @ g.cost) < (best["failed"], best["cost"]):
                best = dict(pg=pg, cost=float(pg @ g.cost), failed=int(failed), flows=sum(bool(t[1]) for t in r), start=start, round=j + 1)
            if not failed:
                break
            w = (1 - N1.DAMP) * w + N1.DAMP * N1.shares(pg, g.Pmax)
            for (kind, i), t in zip(cs + units, r):
                if kind != "base" and np.isfinite(t[0]).all():
                    l, k = np.flatnonzero(t[0] > 1.0 + TOL), i if kind == "branch" else g.nl + i
                    limit[l, k] = np.maximum(limit[l, k] * N1.AIM / t[0][l], N1.LIMIT_MIN)
    finally:
        g.Pload[h], g.Psol[h] = old
    return best


def outcome(st, X, out):
    """Whether one run of the cascade model is a failure, and whether a branch trips after the initiating outages."""
    ac = A.W.ac
    r = ac.run(st, *X, out, factor=1.0)
    e = r["ens"]
    if r["collapse"]:
        e = max(e, ac.run(st, *X, out, factor=1.0, local=True)["ens"])
    return not e <= ELL, r["ngen"] > 0


def both_task(a):
    """One input with the unchanged schedule and with the schedule that the policy would use there. The same outages are run for both schedules: none,
    all 186 single branches, and m random pairs."""
    h, U, ss, m = a
    W, t0 = A.W, time.process_time()
    X = [x[0] for x in W.inputs(h, U[None])]
    c = conditions(h, "n1", X, whole=False)
    rng = np.random.default_rng(ss)
    p = rng.integers(NL, size=m)
    q = rng.integers(NL - 1, size=m)
    outs = [np.zeros(0, int)] + [np.array([k]) for k in range(NL)] + [np.array(x) for x in zip(p, q + (q >= p))]
    t1 = time.process_time()
    old = np.array([outcome(W.state(h, "n1"), X, o) for o in outs]).T   # rows: failure, further trip
    t2 = time.process_time()
    new, info = old, None
    if c[0] > 1.0 + TOL:
        s = redispatch(h, X, W.sched[h, "n1"])
        info = dict(failed=-1, flows=-1) if s is None else {k: s[k] for k in ("failed", "flows", "round", "cost")}
        info["sec"] = time.process_time() - t2
        if s is not None:                                             # otherwise the schedule stays, and the input is counted as one without a schedule
            new = np.array([outcome(s["start"], X, o) for o in outs]).T
    return "both", h, "n1", dict(c=c, old=np.packbits(old), new=np.packbits(new), shape=old.shape, info=info, runs=t2 - t1), time.process_time() - t0


def run_task(a):
    return {"inputs": input_task, "failures": failure_task, "both": both_task}[a[0]](a[1:])


# ------------------------------------------------------------------ stored schedules and runs
def stored(day):
    """Schedules of the day by (hour, name), the stored direct runs by (hour, name), and the seeds and sizes of their tasks."""
    S, R, T = {}, {}, {}
    if day == 2:
        S.update({(h, v): s for h, v, _, s in load("day_ac_n1_day2", "secure.pkl") if v == "n1"})
        R.update({(h, "n1"): r for h, r in N1.merge([load("day_ac_n1_day2", f"risk_n1_{j}.pkl") for j in range(5)]).items()})
    if day == 3:
        S.update({(h, v): s for h, v, _, s in load("day_ac_n1", "secure.pkl") if v == "n1"})
        R.update({(h, "n1"): r for h, r in N1.merge([load("day_ac_n1", f"risk_n1_{j}.pkl") for j in range(4)]).items()})
    if day == 4:
        S.update({(h, "n1"): s for h, k, _, s in load("day_ac_n1_risk_day4", "schedules.pkl") if k == B.N1_SETTING})
        R.update({(h, "n1"): r for h, r in load("day_ac_cvar_day4", "n1.pkl").items()})
    batches, n = N_STORED[day]
    for h in range(24):
        T[h, "n1"] = [(s, A.TASK) for j in range(batches) for s in np.random.SeedSequence(SEED_STORED[day] if day == 4 else [SEED_STORED[day], 0, j]).spawn(24)[h].spawn(n // A.TASK)]
    if day != 2:
        name, sq = "day_ac_n1_risk" + B.NAME[day], np.random.SeedSequence(B.SEED[day]).spawn(24)
        sch = {(h, k): s for h, k, _, s in load(name, "schedules.pkl")}
        for h in range(24):
            ver = load(name, f"hour{h}.pkl")["ver"]
            v, seeds = ver[-1], sq[h].spawn(4)                        # three attempts were planned, and one more sequence for further runs
            S[h, "action"], R[h, "action"] = sch[h, v["key"]], v["runs"]
            calls = -(-v["n"] // A.N_CALL)
            more = max(B.N_LEAST - calls * A.N_CALL, 0) // A.TASK if v["state"] == "accepted" else 0
            T[h, "action"] = [(s, A.TASK) for s in seeds[len(ver) - 1].spawn(calls * A.N_CALL // A.TASK)] + [(s, A.TASK) for s in seeds[3].spawn(more)]
    for k in T:
        assert R[k]["n"] == sum(n for _, n in T[k]), (day, k, R[k]["n"], sum(n for _, n in T[k]))
    return S, R, T


def failed_runs(r):
    return ~(np.maximum(r["u"], r["l"]) <= ELL)


def balanced_inputs(g, W, h, n, ss):
    """n inputs of hour h, two from each of n/2 groups of equal size of BLOCKS n random inputs sorted by net load. Every random input has the same
    probability of being chosen, so the mean over the n inputs is unbiased."""
    rng = np.random.default_rng(ss)
    U = rng.standard_normal((BLOCKS * n, g.udim))
    X = W.inputs(h, U)
    U = U[np.argsort(X[0].sum(1) - X[2].sum(1), kind="stable")]
    return [U[2 * BLOCKS * j + i] for j in range(n // 2) for i in rng.choice(2 * BLOCKS, 2, replace=False)]


def runs(day, procs, size, hours, build, S, R, T, names, parts):
    """All tasks of a day, stored for each hour as soon as its tasks are complete."""
    W = A.Worker(day, S)
    W.factors = transfer_factors(W.g)
    fp, fb = fixed_parts(W.g, np.bincount(W.ac.gbus, minlength=W.g.nb) > 0)
    path = lambda what, key, h: os.path.join(build, f"{what}_{key}_{h:02d}.pkl")
    order = {"failures": 0, "inputs": 1, "both": 2}
    left, got, tasks = {}, {}, []
    for h in hours:
        for key in names:
            for what in parts if key == "n1" else [p for p in parts if p != "both"]:
                if os.path.exists(path(what, key, h)):
                    continue
                if what == "failures":
                    fams = np.unique(R[h, key]["fam"][failed_runs(R[h, key])])
                    t = [(what, h, key, s, n, fams) for s, n in T[h, key]] if fams.size else []
                elif what == "inputs":
                    t = [(what, h, key, s, 50) for s in np.random.SeedSequence([SEED, day, h, int(key == "action")]).spawn(size[key] // 50)]
                else:
                    sq = np.random.SeedSequence([SEED, day, h, 2]).spawn(size["both"] + 1)
                    t = [(what, h, u, s, size["pairs"]) for u, s in zip(balanced_inputs(W.g, W, h, size["both"], sq[-1]), sq)]
                left[what, key, h], got[what, key, h] = len(t), []
                tasks += t
                if not t:
                    gd.store(path(what, key, h), [])
    tasks.sort(key=lambda t: order[t[0]])
    t0, sec = time.time(), Counter()
    with get_context("spawn").Pool(procs, _init, (day, S, fp, fb)) as pool:
        for what, h, key, x, s in pool.imap_unordered(run_task, tasks, chunksize=1):
            k = what, key, h
            got[k] += x if isinstance(x, list) else [x]
            sec[what, key] += s
            left[k] -= 1
            if not left[k]:
                gd.store(path(*k), got.pop(k))
                say(f"  day {day}, {h:2d} h, {what} of {key} stored, {time.time() - t0:.0f} s")
    say(f"day {day}: processor time in hours " + ", ".join(f"{a} of {b} {v / 3600:.2f}" for (a, b), v in sec.items()))


# ------------------------------------------------------------------ results
def exact(k, n):
    """Share with its exact 95% interval (Clopper-Pearson)."""
    return k / n, (float(stats.beta.ppf(0.025, k, n - k + 1)) if k else 0.0), (float(stats.beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0)


def quotient(a, b):
    """Quotient of two independent estimates (value, lower, upper) with a 95% interval from their intervals on the log scale (method of variance
    estimates recovery). If an estimate or a lower limit is zero or infinite, the interval goes from the outer ends of the two."""
    div = lambda x, y: np.inf if y == 0 or x == np.inf else float(x / y)
    if min(a[0], a[1], b[0], b[1]) <= 0 or np.inf in (a[0], b[0]):
        return div(a[0], b[0]), div(a[1], b[2]) if a[1] < np.inf else 0.0, div(a[2], b[1])
    with np.errstate(divide="ignore"):
        la, lb = np.log(a), np.log(b)
    d = la[0] - lb[0]
    return tuple(float(np.exp(x)) for x in (d, d - np.hypot(la[0] - la[1], lb[2] - lb[0]), d + np.hypot(la[2] - la[0], lb[0] - lb[1])))


def other(x):
    return 1 - x[0], 1 - x[2], 1 - x[1]


def odds(x):
    return tuple(v / (1 - v) if v < 1 else np.inf for v in x)


def outside(c, name):
    """Truth values by input: outside the policy with one definition (a limit, "all branches", "whole", or "voltage" for a voltage below 0.90 p.u.)."""
    f = {"all branches": lambda x: x[1] > 1.0 + TOL, "whole": lambda x: x[3] > 0, "voltage": lambda x: x[2] < N1.V_POST}.get(name, lambda x: x[0] > name + TOL)
    return np.array([f(x) for x in c], bool)


def shares(D, key, cells, name, rng, use=None):
    """Share of the inputs outside, share of the failures that start there, and the ratio and the factors that follow, over the hours in cells."""
    n = np.array([len(D[d]["inputs", key, h]) for d, h in cells])
    k = np.array([outside(D[d]["inputs", key, h], name).sum() for d, h in cells])
    N = np.array([D[d]["N", key][h] for d, h in cells])
    O, K = np.zeros(len(cells), int), np.zeros(len(cells), int)
    for j, (d, h) in enumerate(cells):
        f = [x for x in D[d]["failures", key, h] if use is None or use(x)]
        O[j], K[j] = outside([x[3] for x in f], name).sum(), len(f)
    r = dict(n=int(n.sum()), s=exact(int(k.sum()), int(n.sum())), O=int(O.sum()), K=int(K.sum()), N=int(N.sum()))
    if not r["K"] or not k.sum():
        return r
    w, I, sh = (1 / N) / (1 / N).mean(), K - O, k / n                 # equal weights if the hours have equal numbers of runs
    q = lambda x: (float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5)))
    b = rng.binomial(n, sh, (N_BOOT, n.size)) / n
    Ob, Ib = rng.poisson(O, (N_BOOT, n.size)) * w, rng.poisson(I, (N_BOOT, n.size)) * w
    with np.errstate(all="ignore"):
        r["f"] = exact(r["O"], r["K"]) if (N == N[0]).all() else ((O * w).sum() / (K * w).sum(), *q(Ob.sum(1) / (Ob + Ib).sum(1)))
        r["ratio"], r["factor"], r["zero"] = quotient(odds(r["f"]), odds(r["s"])), quotient(other(r["s"]), other(r["f"])), quotient((1.0,) * 3, other(r["f"]))
        m = n - k >= N_INSIDE
        r["hours"] = int(m.sum())
        if min(O.sum(), I.sum()) >= K_LEAST:
            r["within"] = ((O * w * (1 - sh)).sum() / (I * w * sh).sum(), *q((Ob * (1 - b)).sum(1) / (Ib * b).sum(1)))
        if min(O[m].sum(), I[m].sum()) >= K_LEAST:
            r["hourly"] = ((K * w)[m].sum() / (I * w / (1 - sh))[m].sum(), *q((Ob + Ib)[:, m].sum(1) / (Ib / (1 - b))[:, m].sum(1)))
    return r


def text(x, f="{:.3g}"):
    return "not given" if x is None else f.format(x[0]) + " [" + f.format(x[1]) + ", " + f.format(x[2]) + "]"


def line(r):
    a = f"s {text(r['s'], '{:.4f}')} of {r['n']} inputs"
    if "f" not in r:
        return a + f"; {r['O']} of {r['K']} failures outside"
    return (a + f"; f {text(r['f'], '{:.4f}')}, {r['O']} of {r['K']} failures; ratio {text(r['ratio'])}, within the hours {text(r.get('within'))}; factor {text(r['factor'])}, "
            f"hour by hour {text(r.get('hourly'))} ({r['hours']} hours); factor with the inputs outside counted as safe {text(r['zero'])}")


def with_policy(D, cells):
    """Item 7 over the hours in cells: the risk of the unchanged schedule and the risk with the policy, from the same inputs and outages."""
    size = np.array([len(x) for x in family_list(NL)])
    case = np.ones(NL, bool); case[D["split"]] = False; case[N1_CASE] = False          # the 176 single outages whose overloads redispatch can remove
    m, new = len(cells), dict(old=0, new=0)
    E, V = {k: np.zeros((m, 4)) for k in ("old", "new", "gap")}, {k: np.zeros((m, 4)) for k in ("old", "new", "gap")}
    R = dict(n=0, outside=0, whole=0, flows=0, both=np.zeros((2, 2, 2), int), trips={k: np.zeros((m, 3)) for k in ("old", "new")},
             single={k: np.zeros(2, int) for k in ("old", "new")}, inside=np.zeros(2, int), out=np.zeros(2, int), fails={k: np.zeros(3, int) for k in ("old", "new")})
    for a, (d, h) in enumerate(cells):
        Y = dict(old=[], new=[], gap=[])
        for x in sorted(D[d]["both", "n1", h], key=lambda x: x["c"][6]):               # neighbors are the two inputs of one group
            z = {k: np.unpackbits(x[k])[: 2 * x["shape"][1]].reshape(x["shape"]).astype(bool) for k in ("old", "new")}
            parts = [slice(0, 1), slice(1, 1 + NL), slice(1 + NL, None)]
            for k in z:
                y = np.array([z[k][0, p].mean() for p in parts]) * (0.5, 0.25, 0.25)
                Y[k].append([*y, y.sum()])
                R["trips"][k][a] += [z[k][1, p].mean() / len(D[d]["both", "n1", h]) for p in parts]
                R["fails"][k] += [int(z[k][0, p].sum()) for p in parts]
                R["single"][k] += [int(z[k][1, 1:1 + NL][case].sum()), int(case.sum())]
            Y["gap"].append(np.subtract(Y["old"][-1], Y["new"][-1]))
            for j, p in enumerate(parts[1:]):
                R["both"][j] += np.array([[(~z["old"][0, p] & ~z["new"][0, p]).sum(), (~z["old"][0, p] & z["new"][0, p]).sum()],
                                          [(z["old"][0, p] & ~z["new"][0, p]).sum(), (z["old"][0, p] & z["new"][0, p]).sum()]])
            away = x["c"][0] > 1.0 + TOL
            R["out" if away else "inside"] += [1, int(z["old"][1, 1:1 + NL][case].any() or z["old"][1, 0])]
            R["n"] += 1; R["outside"] += away
            if x["info"]:
                R["whole"] += x["info"]["failed"] == 0; R["flows"] += x["info"]["flows"] == 0
        for k in Y:
            y = np.array(Y[k])
            E[k][a], V[k][a] = y.mean(0), ((y[::2] - y[1::2]) ** 2 / 4).sum(0) / (len(y) / 2) ** 2
    for j, name in enumerate(("none", "one", "two", "all")):
        k = sum(name == "all" or size[x[2]] == j for d, h in cells for x in D[d]["failures", "n1", h])
        N = sum(D[d]["N", "n1"][h] for d, h in cells)
        r = {v: (E[v][:, j].mean(), 1.96 * np.sqrt(V[v][:, j].sum()) / m) for v in E}
        r["direct"] = exact(k, N)
        if r["new"][0] > 0 and k:
            z = np.exp(np.hypot(r["new"][1] / r["new"][0], 1.96 / np.sqrt(k)))
            r["share"] = r["new"][0] * N / k, r["new"][0] * N / k / z, r["new"][0] * N / k * z
        R[name] = r
    return R


def with_policy_lines(r):
    say(f"    {r['n']} inputs, {r['outside']} outside; a schedule that meets the whole criterion found at {r['whole']} of them, one without a loading above a threshold at {r['flows']}")
    for j, (name, label) in enumerate((("all", "all runs"), ("one", "runs with one outage"), ("two", "runs with two"), ("none", "runs with none"))):
        x = r[name]
        say(f"    risk from {label}: direct runs {text(x['direct'], '{:.3e}')}, unchanged schedule at these inputs {x['old'][0]:.3e} +- {x['old'][1]:.1e}, with the policy {x['new'][0]:.3e} +- {x['new'][1]:.1e}, "
            f"difference {x['gap'][0]:.3e} +- {x['gap'][1]:.1e}; policy over direct runs {text(x.get('share'))}")
    for j, label in enumerate(("one outage", "two outages")):
        (a, b), (c, e) = r["both"][j]
        say(f"    {label}: failures with the unchanged schedule only {c}, with the policy only {b}, with both {e}, with neither {a}")
    for k, label in (("old", "unchanged schedule"), ("new", "policy")):
        say(f"    {label}: share of the runs with a further trip after none, one, two outages " + ", ".join(f"{v:.5f}" for v in r["trips"][k].mean(0))
            + f"; after one of the 176 single outages whose overloads redispatch can remove {r['single'][k][0]} of {r['single'][k][1]} runs; failures after none, one, two {r['fails'][k].tolist()}")
    say(f"    test of the first definition in the cascade model: inputs inside with a further trip after such an outage or without one {r['inside'][1]} of {r['inside'][0]}, inputs outside {r['out'][1]} of {r['out'][0]}")


def tables(days, build):
    D, g, rng, keys = {}, None, np.random.default_rng(SEED + 1), KEYS[days[0]]
    for d in days:
        S, R, T = stored(d)
        g = gd.DayGrid(d)
        D[d] = {(what, key, h): gd.load(os.path.join(build(d), f"{what}_{key}_{h:02d}.pkl")) for what in ("failures", "inputs", "both") for key in keys for h in range(24)
                if what != "both" or key == "n1"}
        for key in keys:
            D[d]["N", key] = {h: R[h, key]["n"] for h in range(24)}
            for h in range(24):                                       # the failures found again must be the stored ones
                r = R[h, key]
                m = failed_runs(r)
                assert sorted(zip(r["u"][m].tolist(), r["l"][m].tolist(), r["fam"][m].tolist())) == sorted(x[:3] for x in D[d]["failures", key, h]), (d, key, h)
        net = (g.Pload - g.Psol).sum(1)
        D[d]["stressed"] = [h for h in range(24) if net[h] >= STRESS * net.max()]
        say(f"day {d}: stressed hours {D[d]['stressed']}, forecast net load {net.min():.0f} to {net.max():.0f} MW; failures found again, equal to the stored ones: "
            + ", ".join(f"{TITLE[key]} {sum(len(D[d]['failures', key, h]) for h in range(24))} in {sum(D[d]['N', key].values())} runs" for key in keys))
    D["split"] = np.flatnonzero(transfer_factors(g)[2])
    size = np.array([len(x) for x in family_list(NL)])
    sets = {f"day {d}": [(d, h) for h in range(24)] for d in days}
    if len(days) > 1:
        sets["both days"] = [(d, h) for d in days for h in range(24)]
    sets["stressed hours"] = [(d, h) for d in days for h in D[d]["stressed"]]
    sets["other hours"] = [(d, h) for d in days for h in range(24) if h not in D[d]["stressed"]]
    by_day = {f"stressed hours of day {d}": [(d, h) for h in D[d]["stressed"]] for d in days} if len(days) > 1 else {}
    title = lambda t: say("=" * 100 + "\n" + t)
    title("1. MAIN NUMBERS. AC N-1 secure schedule, first definition")
    main_f = None
    for t, c in {**sets, **by_day}.items():
        r = shares(D, "n1", c, 1.0, rng)
        main_f = r["f"] if t == "stressed hours" else main_f
        say(f"  {t}: {line(r)}")
    title("2. The same by the number of initiating outages")
    for t, c in sets.items():
        for j in (2, 1, 0):
            say(f"  {t}, {j}: {line(shares(D, 'n1', c, 1.0, rng, lambda x: size[x[2]] == j))}")
    title("3. Other limits on the flows, the count over all branches, the second definition (whole), and a voltage below 0.90 p.u. after a single outage alone")
    for t, c in sets.items():
        for name in (*LIMITS, "all branches", "whole", "voltage"):
            say(f"  {t}, {name}: {line(shares(D, 'n1', c, name, rng))}")
    title("4. Other losses, first definition")
    for t, c in sets.items():
        for name, use in (("uniform rule alone", lambda x: x[0] > ELL), ("local rule alone", lambda x: x[1] > ELL), ("ENS above 1,000 MWh", lambda x: max(x[0], x[1]) > 1000.0)):
            say(f"  {t}, {name}: {line(shares(D, 'n1', c, 1.0, rng, use))}")
    title("5. Schedule with lower limits after branch outages (n1_dispatch_with_risk_limit.py)")
    for t, c in sets.items() if len(keys) > 1 else ():
        for name in sorted((*LIMITS, 1.0)):
            say(f"  {t}, {name}: {line(shares(D, 'action', c, name, rng))}")
    title("6. Risk with the policy (the unchanged schedule and a redispatch at the inputs outside, same inputs and outages)")
    main_r = None
    for t, c in {**sets, **by_day}.items():
        say(f"  {t}")
        r = with_policy(D, c)
        main_r = r if t == "stressed hours" else main_r
        with_policy_lines(r)
    title("7. The two statements set before the run, stressed hours")
    call = lambda x: "supported" if x[1] >= PART else "contradicted" if x[2] < PART else "undecided"
    x = other(main_r["all"]["share"])
    say(f"  statement A, share of the risk of the unchanged schedule that starts at inputs outside the policy: {text(main_f, '{:.4f}')}, {call(main_f)}")
    say(f"  statement B, share of this risk by which the risk with the policy is lower: {text(x, '{:.4f}')}, {call(x)}")
    title("8. Outage and branch of the largest loading, first definition, the most frequent ones among the new inputs outside (bus numbers)")
    name = lambda i: "none" if i < 0 else f"{g.f[i] + 1}-{g.t[i] + 1}"
    for t, c in sets.items():
        q = Counter(x[4] for d, h in c for x in D[d]["inputs", "n1", h] if x[0] > 1.0 + TOL)
        say(f"  {t}: " + ", ".join(f"outage of {name(i)}, loading of {name(l)}: {v / sum(q.values()):.3f}" for (i, l), v in q.most_common(6)))
    title("9. Hours. s with interval, failures and those outside, first failing test among the new inputs (0 none, 1 loading or no solution, 2 voltage, 3 uncovered load, 4 outage of a unit, 5 load of 105%), "
          "median and largest loading, schedule with lower limits, risks")
    rows = []
    for d in days:
        for h in range(24):
            a, b, e = shares(D, "n1", [(d, h)], 1.0, rng), shares(D, "action", [(d, h)], 1.0, rng) if len(keys) > 1 else None, with_policy(D, [(d, h)])["all"]
            c = D[d]["inputs", "n1", h]
            f = [x[3] for x in D[d]["failures", "n1", h]]
            code, top = Counter(x[3] for x in c), np.array([x[0] for x in c])
            say(f"  day {d} {h:2d} h{' *' if h in D[d]['stressed'] else '  '} {text(a['s'], '{:.3f}')}  {a['K']} {a['O']}; tests " + " ".join(f"{k}:{v}" for k, v in sorted(code.items()))
                + f"; loading {np.median(top):.3f} {top.max():.3f}, without a solution {sum(x[5] > 0 for x in c)}; " + (f"lower limits s {b['s'][0]:.3f}, failures {b['K']} {b['O']}; " if b else "")
                + f"risk {e['direct'][0]:.2e}, at the inputs of item 7 {e['old'][0]:.2e}, with the policy {e['new'][0]:.2e}")
            if len(keys) == 1:
                continue
            rows.append([d, h, int(h in D[d]["stressed"]), a["n"], *a["s"], a["N"], a["K"], a["O"]] + [float(outside(c, x).mean()) for x in (*LIMITS, "all branches", "whole", "voltage")]
                        + [int(outside(f, x).sum()) for x in (*LIMITS, "all branches", "whole", "voltage")] + [b["s"][0], b["N"], b["K"], b["O"], e["old"][0], e["new"][0]])
    other_names = [f"{x:.2f}" for x in LIMITS] + ["all_branches", "whole", "voltage"]
    cols = ["day", "h", "stressed", "inputs", "s", "s_lo", "s_hi", "runs", "failures", "failures_outside"] + [f"s_{x}" for x in other_names] + [f"failures_{x}" for x in other_names] \
        + ["low_s", "low_runs", "low_failures", "low_failures_outside", "risk_unchanged_item7", "risk_policy_item7"]
    return cols, rows


# ------------------------------------------------------------------ stages repeat and added (written after the results had been read)
def repeat(procs):
    """Item 7 with new inputs and outages, stored for each hour in build/day_ac_n1_outside/repeat/."""
    build = os.path.join(BUILD, "repeat")
    os.makedirs(build, exist_ok=True)
    for d in (3, 4):
        t0, S = time.time(), {k: v for k, v in stored(d)[0].items() if k[1] == "n1"}
        W = A.Worker(d, S)
        W.factors = transfer_factors(W.g)
        fp, fb = fixed_parts(W.g, np.bincount(W.ac.gbus, minlength=W.g.nb) > 0)
        path, left, got, tasks = lambda h: os.path.join(build, f"day{d}_{h:02d}.pkl"), {}, {}, []
        for h in range(24):
            if not os.path.exists(path(h)):
                n = N_REPEAT[h in STRESSED[d]]
                sq = np.random.SeedSequence([SEED_REPEAT, d, h]).spawn(n + 1)
                tasks += [("both", h, u, s, SIZES["test"]["pairs"]) for u, s in zip(balanced_inputs(W.g, W, h, n, sq[-1]), sq)]
                left[h], got[h] = n, []
        with get_context("spawn").Pool(procs, _init, (d, S, fp, fb)) as pool:
            for _, h, _, x, _ in pool.imap_unordered(run_task, tasks, chunksize=1):
                got[h].append(x)
                left[h] -= 1
                if not left[h]:
                    gd.store(path(h), got.pop(h))
        say(f"day {d}: {len(tasks)} inputs, {time.time() - t0:.0f} s")


def bits(x, k):
    """Failures (first row) and further trips (second row) of the runs of one input with the unchanged schedule ("old") or with the policy ("new")."""
    return np.unpackbits(x[k])[: 2 * x["shape"][1]].reshape(x["shape"]).astype(bool)


WEIGHT = (0.5, 0.25, 0.25)                                            # probability of no, one, and two initiating outages


def parts(y):
    """Part of the risk from the runs without an outage, with one, and with two, from the truth values y of the runs of one input."""
    return np.array([WEIGHT[0] * y[0], WEIGHT[1] * y[1:1 + NL].mean(), WEIGHT[2] * y[1 + NL:].mean()])


def moments(rec):
    """Means of the risks (unchanged, policy), the covariance matrix of these means from the pairs of inputs of one group, the number of inputs, and the
    means by number of outages."""
    z = np.array([[parts(bits(x, k)[0]) for k in ("old", "new")] for x in sorted(rec, key=lambda x: x["c"][6])])
    y = z.sum(2)
    e = (y[::2] - y[1::2]) / 2
    return y.mean(0), e.T @ e / (len(y) / 2) ** 2, len(y), z.mean(0)


def added():
    """Numbers that were added after the results had been read, from the stored results of the stages runs and repeat and the table of the stage tables."""
    g = gd.DayGrid(3)
    split = np.flatnonzero(transfer_factors(g)[2])
    case = np.ones(NL, bool); case[split] = False; case[N1_CASE] = False
    fam = family_list(NL)
    size = np.array([len(x) for x in fam])
    cells = [(d, h) for d in (3, 4) for h in range(24)]
    F, I = ({(key, *c): gd.load(os.path.join(BUILD, f"day{c[0]}", f"{what}_{key}_{c[1]:02d}.pkl")) for c in cells for key in ("n1", "action")} for what in ("failures", "inputs"))
    P = {c: gd.load(os.path.join(BUILD, f"day{c[0]}", f"both_n1_{c[1]:02d}.pkl")) for c in cells}
    Q = {c: gd.load(os.path.join(BUILD, "repeat", f"day{c[0]}_{c[1]:02d}.pkl")) for c in cells}
    L = np.genfromtxt(folders.table("ac_model_studies", "day_ac_n1_outside.dat"), names=True)
    stressed = [c for c in cells if c[1] in STRESSED[c[0]]]
    by_day = {d: [c for c in cells if c[0] == d] for d in (3, 4)}
    sets = {"day 3": by_day[3], "day 4": by_day[4], "both days": cells, "stressed hours": stressed}
    title = lambda t: say("=" * 100 + "\n" + t)

    title("1. Inputs of item 7 and further trips after single outages with the policy")
    t, n, left = Counter(), Counter(), Counter()
    for c in cells:
        for x in P[c]:
            z, k = bits(x, "new"), "inside" if x["info"] is None else "secure" if x["info"]["failed"] == 0 else "none"
            n[k] += 1; t[k] += int(z[1, 1:1 + NL][case].sum())
            n[c] += k == "none"
            left.update(f"{g.f[l] + 1}-{g.t[l] + 1}" for l in np.flatnonzero(z[1, 1:1 + NL] & ~case))
    say(f"  inside the policy {n['inside']} inputs, outside with a secure schedule {n['secure']}, outside without one {n['none']} ({', '.join(f'{n[c]} at {c[1]} h of day {c[0]}' for c in cells if n[c])})")
    say(f"  further trips after one of the 176 outages: {t['inside']}, {t['secure']}, and {t['none']} at these inputs; after the other single outages {', '.join(f'{v} after the outage of {k}' for k, v in left.most_common())}")

    title("2. Failures of the direct runs with one outage, and failures that start inside")
    for d in (3, 4):
        one, inside = Counter(), Counter()
        for c in by_day[d]:
            for _, _, f, q in F[("n1", *c)]:
                o, out = fam[f], q[0] > 1 + TOL
                if len(o) == 1:
                    one["split" if o[0] in split else "79-80" if o[0] == N1_CASE else "176", bool(out)] += 1
                if not out:
                    inside[any(b in split for b in o)] += 1
        say(f"  day {d}: one of the 176 outages {one['176', True]} outside and {one['176', False]} inside, a branch that splits the network {one['split', True]} and {one['split', False]}, branch 79-80 {one['79-80', True]} and {one['79-80', False]}; "
            f"failures that start inside, pairs with a branch that splits the network {inside[True]}, other pairs {inside[False]}")

    title("3. Risk given an input outside over the risk given one inside, from the inputs of item 7")
    for name in ("both days", "stressed hours"):
        a = {True: [], False: []}
        for c in sets[name]:
            for x in P[c]:
                a[x["c"][0] > 1 + TOL].append(parts(bits(x, "old")[0]).sum())
        m = {k: (np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v)), len(v)) for k, v in a.items()}
        q, e = m[True][0] / m[False][0], np.hypot(m[True][1] / m[True][0], m[False][1] / m[False][0])
        say(f"  {name}: outside {m[True][0]:.2e} ({m[True][2]} inputs), inside {m[False][0]:.2e} ({m[False][2]}), ratio {text((q, q * np.exp(-1.96 * e), q * np.exp(1.96 * e)), '{:.2f}')}")

    title("4. Smaller outage probabilities (one outage ten times and two outages a hundred times less likely)")
    for name, c in sets.items():
        O, K = np.zeros(3), np.zeros(3)
        for x in c:
            for _, _, f, q in F[("n1", *x)]:
                K[size[f]] += 1; O[size[f]] += q[0] > 1 + TOL
        y, N = np.mean([np.mean([parts(bits(v, "new")[0]) for v in P[x]], 0) for x in c], 0), N_STORED[4][1] * len(c)
        for label, w in (("of the model", (1, 1, 1)), ("smaller", ((1 - 0.025 - 0.0025) / 0.5, 0.1, 0.01))):
            w = np.array(w, float)                                    # one outage at 0.025 instead of 0.25, two at 0.0025 instead of 0.25, none at the rest
            say(f"  {name}, probabilities {label}: risk {(K * w).sum() / N:.3e}, share that starts outside {(O * w).sum() / (K * w).sum():.4f}, risk with the policy {(y * w).sum():.3e}, over the risk {(y * w).sum() / ((K * w).sum() / N):.3f}")

    title("5. Shares by hour")
    s, f = (np.array([[np.mean([(x if what is I else x[3])[0] > 1 + TOL for x in what["n1", d, h]]) for h in range(24)] for d in (3, 4)]) for what in (I, F))
    for j, d in enumerate((3, 4)):
        say(f"  day {d}: inputs outside {s[j].min():.3f} ({s[j].argmin()} h) to {s[j].max():.3f} ({s[j].argmax()} h), failures outside from {f[j].min():.3f} ({f[j].argmin()} h); stressed hours, inputs "
            + ", ".join(f"{v:.3f}" for v in s[j, list(STRESSED[d])]) + ", failures " + ", ".join(f"{v:.3f}" for v in f[j, list(STRESSED[d])]))

    title("6. Largest loading after no or one outage at the stressed hours, quantiles 5, 25, 50, 75, and 95%")
    for name, x in (("inputs", [q[0] for c in stressed for q in I[("n1", *c)]]), ("failures", [q[3][0] for c in stressed for q in F[("n1", *c)]])):
        say(f"  {name} " + ", ".join(f"{v:.3f}" for v in np.percentile(x, [5, 25, 50, 75, 95])))

    title("7. Ratio and factor of item 5 at every hour")
    rows, above, below, full = [], [], [], []
    for r in L:
        d, h, m, K, O = (int(r[k]) for k in ("day", "h", "inputs", "failures", "failures_outside"))
        k = round(float(r["s"]) * m)
        a, b = exact(k, m), exact(O, K)
        q, e = quotient(odds(b), odds(a)), quotient(other(a), other(b))
        rows.append([d, h, int(r["stressed"]), m, k, *a, K, O, *b, *q, *e])
        (above if q[1] > 1 else below if q[2] < 1 else []).append((d, h)); full += [(d, h)] * (O == K)
        say(f"  day {d} {h:2d} h  s {text(a, '{:.3f}')}  f {text(b, '{:.3f}')} ({O} of {K})  ratio {text(q)}  factor {text(e)}")
    where = lambda x: "; ".join(f"day {d}, " + ", ".join(str(h) for a, h in x if a == d) + " h" for d in (3, 4) if any(a == d for a, _ in x))
    say(f"  hours whose interval of the ratio lies above 1: {len(above)} ({where(above)}); below 1: {len(below)} ({where(below)}); hours without a failure that starts inside: {len(full)} ({where(full)})")
    gd.write_table(folders.table("ac_model_studies", "day_ac_n1_outside_ratio.dat"), ["day", "h", "stressed", "inputs", "inputs_outside", "s", "s_lo", "s_hi", "failures", "failures_outside", "f", "f_lo", "f_hi",
                   "ratio", "ratio_lo", "ratio_hi", "factor", "factor_lo", "factor_hi"], rows)

    title("8. Item 7 with new inputs and outages (stage repeat). Policy lower by, against the direct runs and against the unchanged schedule at the same inputs")
    rest = [c for c in cells if c not in stressed]
    for name, c in {"stressed hours": stressed, "stressed hours of day 3": stressed[:7], "stressed hours of day 4": stressed[7:], "other hours": rest, "day 3": by_day[3], "day 4": by_day[4], "both days": stressed + rest}.items():
        k = sum(len(F[("n1", *x)]) for x in c)
        r = k / (N_STORED[4][1] * len(c))
        for label, src in (("item 7", (P,)), ("repetition", (Q,)), ("both together", (P, Q))):
            M, C, m = np.zeros(2), np.zeros((2, 2)), 0
            for x in c:
                y = [moments(a[x]) for a in src]
                u = sum(v[2] for v in y); m += u
                M += sum(v[0] * v[2] / u for v in y) / len(c); C += sum(v[1] * (v[2] / u) ** 2 for v in y) / len(c) ** 2
            e, q, w = np.sqrt(np.diag(C)), M[1] / r, M[1] / M[0]
            z, v = np.exp(1.96 * np.sqrt((e[1] / M[1]) ** 2 + 1 / k)), w * np.sqrt(C[0, 0] / M[0] ** 2 + C[1, 1] / M[1] ** 2 - 2 * C[0, 1] / (M[0] * M[1]))
            say(f"  {name}, {label}: {m} inputs; direct runs {r:.3e} ({k} failures); unchanged schedule {M[0]:.3e} +- {1.96 * e[0]:.1e} ({(M[0] - r) / np.hypot(e[0], np.sqrt(k) / (N_STORED[4][1] * len(c))):+.1f} standard errors); "
                f"policy {M[1]:.3e} +- {1.96 * e[1]:.1e}, over the direct runs {text((q, q / z, q * z), '{:.3f}')}; lower by {text((1 - q, 1 - q * z, 1 - q / z), '{:.3f}')} and {text((1 - w, 1 - w - 1.96 * v, 1 - w + 1.96 * v), '{:.3f}')}")

    title("9. Policy with a tolerance, and the share of the failures outside if the risk did not depend on the input within an hour")
    for name, c in sets.items():
        for lim in (1.00, 1.01, 1.02, 1.05):
            a, b = ([outside([x if what is I else x[3] for x in what[("n1", *q)]], lim) for q in c] for what in (I, F))
            k = np.array([x.size for x in b])
            say(f"  {name}, loadings above {lim:.2f} of the thresholds: inputs {text(exact(int(sum(x.sum() for x in a)), sum(x.size for x in a)), '{:.4f}')}, failures {text(exact(int(sum(x.sum() for x in b)), int(k.sum())), '{:.4f}')}, "
                f"expected without dependence {(k * np.array([x.mean() for x in a])).sum() / k.sum():.4f}")

    title("10. Failures of the same runs with both schedules")
    for name in ("both days", "stressed hours"):
        for label, src in (("item 7", P), ("repetition", Q)):
            y = np.mean([np.mean([[parts(a).sum() for a in (bits(x, "old")[0], bits(x, "new")[0], bits(x, "old")[0] & bits(x, "new")[0])] for x in src[c]], 0) for c in sets[name]], 0)
            say(f"  {name}, {label}: {100 * (1 - y[2] / y[1]):.1f}% of the risk with the policy comes from runs that do not fail with the unchanged schedule; {100 * y[2] / y[0]:.1f}% of the risk of the unchanged schedule from runs that also fail with the policy")

    title("11. Further trips after the outage of branch 79-80, which fails the criterion at the forecast at some hours")
    S = {d: stored(d)[0] for d in (3, 4)}
    fails = {c: any(x[0] == "branch" and x[1] == N1_CASE for x in S[c[0]][c[1], "n1"]["failed"]) for c in cells}
    say(f"  hours at which it fails at the forecast {sum(fails.values())} of 48; other failing cases {sum(len(S[c[0]][c[1], 'n1']['failed']) - fails[c] for c in cells)}")
    for name, c in (("both days", cells), ("stressed hours", stressed), ("hours at which it meets the criterion at the forecast", [c for c in cells if not fails[c]])):
        k = [sum(int(bits(x, v)[1, 1 + N1_CASE]) for q in c for x in P[q]) for v in ("old", "new")]
        say(f"  {name}: {k[0]} of {sum(len(P[q]) for q in c)} runs with the unchanged schedule, {k[1]} with the policy")

    title("12. Schedule with lower limits after branch outages, limit 1.00")
    rng = np.random.default_rng([SEED + 1, 12])
    N = {(int(r["day"]), int(r["h"])): int(r["low_runs"]) for r in L}
    D = {d: {**{(what, "action", h): x["action", d, h] for what, x in (("failures", F), ("inputs", I)) for h in range(24)}, ("N", "action"): {h: N[d, h] for h in range(24)}} for d in (3, 4)}
    key = {c: load("day_ac_n1_risk" + B.NAME[c[0]], f"hour{c[1]}.pkl")["ver"][-1]["key"][1] for c in cells}
    for name, c in {**sets, "12 h of day 3": [(3, 12)], "day 3 without 12 h": [x for x in by_day[3] if x != (3, 12)], "both days without 12 h of day 3": [x for x in cells if x != (3, 12)],
                    **{f"hours of day {d} with the limit 0.75": [x for x in by_day[d] if key[x] == 0.75] for d in (3, 4)}}.items():
        r = shares(D, "action", c, 1.0, rng)
        say(f"  {name} ({len(c)} h, limits {min(key[x] for x in c)} to {max(key[x] for x in c)}): inputs outside {text(r['s'], '{:.4f}')}; failures outside {text(r['f'], '{:.4f}')}, {r['O']} of {r['K']}")

    title("13. Risk of the unchanged schedule by the largest loading after no or one outage, both days")
    E = [0, 0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.05, 1.10, 1.20, np.inf]
    q = np.mean([np.histogram([x[0] for x in I[("n1", *c)]], E)[0] / len(I[("n1", *c)]) for c in cells], 0)
    k = sum(np.histogram([x[3][0] for x in F[("n1", *c)]], E)[0] for c in cells)
    for j in range(len(q)):
        r = k[j] / (N_STORED[4][1] * len(cells)) / q[j]
        say(f"  {E[j]:.2f} to {E[j + 1]:.2f}: inputs {q[j]:.4f}, failures {k[j]}, risk {r:.2e}" + (f" +- {1.96 * r / np.sqrt(k[j]):.1e}" if k[j] else ""))

    title("14. Flows after single outages at 97% or more of their thresholds at the forecast, without the parts that no redispatch reaches")
    for d in (3, 4):
        W = A.Worker(d, S[d])
        W.factors = transfer_factors(W.g)
        _init(d, S[d], *fixed_parts(W.g, np.bincount(W.ac.gbus, minlength=W.g.nb) > 0))
        W = A.W
        for k in ("n1", "action"):
            x = [np.array([tests(a, i, solve(W.state(h, k), W.forecast(h), a, i)[0])[0] for a, i in cases_of(W.sched[h, k]["pg"])[0]]) for h in range(24)]
            m = [int((v >= 0.97).sum()) for v in x]
            say(f"  day {d}, {TITLE[k]}: {min(m)} to {max(m)} flows an hour, largest loading {min(v.max() for v in x):.4f} to {max(v.max() for v in x):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="runs", choices=("runs", "tables", "repeat", "added"))
    ap.add_argument("--day", type=int, default=3, choices=(2, 3, 4))
    ap.add_argument("--procs", type=int, default=6)
    args = ap.parse_args()
    day, build, t0 = args.day, lambda d: os.path.join(BUILD, f"day{d}"), time.time()
    say("=" * 100)
    say(f"Risk of the AC N-1 secure schedule at inputs outside an N-1 policy; stage {args.stage}" + (f"; day {day}" if args.stage == "runs" else "") + (f"; {args.procs} processes" if args.stage in ("runs", "repeat") else ""))
    if args.stage == "runs":
        os.makedirs(build(day), exist_ok=True)
        S, R, T = stored(day)
        runs(day, args.procs, SIZES["design" if day == 2 else "test"], range(24), build(day), S, R, T, KEYS[day], ("failures", "inputs", "both"))
    elif args.stage == "tables":
        cols, rows = tables((2,) if day == 2 else (3, 4), build)
        if rows:
            gd.write_table(folders.table("ac_model_studies", "day_ac_n1_outside.dat"), cols, rows)
    elif args.stage == "repeat":
        repeat(args.procs)
    else:
        added()
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
