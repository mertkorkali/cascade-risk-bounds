#!/usr/bin/env python3
"""One day with the AC cascade model, from a schedule with DC post-outage limits to a verified action at every hour (IEEE 118-bus
system).

Run:   python3 -I ac_model_studies/preventive_actions/verified_actions.py [--procs 30] [--stage all|chain|truth|base|screens|transfer|sens|tables] [--quick]
It needs dl/case118.m and the stored chain of actions_day.py (the stage transfer uses it). It writes tables/summary_figure/day_ac.dat
and prints every number. numpy and scipy only. Stage results are stored in build/day_ac/; --quick runs day 2 with smaller sizes,
a limit of 1e-3, and other seeds in build/day_ac_quick/ and writes no table.

Question. actions_day.py verified its actions with the DC model and started from a schedule without limits after an outage.
Here the accurate model is the AC model ac_cascade_model.py, and the schedule without action already has DC limits on the flows after
every single branch outage that does not split the network. At how many hours does the cascade risk of this schedule exceed a limit,
can a tighter schedule be verified to meet the limit, and at what energy cost?

Set on December 12, 2026, before any AC run of day 3. The results of the DC model for day 3 (stratified_sampling_day.py, actions_day.py,
n1_dispatch_day.py) had been read. Tests of the AC model on day 2 with other seeds led to the design:
  - Without limits after an outage, 0.4% to 1.3% of the runs at 8, 14, and 19 h lost more than 1,000 MWh, mostly after a single
    outage and by voltage collapse. The post-outage limits therefore became the starting point, and their level part of the action.
  - A first version had its limit at 1,000 MWh. Two reviews of the script, made on day 2, showed that the schedule
    without action exceeded that limit at most hours only with one of the two collapse rules, but at 500 MWh with both rules from
    7 to 21 h. The limit was therefore moved to 500 MWh. This is the stricter limit, since a loss above 1,000 MWh is also one
    above 500 MWh. At eight hours of day 2, 40,000 runs with two outages gave risks of at most 2e-5 for r = 0.20 and m = 0.70.
  - The reviews also led to the counts for each rule, the record of the runs in which a rule acted, the runs without action at lower
    trip thresholds, the processor times of the stratified design, and the lowest risk of an hour in the comparison of runs (5e-5).
    The settings of the search and of the verification did not change.
  - A small test of every stage on day 2 (--quick) came last. It led to one correction, in the dispatch of the stage transfer.

Day. Day 3 of stratified_sampling_day.py (summer weekday load profile of the IEEE Reliability Test System, 140% of day 1's solar
output), with the forecast errors and initiating outages of dc_cascade_model.py: no outage with probability 0.5, one random branch
with 0.25, and two with 0.25. This is far more than in a real grid, so the limit below is a limit within this model and not a rate of
real blackouts.

AC model. ac_cascade_model.py with the case file's voltage set points and reactive limits, reactive loads in proportion to active
loads, and solar output at unity power factor. As in the case file, 35 units without scheduled output can each produce up to 100 MW
at about 41 $/MWh (in the PGLib version of the system they are synchronous condensers), and all 54 units hold the voltage of their bus
within their reactive limits. A branch trips when its apparent power at either end exceeds its trip threshold. The thresholds are
those of the DC model, 2.5 times the largest base-case flow of day 1 and at least 50 MW; they are no equipment ratings.
Where an island has no power-flow solution, the lost load follows from an assumption, so each such run is repeated with the second
collapse rule of ac_cascade_model.py, and the LARGER loss of the two counts. A risk below the limit then holds for either rule. A
risk above the limit does not, so the hours above the limit are counted for each rule and for both.

Schedule. Least-cost DC optimal power flow of the hour (costs and base-case limits of dc_cascade_model.py) with a reserve r held by every
unit and with post-outage limits: for each branch and each single branch outage that does not split the network, the flow after
the outage is at most m times the trip threshold at forecast load. Where no dispatch meets all of these limits, each can be
exceeded at 10,000 $/MWh, and the largest excess is stated. Load is scaled up by the losses of the AC base case. The schedule
without action has r = 0.10 and m = 1, so it has no margin between a flow after an outage and a trip. It is not N-1 secure in the
AC model and is not called so, since the limits leave out reactive flows and outages of units.
Action. A preventive redispatch with tighter post-outage limits, m = 0.95, ..., 0.70, a larger reserve, r = 0.15, ..., 0.30, or both,
which spreads the generation over more units. Cost is energy cost. The model has no start-up or no-load cost, no minimum run time,
and no ramp limit; the units in operation are stated.

Limit. At every hour, Pr(ENS > 500 MWh) must stay below EPS = 1e-4, with joint confidence of at least 97.5% over the 24 hours
(DELTA = 0.025). All runs are direct runs from the model's own distribution, so no bound is declared on a variance or on a share of
missed failures.
Chain, for each hour separately. The schedule without action is tried first, then the other settings in the order of their costs.
Settings with the same schedule count once.
  Search. Up to 100,000 runs in blocks of 20,000. A setting is dropped after a block if its count of failures is too large for a
  risk of EPS (Poisson tail below 0.001). After j = 0, 1, 2, or 3 rejected verifications it is chosen if 1.5 p + (1 + j) s <= EPS,
  with the estimate p and s = sqrt(max(failures, 1)) / runs. This passes over most settings with a risk above half the limit, so
  the accepted setting is the first one in the order of cost that was chosen and verified, not the cheapest one below the limit.
  Verification on new runs. A stake is multiplied by 1 + b (EPS - X) in every run, with X = 1 in a failure and 0 otherwise, and
  with b set before each block of 1,000 runs from the earlier ones. If the risk is at least EPS, the stake has mean at most 1 and
  reaches 1/level at any time with probability at most level (Ville's inequality). The setting is accepted at 1/level. It is
  rejected if its count lies four standard errors above the limit after 100,000 runs, or after 1,000,000 runs. Verification
  j + 1 has the level DELTA/24 2^(-j-1), so all statements hold jointly with probability at least 97.5%. After four rejections the
  hour has no verified setting.
Truth. 2,000,000 new direct runs of the accepted setting at each hour and, where it differs, 1,000,000 of the schedule without
action (base), with exact 95% intervals for the larger loss and the risk for each collapse rule alone.
Sensitivity. 400,000 runs of both schedules at each hour with all trip thresholds 10% lower.
Transfer. 100,000 runs at each hour with the settings of actions_day.py (reserve and base-case flow limits, no post-outage
limits, dispatched again to cover losses as far as these limits allow), without action and with the accepted setting at its 19 hours
with an action. They show whether the settings chosen with the DC model lower the risk in the AC model; they are estimates, not
verified bounds.
Fast model. The DC model with the same schedule, losses, and trip thresholds screens all 17,392 initiating families at the high
point of net load, and those above 0.2 of the threshold once more at the median, with the groups of stratified_sampling_day.py. The
share of the AC failures whose family is in the group rest is the measured miss share of this fast model. The same screens with the AC
model show how many AC runs the stratified design of stratified_sampling_day.py would need for a 10% coefficient of variation,
computed from the failures of the direct runs (implied, not measured over repetitions), at the threshold of 500 MWh or more whose risk is
nearest to 1e-4 at each hour of the schedule without action. Hours whose risk at this threshold is below 5e-5 are left out of this
comparison and are counted. The gain is also given in processor time.
One realization of the day is run. It shows the steps at work; the error rate rests on the argument above.
Seeds: 20261251 (chain), 20261252 (truth), 20261253 (base), 20261254 (sensitivity), 20261255 (transfer), 20261256 (pilots).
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
from scipy import stats
from scipy.optimize import linprog
import ac_cascade_model as acqss
import dc_cascade_model as c118
import stratified_sampling_day as gd
import actions_day as da
from n1_dispatch_day import transfer_factors
from stratified_sampling_one_hour import family_index

ELL, EPS, DELTA, DAY = 500.0, 1e-4, 0.025, 3
SETTINGS = [(r, m) for r in (0.10, 0.15, 0.20, 0.25, 0.30) for m in (1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70)]
N_LOSS, PENALTY = 3, 1e4
TASK, N_BLOCK, N_SEARCH, P_DROP, HALF = 5000, 20000, 100000, 0.001, 0.5
BLOCK, N_CALL, N_PRIOR, BET_MAX, N_HIGH, N_STOP, J_MAX = 1000, 40000, 20000, 0.95, 100000, 1000000, 4
N_TRUTH, N_BASE, N_SENS, N_TRANSFER, FACTOR_SENS, N_COST = 2 * 10 ** 6, 10 ** 6, 4 * 10 ** 5, 10 ** 5, 0.9, 400
SEEDS = dict(chain=20261251, truth=20261252, base=20261253, sens=20261254, transfer=20261255, pilot=20261256)
TAIL_MIN, L_LIST = 100.0, (100.0, 250.0, 500.0, 1000.0, 1500.0, 2000.0)
L_NEAR = np.arange(500.0, 4001.0, 250.0)                              # thresholds of the stratified design
P_LOW = 5e-5                                                         # lowest risk of an hour in the comparison of runs
QUICK = dict(EPS=1e-3, N_BLOCK=5000, N_SEARCH=10000, N_CALL=5000, N_PRIOR=2000, N_HIGH=10000, N_STOP=100000)   # sizes of --quick
W = None                                                             # models and schedules of a worker


class Grid(acqss.ACGrid):
    """AC model that also records the largest loading at or below the trip threshold over all checks of single runs."""
    margin = None

    def flows(self, st, ins, on):
        Sf, St = super().flows(st, ins, on)
        if self.margin is not None:
            x = np.maximum(np.abs(Sf), np.abs(St)) / self.rate
            self.margin = max(self.margin, float(np.where(x > 1.0, 0.0, x).max()))
        return Sf, St


class Worker:
    def __init__(self, day, schedules):
        self.g = gd.DayGrid(day)
        self.ac = Grid(c118.parse_matpower(os.path.join(HERE, "dl", "case118.m")))
        self.mva = self.ac.base
        self.ac.rate = self.g.rating / self.mva
        self.mu, self.rep = gd.mu_exact(self.g.nl), gd.representatives(self.g.nl)
        self.sched, self.start = schedules, {}

    def inputs(self, h, U, **kw):
        """Loads and solar output (p.u.) by run and bus for the Gaussian vectors U."""
        g = self.g
        mL, mS = g.errors(U, float(c118.LAMBDA_H[h]), **kw)
        mb = mL[:, g.zone]
        Ps = g.Psol[h][None, :] * mS[:, np.maximum(g.solar_zone_index, 0)]
        return g.Pload[h] * mb / self.mva, self.ac.Qd * (g.Pload[h].sum() / g.Pd.sum()) * mb, Ps / self.mva

    def forecast(self, h):
        return [x[0] for x in self.inputs(h, np.zeros((1, self.g.udim)), sig_load=0.0, sig_solar=0.0)]

    def base_case(self, h, pg):
        comm = pg > 1e-6
        return self.ac.base_state(np.where(comm, pg, 0.0) / self.mva, comm, *self.forecast(h))

    def state(self, h, key):
        if (h, key) not in self.start:
            self.start[h, key] = self.base_case(h, self.sched[h, key]["pg"])[0]
        return self.start[h, key]

    def cascade(self, st, Pl, Ql, Ps, out, factor=1.0):
        """ENS of one run under the uniform and the local collapse rule, and whether a rule acted."""
        r = self.ac.run(st, Pl, Ql, Ps, out, factor=factor)
        if not r["collapse"]:
            return r["ens"], r["ens"], False
        return r["ens"], self.ac.run(st, Pl, Ql, Ps, out, factor=factor, local=True)["ens"], True


def _init(day, schedules):
    global W
    W = Worker(day, schedules)


# ------------------------------------------------------------------ schedules
def secure_dispatch(g, h, factors, r, base_limit, post_limit, share):
    """Least-cost dispatch that covers load and losses (share of load), with base-case and post-outage limits in multiples of the
    ratings. Returns output by unit and the largest excess over a post-outage limit (MW)."""
    ptdf, lodf, splits = factors
    net = (1.0 + share) * g.Pload[h] - g.Psol[h]
    S, D = ptdf @ g.Cg.T, -ptdf @ net                                 # base-case flow = S Pg + D
    rows, rhs, limits, known = [S, -S], [base_limit * g.rating - D, base_limit * g.rating + D], 0, set()
    while True:
        A = np.vstack(rows)
        E = np.zeros((A.shape[0], limits)); E[2 * g.nl:, :] = -np.eye(limits)
        res = linprog(np.concatenate([g.cost, np.full(limits, PENALTY)]), A_ub=np.hstack([A, E]), b_ub=np.concatenate(rhs),
                      A_eq=np.concatenate([np.ones(g.ng), np.zeros(limits)])[None, :], b_eq=[net.sum()],
                      bounds=[(0.0, (1 - r) * p) for p in g.Pmax] + [(0.0, None)] * limits, method="highs")
        if res.status != 0:
            return None, None
        pg, over = res.x[:g.ng], res.x[g.ng:]
        if not np.isfinite(post_limit):
            return pg, 0.0
        F = S @ pg + D
        post = F[:, None] + lodf * F[None, :]                         # flow on l after the outage of k
        post[:, splits] = 0.0
        np.fill_diagonal(post, 0.0)
        excess = np.abs(post) - post_limit * g.rating[:, None]
        new = [(int(l), int(k), 1.0 if post[l, k] > 0 else -1.0) for l, k in np.argwhere(excess > 1e-5)]
        new = [v for v in new if v not in known]
        if not new:
            return pg, float(over.max()) if limits else 0.0
        new = sorted(new, key=lambda v: -excess[v[0], v[1]])[:300]
        known.update(new); limits += len(new)
        l, k, sg = (np.array([v[c] for v in new]) for c in range(3))
        rows.append(sg[:, None] * (S[l] + lodf[l, k][:, None] * S[k]))
        rhs.append(post_limit * g.rating[l] - sg * (D[l] + lodf[l, k] * D[k]))


def limits_of(key):
    """Reserve, base-case limit, and post-outage limit of a schedule: a setting of this script, or (r, m) of actions_day.py."""
    return (key[0], key[1], np.inf) if isinstance(key, tuple) else (SETTINGS[key][0], 1.0, SETTINGS[key][1])


def schedule_task(a):
    h, key = a
    r, mb, mp = limits_of(key)
    g, share = W.g, 0.0
    factors = getattr(W, "factors", None)
    if factors is None:
        factors = W.factors = transfer_factors(g)
    s = None
    for _ in range(N_LOSS + 1):
        pg, over = secure_dispatch(g, h, factors, r, mb, mp, share)
        if pg is None:                                                # these limits leave no dispatch that also covers the losses
            return h, key, s
        _, base = W.base_case(h, pg)
        st, used = base["state"], share
        share = float((st.Pg.sum() + st.Ps.sum() - st.Pl.sum()) / st.Pl.sum())
        s = dict(pg=pg, cost=float(pg @ g.cost), over=over, share=used, gap=(share - used) * g.Pload[h].sum(), first=base["first"], ens=base["ens"],
                 vmin=float(st.V.min()), units=int((pg > 1e-6).sum()))
    return h, key, s


# ------------------------------------------------------------------ direct runs
def run_task(a):
    """Direct runs of one schedule. Returns the runs above TAIL_MIN: position, ENS under each collapse rule, and family."""
    h, key, ss, n, factor = a
    g, st, t0 = W.g, W.state(h, key), time.process_time()
    U = np.random.default_rng(ss).standard_normal((n, g.udim))
    Pl, Ql, Ps = W.inputs(h, U)
    out = g.initiating(U)[0]
    e, c = np.zeros((2, n)), np.zeros(n, bool)
    for i in range(n):
        e[0, i], e[1, i], c[i] = W.cascade(st, Pl[i], Ql[i], Ps[i], np.flatnonzero(out[i]), factor)
    e[~np.isfinite(e)] = np.inf                                       # a run without a finite loss counts as a failure
    i = np.flatnonzero(e.max(0) > TAIL_MIN)
    fam = family_index(U[i], g.nl)[0] if i.size else np.zeros(0, np.int64)
    return dict(h=h, key=key, n=n, i=i, u=e[0, i], l=e[1, i], c=c[i], fam=fam.astype(np.int32), acted=int(c.sum()), sec=time.process_time() - t0)


def direct(pool, cases, n, seed, factor=1.0):
    """n direct runs of every case (hour, schedule); the runs above TAIL_MIN are kept."""
    tasks, res = [], {}
    for (h, key), sq in zip(cases, np.random.SeedSequence(seed).spawn(len(cases))):
        tasks += [(h, key, s, TASK, factor) for s in sq.spawn(n // TASK)]
        res[h, key] = dict(n=0, u=[], l=[], c=[], fam=[], acted=0, sec=0.0)
    for a in pool.imap_unordered(run_task, tasks, chunksize=1):
        r = res[a["h"], a["key"]]
        r["n"] += a["n"]; r["acted"] += a["acted"]; r["sec"] += a["sec"]
        for k in ("u", "l", "c", "fam"):
            r[k].append(a[k])
    for r in res.values():
        for k in ("u", "l", "c", "fam"):
            r[k] = np.concatenate(r[k])
    return res


# ------------------------------------------------------------------ chain of one hour
def failures(R):
    """Failure indicator of every run of a list of tasks, in their order."""
    x = np.zeros(sum(r["n"] for r in R), bool)
    at = 0
    for r in R:
        x[at + r["i"][np.maximum(r["u"], r["l"]) > ELL]] = True
        at += r["n"]
    return x


def hour_chain(h, order, sq):
    """Yields lists of run tasks and receives their results; returns the searches and verifications of the hour."""
    est, ver, sec = [], [], 0.0
    for i in order:
        n = k = 0
        while n < N_SEARCH:
            R = yield [(h, i, s, TASK, 1.0) for s in sq.spawn(N_BLOCK // TASK)]
            sec += sum(r["sec"] for r in R)
            n += N_BLOCK; k += int(failures(R).sum())
            if stats.poisson.sf(k - 1, n * EPS) < P_DROP:
                break
        est.append(dict(i=i, n=n, k=k))
        if n < N_SEARCH or ((1 + HALF) * k + (1 + len(ver)) * np.sqrt(max(k, 1))) / n > EPS:
            continue
        level = DELTA / 24 * 2.0 ** (-len(ver) - 1)
        K, n, k, made, state = 0.0, 0, 0, 0, None
        while state is None:
            R = yield [(h, i, s, TASK, 1.0) for s in sq.spawn(N_CALL // TASK)]
            sec += sum(r["sec"] for r in R)
            made += N_CALL
            for y in failures(R).reshape(-1, BLOCK).sum(1):
                p = (k + 0.5 * EPS * N_PRIOR) / (n + N_PRIOR)                  # from the earlier blocks only
                b = min(max(1.0 - p / EPS, 0.0), BET_MAX) / (1.0 - EPS)
                K += (BLOCK - y) * np.log1p(b * EPS) + y * np.log1p(b * (EPS - 1.0))
                n += BLOCK; k += int(y)
                state = ("accepted" if K >= -np.log(level) else "above" if n >= N_HIGH and k - 4 * np.sqrt(k) > n * EPS else
                         "no decision" if n >= N_STOP else None)
                if state:
                    break
        ver.append(dict(i=i, state=state, n=n, k=k, made=made, level=level))
        if state == "accepted" or len(ver) == J_MAX:
            break
    return dict(h=h, est=est, ver=ver, sec=sec)


def drive(pool, chains):
    """Runs the hours side by side, each in the order of its own steps."""
    wait, out, t0 = {}, {}, time.time()
    for h, c in chains.items():
        wait[h] = (c, [pool.apply_async(run_task, (t,)) for t in next(c)])
    while wait:
        for h in list(wait):
            c, jobs = wait[h]
            if not all(j.ready() for j in jobs):
                continue
            try:
                wait[h] = (c, [pool.apply_async(run_task, (t,)) for t in c.send([j.get() for j in jobs])])
            except StopIteration as stop:
                a = out[h] = stop.value
                del wait[h]
                print(f"  hour {h}: {len(a['est'])} settings searched, {len(a['ver'])} verified, {time.time() - t0:.0f} s", flush=True)
        time.sleep(0.02)
    return out


# ------------------------------------------------------------------ screens of the two models and the stratified design
def screen_task(a):
    """ENS (larger of the collapse rules) and margin of a block of families in the DC and the AC model, at the high point; ENS at the median
    for the families above 0.2 of the smallest threshold."""
    h, key, lo, hi = a
    g, s, lam = W.g, W.sched[h, key], float(c118.LAMBDA_H[h])
    st, n = W.state(h, key), hi - lo
    U = np.zeros((n, g.udim)); U[:, :3] = W.rep[lo:hi]
    V = U.copy(); V[:, 3:] = g.high_point(h)
    out = g.initiating(U)[0]
    ens, mar = np.zeros((2, 2, n)), np.zeros((2, n))                  # model (DC, AC), point (median, high), family
    load, pg0 = g.Pload[h].copy(), g.Pg0[h].copy()
    X = {0: W.inputs(h, U[:1]), 1: W.inputs(h, V[:1])}
    t0 = time.process_time()
    for i in range(n):
        o = np.flatnonzero(out[i])
        W.ac.margin = 0.0
        ens[1, 1, i] = max(W.cascade(st, *(x[0] for x in X[1]), o)[:2])
        mar[1, i], W.ac.margin = W.ac.margin, None
        if ens[1, 1, i] >= gd.KAPPA * L_NEAR[0]:
            ens[1, 0, i] = max(W.cascade(st, *(x[0] for x in X[0]), o)[:2])
    t1 = time.process_time()
    try:                                                              # losses are additional load in the DC model
        g.Pload[h], g.Pg0[h] = (1.0 + s["share"]) * load, s["pg"]
        for i in range(n):
            g.margin = 0.0
            ens[0, 1, i] = g.simulate(h, lam, V[i:i + 1])["ens"][0] / (1.0 + s["share"])
            mar[0, i], g.margin = g.margin, None
        c = np.flatnonzero(ens[0, 1] >= gd.KAPPA * L_NEAR[0])
        if c.size:
            ens[0, 0, c] = g.simulate(h, lam, U[c])["ens"] / (1.0 + s["share"])
    finally:
        g.Pload[h], g.Pg0[h], g.margin = load, pg0, None
    return h, key, lo, ens, mar, np.array([time.process_time() - t1, t1 - t0])


def groups(ens, mar, l):
    """Group of every family (tiers, watch, rest) for threshold l, as in stratified_sampling_day.py; ens by point (median, high) and family."""
    z = np.where(ens[1] >= gd.KAPPA * l, ens.max(0), 0.0) / l
    T = np.full(z.size, gd.REST)
    T[(ens[1] > 0) | (mar >= gd.MARGIN)] = gd.WATCH
    for t, lo in enumerate(gd.TIER_EDGES):
        T[(z >= lo) & (z < (gd.TIER_EDGES[t + 1] if t + 1 < gd.NT else np.inf))] = t
    return T


def pilot_task(a):
    """Failures in M_PILOT AC runs from every nonempty tier of one hour (threshold l)."""
    h, key, l, T, ss = a
    g, st, rng, x = W.g, W.state(h, key), np.random.default_rng(ss), np.zeros(gd.NT, int)
    t0 = time.process_time()
    for t in range(gd.NT):
        mem = np.flatnonzero(T == t)
        if not mem.size:
            continue
        U = rng.standard_normal((gd.M_PILOT, g.udim))
        U[:, :3] = W.rep[rng.choice(mem, size=gd.M_PILOT, p=W.mu[mem] / W.mu[mem].sum())]
        Pl, Ql, Ps = W.inputs(h, U)
        out = g.initiating(U)[0]
        x[t] = sum(max(W.cascade(st, Pl[i], Ql[i], Ps[i], np.flatnonzero(out[i]))[:2]) > l for i in range(gd.M_PILOT))
    muG = np.array([W.mu[T == t].sum() for t in range(gd.NT + 2)])
    q = W.mu * (gd.group_q(gd.allocation(x, muG), muG) / np.where(muG > 0, muG, 1.0))[T]
    U, t1 = rng.standard_normal((N_COST, g.udim)), time.process_time()
    U[:, :3] = W.rep[rng.choice(q.size, size=N_COST, p=q / q.sum())]
    Pl, Ql, Ps = W.inputs(h, U)
    out = g.initiating(U)[0]
    for i in range(N_COST):
        W.cascade(st, Pl[i], Ql[i], Ps[i], np.flatnonzero(out[i]))
    return h, key, x, t1 - t0, (time.process_time() - t1) / N_COST    # pilot failures, seconds of the pilot and of one run from q


def implied(mu, T, x, fam, n):
    """Runs of the stratified design for a 10% coefficient of variation: pilot and main runs, from the families fam of the failures in n
    direct runs. The second moment of one weighted run is the mean of the weights mu/q of the failures."""
    muG = np.array([mu[T == t].sum() for t in range(gd.NT + 2)])
    Q = gd.group_q(gd.allocation(x, muG), muG)
    q = mu * (Q / np.where(muG > 0, muG, 1.0))[T]
    p = fam.size / n
    return gd.M_PILOT * int(sum((T == t).any() for t in range(gd.NT))) + 100 * ((mu[fam] / q[fam]).sum() / n - p * p) / p ** 2


# ------------------------------------------------------------------ tables
def count(r, l, rule="max"):
    return int(((np.maximum(r["u"], r["l"]) if rule == "max" else r[rule]) > l).sum())


def interval(k, n):
    return (stats.beta.ppf(0.025, k, n - k + 1) if k else 0.0), stats.beta.ppf(0.975, k + 1, n - k)


def show(r, l=ELL):
    k = count(r, l)
    lo, hi = interval(k, r["n"])
    return f"{k / r['n']:.2e} [{lo:.1e}, {hi:.1e}] ({count(r, l, 'u') / r['n']:.1e}, {count(r, l, 'l') / r['n']:.1e})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=30)
    ap.add_argument("--stage", default="all", choices=["all", "chain", "truth", "base", "screens", "transfer", "sens", "tables"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    quick, stage, day = args.quick, args.stage, 2 if args.quick else DAY
    n_truth, n_base, n_sens, n_tr = (10 ** 5, 10 ** 5, 2 * 10 ** 4, 10 ** 4) if quick else (N_TRUTH, N_BASE, N_SENS, N_TRANSFER)
    if quick:
        globals().update(QUICK)
    seeds = {k: v + 1000 * quick for k, v in SEEDS.items()}
    build = os.path.join(HERE, "build", "day_ac" + ("_quick" if quick else ""))
    os.makedirs(build, exist_ok=True)
    path = {k: os.path.join(build, f"{k}.pkl") for k in ("schedules", "chain", "truth", "base", "screens", "transfer", "sens")}
    T0, ctx = time.time(), get_context("spawn")
    say = lambda t: print(t, flush=True)
    say("=" * 100)
    say(f"One day with the AC model, day {day}{' (QUICK TEST, other seeds)' if quick else ''}; stage {stage}; limit Pr(ENS > {ELL:.0f} MWh) <= "
        f"{EPS:g} at every hour; ENS is the larger loss of the two collapse rules")
    # schedules: the settings of this script, and those of actions_day.py for the stage transfer
    dc = gd.load(os.path.join(HERE, "build", "day_actions" + ("_quick" if quick else ""), "chain.pkl"))
    old = {h: (dc[h]["ver"][-1]["i"] if dc[h]["ver"] and dc[h]["ver"][-1]["state"] == "accepted" else 0) for h in range(24)}
    eco = {h: [(0.10, 1.0)] + ([tuple(da.SETTINGS[old[h]])] if old[h] else []) for h in range(24)}
    if not os.path.exists(path["schedules"]):
        keys = [(h, i) for h in range(24) for i in range(len(SETTINGS))] + [(h, e) for h in range(24) for e in eco[h]]
        with ctx.Pool(args.procs, initializer=_init, initargs=(day, {})) as pool:
            gd.store(path["schedules"], {(h, k): v for h, k, v in pool.imap_unordered(schedule_task, keys, chunksize=4)})
        say(f"schedules stored, {time.time() - T0:.0f} s")
    sch = gd.load(path["schedules"])
    order = {}
    for h in range(24):
        o = []
        for i in sorted((i for i in range(len(SETTINGS)) if sch[h, i] is not None), key=lambda i: (round(sch[h, i]["cost"], 4), i)):
            if not any(np.abs(sch[h, i]["pg"] - sch[h, k]["pg"]).max() < 1e-4 for k in o):
                o.append(i)
        order[h] = [0] + [i for i in o if i != 0]
    say(f"distinct settings by hour {[len(order[h]) for h in range(24)]}; base cases: largest loading {max(s['first'] for s in sch.values() if s):.2f}, "
        f"largest shed load {max(s['ens'] for s in sch.values() if s):.1f} MW, lowest voltage {min(s['vmin'] for s in sch.values() if s):.3f} p.u., "
        f"losses covered to {max(abs(s['gap']) for (h, k), s in sch.items() if s and not isinstance(k, tuple)):.2f} MW")
    say("settings of actions_day.py whose limits leave losses uncovered (hour, setting, MW): "
        + (", ".join(f"{h} {k} {s['gap']:.0f}" for (h, k), s in sorted(sch.items(), key=lambda x: x[0][0])
                     if isinstance(k, tuple) and abs(s["gap"]) > 1.0) or "none"))
    with ctx.Pool(args.procs, initializer=_init, initargs=(day, sch)) as pool:
        if stage in ("all", "chain") and not os.path.exists(path["chain"]):
            t0 = time.time()
            sq = np.random.SeedSequence(seeds["chain"]).spawn(24)
            gd.store(path["chain"], drive(pool, {h: hour_chain(h, order[h], sq[h]) for h in range(24)}))
            say(f"chain stored, {time.time() - t0:.0f} s")
        if stage == "chain":
            return
        res = gd.load(path["chain"])
        acc = {h: (res[h]["ver"][-1]["i"] if res[h]["ver"] and res[h]["ver"][-1]["state"] == "accepted" else None) for h in range(24)}
        cases = dict(truth=([(h, acc[h]) for h in range(24) if acc[h] is not None], n_truth, 1.0),
                     base=([(h, 0) for h in range(24) if acc[h] != 0], n_base, 1.0),
                     sens=([(h, i) for h in range(24) for i in sorted({0, acc[h]} - {None})], n_sens, FACTOR_SENS),
                     transfer=([(h, e) for h in range(24) for e in eco[h]], n_tr, 1.0))
        for name in ("truth", "base", "screens", "transfer", "sens"):
            if stage not in ("all", name) or os.path.exists(path[name]):
                continue
            t0 = time.time()
            if name != "screens":
                c, n, factor = cases[name]
                gd.store(path[name], direct(pool, c, n, seeds[name], factor))
            else:
                nf, out = len(gd.mu_exact(186)), {}
                tasks = [(h, 0, lo, min(lo + 500, nf)) for h in range(24) for lo in range(0, nf, 500)]
                for h, key, lo, e, m, s in pool.imap_unordered(screen_task, tasks):
                    a = out.setdefault(h, (np.zeros((2, 2, nf)), np.zeros((2, nf)), np.zeros(2)))
                    a[0][:, :, lo:lo + e.shape[2]], a[1][:, lo:lo + e.shape[2]] = e, m
                    a[2][:] += s
                gd.store(path[name], out)
            say(f"{name} stored, {time.time() - t0:.0f} s")
        if stage not in ("all", "tables"):
            return
        tab = {k: gd.load(path[k]) for k in ("truth", "base", "screens", "transfer", "sens")}
        before = {h: tab["base"][h, 0] if acc[h] != 0 else tab["truth"][h, 0] for h in range(24)}
        report(pool, sch, res, acc, before, tab, eco, seeds, quick, say)
    say(f"elapsed {time.time() - T0:.0f} s")


def report(pool, sch, res, acc, before, tab, eco, seeds, quick, say):
    mu = gd.mu_exact(186)
    say("=" * 100)
    say("Schedule without action (r = 0.10, post-outage limits at the trip thresholds) and accepted setting (r, m); risk with the larger loss "
        "[95% interval] (uniform rule, local rule)")
    rows, n_lim, n_act, early, added, base_cost, small = [], 0, 0, 0, 0.0, 0.0, []
    rule = lambda r: [count(r, ELL, x) / r["n"] for x in ("u", "l")]
    for h in range(24):
        s0, i, B = sch[h, 0], acc[h], before[h]
        k, n = count(B, ELL), B["n"]
        n_lim += k / n > EPS
        att = "; ".join(f"{SETTINGS[v['i']]} {v['state']} {v['n']} runs {v['k']} failures" for v in res[h]["ver"])
        head = f"  {h:2d} h  {show(B)}; {len(res[h]['est'])} searched; {att or 'none verified'}"
        if i is None:
            say(head + "; NO VERIFIED SETTING")
            rows.append([h, k / n, *interval(k, n)] + [np.nan] * 9 + rule(B) + [np.nan] * 2)
            continue
        A, s1 = tab["truth"][h, i], sch[h, i]
        ka, na = count(A, ELL), A["n"]
        lo, hi = interval(ka, na)
        small.append((ka / na, hi, h))
        dc = s1["cost"] - s0["cost"]
        added += dc; base_cost += s0["cost"]; n_act += i != 0; early += i != 0 and k / n <= EPS
        say(f"{head}; risk {show(A)}; energy cost {100 * dc / s0['cost']:+.2f}%; units {s0['units']} to {s1['units']}; excess over post-outage limits "
            f"{s0['over']:.1f}, {s1['over']:.1f} MW")
        rows.append([h, k / n, *interval(k, n), *SETTINGS[i], ka / na, lo, hi, 100 * dc / s0["cost"], s0["units"], s1["units"],
                     100 * (s0["cost"] / sch[h, (0.10, 1.0)]["cost"] - 1), *rule(B), *rule(A)])
    for name, r in (("larger loss", "max"), ("uniform rule alone", "u"), ("local rule alone", "l")):
        ci = [interval(count(before[h], ELL, r), before[h]["n"]) for h in range(24)]
        say(f"hours without action, {name}: estimate above the limit at {sum(count(before[h], ELL, r) / before[h]['n'] > EPS for h in range(24))}, whole 95% "
            f"interval above it at {sum(lo > EPS for lo, _ in ci)}, whole interval below it at {sum(hi < EPS for _, hi in ci)}")
    if not quick:
        gd.write_table(folders.table("ac_model_studies", "day_ac.dat"), ["h", "risk_before", "before_lo", "before_hi", "reserve", "post_limit", "risk_after",
                       "risk_lo", "risk_hi", "added_cost_pct", "units_before", "units_after", "limits_cost_pct", "before_uniform", "before_local",
                       "after_uniform", "after_local"], rows)
    ok = [h for h in range(24) if acc[h] is not None]
    if not ok:
        say("no hour has a verified setting")
        return
    say(f"verified at {len(ok)} of 24 hours, {n_act} of them with an action ({early} although the estimated risk without one is at most the limit); hours "
        f"above the limit without action, larger loss {n_lim}; largest risk of an accepted setting {max(small)[0]:.2e} at {max(small)[2]} h; upper end of "
        f"its 95% interval below the limit at {sum(x[1] < EPS for x in small)}, at most {max(x[1] for x in small):.2e}")
    for l in (ELL, 1000.0):
        for name, T in (("without action", before), ("accepted setting", {h: tab["truth"][h, acc[h]] for h in ok})):
            p = np.array([[count(T[h], l, x) / T[h]["n"] for x in ("u", "l")] for h in T])
            free = sum(int(((np.maximum(T[h]["u"], T[h]["l"]) > l) & ~T[h]["c"]).sum()) for h in T)
            say(f"  ENS > {l:.0f} MWh, {name}: hours above {EPS:g} with the uniform rule {(p[:, 0] > EPS).sum()}, with the local rule "
                f"{(p[:, 1] > EPS).sum()}, with both {(p.min(1) > EPS).sum()} of {len(T)}; largest risk {p[:, 0].max():.2e}, {p[:, 1].max():.2e}; runs "
                f"above it {sum(count(T[h], l) for h in T)}, in which no rule acted {free}")
    eco_cost, n1_cost = sum(sch[h, (0.10, 1.0)]["cost"] for h in range(24)), sum(sch[h, 0]["cost"] for h in range(24))
    say(f"energy cost over the day: post-outage limits {100 * (n1_cost / eco_cost - 1):+.3f}% over the schedule without them; actions "
        f"{100 * added / base_cost:+.3f}% over the schedule with them ({len(ok)} hours), largest at one hour {max(r[9] for r in rows if r[9] == r[9]):.2f}%")
    du = sum(sch[h, acc[h]]["units"] - sch[h, 0]["units"] for h in ok)
    say(f"unit-hours in operation without and with the actions {sum(sch[h, 0]['units'] for h in ok)}, {sum(sch[h, acc[h]]['units'] for h in ok)}; a no-load "
        f"cost of {added / max(du, 1):.0f} $ for each added unit-hour would double the added cost")
    for name, f, H in (("without action", lambda h: 0, range(24)), ("accepted", lambda h: acc[h], ok)):
        x = [sch[h, f(h)]["over"] for h in H]
        say(f"schedules {name} that exceed a post-outage limit by more than 0.01 MW: {sum(v > 0.01 for v in x)} of {len(x)}, by at most {max(x):.1f} MW")
    est, ver = [e for a in res.values() for e in a["est"]], [v for a in res.values() for v in a["ver"]]
    say(f"runs: search {sum(e['n'] for e in est):.3e} ({len(est)} settings), verification {sum(v['made'] for v in ver):.3e} ({len(ver)} verifications, "
        f"{sum(v['state'] == 'accepted' for v in ver)} accepted); {sum(a['sec'] for a in res.values()) / 3600:.2f} core-hours; mean time of a run "
        f"{1e3 * sum(a['sec'] for a in res.values()) / (sum(e['n'] for e in est) + sum(v['made'] for v in ver)):.2f} ms")
    for l in L_LIST:
        b = [count(before[h], l) / before[h]["n"] for h in ok]
        a = [count(tab["truth"][h, acc[h]], l) / tab["truth"][h, acc[h]]["n"] for h in ok]
        say(f"  mean over the hours of Pr(ENS > {l:.0f} MWh): {np.mean(b):.2e} without action, {np.mean(a):.2e} with the accepted settings")
    single = {h: [] for h in range(24)}
    for h, j, t, e in pool.imap_unordered(single_task, [(h, j) for h in range(24) for j in {0, acc[h]} - {None}]):
        single[h].append((j, t, e))
    for name, f, H in (("without action", lambda h: 0, range(24)), ("accepted setting", lambda h: acc[h], ok)):
        x = [next((t, e) for j, t, e in single[h] if j == f(h)) for h in H]
        say(f"single outages at forecast load, {name}: with further trips {min(t for t, _ in x)} to {max(t for t, _ in x)} of 186 by hour; above "
            f"{ELL:.0f} MWh {min(sum(e > ELL) for _, e in x)} to {max(sum(e > ELL) for _, e in x)}; largest loss {max(e.max() for _, e in x):.0f} MWh")
    say("-" * 100)
    s = [(count(tab["sens"][h, acc[h]], ELL), tab["sens"][h, acc[h]]["n"], h) for h in ok]
    say(f"trip thresholds 10% lower: risk of the accepted setting at most the limit at {sum(k / n <= EPS for k, n, _ in s)} of {len(ok)} hours; largest "
        f"{max(k / n for k, n, _ in s):.2e} at {max((k / n, h) for k, n, h in s)[1]} h; by hour " + " ".join(f"{k / n:.1e}" for k, n, _ in s))
    s0 = {h: count(tab["sens"][h, 0], ELL) / tab["sens"][h, 0]["n"] for h in range(24)}
    say(f"  schedule without action with the same lower thresholds: above the limit at {sum(p > EPS for p in s0.values())} of 24 hours; by hour "
        + " ".join(f"{s0[h]:.1e}" for h in range(24)))
    say("settings of actions_day.py in the AC model (no post-outage limits, estimates): hour, risk without and with the action, ratio [95% interval]")
    better, meets, ratio = 0, 0, []
    for h in range(24):
        a = tab["transfer"][h, eco[h][0]]
        if len(eco[h]) == 1:
            say(f"  {h:2d} h  {show(a)}  no action")
            continue
        b = tab["transfer"][h, eco[h][1]]
        x, y = count(a, ELL), count(b, ELL)
        se = 1.96 * np.sqrt(1 / max(x, 1) + 1 / max(y, 1))
        q = max(y, 0.5) / max(x, 0.5)
        better += q * np.exp(se) < 1; meets += y / b["n"] <= EPS; ratio.append((y / max(x, 1), count(b, ELL, "l") / max(count(a, ELL, "l"), 1), h))
        say(f"  {h:2d} h  {show(a)}  {show(b)}  {q:.2f} [{q * np.exp(-se):.2f}, {q * np.exp(se):.2f}]")
    say(f"  lower beyond sampling error at {better} of {len(ratio)} hours with an action, at most the limit at {meets}; ratio with the larger loss "
        f"{min(ratio)[0]:.2f} to {max(ratio)[0]:.2f}, with the local rule {min(r[1] for r in ratio):.2f} to {max(r[1] for r in ratio):.2f}")
    say("-" * 100)
    # fast model and stratified design at the schedule without action
    say("Screens at the schedule without action; threshold nearest to a risk of 1e-4; miss share: failures in the group rest of the screens")
    near, jobs = {}, []
    for h, sq in zip(range(24), np.random.SeedSequence(seeds["pilot"]).spawn(24)):
        B = before[h]
        p = np.array([count(B, l) / B["n"] for l in L_NEAR])
        near[h] = float(L_NEAR[np.argmin(np.abs(np.log(np.maximum(p, 0.5 / B["n"]) / EPS)))])
        E, M = tab["screens"][h][:2]
        for m, ss in zip((0, 1), sq.spawn(2)):
            jobs.append((h, (m, near[h]), groups(E[m], M[m], near[h]), ss))
    x, cost = {}, {}
    for (h, key, T, ss), r in zip(jobs, pool.map(pilot_task, [(h, 0, key[1], T, ss) for h, key, T, ss in jobs])):
        x[h, key[0]] = (T, r[2])
        cost[h, key[0]] = r[3:]
    miss = {m: {l: [0, 0] for l in (ELL, "near")} for m in (0, 1)}
    runs, secs, size = np.zeros((24, 3)), np.zeros((24, 3)), []
    for h in range(24):
        B, (E, M, S) = before[h], tab["screens"][h]
        larger = np.maximum(B["u"], B["l"])
        for m in (0, 1):
            for l, T in ((ELL, groups(E[m], M[m], ELL)), ("near", x[h, m][0])):
                f = B["fam"][larger > (near[h] if l == "near" else l)]
                miss[m][l][0] += int((T[f] == gd.REST).sum()); miss[m][l][1] += f.size
        f = B["fam"][larger > near[h]]
        p = f.size / B["n"]
        if p < P_LOW:
            runs[h] = np.nan
            say(f"  {h:2d} h  threshold {near[h]:.0f} MWh, {f.size} failures in {B['n']} runs: risk below {P_LOW:g}, left out of the comparison")
            continue
        size.append(p)
        runs[h, 0] = 100 * (1 - p) / p
        runs[h, 1] = implied(mu, *x[h, 0], f, B["n"])                  # screens with the DC model need no AC run
        one = [implied(mu, *x[h, m], f, B["n"]) - gd.M_PILOT * int(sum((x[h, m][0] == t).any() for t in range(gd.NT))) for m in (0, 1)]
        secs[h] = [runs[h, 0] * B["sec"] / B["n"]] + [S[m] + cost[h, m][0] + one[m] * cost[h, m][1] for m in (0, 1)]
        runs[h, 2] = len(mu) + int((E[1][1] >= gd.KAPPA * near[h]).sum()) + implied(mu, *x[h, 1], f, B["n"])
        say(f"  {h:2d} h  threshold {near[h]:.0f} MWh, risk {p:.2e}, {f.size} failures; AC runs for 10%: direct {runs[h, 0]:.3e}, screens with DC "
            f"{runs[h, 1]:.3e}, screens with AC {runs[h, 2]:.3e}; gains {runs[h, 0] / runs[h, 1]:.1f}, {runs[h, 0] / runs[h, 2]:.1f}")
    for m, name in enumerate(("DC", "AC")):
        for l in miss[m]:
            a, b = miss[m][l]
            if not b:
                say(f"miss share of the {name} screens, {l}: no AC failure")
                continue
            lo, hi = interval(a, b)
            say(f"miss share of the {name} screens, {'threshold near 1e-4' if l == 'near' else f'ENS > {ELL:.0f} MWh'}: {a} of {b} AC failures, {100 * a / b:.2f}% "
                f"[{100 * lo:.2f}, {100 * hi:.2f}]")
    use = np.flatnonzero(np.isfinite(runs[:, 0]))
    if not use.size:
        say("no hour has a risk high enough for the comparison of runs")
        return
    runs = runs[use]
    near_miss = [miss[m]["near"] for m in (0, 1)]
    chi = np.array([0.0] + [stats.beta.ppf(0.95, a + 1, b - a) - a / b for a, b in near_miss])
    top = (runs + 100 * chi / (gd.C_DEF * np.array(size)[:, None])).sum(0)
    tot, t = runs.sum(0), secs[use].sum(0)
    say(f"the same in core-hours: direct {t[0] / 3600:.2f}; stratified with DC screens {t[1] / 3600:.2f} ({t[0] / t[1]:.1f} times less), with AC screens "
        f"{t[2] / 3600:.2f} ({t[0] / t[2]:.1f} times less)")
    say(f"hours in the comparison {use.size} of 24; gains with the miss share of the day at its one-sided 95% upper limit added at every hour: DC screens "
        f"{tot[0] / top[1]:.1f}, AC screens {tot[0] / top[2]:.1f}")
    say(f"AC runs for a 10% coefficient of variation at each of these hours (risks {min(size):.1e} to {max(size):.1e}): direct {tot[0]:.3e}; stratified with "
        f"DC screens {tot[1]:.3e} ({tot[0] / tot[1]:.1f} times fewer); with AC screens, counted, {tot[2]:.3e} ({tot[0] / tot[2]:.1f} times fewer)")


def single_task(a):
    """Single outages at forecast load: number with further trips, and larger loss of the two rules."""
    h, key = a
    st, X, e, trips = W.state(h, key), W.forecast(h), np.zeros(W.g.nl), 0
    for k in range(W.g.nl):
        r = W.ac.run(st, *X, np.array([k]), factor=1.0)
        trips += r["ngen"] > 0
        e[k] = max(W.cascade(st, *X, np.array([k]))[:2]) if r["collapse"] else r["ens"]
    return h, key, trips, e


if __name__ == "__main__":
    main()
