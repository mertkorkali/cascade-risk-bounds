#!/usr/bin/env python3
"""Stratified estimation of rare hourly cascade risks over full days, with a design set before its runs and tested on a day
that it had not seen, and a joint test of 24 hourly risk bounds (DC cascade model of the IEEE 118-bus system).

Run:   python3 -I dc_model_studies/stratified_sampling_day.py [--procs 26] [--stage all|screen|ref|reps|joint|time|tables] [--days 3,2,1] [--quick]
It needs dl/case118.m (see README). It writes tables/dc_model_studies/day*.dat and prints every number. numpy and scipy only.
Stage results are stored in build/grid_day/ and reused; --quick runs small sizes with other seeds in
build/grid_day_quick/ and writes no table. The stage time should run when no other heavy program is running.

Set on December 12, 2026, before any archived run of this script (first stored version of this file). The screens and the direct reference
of day 3 ran with that version. Then a review of the code, made on days 1 and 2 only, led to the additions below. They
were stored before any result of day 3 was read, and they change neither the design, nor the stored screens and reference, nor
the random numbers of the three joint-test cases of the first version.
  - Three more cases of the joint test. The two stress cases of the first version still declare more variance than there is, since the
    inflation factor and the miss-share term outweigh them, so they do not show what happens when an assumption fails.
  - The stated bound is the first grid point above the retained set instead of the last one in it (at most 0.8% higher).
  - Direct sampling in the joint test is charged for bounds as tight as those of the sequences, not for bounds 20% above the risk.
  - The share of days on which all 24 bounds are stated and correct, since a day with a missing bound is not a success.
  - The gain with the miss share at its upper confidence limit, since 100 repetitions cannot show families that they never draw.
  - Run times measured in one process (stage time) instead of times recorded while other programs were running.
  - A zero optimality gap for the choice of the screened hours (the hours do not change on any of the three days).

Question. stratified_sampling_one_hour.py compared stratified and direct sampling at one hour, 7 PM, and its better design was chosen after
the direct runs there. Here one design, set in advance, is tested with new random numbers at all 24 hours of two days.

Days. All three have the same grid, line ratings, forecast-error model, and copula loadings, and their own DC optimal power flow
dispatch at every hour under the same ratings.
  Day 1: the load and solar profiles of dc_cascade_model.py.
  Day 2: the winter weekday load profile of the IEEE Reliability Test System (percent of the daily peak, scaled to the same peak) and
         60% of day 1's solar output.
  Day 3: the summer weekday load profile of the same system, scaled to the same peak, and 140% of day 1's solar output.

What the design was based on.
  Day 1: the stored 7 PM reference of stratified_sampling_one_hour.py, the screens below at all hours, and a pilot of 2e6 direct runs at each hour
  with a separate seed (20261220).
  Day 2: a small test (1e5 direct runs at each hour, seeds 1 to 3) of a first version of this script, in which two hours could share a
  screen if their base-case flows were close. It failed at 3 and 4 AM: a 414 MW unit that runs at 2 AM is off then, and 80% of the
  exceedances of 1,000 MWh came from families that the 2 AM screen had not flagged. The condition that the same units be committed was
  added for this reason.
  Day 3: nothing. No run of day 3, of any kind, was made before the design was set and this file was stored, so day 3 is the test
  that counts. Days 1 and 2 are repeated with new random numbers for comparison.

Model. dc_cascade_model.py unchanged, hours h = 0, ..., 23 with the copula loading LAMBDA_H[h]. Families are the 17,392 initiating events
of stratified_sampling_one_hour.py (no outage, one branch, two branches) with their exact probabilities mu.

Screen runs. One run of a family at a given forecast error, either the median (all errors zero) or the high point, the most likely
error vector at which the linearized net load reaches its 99th percentile. A screen run gives the family's ENS and its margin, the
largest loading, as a share of the rating, that any line reached in any generation without tripping in that generation. The margin
uses flows that the run computes anyway.

Design "shared" (main).
  1. Screened hours. Two hours may share a screen if the same units are committed and no line's base-case flow differs between them
     by more than TAU = 15% of its rating. The smallest set of hours that covers the day under this rule, with ties broken by the
     smallest sum of distances, is computed from the base cases alone; every hour uses its closest screened hour.
  2. Shared screen. Every family is run once at the high point of each screened hour s (17,392 runs for each).
  3. Candidates. At hour h and threshold l, the families whose shared ENS times the ratio of the forecast loads of h and s is at least
     KAPPA l, KAPPA = 0.2. They are rerun at hour h at the high point and at the median (only the median if h = s). The score z is
     the larger of the two ENS values divided by l; all other families have score 0.
  4. Tiers z in [0.2, 0.5), [0.5, 0.75), [0.75, 1), and [1, inf). Watch group: every other family that lost load or had a margin of at
     least MARGIN = 0.9 in the shared screen. Rest: all remaining families.
  5. Pilot of M_PILOT = 100 runs in each nonempty tier, allocation a_T proportional to mu(T) ((x_T + 0.5)/(M_PILOT + 1))^(1/2), x_T the
     pilot's exceedances, and q = (1 - B_WATCH - C_DEF) sum_T a_T mu(. | T) + B_WATCH mu(. | watch) + C_DEF mu with B_WATCH = 0.3 and
     C_DEF = 0.1. An empty group's share goes to the next one.
  6. Main stage of N_MAIN = 4,000 independent runs from q; the estimate is the mean of (mu/q) 1{ENS > l}, unbiased for any pilot and
     any screen.
Design "own" (comparison, from the reference only): the same, with the screen of every hour itself (17,392 runs at each hour).

Direct reference. N_REF = 2e7 runs at each hour of day 3 and 1e7 at each hour of days 1 and 2, in chunks of 1e5; chunk i of hour h of
day d draws from child i of child h of child d of SeedSequence(20261221). It records the exceedances of every family at 13 thresholds, the risk curve in steps of
10 MWh, the runs with ENS > 500 MWh (value and family), the number of cascade generations, and the simulation time.

Repetitions. R = 100 independent repetitions of steps 5 and 6 (new pilot and main runs each) at every hour of each day, at the
threshold nearest to a risk of 1e-4 (below); repetition r draws from child r of child (d, h, l) of SeedSequence(20261222).

Cost for a 10% coefficient of variation (CoV). Direct sampling needs (1 - p)/(0.01 p) runs, p the reference risk. The stratified
estimator needs its screen runs, its pilot runs, and N_MAIN (CoV/0.1)^2 main runs, with CoV the standard deviation over the mean of
the R estimates; the "implied" cost uses instead the variance that the allocation implies with the reference's exceedance shares
by family. The shared screens are charged to the day in full, one 24th to each hour. Costs are stated in runs, in power-flow
solutions (one for every cascade generation plus one), and in time on one core (stage time). A second baseline skips the half of
the direct runs that have no outage. Not counted: the runs that led to the design (days 1 and 2) and the direct reference, which
also selects each hour's threshold. Direct sampling gives the whole risk curve of an hour from the same runs, whereas a stratified
estimate is for one threshold.

Summary rule, set in advance. For each hour take the threshold among 500, 750, ..., 2,500 MWh whose reference risk is nearest to 1e-4
on a logarithmic scale. The day's gain is the sum of the 24 direct costs divided by the sum of the 24 stratified costs plus the
shared screens. The range of the hourly gains is stated with it. The main result is that of day 3. The implied gain is also given at
1,000 to 1,750 MWh for the hours whose risk is at least 1e-5. 95% intervals come from 2,000 bootstrap resamples of the repetitions at
each hour; they cover the repetitions only. The gain with the miss share at its upper limit adds chi/(C_DEF p)/0.01 main runs at
every hour, with chi the one-sided 95% limit of the share pooled over the day.

Miss share. chi(h, l) is the share of the reference's exceedances from the rest, which the design reaches only through its
defensive share. It is stated with a one-sided 95% Clopper-Pearson upper bound.

Joint test of 24 bounds (every stated risk lies below its bound, for all hours of the day at once).
  For each hour, at its threshold nearest to a risk of 1e-4, a repetition Z_i is the mean of (mu/q) 1{ENS > l} over M_REP = 100 runs from
  q. The bound is the largest risk p retained by two-sided Catoni tests with variance function V(p) = v p^2 + chi p/(C_DEF M_REP),
  v = 1.878 times the relative variance of 20 pilot repetitions (the inflation factor of declared_variance.py) and chi = 0.001 the
  declared miss share. Each hour's level is DELTA/24, DELTA = 0.025, half for the Catoni tests (threshold log(4/level)) and half for the
  betting safeguard on halved squared differences of paired repetitions (variance_safeguard.py), so all 24 bounds hold jointly with
  probability at least 97.5% if the declared values hold. The tuning horizon n* = 50 V(p)/p^2 log(4/level) at the pilot's mean is set
  before sampling. Sampling stops at a relative half-width of 20%, checked after every repetition, or at 12,000 repetitions
  (the bound then holds at its wider half-width).
  Each day is replicated R_DAY = 2,000 times by drawing the repetitions from the finite population that the reference defines (the
  exceedance share of every tier, the watch group, and the rest, with each family weighted by its exact mu), which makes the true
  risks known exactly; the repetitions of the previous stage are real cascade runs and check the sampler. Stated: the share of
  days on which any of the 24 true risks exceeds its bound (Clopper-Pearson interval), the same for single hours, the runs for each
  day with all screens and pilots, emptied sets, and the runs that direct sampling with exact one-sided Clopper-Pearson bounds at the
  same levels needs for bounds that are as tight on average.
  Cases: as declared; v halved; chi ten times smaller (both still declare more than the true variance at most hours); half the pilot's
  v without the inflation factor and without a chi term; one fifth of it, likewise; and a population in which the rest holds 1% of the
  risk while chi = 0.0001 is declared. The last three break the assumptions on purpose.

Stage time. In one process, on a machine with no other heavy program: 400,000 direct runs in one batch, two repetitions of steps 5
and 6, 1,000 candidates at both forecast points, and 1,000 families of every screen used, at each hour, each with its sampling.
Processor time is stated, with the wall-clock time as a check. A direct run costs less in a larger batch, since runs that share an
outage set are solved together. A review of the code found that batches of 50,000, the first setting, overstate the gain in time more
than twofold, so the batch was raised and this stage repeated before any result of day 3 was read.
Seeds: 20261221 (reference), 20261222 (repetitions), 20261223 (joint test), 20261224 (bootstrap), 20261225 (timing).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, argparse, pickle
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
from scipy import stats
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.special import ndtri
from dc_cascade_model import Grid118, LAMBDA_H, NZONE, SIG_LOAD, SIG_SOLAR
from stratified_sampling_one_hour import family_index, mu_exact, representatives, write_table

# ------------------------------------------------------------------ parameters (stated in the docstring)
RTS_WINTER_WEEKDAY = np.array([67, 63, 60, 59, 59, 60, 74, 86, 95, 96, 96, 95,
                               95, 95, 93, 94, 99, 100, 100, 96, 91, 83, 73, 63]) / 100.0
RTS_SUMMER_WEEKDAY = np.array([64, 60, 58, 56, 56, 58, 64, 76, 87, 95, 99, 100,
                               99, 100, 100, 97, 96, 96, 93, 92, 92, 93, 87, 72]) / 100.0
PROFILE = {2: (RTS_WINTER_WEEKDAY, 0.6), 3: (RTS_SUMMER_WEEKDAY, 1.4)}     # load profile, solar output relative to day 1
DAYS = (1, 2, 3)
TAU, KAPPA, MARGIN = 0.15, 0.2, 0.9
TIER_EDGES = (0.2, 0.5, 0.75, 1.0)
NT = len(TIER_EDGES)
WATCH, REST = NT, NT + 1
M_PILOT, B_WATCH, C_DEF, N_MAIN, R_REPS = 100, 0.3, 0.1, 4000, 100
Q99 = float(ndtri(0.99))
N_REF, REF_CHUNK, CHUNKS_PER_TASK = {1: 10 ** 7, 2: 10 ** 7, 3: 2 * 10 ** 7}, 10 ** 5, 5
L_FAM = np.array([0, 100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 3000], float)
JL = {float(l): j for j, l in enumerate(L_FAM)}
L_GRID = np.arange(0.0, 4000.0 + 1e-9, 10.0)
L_RULE = np.arange(500.0, 2500.0 + 1e-9, 250.0)
P_MIN, P_AIM = 1e-5, 1e-4
TAIL_MIN = 500.0
DELTA, K_INF, N_PILOT_REP, M_REP, CHI_DECL = 0.025, 1.878, 20, 100, 0.001
HW_STOP, N_REP_MAX, LAM_MAX, R_DAY = 0.2, 12000, 0.8, 2000
SEED_REF, SEED_REPS, SEED_JOINT, SEED_BOOT, SEED_TIME = 20261221, 20261222, 20261223, 20261224, 20261225
N_BOOT = 2000
# joint-test cases: name, factor on v, declared chi, share of the risk planted in the rest (None: as the reference shows)
CASES = (("declared", 1.0, CHI_DECL, None), ("v halved", 0.5, CHI_DECL, None), ("chi ten times smaller", 1.0, CHI_DECL / 10, None),
         ("half the pilot's v, no inflation, no chi term", 0.5 / K_INF, 0.0, None),
         ("one fifth of the pilot's v, no inflation, no chi term", 0.2 / K_INF, 0.0, None),
         ("rest holds 1% of the risk, chi declared 0.0001", 1.0, CHI_DECL / 10, 0.01))
PGF = os.path.join(HERE, "tables", "dc_model_studies")
G = MU = RE = None


class DayGrid(Grid118):
    """Grid118 with the forecasts and dispatch of day 1, 2, or 3, and a record of near-overloads for single runs."""

    def __init__(self, day):
        super().__init__(os.path.join(HERE, "dl", "case118.m"), verbose=False)
        self.margin = None
        if day in PROFILE:
            self.Pload = PROFILE[day][0][:, None] * self.Pd[None, :]
            self.Psol = PROFILE[day][1] * self.Psol
            sol = [self.dcopf(h) for h in range(24)]                 # the ratings of day 1 stay in force
            self.Pg0 = np.array([s[0] for s in sol])
            self.F0 = np.array([s[1] for s in sol])

    def flows(self, ins, keep, Binv, Pinj):
        F = super().flows(ins, keep, Binv, Pinj)
        if self.margin is not None:
            x = np.abs(F) / self.rating
            self.margin = max(self.margin, float(np.where(x > 1.0, 0.0, x).max()))
        return F

    def high_point(self, h):
        """(W, eps) of the most likely error vector at which the linearized net load reaches its 99th percentile."""
        lam = float(LAMBDA_H[h])
        gz = np.array([SIG_LOAD * self.Pload[h][self.zone == z].sum() for z in range(NZONE)]
                      + [-SIG_SOLAR * self.Psol[h][self.zone == z].sum() for z in self.solar_zones])
        grad = np.concatenate([[lam * gz.sum()], np.sqrt(1 - lam * lam) * gz])
        return Q99 * grad / np.linalg.norm(grad)


def _init():
    global G, MU, RE
    G = {d: DayGrid(d) for d in DAYS}
    MU = mu_exact(G[1].nl)
    RE = representatives(G[1].nl)


def store(path, obj):
    with open(path + ".tmp", "wb") as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(path + ".tmp", path)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ------------------------------------------------------------------ design: screened hours, scores, groups, mixture
def screened_hours(g):
    """Smallest set of hours that covers the day under the commitment and flow rule, ties by the smallest sum of distances."""
    X, on = g.F0 / g.rating, g.Pg0 > 1e-6                             # the commitment that dc_cascade_model.simulate uses
    D = np.abs(X[:, None] - X[None]).max(-1)                          # D[s, h]
    D = np.where((on[:, None] == on[None]).all(-1), D, 99.0)          # never shared if a unit's commitment differs
    n = 24
    c = np.concatenate([np.full(n, 1e3), D.ravel()])                  # y_s, then x_{s,h}
    ub = np.concatenate([np.ones(n), (D <= TAU).astype(float).ravel()])
    A1 = np.zeros((n, n + n * n)); A2 = np.zeros((n * n, n + n * n))
    for h in range(n):
        A1[h, n + np.arange(n) * n + h] = 1.0                         # every hour has one screened hour
    for s in range(n):
        for h in range(n):
            A2[s * n + h, n + s * n + h] = 1.0; A2[s * n + h, s] = -1.0
    r = milp(c, constraints=[LinearConstraint(A1, 1, 1), LinearConstraint(A2, -np.inf, 0)], integrality=np.ones(len(c)),
             bounds=Bounds(0, ub), options=dict(mip_rel_gap=0.0))
    S = [int(s) for s in np.flatnonzero(r.x[:n] > 0.5)]
    return S, np.array([S[i] for i in D[S].argmin(0)]), D


def screen_task(args):
    """ENS, generations, and margin of a block of families at one hour, at the median forecast or the high point."""
    d, h, high, lo, hi = args
    g = G[d]
    lam = float(LAMBDA_H[h])
    U = np.zeros((1, g.udim))
    if high:
        U[0, 3:] = g.high_point(h)
    e, n, m = np.empty(hi - lo), np.empty(hi - lo, int), np.empty(hi - lo)
    t0 = time.perf_counter()
    for i, f in enumerate(range(lo, hi)):
        U[0, :3] = RE[f]
        g.margin = 0.0
        r = g.simulate(h, lam, U)
        e[i], n[i], m[i] = r["ens"][0], r["ngen"][0], g.margin
    g.margin = None
    return d, h, high, lo, e, n, m, time.perf_counter() - t0


def design(scr, kind, d, h, l, assign, load_h):
    """Group of every family (tier 0 to NT - 1, watch, rest) and the screen runs and solutions charged to this cell."""
    ens, gen, mar = scr["ens"][d], scr["ngen"][d], scr["margin"][d]   # [point, hour, family], point 0 median, 1 high
    s = int(assign[h]) if kind == "shared" else h
    sh = ens[1, s] * load_h[h] / load_h[s]
    cand = sh >= KAPPA * l
    z = np.where(cand, np.maximum(ens[1, h], ens[0, h]), 0.0) / l
    runs = int(cand.sum()) * (1 if s == h else 2)
    sol = int((gen[0, h][cand] + 1).sum() + (0 if s == h else (gen[1, h][cand] + 1).sum()))
    T = np.full(z.size, REST)
    T[(sh > 0) | (mar[1, s] >= MARGIN)] = WATCH
    for t, lo in enumerate(TIER_EDGES):
        T[(z >= lo) & (z < (TIER_EDGES[t + 1] if t + 1 < NT else np.inf))] = t
    return T, runs, sol, int(cand.sum())


def group_q(a, muG):
    """Probability that a draw from q falls in each group (last axis: tiers, watch, rest); a sums to 1 or 0 over the tiers."""
    a = np.asarray(a, float)
    has = a.sum(-1, keepdims=True) > 0
    b = np.where(has, B_WATCH, 1 - C_DEF) if muG[WATCH] > 0 else np.zeros(has.shape)
    head = 1 - C_DEF - b
    c = np.where(has | (muG[WATCH] > 0), C_DEF, 1.0)
    return np.concatenate([head * a, b, np.zeros(has.shape)], -1) + c * muG


def allocation(x, muG):
    """Tier shares from the pilot's exceedances x (last axis: tiers)."""
    raw = muG[:NT] * np.sqrt((np.asarray(x, float) + 0.5) / (M_PILOT + 1)) * (muG[:NT] > 0)
    return raw / np.maximum(raw.sum(-1, keepdims=True), 1e-300)


# ------------------------------------------------------------------ direct reference
def ref_task(args):
    d, h, seqs, chunk = args
    g, NF = G[d], len(MU)
    a = dict(d=d, h=h, n=0, cnt=np.zeros(len(L_GRID), np.int64), fam_n=np.zeros(NF, np.int64),
             fam_k=np.zeros((NF, len(L_FAM)), np.int64), gen=0, gen_out=0, n_out=0, capped=0, sim_s=0.0, te=[], tf=[])
    for ss in seqs:
        U = np.random.default_rng(ss).standard_normal((chunk, g.udim))
        t0 = time.perf_counter()
        r = g.simulate(h, float(LAMBDA_H[h]), U)
        a["sim_s"] += time.perf_counter() - t0
        ens = r["ens"]
        fam = family_index(U, g.nl)[0]
        a["n"] += chunk
        a["cnt"] += chunk - np.searchsorted(np.sort(ens), L_GRID, side="right")
        a["fam_n"] += np.bincount(fam, minlength=NF)
        for j, l in enumerate(L_FAM):
            a["fam_k"][:, j] += np.bincount(fam[ens > l], minlength=NF)
        out = r["ninit"] > 0
        a["gen"] += int(r["ngen"].sum()); a["gen_out"] += int(r["ngen"][out].sum()); a["n_out"] += int(out.sum())
        a["capped"] += int(r["capped"].sum())
        t = ens > TAIL_MIN
        a["te"].append(ens[t].astype(np.float32)); a["tf"].append(fam[t].astype(np.int32))
    a["te"], a["tf"] = np.concatenate(a["te"]), np.concatenate(a["tf"])
    return a


def stage_ref(pool, build, n_ref, chunk, days):
    tasks, left = [], {}
    for d, sd in zip(DAYS, np.random.SeedSequence(SEED_REF).spawn(len(DAYS))):
        if d not in days:
            continue
        nchunk = n_ref[d] // chunk
        for h, sh in enumerate(sd.spawn(24)):
            if not os.path.exists(os.path.join(build, f"ref_{d}_{h:02d}.pkl")):
                sq = sh.spawn(nchunk)
                tasks += [(d, h, sq[i:i + CHUNKS_PER_TASK], chunk) for i in range(0, nchunk, CHUNKS_PER_TASK)]
                left[(d, h)] = len(range(0, nchunk, CHUNKS_PER_TASK))
    tasks.sort(key=lambda t: -t[0])                                   # day 3 first
    acc, t0 = {}, time.time()
    for a in pool.imap_unordered(ref_task, tasks):
        k = (a["d"], a["h"])
        if k not in acc:
            a["te"], a["tf"] = [a["te"]], [a["tf"]]
            acc[k] = a
        else:
            b = acc[k]
            for key in ("n", "cnt", "fam_n", "fam_k", "gen", "gen_out", "n_out", "capped", "sim_s"):
                b[key] = b[key] + a[key]
            b["te"].append(a["te"]); b["tf"].append(a["tf"])
        left[k] -= 1
        if left[k] == 0:
            b = acc.pop(k)
            b["te"], b["tf"] = np.concatenate(b["te"]), np.concatenate(b["tf"])
            o = np.lexsort((b["te"], b["tf"]))                        # an order that does not depend on the completion order
            b["te"], b["tf"] = b["te"][o], b["tf"][o]
            store(os.path.join(build, f"ref_{k[0]}_{k[1]:02d}.pkl"), b)
            print(f"  reference: day {k[0]}, hour {k[1]} stored, {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ repetitions with real cascade runs
def rep_task(args):
    d, h, l, rep, seq, T, n_main = args
    g, rng, lam = G[d], np.random.default_rng(seq), float(LAMBDA_H[h])
    muG = np.array([MU[T == t].sum() for t in range(NT + 2)])
    x, sol_p, pilot = np.zeros(NT, int), 0, 0
    t0 = time.perf_counter()
    for t in range(NT):
        mem = np.flatnonzero(T == t)
        if mem.size:
            f = rng.choice(mem, size=M_PILOT, p=MU[mem] / muG[t])
            U = np.empty((M_PILOT, g.udim)); U[:, :3] = RE[f]; U[:, 3:] = rng.standard_normal((M_PILOT, g.udim - 3))
            r = g.simulate(h, lam, U)
            x[t] = int((r["ens"] > l).sum()); pilot += M_PILOT; sol_p += int((r["ngen"] + 1).sum())
    a = allocation(x, muG)
    Q = group_q(a, muG)
    q = MU * (Q / np.where(muG > 0, muG, 1.0))[T]
    assert abs(q.sum() - 1) < 1e-9
    f = rng.choice(len(MU), size=n_main, p=q / q.sum())
    U = np.empty((n_main, g.udim)); U[:, :3] = RE[f]; U[:, 3:] = rng.standard_normal((n_main, g.udim - 3))
    r = g.simulate(h, lam, U)
    hit = r["ens"] > l
    Y = MU[f] / q[f] * hit
    return dict(d=d, h=h, l=l, rep=rep, est=float(Y.mean()), var_y=float(Y.var(ddof=1)), a=a, pilot=pilot, sol_p=sol_p,
                sol_m=int((r["ngen"] + 1).sum()), watch_hits=int((hit & (T[f] == WATCH)).sum()),
                rest_hits=int((hit & (T[f] == REST)).sum()), sim_s=time.perf_counter() - t0)


# ------------------------------------------------------------------ joint test of 24 bounds (finite population)
def psi(x):
    return np.sign(x) * np.log1p(np.abs(x) + 0.5 * x * x)


def joint_task(args):
    """All replications of one hour: bound at the stop, repetitions, and whether the true risk exceeds the bound."""
    h, muG, piG, seq, v_mult, chi, R = args
    rng = np.random.default_rng(seq)
    p_true = float((muG * piG).sum())
    level = DELTA / 24
    logc, logthr = np.log(4 / level), np.log(2 / level)
    x = rng.binomial(M_PILOT, np.where(muG[:NT] > 0, piG[:NT], 0.0), size=(R, NT))
    Q = group_q(allocation(x, muG), muG)
    W = np.where(Q > 0, muG / np.maximum(Q, 1e-300), 0.0)             # weight mu/q, constant within a group
    cell = np.concatenate([Q * piG, np.clip(1 - (Q * piG).sum(1, keepdims=True), 0, 1)], 1)

    def draw(sel, k):
        """k repetitions (means over M_REP runs) for each selected replication."""
        hits = rng.multinomial(M_REP, np.repeat(cell[sel], k, axis=0))[:, :NT + 2].reshape(len(sel), k, NT + 2)
        return (hits * W[sel][:, None, :]).sum(2) / M_REP

    zp = draw(np.arange(R), N_PILOT_REP)
    mp = zp.mean(1)
    ok = mp > 0
    v = np.maximum(np.where(ok, v_mult * K_INF * zp.var(1, ddof=1) / np.maximum(mp, 1e-300) ** 2, 1.0), 1e-3)
    grid = np.logspace(-6, -2, 1200)
    out_up = np.full(R, np.nan); out_n = np.full(R, N_REP_MAX); state = np.full(R, 2)   # 0 stopped, 1 emptied, 2 no stop
    vp = v[:, None] + chi / (C_DEF * M_REP * grid[None, :])           # V(p)/p^2
    ip = np.clip(np.searchsorted(grid, mp), 0, grid.size - 1)
    nstar = np.clip(50.0 * vp[np.arange(R), ip] * logc, 50, N_REP_MAX)
    cb = np.sqrt(2 * logc / nstar)[:, None]
    coef = cb / np.sqrt(vp)
    act = np.flatnonzero(ok)
    S = np.zeros((R, grid.size)); K = np.zeros_like(S); s1 = np.ones_like(S); s2 = np.full_like(S, 2.0)
    rej = np.zeros_like(S, bool)
    n, cnt, BL = 0, 1, 50
    while act.size and n < N_REP_MAX:
        Z = draw(act, BL)
        Sa, Ka, A1, A2, rj, cf, inv = S[act], K[act], s1[act], s2[act], rej[act], coef[act], 1 / (vp[act] * grid ** 2)
        cb2 = cb[act, 0] ** 2 / 2
        done = np.zeros(act.size, bool)
        for i in range(BL):
            n += 1
            z = Z[:, i:i + 1]
            Sa += psi(cf * (z / grid - 1.0))
            if n % 2 == 0:
                xx = 0.5 * (z - Z[:, i - 1:i]) ** 2 * inv
                m = A1 / cnt
                var = np.maximum(A2 / cnt - m * m, 1e-12)
                lam = np.clip((m - 1) / (var + (m - 1) ** 2), 0.0, LAM_MAX)
                Ka += np.log1p(lam * (xx - 1.0)); A1 += xx; A2 += xx * xx; cnt += 1
                rj |= Ka >= logthr
            keep = (np.abs(Sa) < (n * cb2 + logc)[:, None]) & ~rj
            anyk = keep.any(1)
            up = np.where(anyk, grid.size - 1 - np.argmax(keep[:, ::-1], 1), 0)
            lo = np.where(anyk, np.argmax(keep, 1), 0)
            hw = (grid[up] - grid[lo]) / (grid[up] + grid[lo])
            st = ~done & anyk & (hw <= HW_STOP) & (n >= 2)
            em = ~done & ~anyk
            out_up[act[st]] = grid[np.minimum(up[st] + 1, grid.size - 1)]     # first grid point above the retained set
            out_n[act[st]] = n; state[act[st]] = 0
            out_n[act[em]] = n; state[act[em]] = 1
            done |= st | em
        S[act], K[act], s1[act], s2[act], rej[act] = Sa, Ka, A1, A2, rj
        act = act[~done]
    if act.size:                                                      # no stop: the bound at the last repetition
        keep = (np.abs(S[act]) < (n * cb[act, 0] ** 2 / 2 + logc)[:, None]) & ~rej[act]
        up = np.minimum(grid.size - np.argmax(keep[:, ::-1], 1), grid.size - 1)
        out_up[act] = np.where(keep.any(1), grid[up], np.nan)
    below = np.isfinite(out_up) & (np.nan_to_num(out_up, nan=1.0) < p_true)                      # bound below the true risk
    return dict(h=h, p=p_true, up=out_up, n=out_n, state=state, false=below, v=v, pilot=int((muG[:NT] > 0).sum()) * M_PILOT,
                nofail=int((~ok).sum()))


def cp(k, n):
    return stats.binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")


def direct_runs_for_bound(p, level, hw=HW_STOP):
    """Direct runs whose exact one-sided bound at this level, at the mean count, exceeds the risk by the fraction hw."""
    n = stats.norm.isf(level) ** 2 / (p * hw ** 2)
    for _ in range(80):
        n *= ((stats.beta.isf(level, n * p + 1, n * (1 - p)) / p - 1) / hw) ** 2
    return n


# ------------------------------------------------------------------ run times in one process
def stage_time(d, scr, S, assign, rule, n_dir, n_rep, n_fam, n_main):
    """Milliseconds for one run (processor and wall-clock time) of every kind of run of the design and of direct sampling."""
    g, load_h, NF = G[d], G[d].Pload.sum(1), len(MU)
    out = {k: np.full((24, 2), np.nan) for k in ("direct", "strat", "cand", "screen")}

    def clock(f, n):
        a, b = time.process_time(), time.perf_counter()
        f()
        return 1e3 * (time.process_time() - a) / n, 1e3 * (time.perf_counter() - b) / n

    for h, sq in enumerate(np.random.SeedSequence([SEED_TIME, d]).spawn(24)):
        rng, l = np.random.default_rng(sq), float(rule[h])
        T = design(scr, "shared", d, h, l, assign, load_h)[0]

        def direct():
            U = rng.standard_normal((n_dir, g.udim))
            (g.simulate(h, float(LAMBDA_H[h]), U)["ens"] > l).sum()

        def strat():
            for r, s_ in enumerate(sq.spawn(n_rep)):
                rep_task((d, h, l, r, s_, T, n_main))

        def single(hour, high, fam):
            U = np.zeros((1, g.udim))
            if high:
                U[0, 3:] = g.high_point(hour)
            for f in fam:
                U[0, :3] = RE[f]
                g.margin = 0.0
                g.simulate(hour, float(LAMBDA_H[hour]), U)
            g.margin = None

        out["direct"][h] = clock(direct, n_dir)
        pilot = M_PILOT * int(sum((T == t).any() for t in range(NT)))
        out["strat"][h] = clock(strat, n_rep * (pilot + n_main))
        s = int(assign[h])
        cand = np.flatnonzero(scr["ens"][d][1, s] * load_h[h] / load_h[s] >= KAPPA * l)
        fam = rng.choice(cand, size=n_fam)
        out["cand"][h] = clock(lambda: (single(h, False, fam), single(h, True, fam)), 2 * n_fam)
        if h in S:
            fam = rng.integers(0, NF, size=n_fam)
            out["screen"][h] = clock(lambda: single(h, True, fam), n_fam)
    return out


# ------------------------------------------------------------------ analysis of one day
def analyze(d, g, scr, ref, reps, joint, S, assign, brng, quick, tm):
    NF, load_h = len(MU), g.Pload.sum(1)
    N = ref[0]["n"]
    P = np.array([[r["fam_k"][:, j].sum() / N for j in range(len(L_FAM))] for r in ref])
    rule = rule_thresholds(P)
    sol_ref = np.array([1 + r["gen"] / r["n"] for r in ref])
    sol_out = np.array([1 + r["gen_out"] / r["n_out"] for r in ref])
    nan24 = np.full(24, np.nan)
    ms_dir, ms_rep, ms_cand = (tm[k][:, 0] if tm else nan24 for k in ("direct", "strat", "cand"))
    sec_screen = float(np.nansum(tm["screen"][:, 0])) * len(MU) / 1e3 if tm else np.nan                  # all shared screens
    print("=" * 100)
    print(f"DAY {d}" + (" (not used in the design; the test day)" if d == 3 else " (used in the design; new random numbers)"))
    print(f"1. Direct reference: {N:.0e} runs at each hour; {sum(r['sim_s'] for r in ref) / 3600:.1f} core-hours on a busy machine; "
          f"capped runs {sum(r['capped'] for r in ref)}")
    if tm:
        print("   time of one run in ms, processor time of one process, mean over the hours (largest ratio of wall-clock to processor "
              "time): " + "; ".join(f"{name} {np.nanmean(tm[k][:, 0]):.4f} ({np.nanmax(tm[k][:, 1] / tm[k][:, 0]):.2f})" for k, name in
                                    (("direct", "direct"), ("strat", "pilot and main"), ("cand", "candidates"), ("screen", "screens"))))
    print("   hour, risk at 500, 750, ..., 2,500 MWh, threshold nearest to a risk of 1e-4, solutions for each run")
    for h in range(24):
        print(f"   {h:2d}  " + " ".join(f"{P[h, JL[float(l)]]:.2e}" for l in L_RULE) + f"  {rule[h]:.0f}  {sol_ref[h]:.3f}")
    print(f"2. Repetitions: {len(reps)} in all; costs for a 10% CoV")
    by = {}
    for a in reps:
        by.setdefault((a["h"], a["l"]), []).append(a)
    sh_runs = len(S) * NF
    sh_sol = int(sum((scr["ngen"][d][1, s] + 1).sum() for s in S))
    cell = {}
    for h in range(24):
        for l in sorted({float(x) for x in L_RULE if P[h, JL[float(x)]] >= P_MIN} | {float(rule[h])}):
            r, j = ref[h], JL[l]
            k = int(r["fam_k"][:, j].sum())
            if k == 0:
                continue
            p = k / N
            T, sr, ssol, nc = design(scr, "shared", d, h, l, assign, load_h)
            pf = r["fam_k"][:, j] / np.maximum(r["fam_n"], 1)
            p_mu = float((MU * pf).sum())

            def implied(T_, a_=None):
                """Main runs for a 10% CoV from the reference's shares; the allocation defaults to the expected pilot."""
                muG = np.array([MU[T_ == t].sum() for t in range(NT + 2)])
                hit = np.array([(MU * pf)[T_ == t].sum() for t in range(NT + 2)])
                if a_ is None:
                    a_ = allocation(M_PILOT * hit[:NT] / np.maximum(muG[:NT], 1e-300), muG)
                Q = group_q(a_, muG)
                return ((hit * muG / np.maximum(Q, 1e-300)).sum() - p_mu ** 2) / p_mu ** 2 / 0.01
            c = dict(p=p, k=k, d10=(1 - p) / (0.01 * p), scr=sr, scr_sol=ssol, ncand=nc,
                     pilot=M_PILOT * int(sum((T == t).any() for t in range(NT))), nwatch=int((T == WATCH).sum()),
                     miss=int(r["fam_k"][T == REST, j].sum()), watch=int(r["fam_k"][T == WATCH, j].sum()))
            c["cond"] = (1 - 2 * p) / (0.01 * 2 * p)                  # direct sampling given an outage (probability 1/2)
            A = by.get((h, l))
            c["i10"] = np.mean([implied(T, a["a"]) for a in A]) if A else implied(T)
            To, so, _, _ = design(scr, "own", d, h, l, assign, load_h)
            c["own"] = NF + so + M_PILOT * int(sum((To == t).any() for t in range(NT))) + implied(To)
            c["runs_i"] = sr + c["pilot"] + c["i10"]
            c["gain_i"] = c["d10"] / (sh_runs / 24 + c["runs_i"])
            c["chi"] = c["miss"] / k
            c["chi_hi"] = float(stats.beta.ppf(0.95, c["miss"] + 1, k - c["miss"])) if c["miss"] < k else 1.0
            if A:
                e = np.array([a["est"] for a in A])
                n_main = N_MAIN if not quick else 500
                c["m10"] = n_main * (e.std(ddof=1) / e.mean()) ** 2 / 0.01
                eb = e[brng.integers(0, len(e), size=(N_BOOT, len(e)))]
                c["mb"] = n_main * (eb.std(1, ddof=1) / eb.mean(1)) ** 2 / 0.01
                c["rel"] = e.mean() / p - 1
                c["rel_hw"] = 1.96 * np.sqrt(e.var(ddof=1) / len(e) / p ** 2 + (1 - p) / k)
                c["runs"] = sr + c["pilot"] + c["m10"]
                c["gain"] = c["d10"] / (sh_runs / 24 + c["runs"])
                c["gain_cond"] = c["cond"] / (sh_runs / 24 + c["runs"])
                sm = np.mean([a["sol_m"] for a in A]) / n_main
                c["sol_run"] = sm
                c["sol"] = ssol + np.mean([a["sol_p"] for a in A]) + c["m10"] * sm
                c["gain_sol"] = c["d10"] * sol_ref[h] / (sh_sol / 24 + c["sol"])
                c["sol_i"] = c["sol"] + (c["i10"] - c["m10"]) * sm
                c["sec"] = (ms_cand[h] * sr + ms_rep[h] * (c["pilot"] + c["m10"])) / 1e3
                c["gain_sec"] = c["d10"] * ms_dir[h] / 1e3 / (sec_screen / 24 + c["sec"])
                print(f"   hour {h:2d}, {l:5.0f} MWh: risk {p:.3e}; estimates differ by {100 * c['rel']:+.1f}% +/- "
                      f"{100 * c['rel_hw']:.1f}%; runs {sr} + {c['pilot']} + {c['m10']:.0f} (implied {c['i10']:.0f}) against "
                      f"{c['d10']:.3e}; gain in runs {c['gain']:.1f} (implied {c['gain_i']:.1f}), in solutions {c['gain_sol']:.1f}, in time "
                      f"{c['gain_sec']:.1f}; watch {c['watch'] / k:.4f} ({c['nwatch']} families); missed {c['miss']} of {k} (at most "
                      f"{c['chi_hi']:.5f}){' <- rule' if l == rule[h] else ''}")
            cell[(h, l)] = c
    z = np.array([c["rel"] / (c["rel_hw"] / 1.96) for c in cell.values() if "rel" in c])
    print(f"   agreement with the reference over {len(z)} cells: mean standardized difference {z.mean():+.2f}, sum of squares "
          f"{np.sum(z ** 2):.1f} (p = {stats.chi2.sf(np.sum(z ** 2), len(z)):.3f})")

    def day_total(keys, label):
        keys = [k for k in keys if k in cell]
        C = [cell[k] for k in keys]
        dr = sum(c["d10"] for c in C)
        si = sh_runs + sum(c["runs_i"] for c in C)
        mk, kk = sum(c["miss"] for c in C), sum(c["k"] for c in C)
        txt = (f"   {label}: {len(keys)} hours, risks {min(c['p'] for c in C):.2e} to {max(c['p'] for c in C):.2e}; direct {dr:.3e} runs; "
               f"implied {si:.3e}, gain {dr / si:.1f} (own screens {dr / sum(c['own'] for c in C):.1f}), by hour "
               f"{min(c['gain_i'] for c in C):.1f} to {max(c['gain_i'] for c in C):.1f}; missed {mk} of {kk} (share at most "
               f"{stats.beta.ppf(0.95, mk + 1, kk - mk):.6f})")
        out = dict(hours=len(keys), direct=dr, implied=si, gain_implied=dr / si, miss=mk, k=kk)
        if all("runs" in c for c in C):
            s_ = sh_runs + sum(c["runs"] for c in C)
            b = dr / (sh_runs + sum(c["scr"] + c["pilot"] + c["mb"] for c in C))
            ds, ss = sum(c["d10"] * sol_ref[k[0]] for c, k in zip(C, keys)), sh_sol + sum(c["sol"] for c in C)
            dc = sum(c["cond"] for c in C); dcs = sum(c["cond"] * sol_out[k[0]] for c, k in zip(C, keys))
            dt = sum(c["d10"] * ms_dir[k[0]] for c, k in zip(C, keys)) / 1e3
            st = sec_screen + sum(c["sec"] for c in C)
            chi_up = stats.beta.ppf(0.95, mk + 1, kk - mk)
            g_low = dr / (s_ + sum(chi_up / (C_DEF * c["p"]) / 0.01 for c in C))
            gh, gs = [c["gain"] for c in C], [c["gain_sol"] for c in C]
            txt += (f"\n      measured over the repetitions: stratified {s_:.3e} runs (shared screens {sh_runs}, other screens "
                    f"{sum(c['scr'] for c in C)}, pilots {sum(c['pilot'] for c in C)}, main {sum(c['m10'] for c in C):.0f}); gain in runs "
                    f"{dr / s_:.1f} [{np.percentile(b, 2.5):.1f}, {np.percentile(b, 97.5):.1f}], {g_low:.1f} with the miss share at its upper "
                    f"limit, by hour {min(gh):.1f} to {max(gh):.1f} (median "
                    f"{np.median(gh):.1f}); in power-flow solutions {ds / ss:.1f}, by hour {min(gs):.1f} to {max(gs):.1f}; in processor time "
                    f"{dt / st:.1f}; against direct sampling that skips runs without an outage {dc / s_:.1f} in runs and {dcs / ss:.1f} in "
                    f"solutions; solutions for each main run {np.mean([c['sol_run'] for c in C]):.2f}")
            si_sol = sh_sol + sum(c["sol_i"] for c in C)
            txt += (f"\n      implied costs in power-flow solutions: direct {ds:.3e}, stratified {si_sol:.3e} (measured {ss:.3e}), gain "
                    f"{ds / si_sol:.1f}; implied gains against direct sampling that skips runs without an outage {dc / si:.1f} in runs and "
                    f"{dcs / si_sol:.1f} in solutions")
            out.update(strat=s_, gain=dr / s_, gain_lo=np.percentile(b, 2.5), gain_hi=np.percentile(b, 97.5), gain_min=min(gh),
                       gain_max=max(gh), gain_sol=ds / ss, gain_time=dt / st, gain_cond=dc / s_, gain_cond_sol=dcs / ss, gain_low=g_low)
        print(txt)
        return out
    print("3. The day as a whole")
    tot = day_total([(h, float(rule[h])) for h in range(24)], "threshold nearest to a risk of 1e-4 at each hour (summary rule)")
    for l in (1000.0, 1250.0, 1500.0, 1750.0):
        if any(P[h, JL[l]] >= P_MIN for h in range(24)):
            day_total([(h, l) for h in range(24) if P[h, JL[l]] >= P_MIN], f"{l:.0f} MWh, hours with a risk of at least 1e-5")

    print("4. Joint test of 24 hourly bounds (each at level 0.025/24; thresholds of the summary rule)")
    for name, A in joint.items():
        R_ = len(A[0]["n"])
        false = np.array([a["false"] for a in A])
        emp, nos = np.array([a["state"] == 1 for a in A]), np.array([a["state"] == 2 for a in A])
        anyf = false.any(0)
        runs = np.array([(a["n"] + N_PILOT_REP) * M_REP + a["pilot"] for a in A])
        total = runs.sum(0) + sh_runs + sum(cell[(h, float(rule[h]))]["scr"] for h in range(24))
        ratio = np.array([np.nanmean(a["up"]) / a["p"] for a in A])
        ci = cp(anyf.sum(), R_)
        hw = np.maximum(ratio - 1, 1e-3)
        ndir = sum(direct_runs_for_bound(a["p"], DELTA / 24, w) for a, w in zip(A, hw))
        nout = sum(direct_runs_for_bound(2 * a["p"], DELTA / 24, w) for a, w in zip(A, hw))
        full = np.array([np.isfinite(a["up"]) & ~a["false"] for a in A]).all(0)
        print(f"   {name}: days with at least one risk above its bound {anyf.sum()} of {R_} ({100 * anyf.mean():.2f}%, 95% [{100 * ci[0]:.2f}, "
              f"{100 * ci[1]:.2f}]%; nominal 2.5%); days with all 24 bounds stated and correct {100 * full.mean():.2f}%; single hours "
              f"{100 * false.mean():.4f}% (nominal {100 * DELTA / 24:.3f}%), largest at one hour {100 * false.mean(1).max():.2f}%")
        print(f"      sets emptied {100 * emp.mean():.3f}%, days with an emptied set {100 * emp.any(0).mean():.2f}%; no stop by {N_REP_MAX} "
              f"repetitions {100 * nos.mean():.2f}%; pilots without an exceedance {sum(a['nofail'] for a in A)}; runs for each day, with "
              f"screens and pilots: mean {total.mean():.3e}, 5th to 95th percentile {np.percentile(total, 5):.3e} to "
              f"{np.percentile(total, 95):.3e}; mean ratio of bound to risk {ratio.mean():.3f}; direct sampling with exact bounds of the same "
              f"mean ratio at every hour: {ndir:.3e} runs ({ndir / total.mean():.1f} times as many), {nout:.3e} if runs without an outage are "
              f"skipped ({nout / total.mean():.1f} times)")
    if not quick:
        A = joint["declared"]
        write_table(os.path.join(PGF, f"day{d}_rule.dat"), ["h", "ell", "risk", "direct_runs", "strat_runs", "gain_runs", "gain_solutions",
                    "gain_time", "missed", "mean_bound", "false_share"],
                    [(h, float(rule[h]), c["p"], c["d10"], sh_runs / 24 + c["runs"], c["gain"], c["gain_sol"], c["gain_sec"], c["miss"],
                      float(np.nanmean(A[h]["up"])), float(A[h]["false"].mean())) for h in range(24) for c in [cell[(h, float(rule[h]))]]])
        write_table(os.path.join(PGF, f"day{d}_risk.dat"), ["h"] + [f"p{int(l)}" for l in L_RULE] + [f"k{int(l)}" for l in L_RULE],
                    [(h, *[float(P[h, JL[float(l)]]) for l in L_RULE], *[int(round(P[h, JL[float(l)]] * N)) for l in L_RULE])
                     for h in range(24)])
        write_table(os.path.join(PGF, f"day{d}_cells.dat"), ["h", "ell", "risk", "direct_runs", "implied_runs", "gain_implied", "gain_runs",
                    "missed", "miss_upper", "watch_share"],
                    [(h, l, c["p"], c["d10"], sh_runs / 24 + c["runs_i"], c["gain_i"], c.get("gain", float("nan")), c["miss"], c["chi_hi"],
                      c["watch"] / c["k"]) for (h, l), c in sorted(cell.items())])
    return tot


def rule_thresholds(P):
    return np.array([L_RULE[np.argmin([abs(np.log(max(P[h, JL[float(l)]], 1e-12) / P_AIM)) for l in L_RULE])] for h in range(24)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=26)
    ap.add_argument("--stage", default="all", choices=["all", "screen", "ref", "reps", "joint", "time", "tables"])
    ap.add_argument("--days", default="3,2,1")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    quick, stage = args.quick, args.stage
    days = tuple(int(x) for x in args.days.split(","))
    if quick:
        days = tuple(d for d in days if d != 3)                       # day 3 is for the archived run only
    global SEED_REF, SEED_REPS, SEED_JOINT
    n_ref, chunk, r_reps, n_main, r_day = ({1: 10 ** 5, 2: 10 ** 5}, 10 ** 4, 4, 500, 50) if quick else (
        N_REF, REF_CHUNK, R_REPS, N_MAIN, R_DAY)
    if quick:
        SEED_REF, SEED_REPS, SEED_JOINT = 1, 2, 3
    build = os.path.join(HERE, "build", "grid_day" + ("_quick" if quick else ""))
    os.makedirs(build, exist_ok=True)
    T0 = time.time()
    _init()
    NF = len(MU)
    print("=" * 100)
    print(f"Stratified estimation over full days, design set in advance{' (QUICK TEST SIZES, other seeds)' if quick else ''}; stage {stage}")
    plan = {}
    for d in days:
        S, assign, D = screened_hours(G[d])
        plan[d] = (S, assign)
        print(f"day {d}: load {G[d].Pload.sum(1).min():.0f} to {G[d].Pload.sum(1).max():.0f} MW; largest base-case loading "
              f"{(np.abs(G[d].F0) / G[d].rating).max():.3f}; {len(S)} screened hours {S}; used by hours 0 to 23: {assign.tolist()}; largest "
              f"base-case flow difference {D[assign, np.arange(24)].max():.3f} of a rating")

    with get_context("spawn").Pool(args.procs, initializer=_init) as pool:
        # -------------------------------------------------------------- screens (all hours; only those used are charged)
        def path(name, d):
            return os.path.join(build, f"{name}_{d}.pkl")
        for d in days:
            if stage in ("all", "screen") and not os.path.exists(path("screen", d)):
                t0, step = time.time(), 1087
                tasks = [(d, h, hi, lo, min(lo + step, NF)) for h in range(24) for hi in (0, 1) for lo in range(0, NF, step)]
                one = dict(ens=np.zeros((2, 24, NF)), margin=np.zeros((2, 24, NF)), ngen=np.zeros((2, 24, NF), int), sim_s=np.zeros((2, 24)))
                for _, h, hi, lo, e, n_, m, dt in pool.imap_unordered(screen_task, tasks):
                    sl = slice(lo, lo + len(e))
                    one["ens"][hi, h, sl], one["ngen"][hi, h, sl], one["margin"][hi, h, sl] = e, n_, m
                    one["sim_s"][hi, h] += dt
                store(path("screen", d), one)
                print(f"day {d}: screens stored ({time.time() - t0:.0f} s)", flush=True)
        if stage == "screen":
            return
        # -------------------------------------------------------------- reference
        if stage in ("all", "ref"):
            stage_ref(pool, build, n_ref, chunk, days)
        if stage == "ref":
            return
        one = {d: load(path("screen", d)) for d in days}
        scr = {k: {d: one[d][k] for d in days} for k in ("ens", "margin", "ngen", "sim_s")}
        ref = {d: [load(os.path.join(build, f"ref_{d}_{h:02d}.pkl")) for h in range(24)] for d in days}
        rule = {d: rule_thresholds(np.array([[r["fam_k"][:, j].sum() / r["n"] for j in range(len(L_FAM))] for r in ref[d]])) for d in days}
        # -------------------------------------------------------------- repetitions
        for d, sd in zip(DAYS, np.random.SeedSequence(SEED_REPS).spawn(len(DAYS))):
            if d not in days or stage not in ("all", "reps") or os.path.exists(path("reps", d)):
                continue
            tasks, sq = [], sd.spawn(24 * len(L_FAM))
            for h in range(24):
                l = float(rule[d][h])
                T = design(scr, "shared", d, h, l, plan[d][1], G[d].Pload.sum(1))[0]
                tasks += [(d, h, l, r, s_, T, n_main) for r, s_ in enumerate(sq[h * len(L_FAM) + JL[l]].spawn(r_reps))]
            t0 = time.time()
            out = sorted(pool.imap_unordered(rep_task, tasks), key=lambda a: (a["h"], a["l"], a["rep"]))
            store(path("reps", d), out)
            print(f"  day {d}: {len(out)} repetitions, {time.time() - t0:.0f} s", flush=True)
        # -------------------------------------------------------------- joint test
        for d, sd in zip(DAYS, np.random.SeedSequence(SEED_JOINT).spawn(len(DAYS))):
            if d not in days or stage not in ("all", "joint") or os.path.exists(path("joint", d)):
                continue
            res = {}
            for (name, vm, chi, plant), sc in zip(CASES, sd.spawn(len(CASES))):
                tasks = []
                for h, s_ in enumerate(sc.spawn(24)):
                    l = float(rule[d][h]); r = ref[d][h]
                    T = design(scr, "shared", d, h, l, plan[d][1], G[d].Pload.sum(1))[0]
                    pf = r["fam_k"][:, JL[l]] / np.maximum(r["fam_n"], 1)
                    muG = np.array([MU[T == t].sum() for t in range(NT + 2)])
                    hit = np.array([(MU * pf)[T == t].sum() for t in range(NT + 2)])
                    if plant is not None:
                        hit[REST] = plant / (1 - plant) * hit[:REST].sum()
                    tasks.append((h, muG, np.where(muG > 0, hit / np.maximum(muG, 1e-300), 0.0), s_, vm, chi, r_day))
                t0 = time.time()
                res[name] = sorted(pool.imap_unordered(joint_task, tasks), key=lambda a: a["h"])
                print(f"  joint test, day {d}, {name}: {time.time() - t0:.0f} s", flush=True)
            store(path("joint", d), res)
    if stage in ("reps", "joint"):
        return
    # ------------------------------------------------------------------ run times, after the worker processes have ended
    for d in days:
        if stage in ("all", "time") and not os.path.exists(path("time", d)):
            t0 = time.time()
            sizes = (5000, 1, 30, 500) if quick else (400000, 2, 1000, N_MAIN)
            res = stage_time(d, scr, *plan[d], rule[d], *sizes)
            store(path("time", d), res)
            print(f"  day {d}: run times stored, {time.time() - t0:.0f} s; load average {os.getloadavg()[0]:.1f}", flush=True)
    if stage == "time":
        return
    tot = {d: analyze(d, G[d], scr, ref[d], load(path("reps", d)), load(path("joint", d)), *plan[d],
                      np.random.default_rng([SEED_BOOT, d]), quick, load(path("time", d)) if os.path.exists(path("time", d)) else None)
           for d in days}
    print("=" * 100)
    for d in days:
        t = tot[d]
        print(f"Summary, day {d}: gain in runs {t['gain']:.1f} [{t['gain_lo']:.1f}, {t['gain_hi']:.1f}], implied {t['gain_implied']:.1f}, with the miss "
              f"share at its upper limit {t['gain_low']:.1f}, by hour {t['gain_min']:.1f} to {t['gain_max']:.1f}; in power-flow solutions "
              f"{t['gain_sol']:.1f}; in processor time {t['gain_time']:.1f}; against direct sampling that skips runs without an outage "
              f"{t['gain_cond']:.1f} in runs and {t['gain_cond_sol']:.1f} in solutions; missed {t['miss']} of {t['k']} exceedances")
    print(f"elapsed {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
