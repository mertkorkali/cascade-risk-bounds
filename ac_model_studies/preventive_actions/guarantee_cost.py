#!/usr/bin/env python3
"""Extra cost of a limit on the cascade risk that is verified on new samples, as predicted by a first-order formula and as observed in simulated
repetitions of the whole procedure (IEEE 118-bus system, AC model, day 3).

Run:   python3 -I ac_model_studies/preventive_actions/guarantee_cost.py [--procs 14] [--until HH:MM] [--stage all|resample] [--quick]
It needs dl/case118.m and trained_score.npz (the classifier of random_accurate_runs.py), and it computes its schedules itself. The runs of
every hour are stored in build/day_ac_guarantee_cost/, so a second call repeats the analysis alone. It writes
tables/ac_model_studies/day_ac_guarantee_cost.dat and prints every number. numpy and scipy only. --quick tests the code on two hours of day 2 with
200,000 inputs, a limit of 3e-4, and other seeds in build/day_ac_guarantee_cost_quick/, and writes no table.

Question. A preventive action is the least-cost setting that meets a limit L on a tail quantity q of the energy not served (ENS), and it is returned
only if a new sample verifies the limit. The choice must therefore plan with a margin below the limit, and this margin costs money. Does a
first-order formula predict this extra cost?
Formula. Let c(q = L) be the cost of the least-cost action that meets the limit. The choice plans with the margin D = W + n_s s, with W the
half-width of the confidence bound that the new sample must give, s the standard error of the search estimate, and n_s = 2. For a limit on the
conditional value-at-risk (CVaR), the excess of a preset sequence of thresholds is added to D. The predicted extra cost is lambda D, with
lambda = -dc/dq at q = L. The prediction counts as successful if the observed extra cost lies within a factor of 1.5 of it. This factor, the
main case, and the rule below were set before the study.

Setting. Day 3 and the AC model of verified_actions.py, with its inputs, its trip thresholds, the larger loss of the two collapse rules, and its
least-cost dispatch with post-outage limits. The action has one parameter. The reserve stays at r = 0.10, and the post-outage limits tighten from
m = 1.00 (no action) to m = 0.64. The dispatch is a linear program, so its energy cost c(m) is a continuous function of m. It is computed at
steps of 0.01 and interpolated linearly. As in verified_actions.py, a post-outage limit that no dispatch can meet is exceeded at a penalty, which is not
part of the cost.
Hours. 0, 2, ..., 22, in two groups. The hours 0, 4, ..., 20 come first. If the runs of the hours 2, 6, ..., 22 are not complete at the clock time given
with --until, the study has the six hours of the first group. This rule depends on the clock only, and no result is computed before both groups have
ended. The archived run had such a limit, and all its runs were complete before it.

Runs. At ten settings of every hour, m = 1.00, 0.96, ..., 0.64, with 2,000,000 inputs drawn from the model's own distribution. The ten settings
share the inputs and the random numbers of the sampling. The estimator is the one of verified_actions_random_accurate_runs.py. The fast model scores every
input at every setting. There is no AC run below the level that 2% of the inputs of the setting exceed (taken from the scores of these inputs, at the
nearest class edge, before any AC run). Above it, the AC model runs with probability r = min(1, max(0.1, 3 sqrt(p))), with p the score. Every
sampled input is stored with its number, its family of initial outages, p, r, and both losses, so the simulation needs no new run. An input below
the level counts with a loss of zero.
Curves. Pr(ENS > 500 MWh) and the CVaR at the tail fraction 1e-4 are estimated at the ten settings. Their logarithms are fitted by the nearest
values (least squares) that do not rise as m falls, and these are interpolated linearly in m. The curves q(m) and c(m) are the truth of the
simulation, and m0 is the setting with q(m0) = L.

Cases
1. Main case. L = 1e-4 for Pr(ENS > 500 MWh), half-width W of 20% of L.
2. and 3. The same with half-widths of 10% and 30%.
4. and 5. L = 0.7 and 0.5 times the CVaR without action (m = 1.00), half-width of 20% of L.
An hour belongs to a case if its curve lies above L at m = 1.00 and below L/2 at m = 0.64. The other hours are listed.

Bounds. Attempt j = 0, ..., 3 of an hour has the level a_j = 0.025/24 2^(-j-1), as in verified_actions.py. The half-width for the mean of N values with the
standard deviation sd is sd sqrt(2 log(4/a_j)/N), the form of numbers_of_runs.py for a bound that holds at any stopping time (log log term omitted),
with sd from the sample. For the CVaR, eight thresholds l_1 < ... < l_8 rise geometrically from 0.4 L, and l_9 is the cap on ENS, 1.15 times the forecast
load. Every probability Pr(ENS > l_k) gets a bound at the level a_j/8, and the CVaR is then at most the smallest value over i of
l_i + sum over k >= i of (l_(k+1) - l_k) Pr(ENS > l_k)/1e-4. The excess is this value for the estimates themselves minus the CVaR.

Simulated procedure, 4,000 repetitions at each hour for the probability and 2,000 for the CVaR
  Sizes. The new sample of attempt j has the number N_j of inputs that gives the preset half-width at m0. The search sample has N_0 inputs.
  Search. The numbers of copies of the stored inputs are Poisson with mean N_0/2,000,000 and are the same for the ten settings. The estimates are
  fitted and interpolated like the curves. The margin of a setting is W + (2 + j) s plus the excess, with the variances of the search sample,
  and its logarithm is interpolated in m. The number of standard errors rises with every rejected attempt, as in verified_actions.py.
  Choice. The least-cost setting on the grid of 0.01 whose estimate plus margin is at most L and which costs more than any setting rejected before.
  Verification. An independent sample of N_j inputs, drawn in the same way and read once, at its end. The action is returned if the bound is at most
  L. Runs exist at ten settings only, so the deviation of the bound from the true value is taken from the nearest of them and scaled with the square
  root of q. After four rejections, or if no setting is left, no action is returned.
Observed extra cost. The mean of c(returned m) - c(m0) over the repetitions that return an action. The share of these repetitions and the share of all
repetitions that return an action with q above L are also given.
Predicted extra cost. lambda D with the values of W, s, and the excess in the stored runs at m0 for the first attempt, and with the slope over one
step of the settings, lambda = (c(m0 - 0.02) - c(m0 + 0.02)) / (L (ln q(m0 + 0.02) - ln q(m0 - 0.02))).

Preset rule. In the main case, the formula "holds" if the ratio of the observed to the predicted extra cost lies within [1/1.5, 1.5] at 80% of the hours or
more and for the sum over the hours, "partly" if only the sum lies there, and otherwise it "does not hold". The same words are given for the
further cases, which do not change the outcome of the main case.
Parts of a deviation, for description only. Three values without sampling noise are printed relative to the prediction. They are the cost of the
margin D on the curves instead of their tangents, the cost with the margin that every setting has (its variance falls with q), and the same
on the grid of 0.01.

What the test can show. Both sides use the same curves. The comparison tests the linearization, the discrete choice, the noise of the search and of the
verification, and the repeated attempts. It does not test the curves. An error of the AC model, of the fast model below the level, or of the
2,000,000 inputs (a standard error of about 8% at a risk of 1e-4) changes both sides. In an application, lambda would also come from noisy estimates.

Known before the script was stored. The results of all scripts named above for day 3 had been read, among them the risks without action (1.0e-4 to 4.3e-3 at the
even hours), the costs of the settings (0.10, m) at steps of 0.05, the estimates of their risks from at most 100,000 runs of the search, and the CVaR
without and with the actions. The thresholds of the CVaR were compared on stored direct runs of day 3 (the excess was 5% to 22% of the CVaR with the first one at 0.4).
No curve and no extra cost had been computed for day 3. The test on day 2 gave ratios of 1.50 (8 h) and 1.59 (19 h) in case 1, so an outcome against
the formula was possible. It changed no setting.

Stage resample, ADDED AFTER THE RESULTS HAD BEEN READ. It makes no run of a cascade model and changes no setting and no result of the stage all. It answers three
questions that the results raised, for the cases 1 to 3.
  (a) How far does the outcome depend on the sampling error of the curves? The stored inputs of every hour are resampled 200 times (Poisson(1) copies of every
  sampled input, the same at the ten settings), and the prediction, the simulation with 500 repetitions, and the preset rule are repeated each time.
  (b) Is the slope at the limit the cause of the error, or the margin D itself? The observed extra cost is also compared with c(q = L - D) - c(q = L), the cost of
  the same margin read along the curves. This value had been printed as a part of the deviation, but its use as a prediction was not set in advance.
  (c) Does the outcome depend on the distance over which the slope lambda is taken? Distances of 0.005 to 0.08 on each side of m0 replace the preset 0.02.
In the archived run, the standard error of the risk at m0 was 7% to 11% by hour, so the 8% stated above was slightly too low.

Limits. One family of actions with one parameter, one day, one system, and one level of the risk. The half-widths rest on a normal approximation with the
variance of the sample, which is no guarantee where few failures occur, in particular for the highest thresholds of the CVaR. No allowance is made for
failures below the level of the score. Of the failures of direct runs of day 3, 22 of 2,938 without action and 0 of 2,333 with the actions of
verified_actions.py lay below such a level. Losses below 500 MWh, which enter the CVaR where it is small, have not been compared in this way. The cost is
energy cost, without start-up and no-load costs. The models are prototypes that have not been compared with real cascades, and half of their inputs
start with an outage, so every risk is one within this model.
Seeds: 20261361 (inputs), 20261362 (sampling of the AC runs), 20261363 (simulation for the probability), 20261364 (simulation for the CVaR). --quick adds
1,000, and the stage resample uses the entropies (20261363, 9, resample, hour, 1).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, argparse
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import TimeoutError, get_context
import verified_actions as A
import stratified_sampling_day as gd
import random_accurate_runs as R
import verified_actions_random_accurate_runs as V

DAY, GROUPS = 3, ((0, 4, 8, 12, 16, 20), (2, 6, 10, 14, 18, 22))      # hours in the order of the computation
ELL, EPS, DELTA, BETA = 500.0, 1e-4, 0.025, 1e-4
FAMILY = [(0.10, round(1.0 - 0.01 * i, 2)) for i in range(37)]        # reserve and post-outage limit, m = 1.00, 0.99, ..., 0.64
STEP = 4
NODE = np.arange(0, len(FAMILY), STEP)                                # settings with runs, m = 1.00, 0.96, ..., 0.64
N_INPUT, N_PART = 2 * 10 ** 6, 20000                                  # inputs of every setting and hour, inputs of one task
N_S, J_MAX, N_BATCH, WINDOW, FACTOR = 2.0, 4, 500, 2, 1.5
N_REP = dict(risk=4000, cvar=2000)                                    # simulated repetitions at each hour
CASES = (("risk", 0.20, None), ("risk", 0.10, None), ("risk", 0.30, None), ("cvar", 0.20, 0.7), ("cvar", 0.20, 0.5))    # half-width, share of the CVaR
N_RUNG, FIRST, CAP, T_LOW = 8, 0.4, 1.15, 100.0                       # thresholds of a CVaR limit, first one, cap on ENS, smallest t (MWh)
N_RESAMPLE, N_REP_RESAMPLE, WINDOWS = 200, 500, (0.5, 1, 2, 3, 4, 6, 8)   # stage resample
SEEDS = dict(inputs=20261361, sampling=20261362, risk=20261363, cvar=20261364)
QUICK = dict(DAY=2, GROUPS=((8,), (19,)), EPS=3e-4, N_INPUT=200000, N_PART=10000, N_REP=dict(risk=1000, cvar=1000))
MODEL, TODAY = None, None                                             # classifier and day of a worker


# ------------------------------------------------------------------ runs
def start(day, schedules, model):
    """Models of one day with the family of settings above in place of the settings of verified_actions.py."""
    global MODEL, TODAY
    MODEL, TODAY, A.SETTINGS = model, day, FAMILY
    R._init([day], {(day,) + k: v for k, v in schedules.items()})
    A.W = R.W.w[day]


def parts_of(h, n, size, seed):
    """Draws the numbers of inputs of every initiating family and divides them into tasks: first input, families, and their numbers."""
    mu = gd.mu_exact(186)
    cnt = np.random.default_rng([seed, h]).multinomial(n, mu / mu.sum())
    out, fam, num, first = [], [], [], 0
    for f in np.flatnonzero(cnt):
        c = int(cnt[f])
        while c:
            k = min(c, size - sum(num))
            fam.append(int(f)); num.append(k); c -= k
            if sum(num) == size:
                out.append((first, np.array(fam), np.array(num))); first += size; fam, num = [], []
    if num:
        out.append((first, np.array(fam), np.array(num)))
    return out


def errors(seed, h, j, n):
    """Normalized forecast errors of the n inputs of task j, the same for every setting."""
    return np.random.default_rng([seed, h, 1 + j]).standard_normal((n, A.W.g.udim - 3)).astype(np.float32)


def score_task(a):
    """Score of every input of one task at every setting with runs."""
    h, j, (first, fam, num), seed = a
    t0, at = time.process_time(), np.concatenate([[0], np.cumsum(num)])
    E, X = errors(seed, h, j, at[-1]), np.empty((NODE.size, at[-1], len(R.FEATURES)), np.float32)
    for f, lo, hi in zip(fam, at[:-1], at[1:]):
        for s in range(lo, hi, R.N_MAX):
            x = E[s:min(s + R.N_MAX, hi)].astype(float)
            for c, i in enumerate(NODE):
                X[c, s:s + len(x)] = R.W.fast[TODAY].run(h, R.W.sched[TODAY, h, i], R.W.out[f], x)
    return np.stack([R.predict(MODEL, x, ELL) for x in X], 1).astype(np.float32), time.process_time() - t0


def ac_task(a):
    """ENS under both collapse rules for the sampled inputs sel[c] of one task at every setting c."""
    h, j, (first, fam, num), seed, sel = a
    t0, w, E, f, res = time.process_time(), A.W, errors(seed, h, j, int(num.sum())), np.repeat(fam, num), []
    for i, k in zip(NODE, sel):
        e = np.zeros((2, k.size))
        if k.size:
            st, (Pl, Ql, Ps) = w.state(h, i), w.inputs(h, np.concatenate([np.zeros((k.size, 3)), E[k].astype(float)], 1))
            for q in range(k.size):
                e[:, q] = w.cascade(st, Pl[q], Ql[q], Ps[q], np.flatnonzero(R.W.out[f[k[q]]]))[:2]
        e[~np.isfinite(e)] = np.inf                                   # a run without a finite loss counts as a failure and as a loss at the cap
        res.append(e)
    return res, time.process_time() - t0


def make_runs(pool, hours, n, size, seeds, path, end, say):
    """Scores, levels, and AC runs of the given hours, one file for each hour. A TimeoutError ends it at the time end."""
    get = lambda j: j.get(None if end is None else max(end - time.time(), 0.01))
    t0, parts = time.time(), {h: parts_of(h, n, size, seeds["inputs"]) for h in hours}
    jobs = {h: [pool.apply_async(score_task, ((h, j, p, seeds["inputs"]),)) for j, p in enumerate(parts[h])] for h in hours}
    late = {}
    for h in hours:
        S = [get(j) for j in jobs.pop(h)]
        hist = [sum(np.histogram(np.log10(s[0][:, c]), R.EDGES)[0] for s in S) for c in range(NODE.size)]
        lev, plan, rec = [V.level_of(x, n) for x in hist], [], [dict(id=[], fam=[], p=[], r=[]) for _ in NODE]
        for j, (p, s) in enumerate(zip(parts[h], S)):
            v, fam, sel = np.random.default_rng([seeds["sampling"], h, j]).random(len(s[0])), np.repeat(p[1], p[2]), []
            for c in range(NODE.size):
                r = V.rule(s[0][:, c].astype(float), (V.C_RATE, lev[c][0]), V.R_LOW)
                k = np.flatnonzero(v < r); sel.append(k)
                for name, x in (("id", p[0] + k), ("fam", fam[k]), ("p", s[0][k, c]), ("r", r[k])):
                    rec[c][name].append(x)
            plan.append(sel)
        late[h] = (lev, rec, sum(s[1] for s in S), [pool.apply_async(ac_task, ((h, j, p, seeds["inputs"], sel),)) for j, (p, sel) in enumerate(zip(parts[h], plan))])
        say(f"  hour {h}: scores of {n} inputs at {NODE.size} settings, {time.time() - t0:.0f} s")
    for h in hours:
        lev, rec, sec, jobs_ac = late.pop(h)
        Y = [get(j) for j in jobs_ac]
        for c in range(NODE.size):
            rec[c] = {k: np.concatenate(v) for k, v in rec[c].items()}
            rec[c]["u"], rec[c]["l"] = np.concatenate([y[0][c] for y in Y], 1)
        gd.store(path(h), dict(n=n, level=lev, runs=rec, sec=(sec, sum(y[1] for y in Y))))
        say(f"  hour {h}: {sum(len(x['r']) for x in rec)} AC runs stored, {time.time() - t0:.0f} s")


# ------------------------------------------------------------------ tail quantities of a sample from the stored runs
def monotone(y):
    """Least-squares fit to every row of y that does not increase along the row."""
    k, s = y.shape[1], np.concatenate([np.zeros((len(y), 1)), np.cumsum(y, 1)], 1)
    mean = lambda a, b: (s[:, b + 1] - s[:, a]) / (b + 1 - a)
    return np.stack([np.min([np.max([mean(a, b) for b in range(i, k)], 0) for a in range(i + 1)], 0) for i in range(k)], 1)


class Risk:
    """Pr(ENS > ELL) at every setting with runs, from numbers of copies C of the stored inputs (rows of samples)."""
    def __init__(self, a, limit):
        fail = [np.maximum(x["u"], x["l"]) > ELL for x in a["runs"]]
        ids = np.unique(np.concatenate([x["id"][y] for x, y in zip(a["runs"], fail)]))
        self.n, self.limit, self.size, self.X = a["n"], limit, ids.size, np.zeros((ids.size, NODE.size))
        for c, (x, y) in enumerate(zip(a["runs"], fail)):
            self.X[np.searchsorted(ids, x["id"][y]), c] = 1.0 / x["r"][y]

    def values(self, C, N, bound=False):
        """Estimates and standard deviations of the value of one input; a setting without a failure counts with one."""
        q = C @ self.X / N
        return dict(est=np.maximum(q, 1.0 / N), sd=np.sqrt(np.maximum(C @ self.X ** 2 / N - q * q, 1.0 / N)))

    def upper(self, s, N, level):
        """Upper confidence bound, and the bound for half-widths of zero."""
        return s["est"] + s["sd"] * np.sqrt(2.0 * np.log(4.0 / level) / N), s["est"]


class CVaR:
    """CVaR at the tail fraction BETA, and its bound from the exceedance probabilities of a preset sequence of thresholds."""
    def __init__(self, a, limit, cap):
        self.n, self.limit, self.t = a["n"], limit, np.arange(T_LOW, cap, 50.0)
        self.l = FIRST * limit * (cap / (FIRST * limit)) ** (np.arange(N_RUNG) / N_RUNG)
        self.step = np.diff(np.append(self.l, cap))
        loss = [np.minimum(np.maximum(x["u"], x["l"]), cap) for x in a["runs"]]
        ids = np.unique(np.concatenate([x["id"][y > T_LOW] for x, y in zip(a["runs"], loss)]))
        self.size, self.at, self.F, self.G = ids.size, [], [], []
        for x, y in zip(a["runs"], loss):
            k = y > T_LOW
            self.at.append(np.searchsorted(ids, x["id"][k]))
            f = np.maximum(y[k][:, None] - self.t, 0.0) / x["r"][k][:, None]
            g = (y[k][:, None] > self.l) / x["r"][k][:, None]
            self.F.append(np.concatenate([f, f * f], 1)); self.G.append(np.concatenate([g, g * g], 1))

    def values(self, C, N, bound=False):
        """Estimates of the CVaR and of the exceedance probabilities, with standard deviations; with bound only the latter."""
        est, sd, p, dev = (np.zeros((len(C), NODE.size) + x) for x in ((), (), (N_RUNG,), (N_RUNG,)))
        for c in range(NODE.size):
            D = C[:, self.at[c]]
            g = D @ self.G[c] / N
            p[:, c], dev[:, c] = g[:, :N_RUNG], np.sqrt(np.maximum(g[:, N_RUNG:] - g[:, :N_RUNG] ** 2, 1.0 / N))
            if not bound:
                f, K, row = D @ self.F[c] / N, self.t.size, np.arange(len(C))
                v = self.t + f[:, :K] / BETA
                k = v.argmin(1)
                est[:, c], sd[:, c] = v[row, k], np.sqrt(np.maximum(f[row, K + k] - f[row, k] ** 2, 1.0 / N)) / BETA
        return dict(est=est, sd=sd, p=p, dev=dev)

    def upper(self, s, N, level):
        total = lambda p: (self.l + np.cumsum((self.step * p / BETA)[..., ::-1], -1)[..., ::-1]).min(-1)
        return total(s["p"] + s["dev"] * np.sqrt(2.0 * np.log(4.0 * N_RUNG / level) / N)), total(s["p"])


# ------------------------------------------------------------------ formula and simulation
WEIGHT = np.maximum(0.0, 1.0 - np.abs(np.arange(len(FAMILY))[:, None] - NODE) / STEP)     # linear interpolation between the settings with runs


def levels(j):
    return DELTA / 24 * 2.0 ** (-j - 1)


def study(a):
    """One case at one hour: prediction, values without sampling noise, and simulated repetitions."""
    h, runs, cost, cap, (kind, width, share), eps, n_rep, seed = a
    a = gd.load(runs) if isinstance(runs, str) else resampled(*runs)
    if kind == "risk":
        T = Risk(a, eps)
    else:
        none = CVaR(a, 1000.0, cap)                                   # the estimates of the CVaR do not depend on the limit
        T = CVaR(a, share * none.values(np.ones((1, none.size)), none.n)["est"][0, 0], cap)
    L, pop = T.limit, T.values(np.ones((1, T.size)), T.n)
    out = dict(h=h, limit=L, raw=pop["est"][0], first=pop["est"][0, 0], last=pop["est"][0, -1], failures=T.size)
    lq = monotone(np.log(pop["est"]))[0]
    if not (lq[0] > np.log(L) and lq[-1] < np.log(0.5 * L)):
        return out                                                    # the limit does not bind or leaves no room for a margin
    grid = np.arange(len(FAMILY))
    Q, c_of = (lambda x: np.exp(np.interp(x, NODE, lq))), (lambda x: np.interp(x, grid, cost))
    k = int(np.argmax(lq <= np.log(L)))
    inverse = lambda v, k: NODE[k - 1] + STEP * (lq[k - 1] - np.log(v)) / (lq[k - 1] - lq[k])
    x0 = inverse(L, k)
    def slope(w):
        lo, hi = max(x0 - w, 0.0), min(x0 + w, grid[-1])
        return (c_of(hi) - c_of(lo)) / (L * np.log(Q(lo) / Q(hi)))

    lam = slope(WINDOW)
    out["slopes"] = [slope(w) for w in WINDOWS]                       # used in the stage resample only
    # quantities at the limit, interpolated between the settings with runs, and sample sizes
    node = lambda y: float(np.exp(np.interp(x0, NODE, np.log(np.maximum(y, 1e-9 * L)))))
    half = lambda N, j: node(np.subtract(*T.upper(pop, N, levels(j)))[0])
    N = []
    for j in range(J_MAX):
        a0, a1 = 1e3, 1e12
        for _ in range(60):
            mid = np.sqrt(a0 * a1)
            a0, a1 = (mid, a1) if half(mid, j) > width * L else (a0, mid)
        N.append(int(round(a1)))
    s = node(pop["sd"][0]) / np.sqrt(N[0])
    excess = float(np.interp(x0, NODE, (T.upper(pop, N[0], levels(0))[1] - pop["est"])[0]))
    D = half(N[0], 0) + N_S * s + excess
    out.update(m0=1.0 - 0.01 * x0, lam=lam, N=N, W=half(N[0], 0), s=s, excess=excess, D=D, predicted=lam * D, base=cost[0], action=c_of(x0) - cost[0])

    def margin(v, j):
        """Estimates and margins at the settings with runs, interpolated to the grid; their sum must not exceed the limit."""
        U = T.upper(v, N[j], levels(j))[0] - v["est"] + (N_S + j) * v["sd"] / np.sqrt(N[0])
        return np.exp(monotone(np.log(v["est"])) @ WEIGHT.T), np.exp(np.log(np.maximum(U, 1e-9 * L)) @ WEIGHT.T)

    # without sampling noise: margin D of the formula, margin of each setting, and choice on the grid
    if L - D > Q(grid[-1]):
        out["curve"] = c_of(inverse(L - D, int(np.argmax(lq <= np.log(L - D))))) - c_of(x0)
    e, u = margin(pop, 0)
    fine = np.linspace(0, grid[-1], 10 * grid[-1] + 1)
    ok = np.exp(np.interp(fine, grid, np.log(e[0]))) + np.exp(np.interp(fine, grid, np.log(u[0]))) <= L
    if ok.any():
        out["margins"] = c_of(fine[ok]).min() - c_of(x0)
    if (e[0] + u[0] <= L).any():
        out["grid"] = cost[e[0] + u[0] <= L].min() - c_of(x0)
    # simulated repetitions
    rng, near, true = np.random.default_rng([seed, h, int(100 * width), int(100 * (share or 0))]), np.minimum((grid + STEP // 2) // STEP, NODE.size - 1), Q(grid)
    back, tries, fails = np.full(n_rep, -1), np.zeros(n_rep, int), np.zeros(J_MAX, int)
    for b in range(0, n_rep, N_BATCH):
        B = min(N_BATCH, n_rep - b)
        v = T.values(rng.poisson(N[0] / T.n, (B, T.size)).astype(float), N[0])       # search, the same inputs for every setting
        act, past = np.arange(B), np.full(B, -np.inf)
        for j in range(J_MAX):
            e, u = margin({k: x[act] for k, x in v.items()}, j)
            price = np.where((e + u <= L) & (cost > past[act][:, None] + 1e-9), cost, np.inf)
            g, has = price.argmin(1), np.isfinite(price.min(1))
            act, g = act[has], g[has]                                 # no setting left: the repetition ends without an action
            if not act.size:
                break
            tries[b + act] += 1
            new = T.values(rng.poisson(N[j] / T.n, (act.size, T.size)).astype(float), N[j], bound=True)    # new sample
            c = near[g]
            U = T.upper(new, N[j], levels(j))[0][np.arange(act.size), c] - pop["est"][0, c]
            yes = true[g] + U * np.sqrt(true[g] / pop["est"][0, c]) <= L
            back[b + act[yes]] = g[yes]
            fails[j] += int((~yes).sum())
            past[act] = cost[g]
            act = act[~yes]
            if not act.size:
                break
    r = back >= 0
    extra = cost[back[r]] - c_of(x0)
    out.update(returned=r.mean(), over=(true[back[r]] > L).sum() / n_rep, observed=extra.mean() if r.any() else np.nan, tries=tries.mean(),
               se=extra.std() / np.sqrt(max(r.sum(), 1)), m=(1.0 - 0.01 * back[r]).mean() if r.any() else np.nan, fails=fails.tolist())
    return out


# ------------------------------------------------------------------ stage resample, added after the results had been read
def resampled(path, b, h, seed):
    """Stored runs of one hour with Poisson(1) numbers of copies of every sampled input, the same at every setting."""
    a = gd.load(path)
    ids = np.unique(np.concatenate([x["id"] for x in a["runs"]]))
    count, runs = np.random.default_rng([seed, 9, b, h, 1]).poisson(1.0, ids.size), []
    for x in a["runs"]:
        k = count[np.searchsorted(ids, x["id"])]
        j = np.repeat(np.arange(k.size), k)
        runs.append({name: v[j] for name, v in x.items()})
        runs[-1]["id"] = runs[-1]["id"] + a["n"] * (np.arange(j.size) - np.repeat(np.cumsum(k) - k, k))      # every copy is an input of its own
    return dict(a, runs=runs)


def sensitivity(pool, res, hours, path, cost, load, seeds, say):
    """Outcome of the preset rule for resampled inputs, and the margin D read along the curves as a prediction."""
    along = lambda x: [dict(a, predicted=a["curve"]) for a in x if "curve" in a]
    words = ("holds", "partly", "does not hold")
    for i, case in enumerate(CASES[:3]):
        say("-" * 100)
        say(f"Case {i + 1}, {name_of(case)}; stage resample (added after the results had been read)")
        x = [a for a in res[i] if "predicted" in a]
        q, total, inside, word = verdict(along(x))
        say(f"  observed extra cost relative to the cost of the margin D along the curves {q.min():.2f} to {q.max():.2f}, median {np.median(q):.2f}; within [1/{FACTOR}, {FACTOR}] at {inside} of {len(q)} "
            f"hours; for the sum over the hours {total:.2f}; by the preset rule it {'would hold' if word == 'holds' else 'would hold partly' if word == 'partly' else 'would not hold'}")
        say("    by hour " + ", ".join(f"{a['h']} h {v:.2f}" for a, v in zip(along(x), q)))
        for k, w in enumerate(WINDOWS):
            q, total, inside, word = verdict([dict(a, predicted=a["slopes"][k] * a["D"]) for a in x])
            say(f"  formula with the slope over m0 - {0.01 * w:.3f} to m0 + {0.01 * w:.3f}: ratio {q.min():.2f} to {q.max():.2f}, within the factor at {inside} of {len(q)} hours, for the sum {total:.2f}, {word}")
        tasks = [(h, (path(h), b, h, seeds["risk"]), cost[h], CAP * load[h], case, EPS, N_REP_RESAMPLE, seeds["risk"]) for b in range(N_RESAMPLE) for h in hours]
        R = pool.map(study, tasks, chunksize=4)
        sets = [[a for a in R[b * len(hours):(b + 1) * len(hours)] if "predicted" in a] for b in range(N_RESAMPLE)]
        for name, f in (("formula lambda D", lambda y: y), ("margin D along the curves", along)):
            V = [verdict(f(y)) for y in sets]
            t, n = np.array([v[1] for v in V]), np.array([v[2] / len(v[0]) for v in V])
            say(f"  {N_RESAMPLE} resamples of the stored inputs, {name}: ratio for the sum {np.median(t):.2f} (2.5% to 97.5%: {np.percentile(t, 2.5):.2f} to {np.percentile(t, 97.5):.2f}), above {FACTOR} in "
                f"{100 * (t > FACTOR).mean():.0f}%; share of hours within the factor {np.median(n):.2f} ({np.percentile(n, 2.5):.2f} to {np.percentile(n, 97.5):.2f}); outcome "
                + ", ".join(f"{w} {100 * np.mean([v[3] == w for v in V]):.1f}%" for w in words))
        by = {h: [a["observed"] / a["predicted"] for y in sets for a in y if a["h"] == h] for h in hours}
        say("    ratio by hour for the formula, median (2.5% to 97.5%), and the share of the resamples in which the hour belongs to the case "
            + ", ".join(f"{h} h {np.median(v):.2f} ({np.percentile(v, 2.5):.2f} to {np.percentile(v, 97.5):.2f}) {100 * len(v) / N_RESAMPLE:.0f}%" for h, v in by.items() if v))


# ------------------------------------------------------------------ results
def name_of(case):
    kind, width, share = case
    return (f"limit {EPS:g} on Pr(ENS > {ELL:.0f} MWh)" if kind == "risk" else f"limit on the CVaR at {share} of its value without action") + f", half-width {100 * width:.0f}%"


def verdict(x):
    """Outcome of the preset rule from the hours x of one case."""
    q = np.array([a["observed"] / a["predicted"] for a in x])
    total = sum(a["observed"] for a in x) / sum(a["predicted"] for a in x)
    inside = np.abs(np.log(np.maximum(q, 1e-9))) <= np.log(FACTOR)
    whole = abs(np.log(max(total, 1e-9))) <= np.log(FACTOR)
    return q, total, int(inside.sum()), "holds" if whole and inside.mean() >= 0.8 else "partly" if whole else "does not hold"


def report(res, say, table):
    rows = []
    for i, case in enumerate(CASES):
        say("-" * 100)
        say(f"Case {i + 1}{' (main case)' if i == 0 else ''}, {name_of(case)}")
        x = [a for a in res[i] if "predicted" in a]
        left = [a for a in res[i] if "predicted" not in a]
        say("  hours left out (value at m = 1.00 and at m = 0.64) " + (", ".join(f"{a['h']} h {a['first']:.3g} {a['last']:.3g} (limit {a['limit']:.3g})" for a in left) or "none"))
        if not x:
            continue
        unit = 1.0 if case[0] == "cvar" else EPS
        for a in x:
            g = lambda k: f"{a[k] / a['predicted']:.2f}" if k in a else "none"
            say(f"  {a['h']:2d} h  limit {a['limit']:.4g}, values at m = 1.00 and 0.64 {a['first']:.3g}, {a['last']:.3g}; m0 {a['m0']:.3f}; inputs of a sample {a['N'][0]:.3g}; W, s, excess, D in "
                f"multiples of the limit {a['W'] / a['limit']:.3f}, {a['s'] / a['limit']:.3f}, {a['excess'] / a['limit']:.3f}, {a['D'] / a['limit']:.3f}; lambda {a['lam'] * unit:.1f} $/h for "
                f"{'1 MWh' if case[0] == 'cvar' else 'a change of the risk by the limit'}")
            say(f"        extra cost $/h predicted {a['predicted']:.1f}, observed {a['observed']:.1f} (standard error {a['se']:.2f}), ratio {a['observed'] / a['predicted']:.2f}; without sampling noise, relative "
                f"to the prediction, with the margin D {g('curve')}, with the margin of each setting {g('margins')}, on the grid {g('grid')}; observed {100 * a['observed'] / a['base']:.3f}% of the dispatch "
                f"cost, {a['observed'] / a['action']:.2f} of the cost of the action ({100 * a['action'] / a['base']:.3f}%); mean m returned {a['m']:.3f}; action returned in {100 * a['returned']:.1f}%, "
                f"above the limit in {100 * a['over']:.2f}%; attempts {a['tries']:.2f}, rejected by attempt {a['fails']}")
            rows.append([i + 1, a["h"], a["limit"], a["first"], a["last"], a["m0"], a["N"][0], a["W"] / a["limit"], a["s"] / a["limit"], a["excess"] / a["limit"], a["lam"] * a["limit"],
                         a["predicted"], a["observed"], a["observed"] / a["predicted"], *(a.get(k, np.nan) / a["predicted"] for k in ("curve", "margins", "grid")),
                         100 * a["observed"] / a["base"], 100 * a["action"] / a["base"], a["m"], 100 * a["returned"], 100 * a["over"]])
        q, total, inside, word = verdict(x)
        s = lambda k: sum(a[k] for a in x)
        say(f"  ratio of the observed to the predicted extra cost {q.min():.2f} to {q.max():.2f}, median {np.median(q):.2f}; within [1/{FACTOR}, {FACTOR}] at {inside} of {len(x)} hours; for the sum over the "
            f"hours {total:.2f} ({s('observed'):.1f} and {s('predicted'):.1f} $/h)")
        for k, t in (("curve", "margin D, no sampling noise"), ("margins", "margin of each setting, no sampling noise"), ("grid", "the same on the grid of 0.01")):
            y = [a for a in x if k in a]
            say(f"    sum relative to the prediction, {t}, {sum(a[k] for a in y) / sum(a['predicted'] for a in y):.2f} ({len(y)} hours)")
        say(f"  sum of the observed extra cost {100 * s('observed') / s('base'):.3f}% of the dispatch cost of these hours and {s('observed') / s('action'):.2f} of the cost of the actions at the limit "
            f"({100 * s('action') / s('base'):.3f}%); action returned in {100 * min(a['returned'] for a in x):.1f}% to {100 * max(a['returned'] for a in x):.1f}% of the repetitions, above the limit in at most "
            f"{100 * max(a['over'] for a in x):.2f}% (mean {100 * np.mean([a['over'] for a in x]):.3f}%)")
        say(f"  by the preset rule the formula {word}" + (" in the main case" if i == 0 else " in this further case"))
    if table:
        gd.write_table(folders.table("ac_model_studies", "day_ac_guarantee_cost.dat"), ["case", "h", "limit", "value_first", "value_last", "m0", "inputs", "W_rel", "s_rel", "excess_rel", "lambda_limit",
                       "predicted", "observed", "ratio", "ratio_curve", "ratio_margins", "ratio_grid", "observed_pct", "action_pct", "m_mean", "returned_pct", "over_pct"], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--until", default=None, help="clock time at which the runs of the second group of hours must be complete")
    ap.add_argument("--stage", default="all", choices=["all", "resample"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        globals().update(QUICK)
    hours = GROUPS[0] + GROUPS[1]
    end = time.mktime(time.strptime(time.strftime("%Y-%m-%d ") + args.until, "%Y-%m-%d %H:%M")) if args.until else None
    T0, ctx, say = time.time(), get_context("spawn"), lambda t: print(t, flush=True)
    seeds = {k: v + 1000 * args.quick for k, v in SEEDS.items()}
    build = os.path.join(HERE, "build", "day_ac_guarantee_cost" + ("_quick" if args.quick else ""))
    os.makedirs(build, exist_ok=True)
    path = lambda k: os.path.join(build, f"runs_{k:02d}.pkl" if isinstance(k, int) else k + ".pkl")
    say("=" * 100)
    say(f"Extra cost of a verified limit, day {DAY}" + (" (QUICK TEST, other seeds)" if args.quick else "") + f"; {len(hours)} hours, {N_INPUT} inputs at each of {NODE.size} settings and hour"
        + time.strftime("; started %Y-%m-%d %H:%M"))
    model = R.load_model(R.MODEL)
    if not os.path.exists(path("schedules")):
        with ctx.Pool(args.procs, start, (DAY, {}, None)) as pool:
            gd.store(path("schedules"), {(h, k): v for h, k, v in pool.imap_unordered(A.schedule_task, [(h, i) for h in hours for i in range(len(FAMILY))], chunksize=4)})
    sch = gd.load(path("schedules"))
    cost = {h: np.array([sch[h, i]["cost"] for i in range(len(FAMILY))]) for h in hours}
    say(f"schedules of {len(sch)} settings, {time.time() - T0:.0f} s")
    for h in sorted(hours):
        say(f"  {h:2d} h  energy cost at m = 1.00 {cost[h][0]:.0f} $/h; added cost in % at the settings with runs " + " ".join(f"{100 * (cost[h][i] / cost[h][0] - 1):.3f}" for i in NODE)
            + f"; largest fall of the cost at a step of 0.01 {max(0.0, -np.diff(cost[h]).min()):.2f} $/h; largest excess over a post-outage limit {max(sch[h, i]['over'] for i in range(len(FAMILY))):.1f} MW")
    models = (DAY, {(h, i): sch[h, i] for h in hours for i in NODE}, model)
    done = []
    for g, group in enumerate(GROUPS):
        todo = [h for h in group if not os.path.exists(path(h))]
        try:
            with ctx.Pool(args.procs, start, models) as pool:
                if todo:
                    make_runs(pool, todo, N_INPUT, N_PART, seeds, path, end if g else None, say)
            done += group
        except TimeoutError:
            say(f"  the runs of the second group of hours were not complete at {args.until}, so the study has the hours {sorted(done)}")
    done = sorted(done)
    with ctx.Pool(args.procs, start, models) as pool:
        W = pool.map(load_task, [(h, sch[h, 0]) for h in done])
        tasks = [(h, path(h), cost[h], CAP * load, case, EPS, N_REP[case[0]], seeds[case[0]]) for case in CASES for h, load in zip(done, W)]
        res = pool.map(study, tasks, chunksize=1)
        if args.stage == "resample":
            sensitivity(pool, [res[i * len(done):(i + 1) * len(done)] for i in range(len(CASES))], done, path, cost, dict(zip(done, W)), seeds, say)
            say(time.strftime("ended %H:%M, ") + f"elapsed {time.time() - T0:.0f} s")
            return
    say("-" * 100)
    say("Runs: levels of the score, share of inputs above them, AC runs, and the two tail quantities at the settings with runs (m = 1.00, 0.96, ..., 0.64)")
    fast = ac = 0.0; runs = 0
    for i, h in enumerate(done):
        a = gd.load(path(h)); fast += a["sec"][0]; ac += a["sec"][1]; runs += sum(len(x["r"]) for x in a["runs"])
        say(f"  {h:2d} h  levels {min(v[0] for v in a['level']):.1e} to {max(v[0] for v in a['level']):.1e}, share above {100 * min(v[1] for v in a['level']):.2f}% to {100 * max(v[1] for v in a['level']):.2f}%; AC runs "
            + " ".join(str(len(x["r"])) for x in a["runs"]))
        say(f"        failures sampled " + " ".join(str(int((np.maximum(x["u"], x["l"]) > ELL).sum())) for x in a["runs"]))
        say(f"        Pr(ENS > {ELL:.0f} MWh) " + " ".join(f"{v:.2e}" for v in res[i]["raw"]))
        say(f"        CVaR in MWh " + " ".join(f"{v:.0f}" for v in res[len(done) * 3 + i]["raw"]))
    n = N_INPUT * NODE.size * len(done)
    say(f"  {runs} AC runs for {n:.3g} inputs; core-hours {fast / 3600:.2f} for the fast runs ({1e6 * fast / n:.0f} microseconds each) and {ac / 3600:.2f} for the AC runs ({1e3 * ac / runs:.1f} ms each)")
    report([res[i * len(done):(i + 1) * len(done)] for i in range(len(CASES))], say, not args.quick)
    say(time.strftime("ended %H:%M, ") + f"elapsed {time.time() - T0:.0f} s")


def load_task(a):
    return float(A.W.g.Pload[a[0]].sum())


if __name__ == "__main__":
    main()
