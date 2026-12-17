#!/usr/bin/env python3
"""Preventive cost of a rule that matches the dispatch to the net load observed before a contingency, compared with the best single dispatch at the
same limit on the cascade risk (IEEE 118-bus system, AC model, day 4).

Run:   python3 -I ac_model_studies/preventive_actions/net_load_rule.py [--procs 10] [--stage all|new|value|cost] [--until HH:MM] [--day 4|3]
It needs dl/case118.m, trained_score.npz, and the dispatches and runs of guarantee_cost_day4.py (build/day_ac_cost_day4/). The stage all makes no AC
run, stores its results in build/day_ac_state_rule/, writes tables/ac_model_studies/day_ac_state_rule.dat, and prints every number. The stage new makes new runs.
numpy and scipy only. --day 3 repeats the development on the runs of guarantee_cost.py and writes no table.

Question. The units in operation are preset a day ahead. Before any contingency, the operator observes the total net load of the hour (realized zonal
loads minus solar output). Does matching the dispatch to this observed state lower the preventive cost at the same limit on the cascade risk,
compared with the best single dispatch, if a simple rule without learning makes the choice?
Rule. It has two dispatches A and B of the family below, A with the lower cost, and a threshold kappa. B applies if the observed net load relative to
its forecast exceeds kappa, and A applies otherwise. Its expected cost is Pr(net load at or below kappa) c(A) + Pr(above kappa) c(B), and its risk is the
probability that an input fails under the dispatch that the rule gives it. The settings share the inputs, so both follow from the stored runs.

Family and runs (guarantee_cost_day4.py). Day 4, hours 0, 2, ..., 22, the AC model, the trip thresholds, and the larger loss of the two collapse rules as
in verified_actions.py. The reserve is 10%, and the post-outage limit m runs from 1.00 to 0.64, with energy costs at steps of 0.01 and AC runs at ten
settings, m = 1.00, 0.96, ..., 0.64. All settings of an hour have the same units in operation. 2,000,000 inputs an hour are shared by the ten settings. A
failure is a loss above 500 MWh. An input counts 1/r if it was sampled with probability r and failed, and 0 otherwise. The net load of every input follows
from its number and the seed of the inputs. The script stops if the families of the sampled inputs or the scores of a part of them are not the stored ones,
since a wrong order of the inputs would give a state without information.

Design
1. Division. The inputs of an hour are divided into two halves of 1,000,000. Their numbers follow the families of initial outages, so blocks of consecutive
   numbers would hold different families. The numbers are therefore put in a random order first, and each half is a block of this order.
2. Choice on half 1. The limit is L = 1e-4 on Pr(ENS > 500 MWh). A choice must meet estimate + 2 standard errors + 0.2 L <= L.
   Best single dispatch. The least-cost m on the grid of 0.01 that meets this condition on the fitted and interpolated curve of
   guarantee_cost.py (logarithms of the estimates, nearest values that do not rise with a tighter limit, linear in m).
   Best rule. The pair of settings with runs (A, B) and the threshold kappa with the least expected cost that meet the condition. kappa is a quantile of the
   observed net load in half 1, at 0.1, 0.2, ..., 0.9, 0.95, or 0.98. The risk is the part below kappa under A plus the part above it under B, and each part
   is fitted over the ten settings as the curve above. A single setting (A = B) is allowed.
   The single dispatch has the finer grid (steps of 0.01 against 0.04), so this comparison does not favor the rule.
3. Test on half 2. The risks of both choices are estimated, and the limit is tested at every hour with the betting test for weighted runs of
   verified_actions_random_accurate_runs.py at the level 0.025/24 (a stake of 960). The stake is read after every block of 50,000 inputs of the random order, its
   share b is at most 0.09, and the artificial block is that of the earlier script. No share of missed failures is declared, so the statement holds
   for the failures above the level of the score, as the estimates do. For the single dispatch, the test uses the nearest setting with runs that has at least
   its cost, and this risk is stated separately.
Main quantity. The preventive cost is the energy cost above that of the setting m = 1.00 with the same units. The ratio of this cost of the rule to that of the
best single dispatch is taken of the sums over the hours at which an action is needed (m = 1.00 does not meet the condition in half 1) and at which both
choices exist. The other hours are listed. The 95% interval comes from 1,000 resamples in which every input gets a Poisson(1) number of copies, apart
for the two halves, and both choices are made again.

Preset rule for the outcome (set before the study). "Lower cost" if the preventive cost of the rule, summed over the hours, is at least 10% below that
of the best single dispatch and the limit is verified for the rule at no fewer hours than for the single dispatch. "No clear difference" if the reduction is
between 0 and 10%. Otherwise "not lower".

Comparison at the same risk, set in advance as well. The development on day 3 showed that the main quantity alone can mislead. A rule is chosen among about 500
candidates with noisy estimates, so it tends to be one whose risk is underestimated. On day 3, a rule whose state was drawn at random, and which has no
information, also had a preventive cost 8.5% below that of the single dispatch, and its risk on the other half was 14% larger. Therefore the following
values are computed, too.
   Same risk. The cost of the rule is divided by the cost of the single dispatch that has, on the fitted curve of half 2, the risk of the rule on half 2. Half 2
   has no part in the choice, so the favorable errors of the choice do not enter. In the same way, the risk of the rule on half 2 is divided by the risk of
   the single dispatch with the same cost.
   Mean over divisions. A single division is noisy. The choice on one half and the comparison on the other one are repeated for 200 random divisions, and the
   sums of the costs are averaged before their ratio is taken. The interval comes from 200 resamples of the inputs with 10 divisions each, in which all copies
   of an input belong to the same half.
   Control. The same 200 divisions with a state that is drawn at random and has no information.
   The words of the preset rule are also given for the reduction at the same risk (mean over the divisions, with the same limits of 10% and 0). A lower
   preventive cost counts as an effect of the observed state only if this reduction is at least 10% as well.

Stage new, set in advance, run after the stage all if the computing time allows. The test on half 2 has little power. With 1,000,000 inputs and weights up to 10, the
stake reaches 960 only if the estimated risk lies below about 2e-5, and on day 3 this happened at no hour for either choice. The stage new therefore repeats
the test of both choices on new inputs, the same for both, with the levels and the routing rule of the stored runs (the single dispatch at its own m with
the level of the nearest setting named above). It has up to three rounds of 2,000,000 inputs an hour, which are read in a random order as above. A round that is
not complete at the clock time --until is not used, so the number of rounds does not depend on the results. The outcome of the preset rule uses half 2, as
given, and the outcome with the numbers of verified hours of the stage new is stated next to it.

Stage value, ADDED AFTER THE RESULTS HAD BEEN READ. It makes no run of a cascade model and changes no setting and no result of the other stages. At the same
risk, the cost of the rule was 11.9% below that of the single dispatch, more than the 10% set above, but the state without information reached 11.0%. The
comparison at the same risk therefore does not measure the effect of the state. One cause is that the plain estimate of a setting can lie below the fitted
curve of the single dispatch, which joins neighboring settings whose estimates do not fall (18 and 20 h). The stage therefore compares the risk of the rule on
half 2 with that of the same two dispatches applied for the same shares of the time at random times, which has the same cost. It also gives the values of
the rule relative to those of the state without information in the same resamples, and the comparison at the same risk with the plain estimates of the ten
settings next to the curve. The divisions are those above, and the other random numbers have the entropies (20261441, hour, 2).

Stage cost, ADDED AFTER THE RESULTS HAD BEEN READ, those of the stages new and value included. On the new inputs, the rule had a mean risk 8.2% (standard error
1.8%) above that of the single dispatch, whose cost is 14.2% higher. The stage asks whether the rule has a lower risk than a single dispatch of the same cost,
without the fitted curve. It repeats the new inputs of the stage new (the same seeds) for two further plans that cost as much as the rule at every hour, the
single dispatch (between two neighboring settings at steps of 0.01) and the two dispatches of the rule for the same shares of the time at random times. The risk
of the rule is divided by the risks of both, summed over the hours. No rule for an outcome is set.

For description only. The results by hour, the share of time with B, the share of the risk in the half and in the tenth of the time with the largest net
load, a rule with two state variables (B if the total net load exceeds its quantile 0.5, 0.7, or 0.9 or the net load of one of the six zones exceeds its quantile
0.5, 0.7, or 0.9, or by the zone alone, next to the rules above), and a rule that is chosen and applied with an observed net load that has a normal error with
a standard deviation of 1% of the forecast load.

Known before the script was stored. All results of the repository for days 1 to 3, those for day 4 of the schedule without action (its costs, units, and direct risks),
and the script guarantee_cost_day4.py. No cost, unit, or run of the family with preset units had been read. The code was written and tested on the runs
of day 3, in which the units in operation differ by setting. There the ratio of the costs was 0.96 in the main division and 0.89 in the mean over the divisions,
against 0.92 for the state without information. At the same risk the mean over the divisions was 0.98 [0.96, 1.04], against 1.00 without information, and
with two state variables it was 0.96 [0.93, 1.02]. A result without a clear difference is therefore expected.

Limits. One family of actions with one parameter, two dispatches and one threshold, one day, one system, and one level of the risk. The state is the net load of
the hour. The initiating outages, which the operator cannot observe before a contingency, are drawn independently of it. The dispatches are those for the
forecast, so the rule chooses between two of them and does not adapt one to the observed loads. The time and the ramps for a change from A to B are not
modeled. The cost is energy cost without start-up and no-load costs. No allowance is made for failures below the level of the score. The intervals describe the
sampling error of the stored runs for this day and not other days. The models are prototypes that have not been compared with real cascades, and half of
their inputs start with an outage, so every risk is one within this model.
Seeds: 20261441 (resampling) and 20261442 (tests), with the hour and a number of the part as further entropy (division, error of the observation, further
divisions, random state, new inputs, their order). The families of round b = 0, 1, 2 of the stage new are drawn with the seed 20261442 + 1,000 (b + 1).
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
import guarantee_cost as G                                 # also sets the profile of day 4 in every worker
import guarantee_cost_day4 as C4

HOURS, NODE = tuple(range(0, 24, 2)), G.NODE                          # hours, positions of the ten settings with runs in the grid of 0.01
SOURCE = {3: ("day_ac_guarantee_cost", G.N_PART, G.SEEDS["inputs"]), 4: ("day_ac_cost_day4", C4.N_PART, C4.SEEDS["inputs"])}    # stored runs, inputs of a task, seed
ELL, LIMIT, DELTA, N_SE, HALF = 500.0, 1e-4, 0.025, 2.0, 0.2          # threshold (MWh), limit L, joint level, standard errors and share of L in the margin
QUANTILES = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98])           # of the observed net load, for the threshold of a rule
Q_TOTAL, Q_ZONE = (0.5, 0.7, 0.9, 1.0), (0.5, 0.7, 0.9)               # rules with two state variables (at 1.0 the total net load is not used)
NOISE, LESS = 0.01, 0.10                                              # error of the observation as a share of the forecast load; reduction for "lower cost"
N_RESAMPLE, N_DIVISION, N_OUTER, N_INNER, ROWS = 1000, 200, 200, 10, 250      # resamples, divisions, resamples and divisions of each for a mean, rows at once
BLOCK, PRIOR, B_MAX = 50000, (500000, 0.55, 1.5), 0.09                # inputs of a block; artificial block (inputs, mean and second moment in multiples of L)
N_ROUND, ROUNDS, PART = 2000000, 3, 20000                             # stage new, inputs of an hour in one round, rounds; inputs of one task
SEEDS = dict(resample=20261441, test=20261442)
FINE = np.linspace(0, len(G.FAMILY) - 1, 10 * (len(G.FAMILY) - 1) + 1)                    # grid of 0.001 in m for the comparison at the same risk
W_FINE = np.maximum(0.0, 1.0 - np.abs(FINE[:, None] - NODE) / G.STEP)
COLUMNS = ("use", "act", "single", "rule", "risk_single", "risk_rule", "se_rule", "same_risk", "same_cost", "share", "g", "a", "b", "k")
COL = {name: i for i, name in enumerate(COLUMNS)}


# ------------------------------------------------------------------ state and stored runs
def net_load(h, E):
    """Net load by zone (MW) for the errors E of some inputs, with their loads and solar output (p.u.)."""
    w = A.W
    x = w.inputs(h, np.concatenate([np.zeros((len(E), 3)), E.astype(float)], 1))
    return (x[0] - x[2]) @ ((w.g.zone[:, None] == np.arange(w.g.zone.max() + 1)) * float(w.mva)), x


def forecast(h):
    """Forecast net load by zone and forecast load (MW)."""
    w = A.W
    Pl, _, Ps = w.forecast(h)
    return (Pl - Ps) @ ((w.g.zone[:, None] == np.arange(w.g.zone.max() + 1)) * float(w.mva)), float(Pl.sum() * w.mva)


def values(a):
    """Numbers of the inputs with a sampled failure at any setting, and their values 1/r at every setting (0 without a sampled failure)."""
    fail = [np.maximum(x["u"], x["l"]) > ELL for x in a["runs"]]
    ids = np.unique(np.concatenate([x["id"][y] for x, y in zip(a["runs"], fail)]))
    X = np.zeros((ids.size, NODE.size))
    for c, (x, y) in enumerate(zip(a["runs"], fail)):
        X[np.searchsorted(ids, x["id"][y]), c] = 1.0 / x["r"][y]
    return ids, X


def reproduced(h, a, parts, size, seed):
    """Stops the script if the inputs are not those of the stored runs. The families of all sampled inputs must be the stored ones, and the fast model
    must give the stored scores again for six sampled inputs of every setting. Returns the share of these scores that agree within 0.1%."""
    fam, same = np.concatenate([np.repeat(p[1], p[2]) for p in parts]), []
    for c, x in enumerate(a["runs"]):
        if not np.array_equal(fam[x["id"]], x["fam"]):
            raise SystemExit(f"{h} h, the families of the inputs differ from the stored ones")
        for i in np.linspace(0, len(x["id"]) - 1, 6).astype(int):
            j, k = divmod(int(x["id"][i]), size)
            e = G.errors(seed, h, j, int(parts[j][2].sum()))[k:k + 1].astype(float)
            p = R.predict(G.MODEL, R.W.fast[G.TODAY].run(h, R.W.sched[G.TODAY, h, NODE[c]], R.W.out[x["fam"][i]], e).astype(np.float32), ELL)[0]
            same.append(abs(p / x["p"][i] - 1.0) < 1e-3)
    if np.mean(same) < 0.9:
        raise SystemExit(f"{h} h, only {sum(same)} of {len(same)} scores agree with the stored ones")
    return float(np.mean(same))


# ------------------------------------------------------------------ choice on one sample, risk on another one
def moments(C, H, X, N):
    """Mean and second moment of the value of one input at every setting, first over all states (rows of C, settings, 2) and then over the states in
    which every rule applies B (rows, rules, settings, 2). C holds the numbers of copies of the inputs with a failure and H the states with B."""
    Y = np.concatenate([X, X ** 2], 1) / N
    f = lambda M: np.stack(np.split(M, 2, -1), -1)
    return f(C @ Y), np.stack([f(C[:, y] @ Y[y]) for y in H], 1)


def fit(y, N):
    """Fit of guarantee_cost.py, the nearest values in the logarithm that do not rise along the settings."""
    return np.exp(G.monotone(np.log(np.maximum(y, 1.0 / N)).reshape(-1, y.shape[-1]))).reshape(y.shape)


def error(m1, m2, N):
    return np.sqrt(np.maximum(m2 - m1 * m1, 1.0 / N) / N)


def choose(T, U, N, cost, share):
    """For every row the best single dispatch (position g in the grid of 0.01, -1 if none meets the condition), the best rule (settings a and b and
    number k of the threshold, with k = -1 for a single setting and a = -1 if none), and whether m = 1.00 fails the condition."""
    c, n = cost[NODE], NODE.size
    ok = lambda q, s: q + N_SE * s + HALF * LIMIT <= LIMIT
    q, s = fit(T[..., 0], N), error(T[..., 0], T[..., 1], N)
    price = np.where(ok(np.exp(np.log(q) @ G.WEIGHT.T), np.exp(np.log(s) @ G.WEIGHT.T)), cost, np.inf)
    g = np.where(np.isfinite(price.min(1)), price.argmin(1), -1)
    low = T[:, None] - U                                              # states with A
    pair = lambda x, y: x[..., :, None] + y[..., None, :]
    risk = pair(fit(low[..., 0], N), fit(U[..., 0], N))
    S = error(pair(low[..., 0], U[..., 0]), pair(low[..., 1], U[..., 1]), N)
    P = (1.0 - share)[:, None, None] * c[:, None] + share[:, None, None] * c
    P = np.where(ok(risk, S) & (c[:, None] < c), P, np.inf).reshape(len(T), -1)
    P = np.concatenate([np.where(ok(q, s), c, np.inf), P], 1)         # first the single settings, A = B
    j = P.argmin(1)
    k, a, b = np.unravel_index(np.maximum(j - n, 0), (len(share), n, n))
    a, b, k = np.where(j < n, j, a), np.where(j < n, j, b), np.where(j < n, -1, k)
    return g, np.where(np.isfinite(P.min(1)), a, -1), b, k, ~ok(q, s)[:, 0]


def compare(C1, C2, H, X, N, cost, share, share2=None):
    """Both choices on the sample C1 and their risks on the sample C2, with the values COLUMNS for every row. Costs are those above m = 1.00.
    same_risk is the cost of the single dispatch that has the risk of the rule on the curve of C2, and same_cost is the risk on this curve of the single
    dispatch that has the cost of the rule."""
    g, a, b, k, act = choose(*moments(C1, H, X, N), N, cost, share)
    T, U = moments(C2, H, X, N)
    i, l, c, steps = np.arange(len(g)), np.maximum(k, 0), cost[NODE], np.arange(cost.size)
    m = np.where((k < 0)[:, None], T[i, a], T[i, a] - U[i, l, a] + U[i, l, b])
    s = np.where(k < 0, 0.0, (share if share2 is None else share2)[l])
    paid, lq = (1.0 - s) * c[a] + s * c[b], np.log(fit(T[..., 0], N))
    curve, price = np.exp(lq @ W_FINE.T), np.interp(FINE, steps, cost)
    hit = curve <= np.maximum(m[:, 0], curve[:, -1])[:, None] * (1.0 + 1e-9)
    at = np.interp(paid, np.maximum.accumulate(cost) + 1e-9 * steps, steps)
    like = np.exp([np.interp(x, NODE, v) for x, v in zip(at, lq)])
    return np.stack([act & (g >= 0) & (a >= 0), act, cost[g] - cost[0], paid - cost[0], np.exp((lq * G.WEIGHT[g]).sum(1)), m[:, 0], error(m[:, 0], m[:, 1], N),
                     np.where(hit, price, np.inf).min(1) - cost[0], like, s, g, a, b, k], 1).astype(float)


def stake(x, place, n):
    """Logarithm of the stake at the end of every block of the test of n inputs, from the values x of the failures and their places in the random
    order. The share b of a block uses the earlier blocks and the artificial block only."""
    s, K, path = np.array([1.0, PRIOR[1] * LIMIT, PRIOR[2] * LIMIT]) * PRIOR[0], 0.0, []
    for j in range(n // BLOCK):
        v = x[(place // BLOCK == j) & (x > 0)]
        m = s[1] / s[0]
        b = float(np.clip((LIMIT - m) / (s[2] / s[0] - m * m + (LIMIT - m) ** 2), 0.0, B_MAX))
        K += (BLOCK - v.size) * np.log1p(b * LIMIT) + np.log1p(b * (LIMIT - v)).sum()
        s = s + (BLOCK, v.sum(), (v * v).sum())
        path.append(K)
    return np.array(path)


# ------------------------------------------------------------------ one hour
def hour_task(a):
    h, file, cost, size, seed = a
    t0, d = time.process_time(), gd.load(file)
    n, N = d["n"], d["n"] // 2
    ids, X = values(d)
    parts = G.parts_of(h, n, size, seed)
    agree = reproduced(h, d, parts, size, seed)
    Z = np.concatenate([net_load(h, G.errors(seed, h, j, int(p[2].sum())))[0].astype(np.float32) for j, p in enumerate(parts)])
    f, load = forecast(h)
    z, draw = Z.sum(1, dtype=float) / f.sum(), lambda *s: np.random.default_rng([SEEDS["test"], h, *s])
    place = draw().permutation(n)                                     # random order of the inputs; the first half of the places is half 1
    one = place < N
    C1, C2 = one[ids][None].astype(float), (~one[ids])[None].astype(float)
    D = draw(2).random((N_DIVISION, ids.size)) < 0.5                  # further divisions, for the inputs with a failure

    def classes(v):
        """Thresholds of the observed net load v from half 1, states with B of the inputs with a failure, and shares of the time with B in both halves."""
        kap = np.quantile(v[one], QUANTILES)
        return kap, v[ids] > kap[:, None], *((v[y][:, None] > kap).mean(0) for y in (one, ~one))

    kap, H, s1, s2 = classes(z)
    out = dict(h=h, n=n, agree=agree, load=load, net=f.sum(), sd=z.std(), cost=cost[0], failures=ids.size, kap=kap, main=compare(C1, C2, H, X, N, cost, s1, s2))
    out["division"] = np.concatenate([compare(D[i:i + ROWS] * 1.0, ~D[i:i + ROWS] * 1.0, H, X, N, cost, s1, s2) for i in range(0, N_DIVISION, ROWS)])
    # resampled inputs, both halves apart, and with several divisions for the interval of the mean over the divisions
    rng, res = np.random.default_rng([SEEDS["resample"], h]), []
    for i in range(0, N_RESAMPLE, ROWS):
        W = rng.poisson(1.0, (min(ROWS, N_RESAMPLE - i), ids.size)).astype(float)
        res.append(compare(W * C1, W * C2, H, X, N, cost, s1, s2))
    out["resample"], res = np.concatenate(res), []
    for i in range(N_OUTER):
        w, y = rng.poisson(1.0, ids.size), rng.random((N_INNER, ids.size)) < 0.5      # all copies of an input belong to the same half
        res.append(compare(w * y * 1.0, w * ~y * 1.0, H, X, N, cost, s1, s2))
    out["outer"] = np.stack(res)
    # state without information, drawn again for every division
    rng = draw(3)
    out["control"] = np.concatenate([compare(D[i:i + 1] * 1.0, ~D[i:i + 1] * 1.0, rng.random(ids.size) > QUANTILES[:, None], X, N, cost, 1.0 - QUANTILES) for i in range(N_DIVISION)])
    # observation with an error
    _, Hn, n1, n2 = classes(z + NOISE * load / f.sum() * draw(1).standard_normal(n))
    out["noise"], out["noise_division"] = compare(C1, C2, Hn, X, N, cost, n1, n2), compare(D * 1.0, ~D * 1.0, Hn, X, N, cost, n1, n2)
    # two state variables, the total net load and the one of a zone; the rules with the total alone are among the candidates
    H2, t1, t2 = list(H), list(s1), list(s2)
    for j in range(f.size):
        y = Z[:, j] / f[j]
        for qz in Q_ZONE:
            for qt in Q_TOTAL:
                x = y > np.quantile(y[one], qz)
                if qt < 1.0:
                    x |= z > np.quantile(z[one], qt)
                H2.append(x[ids]); t1.append(x[one].mean()); t2.append(x[~one].mean())
    H2, t1, t2 = np.array(H2), np.array(t1), np.array(t2)
    out["two"], out["two_division"], res = compare(C1, C2, H2, X, N, cost, t1, t2), compare(D * 1.0, ~D * 1.0, H2, X, N, cost, t1, t2), []
    rng = np.random.default_rng([SEEDS["resample"], h, 1])
    for i in range(N_OUTER):
        w, y = rng.poisson(1.0, ids.size), rng.random((N_INNER, ids.size)) < 0.5
        res.append(compare(w * y * 1.0, w * ~y * 1.0, H2, X, N, cost, t1, t2))
    out["two_outer"] = np.stack(res)
    # test of both choices of the main division on half 2, read in the random order of the inputs
    g, a, b, k = out["main"][0, -4:].astype(int)
    near = min((c for c in range(NODE.size) if cost[NODE[c]] >= cost[g] - 1e-9), key=lambda c: cost[NODE[c]])
    two, out["near"], out["test"] = ~one[ids], near, {}
    for name, x in (("single", X[:, near]), ("rule", np.where(H[k] if k >= 0 else False, X[:, b], X[:, a]))):
        x, m = x[two], x[two].sum() / N
        out["test"][name] = dict(risk=m, se=error(m, (x * x).sum() / N, N), failures=int((x > 0).sum()), path=stake(x, place[ids][two] - N, N))
    # parts of the risk of the single dispatch in the states with the largest net load, from all inputs
    out["top"] = {c: [X[:, c].sum()] + [X[H[list(QUANTILES).index(q)], c].sum() for q in (0.5, 0.9)] for c in (0, near)}
    out["level"], out["sec"] = [v[0] for v in d["level"]], time.process_time() - t0
    return out


# ------------------------------------------------------------------ stage new, test of both choices on new inputs
def new_task(a):
    """One part of a round of new inputs of one hour under the dispatches of both choices. Returns for each choice the numbers of the inputs with a
    sampled failure, their values 1/r, and the number of AC runs."""
    h, b, j, (first, fam, num), plans = a
    t0, w, rng, at = time.process_time(), A.W, np.random.default_rng([SEEDS["test"], h, 4, b, 1 + j]), np.concatenate([[0], np.cumsum(num)])
    E, v, of = rng.standard_normal((at[-1], w.g.udim - 3)).astype(np.float32), rng.random(at[-1]), np.repeat(fam, num)
    Z, (Pl, Ql, Ps) = net_load(h, E)
    z, out = Z.sum(1) / forecast(h)[0].sum(), {}
    for name, (i, k, kap, e_i, e_k) in plans.items():
        high, x = z > kap, np.empty((at[-1], len(R.FEATURES)), np.float32)
        if name in ("same", "random"):                                # stage cost, where kap is the share of the time with the second dispatch
            high = np.random.default_rng([SEEDS["test"], h, 6, b, 1 + j]).random(at[-1]) < kap
        for f, lo, hi in zip(fam, at[:-1], at[1:]):
            for q, y in ((i, ~high[lo:hi]), (k, high[lo:hi])):
                s = lo + np.flatnonzero(y)
                if s.size:
                    x[s] = R.W.fast[G.TODAY].run(h, R.W.sched[G.TODAY, h, q], R.W.out[f], E[s].astype(float))
        p = R.predict(G.MODEL, x, ELL).astype(float)
        r = np.where(high, V.rule(p, (V.C_RATE, e_k), V.R_LOW), V.rule(p, (V.C_RATE, e_i), V.R_LOW))
        sel = np.flatnonzero(v < r)
        y = np.array([not max(w.cascade(w.state(h, k if high[s] else i), Pl[s], Ql[s], Ps[s], np.flatnonzero(R.W.out[of[s]]))[:2]) <= ELL for s in sel], bool)
        out[name] = (first + sel[y], 1.0 / r[sel][y], sel.size)
    return h, out, time.process_time() - t0


def stage_new(pool, res, path, end, say, plans=None):
    """Rounds of new inputs for both choices at every hour, or for other plans. A round that is not complete at the clock time end is not used."""
    data, t0, given, plans = gd.load(path) if os.path.exists(path) else [], time.time(), plans, plans or {}
    for h, o in ({} if given else res).items():
        g, a, b, k = o["main"][0, -4:].astype(int)
        e = lambda c: o["level"][c]
        plans[h] = dict(single=(g, g, np.inf, e(o["near"]), e(o["near"])), rule=(int(NODE[a]), int(NODE[b]), o["kap"][k] if k >= 0 else np.inf, e(a), e(b)))
    for b in range(len(data), ROUNDS):
        jobs = [pool.apply_async(new_task, ((h, b, j, part, plans[h]),)) for h in plans for j, part in enumerate(G.parts_of(h, N_ROUND, PART, SEEDS["test"] + 1000 * (b + 1)))]
        new = {h: dict({name: [] for name in plans[h]}, sec=0.0) for h in plans}
        try:
            for job in jobs:
                h, out, sec = job.get(None if end is None else max(end - time.time(), 0.01))
                new[h]["sec"] += sec
                for name, x in out.items():
                    new[h][name].append(x)
        except TimeoutError:
            say(f"  round {b + 1} was not complete at the set time and is not used")
            break
        data.append({h: dict({name: (np.concatenate([u[0] for u in p[name]]), np.concatenate([u[1] for u in p[name]]), sum(u[2] for u in p[name])) for name in plans[h]}, sec=p["sec"]) for h, p in new.items()})
        gd.store(path, data)
        say(f"  round {b + 1} of {N_ROUND} inputs at each of {len(plans)} hours, {time.time() - t0:.0f} s")
    return data


# ------------------------------------------------------------------ stage value, added after the results had been read
def value_task(a):
    """Effect of the observed state alone at one hour. For the rows of every case, the columns are those of compare() and then the risk of the same two dispatches with
    the same shares of the time at random times, and the least cost of a single dispatch with the risk of the rule if the plain estimates of the settings
    with runs count as well as the fitted curve."""
    h, file, cost, size, seed = a
    d = gd.load(file)
    n, N, c, (ids, X) = d["n"], d["n"] // 2, cost[NODE], values(d)
    z = np.concatenate([net_load(h, G.errors(seed, h, j, int(p[2].sum())))[0].sum(1) for j, p in enumerate(G.parts_of(h, n, size, seed))]) / forecast(h)[0].sum()
    draw = lambda *s: np.random.default_rng([SEEDS["test"], h, *s])
    one = draw().permutation(n) < N                                   # the main division, its thresholds, and the further divisions, as in the stage all
    kap = np.quantile(z[one], QUANTILES)
    H, share, Y = z[ids] > kap[:, None], (z[one][:, None] > kap).mean(0), draw(2).random((N_DIVISION, ids.size)) < 0.5

    def case(C1, C2, H, share):
        x = compare(C1, C2, H, X, N, cost, share)
        T = moments(C2, H, X, N)[0][..., 0]
        i, a, b, s = np.arange(len(x)), x[:, COL["a"]].astype(int), x[:, COL["b"]].astype(int), x[:, COL["share"]]
        least = np.where(T <= x[:, [COL["risk_rule"]]] * (1.0 + 1e-9), c - c[0], np.inf).min(1)
        return np.concatenate([x, np.stack([(1.0 - s) * T[i, a] + s * T[i, b], np.minimum(least, x[:, COL["same_risk"]])], 1)], 1)

    rng, res = np.random.default_rng([SEEDS["resample"], h, 2]), dict(division=[], control=[], outer=[], outer_control=[])
    for i in range(N_DIVISION):
        res["control"].append(case(Y[i:i + 1] * 1.0, ~Y[i:i + 1] * 1.0, rng.random(ids.size) > QUANTILES[:, None], 1.0 - QUANTILES))
    res["division"].append(case(Y * 1.0, ~Y * 1.0, H, share))
    for i in range(N_OUTER):
        w, y = rng.poisson(1.0, ids.size), rng.random((N_INNER, ids.size)) < 0.5
        res["outer"].append(case(w * y * 1.0, w * ~y * 1.0, H, share))
        for j in range(N_INNER):
            res["outer_control"].append(case(w * y[j:j + 1] * 1.0, w * ~y[j:j + 1] * 1.0, rng.random(ids.size) > QUANTILES[:, None], 1.0 - QUANTILES))
    return h, {k: np.concatenate(v) for k, v in res.items()}


def report_value(res, say):
    H = sorted(res)
    S = {k: np.stack([res[h][k] for h in H]) for k in res[H[0]]}
    cols = dict(single=COL["single"], rule=COL["rule"], same=COL["same_risk"], risk=COL["risk_rule"], random=len(COLUMNS), least=len(COLUMNS) + 1)
    Q = {k: {name: (v[..., 0] * v[..., j]).sum(0) for name, j in cols.items()} for k, v in S.items()}
    for k in ("outer", "outer_control"):
        Q[k] = {name: v.reshape(N_OUTER, N_INNER).sum(1) for name, v in Q[k].items()}
    r = lambda k, a, b: Q[k][a].mean() / Q[k][b].mean()
    o = lambda k, a, b: Q[k][a] / Q[k][b]
    say("-" * 100)
    say("Stage value (added after the results had been read). Effect of the observed state alone, mean over the divisions with the interval of the resamples")
    for k, w, name in (("division", "outer", "the rule"), ("control", "outer_control", "a state without information")):
        say(f"  {name}, risk relative to the same two dispatches with the same shares of the time at random times (the same cost) {r(k, 'risk', 'random'):.3f} {span(o(w, 'risk', 'random'))}; ratio of the costs "
            f"{r(k, 'rule', 'single'):.3f} {span(o(w, 'rule', 'single'))}, at the same risk {r(k, 'rule', 'same'):.3f} {span(o(w, 'rule', 'same'))}, and with the plain estimates of the settings as well "
            f"{r(k, 'rule', 'least'):.3f} {span(o(w, 'rule', 'least'))}")
    for a, b, name in (("rule", "single", "ratio of the costs"), ("rule", "same", "ratio at the same risk"), ("rule", "least", "ratio at the same risk with the plain estimates as well")):
        say(f"  the rule relative to the state without information, {name}, {r('division', a, b) / r('control', a, b):.3f} {span(o('outer', a, b) / o('outer_control', a, b))}")
    q = [(S["division"][i, :, 0] * S["division"][i, :, cols["risk"]]).sum() / (S["division"][i, :, 0] * S["division"][i, :, cols["random"]]).sum() for i in range(len(H))]
    say("  risk of the rule relative to random times by hour " + ", ".join(f"{h} h {v:.2f}" for h, v in zip(H, q)))


# ------------------------------------------------------------------ stage cost, added after the results had been read
def same_cost(res, cost):
    """Two further plans with the cost of the rule. The first one is the single dispatch, between two neighboring settings at steps of 0.01, and the second one has the two
    dispatches of the rule for the same shares of the time, but at random times."""
    plans = {}
    for h, o in res.items():
        c, x = cost[h], o["main"][0]
        pay, (a, b) = c[0] + x[COL["rule"]], x[[COL["a"], COL["b"]]].astype(int)
        i = min(max(int(np.searchsorted(c, pay, side="right")) - 1, 0), len(c) - 2)
        e = o["level"][int(np.argmax(c[NODE] >= pay - 1e-6))]
        plans[h] = dict(same=(i, i + 1, float((pay - c[i]) / (c[i + 1] - c[i])), e, e), random=(int(NODE[a]), int(NODE[b]), float(x[COL["share"]]), o["level"][a], o["level"][b]))
    return plans


def report_cost(data, more, res, cost, plans, say):
    data, n, names = data[:len(more)], N_ROUND * len(more), ("single", "rule", "same", "random")
    say("-" * 100)
    say(f"Stage cost (added after the results had been read). Risks on the {n} new inputs an hour of the stage new, the same for all. Same cost: the single dispatch with the cost of the rule. "
        "Random times: the two dispatches of the rule for the same shares of the time")
    total, cov = np.zeros(4), np.zeros((4, 4))
    for h in sorted(plans):
        got = [(np.concatenate([d[h][name][0] + b * N_ROUND for b, d in enumerate(s)]), np.concatenate([d[h][name][1] for d in s])) for s, name in zip((data, data, more, more), names)]
        ids = np.unique(np.concatenate([i for i, _ in got]))
        X = np.zeros((ids.size, 4))
        for j, (i, v) in enumerate(got):
            X[np.searchsorted(ids, i), j] = v
        m = X.sum(0) / n
        total, cov = total + m, cov + (X.T @ X / n - np.outer(m, m)) / n
        i, k, s = plans[h]["same"][:3]
        say(f"  {h:2d} h  " + ", ".join(f"{name} {q:.2e}" for name, q in zip(("single dispatch", "rule", "same cost", "random times"), m)) + f"; same cost at m = {m_of(i)} and, for a share of {s:.2f} of the time, {m_of(k)}")
    for j, name in ((0, "the best single dispatch"), (2, "the single dispatch of the same cost"), (3, "the same two dispatches at random times")):
        q = total[1] / total[j]
        g = np.zeros(4)
        g[1], g[j] = 1 / total[j], -q / total[j]
        say(f"  risk of the rule relative to {name} {q:.3f} (standard error {np.sqrt(g @ cov @ g):.3f}), mean risks {total[1] / len(plans):.3e} and {total[j] / len(plans):.3e}")
    S = np.array([[o["main"][0][COL["single"]], o["main"][0][COL["rule"]]] for o in res.values()]).sum(0)
    f = (total[2] - total[1]) / (total[2] - total[0])
    say(f"  cost of a single dispatch with the summed risk of the rule, linear between the two single dispatches above, {S[1] + f * (S[0] - S[1]):.0f} $/h, ratio of the cost of the rule to it {S[1] / (S[1] + f * (S[0] - S[1])):.3f}; "
        f"AC runs {sum(d[h][name][2] for d in more for h in d for name in ('same', 'random'))}; core-hours {sum(d[h]['sec'] for d in more for h in d) / 3600:.2f}")


# ------------------------------------------------------------------ results
def m_of(i, step=1):
    return f"{1.0 - 0.01 * step * int(i):.2f}"


def sums(S):
    """Sums over the hours in which an action is needed and both choices exist, for an array (hours, rows, columns)."""
    u = S[..., COL["use"]]
    return {k: (u * S[..., COL[k]]).sum(0) for k in ("single", "rule", "same_risk", "risk_single", "risk_rule", "same_cost", "share")} | {"hours": u.sum(0)}


def word(x):
    return "lower cost" if x >= LESS else "no clear difference" if x >= 0 else "not lower"


def span(x):
    return f"[{np.percentile(x, 2.5):.3f}, {np.percentile(x, 97.5):.3f}]"


def report(res, day, table, say):
    H, need = sorted(res), np.log(24 / DELTA)
    say("-" * 100)
    say("Results by hour. Costs are energy costs above m = 1.00 with the same units, in $/h. Risks are estimates of Pr(ENS > 500 MWh) on half 2")
    rows = []
    for h in H:
        o = res[h]; v = dict(zip(COLUMNS, o["main"][0])); g, a, b, k = (int(v[x]) for x in "gabk")
        t, A_, B_ = o["test"], m_of(a, G.STEP), m_of(b, G.STEP)
        say(f"  {h:2d} h  forecast net load {o['net']:.0f} MW, standard deviation {100 * o['sd']:.2f}%; cost at m = 1.00 {o['cost']:.0f}; inputs with a sampled failure at any setting {o['failures']}"
            + ("" if v["act"] else "; NO ACTION NEEDED") + ("" if v["act"] == v["use"] else "; NO CHOICE MEETS THE CONDITION"))
        if v["use"]:
            q = QUANTILES[k] if k >= 0 else np.nan
            say(f"        single dispatch m = {m_of(g)}, cost {v['single']:.1f} ({100 * v['single'] / o['cost']:.3f}%), risk {v['risk_single']:.2e}; nearest setting with runs m = {m_of(o['near'], G.STEP)}, risk "
                f"{t['single']['risk']:.2e} (standard error {t['single']['se']:.1e}, {t['single']['failures']} failures), stake {np.exp(t['single']['path'].max()):.3g}")
            say(f"        rule A = {A_}" + (f", B = {B_} above the {100 * q:.0f}% quantile of the net load ({o['kap'][k]:.4f} of the forecast), share of time with B {v['share']:.3f}" if k >= 0 else " at all times")
                + f", cost {v['rule']:.1f}, {v['rule'] / v['single']:.3f} of the single dispatch; risk {v['risk_rule']:.2e} (standard error {v['se_rule']:.1e}, {t['rule']['failures']} failures), stake "
                f"{np.exp(t['rule']['path'].max()):.3g}; single dispatch with the same risk costs {v['same_risk']:.1f}, and one with the same cost has the risk {v['same_cost']:.2e}")
            rows.append([h, float(m_of(g)), v["single"], v["risk_single"], float(m_of(o["near"], G.STEP)), t["single"]["risk"], t["single"]["se"], float(t["single"]["path"].max() / np.log(10)), float(A_), float(B_), q,
                         o["kap"][k] if k >= 0 else np.nan, v["share"], v["rule"], v["risk_rule"], v["se_rule"], float(t["rule"]["path"].max() / np.log(10)), v["same_risk"], v["same_cost"],
                         *(o[x][o[x][:, 0] > 0][:, COL[y]].mean() for x in ("division", "control") for y in ("single", "rule", "same_risk", "risk_single", "risk_rule"))])
    S = {k: np.stack([res[h][k] for h in H]) for k in ("main", "division", "resample", "control", "noise", "noise_division", "two", "two_division")}
    Q = {k: sums(v) for k, v in S.items()}
    used = [h for h in H if res[h]["main"][0, 0]]
    say("-" * 100)
    say(f"Hours with a needed action and both choices {len(used)} ({', '.join(map(str, used))}); the sums are taken over them")
    main, boot = Q["main"], Q["resample"]
    ratio, same = main["rule"][0] / main["single"][0], main["rule"][0] / main["same_risk"][0]
    say(f"1. Main quantity. Preventive cost {main['rule'][0]:.0f} $/h with the rule and {main['single'][0]:.0f} $/h with the best single dispatch, ratio {ratio:.3f} {span(boot['rule'] / boot['single'])} (95% of "
        f"{N_RESAMPLE} resamples), median {np.median(boot['rule'] / boot['single']):.3f}; share of time with B {main['share'][0] / main['hours'][0]:.3f} on average; ratio by hour "
        + ", ".join(f"{h} h {res[h]['main'][0, COL['rule']] / res[h]['main'][0, COL['single']]:.2f}" for h in used))
    ver = {name: [h for h in used if res[h]["test"][name]["path"].max() >= need] for name in ("single", "rule")}
    one = {name: [h for h in used if res[h]["test"][name]["path"].max() >= np.log(1 / DELTA)] for name in ("single", "rule")}
    say(f"   Limit verified on half 2 (level 0.025/24) for the rule at {len(ver['rule'])} hours {ver['rule']} and for the single dispatch, at the nearest setting with runs, at {len(ver['single'])} hours {ver['single']}; at the "
        f"level 0.025 of a single hour, {len(one['rule'])} {one['rule']} and {len(one['single'])} {one['single']}")
    n_above = {k: sum(res[h]["main"][0, COL[k]] > LIMIT for h in used) for k in ("risk_rule", "risk_single")}
    say(f"   Mean risk on half 2 {main['risk_rule'][0] / main['hours'][0]:.2e} with the rule and {main['risk_single'][0] / main['hours'][0]:.2e} with the single dispatch; hours with an estimate above the limit "
        f"{n_above['risk_rule']} and {n_above['risk_single']}")
    first = word(1 - ratio)
    out = "not lower" if first == "lower cost" and len(ver["rule"]) < len(ver["single"]) else first
    say(f"   OUTCOME BY THE PRESET RULE, {out} (reduction {100 * (1 - ratio):.1f}%)")
    mean = lambda q, a, b: q[a].mean() / q[b].mean()
    O = {}                                                            # sums over the divisions of every resample
    for key, name in (("division", "outer"), ("two_division", "two_outer")):
        q = sums(np.stack([res[h][name] for h in H]).reshape(len(H), -1, len(COLUMNS)))
        O[key] = {k: v.reshape(N_OUTER, N_INNER).sum(1) for k, v in q.items()}
    say(f"2. Comparison at the same risk on half 2. Ratio of the preventive costs {same:.3f} {span(boot['rule'] / boot['same_risk'])}; risk of the rule relative to the single dispatch of the same cost "
        f"{main['risk_rule'][0] / main['same_cost'][0]:.3f} {span(boot['risk_rule'] / boot['same_cost'])}")
    level = mean(Q["division"], "rule", "same_risk")
    for name, key in (("the rule", "division"), ("a state without information", "control"), ("an observation with an error", "noise_division"), ("two state variables", "two_division")):
        q = Q[key]
        ci = lambda a, b: " " + span(O[key][a] / O[key][b]) if key in O else ""
        say(f"   mean over {N_DIVISION} divisions, {name}, ratio of the costs {mean(q, 'rule', 'single'):.3f}{ci('rule', 'single')}, at the same risk {mean(q, 'rule', 'same_risk'):.3f}{ci('rule', 'same_risk')}, "
            f"risk relative to the same cost {mean(q, 'risk_rule', 'same_cost'):.3f}{ci('risk_rule', 'same_cost')}; mean risk of the rule and of the single dispatch {(q['risk_rule'] / q['hours']).mean():.2e} and "
            f"{(q['risk_single'] / q['hours']).mean():.2e}; share of time with B {(q['share'] / q['hours']).mean():.3f}; ratio of the costs of single divisions {span(q['rule'] / q['single'])}")
    say(f"   OUTCOME AT THE SAME RISK (mean over the divisions), {word(1 - level)} (reduction {100 * (1 - level):.1f}%)")
    say("3. Further rules in the main division, ratio of the costs, ratio at the same risk, and mean risk of the rule")
    for name, key in (("observation with an error of 1% of the load", "noise"), ("two state variables", "two")):
        q = Q[key]
        say(f"   {name} {q['rule'][0] / q['single'][0]:.3f}, {q['rule'][0] / q['same_risk'][0]:.3f}, {q['risk_rule'][0] / q['hours'][0]:.2e}")
    top = {c: np.sum([res[h]["top"][0 if c == "no action" else res[h]["near"]] for h in used], 0) for c in ("no action", "single dispatch")}
    say("4. Share of the risk (sum over the hours, all inputs) in the half and in the tenth of the time with the largest net load, " + "; ".join(f"{c} {100 * v[1] / v[0]:.1f}% and {100 * v[2] / v[0]:.1f}%" for c, v in top.items()))
    say(f"   by hour for the single dispatch " + ", ".join(f"{h} h {100 * v[1] / v[0]:.0f}% {100 * v[2] / v[0]:.0f}%" for h in used for v in [res[h]["top"][res[h]["near"]]]))
    if table:
        gd.write_table(folders.table("ac_model_studies", "day_ac_state_rule.dat"), ["h", "m_single", "cost_single", "risk_single", "m_near", "risk_near", "se_near", "log10_stake_near", "m_a", "m_b", "quantile", "kappa", "share_b",
                       "cost_rule", "risk_rule", "se_rule", "log10_stake_rule", "cost_same_risk", "risk_same_cost"] + [f"{y}_{x}" for x in ("divisions", "control") for y in ("cost_single", "cost_rule", "cost_same_risk",
                       "risk_single", "risk_rule")], rows)


def report_new(data, res, say):
    need, n, count, tot = np.log(24 / DELTA), N_ROUND * len(data), dict(single=0, rule=0), []
    say("-" * 100)
    say(f"Stage new. Tests of both choices on {n} new inputs an hour, the same for both, level 0.025/24")
    for h in sorted(res):
        place = [np.random.default_rng([SEEDS["test"], h, 5, b]).permutation(N_ROUND) for b in range(len(data))]
        x, line = {}, []
        for name in ("single", "rule"):
            i, v = (np.concatenate([d[h][name][c] + (b * N_ROUND if c == 0 else 0) for b, d in enumerate(data)]) for c in (0, 1))
            path = stake(v, np.concatenate([place[b][d[h][name][0]] + b * N_ROUND for b, d in enumerate(data)]), n)
            yes = path.max() >= need
            count[name] += yes
            x[name] = (i, v, v.sum() / n, (v * v).sum() / n)
            line.append(f"{name} {'accepted after ' + str(BLOCK * (1 + int(np.argmax(path >= need)))) + ' inputs' if yes else 'NO DECISION'}, risk {x[name][2]:.2e} (standard error {error(*x[name][2:], n):.1e}, {v.size} failures), largest stake {np.exp(path.max()):.3g}")
        _, p, q = np.intersect1d(x["single"][0], x["rule"][0], return_indices=True)
        cross = (x["single"][1][p] * x["rule"][1][q]).sum() / n        # mean of the product of both values, for the error of the ratio
        tot.append([x["single"][2], x["rule"][2], x["single"][3], x["rule"][3], cross, sum(d[h]["single"][2] for d in data), sum(d[h]["rule"][2] for d in data), sum(d[h]["sec"] for d in data)])
        say(f"  {h:2d} h  " + "; ".join(line))
    t = np.array(tot)
    a, b = t[:, 0].sum(), t[:, 1].sum()
    s = np.sqrt((t[:, 3] - 2 * b / a * t[:, 4] + (b / a) ** 2 * t[:, 2]).sum() / n) / a
    say(f"  limit verified for the rule at {count['rule']} and for the single dispatch at {count['single']} of {len(t)} hours; mean risk {b / len(t):.2e} and {a / len(t):.2e}, ratio {b / a:.3f} (standard error {s:.3f}); hours with an "
        f"estimate above the limit {(t[:, 1] > LIMIT).sum()} and {(t[:, 0] > LIMIT).sum()}; AC runs {t[:, 6].sum():.0f} and {t[:, 5].sum():.0f}; core-hours {t[:, 7].sum() / 3600:.2f}")
    q = sums(np.stack([o["main"] for o in res.values()]))
    cut = 1 - q["rule"][0] / q["single"][0]
    say(f"  OUTCOME OF THE PRESET RULE with these numbers of verified hours in place of those of half 2, {'not lower' if cut >= LESS and count['rule'] < count['single'] else word(cut)} (reduction {100 * cut:.1f}%)")


def clock(t):
    return time.mktime(time.strptime(time.strftime("%Y-%m-%d ") + t, "%Y-%m-%d %H:%M")) if t else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=int, default=4, choices=[3, 4])
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--stage", default="all", choices=["all", "new", "value", "cost"])
    ap.add_argument("--until", default=None, help="clock time at which the stage new ends")
    args = ap.parse_args()
    T0, ctx, say = time.time(), get_context("spawn"), lambda t: print(t, flush=True)
    folder, size, seed = SOURCE[args.day]
    src, build = os.path.join(HERE, "build", folder), os.path.join(HERE, "build", "day_ac_state_rule" + ("" if args.day == 4 else f"_day{args.day}"))
    os.makedirs(build, exist_ok=True)
    say("=" * 100)
    say(f"Rule with two dispatches and a threshold on the net load against the best single dispatch, day {args.day}" + (" (DEVELOPMENT)" if args.day != 4 else "") + f"; stage {args.stage}"
        + time.strftime("; started %Y-%m-%d %H:%M"))
    file = {h: os.path.join(src, f"runs_{h:02d}.pkl") for h in HOURS}
    hours = [h for h in HOURS if os.path.exists(file[h])]
    say(f"hours with stored runs {len(hours)} of {len(HOURS)}" + ("" if len(hours) == len(HOURS) else f", missing {[h for h in HOURS if h not in hours]}"))
    sch = gd.load(os.path.join(src, "schedules.pkl"))
    cost = {h: np.array([sch[h, i]["cost"] for i in range(len(G.FAMILY))]) for h in hours}
    store = os.path.join(build, "hours.pkl")
    models = (args.day, {(h, i): sch[h, i] for h in hours for i in range(len(G.FAMILY))}, R.load_model(R.MODEL))
    if args.stage == "all":
        with ctx.Pool(min(args.procs, len(hours)), G.start, models) as pool:
            res = {o["h"]: o for o in pool.imap_unordered(hour_task, [(h, file[h], cost[h], size, seed) for h in hours])}
        gd.store(store, res)
        say(f"the families of all sampled inputs are the stored ones, and {100 * np.mean([o['agree'] for o in res.values()]):.1f}% of {60 * len(res)} repeated scores of the fast model agree with the stored ones")
        for h in hours:
            c = cost[h]
            say(f"  {h:2d} h  units in operation {', '.join(map(str, sorted({sch[h, i]['units'] for i in range(len(c))})))}; added cost in % at the settings with runs "
                + " ".join(f"{100 * (c[i] / c[0] - 1):.3f}" for i in NODE) + f"; largest fall of the cost at a step of 0.01 {max(0.0, -np.diff(c).min()):.2f} $/h")
        report(res, args.day, args.day == 4, say)
        say(f"processor time {sum(o['sec'] for o in res.values()):.0f} s")
    elif args.stage == "value":
        with ctx.Pool(min(args.procs, len(hours)), G.start, models) as pool:
            report_value(dict(pool.imap_unordered(value_task, [(h, file[h], cost[h], size, seed) for h in hours])), say)
    else:
        res = {h: o for h, o in gd.load(store).items() if o["main"][0, 0]}
        plans = same_cost(res, cost) if args.stage == "cost" else None
        with ctx.Pool(args.procs, G.start, models) as pool:
            data = stage_new(pool, res, os.path.join(build, "cost.pkl" if plans else "new.pkl"), clock(args.until), say, plans)
        if plans:
            report_cost(gd.load(os.path.join(build, "new.pkl")), data, res, cost, plans, say)
        else:
            report_new(data, res, say)
    say(time.strftime("ended %H:%M, ") + f"elapsed {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
