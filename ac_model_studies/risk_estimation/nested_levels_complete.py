#!/usr/bin/env python3
"""Nested levels with random accurate runs outside them: what does an estimate without a declared missed share need? (IEEE 118-bus system, AC cascade model, test day 4)

Run:   python3 -I ac_model_studies/risk_estimation/nested_levels_complete.py [--stage inputs|runs|tables|all] [--day 4] [--procs 18]
It needs nested_levels_screened.py with its model file, nested_levels.py, the complete results of the stages run and direct of nested_levels_screened.py for the day, dl/case118.m, and the stored schedules of the repository.
Results are stored in build/nested_levels_complete/day<d>/ (COMPLETE_OUT can name another folder), and the stage tables writes tables/ac_model_studies/day<d>_ac_nested_levels_complete.dat. The stage inputs stores its result after every schedule and the stage runs after every task (at most 2,500,000 inputs, a few minutes). A second call goes on with the rest and the same random
numbers. numpy and scipy.

Question. nested_levels_screened.py makes accurate runs only where its score exceeds 0.001. Its estimates leave out the failures with a lower score, so a bound on the risk needs a declared limit for their share, and the guarantee rests
on this number. Random accurate runs among all other inputs make the declaration unnecessary. How many times fewer accurate runs than direct sampling does the complete estimator need for the same error, at risks near 1e-4 and at rarer
ones?

Estimator. A risk is p = Pr(ENS > 500 MWh) at one hour for one schedule. The first part is an estimate of nested_levels_screened.py, whose expected value is Pr(failure and score above 0.001). The second part covers all other inputs,
with an initiating outage or without one: n inputs are drawn from the model itself, the fast model gives each of them its score s, and an input outside the levels gets an accurate run with the known probability r > 0. A failure found
there counts 1/r (Horvitz and Thompson, 1952). The mean of these values over the n inputs has the expected value Pr(failure and score at most 0.001), since r cancels. Both parts use the same score and the same limit, so every input
belongs to exactly one part, and the sum of both parts has the expected value p for any score that is fixed before the two parts are drawn, as the one of the screening is. A poor score adds variance and no bias, and no missed share has
to be declared.
The probability is r = sqrt(max(s, 1e-6) / 0.001) for an input with an outage and half of this value for an input without one, so it lies between 0.016 and 1. The number of accurate runs for a given error depends only on the ratios of
these values. The largest one is 1, at the limit of the score, since smaller values would need more fast runs.

Evaluation
1. Levels. For each of the 144 hourly risks (24 hours, six schedules), the stored results give the mean p of the estimates, their squared coefficient of variation c2, the accurate runs N of one estimate, and those of the screening, S.
   A coefficient of variation of 10% needs N_levels = c2 N / 0.01 accurate runs, and once S.
2. Outside part. n inputs need n E[r; outside] accurate runs and have the variance E[Y/r; outside] / n, with Y = 1 for a failure (the square of the mean over n is negligible). E[Y/r; outside] is the sum of 1/r over the direct failures
   outside the levels, divided by the number of direct runs of the hour whose failures have a score. E[r; outside] is the mean over 210,000 new inputs for every hour and schedule (10,000 of them without an outage, weighted), from the
   fast model alone. A 10% coefficient of variation needs N_outside = E[r; outside] E[Y/r; outside] / (0.01 p^2) accurate runs.
3. Both parts. The outside part gets the share f = 0.4 of the allowed variance at every hour, so an estimate needs N_levels / 0.6 + N_outside / 0.4 + S accurate runs. This is linear in the few failures outside. Sums over many hours are
   therefore not distorted by the hours without such a failure, while the value of a single hour means nothing. The mean of the levels stands for p in these formulas. It lacks the failures outside, which changes the ratios by about
   their share. The main result is the sum of the runs that direct sampling needs, 100 (1/p - 1) for each risk, over the sum of those of the complete estimator, for the risks between 3e-5 and 3e-4, for those below 1e-5, and for the
   classes of nested_levels_screened.py. An accurate run is one input with both collapse rules, as in direct sampling. The numbers of estimates in these ratios are not rounded, and the second cascade that the second rule needs at some
   inputs is not counted. One line of the tables gives the stricter ratios, first with whole numbers of estimates and inputs and then also with the second cascades of the levels and of the screening as further runs.
   Intervals (95%). In 20,000 resamples, the estimates of a risk are drawn with replacement, and every direct failure outside the levels gets a weight from the exponential distribution with mean 1. For the lower end of a ratio, one
   further failure is added, at an hour drawn in proportion to the runs that direct sampling needs there, with one of the values 1/r of all failures outside or the largest possible one. With equal terms, these are the exact limits of
   a Poisson count, also for a count of 0. In 11,000 simulated days with known ratios and zero to three times the failures outside of day 3, the intervals for the accurate runs held the true ratio in 95 to 99% of the cases and those for
   the processor time in 90 to 99%. With few failures outside, the ratio itself is too large on the mean, for the risks below 1e-5 by about 20% with ten failures and by about 50% with three. So the lower end of the interval is the
   number to rely on.
   Risk of exactly 1e-4. The efforts of the risks between 3e-5 and 3e-4 are fitted by a straight line in the logarithm of the risk (least squares), after that of the outside part has been multiplied by the risk over 1e-4, since it goes
   with one over the risk for a given share of the failures outside. The value of the line at 1e-4 is compared with the 999,900 direct runs.
   Training runs. "With the training runs" adds the 860,503 accurate runs behind the score of nested_levels_screened.py once to the sum of a class: 434,688 runs of days 1 and 2 that trained it, 44,880 AC states of their 240 schedules,
   and 380,935 runs behind the earlier scores that selected the training inputs. The 1,586,128 runs behind the scores of nested_levels.py are another count. Of these, 1,080,000 are its screening of the training schedules, which its
   second score needs. The score used here does not need them, except for 309,495 runs that helped to select training inputs and are part of the 860,503.
   Processor time. The stored times of the estimates, the screening, and the direct runs, the time of the new inputs in the fast model, and 1.66 and 0.77 ms for an accurate run of an input outside the levels with and without an outage,
   timed on day 3 while other programs kept the machine at a load of about 100. The time of the training runs is not counted.
   For comparison, all ratios are also given for r = 1 at every input with an outage outside the levels and 0.5 at every input without one (constant r).
4. Failures that nobody has seen. With k direct failures with known scores on the day, a kind of failure that is not among them has at most the share 1 - 0.05^(1/k) of the risk (95% limit). The ratios are given again for the case that
   it exists and has the smallest r, 0.016 for inputs without an outage or 0.032 for inputs with one.
5. Rehearsal of a verification with larger declared shares (part 3 of the tables), for the estimates of nested_levels_screened.py without the outside part: its test of Pr(ENS > 500 MWh) <= 1e-4 (declared relative variance 0.10, level
   0.025/48 for each hour) with the declared missed shares 0.1, 0.2, 0.3, 0.4, and 0.5 at every hour. Given are the hours at which the limit is shown, the accurate runs with the screening, the hours at which this is wrong (95% interval
   of the direct risk above the limit), and the hours at which the direct missed share is above the declared one, by estimate and with its whole exact 95% interval.
6. Complete estimates with real accurate runs (part 4 of the tables), for 12 risks that were fixed without any result: verified actions and N-1 secure dispatch at 2, 6, 10, 14, 18, and 22 h. Every stored estimate (10 or 20) gets its own
   outside part with n = b / (0.004 p) inputs, where b = 0.001, 0.004, 0.013, or 0.05 is the value of E[Y/r; outside] / p on day 3 for the class of the risk, and at most 2,500,000 inputs, so that all runs stay below about 12 core-hours.
   Another 10,000,000 inputs at each of these risks test the outside part alone.

Known before this script was stored
Day 3 was the design day. All its direct failures, scores, and estimates were used here, as they were for nested_levels_screened.py, so the ratios of day 3 are too favorable for a new day. No result of nested_levels_screened.py for day 4
existed when this script was written, and the direct runs and the results of nested_levels.py for day 4 were not opened for it.
On day 3, 31 of the 9,448 direct failures lie outside the levels (26 with a second screening of other random numbers). All of them have an outage and scores above 1.3e-4, so 1/r lies between 1.0 and 2.7. On day 2, with a first score
from day 1 only, 10 of 2,727 failures lie outside, with scores down to 1.2e-5 (1/r = 9). No direct failure without an outage lay outside on these days. E[r; outside] is 0.034 on the mean of day 3.
nested_levels_screened.py has estimates at 49 risks of day 3 (3 or 6 for each). At the other 95 risks, the risk of nested_levels.py and the mean effort at 24 typical hours of the same class stand for them in the following numbers.
Choice of r: the ratio for the risks between 3e-5 and 3e-4 and for those below 1e-5 is 52 and 40 with a constant r, 158 and 136 with r constant below a score of 1e-5, 180 and 226 below 3e-6, 192 and 333 below 1e-6, 195 and 393 below 5e-7,
and 196 and 416 below 2e-7. With a kind of failure that nobody has seen, the values 1e-6 and 2e-7 give 146 and 225, and 120 and 203. The value 1e-6 loses little in the first case and is better in the second one. The larger one of the first
and the second score in place of the second one gave 203 and 397 (with the second screening 200 and 280) and was left out for simplicity.
Choice of f: 0.2, 0.3, 0.4, 0.5, 0.6, and 0.7 give 191, 199, 192, 176, 154, and 125 for the risks between 3e-5 and 3e-4 and 174, 256, 333, 402, 462, and 506 for those below 1e-5.
This script gives for day 3 the ratios 192 [140, 223] for the risks between 3e-5 and 3e-4 (13 failures outside), 334 [27, 3279] for those below 1e-5 (one failure outside), and 141 [117, 158] at a risk of exactly 1e-4, for the processor time
5.4 and 91. The second screening gives 192 [134, 224], 280 [25, 1260] (three failures outside), and 143 [116, 159], for the processor time 5.3 and 78. With whole numbers of estimates and inputs, the first two ratios are 179 and 330, and 167 and
328 if the second cascades of the levels and of the screening count as further runs.
Real runs outside the levels on day 3 (51.6 million new inputs at 51 risks, 1.75 million accurate runs) found 21 failures, 13 of them with the outage and hour of a direct one, and one without an outage (score 9.4e-4). At all hours of the
N-1 secure dispatch and of the limits for pairs that share a bus, 17 were found. They predict 12.4 direct failures outside (standard error 3.4), and the direct runs hold 21, which chance can explain (p = 0.14).
Tests of a second reader on day 3 with separate programs. Every input lies in exactly one part, also with a score of exactly the limit. When the 31 direct failures outside the levels were given to the function that makes the outside parts, it
found all of them, each with the weight 1/r. 10,000,000 simulated complete estimates had the stated error of 10% with the stated number of accurate runs. In 75,000 simulated groups with zero to five expected failures outside, the intervals held
the true ratio in 97 to 99% of the cases, and in 12,000 groups whose failures outside all lie at one risk also in 97 to 99%. With the limit between the parts raised to 0.3, 0.01, or 0.003, so that the outside parts meet many failures, real runs
found 1,183 failures where the direct runs lead to 1,206 (standard error 38). At scores between 1e-4 and 0.003, they found 12 where all 24 million stored direct runs of the least-cost dispatch lead to 15.2 (1.7).

Rules for the outcome, set in advance
A. "At least a hundredfold fewer accurate runs without a declared share" holds near 1e-4 if the lower end of the 95% interval of the ratio for the risks between 3e-5 and 3e-4, training runs not counted, is above 100. It holds in part if
   the ratio itself is above 100, and it does not hold otherwise.
B. The same words for the risks below 1e-5. If the shares of day 3 hold on day 4, the simulated days give the first outcome of rule A in all cases and that of rule B in about 80%. The second
   outcome ("in part") does not show a gain above 100. With a true ratio of 95, it came in 27 to 81% of the simulated days of the second reader (above), and the first outcome in less than 1%.
C. Real runs. The sum of the 12 mean complete estimates is compared with that of the direct risks: "no difference found" if the z-value lies within 2.58 (1% level). And the number of direct failures outside the levels at these
   risks is compared with the number that the outside parts predict, whose own error is counted: "no difference found" if the two-sided probability is above 1%.
All other numbers are given without a rule.

Limits
One test system, one test day, assumed trip thresholds and outage probabilities, and an AC model that has not been compared with real cascades. The six schedules share the loads and solar output of an hour, so the 144 risks are not
independent.
The number of failures outside the levels is small, and the ratio at a single hour means nothing. The direct runs are independent, so the intervals hold for the risks of this day, also where several failures share an outage (on day 3, two
outages have 11 of the 31 failures outside). They do not cover the differences between days, since another day can have other outages that the score misjudges. If the failures outside come in groups of one to five, the intervals for the
accurate runs held the true ratio in 87 to 91% of the simulated cases.
The outside part needs inputs in proportion to one over the risk, as direct sampling does. For ever rarer risks, the ratio therefore tends to f p / (E[r; outside] E[Y/r; outside]), in the sums of day 3 about 360 for the risks below 1e-5
(one failure outside) and 1,260 for those between 1e-5 and 1e-4 (ten failures), and does not grow on like that of the levels alone.
A kind of failure that no direct run has met is missing in E[Y/r; outside] (item 4). It adds no bias to the complete estimator. But a bound with a stated confidence needs a limit for the variance of the estimates, and a failure that no
run has met is missing in a measured variance as well. So no missed share has to be declared any more, while a relative variance still has to be declared or bounded.
The coefficient of variation comes from 10 or 20 estimates with one screening. The numbers of estimates and inputs for an error of 10% are taken as known, while a user has to find them from the runs. Half of the direct runs start without
an outage and almost never fail. Direct sampling that draws these inputs separately needs 0.52 times as many runs without any
assumption. All ratios against it would be about half as large, near 1e-4 about 100 on day 3. The direct runs of day 3, with which r and f were chosen, are not counted among the runs that the estimator needs.
The processor times come from programs that ran at different loads of the machine.
Changes after the runs. The program was stored before its run on day 4. This version takes its paths from the place of the file: it imports nested_levels_screened.py of the repository, stores its results in
build/nested_levels_complete/, and writes its table into tables/ac_model_studies/. The method, the settings, the seeds, and the rules are those of the stored version. The first line of its output gives the first
12 digits of the SHA-256 of the three programs, which now differ from those of the stored programs in the log.
Seeds: 20261921 (inputs for E[r; outside]), 20261922 (real runs), 20261923 (resamples). Design, functional tests, and tests of the second reader on day 3: 29261941 to 29261974.
"""
import os, sys, time, hashlib, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, ROOT)
import folders                                                          # puts the folders with code on sys.path
import nested_levels_screened as V                                      # second version: scores, screening, estimates, and its stored results. Nothing in it is changed.
import numpy as np
from multiprocessing import get_context
X, gd, R = V.X, V.gd, V.R                                               # first version (accurate runs, test of the limit), storage, models

# ------------------------------------------------------------------ settings, chosen on day 3
S_MIN, F_OUT = 1e-6, 0.4                                                # score below which r stays constant, share of the allowed variance for the outside part
CV2 = 0.01                                                              # allowed relative variance: a coefficient of variation of 10%
N_NEW = (200000, 10000)                                                 # new inputs with and without an outage for E[r; outside], for each hour and schedule
SEC_AC = {True: 1.66e-3, False: 0.77e-3}                                # processor time of an accurate run of an input outside the levels with and without an outage (s), timed on day 3
SHARE = ((1e-3, 0.001), (1e-4, 0.004), (1e-5, 0.013), (0.0, 0.05))      # E[Y/r; outside] over the risk on day 3, by class of the risk (lower end): sets the number of inputs of an outside part in the runs of part 4
TEST = [(h, k) for k in ("act", "n1") for h in (2, 6, 10, 14, 18, 22)]  # the 12 risks of part 4: verified actions and N-1 secure dispatch
N_MAX = 2500000                                                         # largest number of inputs of one outside part in the runs of part 4 (reached at risks below 5e-6), so that they stay below about 12 core-hours
N_LOT, N_LOTS = 250000, 40                                              # further inputs outside the levels at each of these risks: 40 lots of 250,000
CLASSES = ((1e-3, 1.0), (1e-4, 1e-3), (1e-5, 1e-4), (0.0, 1e-5))        # classes of the risk as in nested_levels_screened.py
NEAR, SMALL, TARGET = (3e-5, 3e-4), (0.0, 1e-5), 1e-4                   # the two groups of the preset rule, risk for the interpolation
DECLARED = (0.1, 0.2, 0.3, 0.4, 0.5)                                    # declared missed shares in the rehearsal
N_BOOT = 20000                                                          # resamples for every interval
SEED = {"inputs": 20261921, "runs": 20261922, "boot": 20261923}
OUT = os.environ.get("COMPLETE_OUT", os.path.join(ROOT, "build", "nested_levels_complete"))
build = lambda *n: os.path.join(OUT, *n)


# ------------------------------------------------------------------ the rule
def rate(fam, s, rule="score"):
    """Probability r of an accurate run for inputs with the families fam and the second scores s. It is 0 inside the levels (score above X.S_LOW, where nested_levels.py makes its accurate runs). Outside, it is
    sqrt(max(s, S_MIN) / X.S_LOW), or 1 with the rule constant, and half of this for an input without an outage. The largest value is 1, at the limit. A common factor below 1 would change neither the number of
    accurate runs for a given error nor the error, but it would need more fast runs. A score that is no number counts as S_MIN outside the levels, since the levels make no accurate run there."""
    r = np.sqrt(np.fmax(s, S_MIN) / X.S_LOW) if rule == "score" else np.ones(len(s))
    return np.where(s > X.S_LOW, 0.0, np.where(X.SIZE[fam] == 0, 0.5 * r, r))


def smallest(rule="score", outage=False): return (np.sqrt(S_MIN / X.S_LOW) if rule == "score" else 1.0) * (1.0 if outage else 0.5)


def stored(name): return lambda c, n="": os.path.join(V.build(name), f"{n}{c[2]}_{c[1]}.pkl")


def _init(day, folder, shift):
    """A worker: schedules, fast model, both scores, and the stored screening of nested_levels_screened.py."""
    V._init(day, X.schedules(day), folder, 0)
    for k in SEED: SEED[k] += shift


# ------------------------------------------------------------------ stage inputs: E[r; outside] from the fast model
def _inputs(c):
    """Mean of r over new inputs of the schedule c for both rules, with the inputs inside the levels counted as 0. Families are drawn systematically, separately with and without an outage."""
    rng = np.random.default_rng([SEED["inputs"], c[0], c[1], X.code(c[2])]); t0, mu, total = time.process_time(), R.W.mu / R.W.mu.sum(), sum(N_NEW); out = {"score": 0.0, "constant": 0.0, "outside": 0.0, "none": 0.0}
    for has, n in zip((True, False), N_NEW):
        q = np.where((X.SIZE > 0) == has, mu, 0.0); f = X.systematic(rng, q, n); s = V.score(*c, f, rng.standard_normal((n, X.dimension(c[0]))).astype(np.float32)); out["outside"] += q.sum() * float((~(s > X.S_LOW)).mean())
        for rule in ("score", "constant"): out[rule] += q.sum() * float(rate(f, s, rule).mean())
        if not has: out["none"] = q.sum() * float(rate(f, s).mean())
    return c, dict(out, sec=(time.process_time() - t0) / total, n=total)


def inputs(day, procs, name, cases, shift=0):
    """Stage inputs. The result is stored after every schedule, and a new call goes on with the missing ones."""
    folder, t0 = build(name), time.time(); os.makedirs(folder, exist_ok=True); p = os.path.join(folder, "inputs.pkl"); out = gd.load(p) if os.path.exists(p) else {}; todo = [c for c in cases if c not in out]
    if todo:
        with get_context("spawn").Pool(procs, _init, (day, V.build(name), shift)) as pool:
            for i, (c, q) in enumerate(pool.imap_unordered(_inputs, todo, chunksize=1)):
                out[c] = q; gd.store(p, out)
                if (i + 1) % 24 == 0: print(f"   {len(out)} of {len(cases)} schedules stored, {time.time()-t0:.0f} s", flush=True)
    u = [out[c] for c in cases]; mean = lambda k: np.mean([q[k] for q in u])
    print(f"day {day}: {sum(q['n'] for q in u):,} new inputs of {len(u)} schedules in the fast model, {1e3*mean('sec'):.3f} ms each; {100*mean('outside'):.2f}% of the inputs lie outside the levels, E[r; outside] {mean('score'):.4f} (constant rule {mean('constant'):.4f}); {time.time()-t0:.0f} s", flush=True)


# ------------------------------------------------------------------ stage runs: outside parts with real accurate runs
def _part(a):
    """One independent outside part: n inputs from the model itself, all of them scored once. An input outside the levels gets an accurate run with the probability r, and a failure found counts 1/r."""
    c, j, n, block = *a, 50000; rng = np.random.default_rng([SEED["runs"], c[0], c[1], X.code(c[2]), j]); mu = R.W.mu / R.W.mu.sum(); z, fast, ac = dict(n=n, j=j, outside=0, expected=0.0, runs=0, cascades=0, hits=[]), 0.0, 0.0
    for i in range(0, n, block):
        t0 = time.process_time(); m = min(block, n - i); f = rng.choice(X.NF, m, p=mu); E = rng.standard_normal((m, X.dimension(c[0]))).astype(np.float32); s = V.score(*c, f, E); r = rate(f, s); g = np.flatnonzero(rng.random(m) < r); t1 = time.process_time()
        loss, two = X.accurate(*c, f[g], E[g]) if g.size else (np.zeros(0), np.zeros(0, bool)); t2 = time.process_time(); y = loss > X.ELL; fast += t1 - t0; ac += t2 - t1
        z["outside"] += int((~(s > X.S_LOW)).sum()); z["expected"] += float(r.sum()); z["runs"] += g.size; z["cascades"] += g.size + int(two.sum()); z["hits"] += list(zip(f[g][y].tolist(), s[g][y].tolist(), r[g][y].tolist()))
    u = np.array([1 / h[2] for h in z["hits"]]); return c, dict(z, p=float(u.sum() / n), square=float((u ** 2).sum() / n), sec=(fast, ac))


def number(m):
    """Inputs of an outside part at the risk m that keep its variance at F_OUT times the allowed one, with the preset share of day 3 (at most N_MAX)."""
    return int(min(N_MAX, np.ceil(next(k for low, k in SHARE if m >= low) / (F_OUT * CV2 * max(m, 1e-12)))))


def plan(day, name, risks, lots):
    """Tasks of the stage runs by risk: as many outside parts as there are stored estimates (number 0, 1, ...) and further lots of inputs (number 1000, 1001, ...), with their numbers of inputs."""
    T = {}
    for h, k in risks: c = (day, h, k); e = gd.load(stored(name)(c)); n = number(np.mean([a["p"] for a in e])); T[c] = {**{j: n for j in range(len(e))}, **{1000 + j: N_LOT for j in range(lots)}}
    return T


def runs(day, procs, name, risks, lots=N_LOTS, shift=0):
    """Stage runs. The file of a risk is written after every task, and a new call goes on with the missing tasks and the same random numbers."""
    folder, t0 = build(name), time.time(); os.makedirs(folder, exist_ok=True); file = lambda c: os.path.join(folder, f"runs_{c[2]}_{c[1]}.pkl"); T = plan(day, name, risks, lots); res = {c: {j: a for j, a in (gd.load(file(c)) if os.path.exists(file(c)) else {}).items() if T[c].get(j) == a["n"]} for c in T}
    tasks = sorted([(c, j, n) for c in T for j, n in T[c].items() if j not in res[c]], key=lambda a: -a[2]); total = sum(map(len, T.values())); print(f"day {day}: {total} tasks for {len(T)} risks, {total - len(tasks)} of them stored; {sum(a[2] for a in tasks):,} inputs to go", flush=True)
    def line(c): r = res[c].values(); print(f"   {c[1]:2d} h {str(c[2]):>3}: {sum(a['n'] for a in r):,} inputs, {sum(a['runs'] for a in r):,} accurate runs, {sum(len(a['hits']) for a in r)} failures outside the levels, {sum(sum(a['sec']) for a in r):.0f} s of processor time, {time.time()-t0:.0f} s", flush=True)
    if tasks:
        with get_context("spawn").Pool(min(procs, len(tasks)), _init, (day, V.build(name), shift)) as pool:
            for i, (c, q) in enumerate(pool.imap_unordered(_part, tasks, chunksize=1)):
                res[c][q["j"]] = q; gd.store(file(c), res[c])
                if len(res[c]) == len(T[c]): line(c)
                elif (i + 1) % 50 == 0: print(f"   {i + 1} of {len(tasks)} tasks stored, {time.time()-t0:.0f} s", flush=True)
    print(f"day {day}: outside parts of {len(T)} risks stored, {sum(sum(a['sec']) for r in res.values() for a in r.values())/3600:.2f} core-hours of processor time, {time.time()-t0:.0f} s", flush=True)


# ------------------------------------------------------------------ evaluation
def collect(day, name, cases):
    """One record for every hourly risk, from the stored estimates, screening, and direct failures of nested_levels_screened.py and from the stage inputs."""
    file, new, ref, H = stored(name), gd.load(build(name, "inputs.pkl")), gd.load(os.path.join(V.build(name), "direct.pkl")), []
    for c in cases:
        e, g, q = gd.load(file(c)), gd.load(file(c, "screening_")), ref[c]; p = np.array([a["p"] for a in e]); s, fam = np.asarray(q["score"], float), np.asarray(q["fam"], int); low = ~(s > X.S_LOW); w = new[c]
        a = dict(c=c, p=p, J=len(p), m=p.mean(), cv2=p.var(ddof=1) / max(p.mean(), 1e-30) ** 2, runs=np.array([a["runs"] for a in e]), sec=np.array([sum(a["sec"]) for a in e]), pre=g["runs"], pre_sec=sum(g["sec"]), K=q["K"], M=q["M"], k=len(s), n=q["n"], low=int(low.sum()),
                 casc=np.mean([a["cascades"] for a in e]), pre_casc=g["cascades"], direct_sec=q["sec"], fam=fam[low], new=w, ac_sec=(SEC_AC[True] * (w["score"] - w["none"]) + SEC_AC[False] * w["none"]) / w["score"])
        a.update({rule: dict(a=w[rule], inv=1 / rate(fam[low], s[low], rule)) for rule in ("score", "constant")}); H.append(a)
    return H


def parts(a, rule="score", extra=0.0):
    """Runs for a 10% coefficient of variation of one risk before the variance is shared: direct sampling, levels, inputs outside, accurate runs outside, and the times of direct sampling, levels, and outside part.
    extra: share of the risk that a kind of failure with the smallest r adds outside the levels."""
    z = a[rule]; n = (z["inv"].sum() / a["n"] + extra * a["m"] / smallest(rule)) / CV2 / a["m"] ** 2; d = (1 - a["m"]) / a["m"] / CV2; l = a["cv2"] / CV2
    return np.array([d, l * a["runs"].mean(), n, n * z["a"], d * a["direct_sec"], l * a["sec"].mean(), n * (a["new"]["sec"] + z["a"] * a["ac_sec"])])


def resample(H, rng, rule="score", n=N_BOOT):
    """The same quantities for n resamples, as an array (n, risks, 7), and the resampled risks. The estimates of a risk are drawn with replacement (variance times J/(J-1)), and every direct failure outside the
    levels gets a weight from the exponential distribution with mean 1, so the sum of k equal terms has the gamma distribution with the shape k."""
    Q, M = np.empty((n, len(H), 7)), np.empty((n, len(H)))
    for i, a in enumerate(H):
        j = rng.integers(0, a["J"], (n, a["J"])); p = a["p"][j]; m = np.maximum(p.mean(1), 1e-30); M[:, i] = m; l = p.var(1, ddof=1) * a["J"] / (a["J"] - 1) / m ** 2 / CV2; z = a[rule]; u = (rng.standard_exponential((n, len(z["inv"]))) @ z["inv"]) / a["n"] / CV2 / m ** 2; d = (1 - m) / m / CV2
        Q[:, i] = np.stack([d, l * a["runs"].mean(), u, u * z["a"], d * a["direct_sec"], l * a["sec"].mean(), u * (a["new"]["sec"] + z["a"] * a["ac_sec"])], 1)
    return Q, M


def further(H, g, rng, M, rule="score"):
    """One further failure outside the levels for the upper limit of the effort: its hour among the risks g in proportion to the runs that direct sampling needs there, its 1/r one of those of all failures outside or
    the largest possible value, its weight from the exponential distribution. With equal terms, the upper limit is then the exact one for a Poisson count, also for a count of 0. Returns its risk (a place in g) and
    columns 2, 3, and 6 of parts()."""
    n = len(M); k = np.array([1 / H[i]["m"] - 1 for i in g]); i = rng.choice(len(g), n, p=k / k.sum()); inv = np.append(np.concatenate([a[rule]["inv"] for a in H]), 1 / smallest(rule)); at = lambda f: np.array([f(H[j]) for j in g])[i]
    u = rng.standard_exponential(n) * rng.choice(inv, n) / at(lambda a: a["n"]) / CV2 / M[np.arange(n), np.array(g)[i]] ** 2; a = at(lambda a: a[rule]["a"]); return i, np.stack([u, u * a, u * (at(lambda a: a["new"]["sec"]) + a * at(lambda a: a["ac_sec"]))], 1)


def effort(q, S, f=F_OUT): return q[..., 1] / (1 - f) + q[..., 3] / f + S                 # accurate runs of the complete estimator
def work(q, S, f=F_OUT): return q[..., 5] / (1 - f) + q[..., 6] / f + S                   # its processor time


def ratios(H, g, rng, rule="score", extra=0.0, f=F_OUT, boot=None, train=0):
    """Sum of the runs of direct sampling over that of the complete estimator for the risks g, and the same for the processor time: value and 95% interval each."""
    q = np.array([parts(H[i], rule, extra) for i in g]); S, T = np.array([H[i]["pre"] for i in g]), np.array([H[i]["pre_sec"] for i in g]); r = [q[:, 0].sum() / (effort(q, S, f).sum() + train), q[:, 4].sum() / work(q, T, f).sum()]
    if boot is None: return r
    Q, M = boot; Q = Q[:, g]; e = further(H, g, rng, M, rule)[1]; d, w, t, v = Q[:, :, 0].sum(1), effort(Q, S, f).sum(1) + train, Q[:, :, 4].sum(1), work(Q, T, f).sum(1); lo, hi = lambda x: float(np.quantile(x, 0.025)), lambda x: float(np.quantile(x, 0.975))
    return (r[0], lo(d / (w + e[:, 1] / f)), hi(d / w)), (r[1], lo(t / (v + e[:, 2] / f)), hi(t / v))


def at_target(H, g, rng, rule="score", f=F_OUT, boot=None):
    """Effort at a risk of exactly TARGET: value there of the straight line fitted by least squares to the efforts of the risks g against the logarithm of the risk. The effort of the outside part is multiplied by the
    risk over TARGET before, since it goes with one over the risk for a given share of the failures outside. All efforts enter linearly. Returns levels, outside part, screening, and the ratio with its interval."""
    m = np.array([H[i]["m"] for i in g]); w = np.linalg.pinv(np.stack([np.ones(len(g)), np.log10(m / TARGET)], 1))[0]; q = np.array([parts(H[i], rule) for i in g]); S = w @ np.array([H[i]["pre"] for i in g]); d = (1 - TARGET) / TARGET / CV2; l, o = w @ q[:, 1], w @ (q[:, 3] * m / TARGET); total = l / (1 - f) + o / f + S
    if boot is None: return l, o, S, d / total
    Q, M = boot; i, e = further(H, g, rng, M, rule); M = M[:, g]; y = Q[:, g, 1] @ w / (1 - f) + (Q[:, g, 3] * M / TARGET) @ w / f + S; up = np.maximum(w[i], 0) * e[:, 1] * M[np.arange(len(M)), i] / TARGET / f
    return l, o, S, (d / total, float(np.quantile(d / np.maximum(y + up, 1.0), 0.025)), float(np.quantile(d / np.maximum(y, 1.0), 0.975)))


def outcome(r): return "YES: at least a hundredfold fewer accurate runs" if r[1] > 100 else "IN PART: the ratio itself is above 100, the lower end of its interval is not" if r[0] > 100 else "NO: the ratio is not above 100"


def tables(day, name, cases, risks, lots=N_LOTS, partial=False):
    """Stage tables: all results and the outcome by the preset rules."""
    P = lambda *a: print(*a, flush=True); rng = np.random.default_rng(SEED["boot"]); ALL = collect(day, name, cases); H = [a for a in ALL if a["m"] > 0]; zero = [a["c"][1:] for a in ALL if not a["m"] > 0]; m = np.array([a["m"] for a in H]); kinds = [k for k in X.KINDS if any(a["c"][2] == k for a in ALL)]
    label = lambda k: f"{X.NAMES[k] if k is not None else 'all schedules':<46}"; group = lambda lo, hi: np.flatnonzero((m >= lo) & (m < hi)); boot = {rule: resample(H, rng, rule) for rule in ("score", "constant")}; s3 = lambda r, d=0: f"{r[0]:.{d}f} [{r[1]:.{d}f}, {r[2]:.{d}f}]"; kday = sum(a["k"] for a in ALL); unseen = lambda k: 1 - 0.05 ** (1 / max(k, 1)); R_ = {}
    P("=" * 100); P(f"Nested levels with random accurate runs outside them, day {day}, {len(ALL)} hourly risks" + (f"; {len(zero)} with an estimate of 0 are left out of part 2: {zero}" if zero else "")); P("=" * 100)
    P(f"1. Failures outside the levels in the direct runs (score at most {X.S_LOW:g}), and their mean of 1/r")
    for k in kinds + [None]:
        g = [a for a in ALL if k is None or a["c"][2] == k]; inv = np.concatenate([a["score"]["inv"] for a in g]); n = sum(a["k"] for a in g)
        P(f"   {label(k)} {len(inv)} of {n}" + (f", mean of 1/r {inv.mean():.2f}, largest {inv.max():.1f}, E[Y/r; outside] {100*inv.sum()/max(n, 1):.2f}% of the failures" if len(inv) else "") + f"; without an initiating outage {sum(int((X.SIZE[a['fam']] == 0).sum()) for a in g)}; E[r; outside] {np.mean([a['score']['a'] for a in g]):.4f}")
    P(f"2. Accurate runs for a 10% coefficient of variation, direct sampling over the complete estimator (share {F_OUT:g} of the allowed variance for the outside part, screening included), 95% intervals")
    for text, b in [(f"risks {lo:g} to {hi:g}", (lo, hi)) for lo, hi in CLASSES] + [(f"risks {NEAR[0]:g} to {NEAR[1]:g}", NEAR), ("all risks", (0.0, 1.0))]:
        g = group(*b)
        if not g.size: continue
        q = np.array([parts(H[i]) for i in g]); S, T = np.array([H[i]["pre"] for i in g]), np.array([H[i]["pre_sec"] for i in g]); a, t = ratios(H, g, rng, boot=boot["score"]); a1 = ratios(H, g, rng, boot=boot["score"], train=V.N_TRAIN)[0]; c = ratios(H, g, rng, "constant", boot=boot["constant"])[0]; R_[b] = a, a1, t; k = sum(H[i]["k"] for i in g); low = sum(H[i]["low"] for i in g)
        P(f"   {text}: {len(g)} risks, ratio {s3(a)}, with the {V.N_TRAIN:,} training runs counted once {s3(a1)}; constant r {s3(c)}; levels alone, which miss the failures outside, {q[:, 0].sum()/(q[:, 1].sum()+S.sum()):.0f}")
        P(f"      mean runs for one risk: direct {q[:, 0].mean():.3g}, complete {effort(q, S).mean():.0f} = levels {q[:, 1].mean()/(1-F_OUT):.0f} + outside {q[:, 3].mean()/F_OUT:.0f} + screening {S.mean():.0f}, inputs outside {q[:, 2].mean()/F_OUT:.3g}; failures outside {low} of {k} direct ones; processor time {q[:, 4].mean():.0f} s against {work(q, T).mean():.0f} s, ratio {s3(t, 1)}")
        l, w = np.ceil(np.array([H[i]["cv2"] for i in g]) / CV2 / (1 - F_OUT)), np.ceil(q[:, 2] / F_OUT) * np.array([H[i]["score"]["a"] for i in g]); one, two = (q[:, 0].sum() / (l * np.array([np.mean(H[i][u]) for i in g]) + w + np.array([H[i][v] for i in g])).sum() for u, v in (("runs", "pre"), ("casc", "pre_casc")))
        P(f"      with whole numbers of estimates and inputs, the ratio is {one:.0f}, and {two:.0f} if the second cascades of the levels and of the screening count as further runs; the smallest risk, {m[g].min():.1e}, has {100*q[:, 0].max()/q[:, 0].sum():.0f}% of the direct runs")
        x = [ratios(H, g, rng, extra=e * u)[0] for e, u in ((1, unseen(kday)), (0.5, unseen(kday)), (1, unseen(k)))]
        P(f"      ratio if a kind of failure that is not among the {kday} direct failures of the day (share at most {unseen(kday):.2e}) exists and has the smallest r: {x[0]:.0f}, if it has an initiating outage {x[1]:.0f}; with the limit {unseen(k):.2e} from the {k} failures of these risks alone {x[2]:.0f}")
    g = group(*NEAR)
    if g.size > 2: l, o, S, r = at_target(H, g, rng, boot=boot["score"]); R_["target"] = r; P(f"   risk of exactly {TARGET:g}, from the {len(g)} risks between {NEAR[0]:g} and {NEAR[1]:g}: ratio {s3(r)}; levels {l/(1-F_OUT):.0f}, outside {o/F_OUT:.0f}, and screening {S:.0f} accurate runs against {(1-TARGET)/TARGET/CV2:.0f} direct ones")
    for text, b in ((f"risks between {NEAR[0]:g} and {NEAR[1]:g}", NEAR), (f"risks below {SMALL[1]:g}", SMALL)): P(f"   OUTCOME BY THE PRESET RULE, {text}, without a declared missed share, training runs not counted: " + (outcome(R_[b][0]) if b in R_ else "no such risk"))
    P(f"   ratio with other shares of the variance for the outside part ({NEAR[0]:g} to {NEAR[1]:g}, below {SMALL[1]:g}, all): " + "; ".join(f"{f:g}: " + ", ".join(f"{ratios(H, group(*b), rng, f=f)[0]:.0f}" for b in (NEAR, SMALL, (0.0, 1.0)) if group(*b).size) for f in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)))
    P(f"3. Rehearsal of the verification of Pr(ENS > {X.ELL:g} MWh) <= {X.EPS:g} with the estimates of nested_levels_screened.py (levels alone), the declared relative variance {V.V}, and larger declared missed shares, level {X.LEVEL:.2e} for each hour"); X.V, shown = V.V, {}
    exact = lambda k, n: X.exact(k, n) if n else (0.0, 1.0); over = [a["c"] for a in ALL if exact(a["K"], a["M"])[0] > X.EPS]
    for chi in DECLARED:
        X.CHI = chi; n = {a["c"]: X.verification(a["p"]) for a in ALL}; P(f"   declared share {chi:g}")
        for k in kinds:
            g = [a for a in ALL if a["c"][2] == k]; ok = [a for a in g if n[a["c"]]]; u = [int(a["runs"][:n[a["c"]]].sum() + a["pre"]) for a in ok]; shown[chi, k] = len(ok); above = [a for a in g if a["low"] > chi * a["k"]]; sure = [a for a in above if exact(a["low"], a["k"])[0] > chi]
            P(f"      {label(k)} shown at {len(ok)} of {len(g)} hours" + (f" with {np.mean(u):.0f} accurate runs an hour ({min(u)} to {max(u)})" if ok else "") + f"; wrong at {sum(a['c'] in over for a in ok)} of the {sum(a['c'] in over for a in g)} hours whose direct risk lies above the limit; direct missed share above the declared one at {len(above)} hours"
              + (f" {[a['c'][1] for a in above]}" if above else "") + f", with its whole 95% interval at {len(sure)}")
    test(day, name, ALL, P, risks, lots, partial)
    with open(folders.table("ac_model_studies", f"{name}_ac_nested_levels_complete.dat") if name == f"day{day}" else build(name, "nested_levels_complete.dat"), "w") as f:
        f.write("h schedule risk cv levels10 outside10 inputs_outside10 screening complete10 direct10 outside_k scored_k scored_n mean_r\n")
        for a in H: q = parts(a); f.write(f"{a['c'][1]} {a['c'][2]} {a['m']:.6e} {np.sqrt(a['cv2']):.4f} {q[1]:.1f} {q[3]:.1f} {q[2]:.0f} {a['pre']} {effort(q, a['pre']):.1f} {q[0]:.4e} {a['low']} {a['k']} {a['n']} {a['score']['a']:.5f}\n")
    say = lambda b, j, d=0: s3(R_[b][j], d) if b in R_ else "no risk"
    P(f"SUMMARY accurate runs, direct sampling over the complete estimator, without a declared share: risks 3e-5 to 3e-4 {say(NEAR, 0)} (with training runs {say(NEAR, 1)}), risks below 1e-5 {say(SMALL, 0)} (with training runs {say(SMALL, 1)}); processor time {say(NEAR, 2, 1)} and {say(SMALL, 2, 1)}; "
      f"at 1e-4 {s3(R_['target']) if 'target' in R_ else 'not given'}; limit shown for the verified actions with the declared shares 0.1, 0.3, and 0.5 at " + ", ".join(str(shown.get((x, "act"), 0)) for x in (0.1, 0.3, 0.5)) + " hours")
    return H, R_


def test(day, name, ALL, P, risks, lots, partial):
    """Part 4 of the tables: complete estimates with real accurate runs outside the levels."""
    from scipy import stats
    by = {a["c"]: a for a in ALL}; P("4. Complete estimates with real accurate runs outside the levels"); T = plan(day, name, [x for x in risks if (day, *x) in by], lots); L = []
    for c in T:
        p = build(name, f"runs_{c[2]}_{c[1]}.pkl"); r = gd.load(p) if os.path.exists(p) else {}; done = [r[j] for j in T[c] if j in r and r[j]["n"] == T[c][j]]
        if done and (partial or len(done) == len(T[c])): L.append((by[c], done))
    if not L or not partial and len(L) < len(T): P(f"   the runs are complete for {len(L)} of {len(T)} risks. Run the stage runs again."); return
    Z, O = [], []; made, expected, fast, ac, n_all = 0, 0.0, 0.0, 0.0, 0
    for a, r in L:
        one = [x for x in r if x["j"] < 1000]; tot = lambda k, u: sum(x[k] * x["n"] for x in u) / max(sum(x["n"] for x in u), 1); n, n1 = sum(x["n"] for x in r), sum(x["n"] for x in one); v = lambda u, N: max(tot("square", u), 1.0 / max(N, 1)) / max(N, 1); d, vd = a["K"] / a["M"], max(a["K"], 1) / a["M"] ** 2; lv = a["p"].var(ddof=1) / a["J"]
        full = np.array([x["p"] for x in one]) + a["p"][[x["j"] for x in one]]; q, w = tot("p", r), tot("square", r); Z.append((a["m"] + tot("p", one), lv + v(one, n1), a["m"] + q, lv + v(r, n), d, vd)); O.append((q * a["n"], v(r, n) * a["n"] ** 2, a["low"])); inv = a["score"]["inv"]
        made += sum(x["runs"] for x in r); expected += sum(x["expected"] for x in r); fast += sum(x["sec"][0] for x in r); ac += sum(x["sec"][1] for x in r); n_all += n; big = np.mean([x["runs"] for x in one]) if one else 0
        P(f"   {a['c'][1]:2d} h {str(a['c'][2]):>3}: " + (f"{len(one)} complete estimates with {one[0]['n']:,} inputs and {big:.0f} accurate runs outside for each, mean {full.mean():.3e}, coefficient of variation {full.std(ddof=1)/max(full.mean(), 1e-30):.3f} (levels alone {np.sqrt(a['cv2']):.3f}); " if len(one) > 1 else "")
          + f"direct {d:.3e} ({a['K']} failures); outside the levels {n:,} inputs give {q:.2e} (standard error {np.sqrt(v(r, n)):.1e}, {sum(len(x['hits']) for x in r)} failures found) and E[Y/r; outside] {w:.2e}, the direct runs {a['low']/a['n']:.2e} ({a['low']} failures) and {inv.sum()/a['n']:.2e}")
    Z, O = np.array(Z), np.array(O); level = 2.5758
    z = (Z[:, 0].sum() - Z[:, 4].sum()) / np.sqrt(Z[:, 1].sum() + Z[:, 5].sum()); P(f"   complete estimates, sum over {len(Z)} risks: {Z[:, 0].sum():.4e}, direct {Z[:, 4].sum():.4e}, ratio {Z[:, 0].sum()/Z[:, 4].sum():.3f}, z {z:+.2f}; OUTCOME BY THE PRESET RULE (1% level): {'no difference found' if abs(z) < level else 'a difference is found'}")
    z = (Z[:, 2].sum() - Z[:, 4].sum()) / np.sqrt(Z[:, 3].sum() + Z[:, 5].sum()); P(f"   the same with all inputs for the outside part: ratio {Z[:, 2].sum()/Z[:, 4].sum():.3f}, z {z:+.2f}")
    e, s2, k = O.sum(0); shape = e * e / s2 if e > 0 else 1.0; q = shape / (shape + e) if e > 0 else 1 / (1 + np.sqrt(s2)); pv = min(1.0, 2 * min(stats.nbinom.cdf(k, shape, q), stats.nbinom.sf(k - 1, shape, q)))
    P(f"   outside part alone: the outside parts predict {e:.1f} (standard error {np.sqrt(s2):.1f}) failures outside the levels for the direct runs of these risks, which hold {k:.0f}; p = {pv:.3f}; OUTCOME BY THE PRESET RULE (1% level): {'no difference found' if pv > 0.01 else 'a difference is found'}")
    P(f"   accurate runs outside: {made:,} made, {expected:,.0f} expected; {1e3*fast/n_all:.3f} ms for a fast run and {1e3*ac/max(made, 1):.2f} ms for an accurate run; processor time {(fast+ac)/3600:.1f} core-hours")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="all", choices=["all", "inputs", "runs", "tables"]); ap.add_argument("--day", type=int, default=4); ap.add_argument("--procs", type=int, default=18); ap.add_argument("--name", default="", help="folder of the results of nested_levels_screened.py, and of this program in its own output folder (day4 for day 4)")
    ap.add_argument("--risks", default="", help="risks of the stage runs for design runs, such as n1:21+19,B:12"); ap.add_argument("--lots", type=int, default=N_LOTS, help="further lots of inputs of the stage runs, for design runs"); ap.add_argument("--seed_shift", type=int, default=0, help="other random numbers, for design runs")
    ap.add_argument("--partial", action="store_true", help="goes on with the risks that have stored results, for design runs"); a = ap.parse_args(); t0 = time.time(); name = a.name or f"day{a.day}"
    S = X.schedules(a.day); file = stored(name); cases = [c for c in sorted(S, key=lambda c: (X.code(c[2]), c[1])) if os.path.exists(file(c)) and os.path.exists(file(c, "screening_"))]
    if not a.partial and (len(cases) < 24 * len(X.KINDS) or not os.path.exists(os.path.join(V.build(name), "direct.pkl"))): raise SystemExit(f"{len(cases)} of {24*len(X.KINDS)} risks have stored estimates in {V.build(name)}, or direct.pkl is missing. Run the stages run and direct of nested_levels_screened.py first.")
    print(f"stage {a.stage}, day {a.day}, {a.procs} processes, {time.strftime('%b %d, %H:%M')}; " + ", ".join(f"{os.path.basename(p)} {hashlib.sha256(open(p, 'rb').read()).hexdigest()[:12]}" for p in (os.path.abspath(__file__), V.__file__, X.__file__)), flush=True)
    for k in SEED: SEED[k] += a.seed_shift
    risks = [(int(h), 0 if x.split(":")[0] == "0" else x.split(":")[0]) for x in a.risks.split(",") for h in x.split(":")[1].split("+")] if a.risks else TEST
    if a.stage in ("all", "inputs"): inputs(a.day, a.procs, name, cases, a.seed_shift)
    if a.stage in ("all", "runs"): runs(a.day, a.procs, name, risks, a.lots, a.seed_shift)
    if a.stage in ("all", "tables"): tables(a.day, name, cases, risks, a.lots, a.partial)
    else: print(f"elapsed {time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
