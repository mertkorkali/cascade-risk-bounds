#!/usr/bin/env python3
"""The part of the variance of an hourly risk estimate that lies between initiating events, and the share of missed failures that the 24
verifications tolerate, both from stored AC runs (IEEE 118-bus system, AC model, days 3 and 4).

Run:   python3 -I ac_model_studies/risk_estimation/variance_and_missed_share.py [--procs 5] [--stage all|quick|unbiased]
It makes no run of the AC model. It needs dl/case118.m, trained_score.npz, and the stored stages of verified_actions.py, random_accurate_runs.py,
random_accurate_runs_day4.py, random_accurate_runs_level.py, and verified_actions_random_accurate_runs.py in build/. It writes
tables/ac_model_studies/day_ac_parts_and_share.dat and prints every number. The stage quick tests the code without any stored failure and writes no table.
numpy and scipy only.

Questions
Q1. How much of the variance of an hourly risk estimate lies between the initiating events, and how many of these events hold most of the failures of
    a day? There are 17,392 events (no outage, one of 186 branches, one of 17,205 pairs), also called families, with exact probabilities mu_f.
Q2. How large a share of missed failures would the 24 verifications of verified_actions_random_accurate_runs.py tolerate? They declared chi = 10%. Their test needs
    no bound on a variance, since every weight lies in [0, 10], so chi is the only quantity that they declare.
No rule for the outcome is set. The results are stated whatever they are.

Where the settings come from. Both questions, the quantities, the values of chi, and the two seeds were set before this script was written. The way to
resample pairs of runs, the split of the runs into halves, the example of a mixture from the other day, and the numbers of resamples were set
while it was written, before any stored failure was read by it.
What had been read before. The results of all scripts named above, as they stand in docs/RESULTS.md and in the logs. Among them are the numbers of failures
by hour, the share of the failures of day 3 that start with two outages (90.0%), some counts of failures by event, the risks with the actions
(2.6e-5 to 7.5e-5), the fact that none of the 2,333 failures with the actions lies below the level of the score, and the expected numbers for
chi = 10% (203,238 AC runs, 14 h accepted in 60% of the synthetic tests and the other hours in all of them). The last part of Q2 is arithmetic on
numbers of failures that had been read. No part of a variance between events, no number of events that hold the failures of a day, and no test with
another chi had been computed in this repository.

Q1, setup. The 1,000,000 direct runs of every hour of days 3 and 4 without action, at the threshold of the hour whose risk is nearest to 1e-4, as in
random_accurate_runs.py. An hour with a risk below 5e-5 there is left out of the sums, as in that script, and is printed alone. A failure is a loss
above the threshold for the larger loss of the two collapse rules.
Parts of the variance. Let p_f be the probability of a failure given event f, R = sum mu_f p_f, n the number of runs, and N_f the number of failures
that start with f. The second moment M2 = sum mu_f p_f^2 has the unbiased estimate sum N_f (N_f - 1)/(n (n - 1) mu_f). The relative variance of one
direct run is (1 - R)/R, and its part between events is M2/R^2 - 1. The share of an hour is the second number divided by the first one, and the share
of a day is the sum of the parts over the hours divided by the sum of the totals. R is estimated by k/n from the k failures. With about 100 failures at an hour, this
makes the estimated share too low by about one fiftieth of its value on average, which is small against its interval. (The test of the intervals showed that
this is not so for the sum over the hours, see the stage unbiased.)
Routed estimators of random_accurate_runs_gains.py. The relative variance of one input is mean(1/r)/R - 1, with the mean over the direct failures. The
conditional mean given the event is again p_f, so the part between events is the same as for a direct run. Estimator B samples only above one level of
the score. Its R, N_f, and mean of 1/r use the failures above the level.
Events of the scores. The stored scores of the direct failures are not stored with their events. The inputs of the direct runs whose event had a failure
are therefore drawn again from their seeds and scored by the fast model, which is no run of the AC model. The failures are the runs with the
stored scores. The script stops if the events of these runs differ from the stored events of the failures. Where other runs have the same score, the failures
are assigned so that the stored numbers by event and by score hold. The direct share does not depend on this step.
Intervals. 4,000 resamples of the runs with Poisson numbers of copies, the same for all estimators. Pairs of a run with its own copies are left out
of N_f (N_f - 1), since they would count one failure as a repeated one, so the mean of the resampled second moment is its estimate. For an event with
few failures the resamples vary more than new runs would, so the intervals are rather too wide than too narrow. As a test, the failures of a day are taken as
the population (p_f = N_f/(n mu_f), at most 1), and the share of the intervals that contain its known value is printed for 300 new sets of runs. In the stage
quick, before the script was stored, the intervals contained the known shares of synthetic populations in 96% (sum over the hours) and 97% to 98% (single hours).
Events that hold the failures of a day. The smallest numbers of events that hold half and 90% of the failures, summed over the hours of a day at their
thresholds. These counts are too low, since the events are ranked by the same failures that are then counted. A second count is too high. The runs are
split at random into halves, the events are ranked by one half, and the count is the number of events that hold half (90%) of the failures of the other half
(median of 1,000 splits). The failures of events with a single failure, as a share of all, estimate the share of new failures that would start with an event
without a failure so far.
What the share means. An estimator can draw an event f from a mixture q and split the continuous inputs (forecast errors) into nested levels for this
event. One draw gives mu_f/q_f times an unbiased estimate of p_f. Its variance is the variance of (mu_f/q_f) p_f between the events plus the mean
variance given the event. More levels and more samples for an event lower the second part only. The first part is sum (mu_f p_f)^2/q_f - R^2, and it
vanishes only if q is proportional to mu_f p_f. With q = mu it is the part between events of a direct run. The share is then a limit for this method, since
its event draws cannot be fewer than those of direct sampling by more than a factor of 1/share, whatever is done within an event. In the other
direction, a stratification by event in proportion to mu removes only this part and lowers the number of runs by a factor of 1/(1 - share). Without the inputs
that start with no outage, which are half of all, both numbers are halved, and the share stays nearly the same.
Example of a mixture, as information. q = half of mu plus half of the shares of the events in the failures of the other test day. The part
sum (mu_f p_f)^2/q_f - R^2 is estimated with N_f (N_f - 1)/(n (n - 1)) for (mu_f p_f)^2, which is unbiased since q does not depend on the runs of the hour.

Stage unbiased, ADDED AFTER THE RESULTS HAD BEEN READ. The test of the intervals, which was set in advance, showed that the estimated share of a day is too low by
1.0 to 1.1 percentage points on average and that its 95% interval contains the known share in only 84% (day 3) and 82% (day 4) of 300 new sets of runs. The cause
is that the square and the inverse of k/n are biased, by the same sign at all hours. This stage repeats the shares with estimates whose means are right,
k (k - 1)/(n (n - 1)) for R^2 and (n + 1)/(k + 1) for 1/R, also in the resamples. It tests the intervals of the sum over the hours for both versions and
for all three estimators, with Poisson numbers of copies of the failures of a day as new sets of runs. It changes no other setting and writes no table.

Q2, setup. The functions and settings of the stage repeat of verified_actions_random_accurate_runs.py, that is, 2,000 synthetic tests at each hour in which the failures
of the 2,000,000 direct runs of the stage truth, with their scores, stand for the failures of the model, level 0.025/24, at most 30,000,000 inputs, and the
AC runs for one input of the archived tests. Only chi changes, to 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, and 0.60. The artificial block that starts the
stake rule of the test stays as it is. For every chi the script gives the probability that each hour is accepted, the number of hours with a probability of at
least 90%, the expected number of accepted hours, and the expected AC runs of the day, where a test without acceptance counts with 30,000,000 inputs.
The ranges next to the last two numbers hold 95% of 200 resamples with Poisson numbers of copies of the failures, with 200 tests each. A resample adds its
own noise to that of the estimated risks, so this range is no confidence interval and need not contain the number itself.
Largest chi from the direct runs. With the upper limit U of the risk of the accepted schedule from its 2,000,000 direct runs (exact, one-sided, level
0.025/24), the largest chi with U/(1 - chi) <= 1e-4 is 1 - U/1e-4. It is given for every hour, with its median and its minimum.

Limits. An hour has about 100 failures, and only events with two or more failures at the same hour add to the estimate of M2. The thresholds follow from the
same direct runs. The two days share the network, the outage model, and the trip thresholds. The synthetic tests of Q2 take the estimated
risks as the true ones, and no failure lies below the level there, so they tell how large a chi can be declared and not whether a declared chi is
right. Both models are prototypes that have not been compared with real cascades, and half of their inputs start with an outage, so every number is
one within this model.
Seeds: 20261411 (resamples, splits, and the test of the intervals), 20261412 (synthetic tests). The stage quick adds 1,000, and the stage unbiased uses the
entropies (20261411, 1) and (20261411, 1, day).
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
import verified_actions as A
import stratified_sampling_day as gd
import random_accurate_runs as R
import random_accurate_runs_missed as M
import verified_actions_random_accurate_runs as V                                # also sets the profile of day 4 in every worker
import random_accurate_runs_level as L

SEED_BOOT, SEED_TEST = 20261411, 20261412
N_BOOT, N_SPLIT, REPS, B_COVER = 4000, 1000, 300, 500
N_RESAMPLE, N_FEW = 200, 200                                          # resamples of the failures in Q2 and tests for each of them
CHIS, SURE, SHARES = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60), 0.9, (0.5, 0.9)
MU, NL = gd.mu_exact(186), 186


# ------------------------------------------------------------------ Q1: parts of the variance
def copies(rng, k, size):
    """Numbers of copies of k failures, first the failures themselves and then size resamples."""
    return np.concatenate([np.ones((1, k)), rng.poisson(1.0, (size, k))])


def parts(w, fam, inv, n, q=MU):
    """Relative variance of one input, between the events drawn from q and, for q = mu, in all. w: copies of the failures (rows: resamples), fam and inv:
    event and 1/r of every failure, n: number of runs. Pairs of a run with its own copies are left out."""
    o = np.argsort(fam, kind="stable")
    f, w = fam[o], w[:, o]
    at = np.flatnonzero(np.concatenate([[True], np.diff(f) > 0]))
    S, T = np.add.reduceat(w, at, axis=1), np.add.reduceat(w * w, at, axis=1)
    risk = np.maximum(w.sum(1), 0.5) / n
    between = ((S * S - T) / q[f[at]]).sum(1) / (n * (n - 1.0)) / risk ** 2 - 1
    return between, (w * inv[o]).sum(1) / n / risk ** 2 - 1


def q95(x, t="{:.1f}", c=1.0):
    return f"{t.format(c * x[0])} [{t.format(c * np.percentile(x[1:], 2.5))}, {t.format(c * np.percentile(x[1:], 97.5))}]"


def coverage(pf, n, rng):
    """Known shares of populations (p_f of every event by hour) and the shares of the 95% intervals that contain them."""
    risk, m2 = pf @ MU, (pf * pf) @ MU
    between, total = m2 / risk ** 2 - 1, (1 - risk) / risk
    true, hit, est = np.concatenate([between / total, [between.sum() / total.sum()]]), [], []
    for _ in range(REPS):
        X = np.zeros((len(pf) + 1, 2, 1 + B_COVER))
        for j, p in enumerate(pf):
            f = np.flatnonzero(p)
            fam = np.repeat(f, rng.binomial(n, MU[f] * p[f]))
            X[j] = parts(copies(rng, fam.size, B_COVER), fam, np.ones(fam.size), n)
        X[-1] = X[:-1].sum(0)
        s = X[:, 0] / X[:, 1]
        est.append(s[:, 0])
        hit.append((np.percentile(s[:, 1:], 2.5, axis=1) <= true) & (true <= np.percentile(s[:, 1:], 97.5, axis=1)))
    hit, est = np.mean(hit, 0), np.array(est)
    return (f"share of the population {100 * true[-1]:.1f}% for the sum over the hours; mean of the estimates of {REPS} new sets of runs {100 * est[:, -1].mean():.1f}%, their standard "
            f"deviation {100 * est[:, -1].std():.1f}%; the 95% interval contains the known share in {100 * hit[-1]:.0f}% of them, and at single hours in {100 * hit[:-1].min():.0f}% to "
            f"{100 * hit[:-1].max():.0f}% (mean {100 * hit[:-1].mean():.0f}%)")


# ------------------------------------------------------------------ events of the stored scores
def match(fam, p, events, scores):
    """Event and score of every failure, from the events fam and scores p of all runs drawn again. events: sorted events of the failures, scores: their stored
    scores in any order. Returns also the number of other runs with one of these scores. If there are any, the failures are numbers of runs for each pair of
    event and score that agree with the stored number of failures of every event and of every score."""
    s, level, want = np.unique(scores, return_inverse=True, return_counts=True)
    near = np.clip(np.searchsorted(s, p), 0, s.size - 1)
    near = np.where((near > 0) & (np.abs(s[near - 1] - p) < np.abs(s[near] - p)), near - 1, near)
    k = np.flatnonzero(np.abs(s[near] - p) <= 1e-9 * s[near])
    (f, c), num = np.unique(np.stack([fam[k], near[k]]).astype(np.int64), axis=1, return_counts=True)
    if k.size > events.size:
        u, need = np.unique(events, return_counts=True)
        x = linprog(np.zeros(f.size), A_eq=np.concatenate([(f == u[:, None]), (c == np.arange(s.size)[:, None])]).astype(float), b_eq=np.concatenate([need, want]),
                    bounds=np.stack([np.zeros(f.size), num], 1), method="highs").x
        num = np.rint(x).astype(int) if x is not None else num
    f, c = np.repeat(f, num), np.repeat(c, num)
    if not np.array_equal(np.sort(f), events) or not np.array_equal(np.bincount(c, minlength=s.size), want):
        raise SystemExit(f"the runs with the stored scores ({k.size}) do not give the stored failures ({events.size})")
    return f, s[c], k.size - events.size


def scored_events(pool, day, stored, use, seed, n_direct, scores):
    """Event and score of every direct failure by hour, from the inputs drawn again and the fast model, with the number of other runs that share one of these
    scores, and the number of scored runs."""
    events = {h: np.sort(stored[h]["fam"][np.maximum(stored[h]["u"], stored[h]["l"]) > use[h]]) for h in use}
    tasks = [(h, s, A.TASK, np.unique(events[h])) for h, sq in enumerate(np.random.SeedSequence(seed).spawn(24)) if h in use for s in sq.spawn(n_direct // A.TASK)]
    C = {h: ([], []) for h in use}
    for h, f, E in pool.imap(M.draw, tasks, chunksize=8):
        C[h][0].append(f); C[h][1].append(E)
    runs = {(day, h): dict(fam=np.concatenate(f), E=np.concatenate(E)) for h, (f, E) in C.items()}
    R.renew(pool, runs)
    model = R.load_model(R.MODEL)
    return {h: match(a["fam"], R.predict(model, a["X"], use[h]), events[h], np.asarray(scores[h])) for (_, h), a in runs.items()}, sum(a["fam"].size for a in runs.values())


# ------------------------------------------------------------------ Q1: events that hold the failures
def holders(c, share):
    """Smallest number of events that hold a share of the failures c, counted in the given order."""
    s = np.cumsum(c)
    return int(np.searchsorted(s, share * s[-1] - 1e-9)) + 1


def halves(fam, rng):
    """Events ranked by the failures of one random half of the runs that hold the SHARES of the failures of the other half (inf if the events with a failure in
    the first half do not hold them), and the share of these failures that start with an event without a failure in the first half."""
    j = np.unique(fam, return_inverse=True)[1]
    out = np.zeros((N_SPLIT, len(SHARES) + 1))
    for i in range(N_SPLIT):
        a = rng.random(j.size) < 0.5
        x, y = np.bincount(j[a], minlength=j.max() + 1), np.bincount(j[~a], minlength=j.max() + 1)
        y, seen = y[np.lexsort((rng.random(x.size), -x))], int((x > 0).sum())
        got = y[:seen].sum() / y.sum()
        out[i] = [holders(y, s) if got >= s else np.inf for s in SHARES] + [1 - got]
    return out


def outages(fam):
    """Failures that start with no, one, and two line outages."""
    return np.array([(fam == 0).sum(), ((fam > 0) & (fam <= NL)).sum(), (fam > NL).sum()])


def events_of_a_day(H, rng, say):
    fam = np.concatenate([H[h]["fam"] for h in H])
    k, c = outages(fam), np.sort(np.unique(fam, return_counts=True)[1])[::-1]
    share = lambda x: "{} of {}, {:.1f}% [{:.1f}, {:.1f}]".format(x, fam.size, 100 * x / fam.size, *(100 * v for v in A.interval(int(x), fam.size)))
    say(f"    failures that start with one line outage {share(k[1])}, with two {share(k[2])}, with none {k[0]}")
    z = halves(fam, rng)
    med = [np.median(z[:, i]) for i in range(len(SHARES))]
    say(f"    events with a failure {c.size} of {MU.size}; the fewest events that hold half of the {fam.size} failures of the day {holders(c, 0.5)}, 90% of them {holders(c, 0.9)} (both too low, since the "
        f"same failures rank the events)")
    say("    events ranked by one half of the runs that hold the same share of the failures of the other half (too high), median of " + f"{N_SPLIT} splits " + " and ".join(
        f"{m:.0f}" if np.isfinite(m) else "not reached" for m in med) + f" for half and 90%; not reached in {100 * np.isinf(z[:, 0]).mean():.0f}% and {100 * np.isinf(z[:, 1]).mean():.0f}% of the splits; "
        f"failures of one half whose event has none in the other half {100 * z[:, 2].mean():.1f}%; failures of events with a single failure {int((c == 1).sum())}, {100 * (c == 1).sum() / fam.size:.1f}% of all")


def prepare(procs, say):
    """Events, scores, and levels of the direct failures of both days by hour."""
    days = {}
    for d in (3, 4):
        before, sched, P, _, seed, n = L.load_day(d)
        use, left = R.thresholds(before)
        p, _ = gd.load(os.path.join(L.BUILD, f"p_{d}.pkl"))
        with get_context("spawn").Pool(procs, M.start, (d, {(h, 0): sched[h, 0] for h in range(24)})) as pool:
            F, scored = scored_events(pool, d, before, use, seed, n, p)
        H = {}
        for h, (f, x, _) in F.items():
            e = L.level(P[h], L.MAIN)[0]
            # m and m_up: share of the inputs that the routed runs sent to the AC model, in all and above the level e
            H[h] = dict(fam=f, p=x, e=e, m=P[h]["r"].size / P[h]["n"], m_up=(P[h]["p"] >= e).sum() / P[h]["n"])
        days[d] = dict(n=n, left=left, before=before, use=use, H=H)
        say(f"day {d}, {scored} inputs drawn again and scored by the fast model; the runs with the stored scores have the events of the {sum(v[0].size for v in F.values())} stored failures; other runs with "
            f"one of these scores {sum(v[2] for v in F.values())}")
    return days


def question_1(procs, say, rows):
    rng, days, total = np.random.default_rng(SEED_BOOT), prepare(procs, say), 0.0
    for d, D in days.items():
        H, n, o = D["H"], D["n"], days[7 - d]["H"]
        other = np.concatenate([v["fam"] for v in o.values()])
        q = 0.5 * MU + 0.5 * np.bincount(other, minlength=MU.size) / other.size
        say("-" * 100)
        say(f"day {d}, {len(H)} hours, {n} direct runs each; share of the relative variance of one input that lies between the {MU.size} initiating events [95% interval]")
        X, runs = {}, np.zeros(2)
        for h, v in H.items():
            w, r, up = copies(rng, v["fam"].size, N_BOOT), R.rates(v["p"], R.C_RATE, R.R_MIN), v["p"] >= v["e"]
            one = np.ones(r.size)
            # direct between and in all, A in all, B between and in all, between with the mixture q
            x = X[h] = np.array([*parts(w, v["fam"], one, n), parts(w, v["fam"], 1 / r, n)[1], *parts(w[:, up], v["fam"][up], 1 / r[up], n), parts(w, v["fam"], one, n, q)[0]])
            runs += 100 * x[2, 0] * v["m"] + 1, 100 * x[4, 0] * v["m_up"] + 1
            f, N = np.unique(v["fam"], return_counts=True)
            k, M2 = outages(v["fam"]), N * (N - 1) / MU[f]
            s = [x[0] / x[1], x[0] / x[2], x[3] / x[4]]
            say(f"  {h:2d} h  above {D['use'][h]:.0f} MWh, {r.size} failures ({k[1]} with one outage, {k[2]} with two) of {N.size} events, {(N > 1).sum()} events with two or more, at most {N.max()}; largest part of one event in M2 {M2.max() / max(M2.sum(), 1e-9):.2f}; direct "
                f"{q95(s[0], c=100)}%, A {q95(s[1], c=100)}%, B {q95(s[2], c=100)}%; event draws for a 10% coefficient of variation without any variance within events {100 * x[0, 0]:.3g}, direct runs {100 * x[1, 0]:.3g}")
            rows.append([d, h, D["use"][h], r.size / n, r.size, N.size, k[1], k[2], x[0, 0], x[1, 0]] + [y for z in s for y in (z[0], *np.percentile(z[1:], [2.5, 97.5]))])
        S = sum(X.values())
        show(d, S, [X[h] for h in H], list(H), say)
        say(f"    AC runs of the routed estimators for a 10% coefficient of variation from the same failures, A {runs[0]:.4e}, B {runs[1]:.4e} (as in random_accurate_runs_gains.py)")
        for h, l, k in D["left"]:
            B = D["before"][h]
            f = B["fam"][np.maximum(B["u"], B["l"]) > l].astype(np.int64)
            x = parts(copies(rng, f.size, N_BOOT), f, np.ones(f.size), n)
            say(f"    {h} h, left out of the sums, above {l:.0f} MWh, {k} failures, direct {q95(x[0] / x[1], c=100)}%")
        events_of_a_day(H, rng, say)
        s = [S[0] / S[1], S[0] / S[2], S[3] / S[4]]
        fam = np.concatenate([v["fam"] for v in H.values()])
        rows.append([d, 24, 0, fam.size / n, fam.size, np.unique(fam).size, *outages(fam)[1:], S[0, 0], S[1, 0]] + [y for z in s for y in (z[0], *np.percentile(z[1:], [2.5, 97.5]))])
        total = total + S
    say("-" * 100)
    show("3 and 4 together", total, None, None, say)
    for d, D in days.items():
        pf = np.array([np.minimum(np.bincount(v["fam"], minlength=MU.size) / (D["n"] * MU), 1.0) for v in D["H"].values()])
        say(f"test of the intervals with the failures of day {d} as the population, direct runs, " + coverage(pf, D["n"], np.random.default_rng([SEED_BOOT, d])))


def show(d, S, by, hours, say):
    if by is not None:
        s = np.array([[x[0, 0] / x[1, 0], x[0, 0] / x[2, 0], x[3, 0] / x[4, 0]] for x in by])
        for j, k in enumerate(("direct", "A", "B")):
            say(f"    by hour, {k} {100 * s[:, j].min():.1f}% ({hours[int(s[:, j].argmin())]} h) to {100 * s[:, j].max():.1f}% ({hours[int(s[:, j].argmax())]} h), median {100 * np.median(s[:, j]):.1f}%")
    say(f"  day {d}, sum over the hours, share between events, direct {q95(S[0] / S[1], c=100)}%, A {q95(S[0] / S[2], c=100)}%, B {q95(S[3] / S[4], c=100)}%")
    say(f"    largest factor by which nested levels within events drawn from their own distribution can lower the number of draws {q95(S[1] / S[0])}; factor of a stratification by event in proportion to mu "
        f"{q95(S[1] / (S[1] - S[0]), '{:.2f}')}")
    say(f"    part between events for q of half mu and half the failures of the other day, relative to the variance of one direct run {q95(S[5] / S[1], '{:.2f}', 100)}%, relative to the part with q = mu {q95(S[5] / S[0], '{:.3f}')}")


# ------------------------------------------------------------------ stage unbiased, added after the results had been read
def pairs(w, fam, inv, n):
    """As parts for q = mu, with R^2 from the pairs of different failures and 1/R from (n + 1)/(k + 1), whose means are R^2 and 1/R."""
    o = np.argsort(fam, kind="stable")
    f, w = fam[o], w[:, o]
    at = np.flatnonzero(np.concatenate([[True], np.diff(f) > 0]))
    S, T, k = np.add.reduceat(w, at, axis=1), np.add.reduceat(w * w, at, axis=1), w.sum(1)
    between = ((S * S - T) / MU[f[at]]).sum(1) / np.maximum(k * k - T.sum(1), 1.0) - 1
    return between, (w * inv[o]).sum(1) / np.maximum(k, 0.5) * (n + 1.0) / (k + 1.0) - 1


def three(rule, w, fam, inv, up, n):
    """Part between events and total of a direct run, total of A, part between events and total of B, with the rule parts or pairs."""
    return np.array([*rule(w, fam, np.ones(inv.size), n), rule(w, fam, inv, n)[1], *rule(w[:, up], fam[up], inv[up], n)])


def ratios(S):
    return np.array([S[0] / S[1], S[0] / S[2], S[3] / S[4]])


def cover_task(a):
    """New sets of runs whose failures are Poisson numbers of copies of the failures of a day. Returns for both rules and the three estimators the share summed
    over the hours and whether its 95% interval contains the known one."""
    C, n, reps, ss = a
    rng, out = np.random.default_rng(ss), np.zeros((reps, 2, 3, 2))
    true = 0.0
    for fam, inv, up in C:                                            # every pair of copies counts here, since the failures are the population
        m2 = [(np.bincount(f) ** 2 / MU[:f.max() + 1]).sum() / f.size ** 2 - 1 for f in (fam, fam[up])]
        true = true + np.array([m2[0], n / fam.size - 1, inv.sum() * n / fam.size ** 2 - 1, m2[1], inv[up].sum() * n / up.sum() ** 2 - 1])
    true = ratios(true)
    for i in range(reps):
        S = np.zeros((2, 5, 1 + B_COVER))
        for fam, inv, up in C:
            j = np.repeat(np.arange(fam.size), rng.poisson(1.0, fam.size))
            w = copies(rng, j.size, B_COVER)
            for k, rule in enumerate((parts, pairs)):
                S[k] += three(rule, w, fam[j], inv[j], up[j], n)
        for k in (0, 1):
            x = ratios(S[k])
            out[i, k] = np.stack([x[:, 0], (np.percentile(x[:, 1:], 2.5, axis=1) <= true) & (true <= np.percentile(x[:, 1:], 97.5, axis=1))], 1)
    return true, out


def unbiased(procs, say):
    rng, days, total, jobs = np.random.default_rng([SEED_BOOT, 1]), prepare(procs, say), 0.0, []
    for d, D in days.items():
        C, S, by = [], 0.0, []
        for h, v in D["H"].items():
            C.append((v["fam"], 1 / R.rates(v["p"], R.C_RATE, R.R_MIN), v["p"] >= v["e"]))
            x = three(pairs, copies(rng, v["fam"].size, N_BOOT), *C[-1], D["n"])
            S = S + x
            by.append(100 * x[0, 0] / x[1, 0])
        total = total + S
        jobs += [(C, D["n"], REPS // 10, ss) for ss in np.random.SeedSequence([SEED_BOOT, 1, d]).spawn(10)]
        H = list(D["H"])
        show_unbiased(f"day {d}", S, say)
        say(f"    direct by hour {min(by):.1f}% ({H[int(np.argmin(by))]} h) to {max(by):.1f}% ({H[int(np.argmax(by))]} h), median {np.median(by):.1f}%")
    show_unbiased("both days", total, say)
    with get_context("spawn").Pool(procs) as pool:
        res = pool.map(cover_task, jobs, chunksize=1)
    for i, d in enumerate(days):
        true, x = res[10 * i][0], np.concatenate([r[1] for r in res[10 * i:10 * i + 10]])
        for k, name in enumerate(("R from k/n, as set in advance", "without the bias")):
            say(f"test of the intervals, day {d}, {len(x)} new sets of runs, {name}: " + ", ".join(f"{e} known share {100 * true[j]:.1f}%, mean of the estimates {100 * x[:, k, j, 0].mean():.1f}%, interval contains it in "
                f"{100 * x[:, k, j, 1].mean():.0f}%" for j, e in enumerate(("direct", "A", "B"))))


def show_unbiased(name, S, say):
    x = ratios(S)
    say(f"{name}, sum over the hours, share between events without the bias, direct {q95(x[0], c=100)}%, A {q95(x[1], c=100)}%, B {q95(x[2], c=100)}%; 1/share for direct sampling {q95(1 / x[0], '{:.2f}')}")


# ------------------------------------------------------------------ Q2: share of missed failures
def chi_task(a):
    """Synthetic tests of one hour with the declared share chi, as in V.repeat_task. r: probabilities of an AC run of the direct failures, c: numbers of their copies.
    Returns the inputs of every test (inf without acceptance) for the failures themselves (i = 0), and the share of accepted tests and the mean inputs for a resample."""
    h, j, i, r, c, n, n_seq, ss = a
    V.CHI = CHIS[j]
    y = (r > 0) & (c > 0)
    f = V.routed_sequences(1 / r[y], c[y] * r[y] / n, n_seq, np.random.default_rng(ss))[:, 1]
    return h, j, i, f if i == 0 else (np.isfinite(f).mean(), np.where(np.isfinite(f), f, V.N_STOP).mean())


def synthetic(r, n, procs, seed, size):
    """Inputs of the tests by hour, chi, and sequence, and the share of accepted tests and the mean inputs by hour, chi, and resample of the failures."""
    F, G, jobs = np.zeros((len(r), len(CHIS), V.N_SEQ)), np.zeros((2, len(r), len(CHIS), size)), []
    for (h, x), sq in zip(enumerate(r), np.random.SeedSequence(seed).spawn(len(r))):
        a, b = sq.spawn(2)
        C = np.random.default_rng(a).poisson(1.0, (size, x.size))     # the same resamples for every chi
        for j, u in enumerate(b.spawn(len(CHIS))):
            jobs += [(h, j, i, x, C[i - 1] if i else np.ones(x.size, int), n, N_FEW if i else V.N_SEQ, ss) for i, ss in enumerate(u.spawn(1 + size))]
    with get_context("spawn").Pool(procs) as pool:
        for h, j, i, f in pool.imap_unordered(chi_task, jobs, chunksize=4):
            if i == 0:
                F[h, j] = f
            else:
                G[:, h, j, i - 1] = f
    return F, G


def question_2(procs, say):
    """Columns of the table for day 3 (24 hours and their sum)."""
    build = os.path.join(HERE, "build", "day_ac_routing_verify")
    lev, (p, _), data = (gd.load(os.path.join(build, k + ".pkl")) for k in ("levels", "missed", "test"))
    hours = list(range(24))
    per = np.array([sum(len(b["r"]) for b in data[h]) / sum(b["n"] for b in data[h]) for h in hours])     # AC runs for one input, as in the stage repeat
    r = [V.rule(p[h], (V.C_RATE, lev[h][0]), V.R_LOW) for h in hours]
    F, G = synthetic(r, A.N_TRUTH, procs, SEED_TEST, N_RESAMPLE)
    ok = np.isfinite(F)
    prob, Q = ok.mean(2), np.where(ok, F, V.N_STOP).mean(2) * per[:, None]
    k = np.array([len(p[h]) for h in hours])
    U = stats.beta.ppf(1 - V.DELTA / 24, k + 1, A.N_TRUTH - k)
    most = 1 - U / V.EPS
    hours_, runs_ = G[0].sum(0), (G[1] * per[:, None, None]).sum(0)      # by chi and resample
    say(f"{V.N_SEQ} synthetic tests at each hour, stake needed {24 / V.DELTA:.0f}, at most {V.N_STOP} inputs; {sum(int((x == 0).sum()) for x in r)} of the {k.sum()} direct failures lie below the level; in brackets the range of 95% of {N_RESAMPLE} resamples of the failures")
    for j, c in enumerate(CHIS):
        say(f"  chi {c:.2f}  hours accepted with a probability of at least {100 * SURE:.0f}% {int((prob[:, j] >= SURE).sum())} of 24, expected number of accepted hours {q95(np.concatenate([[prob[:, j].sum()], hours_[j]]), '{:.2f}')}, probability of all 24 "
            f"{ok[:, j].all(0).mean():.3f}, expected AC runs of the day {q95(np.concatenate([[Q[:, j].sum()], runs_[j]]), '{:.0f}')} ({Q[:, j].sum() / Q[:, CHIS.index(0.10)].sum():.2f} times those for chi = 0.10)")
        say("            by hour " + ", ".join(f"{h} h {prob[h, j]:.3f}" for h in hours))
    say("largest chi for which the upper limit of the risk from the 2,000,000 direct runs, divided by 1 - chi, is at most 1e-4 (exact, one-sided, level 0.025/24), by hour with the failures and the upper limit")
    say("    " + ", ".join(f"{h} h {most[h]:.3f} ({k[h]}, {U[h]:.2e})" for h in hours))
    o = np.argsort(most)
    say(f"    median {np.median(most):.3f}, minimum {most.min():.3f} at {o[0]} h, second lowest {most[o[1]]:.3f} at {o[1]} h, maximum {most.max():.3f} at {o[-1]} h; hours with at least " +
        ", ".join(f"{c:.2f} {int((most >= c).sum())}" for c in CHIS))
    T = np.column_stack([prob, Q, k / A.N_TRUTH, U, most])
    return np.vstack([T, np.concatenate([prob.sum(0), Q.sum(0), [k.sum() / A.N_TRUTH, np.nan, np.nan]])])


# ------------------------------------------------------------------ test of the code without any stored failure
def quick(procs, say):
    rng, n = np.random.default_rng(SEED_BOOT + 1000), 10 ** 6
    pf = np.zeros((4, MU.size))
    for x in pf:                                                      # populations with known p_f, a risk of 1e-4, and few or many events
        x[rng.choice(np.arange(1, MU.size), 400, replace=False)] = rng.beta(0.2, 2.0, 400)
        x[1:NL + 1] *= 0.02
        x *= min(1e-4 / (x @ MU), 1 / x.max())
    say(f"populations with known p_f, risks {', '.join(f'{v:.2e}' for v in pf @ MU)}, " + coverage(pf, n, rng))
    sched = gd.load(os.path.join(HERE, "build", "day_ac", "schedules.pkl"))
    use, n, seed = {3: 500.0, 14: 1000.0}, 50000, SEED_BOOT + 1000
    with get_context("spawn").Pool(procs, M.start, (3, {(h, 0): sched[h, 0] for h in range(24)})) as pool:
        stored, scores, want = {}, {}, {}
        for h, sq in enumerate(np.random.SeedSequence(seed).spawn(24)):
            if h in use:                                              # pseudo-failures, a random half of the runs of some events with a score in the top tenth
                z = pool.map(M.draw, [(h, s, A.TASK, np.arange(1, 400)) for s in sq.spawn(n // A.TASK)])
                a = {(3, h): dict(fam=np.concatenate([x[1] for x in z]), E=np.concatenate([x[2] for x in z]))}
                R.renew(pool, a)
                f, p = a[3, h]["fam"], R.predict(R.load_model(R.MODEL), a[3, h]["X"], use[h])
                b = rng.permutation(np.flatnonzero((rng.random(f.size) < 0.5) & (p > np.quantile(p, 0.9))))
                scores[h], want[h] = np.sort(p[b]), np.sort(f[b] + 1j * p[b])
                stored[h] = dict(fam=f[b].astype(np.int32), u=np.full(b.size, 1e4), l=np.zeros(b.size))
        got, k = scored_events(pool, 3, stored, use, seed, n, scores)
    say(f"events of {sum(v.size for v in want.values())} pseudo-failures among {k} runs found from their scores, {sum(v[2] for v in got.values())} other runs with one of these scores; failures with another "
        f"pair of event and score {sum(int((~np.isclose(np.sort(got[h][0] + 1j * got[h][1]), want[h], rtol=1e-9)).sum()) for h in use)}")
    z = halves(np.repeat(np.arange(40), np.arange(1, 41)), rng)
    say(f"events with 1 to 40 failures, fewest for half and 90% {holders(np.arange(40, 0, -1), 0.5)} and {holders(np.arange(40, 0, -1), 0.9)}, from halves {np.median(z[:, 0]):.0f} and {np.median(z[:, 1]):.0f}")
    r = [np.clip(rng.lognormal(-1.0, 1.0, k), 0.1, 1.0) for k in (60, 100, 150)]
    t0 = time.time()
    F, G = synthetic(r, A.N_TRUTH, procs, SEED_TEST + 1000, 20)
    say("synthetic tests with 60, 100, and 150 failures in 2,000,000 runs, probability of acceptance by chi " + "; ".join(" ".join(f"{v:.3f}" for v in x) for x in np.isfinite(F).mean(2)))
    say("    mean over 20 resamples of the failures " + "; ".join(" ".join(f"{v:.3f}" for v in x) for x in G[0].mean(2)) + f"; {time.time() - t0:.0f} s")
    f = V.repeat_task((0, 0, r[2], np.ones(150, int), A.N_TRUTH, V.N_SEQ, np.random.SeedSequence(5)))[2]
    say(f"    150 failures and chi = {V.CHI:.2f} with the function of the stage repeat {np.isfinite(f).mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--stage", default="all", choices=["all", "quick", "unbiased"])
    args = ap.parse_args()
    t0, say, rows = time.time(), lambda t: print(t, flush=True), []
    say("=" * 100)
    say(f"Parts of the variance between initiating events and tolerated share of missed failures, stage {args.stage}" + time.strftime(", started %Y-%m-%d %H:%M"))
    if args.stage == "quick":
        quick(args.procs, say)
    elif args.stage == "unbiased":
        unbiased(args.procs, say)
    else:
        say("Q1. Variance between initiating events, schedule without action; A random routing of all inputs, B with one level of the score")
        question_1(args.procs, say, rows)
        say("=" * 100)
        say("Q2. Declared share of missed failures in the 24 verifications of day 3")
        T = question_2(args.procs, say)
        have = {(x[0], x[1]): x[2:] for x in rows}
        out = [[d, h, *have.get((d, h), [np.nan] * 17), *(T[h] if d == 3 else np.full(T.shape[1], np.nan))] for d in (3, 4) for h in range(25)]   # h = 24 is the sum over the hours
        gd.write_table(folders.table("ac_model_studies", "day_ac_parts_and_share.dat"), ["day", "h", "threshold", "risk", "failures", "events", "one_outage", "two_outages", "between", "total"]
                       + [f"{k}{e}" for k in ("share_direct", "share_A", "share_B") for e in ("", "_lo", "_hi")] + [f"accept_{round(100 * c):02d}" for c in CHIS]
                       + [f"runs_{round(100 * c):02d}" for c in CHIS] + ["risk_action", "upper_action", "chi_max"], out)
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
