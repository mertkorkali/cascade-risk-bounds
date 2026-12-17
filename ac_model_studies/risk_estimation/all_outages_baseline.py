#!/usr/bin/env python3
"""AC runs needed to simulate every outage of one or two branches, compared with random accurate runs that learn during the day (IEEE 118-bus
system, AC model, days 7 and 8, schedule without action).

Run:   python3 -I ac_model_studies/risk_estimation/all_outages_baseline.py [--stage STAGE] [--procs 4]
  --stage stored     baseline with equal runs, calculated from the stored direct runs, and its processor time
  --stage runs       new AC runs of every outage, as a test of the numbers from the direct runs
  --stage learning   baselines that learn where to spend their runs, calculated from the stored direct runs, and their processor time
  --stage tables     tables/ac_model_studies/day78_ac_all_outages.dat, from the results of the other three stages
Without --stage, the four stages run in this order. The script needs dl/case118.m, the stored stages of random_accurate_runs_adaptive.py with its
table day78_ac_adaptive.dat, and the training runs of random_accurate_runs_small_set.py in build/day_ac_routing_small/. The first three stages store
their results in build/day_ac_all_outages/. New AC runs and baselines that learn are not calculated again if they are stored there. Only the stage
runs uses more than one process. numpy and scipy only.

Question. In these studies, a cascade starts with at most two branches out. One could therefore simulate each of the 17,391 outages, 186 single
branches and 17,205 pairs, with random forecast errors and weight the results with the probabilities of the outages. How many AC runs does this
baseline need for the accuracy that the chains of random_accurate_runs_adaptive.py reached at the 45 hours of days 7 and 8, and how many for a 10%
coefficient of variation at every hour? How many if it learns where to spend its runs?

Baseline. Outage i has the probability w_i in the model, 0.25/186 for a single branch and 0.25/17,205 for a pair. Its failure probability p_i is the
probability of a loss above the threshold of the hour, for the larger loss of the two collapse rules. With m_i runs of outage i, the sum of w_i times
the share of failures in these runs is an estimate of the risk without a bias, with the variance sum_i w_i^2 p_i (1 - p_i) / m_i (stratified sampling
with every outage as a stratum). Inputs without an outage get no run, since none of them failed in the direct runs of the 45 hours.
  Equal runs. All pairs get the same number of runs, and so do all single branches. The split between the two groups is the best one for each hour. It
  is known only afterwards, which favors the baseline. The number of runs times the variance is then (sum_g sqrt(N_g S_g))^2, with the N_g outages of
  group g and their sum S_g of w_i^2 p_i (1 - p_i).
  Learning. The runs of outage i are proportional to w_i sqrt(p_i (1 - p_i)), the best choice, with p_i replaced by (failures + alpha) / (runs + beta)
  from earlier runs of this outage. alpha and beta keep this value above zero for an outage without a failure so far. If the planned number is below
  one, the outage gets one run with this probability, and the run counts with the inverse of the probability.
    Own runs only, all of them counted. An hour starts with one run of every outage, or with 3,000 planned runs in all. The number of runs then
    doubles from stage to stage. Before every stage, the runs are planned again from all runs that the baseline has made at this hour and at the
    earlier hours of the day, the latter with a weight that falls by the factor decay from hour to hour. alpha is multiplied by the geometric mean
    of (O + b) / (E + b) over the branches of the outage, with the failures O met while the branch was out and the number E that the mean failure
    probabilities of the two groups predict for the same runs. A failure thus raises the runs of the other outages of the same branches. The hour
    ends when the variance reaches the aim, as if this moment were known.
    Free knowledge, not counted. The earlier runs are the direct runs of the other hours of the day, or these and a random half of the direct runs of
    the hour itself with 20 times their weight, with or without at least one run of every outage.

Steps
1. Stage stored. S_g is estimated from the 2,000,000 direct runs of each hour in two ways, both without a bias. The main form uses the k_i failures
   among the n_i direct runs of outage i. The n_i are counted by drawing the inputs of all direct runs again from their seeds. The second form uses
   the failures alone, with k_i / n for w_i p_i and k_i (k_i - 1) / n^2 for its square, where n is the number of all direct runs of the hour. The
   variance V of a chain at every hour follows from the direct failures as in random_accurate_runs_adaptive.py (item 3 there). The baseline and
   direct sampling get the runs that they need for the same V. All ratios to the chains count all AC runs that a chain made, with one run for the
   base case of every hour, and the 20,935 training runs once. For the 10% coefficient of variation, the number of inputs of the chains is taken as
   known in advance (runs_10_chains in the table of that script). The stricter count (item 4 there) is printed as well. It charges a chain that
   missed this accuracy with the further runs that it would need and gives no credit for a higher accuracy. The 95% interval of x is from x^2/b to
   x^2/a, with a and b the 2.5% and 97.5% points of 4,000 resamples, or the 1% and 99% points where the chains take part, as in that script. The
   resamples draw the direct runs of every outage again (second form: Poisson counts of the failures) and, with them, the 4 chains.
2. Stage runs. First, 5,000 stored direct runs of each of the 24 hours are repeated from their seeds, as a test of the setup. Then every pair gets
   2 new runs and every single branch 20 at each of the 45 hours, 38,130 an hour, with new random forecast errors. If the new and the direct runs have
   the same failure probabilities, the new failures of an outage follow a hypergeometric distribution, given its failures in both, whatever the
   probability is. The distribution of their sum over the outages follows by convolution. The p-value is twice the smaller tail. The variance within
   the pairs is compared too, as the sum over the hours of S_g / q^2 with the risk q of the direct runs. The first version of this script had set
   two other comparisons, which are printed as well. One is the sum of the risks. The other is the number of AC runs for a 10% coefficient of
   variation from the new runs alone, which is too low on average, since it contains the square root of a variance from few failures.
3. Stage learning. For the baselines that use their own runs, the direct runs of an hour are divided at random into two halves. One gives the outcomes
   of the runs that the baseline makes. Runs of an outage beyond its number in this half are counted, but nothing is learned from them. The other half
   gives the variance. The numbers are means over 80 divisions. Their intervals are 1.96 standard deviations of the logarithm over 240 resamples of
   the direct runs and the chains, without the part that comes from the division. With free knowledge, the variance comes from all direct runs of the
   hour or from the other half (40 divisions), and the intervals are those of step 1 with the 2.5% and 97.5% points (1,000 resamples).
   The settings of a day are the best ones of the other day, in a second set of 81 combinations after a first one of 108 (36 without b). Those for the
   direct runs of the other hours come from 20 combinations in the same way, and those with half of the direct runs of the hour itself were not
   varied. These searches are not part of the repository.
4. Processor time, at the accuracy of the chains. The AC runs of the baseline with equal runs take the mean time of a run with one or two branches
   out at the same hour. It comes from the AC runs of the chains, each with the inverse of its probability as its weight. The AC runs of the
   baselines that use their own runs take the mean time of a run of the same outage. It is estimated without a bias from the AC runs of the chains with
   this outage, as the sum of their seconds over their probabilities, divided by the expected number of inputs with this outage. The weighted mean of
   these few runs would be too high, since the chains choose inputs whose runs are long. A second ratio counts the AC runs alone, as with a much slower
   AC model.

Columns of the table: threshold in MWh, risk from the main form of step 1, direct failures with one and two branches out, AC runs of the baseline
with equal runs for a 10% coefficient of variation (runs_10, and its parts for single branches and pairs) and for the accuracy of the chains, AC runs
made by a chain, the same two numbers for the baselines that learn from their own runs (learning: first stage with one run of every outage,
learning_3000: with 3,000 runs), and the failures of the new AC runs with the number expected from the direct runs.

What was known before. All results of random_accurate_runs_adaptive.py were known, so this script sets no rules for an outcome. Its first version,
which had the second form of step 1 alone, gave 5.8 for direct sampling over the baseline with equal runs and 29 for this baseline over the chains, at
a 10% coefficient of variation. It was stored with this result before the new AC runs were made. A first start of these runs had used a wrong load
profile, since the script did not set those of days 7 and 8. It gave 1,699 failures on day 7, where about 300 were expected. Nothing of it is used, and
the repetition of direct runs at the start of step 2 was added then. The main form, the intervals, and step 3 were taken over from a second
calculation with separate code, which was made after these runs. The stricter count and the processor time of the baselines that use their own runs
were added last.

Limits. No number of runs of a baseline is measured. All of them are calculated from the 9,234 direct failures. The baseline with equal runs does not
learn, so its number of runs is not the least that simulating every outage needs. A baseline that learns needs far fewer. Its learning is one design,
its settings were chosen on the same two days, and the small bias of an estimate whose plan depends on its own runs is left out. In simulated tests
with known failure probabilities, its numbers of runs came out 2.5% to 5% too low, and 19% too low in a harsher test with rare failures spread over
more outages, which does not resemble the data. The coverage of its intervals was not tested. The planned numbers of runs are not rounded to whole
numbers, which makes its numbers about 1% too low. The square root of the few failures of single branches makes the numbers for equal runs up to 5%
too low. A factor in AC runs is no factor in processor time, since the AC runs of the chains take longer and the chains also need fast runs and fits.
The chains and the baselines plan for few AC runs and not for little processor time. All processor times were measured with many processes at work and
are rough. The comparison holds for one system, two days, at most two branches out at the start, the outage probabilities of the model, and risks near
1e-4.
Seeds: 20261751 (new AC runs, with the day and the hour), 20261214 (resamples of the stage stored), 20261215 (stage learning).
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
import stratified_sampling_day as gd
import verified_actions as A
import random_accurate_runs_small_set as S
import random_accurate_runs_adaptive as ADP                            # also sets the load profiles of days 7 and 8, here and in every worker

DAYS, N, CV, NL, NF, W, LINE, GROUP = ADP.TEST, ADP.N_DIRECT, ADP.CV, ADP.NL, ADP.NF, ADP.MU, ADP.LINE, ADP.SIZE    # W: probability, LINE: branches, GROUP: number of branches of every outage (0: none)
SIZE, NEW = np.array([NL, NF - 1 - NL]), np.array([0, 20, 2])           # outages of the two groups; new AC runs of an outage by group
SEED_RUNS, SEED_STORED, SEED_LEARN, N_BOOT, N_LEARN = 20261751, 20261214, 20261215, 4000, 1000
AIMS = dict(ten="10% coefficient of variation", same="accuracy of the chains")
# settings of the baselines that learn: alpha of a single branch, alpha of a pair, beta, decay, b (None: alpha is not changed by the failures of other outages)
FREE, HALF = {7: (1e-2, 1e-2, 1.0, 1.0, None), 8: (1e-3, 1e-2, 1.0, 1.0, None)}, (1e-2, 1e-2, 1.0, 1.0, None)
OWN = {("every outage", "b"): {7: (1e-4, 3e-3, 1.0, 0.4, 0.02), 8: (1e-3, 1e-2, 1.0, 0.6, 0.02)}, ("every outage", "no b"): {7: (1e-3, 1e-3, 1.0, 0.7, None), 8: (1e-3, 1e-3, 1.0, 0.7, None)},
       ("3,000 runs", "b"): {7: (1e-3, 1e-2, 1.0, 0.8, 0.05), 8: (1e-3, 3e-3, 1.0, 0.6, 0.02)}, ("3,000 runs", "no b"): {7: (1e-3, 3e-3, 1.0, 1.0, None), 8: (1e-3, 1e-3, 0.3, 0.7, None)}}
path = lambda name: os.path.join(HERE, "build", "day_ac_all_outages", name + ".pkl")
say = lambda t: print(t, flush=True)


# ------------------------------------------------------------------ stored runs
def hours():
    """The rows of the table of random_accurate_runs_adaptive.py, one for each of the 45 hours."""
    names, *rows = [x.split() for x in open(folders.table("ac_model_studies", "day78_ac_adaptive.dat"))]
    return [dict(zip(names, map(float, r))) for r in rows]


def gather(d, rows):
    """For each hour of day d: direct runs (n) and failures (k) of every outage; for the variance of the chains, the outage of every direct failure (fam), the sum over the parts of PART^2 / (inputs x probability) for
    each chain (u), and the same sum without the probability (unit); AC runs made by each chain; mean processor time of a chain (AC runs, fast runs, fits), of a direct run, of an AC run with one and two branches out (run),
    and of an AC run of every outage (time: the seconds of the AC runs of the chains with this outage over their probabilities, added and divided by the expected number of inputs with it, which has no bias)."""
    stage, hist, out = lambda k: gd.load(os.path.join(ADP.BUILD, f"day{d}", k + ".pkl")), [ADP.History() for _ in range(ADP.N_CHAIN)], []
    D, C, X, T, seeds = stage("direct"), stage("chains")[1], stage("features"), stage("time"), np.random.SeedSequence([ADP.SEEDS["direct"], d]).spawn(24)
    for x in rows:
        h, l = int(x["h"]), x["threshold"]
        a, F, dim = D[h, 0], X[h]["fam"], 3 + C[0][h]["E"].shape[1]
        k = np.bincount(a["fam"][np.maximum(a["u"], a["l"]) > l], minlength=NF)
        n = sum(np.bincount(A.family_index(np.random.default_rng(s).standard_normal((A.TASK, dim)), NL)[0], minlength=NF) for s in seeds[h].spawn(N // A.TASK))
        if a["n"] != N or k.sum() != x["direct_failures"] or (np.bincount(a["fam"], minlength=NF) > n).any() or (k != np.bincount(F, minlength=NF)).any():
            raise SystemExit(f"day {d}, {h} h: the inputs drawn again do not fit the stored direct runs")
        u, unit = np.zeros((len(C), F.size)), np.zeros(len(C))
        for c, (b, s) in enumerate(zip([b[h] for b in C], hist)):
            p, g = ADP.score(b["model"], X[h]["X"], l), ADP.PART ** 2 / b["n"]
            s.new_hour()
            for j in range(g.size):
                f, i = s.factor(), b["part"] == j
                u[c] += g[j] / ADP.rate(p, F, f)
                s.add(b["fam"][i], b["p"][i], b["ens"][i, 1] > l)
            unit[c] = g.sum()
        fam, r, sec = (np.concatenate([b[h][key] for b in C]) for key in ("fam", "r", "sec"))
        run, n_in = np.array([np.average(sec[GROUP[fam] == g], weights=1 / r[GROUP[fam] == g]) for g in (1, 2)]), sum(b[h]["n"].sum() for b in C)
        out.append(dict(day=d, h=h, l=l, k=k, n=n, fam=F, u=u, unit=unit, made=np.array([b[h]["r"].size + 1 for b in C]), sec=np.mean([[b[h]["sec"].sum(), b[h]["sec_fast"], b[h]["sec_fit"]] for b in C], 0),
                        direct=T[h][1] / T[h][0], run=run, time=np.bincount(fam, sec / r, NF) / (n_in * W)))
    return out


def resample(z, rng, size, pick, alone=False):
    """Estimates of one hour (row 0) and `size` resamples of the direct runs and chains (pick): failures of the outages f, estimates of w^2 p (1 - p) (s) and w^2 p (w2p), risk q, sums of s by group, mean variance V of the
    chains, and AC runs that they made (made) and that they need for the aim CV (ten, and strict by the stricter count). alone: second form of step 1, from the failures alone."""
    f, one = np.unique(z["fam"]), np.ones(size)
    k, s, q, U = np.zeros((size + 1, f.size)), np.zeros((size + 1, f.size)), np.zeros(size + 1), np.zeros((size + 1, ADP.N_CHAIN))
    for c, i in enumerate(f):
        j, n, w = np.flatnonzero(z["fam"] == i), int(z["n"][i]), W[i]
        X = rng.poisson(1.0, (size, j.size)) if alone else rng.multinomial(n, np.r_[np.full(j.size, 1 / n), max(0.0, 1 - j.size / n)], size=size)[:, :-1]
        X = np.concatenate([np.ones((1, j.size)), X])
        k[:, c] = K = X.sum(1)
        s[:, c] = w * K / N - K * (K - np.r_[1, 2 * one]) / N ** 2 if alone else w ** 2 * K * (n - K) / np.r_[n * (n - 1.0), (n - 1.0) ** 2 * one]      # the mean of the resamples is the estimate in both forms
        each = 1 / N if alone else w / n                              # part of one failure in the risk
        q += each * K; U += each * X @ z["u"][:, j].T
    v, m = np.take_along_axis(U - q[:, None] ** 2 * z["unit"], pick, 1), z["made"][pick]
    x = v / (CV * q[:, None]) ** 2
    return dict(f=f, k=k, s=s, w2p=W[f] ** 2 * k / z["n"][f], q=q, S=np.stack([s[:, GROUP[f] == g].sum(1) for g in (1, 2)], 1), V=v.mean(1), made=m.mean(1), ten=(x * m).mean(1), strict=(np.maximum(1, x) * m).mean(1))


def text(x, p=2.5, t="{:.4g}"):
    """x[0] with its 95% interval from the resamples x[1:]."""
    a, b = np.percentile(x[1:], [p, 100 - p])
    return f"{t.format(x[0])} [{t.format(x[0] ** 2 / b)}, {t.format(x[0] ** 2 / a)}]"


def stored():
    rows = hours()
    Z = [z for d in DAYS for z in gather(d, [x for x in rows if x["day"] == d])]
    rng, (n_train, train), day, two = np.random.default_rng(SEED_STORED), S.training(), np.array([z["day"] for z in Z]), "{:.2f}"
    train_ac = sum(a["sec_ac"].sum() for k in ("round0", "round1") for a in gd.load(os.path.join(S.BUILD, k + ".pkl")).values())
    say(f"{len(Z)} hours, {sum(z['k'].sum() for z in Z)} direct failures, of which {sum(z['k'][GROUP == 1].sum() for z in Z)} with one branch out, {sum(z['k'][GROUP == 2].sum() for z in Z)} with two, and "
        f"{sum(z['k'][0] for z in Z)} among the {sum(z['n'][0] for z in Z)} runs without an outage; AC runs made by a chain {sum(z['made'].mean() for z in Z):.0f}, training runs {n_train}")
    for alone in (False, True):
        pick = {d: np.concatenate([np.arange(4)[:, None], rng.integers(0, 4, (4, N_BOOT))], 1).T for d in DAYS}
        R = [resample(z, rng, N_BOOT, pick[z["day"]], alone) for z in Z]
        q, V, made, ten, strict, s = (np.array([r[key] for r in R]) for key in ("q", "V", "made", "ten", "strict", "S"))
        cost = np.sqrt(SIZE * np.maximum(s, 0)).sum(2) ** 2            # runs times variance
        say("-" * 150)
        say("Equal runs of all pairs and of all single branches, best split of every hour, " + ("second form, from the failures alone" if alone else "main form, with the number of direct runs of every outage"))
        for aim, base, direct, chain in (("ten", cost / (CV * q) ** 2, (1 / q - 1) / CV ** 2, ten), ("same", cost / V, q * (1 - q) / V, made)):
            b, g, c, p = base.sum(0), direct.sum(0), chain.sum(0), 1.0 if aim == "same" else 2.5
            say(f"  {AIMS[aim]}: AC runs of the baseline {text(b, p)}, of direct sampling {text(g, p)}, of the chains {text(c, 1.0)}, with the training runs {text(c + n_train, 1.0)}")
            say(f"    direct sampling over the baseline {text(g / b, t=two)}; direct sampling over the chains with the training runs {text(g / (c + n_train), 1.0, two)}")
            say(f"    BASELINE OVER THE CHAINS WITH THE TRAINING RUNS {text(b / (c + n_train), 1.0, two)}, without them {text(b / c, 1.0, two)}; with them, "
                + ", ".join(f"day {d} {text(base[day == d].sum(0) / (chain[day == d].sum(0) + n_train), 1.0, two)}" for d in DAYS))
            if aim == "ten":
                say(f"    by the stricter count, AC runs of the chains with the training runs {text(strict.sum(0) + n_train, 1.0)}, baseline over them {text(b / (strict.sum(0) + n_train), 1.0, two)}")
            r = base[:, 0] / chain[:, 0]
            say(f"    single hours, without the training runs: median {np.median(r):.1f}, {r.min():.1f} (day {day[r.argmin()]}, {Z[r.argmin()]['h']} h) to {r.max():.1f} (day {day[r.argmax()]}, {Z[r.argmax()]['h']} h)")
            if not alone:
                for z, x, y in zip(Z, base[:, 0], R):
                    v = np.sqrt(SIZE * y["S"][0])
                    z[aim] = x * v / v.sum()                           # runs of all single branches and of all pairs
        if not alone:
            E = dict(q=q[:, 0], V=V[:, 0], S=s[:, 0], made=made[:, 0], ten=ten[:, 0], pairs=(s[:, :, 1] / q[:, :1] ** 2).sum(0), sec=sum(z["sec"].sum() for z in Z) + train, sec_ac=sum(z["sec"][0] for z in Z) + train_ac)      # a chain with the training, and its AC runs alone
    gd.store(path("stored"), (Z, E, n_train))

    # further designs without learning, and processor time (main form)
    q, V, s, chain = E["q"], E["V"], E["S"], {"ten": E["ten"].sum() + n_train, "same": E["made"].sum() + n_train}
    pair, cv = np.array([z["ten"] for z in Z]) / SIZE, np.sqrt(s.sum(1)) / q
    say("-" * 150)
    say(f"Best split for a 10% coefficient of variation: {pair[:, 1].min():.1f} to {pair[:, 1].max():.1f} runs of every pair (median {np.median(pair[:, 1]):.1f}), no run of a single branch at {(pair[:, 0] == 0).sum()} of {len(Z)} hours")
    for r in (1, 10, 20, 30):
        x = {aim: ((s[:, 0] / r + s[:, 1]) * (r * NL + SIZE[1]) / v).sum() for aim, v in (("ten", (CV * q) ** 2), ("same", V))}
        say(("The same number of runs for all outages: " if r == 1 else f"The same split at all hours, {r} runs of a single branch for one of a pair: ") + "; ".join(f"{AIMS[aim]} {v:.4g} AC runs, {v / chain[aim]:.1f} times the chains with the training runs" for aim, v in x.items()))
    say(f"One run of every outage at every hour: {len(Z) * (NF - 1)} AC runs, {len(Z) * (NF - 1) / chain['same']:.2f} times those of the chains with the training runs; coefficient of variation of an hour {100 * cv.min():.0f}% to {100 * cv.max():.0f}%, "
        f"median {100 * np.median(cv):.0f}%, against {100 * np.median(np.sqrt(V) / q):.1f}% for the chains")
    base, direct = sum((z["same"] * z["run"]).sum() for z in Z) / 3600, sum(a * z["direct"] for a, z in zip(q * (1 - q) / V, Z)) / 3600
    sec, train = np.sum([z["sec"] for z in Z], 0) / 3600, train / 3600
    say(f"Processor time at the accuracy of the chains (core-hours, rough): direct sampling {direct:.2f}; baseline {base:.2f} ({3.6e6 * base / sum(z['same'].sum() for z in Z):.2f} ms a run); a chain {sec.sum():.2f}, of which AC runs {sec[0]:.2f} ({3.6e6 * sec[0] / E['made'].sum():.1f} ms a run), "
        f"fast runs {sec[1]:.2f}, and fits {sec[2]:.2f}; training {train:.2f}, of which AC runs {train_ac / 3600:.2f}; baseline over a chain with the training {base / (sec.sum() + train):.2f}, direct sampling over a chain with the training {direct / (sec.sum() + train):.2f}; "
        f"if only the AC runs took time, {3600 * base / E['sec_ac']:.2f} and {3600 * direct / E['sec_ac']:.2f}")


# ------------------------------------------------------------------ new AC runs
def task(a):
    """Failures of new runs of the outages fams at one hour."""
    h, l, fams, ss = a
    w, rng = A.W, np.random.default_rng(ss)
    st, y = w.state(h, 0), np.zeros(len(fams), bool)
    Pl, Ql, Ps = w.inputs(h, rng.standard_normal((len(fams), w.g.udim)))
    for i, f in enumerate(fams):
        e = w.cascade(st, Pl[i], Ql[i], Ps[i], np.array(ADP.FAMS[f], int))
        y[i] = not max(e[0], e[1]) <= l                               # a run without a finite loss counts as a failure
    return h, fams, y


def tasks(d, h, l):
    f = np.random.default_rng([SEED_RUNS, d, h]).permutation(np.repeat(np.arange(NF), NEW[GROUP]))
    return [(h, l, p, s) for p, s in zip(np.array_split(f, 20), np.random.SeedSequence([SEED_RUNS, d, h, 1]).spawn(20))]


def reproduce(pool, d):
    """Test of the setup: the first 5,000 stored direct runs of every hour are repeated from their seeds."""
    D, n, seeds = gd.load(os.path.join(ADP.BUILD, f"day{d}", "direct.pkl")), 0, np.random.SeedSequence([ADP.SEEDS["direct"], d]).spawn(24)
    for r in pool.imap_unordered(A.run_task, [(h, 0, seeds[h].spawn(1)[0], A.TASK, 1.0) for h in range(24)]):
        rows = lambda a: list(zip(a["u"].tolist(), a["l"].tolist(), a["fam"].tolist()))
        if not set(rows(r)) <= set(rows(D[r["h"], 0])):
            raise SystemExit(f"day {d}, {r['h']} h: the stored direct runs are not reproduced")
        n += r["u"].size
    say(f"day {d}: {24 * A.TASK} stored direct runs repeated, their {n} losses above {A.TAIL_MIN:.0f} MWh are identical")


def law(z, e, fams):
    """Distribution of the number of new failures of these outages, given the failures of every outage in the new runs (e) and the direct runs together."""
    out = np.ones(1)
    for i in fams[(z["k"] + e)[fams] > 0]:
        m, t = NEW[GROUP[i]], z["k"][i] + e[i]
        out = np.convolve(out, stats.hypergeom.pmf(np.arange(min(m, t) + 1), z["n"][i] + m, t, m))
    return out


def two_sided(p, x):
    return min(1.0, 2 * min(p[:x + 1].sum(), p[x:].sum()))


def runs(procs):
    H, t0 = hours(), time.time()
    for d in DAYS:
        if os.path.exists(path(f"day{d}")):
            say(f"day {d}: the stored new AC runs are used")
        else:
            work = [t for x in H if x["day"] == d for t in tasks(d, int(x["h"]), x["threshold"])]
            K = {t[0]: np.zeros(NF, int) for t in work}
            with get_context("spawn").Pool(procs, A._init, (d, gd.load(os.path.join(ADP.BUILD, f"day{d}", "schedules.pkl")))) as pool:
                reproduce(pool, d)
                for h, f, y in pool.imap_unordered(task, work):
                    np.add.at(K[h], f[y], 1)
            gd.store(path(f"day{d}"), K)
            say(f"day {d}: {sum(len(t[2]) for t in work)} new AC runs stored, {time.time() - t0:.0f} s since the start ({procs} processes)")
    (Z, E, _), K = gd.load(path("stored")), {d: gd.load(path(f"day{d}")) for d in DAYS}
    new, m, q = [K[z["day"]][z["h"]] for z in Z], NEW[GROUP], np.array([z["k"].sum() / N for z in Z])
    say(f"new AC runs: {len(Z) * m.sum()} in all, {m.sum()} at every hour")
    expect = np.array([m * z["k"] / z["n"] for z in Z]); var = np.array([m * z["k"] * (z["n"] - z["k"]) / (z["n"] * (z["n"] - 1.0)) * (1 + m / z["n"]) for z in Z])
    for name, fams in (("all outages", np.arange(1, NF)), ("pairs", np.flatnonzero(GROUP == 2)), ("single branches", np.flatnonzero(GROUP == 1))):
        P, x, e, v = [law(z, y, fams) for z, y in zip(Z, new)], [int(y[fams].sum()) for y in new], expect[:, fams].sum(1), var[:, fams].sum(1)
        out = []
        for d in (None, *DAYS):
            j, dist = [i for i, z in enumerate(Z) if d in (None, z["day"])], np.ones(1)
            for i in j:
                dist = np.convolve(dist, P[i])
            o = sum(x[i] for i in j)
            out.append(("both days" if d is None else f"day {d}") + f" {o} failure{'s' * (o != 1)} against {e[j].sum():.1f} expected from the direct runs (standard error of the difference {np.sqrt(v[j].sum()):.1f}), p = {two_sided(dist, o):.3f}")
        say(f"  {name}: " + "; ".join(out))
        if name == "all outages":
            by, chi = [two_sided(p, o) for p, o in zip(P, x)], float(((x - e) ** 2 / v).sum())
            say(f"    by hour: smallest p {min(by):.3f}, chi-square {chi:.1f} over {len(Z)} hours (p = {stats.chi2.sf(chi, len(Z)):.3f})")
    s = np.array([[(W ** 2 * y * (m - y) / np.maximum(m * (m - 1.0), 1))[GROUP == g].sum() for g in (1, 2)] for y in new])
    risk, err = sum((W * y / np.maximum(m, 1)).sum() for y in new), np.sqrt((s / NEW[1:]).sum() + q.sum() / N)
    say(f"  sum of the {len(Z)} risks from the new runs over that from the direct runs {risk / q.sum():.3f} (standard error {err / q.sum():.3f})")
    one, a = np.array([(y[GROUP == 2] == 1).sum() for y in new]), E["pairs"]
    err = np.hypot(np.sqrt((one * W[-1] ** 4 / 4 / E["q"] ** 4).sum()), a[1:].std())      # a pair with one failure in its 2 runs adds w^2 / 2 to the sum
    say(f"  variance within the pairs, sum over the hours of S_g / q^2, from the new runs over that from the direct runs {(s[:, 1] / E['q'] ** 2).sum() / a[0]:.3f} (standard error {err / a[0]:.3f})")
    say(f"  AC runs for a 10% coefficient of variation from the new runs alone {(np.sqrt(SIZE * s).sum(1) ** 2 / (CV * q) ** 2).sum():.4g}. The square root of a variance from so few failures is too low on average, so this number is no test.")


# ------------------------------------------------------------------ baselines that learn
def share(e, n, g):
    """w sqrt(p (1 - p)) for every outage, from e failures in n earlier runs and the settings g."""
    al, two = np.where(GROUP == 2, g[1], g[0]), GROUP == 2
    if g[4] is not None and e.sum() > 0:
        mean = np.bincount(GROUP, e, 3) / np.maximum(np.bincount(GROUP, n, 3), 1)
        O, E = (np.bincount(LINE[:, 0], x, NL) + np.bincount(LINE[two, 1], x[two], NL) for x in (e, n * mean[GROUP]))
        r = (O + g[4]) / (E + g[4])
        al = al * np.sqrt(r[LINE[:, 0]] * r[LINE[:, 1]])
    p = np.minimum((e + al) / (n + g[2]), 0.999)
    a = W * np.sqrt(p * (1 - p))
    a[0] = 0.0
    return a


def variance(m, s, w2p):
    """Variance with m planned runs of each outage, from estimates of w^2 p (1 - p) and w^2 p. With m below 1, there is one run with probability m."""
    m = np.maximum(m, 1e-300)
    return np.where(m >= 1, s / m, w2p / m - (w2p - s)).sum(-1)


def smallest(enough, size=()):
    """Smallest factor c for which enough(c) holds, by bisection of log c. With a size, an array of cases."""
    lo, hi = np.full(size, -10.0), np.full(size, 45.0)
    for _ in range(50):
        mid = (lo + hi) / 2
        ok = enough(np.exp(mid))
        lo, hi = np.where(ok, lo, mid), np.where(ok, mid, hi)
    return np.exp(hi)


class Halves:
    """The direct runs of one hour in two random halves: the first gives the failures met after a number of runs of every outage, the second the estimates s and w2p for the variance."""

    def __init__(self, k, n, rng):
        self.f, self.n = np.flatnonzero(k), n // 2
        f, self.k = self.f, np.zeros(NF, int)
        self.k[f] = rng.hypergeometric(k[f], n[f] - k[f], self.n[f])
        kb, nb = (k - self.k)[f], (n - self.n)[f]
        self.s, self.w2p, self.met = W[f] ** 2 * kb * (nb - kb) / (nb * (nb - 1.0)), W[f] ** 2 * kb / nb, np.flatnonzero(self.k)
        self.at = [np.sort(rng.choice(self.n[i], self.k[i], replace=False)) for i in self.met]      # places of the failures among the runs of the first half

    def failures(self, r):
        y = np.zeros(NF)
        y[self.met] = [np.searchsorted(a, x) for a, x in zip(self.at, r[self.met])]
        return y


def own_runs(Z, K, T, sets, every, rng):
    """AC runs and their processor time at every hour of a baseline that learns from its own runs alone. K: failures of the direct runs, T: variance that ends the hour."""
    out, day = [], None
    for z, k, t in zip(Z, K, T):
        if z["day"] != day:
            day, e, n = z["day"], np.zeros(NF), np.zeros(NF)
        g, a = sets[day], Halves(k, z["n"], rng)
        e *= g[3]; n *= g[3]
        u, m, total = rng.random(NF), np.r_[0.0, np.full(NF - 1, float(every))], 2 * (NF - 1) if every else 3000
        made = lambda: np.r_[0, np.minimum(np.floor(m + u).astype(int), a.n)[1:]]                   # runs from which the baseline learns
        while variance(m[a.f], a.s, a.w2p) > t:
            r = made()
            c = share(e + a.failures(r), n + r, g)
            plan = np.maximum(m, smallest(lambda x: np.maximum(m, x * c).sum() >= total) * c)
            if variance(plan[a.f], a.s, a.w2p) <= t:                  # the hour ends within this stage
                plan = np.maximum(m, smallest(lambda x: variance(np.maximum(m, x * c)[a.f], a.s, a.w2p) <= t) * c)
            m, total = plan, 2 * total
        r = made()
        e += a.failures(r); n += r
        out.append((m.sum(), m @ z["time"]))
    return np.array(out)


def learning():
    (Z, E, n_train), rng, t0 = gd.load(path("stored")), np.random.default_rng(SEED_LEARN), time.time()
    if not os.path.exists(path("learning")):
        pick = {d: np.concatenate([np.arange(4)[None], rng.integers(0, 4, (N_LEARN, 4))]) for d in DAYS}
        R, out, by = [resample(z, rng, N_LEARN, pick[z["day"]]) for z in Z], [], {}
        aims = {"ten": [(CV * r["q"]) ** 2 for r in R], "same": [r["V"] for r in R]}                         # variance that ends the hour
        cost = {"ten": sum(r["ten"] for r in R) + n_train, "same": sum(r["made"] for r in R) + n_train}      # AC runs of a chain with the training runs
        other = [[sum(y[key] for y in Z if y["day"] == z["day"]) - z[key] for key in "kn"] for z in Z]       # failures and direct runs of the other hours
        cases = [(least, aim, f"{'at least one run of every outage' if least else 'no least number of runs'}; {AIMS[aim]}: AC runs") for least in (1, 0) for aim in aims]

        def planned(a, f, s, w2p, t, least):
            """AC runs in proportion to a for the variances t, with at least `least` runs of every outage."""
            c = smallest(lambda v: variance(np.maximum(least, v[:, None] * a[f]), s, w2p) <= t, len(t))
            return np.array([np.maximum(least, v * a[1:]).sum() for v in c])

        def half(z, k, n, t, least):
            a = Halves(z["k"], z["n"], rng)
            return planned(share(k + 20 * a.k, n + 20 * a.n, HALF), a.f, a.s, a.w2p, t[:1], least)[0]

        for least, aim, name in cases:
            x = sum(planned(share(*o, FREE[z["day"]]), r["f"], r["s"], r["w2p"], t, least) for o, z, r, t in zip(other, Z, R, aims[aim]))
            out.append(f"  free knowledge from the direct runs of the other hours; {name} {text(x, t='{:.3g}')}, over the chains with the training runs {text(x / cost[aim], t='{:.2f}')}")
        for least, aim, name in cases:
            x = np.mean([sum(half(z, *o, t, least) for o, z, t in zip(other, Z, aims[aim])) for _ in range(40)])
            out.append(f"  free knowledge also from half of the direct runs of the hour itself; {name} {x:.3g}, over the chains with the training runs {x / cost[aim][0]:.2f}")
        for start in ("every outage", "3,000 runs"):
            for aim, T in aims.items():
                def hour_by_hour(b, i=0):
                    """AC runs and their processor time by hour with the direct runs and chains of resample i (0: the stored ones)."""
                    K = [np.zeros(NF, int) for _ in Z]
                    for k, r in zip(K, R):
                        k[r["f"]] = r["k"][i]
                    return own_runs(Z, K, [t[i] for t in T], OWN[start, b], start == "every outage", rng)
                x, alone = np.array([hour_by_hour("b") for _ in range(80)]), np.mean([hour_by_hour("no b")[:, 0].sum() for _ in range(20)])
                (by[start, aim], sec), one, res = x.mean(0).T, x[..., 0].sum(1), np.array([hour_by_hour("b", i)[:, 0].sum() for i in range(1, 241)])
                line = f"  OWN RUNS ONLY, ALL COUNTED, first stage {start}; {AIMS[aim]}: AC runs "
                for v, c, f in ((res, 1.0, "{:.3g} [{:.3g}, {:.3g}], over the chains with the training runs "), (res / cost[aim][1:res.size + 1], cost[aim][0], "{:.2f} [{:.2f}, {:.2f}]")):
                    m, w = one.mean() / c, np.exp(1.96 * np.sqrt(max(np.var(np.log(v)) - np.var(np.log(one)), 0)))      # without the scatter between the divisions into halves
                    line += f.format(m, m / w, m * w)
                for d in DAYS:
                    own, chain = (sum(v for v, z in zip(a, Z) if z["day"] == d) for a in (by[start, aim], E["ten" if aim == "ten" else "made"]))
                    line += f", day {d} {own / (chain + n_train):.2f}"
                line += f"; if a failure does not raise the runs of other outages (no b) {alone:.3g}, {alone / cost[aim][0]:.2f}; standard deviation between the divisions into halves {100 * one.std() / one.mean():.0f}%"
                out.append(line + (f"; processor time {sec.sum() / 3600:.2f} core-hours ({1e3 * sec.sum() / one.mean():.1f} ms a run), {sec.sum() / E['sec']:.2f} times that of a chain with the training, {sec.sum() / E['sec_ac']:.2f} times if only the AC runs took time" if aim == "same" else ""))
        gd.store(path("learning"), (out, by))
        say(f"baselines that learn calculated and stored, {time.time() - t0:.0f} s")
    say("Baselines that learn where to spend their runs")
    for t in gd.load(path("learning"))[0]:
        say(t)


# ------------------------------------------------------------------ table
def tables():
    (Z, E, _), by, new = gd.load(path("stored")), gd.load(path("learning"))[1], {d: gd.load(path(f"day{d}")) for d in DAYS}
    names = ["day", "h", "threshold", "risk", "failures_single", "failures_pairs", "runs_10", "runs_10_single", "runs_10_pairs", "runs_same_accuracy", "runs_made", "learning_10", "learning_same_accuracy", "learning_3000_10", "learning_3000_same_accuracy",
             "new_failures", "new_failures_expected"]
    rows = [[z["day"], z["h"], z["l"], float(E["q"][j]), *(int(z["k"][GROUP == g].sum()) for g in (1, 2)), float(z["ten"].sum()), *map(float, z["ten"]), float(z["same"].sum()), float(E["made"][j]),
             *(float(by[key][j]) for key in by), int(new[z["day"]][z["h"]].sum()), float((NEW[GROUP] * z["k"] / z["n"]).sum())] for j, z in enumerate(Z)]
    gd.write_table(folders.table("ac_model_studies", "day78_ac_all_outages.dat"), names, rows)
    say("By hour: day, hour, threshold (MWh), direct failures (one branch, two), AC runs of the baseline with equal runs for a 10% coefficient of variation and for the accuracy of the chains, of the baselines that learn from their own runs for the accuracy of the chains "
        "(first stage: every outage, 3,000 runs), and of a chain; failures of the new AC runs and the number expected")
    for r in rows:
        say(f"  {r[0]}  {r[1]:2d}  {r[2]:4.0f}  {r[4]:4d} {r[5]:4d}  {r[6]:8.0f} {r[9]:8.0f}  {r[12]:8.0f} {r[14]:8.0f}  {r[10]:7.0f}  {r[15]:3d} {r[16]:5.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--stage", default="all", choices=("all", "stored", "runs", "learning", "tables"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(path("stored")), exist_ok=True)
    t0 = time.time()
    for name, f in (("stored", stored), ("runs", lambda: runs(args.procs)), ("learning", learning), ("tables", tables)):
        if args.stage in ("all", name):
            say("=" * 150)
            say(f"Every outage of one or two branches simulated, days 7 and 8, AC model, stage {name}")
            f()
            say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
