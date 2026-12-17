#!/usr/bin/env python3
"""One level of the score in the random routing to the AC model (IEEE 118-bus system, AC model, days 3 and 4, schedule without action).

Run:   python3 -I ac_model_studies/risk_estimation/random_accurate_runs_level.py [--days 3 4] [--procs 16]
It makes no new sampling design and no new routed runs. It needs the stored stages of verified_actions.py (build/day_ac/), random_accurate_runs.py
(build/day_ac_routing/), and, for day 4, random_accurate_runs_day4.py (build/day_ac_routing_day4/). It repeats the direct runs that failed from
their seeds in order to score them and stores these scores in build/day_ac_routing_level/. It writes tables/ac_model_studies/day_ac_routing_level.dat.

Question. random_accurate_runs.py sends an input to the AC model with probability r = min(1, max(0.002, 3 sqrt(p))), where p is the score from a
fast model. The lowest probability of 0.002 keeps the estimate unbiased, but 41% and 49% of the AC runs go to inputs with this probability, and
almost none of them fails. How many AC runs remain if only the inputs above one level of the score are sampled, and which share of the failures
does this estimate then miss? This is the simplest case of nested levels of a score, with one intermediate level.

Two estimators with the same classifier, the same scores, the same inputs, and the same rule for r
  A  random routing of all inputs, as in random_accurate_runs.py. It is unbiased.
  B  random routing of the inputs with a score p of at least e, and no AC run for the others. The level e of an hour is the edge of the score classes
     (width 0.02 in log10 p) that a share of the inputs nearest to 2% exceeds. B estimates the probability of a failure above the level, which is (1 - chi)
     times the risk, with chi the share of the failures below the level.

Order of the steps. The share of 2% was set for verified_actions_random_accurate_runs.py from the runs of day 3, so the numbers of day 3 below are an analysis after
the fact. They had been read before this script was stored (direct runs over AC runs of B 238 without and 85 with the training runs, 22 of 2,938
failures below the levels). Day 4 is the test, with nothing changed. When this script was stored, the direct runs of day 4 had been stored for a few
minutes and none of their results had been read, and no score and no routed run of day 4 had been stored. The results of both days are stated whatever they are.
A first version made the count of step 2 the main one. On day 3, its interval depended mostly on the few failures below the level at single hours (5 of 96
at 12 h), so the count of step 1 is the main one, and the share of step 5 is always stated with it.

Steps for each day
1. AC runs needed for a 10% coefficient of variation at each hour, direct, A, and B, from the stored routed runs, as in random_accurate_runs.py. For B, the
   AC runs and the failures below the level are dropped. This is the main count.
2. The same for B at an equal mean squared error, as information. The relative bias of B at an hour is the share of the direct failures below the level, and
   the variance allowed is 0.1^2 minus the square of this share (at least a twentieth of 0.1^2).
3. Ratios of the sums over the hours, direct over B, A over B, and direct over A, without and with the 163,822 training runs of the classifier. The 95%
   intervals come from 2,000 resamples with Poisson counts of the failures, as in random_accurate_runs.py, with the same counts for A and B.
4. A second estimate of the AC runs of B from the failures of the direct runs, which were met without regard to the score.
5. Share of the direct failures below the level with its exact (Clopper-Pearson) interval, pooled and by hour, and the same share from the routed runs.
6. Processor time of B from the stored times of its fast and AC runs, against direct sampling.
7. The same counts for levels of 3%, 1%, and 0.5%, as information.
For both days together, the training runs count once.

Result called positive if, on day 4, the lower end of the 95% interval of A over B in step 3 is above 1, the upper end of the interval of the pooled share in
step 5 is below 10%, and no hour has an estimated share above 10%.

Limits. The level saves AC runs only because the share of the failures below it is small, and B alone cannot show this share. It is known here from the failures
of 1,000,000 direct runs an hour, which a study of a larger system could not afford. There, the runs of A below the level would have to estimate it, and they count.
The training runs belong to the same network, outage model, and kind of schedule.
Seeds: 20261351 (bootstrap). The direct runs use the seeds of their scripts.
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
import verified_actions as A
import stratified_sampling_day as gd
import random_accurate_runs as R
import random_accurate_runs_missed as M
import random_accurate_runs_day4 as D4                                 # also sets the profile of day 4 in every worker
import verified_actions_random_accurate_runs as V

MAIN, SHARES, CV, SEED, N_BOOT, TRAIN = 0.02, (0.02, 0.03, 0.01, 0.005), 0.1, 20261351, 2000, 163822
BUILD = os.path.join(HERE, "build", "day_ac_routing_level")


def stage(*name):
    return gd.load(os.path.join(HERE, "build", *name))


def load_day(d):
    """Stored direct runs by hour, schedules, routed runs, times of direct runs, and the seed of the direct runs."""
    if d == 3:
        base = stage("day_ac", "base.pkl")
        return {h: base[h, 0] for h in range(24)}, stage("day_ac", "schedules.pkl"), stage("day_ac_routing", "test", "ac.pkl"), stage("day_ac_routing", "test", "time.pkl"), A.SEEDS["base"], A.N_BASE
    base = stage("day_ac_routing_day4", "direct.pkl")
    return ({h: base[h, 0] for h in range(24)}, stage("day_ac_routing_day4", "schedules.pkl"), stage("day_ac_routing_day4", "ac.pkl"), stage("day_ac_routing_day4", "time.pkl"),
            D4.SEEDS["direct"], D4.N_DIRECT)


def scores(d, before, sched, use, seed, n_direct, procs):
    """Scores p of the failures of the direct runs by hour, stored after the first call."""
    path = os.path.join(BUILD, f"p_{d}.pkl")
    if not os.path.exists(path):
        os.makedirs(BUILD, exist_ok=True)
        with get_context("spawn").Pool(procs, V.start, (d, {(h, 0): sched[h, 0] for h in range(24)})) as pool:
            gd.store(path, V.failure_scores(pool, d, before, use, seed, n_direct, R.load_model(R.MODEL)))
    return gd.load(path)


def level(a, share):
    """Edge of the score classes that a share of the inputs nearest to `share` exceeds, and the share above it."""
    g = np.concatenate([a["hist"][::-1].cumsum()[::-1], [0]])
    i = int(np.argmin(np.abs(g - share * a["n"])))
    return 10.0 ** R.EDGES[i], g[i] / a["n"]


def runs_needed(Y, w, m, n, var):
    """AC runs for a relative variance var of the mean of Y over n inputs, of which m went to the AC model (first value: estimate; others: resamples).
    Y holds 1/r of the failures, and w their counts."""
    p = np.maximum((w * Y).sum(1) / n, 1e-9)
    inputs = np.maximum((w * Y ** 2).sum(1) / n - p * p, 0) / p ** 2 / var
    return inputs * m / n + 1, inputs, p


def day(d, before, P, T, pd, use, share, rng, say, full):
    H = list(use)
    keys = ("direct", "A", "B", "B_mse", "time_direct", "time_B", "p_A", "p_B")
    S, rows, second, below, n_ac = {k: np.zeros((len(H), 1 + N_BOOT)) for k in keys}, [], 0.0, {}, 0
    for j, h in enumerate(H):
        a, l, n, k = P[h], use[h], P[h]["n"], A.count(before[h], use[h])
        e, above = level(a, share)
        y, inside = a["ens"].max(0) > l, a["p"] >= e
        Y, b = 1.0 / a["r"][y], inside[y]
        w = np.concatenate([np.ones((1, Y.size)), rng.poisson(1.0, (N_BOOT, Y.size))])
        q = np.concatenate([[k], np.maximum(rng.poisson(k, N_BOOT), 0.5)]) / before[h]["n"]
        S["direct"][j] = (1 - q) / q / CV ** 2
        out = rng.poisson((~inside).sum(), N_BOOT)
        mB = np.concatenate([[inside.sum()], rng.poisson(inside.sum(), N_BOOT)])
        mA = mB + np.concatenate([[(~inside).sum()], out])
        S["A"][j], _, S["p_A"][j] = runs_needed(Y, w, mA, n, CV ** 2)
        S["B"][j], inputs, S["p_B"][j] = runs_needed(Y * b, w, mB, n, CV ** 2)
        miss = int((pd[h] < e).sum())
        bias = np.concatenate([[miss], rng.poisson(miss, N_BOOT)]) / (q * before[h]["n"])
        S["B_mse"][j] = (S["B"][j] - 1) / np.maximum(1 - (bias / CV) ** 2, 0.05) + 1
        S["time_direct"][j] = S["direct"][j] * T[h][1] / T[h][0]
        S["time_B"][j] = inputs * (a["sec"] + a["sec_ac"][inside].sum()) / n
        r = R.rates(pd[h][pd[h] >= e], R.C_RATE, R.R_MIN)                 # second estimate, from the direct failures above the level
        pB = r.size / before[h]["n"]
        second += 100 * ((1 / r).mean() / pB - 1) * inside.sum() / n
        below[h] = miss, len(pd[h])
        n_ac += int(inside.sum())
        rows.append([d, h, l, k / before[h]["n"], e, above, miss, len(pd[h]), S["direct"][j, 0], S["A"][j, 0], S["B"][j, 0], S["B_mse"][j, 0]])
    X = {k: v.sum(0) for k, v in S.items()}
    f = lambda x, t="{:.1f}": f"{t.format(x[0])} [{t.format(np.percentile(x[1:], 2.5))}, {t.format(np.percentile(x[1:], 97.5))}]"
    x, n = sum(v[0] for v in below.values()), sum(v[1] for v in below.values())
    lo, hi, up = M.limits(x, n)
    say(f"day {d}, level exceeded by {100 * share:g}% of the inputs, {len(H)} hours: direct {X['direct'][0]:.3e}, A {f(X['A'], '{:.3e}')}, B {f(X['B'], '{:.3e}')}, B at an equal mean squared "
        f"error {f(X['B_mse'], '{:.3e}')} AC runs; direct failures below the level {x} of {n}, {100 * x / n:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]")
    say(f"    direct over B {f(X['direct'] / X['B'])}, with the training runs {f(X['direct'] / (X['B'] + TRAIN))}; direct over A {f(X['direct'] / X['A'])}, with the "
        f"training runs {f(X['direct'] / (X['A'] + TRAIN))}; A over B {f(X['A'] / X['B'], '{:.2f}')}")
    if full:
        say(f"    at an equal mean squared error, direct over B {f(X['direct'] / X['B_mse'])}, with the training runs {f(X['direct'] / (X['B_mse'] + TRAIN))}")
        say(f"    second estimate from the direct failures, B {second:.3e}, direct over B {X['direct'][0] / second:.1f}, with the training runs {X['direct'][0] / (second + TRAIN):.1f}")
        s = 1 - X["p_B"] / X["p_A"]
        say(f"    share of the risk below the level from the routed runs {100 * s[0]:.2f}% [{100 * np.percentile(s[1:], 2.5):.2f}, {100 * np.percentile(s[1:], 97.5):.2f}]")
        worst = max(below, key=lambda h: below[h][0] / below[h][1])
        wl, wh, _ = M.limits(*below[worst])
        say("    direct failures below the level by hour " + ", ".join(f"{h} h {a}/{b}" for h, (a, b) in below.items()) + f"; largest share {100 * below[worst][0] / below[worst][1]:.1f}% "
            f"[{100 * wl:.1f}, {100 * wh:.1f}] at {worst} h; hours without one {sum(a == 0 for a, _ in below.values())}")
        g = S["direct"][:, 0] / S["B"][:, 0]
        say(f"    direct over B by hour, without the training runs, {g.min():.1f} ({H[int(g.argmin())]} h) to {g.max():.1f} ({H[int(g.argmax())]} h); hours with at least 100, {int((g >= 100).sum())} of {len(H)}; "
            f"AC runs of B in the stored sample {n_ac}")
        say(f"    processor time without the training, direct {X['time_direct'][0] / 3600:.2f} core-hours, B {X['time_B'][0] / 3600:.2f}, ratio {f(X['time_direct'] / X['time_B'], '{:.2f}')}")
    return X, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--days", type=int, nargs="+", default=[3, 4], choices=[3, 4])
    args = ap.parse_args()
    t0, say = time.time(), lambda t: print(t, flush=True)
    say("=" * 100)
    say("One level of the score in the random routing to the AC model, days " + " and ".join(map(str, args.days)) + time.strftime(", started %Y-%m-%d %H:%M"))
    rng, tot, rows = np.random.default_rng(SEED), {}, []
    for d in args.days:
        before, sched, P, T, seed, n_direct = load_day(d)
        use, left = R.thresholds(before)
        pd, n = scores(d, before, sched, use, seed, n_direct, args.procs)
        say("-" * 100)
        say(f"day {d}; {n} direct runs repeated, all failures equal the stored ones; hours left out (hour, threshold, failures) {left or 'none'}")
        for share in SHARES:
            X, r = day(d, before, P, T, pd, use, share, rng, say, share == MAIN)
            tot[d, share] = X
            rows += r if share == MAIN else []
    if len(args.days) == 2:
        say("-" * 100)
        f = lambda x: f"{x[0]:.1f} [{np.percentile(x[1:], 2.5):.1f}, {np.percentile(x[1:], 97.5):.1f}]"
        for share in SHARES:
            D, QA, QB = (sum(tot[d, share][k] for d in args.days) for k in ("direct", "A", "B"))
            say(f"both days, level exceeded by {100 * share:g}% of the inputs: direct over B {f(D / QB)}, with the training runs counted once {f(D / (QB + TRAIN))}; direct over A {f(D / QA)}, with the training "
                f"runs {f(D / (QA + TRAIN))}; A over B {f(QA / QB)}")
        gd.write_table(folders.table("ac_model_studies", "day_ac_routing_level.dat"), ["day", "h", "threshold", "risk", "level", "inputs_above", "below", "direct_failures", "runs_direct", "runs_A", "runs_B", "runs_B_mse"], rows)
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
