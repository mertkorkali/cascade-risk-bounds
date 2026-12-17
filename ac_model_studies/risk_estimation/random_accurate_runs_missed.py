#!/usr/bin/env python3
"""Routing probabilities that the preset rule of random_accurate_runs.py gives to the failures of the direct runs (IEEE 118-bus system, day 3,
schedule without action).

Run:   python3 -I ac_model_studies/risk_estimation/random_accurate_runs_missed.py [--procs 8]
It needs the stored stages schedules and base of verified_actions.py (build/day_ac/) and the stage test of random_accurate_runs.py
(build/day_ac_routing/test/), and it prints every number. It writes no table.

Written on December 12, 2026, AFTER the results of random_accurate_runs.py were read, to see how many failures its score misses. It changes
no setting and tests no new design. The routed runs of that script cannot answer the question: they meet a failure with the lowest routing
probability of 0.002 only once in 500 times. The 1,000,000 direct runs of each hour met failures without regard to the score, so their
failures show it directly. They played no part in the training, which used days 1 and 2 only.

Steps
1. The inputs of the direct runs are drawn again from their seeds. At each of the 23 hours of random_accurate_runs.py, the AC model repeats
   every run whose initiating family had a failure above the hour's threshold. The number of failures and their families must equal the
   stored ones.
2. The fast model and the stored classifier score the inputs of these failures, and the preset rule r = min(1, max(0.002, 3 sqrt(p)))
   gives their routing probabilities.
3. The output lists the share of failures at or below several values of r with exact (Clopper-Pearson) limits. A failure at r = 0.002 is
   one that the score misses altogether.
4. The share of the failures below the preset score cut of random_accurate_runs.py (its part c), which would send as many inputs to the AC model
   as the preset rule, is the share of the risk that this cut would miss.
5. As a second calculation of the runs that routing needs: for a 10% coefficient of variation, the number of inputs is
   100 (E[1/r | failure]/p - 1), with the mean of 1/r over the direct failures and the direct risk p. Multiplied by the share of inputs that
   go to the AC model in the runs of random_accurate_runs.py (its table), this gives the AC runs, independently of the failures that the
   routed runs met. A Poisson bootstrap over the direct failures (seed 20261310) gives the interval.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, pickle, argparse
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
from scipy import stats
import verified_actions as A
import random_accurate_runs as R

DAY, SEED, TRAIN = 3, 20261310, 163822


def start(day, schedules):
    global DAY
    DAY = day
    R._init([day], {(day,) + k: v for k, v in schedules.items() if not isinstance(k[1], tuple)})


def draw(a):
    """Inputs of one block of direct runs whose initiating family is in fams."""
    h, ss, n, fams = a
    g = R.W.w[DAY].g
    U = np.random.default_rng(ss).standard_normal((n, g.udim))
    fam = A.family_index(U, g.nl)[0]
    k = np.isin(fam, fams)
    return h, fam[k].astype(np.int32), U[k][:, 3:].astype(np.float64)


def ac(a):
    h, i, fam, E = a
    return R.ac_task((DAY, h, i, fam, E, np.inf))[1:4]


def score(a):
    h, f, E = a
    return h, R.W.fast[DAY].run(h, R.W.sched[DAY, h, 0], R.W.out[f], E).astype(np.float32)


def limits(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k else 0.0
    return lo, stats.beta.ppf(0.975, k + 1, n - k), stats.beta.ppf(0.95, k + 1, n - k)


def stage(*name):
    with open(os.path.join(HERE, "build", *name), "rb") as f:
        return pickle.load(f)


def analysis(day, seed, n_direct, before, schedules, P, procs):
    """Steps 1 to 5 for the direct runs of one day (seed and number at each hour) and its routed runs P."""
    use, left = R.thresholds(before)
    loss = {h: np.maximum(before[h]["u"], before[h]["l"]) for h in use}
    fams = {h: np.unique(before[h]["fam"][loss[h] > use[h]]) for h in use}
    tasks = []
    for h, sq in enumerate(np.random.SeedSequence(seed).spawn(24)):
        if h in use:
            tasks += [(h, s, A.TASK, fams[h]) for s in sq.spawn(n_direct // A.TASK)]
    C = {h: ([], []) for h in use}
    with get_context("spawn").Pool(procs, start, (day, schedules)) as pool:
        for h, f, E in pool.imap_unordered(draw, tasks, chunksize=4):
            C[h][0].append(f); C[h][1].append(E)
        C = {h: (np.concatenate(f), np.concatenate(E)) for h, (f, E) in C.items()}
        ens = {h: np.zeros((2, len(C[h][0]))) for h in use}
        jobs = [(h, np.arange(i, min(i + 40, len(C[h][0]))), C[h][0][i:i + 40], C[h][1][i:i + 40])
                for h in use for i in range(0, len(C[h][0]), 40)]
        for h, i, e in pool.imap_unordered(ac, jobs):
            ens[h][:, i] = e
        F = {}
        for h in use:
            y = ens[h].max(0) > use[h]
            stored = np.sort(before[h]["fam"][loss[h] > use[h]])
            if not np.array_equal(stored, np.sort(C[h][0][y])):
                raise SystemExit(f"{h} h: the repeated failures differ from the stored ones")
            F[h] = C[h][0][y], C[h][1][y]
        n = sum(len(f) for f, _ in F.values())
        print(f"day {day}: {sum(len(f) for f, _ in C.values())} direct runs repeated; the {n} failures of {len(use)} hours and their families equal "
              f"the stored ones; left out {left}", flush=True)
        X = {h: [] for h in use}
        for h, x in pool.imap_unordered(score, [(h, int(f), F[h][1][F[h][0] == f]) for h in use for f in np.unique(F[h][0])], chunksize=8):
            X[h].append(x)
    m = R.load_model(os.path.join(HERE, "cascade_models", "trained_score.npz"))
    p = {h: R.predict(m, np.concatenate(X[h]), use[h]) for h in use}
    r = {h: R.rates(p[h], R.C_RATE, R.R_MIN) for h in use}
    hh, rr = np.concatenate([np.full(len(r[h]), h) for h in use]), np.concatenate([r[h] for h in use])
    print("share of the direct failures at or below a routing probability r [95% interval], one-sided 95% upper limit")
    for c in (R.R_MIN, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
        k = int((rr <= c * (1 + 1e-9)).sum()); lo, hi, up = limits(k, n)
        print(f"  r <= {c:<6g} {k:5d} of {n}  {100*k/n:6.2f}% [{100*lo:.2f}, {100*hi:.2f}], {100*up:.2f}%")
    print(f"  r = 1      {int((rr >= 1).sum()):5d} of {n}  {100*(rr >= 1).mean():6.2f}%;  smallest r {rr.min():.4f}")
    k, by = 0, []
    for h in use:                                                     # the cut follows from the scores of all inputs, as in part (c)
        g = np.concatenate([P[h]["hist"][::-1].cumsum()[::-1], [0]])
        b = int((np.log10(p[h]) < R.EDGES[int(np.argmin(np.abs(g - P[h]["sum_r"])))]).sum())
        k += b; by.append((b / len(p[h]), h))
    lo, hi, up = limits(k, n)
    print(f"failures below the score cut with as many AC runs as the preset rule: {k} of {n}, {100*k/n:.2f}% [{100*lo:.2f}, {100*hi:.2f}]; "
          f"by hour up to {100*max(by)[0]:.1f}% (at {max(by)[1]} h)")
    share = {h: len(P[h]["r"]) / P[h]["n"] for h in use}

    def need(w):
        d = a = 0.0
        for h in use:
            k = hh == h; q = w[k].sum() / n_direct
            d += 100 * (1 - q) / q
            a += 100 * ((w[k] / rr[k]).sum() / w[k].sum() / q - 1) * share[h]
        return d, a
    d, a = need(np.ones(n))
    rng = np.random.default_rng(SEED)
    B = np.array([need(rng.poisson(1.0, n).astype(float)) for _ in range(2000)])
    q = lambda v: "[{:.1f}, {:.1f}]".format(*np.percentile(v, [2.5, 97.5]))
    print(f"AC runs for a 10% coefficient of variation at each hour from the direct failures: direct {d:.3e}, routed {a:.3e}; ratio "
          f"{d/a:.1f} {q(B[:, 0]/B[:, 1])}, with the {TRAIN:,} training runs {d/(a+TRAIN):.1f} {q(B[:, 0]/(B[:, 1]+TRAIN))}")
    up = limits(0, n)[2]
    a2 = sum(100 * (((1 / rr[hh == h]).mean() + up / R.R_MIN) / ((hh == h).sum() / n_direct) - 1) * share[h] for h in use)
    print(f"  with a share of {100*up:.2f}% of the failures of every hour at r = {R.R_MIN}: ratio {d/a2:.1f}, with the training runs {d/(a2+TRAIN):.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    procs, t0 = ap.parse_args().procs, time.time()
    base = stage("day_ac", "base.pkl")
    analysis(3, A.SEEDS["base"], 10**6, {h: base[h, 0] for h in range(24)}, stage("day_ac", "schedules.pkl"), stage("day_ac_routing", "test", "ac.pkl"), procs)
    print(f"elapsed {time.time()-t0:.0f} s")
