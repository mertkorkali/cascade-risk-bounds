#!/usr/bin/env python3
"""A second direct reference for the test day of stratified_design.py (AC cascade model, IEEE 118-bus system).

Run:   python3 -I ac_model_studies/risk_estimation/stratified_design_second_reference.py [--procs 11]      after stratified_design.py, whose stage results it reads
It prints its numbers only. numpy and scipy only. The new runs are stored in build/day_ac_design/second.pkl and reused.

This script was written on December 12, 2026, after the results of stratified_design.py on day 4 were read. It changes neither the design nor
its results. Reason: the sum of the 24 estimates of the design is 1.040 times that of the direct runs (+1.92 standard errors). The families with
two outages cause this difference (+2.26 standard errors), and on day 3 they showed one in the same direction (+2.44). The estimates are unbiased by
construction, but an error in the code, in either sampler, could cause such a difference. Two tests, set before their first run:
  (1) Families. 2e7 initiating events are drawn by the rule of direct sampling, without any cascade run. The number of events in each class of
      families (hour 12 of day 4) and in four parts of all families is compared with the exact probabilities mu by chi-square tests.
  (2) Second reference. 400,000 new direct runs with an initiating outage at each hour, which stand for 800,000 direct runs, since no failure had no
      outage. The thresholds are those of the first reference, so these runs had no part in choosing them. The sum of the 24 risks is compared with
      the design and with the first reference, in all and for one and two outages. An absolute difference between the design and the second reference
      of more than 1.96 standard errors in the sum of all families would count as a sign of an error.
After the run, the comparison by hour was limited to the hours with a failure, since it gave an undefined value for one outage. The runs and all other
numbers are unchanged, and the archived log comes from the stored runs, which took 1,799 s with 11 processes.
Seeds: 20261278 (second reference), 20261279 (families).
"""
import os, sys, time, argparse
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import stratified_design as R                                        # sets one thread before numpy is imported
import numpy as np
from scipy import stats

N_OUT, N_EVENTS = 400000, 2 * 10 ** 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=11)
    procs, day, t0 = ap.parse_args().procs, R.TEST_DAY, time.time()
    load = lambda name: R.gd.load(os.path.join(R.BUILD, name + ".pkl"))
    sch, D = load(f"schedules_{day}")
    X, pilot, main_runs, first = load(f"screens_{day}")[0], load(f"pilot_{day}"), load(f"main_{day}")[1], load("direct")
    L, K, N = R.thresholds(first)
    C = [R.classes(X[h], L[h]) for h in range(24)]
    q = [R.mixture(pi) for pi in R.update(np.array([R.prior_of(c, R.PRIOR) for c in C]), pilot, L, D)]
    # (1) families of direct sampling
    rng, n = np.random.default_rng(20261279), np.zeros(R.NF)
    for _ in range(20):
        n += np.bincount(R.family_index(rng.standard_normal((N_EVENTS // 20, 3)), R.NL)[0], minlength=R.NF)
    part = np.where(np.arange(R.NF) == 0, 0, np.where(R.SINGLE, 1, 2 + (np.arange(R.NF) % 2)))
    for name, c in (("classes at 12 h", C[12]), ("no outage, one outage, and two halves of the pairs", part), ("all families", np.arange(R.NF))):
        u = np.unique(c, return_inverse=True)[1]
        a, b = np.bincount(u, weights=n), np.bincount(u, weights=R.MU) * N_EVENTS
        x = float(((a - b) ** 2 / b).sum())
        print(f"families of {N_EVENTS:.0e} direct draws against mu, {name}: {a.size} groups, chi-square {x:.1f}, p-value {stats.chi2.sf(x, a.size - 1):.3f}", flush=True)
    # (2) second reference
    second = R.direct_runs("second", day, sch, procs, N_OUT, True, np.random.SeedSequence(20261278))
    K2 = np.array([np.bincount(second[h]["fam"][~(second[h]["e"] <= L[h])], minlength=R.NF) for h in range(24)])
    N2 = np.array([second[h]["n"] for h in range(24)], float)
    for name, s in (("all families", np.ones(R.NF, bool)), ("one outage", R.SINGLE), ("two outages", ~R.SINGLE)):
        d, v = np.zeros(24), np.zeros(24)
        for h in range(24):
            f, e, _ = main_runs[h]
            w = np.where(e <= L[h], 0.0, R.MU[f] / q[h][f]) * s[f]
            d[h], v[h] = w.mean(), w.var() / w.size
        k1, k2 = K[:, s].sum(1), K2[:, s].sum(1)
        p1, p2, v1, v2 = k1 / N, k2 / N2, k1 / N ** 2, k2 / N2 ** 2
        both, vb = (k1 + k2) / (N + N2), (k1 + k2) / (N + N2) ** 2
        z = lambda a, va, b, vb_: (a.sum() - b.sum()) / np.sqrt(va.sum() + vb_.sum())
        use = v + v2 > 0                                             # at some hours no failure had a single outage
        zh = (d - p2)[use] / np.sqrt((v + v2)[use])
        print(f"{name}: sum of the 24 risks: design {d.sum():.4e} (standard error {np.sqrt(v.sum()):.1e}), first reference {p1.sum():.4e} ({k1.sum():.0f} failures), second reference "
              f"{p2.sum():.4e} ({k2.sum()} failures); design / second {d.sum() / p2.sum():.3f} ({z(d, v, p2, v2):+.2f} standard errors), first / second {p1.sum() / p2.sum():.3f} "
              f"({z(p1, v1, p2, v2):+.2f}), design / both references {d.sum() / both.sum():.3f} ({z(d, v, both, vb):+.2f}); by hour, design against second: within 1.96 standard errors at "
              f"{(np.abs(zh) < 1.96).sum()} of {zh.size} hours, sum of squares {(zh ** 2).sum():.1f} (p-value {stats.chi2.sf((zh ** 2).sum(), zh.size):.2f})", flush=True)
    i2 = [R.implied(q[h], K2[h], N2[h]) for h in range(24)]
    p = K2.sum(1) / N2
    D2 = (100 * (1 - p) / p).sum()
    print(f"second reference: direct runs for a 10% coefficient of variation {D2:.3e}, implied runs of the design {sum(i2) + 24 * R.N_PILOT:.3e}, ratio {D2 / (sum(i2) + 24 * R.N_PILOT):.1f}; failures from "
          f"families without any sign {int(sum(K2[h][X[h, 0] < R.NO_SIGN].sum() for h in range(24)))} of {K2.sum()}, without a trip in any DC screen {int(sum(K2[h][X[h, 1] == 0].sum() for h in range(24)))}")
    print(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
