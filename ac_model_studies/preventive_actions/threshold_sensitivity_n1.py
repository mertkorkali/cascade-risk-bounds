#!/usr/bin/env python3
"""Trip thresholds 10% lower for the schedules with N-1 constraints (IEEE 118-bus system, AC cascade model, days 3 and 4).

Run:   python3 -I ac_model_studies/preventive_actions/threshold_sensitivity_n1.py [--procs 24] [--runs 500000]
It needs dl/case118.m and the stored schedules of n1_dispatch.py, n1_dispatch_with_risk_limit.py, and n1_dispatch_double_outages.py.

Question. The actions of n1_dispatch_with_risk_limit.py and the dispatch with limits after all pairs of outages (variants F and S of n1_dispatch_double_outages.py) meet
Pr(ENS > 500 MWh) <= 1e-4, larger loss of the two collapse rules, at 45 to 47 of the 48 hours of days 3 and 4. Their flow limits use the trip thresholds of the model,
which are assumed. At how many hours do the same schedules stay below the limit if all thresholds are 10% lower, and which of them is the least sensitive?

Method. New direct runs (500,000 for every hour and schedule) with all trip thresholds multiplied by 0.9, for AC N-1 secure dispatch, the verified actions, F, and S. The
schedules do not change. Nothing is verified here, since the runs are no sequential test.
Known before this script was stored. All results of the three scripts at the assumed thresholds, and that the actions of verified_actions.py (without N-1 constraints)
exceed the limit at 16 of 24 hours of day 3 with thresholds 10% lower. No run of the schedules of this script with other thresholds had been made, apart from a functional
test with 5,000 runs an hour on day 3.

Outcome, set in advance. For every schedule and day the number of hours with (i) the estimate above 1e-4, (ii) the whole exact 95% interval above 1e-4, and (iii) the whole
interval below 1e-4, and the mean risk. The verified actions and S are compared by their mean risk over the 48 hours with a 95% interval for the ratio from 2,000
resamples of the numbers of failures (Poisson).

Limits. One change of one assumption. The schedules were not made for lower thresholds, so an hour above the limit does not show that no action would meet it.
Seeds: 20261721 (day 3) and 20261722 (day 4), one child for every schedule, and 20261723 for the resamples.
"""
import os, sys, time, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))                         # root of the repository
sys.path.insert(0, ROOT)
import folders
import numpy as np
from multiprocessing import get_context
import stratified_sampling_day as gd
import verified_actions as A
import n1_dispatch_double_outages as D

KINDS, FACTOR, EPS, ELL, SEED = ("n1", "act", "F", "S"), 0.9, 1e-4, 500.0, {3: 20261721, 4: 20261722}
NAMES = {"n1": "N-1 secure dispatch", "act": "verified actions", "F": "limits for all pairs at the forecast", "S": "limits for all pairs at three net-load levels"}
OUT = os.path.join(ROOT, "build", "threshold_sensitivity_n1")


def schedules(day):
    S = {k: s for k, s in D.stored(day)[0].items() if k[1] in KINDS}
    for v in "FS":
        for h in range(24):
            S[h, v] = D.chosen(gd.load(os.path.join(ROOT, "build", "day_ac_n1_double" + D.NAME[day], f"rounds_{v}_{h}.pkl"))[4])
    return S


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--procs", type=int, default=24); q.add_argument("--runs", type=int, default=500000)
    q.add_argument("--days", default="3,4"); q.add_argument("--only_tables", action="store_true")
    a = q.parse_args(); os.makedirs(OUT, exist_ok=True)
    days, R = [int(d) for d in a.days.split(",")], {}
    for d in days:
        S, t0 = schedules(d), time.time()
        for k, seed in zip(KINDS, np.random.SeedSequence(SEED[d]).generate_state(len(KINDS), np.uint64)):
            p = os.path.join(OUT, f"day{d}_{k}.pkl")
            if not os.path.exists(p) and not a.only_tables:
                with get_context("spawn").Pool(a.procs, A._init, (d, S)) as pool:
                    gd.store(p, A.direct(pool, [(h, k) for h in range(24)], a.runs, int(seed), FACTOR))
                print(f"day {d} {NAMES[k]}: stored, {time.time()-t0:.0f} s", flush=True)
            R[d, k] = gd.load(p)
    print(f"Direct runs with all trip thresholds multiplied by {FACTOR}: Pr(ENS > {ELL:g} MWh), larger loss of both collapse rules, limit {EPS:g}")
    for k in KINDS:
        for d in days:
            x = np.array([[h, (np.maximum(r["u"], r["l"]) > ELL).sum(), (np.asarray(r["l"]) > ELL).sum(), r["n"]] for (h, _), r in sorted(R[d, k].items())], float)
            p = x[:, 1] / x[:, 3]; I = np.array([A.interval(int(b), int(n)) for b, n in x[:, [1, 3]]])
            print(f"   day {d} {NAMES[k]:<46} above the limit at {(p > EPS).sum():2d} hours by the estimate and {(I[:, 0] > EPS).sum():2d} by the whole interval, below by the whole interval at {(I[:, 1] < EPS).sum():2d}; "
                  f"mean risk {p.mean():.2e}, largest {p.max():.2e} at {int(x[p.argmax(), 0])} h, {int(x[:, 1].sum())} failures; hours above by the estimate {np.flatnonzero(p > EPS).tolist()}; separation rule alone above at {(x[:, 2] / x[:, 3] > EPS).sum()} hours")
    rng = np.random.default_rng(20261723)
    c = {k: sum(sum((np.maximum(r["u"], r["l"]) > ELL).sum() for r in R[d, k].values()) for d in days) for k in KINDS}
    b = rng.poisson(c["act"], 2000) / np.maximum(rng.poisson(c["S"], 2000), 1)
    print(f"   mean risk of the verified actions over that of S, all hours: {c['act']/max(c['S'], 1):.2f} [{np.quantile(b, 0.025):.2f}, {np.quantile(b, 0.975):.2f}]")


if __name__ == "__main__":
    main()
