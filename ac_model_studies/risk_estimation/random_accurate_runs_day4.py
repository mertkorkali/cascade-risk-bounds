#!/usr/bin/env python3
"""The random routing of random_accurate_runs.py on a second test day, with every setting unchanged (IEEE 118-bus system, AC model, schedule
without action).

Run:   python3 -I ac_model_studies/risk_estimation/random_accurate_runs_day4.py [--procs 20] [--quick]
It needs dl/case118.m, trained_score.npz, the training runs in build/day_ac_routing/ (for their number), and the stored direct and
routed runs of day 3 (for the ratio over both days). Stage results are stored in build/day_ac_routing_day4/. It writes
tables/ac_model_studies/day4_ac_routing.dat. --quick tests the code with small numbers and other seeds on day 3 and writes no table.

Question. random_accurate_runs.py tested its estimator on day 3, whose stored direct runs had been read before its design. Does the estimator
keep its gain, and does it agree with direct sampling, on a day for which nothing had been computed?

Estimator. All settings are those of random_accurate_runs.py: the fast model, the classifier in trained_score.npz (trained on days 1 and 2
and not fitted again), the rule r = min(1, max(0.002, 3 sqrt(p))), 3,000,000 inputs at each hour, the choice of the threshold (among
500, 750, ..., 4,000 MWh the one whose risk in the direct runs is nearest to 1e-4), and the omission of hours with a risk below 5e-5 there.
Nothing was changed after the results of day 3 were read.

Day 4. The spring/fall weekday load profile of the IEEE Reliability Test System, in percent of the daily peak from midnight 63, 62, 60, 58, 59,
65, 72, 85, 95, 99, 100, 99, 93, 92, 90, 88, 90, 92, 96, 98, 96, 90, 80, 70, scaled to the same peak as days 1 to 3, and 100% of day 1's
solar output. The schedule is the schedule without action of verified_actions.py (reserve 0.10, post-outage limits at the trip thresholds, losses
covered), computed by the same functions. Days 1 to 3 have other load profiles, and their solar output is 100%, 60%, and 140%.

Set on December 12, 2026, and stored before the first run of this script on day 4. The results of day 3 had been read. The profiles of day 4
were chosen for another study (stratified_design.py), and no result of any script for day 4 had been read.

Steps
1. Direct reference, 1,000,000 direct runs at each hour with the functions of verified_actions.py.
2. The routed estimator and the comparisons (a) to (e) of random_accurate_runs.py, with its functions.
3. The ratio of direct to routed AC runs over both test days, with the training runs counted once. The 95% intervals come from 2,000 resamples
   with Poisson counts, as in random_accurate_runs.py.
4. The routing probabilities of the failures of the direct runs, with the functions of random_accurate_runs_missed.py.
The results of both days are stated side by side, whatever they are.
Seeds: 20261321 (inputs and routing), 20261322 (times), 20261323 (bootstrap), 20261324 (direct runs), 20261325 (bootstrap over both days).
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

RTS_SPRING_FALL_WEEKDAY = np.array([63, 62, 60, 58, 59, 65, 72, 85, 95, 99, 100, 99, 93, 92, 90, 88, 90, 92, 96, 98, 96, 90, 80, 70]) / 100.0
gd.PROFILE[4] = (RTS_SPRING_FALL_WEEKDAY, 1.0)                        # load profile, solar output relative to day 1 (also set in every worker)
SEEDS = dict(pool=20261321, time=20261322, boot=20261323, direct=20261324, both=20261325)
N_DIRECT = 10 ** 6


def start(days, schedules):
    R._init(days, schedules)


def start_direct(day, schedules):
    A._init(day, schedules)


def needs(P, before, use, rng):
    """AC runs for a 10% coefficient of variation summed over the hours, direct and routed; first the estimate, then the resamples."""
    D, Q = np.zeros(1 + R.N_BOOT), np.zeros(1 + R.N_BOOT)
    for h, l in use.items():
        a, B = P[h], before[h]
        k, n, M_ = A.count(B, l), a["n"], len(a["r"])
        pd = np.concatenate([[k], np.maximum(rng.poisson(k, R.N_BOOT), 0.5)]) / B["n"]
        Y = ((a["ens"].max(0) > l) / a["r"])
        Y = Y[Y > 0]
        w = np.concatenate([np.ones((1, Y.size)), rng.poisson(1.0, (R.N_BOOT, Y.size))])
        p = np.maximum((w * Y).sum(1) / n, 1e-9)
        D += 100 * (1 - pd) / pd
        Q += 100 * np.maximum((w * Y ** 2).sum(1) / n - p * p, 0) / p ** 2 * np.concatenate([[M_], rng.poisson(M_, R.N_BOOT)]) / n + 1
    return D, Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0, ctx, say = time.time(), get_context("spawn"), lambda t: print(t, flush=True)
    d, n, n_direct, add = (3, 10 ** 5, 2 * 10 ** 4, 5000) if args.quick else (4, R.N_INPUT, N_DIRECT, 0)
    seeds = {k: v + add for k, v in SEEDS.items()}
    build = os.path.join(HERE, "build", "day_ac_routing_day4" + ("_quick" if args.quick else ""))
    os.makedirs(build, exist_ok=True)
    path = lambda k: os.path.join(build, k + ".pkl")
    say("=" * 100)
    say(f"Random routing with unchanged settings on day {d}" + (" (QUICK TEST, small numbers)" if args.quick else ""))
    if not os.path.exists(path("schedules")):
        with ctx.Pool(min(args.procs, 24), start_direct, (d, {})) as pool:
            gd.store(path("schedules"), {(h, k): v for h, k, v in pool.imap_unordered(A.schedule_task, [(h, 0) for h in range(24)])})
        say(f"schedules stored, {time.time() - t0:.0f} s")
    sched = gd.load(path("schedules"))
    if not os.path.exists(path("direct")):
        with ctx.Pool(args.procs, start_direct, (d, sched)) as pool:
            gd.store(path("direct"), A.direct(pool, [(h, 0) for h in range(24)], n_direct, seeds["direct"]))
        say(f"direct runs stored, {time.time() - t0:.0f} s")
    base = gd.load(path("direct"))
    before = {h: base[h, 0] for h in range(24)}
    use, left = R.thresholds(before)
    m = R.load_model(R.MODEL)
    with ctx.Pool(args.procs, start, ((d,), {(d,) + k: v for k, v in sched.items()})) as pool:
        P, T = R.routed(pool, build, d, use, m, n, seeds, say)
    R0, R1 = (gd.load(os.path.join(HERE, "build", "day_ac_routing", k + ".pkl")) for k in ("round0", "round1"))
    write = gd.write_table
    gd.write_table = lambda p, *a: write(p.replace("day_ac_routing.dat", "day4_ac_routing.dat"), *a)
    R.report(P, T, before, use, left, R0, R1, seeds["boot"], not args.quick, say)
    train = sum(len(a["r"]) for r in (R0, R1) for a in r.values())
    rng = np.random.default_rng(seeds["both"])
    b3 = gd.load(os.path.join(HERE, "build", "day_ac", "base.pkl"))
    b3 = {h: b3[h, 0] for h in range(24)}
    days = {3: needs(gd.load(os.path.join(HERE, "build", "day_ac_routing", "test", "ac.pkl")), b3, R.thresholds(b3)[0], rng), d + 10 * args.quick: needs(P, before, use, rng)}
    q = lambda x: "{:.1f} [{:.1f}, {:.1f}]".format(x[0], *R.ci(x[1:]))
    say("-" * 100)
    for k, (D, Q) in days.items():
        say(f"day {k}: AC runs for a 10% coefficient of variation at each hour: direct {D[0]:.3e}, routed {Q[0]:.3e}; ratio {q(D / Q)}, with the {train:,} training runs {q(D / (Q + train))}")
    D, Q = (sum(v[j] for v in days.values()) for j in (0, 1))
    say(f"both days: direct {D[0]:.3e}, routed {Q[0]:.3e}; ratio {q(D / Q)}, with the training runs counted once {q(D / (Q + train))}")
    say("-" * 100)
    M.analysis(d, seeds["direct"], n_direct, before, sched, P, args.procs)
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
