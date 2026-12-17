#!/usr/bin/env python3
"""Error level of the anytime-valid bound with the variance of a pilot if every input above the level of the score goes to the AC model with a
probability of at least 0.05 (IEEE 118-bus system, AC model, days 3 and 4, schedule without action).

Run:   python3 -I ac_model_studies/error_bounds/bound_coverage_floor.py [--procs 8]     (--quick runs 250 sequences of one synthetic population and writes no table)
It makes no run of a cascade model. It needs the stored direct runs, the stored routed runs, and the scores of the direct failures that
random_accurate_runs_level.py stores. It writes tables/ac_model_studies/day_ac_coverage_floor.dat. numpy and scipy only.

Question. bound_coverage.py found that the bound with the raised variance of a pilot (20 repetitions, raised 1.878 times) lies below the true value too
often at two hours, and a second calculation with separate code and more sequences found a third. At these hours, failures that go to the AC model with a
probability r below 0.02 hold a few percent of the risk but most of the second moment, and most pilots do not meet them. A floor on r limits the weight
1/r of such a failure. Does the bound keep its level at every hour with a floor of 0.05, and how many AC runs does the floor add?

WRITTEN AFTER THE RESULTS OF bound_coverage.py HAD BEEN READ, AND BEFORE ANY SEQUENCE WITH A FLOOR WAS RUN. The floor of 0.05 is no new choice.
The random routing of random_accurate_runs_one_hour.py, run on December 11, 2026, used the same probability outside its margin. The test uses the same
failures that showed the problem, so it can show that the floor removes this cause, and it is no test on new data.

Populations. Those of the harder test of bound_coverage.py. Each failure of the 1,000,000 direct runs of an hour stands for one in 1,000,000 inputs.
Only the failures above the level that 2% of the inputs exceed are kept (estimator B). With the floor f, a failure has the value 1/r' with the probability
r', r' = max(r, f), and r is the stored routing rule min(1, max(0.002, 3 sqrt(score))). The stored sample of the routed runs cannot be used for this test,
since the outcomes of its inputs that were not sent to the AC model are unknown.

Method. Every rule of bound_coverage.py is unchanged (functions of that script): blocks of 240,000 inputs, a pilot of 20 repetitions for each sequence,
the factor 1.878, up to 400 repetitions, delta = 5%, the safeguard, and the nominal level of 1.25%. There are 10,000 sequences at each of the 47 hours.

Rule for the outcome, set in advance, the one of bound_coverage.py. With the floor of 0.05, the bound "keeps its level" if the pooled share of errors is at
most 1.25% and no hour lies significantly above it (one-sided exact test at level 0.05/47), "mostly keeps its level" if only the first condition holds,
and "does not keep its level" otherwise. As information, the same for a floor of 0.10.

AC runs. The expected number of AC runs above the level with the floor is the sum of r'/r over the stored inputs that went to the AC model. The runs for a 10%
coefficient of variation and the gains follow the formulas of random_accurate_runs_gains.py (direct failures, 163,822 training runs), without intervals.

Limits. Those of bound_coverage.py. The bound covers the risk above the level only. The nominal level is that of one bound at one hour.
Seeds: 20261385 (sequences), 20261386 (pilots), 20261387 (resamples of the hours); the entropy of a floor is (seed, 1000 f).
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
import bound_coverage as C
import random_accurate_runs as R
import random_accurate_runs_level as L
import stratified_sampling_day as gd

FLOORS, N_SEQ = (0.05, 0.10), 10000                                   # the first one is the main test
SEEDS = dict(sequence=20261385, pilot=20261386, hours=20261387)


def with_floor(pops, f):
    """The failures above the level, each with the value 1/r' and the probability r' = max(r, f)."""
    out = {}
    for key, a in pops.items():
        up = a["X"][-1] > 0
        r = np.maximum(a["r"][up], f)
        out[key] = dict(n=a["n"], X=(1.0 / r)[None], r=r, l=a["l"], e=a["e"])
    return out


def costs(pops, floors):
    """By (day, hour): direct runs for a 10% coefficient of variation, and for every floor the share of the inputs that go to the AC model and the AC runs."""
    out = {}
    for d in (3, 4):
        before, _, P, _, _, n_direct = L.load_day(d)
        for h in R.thresholds(before)[0]:
            a, q = P[h], pops[d, h]
            up, rs = a["p"] >= q["e"], q["r"][q["X"][-1] > 0]
            risk = rs.size / q["n"]
            row = [100 * (q["n"] / q["r"].size - 1)]
            for f in floors:
                m = (np.maximum(a["r"][up], f) / a["r"][up]).sum() / a["n"]
                row.append((m, 100 * max((1 / np.maximum(rs, f)).mean() / risk - 1, 0) * m + 1))
            out[d, h] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0, say = time.time(), lambda t: print(t, flush=True)
    say("=" * 100)
    say("Error level of the anytime-valid bound with a floor on the routing probability above the level, days 3 and 4" + (", QUICK TEST" if args.quick else "") + time.strftime(", started %Y-%m-%d %H:%M"))
    k = C.inflation()
    say(f"inflation factor {k:.4f}, pilots of {C.G.PILOT} repetitions, up to {C.G.TMAX} repetitions, {C.M_INPUT} inputs in one repetition")
    if args.quick:
        g = np.random.default_rng(1)
        pops = {(0, 0): dict(n=10 ** 6, r=(r := np.minimum(1.0, np.concatenate([g.uniform(0.1, 1.0, 95), np.full(5, 0.01)]))), X=(1.0 / r)[None], l=0, e=0)}
    else:
        pops = C.direct_populations(args.procs)
    with get_context("spawn").Pool(args.procs) as pool:
        C.benchmark(pool, k, say)
        if not args.quick:
            c = costs(pops, (0.0,) + FLOORS)
            for d in (3, 4, None):
                rows = [v for key, v in c.items() if d in (None, key[0])]
                direct, n = sum(v[0] for v in rows), len(rows)
                say("-" * 100)
                say(f"{'both days' if d is None else f'day {d}'}, {n} hours, direct sampling {direct:.4e} runs")
                for j, f in enumerate((0.0,) + FLOORS):
                    need = sum(v[1 + j][1] for v in rows)
                    say(f"    floor {f:.2f}, AC runs for 1,000 inputs (mean over the hours) {1000 * np.mean([v[1 + j][0] for v in rows]):.3f}, AC runs for a 10% coefficient of variation {need:.4e}, "
                        f"{need / sum(v[1][1] for v in rows):.2f} times those without a floor; direct over routed {direct / need:.1f}, with the training runs {direct / (need + L.TRAIN):.1f}")
        table = {}
        for f in FLOORS:
            part = with_floor(pops, f)
            res = C.run(pool, part, ([SEEDS["sequence"], int(1000 * f)], [SEEDS["pilot"], int(1000 * f)]), 250 if args.quick else N_SEQ, k)
            rows = C.summary(part, res, 1)
            say("-" * 100)
            say(f"Floor {f:.2f}, failures with r below the floor {sum((a['r'][a['X'][-1] > 0] < f).sum() for a in pops.values())} of {sum((a['X'][-1] > 0).sum() for a in pops.values())} above the level, at "
                f"{sum((a['r'][a['X'][-1] > 0] < f).any() for a in pops.values())} hours")
            C.describe(f"B, inputs above the level, floor {f:.2f}, failures of the direct runs", rows, np.random.default_rng([SEEDS["hours"], int(1000 * f)]), say,
                       "OUTCOME BY THE PRESET RULE" if f == FLOORS[0] else "by the same rule")
            C.by_hour(rows, part, say)
            table[f] = rows
    if not args.quick:
        gd.write_table(folders.table("ac_model_studies", "day_ac_coverage_floor.dat"), ["day", "h", "v_floor05", "error_floor05", "v_floor10", "error_floor10"],
                       [[d, h] + [x for f in FLOORS for x in (table[f][d, h]["v"], table[f][d, h]["k"] / table[f][d, h]["m"])] for d, h in pops])
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
