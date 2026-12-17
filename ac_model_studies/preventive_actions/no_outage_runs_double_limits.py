#!/usr/bin/env python3
"""Cascades without an initiating outage under the AC N-1 secure dispatch, alone and with flow limits after double outages (IEEE 118-bus system, AC cascade model,
days 3 and 4).

Run:   python3 -I ac_model_studies/preventive_actions/no_outage_runs_double_limits.py [--procs 14] [--only_tables]
It needs dl/case118.m, the stored schedules of the three dispatch studies, and the stored runs of utility_outage_rates.py and double_outage_limits_utility_rates.py
(build/day_ac_utility_rates/ and build/day_ac_n1_double_utility/). The runs without an outage are stored in build/no_outage_runs_double_limits/.

Question. utility_outage_rates.py verified the actions at one event in ten years at 47 of 48 hours for all cascades, since its stage "added" made 63.1 million
runs without an initiating outage (forecast errors alone can load a branch above its trip threshold). double_outage_limits_utility_rates.py makes such runs for
neither of its variants, so its count of verified hours covers only cascades that start with an outage. How many hours remain verified for variant S (limits after
double outages at three points of the net load) if cascades without an initiating outage are included, and how does this part change the number of hours at which
the AC N-1 secure dispatch lies above the limit?

Set on December 14, 2026, and stored before any run of S or F at the outage rates of the utilities and before any run of this program.

Method. Function task_none of utility_outage_rates.py without a change, with its seed 20261492, so S, the AC N-1 secure dispatch, and the verified actions face the
same inputs. The loss is the larger one of the two collapse rules.
  S    For each hour, the bound b of the risk of cascades that start with an outage is that of utility_outage_rates.py (level 0.025/(48 x 3) for each failure
       probability). The number of runs without an outage is 1.35 times the number with which no failure would verify the sum of both parts below one event in ten
       years at the rates of BPA, rounded up to 100,000 (the rule of the stage "added"). If b is above the limit for BPA, the rates of NYISO are used; if it is
       above for both, no run is made. At most 3,000,000 runs are made at an hour. An hour is verified for a utility if b plus the exact upper limit of the failure
       probability without an outage (level 0.025/48) lies below the limit. All statements on S hold jointly with a confidence of at least 95%.
  n1   1,000,000 runs at each hour. The risk of an hour is the estimate for cascades that start with an outage plus (1 - the sum of the rates) times the share of failures without
       an outage. Outcome: the number of hours at which this sum lies above one event in ten years, for both utilities, with and without the second part.
Both outcomes are stated as they are.
Limits. Those of utility_outage_rates.py. The N-1 secure dispatch was not chosen with regard to forecast errors, and S was designed for the assumed outage rates.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, ROOT)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
from scipy import stats
import stratified_sampling_day as gd
import verified_actions as A
import utility_outage_rates as U
import n1_dispatch_double_outages as D

FROM, OUT = os.path.join(ROOT, "build", "day_ac_n1_double_utility"), os.path.join(ROOT, "build", "no_outage_runs_double_limits")
DAYS, HOURS, PART, MOST, N1, LEVEL = (3, 4), range(24), 2000, 3_000_000, 1_000_000, U.DELTA / 48
say = lambda t: print(t, flush=True)


def schedules(day):
    base = D.stored(day)[0]
    S = {(h, "n1"): base[h, "n1"] for h in HOURS}
    for h in HOURS:
        S[h, "S"] = D.chosen(gd.load(os.path.join(ROOT, "build", "day_ac_n1_double" + D.NAME[day], f"rounds_S_{h}.pkl"))[4])
    return S


def part(r, u):
    return U.bound(r["fail"][:, 0], r["n"], U.rates(u), U.DELTA / (48 * 3))


def number(r):
    """Runs without an outage for S at one hour."""
    for u in ("BPA", "NYISO"):
        b = part(r, u)
        if b < U.LIMIT:
            return int(min(MOST, np.ceil(1.35 * -np.log(LEVEL) / (U.LIMIT - b) / 1e5) * 1e5))
    return 0


def task(a):
    h, n, f, sec = U.task_none(a)
    return h, a[1], n, f, sec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=14); ap.add_argument("--only_tables", action="store_true")
    a, t0 = ap.parse_args(), time.time(); os.makedirs(OUT, exist_ok=True)
    say(f"Cascades without an initiating outage; started {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    cells = [(d, h) for d in DAYS for h in HOURS]
    R = {(d, h): gd.load(os.path.join(FROM, f"day{d}_{h}.pkl"))["S"] for d, h in cells}
    Q = {(d, h): r for d in DAYS for (h, k), r in gd.load(os.path.join(ROOT, "build", "day_ac_utility_rates", f"day{d}.pkl")).items() if k == "n1"}
    n = {(d, h, "S"): number(R[d, h]) for d, h in cells}; n.update({(d, h, "n1"): N1 for d, h in cells})
    say(f"runs of S: {sum(n[d, h, 'S'] for d, h in cells):.3e}, from {min(n[d, h, 'S'] for d, h in cells)} to {max(n[d, h, 'S'] for d, h in cells)} at an hour; runs of the AC N-1 secure dispatch: {48 * N1:.3e}")
    for d in DAYS:
        path = os.path.join(OUT, f"none{d}.pkl")
        if not os.path.exists(path) and not a.only_tables:
            K = {(h, k): [0, np.zeros(3, int), 0.0] for h in HOURS for k in ("S", "n1")}
            tasks = [(h, k, s, PART) for h, k in K for s in np.random.SeedSequence([U.SEED + 1, d, h]).spawn(n[d, h, k] // PART)]
            with get_context("spawn").Pool(a.procs, A._init, (d, schedules(d))) as pool:
                for h, k, m, f, sec in pool.imap_unordered(task, tasks, chunksize=4):
                    K[h, k][0] += m; K[h, k][1] += f; K[h, k][2] += sec
            gd.store(path, K); say(f"day {d} stored, {time.time() - t0:.0f} s")
    K = {(d, h, k): x for d in DAYS for (h, k), x in gd.load(os.path.join(OUT, f"none{d}.pkl")).items()}
    assert all(K[c][0] == n[c] for c in K), "numbers of runs"
    for k in ("S", "n1"):
        x = [K[d, h, k] for d, h in cells]
        say(f"{k}: {sum(v[1][0] for v in x)} failures in {sum(v[0] for v in x):.3e} runs (uniform rule {sum(v[1][1] for v in x)}, local rule {sum(v[1][2] for v in x)}), {sum(v[2] for v in x) / 3600:.1f} core-hours; hours with a failure: "
            + (", ".join(f"{h} h of day {d}: {K[d, h, k][1][0]} of {K[d, h, k][0]}" for d, h in cells if K[d, h, k][1][0]) or "none"))
    for u in U.UTILITY:
        b = {c: part(R[c], u) for c in cells}
        t = {c: b[c] + (stats.beta.ppf(1 - LEVEL, K[c + ("S",)][1][0] + 1, K[c + ("S",)][0] - K[c + ("S",)][1][0]) if K[c + ("S",)][0] else 1.0) for c in cells}
        no = [f"{h} h of day {d}" for d, h in cells if t[d, h] > U.LIMIT]
        say(f"{u}, S: verified below one event in ten years at {sum(v <= U.LIMIT for v in b.values())} of 48 hours for cascades that start with an outage and at {sum(v <= U.LIMIT for v in t.values())} for all cascades "
            f"(jointly with a confidence of at least 95%); not at {no or 'none'}")
        est = {c: U.weighted(Q[c]["fail"][:, 0], Q[c]["n"], U.rates(u))[0] for c in cells}
        both = {c: est[c] + (1 - U.rates(u).sum()) * K[c + ("n1",)][1][0] / K[c + ("n1",)][0] for c in cells}
        say(f"{u}, n1: above one event in ten years at {sum(v > U.LIMIT for v in est.values())} hours for cascades that start with an outage and at {sum(v > U.LIMIT for v in both.values())} for all cascades; "
            f"mean risk {np.mean(list(est.values())):.2e} and {np.mean(list(both.values())):.2e}")
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
