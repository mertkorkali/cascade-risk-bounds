#!/usr/bin/env python3
"""Risk of the AC N-1 secure dispatch with flow limits after double outages at the outage rates of two utilities (IEEE 118-bus system, AC cascade model, days 3
and 4).

Run:   python3 -I ac_model_studies/preventive_actions/double_outage_limits_utility_rates.py [--procs 14] [--stage all|test|runs|tables]
It needs dl/case118.m and the stored schedules of n1_dispatch.py, n1_dispatch_with_risk_limit.py, and n1_dispatch_double_outages.py, and for the test and the
comparison the stored runs of utility_outage_rates.py (build/day_ac_utility_rates/).

Question. At the assumed outage rates, flow limits after all harmful double outages met the limit of 1e-4 at 47 of the 48 hours of days 3 and 4 (variant S, three
points of the net load) and at 45 hours (variant F, forecast alone). The verified actions also met it at 47 hours and, in utility_outage_rates.py, one event in
ten years at the outage rates of two utilities at 47 hours. Does the dispatch with the limits after double outages meet this second limit as well?

Set on December 14, 2026, and stored before any run of S or F with these rates. All results of utility_outage_rates.py and of n1_dispatch_double_outages.py had
been read. Either answer is stated as it is, for both variants.

Method. As in utility_outage_rates.py, whose functions are used without a change: the rates of BPA and NYISO, the groups of branches (one branch, two that share a
bus, three that are connected), 200,000, 40,000, and 40,000 runs an hour, the limit of one event in ten years (1/87,600 an hour), the interval of Fay and Feuer, and
the exact bound with the level 0.025/(48 x 3) for each of the three failure probabilities. The random numbers are those of the runs of that script, so all four
schedules face the same inputs and outages.
Outcome, for each variant and utility: the number of hours at which the estimate lies above the limit, and the number at which the bound lies below it (verified,
jointly with a confidence of at least 97.5% for each variant). Both numbers also for 1e-4, and for each collapse rule alone. The mean risk over the 48 hours is
compared with those of the other two schedules by the ratio alone.
Test before the results are read: one hour of the AC N-1 secure schedule (3 h of day 3) is run again and must give the stored counts and the same failing sets.
Limits. Those of utility_outage_rates.py: cascades that start with an outage only, rates of other networks, assumed trip thresholds and collapse rules.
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
import stratified_sampling_day as gd
import utility_outage_rates as U
import n1_dispatch_double_outages as D

OUT = os.path.join(ROOT, "build", "day_ac_n1_double_utility")
VAR, NAMES = ("S", "F"), dict(S="limits after double outages, three net loads", F="limits after double outages, forecast", n1="AC N-1 secure schedule", action="verified actions")
DAYS, HOURS = (3, 4), range(24)
say = lambda t: print(t, flush=True)


def schedules(day):
    S = {(h, "n1"): D.stored(day)[0][h, "n1"] for h in (3,)} if day == 3 else {}
    for h in HOURS:
        for v in VAR:
            S[h, v] = D.chosen(gd.load(os.path.join(ROOT, "build", "day_ac_n1_double" + D.NAME[day], f"rounds_{v}_{h}.pkl"))[4])
    return S


def run(pool, day, h, keys):
    """All runs of one hour for these schedules, with the seeds of utility_outage_rates.py."""
    R = {k: dict(n=np.zeros(3, int), fail=np.zeros((3, 3), int), sets=[[], [], []], sec=np.zeros(3)) for k in keys}
    tasks = [(h, key, g, s, U.TASK) for key in keys for g, n in enumerate(U.N_RUNS) for s in np.random.SeedSequence([U.SEED, day, h, g]).spawn(n // U.TASK)]
    for _, key, g, n, f, s, sec in pool.imap_unordered(U.task, tasks, chunksize=2):
        r = R[key]
        r["n"][g] += n; r["fail"][g] += f; r["sets"][g].append(s); r["sec"][g] += sec
    for r in R.values():
        r["sets"] = [np.sort(np.concatenate(x)) for x in r["sets"]]
    return R


def tables():
    R = {}
    for d in DAYS:
        for h in HOURS:
            R.update({(d, h, v): r for v, r in gd.load(os.path.join(OUT, f"day{d}_{h}.pkl")).items()})
        R.update({(d, h, k): r for (h, k), r in gd.load(os.path.join(ROOT, "build", "day_ac_utility_rates", f"day{d}.pkl")).items()})
    cells = [(d, h) for d in DAYS for h in HOURS]
    say(f"{sum(R[d, h, v]['n'].sum() for d, h in cells for v in VAR):.3e} new runs, {sum(R[d, h, v]['sec'].sum() for d, h in cells for v in VAR) / 3600:.1f} core-hours; one event in ten years {U.LIMIT:.3e} an hour")
    for u in U.UTILITY:
        q, mean = U.rates(u), {}
        for k in VAR + ("n1", "action"):
            for j, (name, rule) in enumerate(U.RULES):
                v = {c: U.weighted(R[c + (k,)]["fail"][:, j], R[c + (k,)]["n"], q) for c in cells}
                top = max(v, key=lambda c: v[c][0])
                if not j:
                    mean[k] = np.mean([x[0] for x in v.values()])
                    b = {c: U.bound(R[c + (k,)]["fail"][:, 0], R[c + (k,)]["n"], q, U.DELTA / (48 * 3)) for c in cells}
                tot = U.weighted(sum(R[c + (k,)]["fail"][:, j] for c in cells), sum(R[c + (k,)]["n"] for c in cells), q)
                say(f"{u}, {NAMES[k]}, {name}: above one event in ten years at {U.above(v, U.LIMIT)} hours; above 1e-4 at {sum(x[0] > U.HIGH for x in v.values())}; "
                    f"largest {v[top][0]:.2e} at {top[1]} h of day {top[0]}; mean {tot[0]:.2e} [{tot[1]:.2e}, {tot[2]:.2e}]")
            no = [f"{h} h of day {d}" for d, h in cells if b[d, h] > U.LIMIT]
            say(f"{u}, {NAMES[k]}: verified below one event in ten years at {sum(x <= U.LIMIT for x in b.values())} of 48 hours, below 1e-4 at {sum(x <= U.HIGH for x in b.values())}; not at {no or 'none'}")
        say(f"{u}: mean risk over that of the verified actions " + ", ".join(f"{NAMES[k]} {mean[k] / mean['action']:.2f}" for k in VAR + ("n1",)))
    say("hour by hour, larger loss, in 1e-6 an hour (S, F, n1, action) and bounds of S")
    for d, h in cells:
        say(f"  day {d}, {h:2d} h: " + "; ".join(f"{u} " + " ".join(f"{1e6 * U.weighted(R[d, h, k]['fail'][:, 0], R[d, h, k]['n'], U.rates(u))[0]:.2f}" for k in VAR + ("n1", "action"))
                                                  + f", bound {1e6 * U.bound(R[d, h, 'S']['fail'][:, 0], R[d, h, 'S']['n'], U.rates(u), U.DELTA / 144):.2f}" for u in U.UTILITY))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=14); ap.add_argument("--stage", default="all", choices=("all", "test", "runs", "tables"))
    a, t0 = ap.parse_args(), time.time(); os.makedirs(OUT, exist_ok=True)
    say(f"Limits after double outages at the outage rates of two utilities; stage {a.stage}; started {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    if a.stage in ("all", "test"):
        old = gd.load(os.path.join(ROOT, "build", "day_ac_utility_rates", "day3.pkl"))[3, "n1"]
        with get_context("spawn").Pool(a.procs, U._init, (3, schedules(3))) as pool:
            new = run(pool, 3, 3, ("n1",))["n1"]
        assert (new["n"] == old["n"]).all() and (new["fail"] == old["fail"]).all() and all((x == y).all() for x, y in zip(new["sets"], old["sets"])), "stored runs not reproduced"
        say(f"test: {new['n'].sum()} stored runs of the AC N-1 secure schedule repeated at 3 h of day 3, the same {new['fail'][:, 0].sum()} failures and sets; {time.time() - t0:.0f} s")
    if a.stage in ("all", "runs"):
        for d in DAYS:
            with get_context("spawn").Pool(a.procs, U._init, (d, schedules(d))) as pool:
                for h in HOURS:
                    path = os.path.join(OUT, f"day{d}_{h}.pkl")
                    if not os.path.exists(path):
                        gd.store(path, run(pool, d, h, VAR)); say(f"day {d}, {h} h stored, {time.time() - t0:.0f} s")
    if a.stage in ("all", "tables"):
        tables()
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
