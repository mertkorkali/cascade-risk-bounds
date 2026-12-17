#!/usr/bin/env python3
"""The three hours that trip_thresholds.py had not finished at its time limit, and the planned number of direct runs (IEEE 118-bus system,
AC cascade model, day 3 of stratified_sampling_day.py).

Run with   python3 -I ac_model_studies/preventive_actions/trip_thresholds_rest.py [--procs 16] [--stage all|tables]
It needs the data of trip_thresholds.py and its stored results (build/day_ac_thresholds/). It prints the tables of that script for the
complete chain, writes them to tables/ac_model_studies/day_ac_thresholds_full.dat, and stores its own runs in build/day_ac_thresholds_rest/.

Written on December 12, 2026, after the results of trip_thresholds.py and of a second calculation with separate code had been read, and
stored before its first run. It changes nothing in the design.
  - Chains. In trip_thresholds.py, every hour has random numbers of its own, so its result does not depend on the order of the hours or on
    the time. A limit on the computing time of the chains, which was set when that run was started (--chain-until), ended those of 2, 5, and
    7 h. They are made here from their first run to their end, with the same settings, order, rules, levels, and random numbers. The script
    tests that they repeat the stored part. The result is that of the same chain without a time limit, and the joint confidence of 97.5% is
    that of the design. 10 h had ended without a decision after the four verifications that the design allows, and it stays without a
    verified action.
  - Direct runs. The batches of 100,000 runs that the time limit of these runs (--until) left out follow with their own random numbers, up to
    the planned 500,000 for every accepted schedule.
The number of hours with a verified action is stated whatever it is. It cannot fall below 20 or rise above 23. The outcome "met at most hours"
by the rule of trip_thresholds.py therefore does not depend on this script.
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
import trip_thresholds as T
import stratified_sampling_day as gd

P = T.P


def repeats(old, new):
    """True if the searches and verifications of old are the first ones of new. The last one of old may be incomplete."""
    for part in ("est", "ver"):
        a, b = old[part], new[part]
        if len(a) > len(b):
            return False
        for j, (x, y) in enumerate(zip(a, b)):
            same = x["i"] == y["i"] and x["kind"] == y["kind"][:len(x["kind"])]
            end = part == "est" and j == len(a) - 1 or part == "ver" and x["state"] is None
            if not same or (x["n"] > y["n"] or x["k"] > y["k"] if end else (x["n"], x["k"]) != (y["n"], y["k"])):
                return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--stage", default="all", choices=("all", "tables"))
    args = ap.parse_args()
    t0, first = time.time(), os.path.join(HERE, "build", "day_ac_thresholds")
    build = os.path.join(HERE, "build", "day_ac_thresholds_rest")
    os.makedirs(build, exist_ok=True)
    path = lambda n: os.path.join(build, n + ".pkl")
    sch, chain, truth = (gd.load(os.path.join(first, n + ".pkl")) for n in ("schedules", "chain", "truth"))
    before = gd.load(os.path.join(HERE, "build", "day_ac", "chain.pkl"))
    old = {h: [e["i"] for e in before[h]["est"]] for h in T.HOURS}
    order, start = T.orders(sch, T.HOURS, old), {h: old[h][-1] for h in T.HOURS}
    rest = [h for h in T.HOURS if not chain[h]["done"]]
    P(f"hours not finished before {sorted(rest)}; started {time.strftime('%H:%M')}")
    if args.stage == "all":
        with get_context("spawn").Pool(args.procs, A._init, (A.DAY, sch)) as pool:
            T.drive(pool, args.procs + 4, {h: order[h] for h in rest}, T.SEEDS, T.N_BATCH, path, np.inf, np.inf)
            jobs = []
            for h in T.HOURS:
                i = T.accepted(chain[h])
                if i is None:
                    continue
                assert truth[h]["n"] % T.N_BATCH == 0
                for b in range(truth[h]["n"] // T.N_BATCH, T.BATCHES):
                    jobs += [(h, i, q, T.TASK) for q in np.random.SeedSequence([T.SEEDS["truth"], h, b]).spawn(T.N_BATCH // T.TASK)]
            more = {}
            for a, r in zip(jobs, pool.imap(T.truth_task, jobs, chunksize=4)):
                more.setdefault(a[0], []).append(r)
        gd.store(path("more"), more)
        P(f"further direct runs stored, {sum(r['n'] for R in more.values() for r in R):.3e} runs, {time.time() - t0:.0f} s")
    new, direct, more = (gd.load(path(n)) for n in ("chain", "truth", "more"))
    for h in rest:
        P(f"{h} h, the stored part of the chain is repeated {repeats(chain[h], new[h])}")
    chain = {h: new[h] if h in new else chain[h] for h in chain}
    full = dict(direct)
    for h, o in truth.items():
        R = more.get(h, [])
        full[h] = dict(n=o["n"] + sum(r["n"] for r in R), sec=o["sec"] + sum(r["sec"] for r in R),
                       e=np.concatenate([o["e"]] + [r["e"] for r in R]), fam=np.concatenate([o["fam"]] + [r["fam"] for r in R]))
    write = gd.write_table
    gd.write_table = lambda p, *a: write(p.replace("day_ac_thresholds.dat", "day_ac_thresholds_full.dat"), *a)
    T.report(sch, order, chain, full, start, False)
    P(f"elapsed {time.time() - t0:.0f} s, ended {time.strftime('%H:%M')}")


if __name__ == "__main__":
    main()
