#!/usr/bin/env python3
"""Cascades without an initiating outage in the variant with further outages next to a lost branch (IEEE 118-bus system, AC cascade model, days 3 and 4).

Run:   python3 -I ac_model_studies/preventive_actions/no_outage_runs_further_outages.py --results build/further_outages_as_in_records
       --out build/no_outage_runs_further_outages [--procs 18] [--only_tables]

Question. further_outages_as_in_records.py estimates the risk of cascades that start with an outage, if a branch next to a lost one goes out with probability p.
Forecast errors alone can also load a branch above its trip threshold, and further outages can then follow. At how many hours does the AC N-1 secure dispatch, the
dispatch S (limits after all double outages), or the verified action stay verified below one event in ten years if these cascades are included?

Set on December 14, 2026. The first version was stored before any cascade of further_outages_as_in_records.py on days 3 and 4. This version was stored after that program had
finished and before its results were read, except for one line on the propagation of outages (see docs/RESULTS.md). It adds the runs at hours at which only the rates of New York leave b below the limit, and stores the counts by part.

Method. The cascade function of further_outages_as_in_records.py with no branch out at the start, p = 0.0230 (all branches), both collapse rules, loss = the larger
one. Schedules: n1, S, act (the verified actions as they are), and last (the action of the last attempt at the hours at which the stage attempts made a further one).
For each schedule and hour, b is the exact limit of the risk of cascades that start with an outage at the rates of BPA as in the stage risk (level 0.025/(48 x 3)
for each failure probability) or, for the actions after up to three attempts, as in the stage attempts (parts 0.5, 0.25, and 0.25 of this level). If b lies below
the limit, the number of runs without an outage is 1.35 times the number with which no failure would verify the sum of both parts, rounded up to 100,000, at most
3,000,000. If b is above the limit, b at the rates of New York takes its place, and if this is above the limit as well, no run is made, since the hour cannot be
verified (the rule of no_outage_runs_double_limits.py). An hour is verified for all cascades if b plus the exact upper limit of the failure probability without an
outage (level 0.025/48) lies below the limit. All verified hours of one schedule then hold jointly with a confidence of at least 95%, at the rates of BPA and of New
York together. act and the first attempt share their runs.
With 3,000,000 runs and no failure, the exact upper limit is still 2.5e-6. So an hour with b above 8.9e-6 stays unverified even without any failure. Such hours are named.
At an hour above the limit by the estimate for cascades that start with an outage, the risk of all cascades is also above it by the estimate, since the added part
is not negative. So at least as many hours lie above the limit for all cascades, and this statement needs no further run.
Printed: hours verified for cascades that start with an outage and for all cascades, at the rates of BPA and of New York, for n1, S, act, and the actions after up to
three attempts; failures without an outage; number of runs with a trip; and the cost of the runs. All are stated as they are.
Known before, with p = 0 and other random numbers: act had no failure without an outage in 63.1 million runs at 47 hours and 45 in 5,000,000 runs at noon of day 3 (risk
9.0e-6), S none in 64.3 million runs, and n1 two in 48 million runs, both at 11 h of day 3.
Limits. Those of further_outages_as_in_records.py. p was chosen for one utility.
Seeds: 20261951 with the day, the hour, and the part (the same inputs for all schedules); functional tests 29261951, 29261952, and 29261981 and above.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # root of the repository
import folders                                                         # puts the folders with code on sys.path
import further_outages_as_in_records as F
import numpy as np
from multiprocessing import get_context
from scipy import stats

A, UR, LIMIT, DELTA, LEVEL, M = F.A, F.UR, F.LIMIT, F.DELTA, F.DELTA / 48, 48
PART, MOST, SEED = 2000, 3_000_000, 20261951
CELLS = [(d, h) for d in (3, 4) for h in range(24)]
KEYS = ("n1", "S", "act", "last")
TITLE = {"n1": "AC N-1 secure dispatch", "S": "limits after all double outages (S)", "act": "verified actions", "last": "actions after up to three attempts"}
say = F.say


def none_task(a):
    """PART runs of one schedule without an initiating outage: failures by rule (larger loss, uniform rule, local rule) and runs in which a branch tripped or a
    collapse rule acted."""
    (day, h, key), part, seed, p = a
    W = A.W = F.WORK[day]
    ac, st, t0 = W.ac, W.state(h, key), time.process_time()
    rng = np.random.default_rng(np.random.SeedSequence([seed, day, h], spawn_key=(part,)))
    Pl, Ql, Ps = W.inputs(h, rng.standard_normal((PART, W.g.udim)))
    x, e, acted, out = rng.random((PART, ac.nl)), np.zeros((2, PART)), 0, np.zeros(0, int)
    with np.errstate(all="ignore"):
        for i in range(PART):
            u, l = F.both(ac, st, Pl[i], Ql[i], Ps[i], out, x[i], p)
            e[0, i], e[1, i] = u[1], l[1]
            acted += u[3] > 0 or u[4]
    e[~np.isfinite(e)] = np.inf                                         # a run without a finite loss counts as a failure
    return (day, h, key), part, (np.stack([e.max(0), e[0], e[1]]) > A.ELL).sum(1), acted, time.process_time() - t0


def simulate(procs, S, number, path, seed=SEED, p=F.P_FIT["start"]):
    """Runs of all cases (day, hour, key) that are not stored yet, each stored as soon as it is complete."""
    todo, t0 = [c for c, n in number.items() if n and not os.path.exists(path(c))], time.time()
    if not todo:
        return
    tasks, got, done = [(c, q, seed, p) for c in todo for q in range(number[c] // PART)], {c: {} for c in todo}, 0
    with get_context("spawn").Pool(procs, F._init, ({k: s for k, s in S.items() if k in todo},)) as pool:
        for c, q, f, acted, sec in pool.imap_unordered(none_task, tasks, chunksize=2):
            got[c][q] = f, acted, sec
            if len(got[c]) == number[c] // PART:
                r = [got[c][q] for q in range(len(got[c]))]
                F.store(path(c), dict(n=number[c], fail=sum(y[0] for y in r), acted=sum(y[1] for y in r), sec=sum(y[2] for y in r), part=np.array([[*y[0], y[1]] for y in r])))
                del got[c]
                done += 1
                if done % max(len(todo) // 10, 1) == 0 or done == len(todo):
                    say(f"  {done} of {len(todo)} cases stored, {time.time() - t0:.0f} s")


def number(b, limit=LIMIT):
    return int(min(MOST, np.ceil(1.35 * -np.log(LEVEL) / (limit - b) / 1e5) * 1e5)) if b < limit else 0


def first_part(results, limit=LIMIT):
    """Exact limits for cascades that start with an outage, by utility and (day, hour, key), and the number of the attempt that counts for key last."""
    risk, tried = lambda d, h, k: F.load(os.path.join(results, "risk", f"day{d}_h{h:02d}_{k}.pkl")), lambda j, d, h: os.path.join(results, "attempts", f"runs{j}_day{d}_h{h:02d}.pkl")
    b, attempt = {u: {} for u in UR.UTILITY}, {}
    for d, h in CELLS:
        for k in KEYS[:3]:
            for u in UR.UTILITY:
                b[u][d, h, k] = F.limits(risk(d, h, k), u, 0, DELTA / (3 * M))
        # the first attempt that is verified at the rates of BPA counts, otherwise the last one with a dispatch
        for j in (1, 2, 3):
            r = risk(d, h, "act") if j == 1 else F.load(tried(j, d, h)) if os.path.exists(tried(j, d, h)) else None
            if r is None:
                continue
            attempt[d, h] = j
            for u in UR.UTILITY:
                b[u][d, h, "last"] = F.limits(r, u, 0, F.SPEND[j - 1] * DELTA / (3 * M))
            if b["BPA"][d, h, "last"] < limit:
                break
    return b, attempt


def main():
    ap = argparse.ArgumentParser()
    for o in ("--results", "--out"):
        ap.add_argument(o, required=True)
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--only_tables", action="store_true")
    a, t0 = ap.parse_args(), time.time()
    os.makedirs(a.out, exist_ok=True)
    say(f"Cascades without an initiating outage, p = {F.P_FIT['start']:.4f}; started {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    assert os.path.exists(os.path.join(a.results, "attempts", "complete.pkl")), "the stage attempts of further_outages_as_in_records.py is not complete"
    b, attempt = first_part(a.results)
    S = {k: s for k, s in F.schedules([3, 4], F.HERE, "").items() if k[2] in KEYS}
    for (d, h), j in attempt.items():
        if j > 1:
            S[d, h, "last"] = F.load(os.path.join(a.results, "attempts", f"plan{j}_day{d}_h{h:02d}.pkl"))
    run = {(d, h, "last"): (d, h, "last" if attempt[d, h] > 1 else "act") for d, h in CELLS}              # the first attempt is act, with the same runs
    need = {(d, h, k): number(b["BPA"][d, h, k]) or number(b["NYISO"][d, h, k]) for d, h in CELLS for k in KEYS}      # above the limit at the rates of BPA, those of New York count
    N = {}
    for c, n in need.items():
        N[run.get(c, c)] = max(N.get(run.get(c, c), 0), n)                                                # act serves both counts with the larger number
    path = lambda c: os.path.join(a.out, f"none_day{c[0]}_h{c[1]:02d}_{c[2]}.pkl")
    say(f"runs: {sum(N.values()):.3e}; " + "; ".join(f"{TITLE[k]} {sum(n for c, n in N.items() if c[2] == k):.3e} at {sum(n > 0 for c, n in N.items() if c[2] == k)} hours" for k in KEYS))
    if not a.only_tables:
        simulate(a.procs, S, N, path)
    R = {c: F.load(path(c)) for c, n in N.items() if n}
    assert all(R[c]["n"] == N[c] for c in R), "numbers of runs"
    for k in KEYS:
        x = {c: r for c, r in R.items() if c[2] == k}
        if x:
            n, f = sum(r["n"] for r in x.values()), sum(r["fail"] for r in x.values())
            say(f"{TITLE[k]}{' (only hours with a second or third attempt)' if k == 'last' else ''}: {f[0]} failures in {n:.3e} runs (uniform rule {f[1]}, local rule {f[2]}); a branch tripped or a collapse rule acted in "
                f"{sum(r['acted'] for r in x.values())} runs; {sum(r['sec'] for r in x.values()) / 3600:.1f} core-hours; hours with a failure: "
                + (", ".join(f"{c[1]} h of day {c[0]}: {r['fail'][0]} of {r['n']}" for c, r in x.items() if r["fail"][0]) or "none"))
    out = {}
    for u in UR.UTILITY:
        for k in KEYS:
            t = {}
            for d, h in CELLS:
                r = R.get(run.get((d, h, k), (d, h, k)))
                t[d, h] = b[u][d, h, k] + (stats.beta.ppf(1 - LEVEL, r["fail"][0] + 1, r["n"] - r["fail"][0]) if r else 1.0)
            one, every = sum(b[u][d, h, k] < LIMIT for d, h in CELLS), sum(v < LIMIT for v in t.values())
            out[u, k] = one, every
            say(f"{u}, {TITLE[k]}: verified below one event in ten years at {one} of 48 hours for cascades that start with an outage (97.5% jointly) and at {every} for all cascades (95% jointly)"
                + (f"; only at the first kind: {', '.join(f'{h} h of day {d}' + ('' if R[run.get((d, h, k), (d, h, k))]['fail'][0] else ' (no failure, too few runs)') for d, h in CELLS if b[u][d, h, k] < LIMIT <= t[d, h])}" if one > every else ""))
    say(f"elapsed {time.time() - t0:.0f} s")
    say("SUMMARY: all cascades, hours of 48 verified: " + "; ".join(f"{u} " + ", ".join(f"{k} {out[u, k][1]}" for k in KEYS) for u in UR.UTILITY))


if __name__ == "__main__":
    main()
