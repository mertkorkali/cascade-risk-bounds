#!/usr/bin/env python3
"""At how many hours do the bounds show that the AC N-1 secure dispatch alone keeps the cascade risk below a limit? (IEEE 118-bus system, AC cascade
model, days 3 and 4)

Run:   python3 -I ac_model_studies/preventive_actions/n1_dispatch_verified_hours.py [--procs 30] [--stage all|runs|tables]
It needs dl/case118.m, the stored schedules and direct runs that n1_dispatch_double_outages.py reads, and the stored runs of utility_outage_rates.py
(build/day_ac_utility_rates/). It prints every number and writes tables/ac_model_studies/n1_dispatch_verified_hours.dat. The new runs are stored in
build/n1_dispatch_verified_hours/ after each day. numpy and scipy only. The function count_hours does the same for any other schedule with stored
runs.

Question. The earlier studies state at how many hours the AC N-1 secure dispatch lies above a limit by the estimate. An operator also needs the opposite
statement, with a confidence: at which hours does this dispatch already keep the risk Pr(ENS > 500 MWh) below the limit, so that no further action is
needed? The schedule was found without any cascade simulation, so every stored direct run is new to it, and it can be verified in the same way as an
action.

Set on December 14, 2026. The results of part 1 and the first count of part 2 (cascades that start with an outage) were known when this text was written,
since they follow from stored runs. The script was stored before any run of part 2.

Part 1, limit 1e-4 an hour at the assumed outage rates, stored direct runs (400,000 at each hour, with and without an initiating outage). An hour is
verified if the exact upper limit of the risk, at the one-sided level 0.025/48, lies below the limit, and the risk lies above the limit with the same
confidence if the exact lower limit does. Each count holds jointly for the 48 hours with a confidence of at least 97.5%. The results are given for the
larger loss of the two collapse rules and for each rule alone.

Part 2, limit of one event in ten years (1/87,600 an hour) at the outage rates of two utilities. For cascades that start with an outage, the bound is that
of utility_outage_rates.py (exact upper limits of the three failure probabilities, each at the level 0.025/144, weighted with the rates). New direct runs
without an outage (function task_none of that script) give the other part, the exact upper limit at the level 0.025/48. An hour is verified for a utility
if the sum of both parts lies below the limit. The statements of one collapse rule hold jointly for the 48 hours and both utilities with a confidence of
at least 95%. Number of runs at an hour: 1.35 times the number with which no failure would verify the hour, rounded up to 100,000, for BPA and the larger
loss. If this is more than 10,000,000, the number for NYISO and the larger loss, and if this is more than 10,000,000, too, the number for BPA and the
local rule alone.
Outcome: the number of hours verified for each utility, for the larger loss and for the local rule alone. It is stated as it is.

Limits. Those of utility_outage_rates.py: the cascade model with its assumed trip thresholds, rates of two networks applied to a test system, and three
branches for all larger patterns. An hour that is not verified is not shown to lie above the limit.
Columns of the table. Part 1: stored runs, their failures (larger loss, local rule alone), and the exact limits at the level 0.025/48 (larger loss lower and
upper, local rule alone upper). Part 2: new runs without an outage and their failures, the bounds for cascades that start with an outage (outage_) and for
all cascades (bound_) by utility, for the larger loss and for the local rule alone (_local), and the estimated risk of all cascades for the larger loss.
Seed: 20261771, with the day and the hour.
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
from scipy import stats
import stratified_sampling_day as gd
import verified_actions as A
import utility_outage_rates as U
import n1_dispatch_double_outages as D                                  # imports the module that sets the profile of day 4

DAYS, HOURS, PART, MOST, SEED, LEVEL = (3, 4), range(24), 2000, 10_000_000, 20261771, U.DELTA / 48
CELLS = [(d, h) for d in DAYS for h in HOURS]
COLUMNS = ["day", "h", "runs", "fail", "fail_local", "lower", "upper", "upper_local", "runs_none", "fail_none", "fail_none_local"] \
    + [f"{part}_{u}{rule}" for part in ("outage", "bound") for rule in ("", "_local") for u in U.UTILITY] + [f"risk_{u}" for u in U.UTILITY]
say = lambda t: print(t, flush=True)
upper = lambda k, n, level: float(stats.beta.ppf(1 - level, k + 1, n - k)) if n else 1.0
lower = lambda k, n, level: float(stats.beta.ppf(level, k, n - k + 1)) if k else 0.0


def outage_part(r, u, j):
    """Bound for cascades that start with an outage, at the rates of utility u and for collapse rule j (0 larger loss, 1 uniform, 2 local)."""
    return U.bound(r["fail"][:, j], r["n"], U.rates(u), U.DELTA / (48 * 3))


def number(r):
    """Runs without an outage at one hour (0 if no case needs at most MOST runs)."""
    for u, j in (("BPA", 0), ("NYISO", 0), ("BPA", 2)):
        b = outage_part(r, u, j)
        n = int(np.ceil(1.35 * -np.log(LEVEL) / (U.LIMIT - b) / 1e5) * 1e5) if b < U.LIMIT else MOST + 1
        if n <= MOST:
            return n
    return 0


def runs(procs, d, key, schedules, n, path, seed):
    """New runs of the schedule key on day d without an outage, n[d, h] at hour h, stored as runs, failures by rule, and seconds by hour."""
    K = {h: [0, np.zeros(3, int), 0.0] for h in HOURS}
    tasks = [(h, key, s, PART) for h in HOURS for s in np.random.SeedSequence([seed, d, h]).spawn(n[d, h] // PART)]
    with get_context("spawn").Pool(procs, A._init, (d, schedules)) as pool:
        for h, m, f, sec in pool.imap_unordered(U.task_none, tasks, chunksize=8):
            K[h][0] += m; K[h][1] += f; K[h][2] += sec
    gd.store(path, K)


def count_hours(key, S, R, Q, build, procs, seed, stage="all"):
    """Both parts for the schedule key. S: schedules by (hour, key) for each day. R: stored direct runs by (day, hour). Q: stored runs with one, two,
    and three branches out by (day, hour), as in utility_outage_rates.py. Returns the rows of the table."""
    t0 = time.time()
    say(f"Part 1, limit 1e-4 an hour, assumed outage rates, {sum(int(R[c]['n']) for c in CELLS):.3e} stored direct runs, {min(int(R[c]['n']) for c in CELLS)} to {max(int(R[c]['n']) for c in CELLS)} at an hour")
    loss = (lambda r: np.maximum(r["u"], r["l"]), lambda r: r["u"], lambda r: r["l"])
    F = {c: [(int((~(f(R[c]) <= U.ELL)).sum()), int(R[c]["n"])) for f in loss] for c in CELLS}
    for j, (rule, _) in enumerate(U.RULES):
        below, few = [c for c in CELLS if upper(*F[c][j], LEVEL) <= U.HIGH], lambda x: "[" + ", ".join(f"{h} h of day {d}" for d, h in x) + "]"
        no = [c for c in CELLS if c not in below]
        say(f"  {rule}: verified below the limit at {len(below)} of 48 hours, above it with the same confidence at {sum(lower(*F[c][j], LEVEL) > U.HIGH for c in CELLS)}, "
            f"above it by the estimate at {sum(F[c][j][0] / F[c][j][1] > U.HIGH for c in CELLS)}" + (f"; not verified at {few(no)}" if 0 < len(no) < 10 else f"; verified at {few(below)}" if 0 < len(below) < 10 else ""))
    n = {c: number(Q[c]) for c in CELLS}
    say(f"Part 2, one event in ten years, rates of two utilities; new runs without an initiating outage: {sum(n.values()):.3e}, from {min(n.values())} to {max(n.values())} at an hour")
    path = lambda d: os.path.join(build, f"none{d}.pkl")
    for d in DAYS:
        if stage != "tables" and not os.path.exists(path(d)):
            runs(procs, d, key, S[d], n, path(d), seed)
            say(f"day {d} stored, {time.time() - t0:.0f} s")
    if stage == "runs":
        return []
    K = {(d, h): x for d in DAYS for h, x in gd.load(path(d)).items()}
    assert all(K[c][0] == n[c] for c in CELLS), "numbers of runs"
    say(f"  {sum(x[1][0] for x in K.values())} failures in {sum(x[0] for x in K.values()):.3e} runs without an outage (uniform rule {sum(x[1][1] for x in K.values())}, local rule {sum(x[1][2] for x in K.values())}), "
        f"{sum(x[2] for x in K.values()) / 3600:.1f} core-hours; hours with a failure: " + (", ".join(f"{h} h of day {d}: {K[d, h][1][0]} of {K[d, h][0]}" for d, h in CELLS if K[d, h][1][0]) or "none"))
    first = {(c, u, j): outage_part(Q[c], u, j) for c in CELLS for u in U.UTILITY for j in range(3)}
    both = {(c, u, j): b + upper(int(K[c][1][j]), K[c][0], LEVEL) for (c, u, j), b in first.items()}
    risk = {}
    for j, (rule, _) in enumerate(U.RULES):
        for u in U.UTILITY:
            e = {c: U.weighted(Q[c]["fail"][:, j], Q[c]["n"], U.rates(u))[0] for c in CELLS}
            g = risk[u, j] = {c: e[c] + ((1 - U.rates(u).sum()) * K[c][1][j] / K[c][0] if K[c][0] else 0.0) for c in CELLS}
            say(f"  {u}, {rule}: verified below one event in ten years at {sum(first[c, u, j] <= U.LIMIT for c in CELLS)} of 48 hours for cascades that start with an outage and at "
                f"{sum(both[c, u, j] <= U.LIMIT for c in CELLS)} for all cascades; above it by the estimate at {sum(v > U.LIMIT for v in e.values())} and {sum(v > U.LIMIT for v in g.values())}")
    if any(x[1][0] for x in K.values()):
        say("  estimated risk of all cascades at the hours with a failure, larger loss of the two rules: "
            + "; ".join(f"{h} h of day {d}: " + ", ".join(f"{u} {risk[u, 0][d, h]:.3e}" for u in U.UTILITY) for d, h in CELLS if K[d, h][1][0]))
    hours = lambda x: "; ".join(f"day {d}: " + (", ".join(str(h) for q, h in x if q == d) or "none") for d in DAYS)
    for u in U.UTILITY:
        say(f"  {u}, {U.RULES[0][0]}, hours that are not verified for cascades that start with an outage: {hours([c for c in CELLS if first[c, u, 0] > U.LIMIT])}; for all cascades also "
            + (", ".join(f"{c[1]} h of day {c[0]} (bounds {first[c, u, 0]:.3e} and {both[c, u, 0]:.3e})" for c in CELLS if first[c, u, 0] <= U.LIMIT < both[c, u, 0]) or "none"))
    return [[*c, F[c][0][1], F[c][0][0], F[c][2][0], lower(*F[c][0], LEVEL), upper(*F[c][0], LEVEL), upper(*F[c][2], LEVEL), K[c][0], K[c][1][0], K[c][1][2]]
            + [x[c, u, j] for x in (first, both) for j in (0, 2) for u in U.UTILITY] + [risk[u, 0][c] for u in U.UTILITY] for c in CELLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=30)
    ap.add_argument("--stage", default="all", choices=("all", "runs", "tables"))
    a, t0, build = ap.parse_args(), time.time(), os.path.join(HERE, "build", "n1_dispatch_verified_hours")
    os.makedirs(build, exist_ok=True)
    say(f"AC N-1 secure dispatch, verified hours; stage {a.stage}; started {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    S, R, Q = {}, {}, {}
    for d in DAYS:
        sch, stored = D.stored(d)
        S[d] = {(h, "n1"): sch[h, "n1"] for h in HOURS}
        R.update({(d, h): stored["n1"][h] for h in HOURS})
        Q.update({(d, h): r for (h, k), r in gd.load(os.path.join(HERE, "build", "day_ac_utility_rates", f"day{d}.pkl")).items() if k == "n1"})
    rows = count_hours("n1", S, R, Q, build, a.procs, SEED, a.stage)
    if rows:
        gd.write_table(folders.table("ac_model_studies", "n1_dispatch_verified_hours.dat"), COLUMNS, rows)
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
