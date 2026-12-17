#!/usr/bin/env python3
"""One dispatch for both AC N-1 security and a limit on the cascade risk (IEEE 118-bus system, AC cascade model, day 3 of
stratified_sampling_day.py).

Run:   python3 -I ac_model_studies/preventive_actions/n1_dispatch_with_risk_limit.py [--procs 15] [--stage all|dispatch|verification|tables|day4] [--quick]
It needs dl/case118.m and the stored stages of verified_actions.py (build/day_ac/) and n1_dispatch.py (build/day_ac_n1/). The stage all runs
dispatch, verification, and tables on day 3, and day4 runs these three on a second test day. It writes tables/summary_figure/day_ac_n1_risk.dat
(day4_ac_n1_risk.dat on day 4) and prints every number. numpy and scipy only. Stage results are stored in build/day_ac_n1_risk/. --quick runs
four hours of design day 2 with the small sizes of verified_actions.py, a limit of 1e-3, and another seed, and writes no table.

Question. The verified actions of verified_actions.py hold the risk Pr(ENS > 500 MWh) below 1e-4 at every hour of day 3 but meet the AC N-1
criterion of n1_dispatch.py at none. The AC N-1 secure schedule of that script has a risk above 1e-4 at 16 hours. Can one dispatch meet
both requirements at each hour, and what does it cost, compared with the schedule without action, with N-1 security alone, and with the
verified actions alone? Either answer is stated as it is.

Set on December 12, 2026, and stored before any run of this script on day 3 or day 4. All results of verified_actions.py and
n1_dispatch.py on day 3 had been read. The settings below come from them, so their choice is informed by day 3. The verification uses new
samples only. For day 4, the results of verified_actions_counts.py for one setting at all hours of day 3 had also been read. No result of any
script for day 4 had been read. These tests of the code came before the script was stored, and no setting was changed on their basis:
  - --quick ran on day 2. Its schedules for r = 0.10 and m = 1.0 are equal to the stored ones of n1_dispatch.py at all four hours.
  - On simulated failures, the betting test below gave the same decisions as hour_chain of verified_actions.py in 150 of 150 cases.
  - With the stored runs and schedules of day 3, the tables repeat the costs that n1_dispatch.py printed.

Dispatch for a setting (r, m). The iterative dispatch of n1_dispatch.py with its criterion for branch outages and for outages of units, its
limit of 25 rounds, and its rule for the choice of the round (the first one that meets the criterion, otherwise the one with the fewest
failed cases and then the least cost). Two starting values differ. Every unit holds a reserve of r instead of 0.10, and the limits on the
flows after branch outages start at m times the trip thresholds instead of 1.0. The limits after outages of units start at 1.0. A branch that
the AC solution shows above its threshold has its limit for this outage tightened as before. No limit is ever relaxed, so the limits after
branch outages stay at m or below. Where a limit cannot be met, it can be exceeded at 10,000 $/MWh, and the largest excess is stated.
Settings on day 3, in the order of the attempts, with the setting (r_h, m_h) that verified_actions.py accepted at hour h
  1. (r_h, m_h),
  2. (r_h, m_h - 0.05), and
  3. (min(r_h + 0.05, 0.30), m_h - 0.10), with m at least 0.60 throughout.
Settings on day 4, the same at all hours
  (0.10, 0.75), then (0.10, 0.70), then (0.15, 0.65).
All schedules are computed before the first run. They depend on no run of this script.

Verification. New direct AC runs at each hour and the betting test of verified_actions.py with the same limit, the same loss (the larger one of the
two collapse rules), the same rule for the stake, and the same stopping numbers. Attempt j = 0, 1, 2 has the level 0.025/24 2^(-j-1). There is
no search. The first accepted attempt ends the hour. If no attempt is accepted, the hour has no verified schedule, and the schedule of the
last attempt enters the costs of the day, which is stated.
Validity. The schedules are fixed before the new runs, and every attempt has runs of its own. If the risk of a schedule is at least 1e-4, its
stake has mean at most 1 and reaches 1/level at any time with probability at most level (Ville's inequality). The levels of all attempts at
all hours sum to less than 0.025. All accepted schedules of a day therefore have a risk below 1e-4 jointly with a confidence of at
least 97.5%, although the settings were chosen after day 3 had been read. This statement holds for each day separately and beside the one of
verified_actions.py, which has its own error probability of 2.5%.
Estimate. After an accepted attempt, further new runs bring the number of runs of this schedule to at least 500,000. The estimate and its exact
95% interval (Clopper-Pearson) use all runs of the accepted attempt and these further runs. The number of runs depends on the data, since the
test stops early when failures are few, so the interval is exact only for a fixed number of runs. The verified statement does not rest on it.
Both collapse rules are also counted alone.

Cost. Energy cost, unit-hours in operation, and start-ups between consecutive hours of the day, each against the schedule without action and
against the AC N-1 secure schedule of n1_dispatch.py. The case file has no no-load or start-up cost. The total is therefore also given with
the assumed values of n1_dispatch.py, 250 $ for each added unit-hour and 1,000 $ for each added start-up, each alone and both together, in
percent of the energy cost of the schedule of comparison. The same is done for the verified actions and for the AC N-1 secure schedule.
Criterion. After the outage of branch 79-80, branch 77-78 feeds the loads of buses 78 and 79 alone, and no dispatch changes its loading. The
hours that meet the criterion in full, those that meet it except for this one case, and those with any other failed case are counted apart.

Day 4. The load profile and solar output of random_accurate_runs_day4.py and its schedule without action. The AC N-1 secure schedule of day 4
is the dispatch above with r = 0.10 and m = 1.0, which equals the one of n1_dispatch.py. Nothing is changed after the first run on this day.

Limits. The trip thresholds are 2.5 times the largest base-case flow of day 1 and no equipment ratings, and the criterion asks for no margin
below them at forecast load. The dispatch finds one schedule that meets the requirements and not the least costly one, so its added cost is an
upper value. The verification holds for the two collapse rules and for the probabilities of initiating outages of the model, which are far
above real ones. Every hour is dispatched alone, without ramp limits or minimum run times. One test system is used, and the AC model is a
prototype that has not been compared with real cascades.
Seeds: 20261341 (day 3), 20261342 (day 4), 20261343 (day 2, --quick).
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
import n1_dispatch as N1
import stratified_sampling_day as gd
import random_accurate_runs_day4                                        # sets the profile of day 4, here and in every worker
from stratified_sampling_one_hour import family_list

SEED, NAME = {2: 20261343, 3: 20261341, 4: 20261342}, {2: "_quick", 3: "", 4: "_day4"}
M_MIN, N_LEAST, N_LEAST_QUICK = 0.60, 5 * 10 ** 5, 6 * 10 ** 4
ONE = ("branch", 124, 120)                                            # outage of branch 79-80, branch 77-78 above its threshold
N1_SETTING, SETTINGS_DAY4 = (0.10, 1.00), [(0.10, 0.75), (0.10, 0.70), (0.15, 0.65)]
QUICK_HOURS, QUICK_SETTINGS = (4, 9, 14, 19), [(0.20, 0.80), (0.20, 0.75), (0.25, 0.70)]
TITLE = dict(base="schedule without action", acc="verified actions", n1="AC N-1 secure", both="both requirements")
P = N1.P


def attempts(r, m):
    """Settings of one hour of day 3 in the order of the attempts, from the setting that verified_actions.py accepted."""
    low = lambda x: round(max(x, M_MIN), 2)
    return [(r, low(m)), (r, low(m - 0.05)), (round(min(r + 0.05, 0.30), 2), low(m - 0.10))]


def plan_task(a):
    """Schedule of one hour for a setting (r, m): secure_task of n1_dispatch.py with other starting values. Its array of limits has one row
    for each branch and one column for each outage (branches, then units), so LIMIT can hold one value for each outage."""
    h, (r, m) = a
    N1.RESERVE, N1.LIMIT = r, np.concatenate([np.full(A.W.g.nl, m), np.ones(A.W.g.ng)])
    _, _, s0, s = N1.secure_task((h, "n1"))
    return h, (r, m), s0, s


def collect(h, key, R):
    """The runs of a list of tasks as one record (number of runs, and loss by rule and family of the runs above 100 MWh)."""
    return N1.merge([{(h, key): r} for r in R])[h]


def verify_chain(h, keys, sq, path, least):
    """Attempts of one hour, as a generator for drive of verified_actions.py, with the betting test of hour_chain there. No search is made."""
    ver, seeds = [], sq.spawn(len(keys) + 1)
    for j, (key, ss) in enumerate(zip(keys, seeds)):
        level = A.DELTA / 24 * 2.0 ** (-j - 1)
        K, n, k, state, R = 0.0, 0, 0, None, []
        while state is None:
            new = yield [(h, key, s, A.TASK, 1.0) for s in ss.spawn(A.N_CALL // A.TASK)]
            R += new
            for y in A.failures(new).reshape(-1, A.BLOCK).sum(1):
                p = (k + 0.5 * A.EPS * A.N_PRIOR) / (n + A.N_PRIOR)           # from the earlier blocks only
                b = min(max(1.0 - p / A.EPS, 0.0), A.BET_MAX) / (1.0 - A.EPS)
                K += (A.BLOCK - y) * np.log1p(b * A.EPS) + y * np.log1p(b * (A.EPS - 1.0))
                n += A.BLOCK; k += int(y)
                state = ("accepted" if K >= -np.log(level) else "above" if n >= A.N_HIGH and k - 4 * np.sqrt(k) > n * A.EPS else
                         "no decision" if n >= A.N_STOP else None)
                if state:
                    break
        ver.append(dict(key=key, state=state, n=n, k=k, level=level, runs=collect(h, key, R)))
        P(f"  {h:2d} h, attempt {j + 1} {key}: {state} after {n} runs with {k} failures")
        gd.store(path, dict(ver=ver, complete=state != "accepted" and j + 1 == len(keys)))
        if state == "accepted":
            more = max(least - ver[-1]["runs"]["n"], 0) // A.TASK
            if more:                                                  # further runs for the estimate
                R += yield [(h, key, s, A.TASK, 1.0) for s in seeds[-1].spawn(more)]
            ver[-1]["runs"] = collect(h, key, R)
            gd.store(path, dict(ver=ver, complete=True))
            break
    return dict(h=h, est=[], ver=ver)


# ------------------------------------------------------------------ tables
def kinds_of(s):
    """Failed cases of a schedule: the one case that no dispatch changes, and all others (with the branches above their thresholds)."""
    one = [x for x in s["failed"] if x[:2] == ONE[:2] and [l for l, _ in x[2]] == [ONE[2]] and x[3] == [t == "trip threshold" for t in N1.TESTS]]
    return one, [x for x in s["failed"] if not any(x is y for y in one)]


def cost_lines(S, H):
    for ref in ("base", "n1"):
        e = np.array([S[ref][h]["cost"] for h in H])
        units, st = sum(S[ref][h]["units"] for h in H), N1.starts([S[ref][h]["pg"] for h in H])
        P(f"against {TITLE[ref]} ({e.sum():,.0f} $, {units} unit-hours, {st} start-ups within the day)")
        for v in S:
            if v == ref:
                continue
            c = np.array([S[v][h]["cost"] for h in H])
            x, du = 100 * (c / e - 1), sum(S[v][h]["units"] for h in H) - units
            ds, q = N1.starts([S[v][h]["pg"] for h in H]) - st, lambda more: 100 * ((c.sum() + more) / e.sum() - 1)
            P(f"  {TITLE[v]}: energy cost {c.sum():,.0f} $, {q(0):+.3f}% (at one hour {x.min():+.2f}% at {H[int(x.argmin())]} h to {x.max():+.2f}% at "
              f"{H[int(x.argmax())]} h); unit-hours {units + du}, added {du}; start-ups {st + ds}, added {ds}; added cost with {N1.NO_LOAD:.0f} $ for each added "
              f"unit-hour {q(N1.NO_LOAD * du):+.3f}%, with {N1.START_UP:,.0f} $ for each added start-up {q(N1.START_UP * ds):+.3f}%, with both "
              f"{q(N1.NO_LOAD * du + N1.START_UP * ds):+.3f}%")


def tables(day, H, sch, V):
    """V holds the verifications by hour, sch the schedules."""
    last = {h: V[h]["ver"][-1] for h in H}
    ok = [h for h in H if last[h]["state"] == "accepted"]
    S = {v: {h: sch[h, v] for h in H} for v in ("base", "acc", "n1") if (H[0], v) in sch}
    S["both"] = {h: sch[h, last[h]["key"]] for h in H}
    size, p = np.array([len(f) for f in family_list(186)]), lambda r, rule="max": A.count(r, A.ELL, rule) / r["n"]
    P("=" * 100)
    P(f"Schedule of the last attempt at each hour: setting (r, m); attempts; Pr(ENS > {A.ELL:.0f} MWh), larger loss [95% interval] (uniform rule, local rule); cost")
    rows = []
    for h in H:
        r, s, (one, other) = last[h]["runs"], S["both"][h], kinds_of(S["both"][h])
        x = [100 * (s["cost"] / S[v][h]["cost"] - 1) for v in ("base", "n1")]
        P(f"  {h:2d} h  {last[h]['key']}; " + "; ".join(f"{v['state']} {v['n']} runs {v['k']} failures" for v in V[h]["ver"])
          + f"; risk {A.show(r)} from {r['n']} runs{'' if V[h]['complete'] else ' (NOT COMPLETE)'}; energy cost {x[0]:+.2f}% against no action, {x[1]:+.2f}% against "
          f"N-1; units {S['base'][h]['units']}, {S['n1'][h]['units']}, {s['units']}; failed cases: one case {len(one)}, others {len(other)}; round {s['round']} of "
          f"{len(s['hist'])}; excess {s['over']:.1f} MW")
        rows.append([h, *last[h]["key"], len(V[h]["ver"]), int(h in ok), r["n"], p(r), *A.interval(A.count(r, A.ELL), r["n"]), p(r, "u"), p(r, "l"), *x, s["units"],
                     len(one), len(other)])
    if day > 2:
        gd.write_table(folders.table("ac_model_studies", ("day" if day == 3 else "day4") + "_ac_n1_risk.dat"), ["h", "reserve", "post_limit", "attempts", "verified", "runs", "risk",
                       "risk_lo", "risk_hi", "risk_uniform", "risk_local", "added_cost_pct", "cost_over_n1_pct", "units", "one_case_failed", "other_cases_failed"], rows)
    P("-" * 100)
    n = [v for h in H for v in V[h]["ver"]]
    P(f"verified at {len(ok)} of {len(H)} hours, by attempt {[sum(len(V[h]['ver']) == j + 1 for h in ok) for j in range(3)]}; hours without a verified schedule "
      f"{[h for h in H if h not in ok] or 'none'}; {len(n)} attempts, {sum(v['n'] for v in n)} runs up to their decisions; all runs "
      f"{sum(v['runs']['n'] for v in n)}, {sum(v['runs']['sec'] for v in n) / 3600:.2f} core-hours")
    F = {h: kinds_of(S["both"][h]) for h in H}
    full, but = [h for h in H if not S["both"][h]["failed"]], [h for h in H if F[h][0] and not F[h][1]]
    P(f"AC N-1 criterion: met in full at {len(full)} hours {full}, met except for the one case at {len(but)} hours {but}, other failed cases at "
      f"{sum(bool(F[h][1]) for h in H)} hours")
    for h in H:
        for kind, i, l, t in F[h][1]:
            P(f"    {h:2d} h, {kind} {i}: {', '.join(x for x, y in zip(N1.TESTS, t) if y)}; branches above the threshold " + (", ".join(f"{a} at {b:.3f}" for a, b in l) or "none"))
    P(f"  the one case: loading of branch 77-78 by hour " + " ".join(f"{h}:{F[h][0][0][2][0][1]:.3f}" for h in H if F[h][0]))
    P(f"both requirements: verified and criterion met in full at {len(set(ok) & set(full))} hours, verified and met in full or except for the one case at "
      f"{len(set(ok) & set(full + but))} hours")
    R = {h: last[h]["runs"] for h in H}
    P(f"risk of the schedules of the last attempts ({min(R[h]['n'] for h in H)} to {max(R[h]['n'] for h in H)} runs an hour)")
    for name, x in (("larger loss", "max"), ("uniform rule", "u"), ("local rule", "l")):
        e, ci = np.array([p(R[h], x) for h in H]), np.array([A.interval(A.count(R[h], A.ELL, x), R[h]["n"]) for h in H])
        a, b = int(e.argmax()), int(e.argmin())
        P(f"  {name}: estimate above {A.EPS:g} at {(e > A.EPS).sum()} hours, whole 95% interval above it at {(ci[:, 0] > A.EPS).sum()}, whole interval below it at "
          f"{(ci[:, 1] < A.EPS).sum()}; largest {e[a]:.2e} [{ci[a][0]:.2e}, {ci[a][1]:.2e}] at {H[a]} h, smallest {e[b]:.2e} [{ci[b][0]:.2e}, {ci[b][1]:.2e}] at {H[b]} h; "
          f"mean {e.mean():.2e}; upper ends at most {ci[:, 1].max():.2e}")
    m = np.concatenate([size[R[h]["fam"][np.maximum(R[h]["u"], R[h]["l"]) > A.ELL]] for h in H])
    P("  failures by initiating outages: " + ", ".join(f"{j}: {N1.pct(int((m == j).sum()), m.size)}" for j in (2, 1, 0)))
    P("-" * 100); P("Cost over the day" + ("" if len(ok) == len(H) else "; hours without a verified schedule enter with their last attempt"))
    cost_lines(S, list(H))
    if 0 < len(ok) < len(H):
        P(f"Energy cost over the {len(ok)} hours with a verified schedule: " + ", ".join(f"{TITLE[v]} {sum(S[v][h]['cost'] for h in ok):,.0f} $" for v in S))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=15)
    ap.add_argument("--stage", default="all", choices=("all", "dispatch", "verification", "tables", "day4"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    day, t0 = 2 if args.quick else 4 if args.stage == "day4" else 3, time.time()
    H, stage = list(QUICK_HOURS) if args.quick else list(range(24)), "all" if args.stage == "day4" else args.stage
    if args.quick:
        vars(A).update(A.QUICK)
    build, stored = os.path.join(HERE, "build", "day_ac_n1_risk" + NAME[day]), lambda *n: gd.load(os.path.join(HERE, "build", *n))
    os.makedirs(build, exist_ok=True)
    path, ctx = lambda n: os.path.join(build, n + ".pkl"), get_context("spawn")
    P("=" * 100); P(f"AC N-1 security and a limit on the cascade risk in one dispatch, day {day}{' (QUICK TEST, no result)' if args.quick else ''}; stage {args.stage}; "
                    f"limit Pr(ENS > {A.ELL:.0f} MWh) <= {A.EPS:g}; started {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    sch, keys, extra = {}, {h: QUICK_SETTINGS if day == 2 else SETTINGS_DAY4 for h in H}, [N1_SETTING]
    if day == 3:
        old, chain, extra = stored("day_ac", "schedules.pkl"), stored("day_ac", "chain.pkl"), []
        for h in H:
            v = chain[h]["ver"][-1]
            assert v["state"] == "accepted"
            sch[h, 0], sch[h, "acc"], keys[h] = old[h, 0], old[h, v["i"]], attempts(*A.SETTINGS[v["i"]])
        sch.update({(h, "n1"): s for h, v, _, s in stored("day_ac_n1", "secure.pkl") if v == "n1"})
    elif day == 4 and os.path.exists(os.path.join(HERE, "build", "day_ac_routing_day4", "schedules.pkl")):
        sch.update({(h, 0): s for (h, k), s in stored("day_ac_routing_day4", "schedules.pkl").items() if k == 0})
    if not os.path.exists(path("schedules")):
        assert stage in ("all", "dispatch"), "run the stage dispatch first"
        with ctx.Pool(args.procs, A._init, (day, {k: v for k, v in sch.items() if k[1] == 0})) as pool:
            gd.store(path("schedules"), pool.map(plan_task, [(h, k) for h in H for k in keys[h] + extra], chunksize=1))
        P(f"schedules stored, {time.time() - t0:.0f} s")
    for h, k, s0, s in gd.load(path("schedules")):
        sch[h, k] = s; sch.setdefault((h, 0), s0)
        if k == N1_SETTING:
            sch[h, "n1"] = s
    sch.update({(h, "base"): sch[h, 0] for h in H})
    if stage in ("all", "dispatch"):
        for h in H:
            for k in keys[h] + extra:
                s, (one, other) = sch[h, k], kinds_of(sch[h, k])
                P(f"  {h:2d} h {k}: rounds {len(s['hist'])}, chosen {s['round']}; failed cases: one case {len(one)}, others {[x[:3] for x in other]}; energy cost "
                  + ", ".join(f"{100 * (s['cost'] / sch[h, v]['cost'] - 1):+.2f}% against {TITLE[v]}" for v in ("base", "acc", "n1") if (h, v) in sch)
                  + f"; units {s['units']}; excess {s['over']:.1f} MW; losses covered to {abs(s['gap']):.2f} MW; {s['sec']:.0f} s")
    if stage == "dispatch":
        return
    if stage in ("all", "verification"):
        done = lambda h: os.path.exists(path(f"hour{h}")) and gd.load(path(f"hour{h}"))["complete"]
        least, seeds = N_LEAST_QUICK if args.quick else N_LEAST, np.random.SeedSequence(SEED[day]).spawn(24)
        with ctx.Pool(args.procs, A._init, (day, sch)) as pool:
            A.drive(pool, {h: verify_chain(h, keys[h], seeds[h], path(f"hour{h}"), least) for h in H if not done(h)})
        P(f"verification stored, {time.time() - t0:.0f} s")
    if stage in ("all", "tables"):
        tables(day, H, sch, {h: gd.load(path(f"hour{h}")) for h in H})
    P(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
