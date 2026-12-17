#!/usr/bin/env python3
"""The CVaR limit of the first test day, tested on the second one, and the cascade risk of the AC N-1 secure schedule on that day (IEEE 118-bus
system, AC cascade model, day 4).

Run:   python3 -I ac_model_studies/preventive_actions/cvar_limit_day4.py [--procs 22] [--stage all|n1|test|tables] [--quick]
It needs dl/case118.m, the stages of n1_dispatch_with_risk_limit.py --stage day4 (build/day_ac_n1_risk_day4/), and the direct runs of
random_accurate_runs_day4.py (build/day_ac_routing_day4/). It prints every number and writes tables/ac_model_studies/day4_ac_cvar.dat. numpy and scipy only.
The new runs are stored in build/day_ac_cvar_day4/ after every block, so a run that was stopped continues from there. --quick runs three hours of
day 3 with smaller sizes, a tail fraction of 1e-3, and other seeds in build/day_ac_cvar_day4_quick/ and writes no table.

Questions.
  1. cvar_limit.py verified a limit of 1,000 MWh on the CVaR (the mean of the worst fraction 1e-4 of the ENS outcomes) for the actions of day 3.
     That limit had been set after the estimates of day 3 were read. Do the actions of day 4 meet the same limit, which was set before any run on
     day 4? These actions were chosen and verified for another limit, Pr(ENS > 500 MWh) <= 1e-4, and they also meet the AC N-1 criterion of
     n1_dispatch.py except for one case at some hours.
  2. The AC N-1 secure schedule of day 3 has a risk Pr(ENS > 500 MWh) above 1e-4 at 16 of 24 hours. At how many hours is this so on day 4?
Either answer is stated as it is.

Set on December 12, 2026, and stored before any run of this script on day 4. The limit, the tail fraction, the confidence level, the test, its
stopping numbers, and the rule for t are those of cvar_limit.py (stored before the first run of any script on day 4).
All results for day 4 that existed by then had been seen, among them the estimates of Pr(ENS > 500 MWh) for the actions (2.0e-6 to 5.6e-5) and, for the
schedule without action, the threshold of every hour whose risk is nearest to 1e-4 (750 to 4,000 MWh). No CVaR and no mean loss of any schedule of day 4
had been computed or read. Of the losses with the actions, only the number above 500 MWh had been read, and no run of the AC N-1 secure schedule of day 4
had been made. The script prints t, which depends on the earlier losses, only with the results. A test of every stage on three hours of day 3 (--quick) came
before this version was stored.

Test of question 1. That of cvar_limit.py with its functions, for the larger loss of the two collapse rules.
  Constants. t is the ceil(BETA n)-th largest loss of the n earlier runs of the action of the hour (500,000 to 720,000 runs that verified it and
  estimated its risk in n1_dispatch_with_risk_limit.py), rounded to 1 MWh and at least 100 MWh. The earlier runs also set the first stake. They serve for nothing
  else, and the test uses new runs alone.
  Runs. Blocks of 100,000 direct runs, N_MIN = 1,000,000, N_STOP = 20,000,000, the level 0.025/24 at each hour, and the betting test described there.
  Time limit. An hour without a decision 75 minutes after the start of the test starts no new block and counts as undecided. The stake is a nonnegative
  supermartingale, so this rule does not change the level of the test, only its power.
  Statement. CVaR <= 1,000 MWh at all accepted hours jointly, with a confidence of at least 97.5% for this day.
Before the new runs, the first task of the earlier runs of every action is repeated with its old seed. The script stops if a loss above 100 MWh is
not among the stored ones.

Estimates. With the actions, from the new runs only: CVaR with a bootstrap interval and Pr(ENS > 500 MWh) with its exact interval, as in
cvar_limit.py. Without action: the same from the 1,000,000 stored direct runs an hour. The number of hours above the limits is stated with the
number of hours whose whole 95% interval lies above or below.

Question 2. 400,000 new direct runs an hour of the AC N-1 secure schedule of day 4 (the dispatch of n1_dispatch_with_risk_limit.py with r = 0.10 and m = 1.0,
which equals that of n1_dispatch.py), as many as on day 3. Pr(ENS > 500 MWh) with its exact 95% interval at every hour, for the larger loss and for each collapse
rule, the failures by the number of initiating outages, and the CVaR as above. This is an estimate and no test.

Limits. Those of cvar_limit.py and n1_dispatch_with_risk_limit.py. The statement holds for this model, its two collapse rules, its trip thresholds, and its input
distribution, in which half of the runs start with an outage of one or two branches. It is no statement on real blackouts.
Seeds: 20261451 (test; block j of hour h draws from child (h, j)), 20261452 (AC N-1 secure schedule), 20261453 (bootstrap); --quick adds 1,000.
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
import cvar_limit as C
import n1_dispatch_with_risk_limit as B                                        # sets the profile of day 4, here and in every worker
from stratified_sampling_one_hour import family_list

SEEDS, T_LIMIT, N_SECURE, N_SECURE_QUICK = dict(test=20261451, n1=20261452, boot=20261453), 75 * 60.0, 400000, 20000
say = lambda t: print(t, flush=True)


def stored(day):
    """Schedules of the day, accepted setting of every hour, and the earlier runs of the actions."""
    path = os.path.join(HERE, "build", "day_ac_n1_risk" + B.NAME[day])
    sch, n1 = {}, {}
    for h, k, s0, s in gd.load(os.path.join(path, "schedules.pkl")):
        sch[h, k] = s
        if k == B.N1_SETTING:
            n1[h] = s
    acc, old = {}, {}
    for h in range(24):
        v = gd.load(os.path.join(path, f"hour{h}.pkl"))["ver"]
        if v[-1]["state"] == "accepted":
            acc[h], old[h] = v[-1]["key"], (v[-1]["runs"], len(v) - 1)
    return sch, n1, acc, old


def repeat_earlier(pool, day, hours, old):
    """Repeats the first task of the accepted attempt of every hour with its old seed (seeds of verify_chain in n1_dispatch_with_risk_limit.py)."""
    sq, tasks = np.random.SeedSequence(B.SEED[day]).spawn(24), []
    for h in hours:
        keys = 3                                                      # attempts planned for every hour on days 3 and 4
        tasks.append((h, "action", sq[h].spawn(keys + 1)[old[h][1]].spawn(A.N_CALL // A.TASK)[0], A.TASK, 1.0))
    k = 0
    for r in pool.imap_unordered(A.run_task, tasks):
        e = old[r["h"]][0]
        have = set(zip(e["u"].tolist(), e["l"].tolist(), e["fam"].tolist()))
        assert all(v in have for v in zip(r["u"].tolist(), r["l"].tolist(), r["fam"].tolist())), f"hour {r['h']}: earlier runs not reproduced"
        k += r["u"].size
    say(f"schedules reproduce the earlier runs: {len(tasks)} tasks of {A.TASK} runs repeated, {k} losses above {A.TAIL_MIN:.0f} MWh identical")


def spread(v):
    a, b = min(v, key=lambda h: v[h][0]), max(v, key=lambda h: v[h][0])
    f = (lambda x: f"{x[0]:.0f} [{x[1]:.0f}, {x[2]:.0f}]") if v[b][0] > 1 else (lambda x: f"{x[0]:.2e} [{x[1]:.2e}, {x[2]:.2e}]")
    return f"{f(v[a])} at {a} h to {f(v[b])} at {b} h, mean {np.mean([x[0] for x in v.values()]):.3g}"


def above(v, limit):
    return (f"estimate above {limit:g} at {sum(x[0] > limit for x in v.values())} of {len(v)} hours {[h for h in v if v[h][0] > limit]}, whole 95% interval above it at "
            f"{sum(x[1] > limit for x in v.values())}, below it at {sum(x[2] < limit for x in v.values())}")


def tables(day, hours, plans, data, old, secure, before, seed, quick):
    rng = {k: np.random.default_rng(s) for k, s in zip(("new", "n1", "base"), np.random.SeedSequence(seed).spawn(3))}
    new, dec = {h: C.merge(data[h]) for h in hours}, {h: C.decision(plans[h], data[h]) for h in hours}
    sets = {"new": ("with the actions, new runs", new), "n1": ("AC N-1 secure schedule, new runs", secure), "base": ("without action, stored direct runs", before)}
    V, Q = {}, {}
    for k, (_, runs) in sets.items():
        for h in hours:
            for rule in ("max", "u", "l"):
                V[k, rule, h] = C.cvar_interval(np.minimum(C.loss(runs[h], rule), plans[h].M), runs[h]["n"], rng[k])
                c = A.count(runs[h], A.ELL, rule)
                Q[k, rule, h] = (c / runs[h]["n"], *A.interval(c, runs[h]["n"]), c)
    say("=" * 100)
    say(f"Test of CVaR <= {C.LIMIT:.0f} MWh at BETA = {C.BETA:g} for the verified actions of day {day}; losses are the larger of the two rules unless stated")
    say("hour, setting, t, decision; actions, new runs: CVaR, Pr(ENS > 500 MWh) (count of runs); AC N-1 secure schedule: the same; without action: the same")
    f = lambda k, h: "{:.0f} [{:.0f}, {:.0f}], ".format(*V[k, "max", h]) + "{:.2e} [{:.2e}, {:.2e}] ({})".format(*Q[k, "max", h])
    rows = []
    for h in hours:
        p, (K, b) = plans[h], C.replay(plans[h], data[h])
        say(f"  {h:2d} h  t {p.t:.0f}  {'accepted after' if dec[h][0] else 'UNDECIDED after'} {dec[h][1]} runs (largest stake {np.exp(K.max()):.3g}, b {b.min():.2f} to {b.max():.2f}); "
            + "; ".join(f"{k}: {f(k, h)}" for k in sets) + f"; largest loss with the action {C.loss(new[h]).max(initial=0):.0f} MWh")
        rows.append([h, p.t, dec[h][1], int(dec[h][0]), new[h]["n"]] + [x for k in sets for x in (*V[k, "max", h], *Q[k, "max", h][:3])] + [Q["n1", "u", h][0], Q["n1", "l", h][0]])
    ok, n = [h for h in hours if dec[h][0]], np.array([dec[h][1] for h in hours])
    say(f"accepted at {len(ok)} of {len(hours)} hours, jointly with confidence of at least {100 * (1 - C.DELTA):.1f}%; undecided at {[h for h in hours if h not in ok] or 'none'}")
    say(f"runs to the decisions {n.sum():.4e}, {n.min()} to {n.max()} by hour; runs made {sum(r['n'] for r in new.values()):.4e}, {sum(r['sec'] for r in new.values()) / 3600:.2f} core-hours; "
        f"runs without a finite loss {sum(int(np.isinf(C.loss(r)).sum()) for r in new.values())}; largest bound r, as a share of BETA (LIMIT - t) "
        f"{max(p.r / (C.BETA * (C.LIMIT - p.t)) for p in plans.values()):.1e}")
    say("-" * 100)
    for k, (title, runs) in sets.items():
        for rule, label in (("max", "larger loss"), ("u", "uniform rule alone"), ("l", "local rule alone")):
            v, q = {h: V[k, rule, h] for h in hours}, {h: Q[k, rule, h][:3] for h in hours}
            say(f"{title} ({min(r['n'] for r in runs.values())} to {max(r['n'] for r in runs.values())} an hour), {label}: CVaR {spread(v)} MWh, {above(v, C.LIMIT)}; "
                f"Pr(ENS > 500 MWh) {spread(q)}, {above(q, A.EPS)}")
    size = np.array([len(x) for x in family_list(186)])
    for k in ("new", "n1"):
        m = np.concatenate([size[r["fam"][C.loss(r) > A.ELL]] for r in sets[k][1].values()])
        say(f"{sets[k][0]}: {m.size} failures, by initiating outages " + ", ".join(f"{j}: {(m == j).sum()}" for j in (2, 1, 0)))
    for k in ("n1", "base"):
        say(f"mean over the hours, {sets[k][0]} over with the actions: CVaR {np.mean([V[k, 'max', h][0] for h in hours]) / np.mean([V['new', 'max', h][0] for h in hours]):.2f}, "
            f"Pr(ENS > 500 MWh) {np.mean([Q[k, 'max', h][0] for h in hours]) / np.mean([Q['new', 'max', h][0] for h in hours]):.2f}")
    say("the bootstrap intervals hold for each hour separately, cover slightly less than 95%, and miss more often because the upper end is too low")
    if not quick:
        gd.write_table(folders.table("ac_model_studies", "day4_ac_cvar.dat"), ["h", "t", "runs_decision", "accepted", "runs_made"] + [f"{a}_{k}{e}" for k in ("action", "n1", "base") for a in
                       ("cvar", "risk500") for e in ("", "_lo", "_hi")] + ["risk500_n1_uniform", "risk500_n1_local"], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=22)
    ap.add_argument("--stage", default="all", choices=("all", "n1", "test", "tables"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    quick, day, t0, ctx = args.quick, 3 if args.quick else 4, time.time(), get_context("spawn")
    seeds = {k: v + 1000 * quick for k, v in SEEDS.items()}
    build = os.path.join(HERE, "build", "day_ac_cvar_day4" + ("_quick" if quick else ""))
    os.makedirs(build, exist_ok=True)
    say("=" * 100)
    say(f"CVaR of the actions and risk of the AC N-1 secure schedule, day {day}{' (QUICK TEST, no result)' if quick else ''}; stage {args.stage}; started "
        f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    sch, n1, acc, old = stored(day)
    hours = [3, 9, 15] if quick else list(range(24))
    if quick:
        vars(C).update(C.QUICK)
        n1 = {h: s for h, v, _, s in gd.load(os.path.join(HERE, "build", "day_ac_n1", "secure.pkl")) if v == "n1"}
    assert all(h in acc for h in hours)
    S, load = {(h, "action"): sch[h, acc[h]] for h in hours}, gd.DayGrid(day).Pload.sum(1)
    S.update({(h, "n1"): n1[h] for h in hours})
    plans = {h: C.Plan(load[h], C.loss(old[h][0]), old[h][0]["n"]) for h in hours}
    if args.stage in ("all", "n1") and not os.path.exists(os.path.join(build, "n1.pkl")):
        with ctx.Pool(args.procs, initializer=A._init, initargs=(day, S)) as pool:
            gd.store(os.path.join(build, "n1.pkl"), {h: r for (h, _), r in A.direct(pool, [(h, "n1") for h in hours], N_SECURE_QUICK if quick else N_SECURE, seeds["n1"]).items()})
        say(f"runs of the AC N-1 secure schedule stored, {time.time() - t0:.0f} s")
    if args.stage in ("all", "test"):
        start, rule = time.time(), C.decision

        def limited(plan, blocks):
            ok, n, done = rule(plan, blocks)
            return ok, n, done or time.time() - start > T_LIMIT

        C.decision = limited                                          # run_test asks this function before every new block
        with ctx.Pool(args.procs, initializer=A._init, initargs=(day, S)) as pool:
            repeat_earlier(pool, day, hours, old)
            C.run_test(pool, [(h, "action") for h in hours], plans, seeds["test"], build, say)
        C.decision = rule
        say(f"test stored, {time.time() - t0:.0f} s")
    if args.stage in ("all", "tables"):
        data = {h: gd.load(os.path.join(build, f"test_{h:02d}.pkl")) for h in hours}
        if quick:
            b = gd.load(os.path.join(HERE, "build", "day_ac", "base.pkl"))
        else:
            b = gd.load(os.path.join(HERE, "build", "day_ac_routing_day4", "direct.pkl"))
        tables(day, hours, plans, data, old, gd.load(os.path.join(build, "n1.pkl")), {h: b[h, 0] for h in hours}, seeds["boot"], quick)
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
