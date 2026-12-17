#!/usr/bin/env python3
"""The random routing with a score trained on an eighth of the AC runs, tested on two new days (IEEE 118-bus system, AC model, schedule without action).

Run:   python3 -I ac_model_studies/risk_estimation/random_accurate_runs_small_set.py --stage STAGE [--procs 30]
  --stage train    training runs on days 1 and 2 and the classifier
  --stage look     expected gains on days 3 and 4, from their stored routed runs
  --stage test     days 5 and 6
  --stage bound    error level of the bound with the variance of a pilot on days 5 and 6
It needs dl/case118.m, for the stage look the stored runs of verified_actions.py, random_accurate_runs.py, and random_accurate_runs_day4.py, and for the comparison
with the earlier classifier trained_score.npz. Stage results are stored in build/day_ac_routing_small/. The stage test writes
tables/ac_model_studies/day56_ac_routing_small.dat and the stage bound tables/ac_model_studies/day56_ac_coverage_floor.dat. numpy and scipy only.

Question 1. On days 3 and 4, random routing above one level of a learned score needed an estimated 82 and 88 times fewer AC runs than direct sampling. Of the
AC runs counted there, 163,822 trained the score, more than half of the total. Does a score trained on about 20,000 AC runs raise the gain above 100,
training runs included, on days for which nothing has been computed?
Question 2. bound_coverage_floor.py found that the anytime-valid bound with the raised variance of a pilot keeps its level if every input above the
level goes to the AC model with a probability of at least 0.05. It used the same failures of days 3 and 4 that had shown the problem. Does the bound keep its
level on new days?

Score. The fast model, the features, the form and the settings of the classifier (800 symmetric trees of depth 3, ridge penalty 6), and the thresholds of
the training rows are those of random_accurate_runs.py. Only the training runs differ. They are new, with new seeds, and they come from days 1 and 2 alone.
  Round 0. 60,000 inputs at each hour. The AC model runs with probability min(1, max(1.25e-4, c/t)), with t the smallest tail share of the input over the stress
  features and c set for 112 runs at each hour.
  Round 1. 1,000,000 inputs at each hour, scored by a classifier with 400 trees trained on round 0 of this script, at the threshold whose risk in round 0 was
  nearest to 1e-4. The AC model runs with probability min(1, max(3.75e-5, c sqrt(p))), with c set for 312 runs at each hour.
  The numbers of AC runs and the lowest probabilities are an eighth of those of random_accurate_runs.py. Both rounds use the final version of the fast model.

Estimators, rules unchanged
  A  every input goes to the AC model with r = min(1, max(0.002, 3 sqrt(p))). Unbiased.
  B  the same above the level of the score that 2% of the inputs exceed, and no AC run below it. B misses the failures below the level.
3,000,000 inputs at each hour, as before.

New days. Both use the weekend load profiles of the IEEE Reliability Test System (RTS-96, Table 4, read from the public Power Systems Test Case
Archive), in percent of the daily peak from midnight, scaled to the same peak as days 1 to 4, and the solar output of the weekday of the same season.
  Day 5, winter weekend, 60% of day 1's solar output (as day 2).
  Day 6, summer weekend, 140% of day 1's solar output (as day 3).
The schedule is the schedule without action of verified_actions.py, computed by the same functions.

Stage test, for each new day
1. 1,000,000 direct runs at each hour. The threshold of an hour is the one among 500, 750, ..., 4,000 MWh whose risk in these runs is nearest to 1e-4, and hours with a
   risk below 5e-5 there are left out and counted, as before. The choice uses the direct runs, and the design does not.
2. The routed runs of estimator A and the comparisons (a) to (e) of random_accurate_runs.py with its functions. They test the routed estimate against the direct one.
3. Main result. The AC runs for a 10% coefficient of variation summed over the hours, by the method of random_accurate_runs_gains.py, that is, with the mean of 1/r over
   the failures of the direct runs. The ratio of direct sampling to A and to B, without and with the training runs counted once, with 95% intervals from 4,000 resamples
   with Poisson counts of the failures. The share of the direct failures below the level with its exact interval, pooled and by hour.
4. The same for the earlier classifier (163,822 training runs), with 1,000,000 inputs at each hour for the shares of inputs and no AC runs.
5. Processor time of B with the fast runs, the AC runs, and the training (fast and AC runs of both rounds), against direct sampling, from the times of the same stage.

Rules for the outcome, set in advance
  Question 1. "Above a hundredfold" if, on both days, the lower end of the 95% interval of the ratio of direct sampling to B with the training runs is above 100 and
  the upper end of the interval of the share of missed failures is below 10%. "In part" if this holds on one day, "not above a hundredfold" otherwise.
  Question 2. The rule of bound_coverage.py, "keeps its level" if the pooled share of errors is at most 1.25% and no hour lies significantly above it.
The results are stated whatever they are.

What was known before. All earlier results for days 1 to 4 had been read. The size of the training set was chosen from a trial on days 3 and 4 with random parts of
the stored training runs (the gain of B with training was largest for 5,000 to 40,000 runs). Its first round had been thinned after a classifier trained on the whole
round 0 had routed round 1, so it did not show what a design with this number of runs gives from the start. This script makes such a design. The settings of the classifier,
the rule for r, and the level were chosen earlier with the larger training set, and neither that choice nor the trial is counted in the training runs.
No run of day 5 or day 6 had been made before this script was stored.

Limits. Those of random_accurate_runs.py and random_accurate_runs_level.py. B alone cannot show the share of the failures below the level. It is known here from the
direct runs, which a study of a larger system could not afford. Training and test share the network, the outage model, and the kind of schedule.
Seeds: 20261461 (round 0), 20261462 (its routing), 20261463 (round 1), 20261464 (inputs and routing), 20261465 (times), 20261466 (bootstrap), 20261467 (direct runs),
20261468 (inputs for the earlier classifier), 20261469 (gains), 20261470 (sequences), 20261471 (pilots), 20261472 (resamples of the hours). Entropies are (seed, day) where
a step is made for each day. --quick tests the code with small numbers on day 3 and other entropies and writes no table.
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
import random_accurate_runs_level as L                                  # also sets the profile of day 4
import verified_actions_random_accurate_runs as V
import random_accurate_runs_gains as Q

WINTER_WEEKEND = np.array([78, 72, 68, 66, 64, 65, 66, 70, 80, 88, 90, 91, 90, 88, 87, 87, 91, 100, 99, 97, 94, 92, 87, 81]) / 100.0
SUMMER_WEEKEND = np.array([74, 70, 66, 65, 64, 62, 62, 66, 81, 86, 91, 93, 93, 92, 91, 91, 92, 94, 95, 95, 100, 93, 88, 80]) / 100.0
gd.PROFILE[5], gd.PROFILE[6] = (WINTER_WEEKEND, 0.6), (SUMMER_WEEKEND, 1.4)          # load profile, solar output relative to day 1 (also set in every worker)
DAYS, PART = (5, 6), 8                                                 # new days; the training runs are an eighth of the earlier ones
M_ROUND0, M_ROUND1, R_ROUND0, R_ROUND1 = R.M_ROUND0 // PART, R.M_ROUND1 // PART, R.R_ROUND0 / PART, R.R_ROUND1 / PART
N_DIRECT, N_LARGE, N_BOOT, SHARE, FLOOR, N_SEQ = 10 ** 6, 10 ** 6, 4000, L.MAIN, 0.05, 10000
SEEDS = dict(round0=20261461, route0=20261462, round1=20261463, pool=20261464, time=20261465, boot=20261466, direct=20261467, large=20261468, gains=20261469,
             sequence=20261470, pilot=20261471, hours=20261472)
BUILD = os.path.join(HERE, "build", "day_ac_routing_small")
MODEL = os.path.join(HERE, "cascade_models", "trained_score_small_set.npz")


def start(days, schedules):
    R._init(days, schedules)


def start_direct(day, schedules):
    A._init(day, schedules)


# ------------------------------------------------------------------ training runs on days 1 and 2
def train(procs, say, n0=R.N_ROUND0, n1=R.N_ROUND1, build=BUILD, model=MODEL):
    path = lambda k: os.path.join(build, k + ".pkl")
    ctx, days = get_context("spawn"), R.DESIGN_DAYS
    if not os.path.exists(path("schedules")):
        with ctx.Pool(procs, start, (days, {})) as pool:
            gd.store(path("schedules"), dict(pool.imap_unordered(R.schedule_task, [(d, h) for d in days for h in range(24)])))
    stop = {(d, h): R.STOP_TRAIN for d in days for h in range(24)}
    with ctx.Pool(procs, start, (days, gd.load(path("schedules")))) as pool:
        if not os.path.exists(path("round0")):
            P = R.pool_stage(pool, {k: (n0, 500.0, None, 0, 0) for k in stop}, SEEDS["round0"])
            rng, runs = np.random.default_rng(SEEDS["route0"]), {}
            for k, a in P.items():
                u = R.tail_rank(a["X"])
                c = R.solve_c(lambda c: np.minimum(1.0, c / u).sum(), M_ROUND0, 1.0, 40)
                r = np.maximum(np.minimum(1.0, c / u), R_ROUND0)
                b = rng.random(len(r)) < r
                runs[k] = dict(fam=a["fam"][b], E=a["E"][b], X=a["X"][b], r=r[b], n=n0, sec=a["sec"])
            R.ac_stage(pool, runs, stop)
            gd.store(path("round0"), runs)
            say(f"round 0 stored, {sum(len(a['r']) for a in runs.values())} AC runs")
        R0 = gd.load(path("round0"))
        if not os.path.exists(path("round1")):
            m, plan = R.fit(*R.rows([R0], days), R.N_TREE0, R.RIDGE0), {}
            for k, a in R0.items():
                l = R.nearest(np.array([R.risk([a], l) for l in A.L_NEAR]))[0]
                p, om = R.predict(m, a["X"], l), 1 / a["r"] / a["n"]
                plan[k] = (n1, l, m, R.solve_c(lambda c: (om * R.rates(p, c, R_ROUND1)).sum(), M_ROUND1 / n1), R_ROUND1)
            P = R.pool_stage(pool, plan, SEEDS["round1"])
            R.ac_stage(pool, P, stop)
            gd.store(path("round1"), {k: dict(a, l=plan[k][1]) for k, a in P.items()})
            say(f"round 1 stored, {sum(len(a['r']) for a in P.values())} AC runs")
    R0, R1 = gd.load(path("round0")), gd.load(path("round1"))
    if not os.path.exists(model):
        R.save_model(R.fit(*R.rows([R0, R1], days), R.N_TREE), model)
        say("classifier stored")
    n, s = training(build)
    say(f"training runs {n} ({', '.join(str(sum(len(a['r']) for a in r.values())) for r in (R0, R1))}), {s / 3600:.2f} core-hours with the fast runs; failures above 500 MWh among them "
        f"{sum(int((a['ens'][1] > 500).sum()) for r in (R0, R1) for a in r.values())}")
    return R0, R1


def training(build=None):
    """AC runs of both rounds and the seconds of their fast and AC runs."""
    build = build or BUILD
    runs = [a for k in ("round0", "round1") for a in gd.load(os.path.join(build, k + ".pkl")).values()]
    return sum(len(a["r"]) for a in runs), sum(a["sec"] + a["sec_ac"].sum() for a in runs)


# ------------------------------------------------------------------ expected gains on days 3 and 4
def look(say, n_train, model):
    """From the stored routed runs of days 3 and 4, as information before the test. These runs were chosen with the earlier classifier."""
    for d in (3, 4):
        before, _, P, _, _, _ = L.load_day(d)
        D, need = 0.0, np.zeros(2)
        for h, l in R.thresholds(before)[0].items():
            a, q = P[h], A.count(before[h], l) / before[h]["n"]
            w, s, y = 1 / a["r"], R.predict(model, a["X"], l), a["ens"].max(0) > l
            o = np.argsort(-s)
            e = s[o][np.searchsorted(np.cumsum(w[o]) / a["n"], SHARE)]
            D += 100 * (1 - q) / q
            for j, r in enumerate((R.rates(s, R.C_RATE, R.R_MIN), np.where(s >= e, R.rates(s, R.C_RATE, R.R_MIN), 0.0))):
                g = r > 0
                pr = (w * (y & g)).sum() / a["n"]
                need[j] += 100 * ((w[y & g] / r[y & g]).sum() / a["n"] / pr ** 2 - 1) * (w * r).sum() / a["n"]
        say(f"day {d}, expected from its stored routed runs: direct over A {D / need[0]:.0f}, with the training runs {D / (need[0] + n_train):.0f}; direct over B {D / need[1]:.0f}, with the training runs "
            f"{D / (need[1] + n_train):.0f}")


# ------------------------------------------------------------------ new days
def failure_features(pool, day, stored, use, seed, n_direct):
    """As verified_actions_random_accurate_runs.failure_scores, but returns the features of the failures of the direct runs by hour."""
    old = {h: np.sort(stored[h]["fam"][np.maximum(stored[h]["u"], stored[h]["l"]) > use[h]]) for h in use}
    tasks = [(h, s, A.TASK, np.unique(old[h])) for h, sq in enumerate(np.random.SeedSequence(seed).spawn(24)) if h in use for s in sq.spawn(n_direct // A.TASK)]
    C = {h: ([], []) for h in use}
    for h, f, E in pool.imap(M.draw, tasks, chunksize=8):
        C[h][0].append(f); C[h][1].append(E)
    runs = {(day, h): dict(fam=np.concatenate(f), E=np.concatenate(E)) for h, (f, E) in C.items()}
    R.ac_stage(pool, runs, {k: use[k[1]] for k in runs}, size=100)
    fails = {}
    for k, a in runs.items():
        y = a["ens"].max(0) > use[k[1]]
        if not np.array_equal(old[k[1]], np.sort(a["fam"][y])):
            raise SystemExit(f"day {day}, {k[1]} h, the repeated failures differ from the stored ones")
        fails[k] = dict(fam=a["fam"][y], E=a["E"][y])
    R.renew(pool, fails)
    return {k[1]: a["X"] for k, a in fails.items()}


def gains(d, before, use, P, X, model, n_train, rng, say, name):
    """Main count from the failures of the direct runs. P: stored inputs by hour with p, n, and hist; n_train: training runs."""
    S, rows, below, total, one = np.zeros((3, 1 + N_BOOT)), {}, 0, 0, {}
    for h, l in use.items():
        a, p = P[h], R.predict(model, X[h], l)
        e, above = L.level(a, SHARE)
        m_all, m_up = (len(a["r"]) / a["n"], (a["p"] >= e).sum() / a["n"])
        x = np.array(Q.hour(p, before[h]["n"], e, m_all, m_up, Q.counts(rng, p.size, N_BOOT)))
        S += x
        k = int((p < e).sum())
        below, total, one[h] = below + k, total + p.size, (k, p.size)
        rows[h] = [l, p.size / before[h]["n"], e, above, k, p.size, *x[:, 0], m_up]
    D, QA, QB = S
    lo, hi, _ = M.limits(below, total)
    say(f"  {name}, {len(use)} hours, {total} direct failures; AC runs for a 10% coefficient of variation: direct {D[0]:.3e}, A {Q.text(QA, '{:.3e}')}, B {Q.text(QB, '{:.3e}')}")
    say(f"    direct over A {Q.text(D / QA)}, with the {n_train} training runs {Q.text(D / (QA + n_train))}; direct over B {Q.text(D / QB)}, with the training runs {Q.text(D / (QB + n_train))}")
    say(f"    against direct sampling that omits the inputs without an outage, with the training runs: A {Q.text(D / 2 / (QA + n_train))}, B {Q.text(D / 2 / (QB + n_train))}")
    worst = max(one, key=lambda h: one[h][0] / one[h][1])
    say(f"    failures below the level {below} of {total}, {100 * below / total:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]; by hour up to {100 * one[worst][0] / one[worst][1]:.1f}% ({one[worst][0]} of {one[worst][1]} at "
        f"{worst} h); by hour " + ", ".join(f"{h} h {a}/{b}" for h, (a, b) in one.items() if a))
    g = np.array([rows[h][6] / rows[h][8] for h in use])
    say(f"    direct over B by hour without the training runs {g.min():.0f} ({list(use)[int(g.argmin())]} h) to {g.max():.0f} ({list(use)[int(g.argmax())]} h), above 100 at {(g > 100).sum()} hours")
    return S, rows, (below, total, hi)


def test(procs, say, quick):
    t0, ctx = time.time(), get_context("spawn")
    R0, R1 = (gd.load(os.path.join(BUILD, k + ".pkl")) for k in ("round0", "round1"))
    n_train, sec_train = training()
    small, large = R.load_model(MODEL), R.load_model(R.MODEL)
    n_input, n_direct, n_large, add = (10 ** 5, 2 * 10 ** 4, 10 ** 5, 5000) if quick else (R.N_INPUT, N_DIRECT, N_LARGE, 0)
    days, tables, sums, times = (3,) if quick else DAYS, [], {}, {}
    for d in days:
        build = os.path.join(BUILD, f"day{d}" + ("_quick" if quick else ""))
        os.makedirs(build, exist_ok=True)
        path = lambda k: os.path.join(build, k + ".pkl")
        seeds = {k: [v + add, d] for k, v in SEEDS.items()}
        say("=" * 100)
        say(f"Day {d}")
        if not os.path.exists(path("schedules")):
            with ctx.Pool(min(procs, 24), start_direct, (d, {})) as pool:
                gd.store(path("schedules"), {(h, k): v for h, k, v in pool.imap_unordered(A.schedule_task, [(h, 0) for h in range(24)])})
        sched = gd.load(path("schedules"))
        if not os.path.exists(path("direct")):
            with ctx.Pool(procs, start_direct, (d, sched)) as pool:
                gd.store(path("direct"), A.direct(pool, [(h, 0) for h in range(24)], n_direct, seeds["direct"]))
            say(f"direct runs stored, {time.time() - t0:.0f} s")
        base = gd.load(path("direct"))
        before = {h: base[h, 0] for h in range(24)}
        use, left = R.thresholds(before)
        full = {(d,) + k: v for k, v in sched.items()}
        with ctx.Pool(procs, start, ((d,), full)) as pool:
            P, T = R.routed(pool, build, d, use, small, n_input, seeds, say)
            if not os.path.exists(path("large")):
                gd.store(path("large"), {h: {k: a[k] for k in ("p", "r", "n", "hist")} for (_, h), a in
                                         R.pool_stage(pool, {(d, h): (n_large, l, large, R.C_RATE, R.R_MIN) for h, l in use.items()}, seeds["large"]).items()})
        if not os.path.exists(path("features")):
            with ctx.Pool(procs, M.start, (d, sched)) as pool:
                gd.store(path("features"), failure_features(pool, d, before, use, seeds["direct"], n_direct))
        X = gd.load(path("features"))
        R.report(P, T, before, use, left, R0, R1, seeds["boot"], False, say)
        say("-" * 100)
        say(f"Gains on day {d} from the failures of the direct runs")
        rng = np.random.default_rng(seeds["gains"])
        S, rows, miss = gains(d, before, use, P, X, small, n_train, rng, say, f"score trained on {n_train} AC runs")
        S2, rows2, miss2 = gains(d, before, use, gd.load(path("large")), X, large, L.TRAIN, rng, say, f"earlier score, trained on {L.TRAIN} AC runs")
        sums[d] = (S, S2, miss, miss2)
        direct = B = 0.0
        for h, r in rows.items():                                     # processor time for the runs of B and of direct sampling
            a, inside = P[h], P[h]["p"] >= r[2]
            direct += r[6] * T[h][1] / T[h][0]
            B += r[8] / r[9] * (a["sec"] + a["sec_ac"][inside].sum()) / a["n"]
        times[d] = direct, B
        say(f"  processor time, direct {direct / 3600:.2f} core-hours, B {B / 3600:.2f}, training {sec_train / 3600:.2f}; direct over B {direct / B:.2f}, with the training {direct / (B + sec_train):.2f}")
        tables += [[d, h, *rows[h][:9], *rows2[h][4:5], *rows2[h][7:9]] for h in use]
        say(f"elapsed {time.time() - t0:.0f} s")
    if len(days) == 2:
        say("=" * 100)
        say("Both days, training runs counted once")
        for j, (name, n) in enumerate(((f"score trained on {n_train} AC runs", n_train), (f"earlier score, trained on {L.TRAIN} AC runs", L.TRAIN))):
            D, QA, QB = sum(sums[d][j] for d in days)
            say(f"  {name}: direct over A {Q.text(D / QA)}, with the training runs {Q.text(D / (QA + n))}; direct over B {Q.text(D / QB)}, with the training runs {Q.text(D / (QB + n))}; failures below the level "
                f"{sum(sums[d][2 + j][0] for d in days)} of {sum(sums[d][2 + j][1] for d in days)}")
        direct, B = (sum(times[d][j] for d in days) for j in (0, 1))
        say(f"  processor time with the training counted once, direct over B {direct / (B + sec_train):.2f}")
        ok = [np.percentile(sums[d][0][0][1:] / (sums[d][0][2][1:] + n_train), 2.5) > 100 and sums[d][2][2] < 0.1 for d in days]
        say("OUTCOME OF QUESTION 1 BY THE PRESET RULE, " + ("above a hundredfold" if all(ok) else "in part" if any(ok) else "not above a hundredfold"))
        gd.write_table(folders.table("ac_model_studies", "day56_ac_routing_small.dat"), ["day", "h", "threshold", "risk", "level", "inputs_above", "below", "direct_failures", "runs_direct", "runs_A", "runs_B",
                       "below_large", "runs_A_large", "runs_B_large"], tables)


def bound(procs, say, quick):
    """Question 2, with the functions of bound_coverage.py and the populations of bound_coverage_floor.py."""
    import bound_coverage as C
    small, large, k = R.load_model(MODEL), R.load_model(R.MODEL), C.inflation()
    say(f"inflation factor {k:.4f}, floor {FLOOR}, {N_SEQ} sequences at each hour")
    table = {}
    with get_context("spawn").Pool(procs) as pool:
        C.benchmark(pool, k, say)
        for j, (name, model, file) in enumerate((("score trained on an eighth of the runs", small, "ac"), ("earlier score", large, "large"))):
            pops = {}
            for d in DAYS:
                load = lambda f: gd.load(os.path.join(BUILD, f"day{d}", f + ".pkl"))
                base, P, X = load("direct"), load(file), load("features")
                before = {h: base[h, 0] for h in range(24)}
                for h, l in R.thresholds(before)[0].items():
                    p, e = R.predict(model, X[h], l), L.level(P[h], SHARE)[0]
                    r = R.rates(p[p >= e], R.C_RATE, R.R_MIN)
                    q = np.maximum(r, FLOOR)
                    a = P[h]
                    up = a["p"] >= e
                    pops[d, h] = dict(n=before[h]["n"], X=(1.0 / q)[None], r=q, l=l, e=e, low=int((r < FLOOR).sum()), ac=(np.maximum(a["r"][up], FLOOR) / a["r"][up]).sum() / up.sum(),
                                      need=[100 * ((1 / x).mean() / (r.size / before[h]["n"]) - 1) * (np.maximum(a["r"][up], f) / a["r"][up]).sum() / a["n"] + 1 for x, f in ((r, 0.0), (q, FLOOR))])
            res = C.run(pool, pops, ([SEEDS["sequence"], j], [SEEDS["pilot"], j]), 250 if quick else N_SEQ, k)
            rows = C.summary(pops, res, 1)
            say("-" * 100)
            say(f"{name}: failures with a probability below the floor {sum(a['low'] for a in pops.values())} of {sum(a['r'].size for a in pops.values())} above the level; AC runs for a 10% coefficient of variation with the "
                f"floor over those without it {sum(a['need'][1] for a in pops.values()) / sum(a['need'][0] for a in pops.values()):.3f}, by hour {min(a['need'][1] / a['need'][0] for a in pops.values()):.2f} to "
                f"{max(a['need'][1] / a['need'][0] for a in pops.values()):.2f}")
            C.describe(f"B, {name}, floor {FLOOR}, failures of the direct runs of days 5 and 6", rows, np.random.default_rng([SEEDS["hours"], j]), say, "OUTCOME OF QUESTION 2 BY THE PRESET RULE" if j == 0 else "by the same rule")
            C.by_hour(rows, pops, say)
            table[j] = rows
    if not quick:
        gd.write_table(folders.table("ac_model_studies", "day56_ac_coverage_floor.dat"), ["day", "h", "v_small", "error_small", "v_large", "error_large"],
                       [[*key] + [x for j in (0, 1) for x in (table[j][key]["v"], table[j][key]["k"] / table[j][key]["m"])] for key in table[0]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="train", choices=["train", "look", "test", "bound"])
    ap.add_argument("--procs", type=int, default=30)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0, say = time.time(), lambda t: print(t, flush=True)
    os.makedirs(BUILD, exist_ok=True)
    say("=" * 100)
    say(f"Random routing with a small training set, stage {args.stage}" + (", QUICK TEST" if args.quick else "") + time.strftime(", started %Y-%m-%d %H:%M"))
    if args.stage == "train":
        train(args.procs, say)
    elif args.stage == "look":
        look(say, training()[0], R.load_model(MODEL))
    elif args.stage == "test":
        test(args.procs, say, args.quick)
    else:
        bound(args.procs, say, args.quick)
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
