#!/usr/bin/env python3
"""Risk of the AC N-1 secure schedule and of the verified actions at the outage rates of two utilities (IEEE 118-bus system, AC cascade model,
days 3 and 4).

Run:   python3 -I ac_model_studies/preventive_actions/utility_outage_rates.py [--procs 14] [--stage all|runs|tables|added] [--quick]
It needs dl/case118.m and the stored stages of n1_dispatch.py (build/day_ac_n1/), n1_dispatch_with_risk_limit.py (build/day_ac_n1_risk/ and
build/day_ac_n1_risk_day4/), and cvar_limit_day4.py (build/day_ac_cvar_day4/n1.pkl). It prints every number and writes
tables/ac_model_studies/day_ac_utility_rates.dat. numpy and scipy only. The new runs are stored in build/day_ac_utility_rates/. --quick runs two hours of
day 3 with 1,000 runs of each kind and other seeds in build/day_ac_utility_rates_quick/ and writes no table.

Question. In the cascade model, one random branch is out in 25% of the hours and two random branches in another 25%, far above real rates. With
these probabilities the AC N-1 secure schedule has a risk Pr(ENS > 500 MWh) above 1e-4 at 37 of the 48 hours of days 3 and 4. How large is the
risk if outages start as often, and in such groups, as in the records of real utilities? At how many hours does it exceed one event in ten
years, and do the verified actions stay below this limit? Either answer is stated as it is.

Set on December 13, 2026, and stored before any run of this script on days 3 and 4, apart from the test of the code (--quick: 3 h and 12 h of day 3,
1,000 runs of each kind an hour, with other seeds). The counts of this test were printed and seen (failures with one, two, and three branches out: 0, 3, and 12 with the
AC N-1 secure schedule and 0, 2, and 7 with the actions). Nothing was changed because of them. All results of the other scripts for these days had
been read. From their mean risks with one and with two initiating outages, and with all pairs of branches treated alike, a rough estimate of about
5e-6 an hour for the AC N-1 secure schedule had been made. It indicated that some hours could exceed the limit. The limit, the rates, the groups of
branches, and the numbers of runs were then set as follows, before the test of the code, and were not changed afterward.

Outage rates. I. Dobson, D. A. Maldonado, and M. Anitescu, "The statistical spread of transmission outages on a fast protection time scale based on
utility data," IEEE Transactions on Power Systems, vol. 41, no. 1, pp. 296-306, Jan. 2026 (preprint arXiv 2407.15059, Sections III and IV). The paper groups the automatic
outages of transmission lines that begin in the same minute and share substations into patterns.
                           years   lines   patterns   with one, two, and three or more lines
  Bonneville (BPA)            19     608     11,836   93%, 5%, 2%
  New York (NYISO)            12   1,238      7,362   93%, 6%, 1%
BPA has 1.02 patterns and NYISO 0.50 patterns for each line and year. For the 186 branches of the test system this gives 0.0218 and 0.0105 patterns
an hour. Every branch, also a transformer, counts as a line.
Groups. One branch: any of the 186, with equal probability. Two branches: any pair that shares a bus, with equal probability, since the patterns of
the paper are connected. Three or more: any connected set of three branches, with equal probability. The equal probabilities are an assumption.
All larger patterns are treated as sets of three, which lowers the risk of both schedules. The outages stay for the whole hour, as everywhere in this repository.

Limit. A risk of 1/87,600 = 1.14e-5 in an hour. If it held all year, it would give one event above 500 MWh in ten years. It has the same number as
the customary criterion of one day in ten years for resource adequacy but is a different quantity, since that criterion counts days with a generation
shortfall of any size over a year. The limit of 1e-4 is counted too.

Schedules at each hour of days 3 and 4 (none is chosen here).
  n1      the AC N-1 secure schedule of n1_dispatch.py, on day 4 the same dispatch from n1_dispatch_with_risk_limit.py (r = 0.10, m = 1.0)
  action  the verified actions of n1_dispatch_with_risk_limit.py, which also meet the AC N-1 criterion except for one case at some hours. At noon of
          day 3, where no attempt had been verified, the schedule of the last attempt, as in the costs of that script.

Runs. New direct AC runs at each hour and for each schedule, with the forecast errors of the model: 200,000 with one branch out, 40,000 with two, and
40,000 with three. Both schedules use the same random numbers. The loss is the larger one of the two collapse rules. Each rule is also counted alone.
Estimate. The risk of an hour is the sum over the three groups of (patterns an hour) x (share of the failures among the runs). Its 95% interval
is that of Fay and Feuer (1997) for a weighted sum of Poisson counts. It covers the sampling error and not the rates. The number of events a year is 8,760 times the mean
risk over the 48 hours, as if the two days stood for all days. Both are weekdays that reach the nominal peak load, so this number is probably too high for a whole year.
Test of the actions. With the exact upper limits (Clopper-Pearson) of the three failure probabilities, each at the level 0.025/(48 x 3), the weighted sum
bounds the risk of every hour. An action is verified at this limit if its bound lies below it. All statements hold jointly with a
confidence of at least 97.5%, for the rates of both utilities, since the limits of the failure probabilities do not depend on the rates.
Not included: failures without an initiating outage. The stored runs of both schedules without an outage are counted and stated, apart from those at noon of day 3
for the schedule of the last attempt (see the stage added).

Tests before the results are read. (1) The first 5,000 stored runs of an hour are repeated with their seeds, and every loss above 100 MWh must be the
same (for n1 on day 4 and for the actions on both days, apart from noon of day 3). (2) The failures with one outage and those with two branches that share a bus are
compared with those of the stored direct runs, which draw all pairs alike, by a chi-square statistic over the hours.

Limits. The rates belong to two real networks and not to the test system, and they are means over all hours and seasons. The paper does not state how long the outages
last. They may include momentary outages, which probably rarely start a cascade. The trip thresholds, the two collapse rules, and the model are those of the other scripts, and no real
cascade has been compared with them. The actions were chosen for the probabilities of the model, so a less costly action may meet the limit here.
Seeds: 20261491 (runs; children by day, hour, and group), --quick 20262491.

Stage added (written on December 13, 2026, after the results above and those of two further calculations with separate code had been read). It is not
part of --stage all, needs the stored runs of this script, and writes no table.
  1. Cascades without an initiating outage. The bound of the risk above covers cascades that start with a line outage. New direct runs of the actions
     without an outage are made at each hour. Their number is 1.35 times the number with which no failure would verify the sum of both parts below one event in ten
     years at the rates of BPA, rounded up to 100,000, so that the test can also pass with one failure. The exact upper limit of each hour has the level 0.025/48, so all
     statements on the sum hold jointly with a confidence of at least 95%. At noon of day 3, where no action had been verified, 5,000,000 runs estimate the risk.
  2. Sensitivity of the number of hours above one event in ten years. (a) Transformers (branches between buses of two voltage levels) go out less often
     than lines, with a factor for every transformer of a set. (b) All rates are halved, as if half of the recorded outages ended too soon to start a cascade.
     (c) For BPA, the rate for each line counts parallel circuits once (468 lines in the paper, 179 branches in the test system).
Seed of the added runs: 20261492.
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
import dc_cascade_model as c118
import verified_actions as A
import stratified_sampling_day as gd
import n1_dispatch as N1
import n1_dispatch_with_risk_limit as B                                        # sets the profile of day 4, here and in every worker
import cvar_limit_day4 as D4
from stratified_sampling_one_hour import family_index, family_list

UTILITY = dict(BPA=(19, 608, 11836, (0.93, 0.05, 0.02)), NYISO=(12, 1238, 7362, (0.93, 0.06, 0.01)))
HOURS_YEAR, LIMIT, HIGH, ELL = 8760, 1 / 87600, 1e-4, A.ELL
N_RUNS, N_QUICK, TASK, SEED, DAYS = (200000, 40000, 40000), (1000, 1000, 1000), 1000, 20261491, (3, 4)
TITLE = dict(n1="AC N-1 secure schedule", action="verified actions")
RULES = (("larger loss of the two rules", "max"), ("uniform rule alone", "u"), ("local rule alone", "l"))
DELTA = 0.025                                                         # joint error probability of the test of the actions
NOON = (3, 12)                                                        # day and hour without an action verified at 1e-4
SETS = None                                                           # groups of branches in a worker
say = lambda t: print(t, flush=True)


def groups():
    """Branch sets with one branch, with two branches that share a bus, and with three connected branches."""
    mpc = c118.parse_matpower(os.path.join(HERE, "dl", "case118.m"))
    ends = [{int(f), int(t)} for f, t in mpc["branch"][:, :2]]
    nl = len(ends)
    near = [{b for b in range(nl) if b != a and ends[a] & ends[b]} for a in range(nl)]
    two = sorted((a, b) for a in range(nl) for b in near[a] if a < b)
    three = sorted({tuple(sorted((a, b, c))) for a, b in two for c in (near[a] | near[b]) - {a, b}})
    return [(a,) for a in range(nl)], two, three


def rates(u):
    """Patterns an hour with one, two, and three or more lines for 186 branches."""
    years, lines, n, share = UTILITY[u]
    return 186 * n / (years * lines * HOURS_YEAR) * np.array(share)


def _init(day, schedules):
    global SETS
    A._init(day, schedules)
    SETS = groups()


def task(a):
    """n runs of one schedule with a random set of one group. Returns the counts of failures by rule and by set."""
    h, key, k, ss, n = a
    W, t0 = A.W, time.process_time()
    rng, st = np.random.default_rng(ss), W.state(h, key)
    s = rng.integers(len(SETS[k]), size=n)
    Pl, Ql, Ps = W.inputs(h, rng.standard_normal((n, W.g.udim)))
    e = np.zeros((2, n))
    for i in range(n):
        e[0, i], e[1, i], _ = W.cascade(st, Pl[i], Ql[i], Ps[i], np.array(SETS[k][s[i]]))
    e[~np.isfinite(e)] = np.inf                                       # a run without a finite loss counts as a failure
    f = np.stack([e.max(0), e[0], e[1]]) > ELL
    return h, key, k, n, f.sum(1), s[f[0]], time.process_time() - t0


def schedules(day):
    """Schedules by (hour, name), setting of the action of each hour, and the earlier runs of the actions."""
    sch, n1, acc, old = D4.stored(day)
    if day == 3:
        n1 = {h: s for h, v, _, s in gd.load(os.path.join(HERE, "build", "day_ac_n1", "secure.pkl")) if v == "n1"}
    S, setting = {(h, "n1"): n1[h] for h in range(24)}, {}
    for h in range(24):
        v = gd.load(os.path.join(HERE, "build", "day_ac_n1_risk" + B.NAME[day], f"hour{h}.pkl"))["ver"]
        setting[h] = v[-1]["key"]
        S[h, "action"] = sch[h, setting[h]]
    return S, setting, acc, old


def runs(procs, day, S, hours, n_runs, seed, build):
    """New runs of one day, stored after the last one."""
    path = os.path.join(build, f"day{day}.pkl")
    if os.path.exists(path):
        return gd.load(path)
    tasks = []
    for h in hours:
        for k, n in enumerate(n_runs):
            parts = np.random.SeedSequence([seed, day, h, k]).spawn(n // TASK)
            tasks += [(h, key, k, s, TASK) for key in ("n1", "action") for s in parts]
    R = {(h, key): dict(n=np.zeros(3, int), fail=np.zeros((3, 3), int), sets=[[], [], []], sec=np.zeros(3)) for h in hours for key in ("n1", "action")}
    with get_context("spawn").Pool(procs, _init, (day, S)) as pool:
        for h, key, k, n, f, s, sec in pool.imap_unordered(task, tasks, chunksize=4):
            r = R[h, key]
            r["n"][k] += n; r["fail"][k] += f; r["sets"][k].append(s); r["sec"][k] += sec
    for r in R.values():
        r["sets"] = [np.sort(np.concatenate(x)) for x in r["sets"]]
    gd.store(path, R)
    return R


def reproduce(procs, day, S, acc, old, hours):
    """Test 1: the first task of the stored runs again with its old seed."""
    with get_context("spawn").Pool(procs, A._init, (day, S)) as pool:
        D4.repeat_earlier(pool, day, [h for h in hours if h in acc], old)
        if day == 4:
            have, sq = gd.load(os.path.join(HERE, "build", "day_ac_cvar_day4", "n1.pkl")), np.random.SeedSequence(D4.SEEDS["n1"]).spawn(24)
            k = 0
            for r in pool.imap_unordered(A.run_task, [(h, "n1", sq[h].spawn(D4.N_SECURE // A.TASK)[0], A.TASK, 1.0) for h in hours]):
                e = have[r["h"]]
                e = set(zip(e["u"].tolist(), e["l"].tolist(), e["fam"].tolist()))
                assert all(v in e for v in zip(r["u"].tolist(), r["l"].tolist(), r["fam"].tolist())), f"hour {r['h']}: earlier runs not reproduced"
                k += r["u"].size
            say(f"AC N-1 secure schedule: {len(hours)} tasks of {A.TASK} runs repeated, {k} losses above {A.TAIL_MIN:.0f} MWh identical")


def stored_runs(day, key, old):
    """Stored direct runs of a schedule by hour: number, and families of the failures."""
    if key == "n1":
        if day == 4:
            R = gd.load(os.path.join(HERE, "build", "day_ac_cvar_day4", "n1.pkl"))
        else:
            R = N1.merge([gd.load(os.path.join(HERE, "build", "day_ac_n1", f"risk_n1_{j}.pkl")) for j in range(4)])
    else:
        R = {h: r[0] for h, r in old.items()}
    return {h: (r["n"], r["fam"][np.maximum(r["u"], r["l"]) > ELL]) for h, r in R.items()}


# ------------------------------------------------------------------ results
def weighted(k, n, rate, level=0.05):
    """Sum of rate x k/n with the interval of Fay and Feuer for a weighted sum of Poisson counts."""
    w = rate / n
    y, v, m = float((w * k).sum()), float((w ** 2 * k).sum()), float(w.max())
    lo = v / (2 * y) * stats.chi2.ppf(level / 2, 2 * y * y / v) if y > 0 else 0.0
    hi = (v + m * m) / (2 * (y + m)) * stats.chi2.ppf(1 - level / 2, 2 * (y + m) ** 2 / (v + m * m))
    return y, lo, hi


def bound(k, n, rate, level):
    """Exact upper limits of the failure probabilities, each at this level, and their weighted sum."""
    return float((rate * np.where(k < n, stats.beta.ppf(1 - level, k + 1, np.maximum(n - k, 1)), 1.0)).sum())


def above(v, lim):
    return f"{sum(x[0] > lim for x in v.values())} (whole 95% interval above at {sum(x[1] > lim for x in v.values())}, below at {sum(x[2] < lim for x in v.values())})"


def compare(day, key, R, st, hours, sets):
    """Test 2: failures with one outage and with two branches that share a bus, against the stored direct runs."""
    fams, near = family_list(186), {s: i for i, s in enumerate(sets[1])}
    share = np.array([0.25, 0.25 * len(sets[1]) / (186 * 185 / 2)])
    text = []
    for k, name in enumerate(("one branch out", "two branches that share a bus")):
        chi, dof, a, b = 0.0, 0, 0, 0.0
        for h in hours:
            if h not in st:
                continue
            n, fam = st[h]
            old = sum((len(fams[f]) == 1) if k == 0 else (fams[f] in near) for f in fam)
            new, m = R[h, key]["fail"][k, 0], R[h, key]["n"][k]
            e = n * share[k] / m                                      # stored runs of this kind (expected number) for each new run
            a += old; b += new * e
            if old + new:
                chi += (old - new * e) ** 2 / (e * (old + new)); dof += 1
        text.append(f"{name}: {a} stored failures, {b:.1f} expected from the new runs, chi-square {chi:.1f} over {dof} hours (p = {stats.chi2.sf(chi, max(dof, 1)):.2f})")
    say(f"  day {day}, {TITLE[key]}: " + "; ".join(text))


def task_none(a):
    """n runs of one schedule without an initiating outage: failures of the larger loss and of each rule."""
    h, key, ss, n = a
    W, t0 = A.W, time.process_time()
    st = W.state(h, key)
    Pl, Ql, Ps = W.inputs(h, np.random.default_rng(ss).standard_normal((n, W.g.udim)))
    none = np.zeros(0, int)
    e = np.array([W.cascade(st, Pl[i], Ql[i], Ps[i], none)[:2] for i in range(n)], float)
    e[~np.isfinite(e)] = np.inf                                       # a run without a finite loss counts as a failure
    return h, n, np.array([(e.max(1) > ELL).sum(), (e[:, 0] > ELL).sum(), (e[:, 1] > ELL).sum()]), time.process_time() - t0


def added(procs, data, sets, build):
    """Stage added: cascades without an initiating outage, and the sensitivity of the number of hours above the limit."""
    cells, level = [(d, h) for d in data for h in data[d]["hours"]], DELTA / 48
    part = {u: {c: bound(data[c[0]]["R"][c[1], "action"]["fail"][:, 0], data[c[0]]["R"][c[1], "action"]["n"], rates(u), DELTA / (48 * 3)) for c in cells} for u in UTILITY}
    n = {c: int(np.ceil(1.35 * -np.log(level) / (LIMIT - part["BPA"][c]) / 1e5) * 1e5) if c != NOON else 5_000_000 for c in cells}
    say(f"Added after the results above had been read. Runs of the actions without an initiating outage: {sum(n.values()):.3e}, from {min(n.values())} to {max(v for c, v in n.items() if c != NOON)} at an hour and {n[NOON]} at noon of day 3")
    K = {}
    for d in data:
        path = os.path.join(build, f"none{d}.pkl")
        if not os.path.exists(path):
            R = {h: [0, np.zeros(3, int), 0.0] for h in data[d]["hours"]}
            tasks = [(h, "action", s, 2000) for h in R for s in np.random.SeedSequence([SEED + 1, d, h]).spawn(n[d, h] // 2000)]
            with get_context("spawn").Pool(procs, A._init, (d, data[d]["S"])) as pool:
                for h, m, f, sec in pool.imap_unordered(task_none, tasks, chunksize=4):
                    R[h][0] += m; R[h][1] += f; R[h][2] += sec
            gd.store(path, R)
        for h, x in gd.load(path).items():
            assert x[0] == n[d, h]
            K[d, h] = x
    say(f"failures {sum(x[1][0] for x in K.values())} in {sum(x[0] for x in K.values()):.3e} runs, {sum(x[2] for x in K.values()) / 3600:.1f} core-hours; hours with a failure: "
        + (", ".join(f"{h} h of day {d}: {x[1][0]} of {x[0]} (uniform rule {x[1][1]}, local rule {x[1][2]})" for (d, h), x in K.items() if x[1][0]) or "none"))
    k, m = K[NOON][1][0], K[NOON][0]
    say(f"noon of day 3, schedule of the last attempt: risk without an outage {k / m:.2e} [{stats.beta.ppf(0.025, k, m - k + 1):.2e}, {stats.beta.ppf(0.975, k + 1, m - k):.2e}]; together with the outages "
        + ", ".join(f"{k / m * (1 - rates(u).sum()) + weighted(data[NOON[0]]['R'][NOON[1], 'action']['fail'][:, 0], data[NOON[0]]['R'][NOON[1], 'action']['n'], rates(u))[0]:.2e} ({u})" for u in UTILITY))
    for u in UTILITY:
        t = {c: part[u][c] + (stats.beta.ppf(1 - level, K[c][1][0] + 1, K[c][0] - K[c][1][0])) for c in cells}
        no = [f"{h} h of day {d}" for d, h in cells if t[d, h] > LIMIT]
        say(f"{u}: risk of the actions with and without an initiating outage verified below one event in ten years at {sum(v <= LIMIT for v in t.values())} of {len(cells)} hours, jointly with a confidence of at least 95% "
            f"(largest bound at these hours {max([v for v in t.values() if v <= LIMIT], default=np.nan):.2e}); not at {no or 'none'}")
    mpc = c118.parse_matpower(os.path.join(HERE, "dl", "case118.m"))
    kv, ends = {int(b[0]): b[9] for b in mpc["bus"]}, [(int(f), int(t)) for f, t in mpc["branch"][:, :2]]
    trafo = np.array([kv[f] != kv[t] for f, t in ends])
    single = len({tuple(sorted(e)) for e in ends})
    say(f"sensitivity of the number of hours above one event in ten years (estimates of the larger loss); {trafo.sum()} of 186 branches are transformers, {single} branches without parallel circuits")
    many = [np.array([trafo[list(s)].sum() for s in g]) for g in sets]
    for name, f, scale in (("rates as above", 1.0, dict(BPA=1.0, NYISO=1.0)), ("transformers go out half as often as lines", 0.5, dict(BPA=1.0, NYISO=1.0)),
                           ("transformers go out a tenth as often as lines", 0.1, dict(BPA=1.0, NYISO=1.0)), ("no transformer goes out", 0.0, dict(BPA=1.0, NYISO=1.0)),
                           ("all rates halved", 1.0, dict(BPA=0.5, NYISO=0.5)), ("parallel circuits counted once", 1.0, dict(BPA=(single / 468) / (186 / 608)))):
        w = [np.where(c == 0, 1.0, float(f) ** c) for c in many]
        for u, v in scale.items():
            q = rates(u) * v * ((~trafo).sum() + f * trafo.sum()) / 186
            est = {key: np.array([sum(q[j] * w[j][np.asarray(data[d]["R"][h, key]["sets"][j], int)].sum() / data[d]["R"][h, key]["n"][j] / w[j].mean() for j in range(3)) for d, h in cells]) for key in TITLE}
            say(f"  {name}, {u}: " + "; ".join(f"{TITLE[key]} above at {(x > LIMIT).sum()} hours, mean {x.mean():.2e}, largest {x.max():.2e}" for key, x in est.items()))


def tables(data, sets, quick):
    cells = [(d, h) for d in data for h in data[d]["hours"]]
    m, rows = len(cells), []
    n_all = sum(data[d]["R"][h, key]["n"].sum() for d, h in cells for key in TITLE)
    say("=" * 120)
    say(f"Risk Pr(ENS > {ELL:.0f} MWh) of cascades that start with line outages, {m} hours; {n_all:.3e} new runs, "
        f"{sum(data[d]['R'][h, key]['sec'].sum() for d, h in cells for key in TITLE) / 3600:.1f} core-hours; limit of one event in ten years {LIMIT:.3e} an hour")
    say(f"branch sets: {len(sets[0])} single branches, {len(sets[1])} pairs that share a bus ({100 * len(sets[1]) / (186 * 185 / 2):.1f}% of all pairs), {len(sets[2])} connected sets of three")
    for u in UTILITY:
        say(f"  {u}: patterns an hour with one, two, three lines " + ", ".join(f"{x:.3e}" for x in rates(u)) + f" (sum {rates(u).sum():.4f})")
    P = {}
    for key in TITLE:
        fail = sum(data[d]["R"][h, key]["fail"] for d, h in cells)
        n = sum(data[d]["R"][h, key]["n"] for d, h in cells)
        say("-" * 120)
        say(f"{TITLE[key]}: failures with one, two, three branches out, larger loss " + ", ".join(f"{fail[k, 0]} of {n[k]} ({fail[k, 0] / n[k]:.2e})" for k in range(3))
            + "; uniform rule " + ", ".join(str(x) for x in fail[:, 1]) + "; local rule " + ", ".join(str(x) for x in fail[:, 2]))
        for u in UTILITY:
            q = rates(u)
            for j, (name, rule) in enumerate(RULES):
                v = {c: weighted(data[c[0]]["R"][c[1], key]["fail"][:, j], data[c[0]]["R"][c[1], key]["n"], q) for c in cells}
                P[key, u, rule] = v
                mean, (tot, lo, hi) = np.mean([x[0] for x in v.values()]), weighted(fail[:, j], n, q)
                part = q * fail[:, j] / n
                top = max(v, key=lambda c: v[c][0])
                say(f"  {u}, {name}: hours above one event in ten years {above(v, LIMIT)} of {m}"
                    + "".join(f", day {d}: {sum(v[c][0] > LIMIT for c in cells if c[0] == d)}" for d in data)
                    + f"; hours above 1e-4: {above(v, HIGH)}; largest {v[top][0]:.2e} [{v[top][1]:.2e}, {v[top][2]:.2e}] at {top[1]} h of day {top[0]}; "
                    f"mean {mean:.2e} [{lo:.2e}, {hi:.2e}], {8760 * mean:.3f} events a year" + (f", one in {1 / (8760 * mean):.0f} years; " if mean > 0 else "; ") +
                    "shares of one, two, three branches " + ", ".join(f"{100 * x / max(part.sum(), 1e-30):.0f}%" for x in part))
    say("-" * 120)
    for u in UTILITY:
        b = {c: bound(data[c[0]]["R"][c[1], "action"]["fail"][:, 0], data[c[0]]["R"][c[1], "action"]["n"], rates(u), DELTA / (48 * 3)) for c in cells}
        b1 = {c: bound(data[c[0]]["R"][c[1], "n1"]["fail"][:, 0], data[c[0]]["R"][c[1], "n1"]["n"], rates(u), DELTA / (48 * 3)) for c in cells}
        no = [f"{h} h of day {d}" for d, h in cells if b[d, h] > LIMIT]
        say(f"{u}: actions verified below one event in ten years at {sum(x <= LIMIT for x in b.values())} of {m} hours, jointly with a confidence of at least 97.5% (largest bound {max(b.values()):.2e}); not at {no or 'none'}; "
            f"the same bound for the AC N-1 secure schedule lies below the limit at {sum(x <= LIMIT for x in b1.values())}")
        r = [np.mean([x[0] for x in P[k, u, "max"].values()]) for k in TITLE]
        say(f"  mean risk of the AC N-1 secure schedule over that of the actions: {r[0] / max(r[1], 1e-30):.1f}")
        P["bound", u] = b
    say("-" * 120)
    say("hour by hour, larger loss: estimate [95% interval] of the AC N-1 secure schedule and of the action, in 1e-6 an hour; bound of the action")
    for d, h in cells:
        f = lambda key, u: "{:.2f} [{:.2f}, {:.2f}]".format(*(1e6 * x for x in P[key, u, "max"][d, h]))
        say(f"  day {d}, {h:2d} h: " + "; ".join(f"{u}: n1 {f('n1', u)}, action {f('action', u)}, bound {1e6 * P['bound', u][d, h]:.2f}" for u in UTILITY))
        rows.append([d, h] + [x for u in UTILITY for key in TITLE for x in P[key, u, "max"][d, h]] + [P["bound", u][d, h] for u in UTILITY]
                    + [P["n1", u, r][d, h][0] for u in UTILITY for r in ("u", "l")])
    say("-" * 120)
    for key in TITLE:                                                 # sets with the most failures
        for k in (0, 1, 2):
            x = np.bincount(np.concatenate([data[d]["R"][h, key]["sets"][k] for d, h in cells]).astype(int), minlength=len(sets[k]))
            i = np.argsort(-x)[:5]
            say(f"{TITLE[key]}, {k + 1} out: {np.count_nonzero(x)} of {len(sets[k])} sets failed at least once; most failures " + ", ".join(f"{sets[k][j]} {x[j]}" for j in i if x[j]))
    if not quick:
        gd.write_table(folders.table("ac_model_studies", "day_ac_utility_rates.dat"), ["day", "h"] + [f"{key}_{u}{e}" for u in UTILITY for key in TITLE for e in ("", "_lo", "_hi")]
                       + [f"bound_{u}" for u in UTILITY] + [f"n1_{u}_{r}" for u in UTILITY for r in ("uniform", "local")], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--stage", default="all", choices=("all", "runs", "tables", "added"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    quick, t0 = args.quick, time.time()
    build = os.path.join(HERE, "build", "day_ac_utility_rates" + "_quick" * quick)
    os.makedirs(build, exist_ok=True)
    say("=" * 120)
    say(f"Risk at the outage rates of two utilities{' (QUICK TEST, no result)' if quick else ''}; stage {args.stage}; started {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    sets, data = groups(), {}
    for day in DAYS[:1] if quick else DAYS:
        hours = [3, 12] if quick else list(range(24))
        S, setting, acc, old = schedules(day)
        if args.stage in ("all", "runs"):
            reproduce(args.procs, day, S, acc, old, hours)
            runs(args.procs, day, S, hours, N_QUICK if quick else N_RUNS, SEED + 1000 * quick, build)
            say(f"day {day}: runs stored, {time.time() - t0:.0f} s; settings of the actions " + ", ".join(f"{h} h {setting[h]}" + ("" if h in acc else " (not verified before)") for h in hours))
        data[day] = dict(hours=hours, old=old, S=S)
    if args.stage == "added":
        assert not quick, "the stage added has no quick test"
        for day, x in data.items():
            x["R"] = gd.load(os.path.join(build, f"day{day}.pkl"))
        added(args.procs, data, sets, build)
        say(f"elapsed {time.time() - t0:.0f} s")
        return
    if args.stage != "runs":
        say("comparison with the stored direct runs (larger loss of the two rules)")
        for day, x in data.items():
            x["R"] = gd.load(os.path.join(build, f"day{day}.pkl"))
            for key in TITLE:
                st = stored_runs(day, key, x["old"])
                compare(day, key, x["R"], st, x["hours"], sets)
                say(f"    stored runs without an outage: {sum(int((f == 0).sum()) for _, f in st.values())} failures in about {sum(n for n, _ in st.values()) / 2:.2e} runs")
        tables(data, sets, quick)
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
