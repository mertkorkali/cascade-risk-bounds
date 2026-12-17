#!/usr/bin/env python3
"""Verified actions on the test day that meet the risk limit at the trip thresholds of the model and at thresholds 10% lower (IEEE 118-bus
system, AC cascade model, day 3 of stratified_sampling_day.py).

Run with   python3 -I ac_model_studies/preventive_actions/trip_thresholds.py [--procs 21] [--stage all|tables] [--chain-until HH:MM] [--until HH:MM] [--quick]
It needs dl/case118.m, the stored schedules and the stored chain of verified_actions.py (build/day_ac/), and
tables/summary_figure/day_ac_n1.dat. It writes tables/ac_model_studies/day_ac_thresholds.dat and prints every number. numpy and scipy only.
Stage results are stored in build/day_ac_thresholds/, the chain after each hour. --quick runs three hours of day 2 with small sizes, a limit of
1e-3, and another seed in a folder of its own, and it writes no table.

Question. The actions that verified_actions.py verified hold Pr(ENS > 500 MWh) below 1e-4 at all 24 hours of the test day for the trip
thresholds of the model. With all thresholds 10% lower, the same schedules exceed the limit at 16 of 24 hours. Can an action be verified at
every hour that meets the limit also with thresholds 10% lower, and what does it cost? Either answer is stated as it is.

Set on December 12, 2026, and stored before the first run of this script on day 3. The results for day 3 that existed by then had been read,
among them the settings that verified_actions.py accepted, the risk of its schedules at the lower thresholds by hour, and the cost of the AC N-1
secure dispatch of n1_dispatch.py. With that dispatch, limits at 0.70 and 0.65 had not lowered the risk at 12 h. At r = 0.10 and even
hours, guarantee_cost.py had run limits down to 0.64 at the thresholds of the model. At the lower thresholds, only the schedule
without action and the schedules accepted by verified_actions.py had been run on day 3, and no run of this design had been made there. The code was
tested before, and these tests changed no setting.
  - On day 2 (--quick, other seeds and small sizes), the short evaluation of a failure described below and all four runs of each input gave the
    same result for 7,500 of 7,500 inputs, 13 of them failures.
  - On simulated failures, the chain accepted and rejected the same settings as hour_chain of verified_actions.py in 200 of 200 cases.

Day, model, and limit. Those of verified_actions.py, with its schedule without action (r = 0.10, m = 1.00) as the reference for costs. At every
hour, Pr(ENS > 500 MWh) must stay below EPS = 1e-4, jointly over the 24 hours with a confidence of at least 97.5%.

Failure. An input (initiating outages, loads, and solar output) counts as a failure if its loss exceeds 500 MWh at the trip thresholds of the
model OR at thresholds 10% lower for every branch (factor LOW = 0.9), under either collapse rule of ac_cascade_model.py. The run at the factor
0.9 comes first. If it fails with one of the two rules, the input is a failure and no further run is needed. If no branch trips there and no
collapse rule acts, the run at the factor 1.0 is identical and is not made. Otherwise the run at the factor 1.0 follows. The probability of this
failure is at least the risk at each of the two levels, so a verified limit holds at both.

Settings. A setting has a reserve r = 0.10, 0.15, ..., 0.30 and a post-outage limit m = 1.00, 0.95, ..., 0.55, with the dispatch of
verified_actions.py. The values 0.65, 0.60, and 0.55 of m are new. Each hour starts with the setting that verified_actions.py accepted there. The
settings that it had searched before are left out, since they had failed the verification at the thresholds of the model or lay above about
half the limit in the search, and their risk here is at least as high. All other settings follow in the order of their cost, also those new
ones that cost less than the accepted one. Settings with the same schedule count once. The start thus uses results from day 3. The samples
here are new and independent of them, so the verified statements keep their confidence.

Chain of an hour, with the rules and numbers of verified_actions.py.
  Search. Up to 100,000 runs in blocks of 20,000. A setting is dropped after a block if its count of failures is too large for a risk of EPS
  (Poisson tail below 0.001). After j = 0, 1, 2, or 3 rejected verifications it is chosen if 1.5 p + (1 + j) s <= EPS, with the estimate p and
  s = sqrt(max(failures, 1)) / runs.
  Verification on new runs. A stake is multiplied by 1 + b (EPS - X) in every run, with X = 1 in a failure and 0 otherwise, and with b set
  before each block of 1,000 runs from the earlier ones. The setting is accepted if the stake reaches 1/level. It is rejected if its count lies
  four standard errors above the limit after 100,000 runs, or after 1,000,000 runs. Verification j + 1 has the level 0.025/24 2^(-j-1). After
  four rejections, or after the last setting, the hour has no verified action.
  Two steps save runs and change no decision. A search ends when its count already rules out the choice at 100,000 runs, and a verification
  ends when the stake can no longer reach 1/level within 1,000,000 runs, even without a further failure.
Time. The hours are worked off in the order of the risk that verified_actions.py printed for its schedules at the lower thresholds, the lowest
first, so that a time limit leaves out few hours. Every hour has random numbers of its own, so the order does not affect its result. An hour
that is not finished at the time --chain-until counts as without a verified action, and this is stated.
Direct runs. Up to 500,000 new runs of every accepted schedule, in batches of 100,000, with the loss at both levels of the thresholds and for
each collapse rule, and exact 95% intervals (Clopper-Pearson). They use processes that the chain leaves free and continue after it. All
batches that are complete at the time --until are used. Their number depends on the time only.

Cost. Energy cost, in percent of the schedule without action, over the hours with a verified action. At the same hours, the cost is compared
with that of the actions of verified_actions.py and of the AC N-1 secure dispatch of n1_dispatch.py. The case file has no no-load or start-up
cost, so the added cost is also given with the assumed values of n1_dispatch.py, 250 $ for each added unit-hour and 1,000 $ for each added
start-up. In the totals of the day, an hour without a verified action has the setting of its last attempt, which is stated.

Rule for the outcome, set in advance. "Met at most hours" if an action is verified at 20 or more of the 24 hours, "met at some hours" if at 1
to 19, and otherwise "not met".

Limits. The statement covers two levels of the thresholds that are common to all branches. It covers no level between or below them and no
errors that differ among branches. The thresholds are 2.5 times the largest base-case flow of day 1 and no equipment ratings. Where a
post-outage limit cannot be met, it is exceeded at 10,000 $/MWh, and the largest excess is stated. The outage probabilities are far above real
ones, so the limit is one within this model. Hours are dispatched alone, without ramp limits. One day and one test system are used, and the AC
model is a prototype that has not been compared with real cascades.
Seeds 20261401 (chain), 20261402 (direct runs), and 20261403 (--quick).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, argparse, heapq
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
from scipy import stats
import verified_actions as A
import n1_dispatch as N1
import stratified_sampling_day as gd
from stratified_sampling_one_hour import family_index, family_list

LOW, M_NEW, N_OLD = 0.9, (0.65, 0.60, 0.55), 35
A.SETTINGS = SETTINGS = A.SETTINGS[:N_OLD] + [(r, m) for r in (0.10, 0.15, 0.20, 0.25, 0.30) for m in M_NEW]        # the old indices stay
ELL, EPS, DELTA = A.ELL, A.EPS, A.DELTA
N_BLOCK, N_SEARCH, P_DROP, HALF = A.N_BLOCK, A.N_SEARCH, A.P_DROP, A.HALF
BLOCK, N_CALL, N_PRIOR, BET_MAX, N_HIGH, N_STOP, J_MAX = A.BLOCK, A.N_CALL, A.N_PRIOR, A.BET_MAX, A.N_HIGH, A.N_STOP, A.J_MAX
TASK, N_BATCH, BATCHES = 2500, 100000, 5
SEEDS = dict(chain=20261401, truth=20261402)
HOURS = (0, 21, 6, 19, 18, 17, 8, 15, 10, 13, 22, 9, 11, 16, 23, 1, 4, 12, 3, 14, 20, 2, 5, 7)     # order of the work, see Time
QUICK_HOURS, QUICK_START = (3, 12, 19), (0.15, 0.85)
KINDS = ("lower thresholds, uniform rule", "lower thresholds, local rule", "model thresholds, uniform rule", "model thresholds, local rule")
P = lambda *x: print(*x, flush=True)


# ------------------------------------------------------------------ runs at both levels of the thresholds
def first_failure(st, x, o):
    """0 if the input is no failure, otherwise the position in KINDS (from 1) of the first run that fails."""
    run = A.W.ac.run
    for j, f in enumerate((LOW, 1.0)):
        r = run(st, *x, o, factor=f)
        if not r["ens"] <= ELL:                                      # a run without a finite loss counts as a failure
            return 2 * j + 1
        if r["collapse"]:
            if not run(st, *x, o, factor=f, local=True)["ens"] <= ELL:
                return 2 * j + 2
        elif r["ngen"] == 0:                                         # no trip and no collapse, the same run at the higher thresholds
            return 0
    return 0


def losses(st, x, o):
    """ENS in the order of KINDS."""
    r = A.W.ac.run(st, *x, o, factor=LOW)
    if not r["collapse"] and r["ngen"] == 0:
        return (r["ens"],) * 4
    low = r["ens"], A.W.ac.run(st, *x, o, factor=LOW, local=True)["ens"] if r["collapse"] else r["ens"]
    return (*low, *A.W.cascade(st, *x, o, 1.0)[:2])


def draw(h, key, ss, n, two=False):
    W = A.W
    U = np.random.default_rng(ss).standard_normal((n, W.g.udim))
    if two:
        U[:, 0] = 3.0                                                # two initiating outages, in the test of the code only
    return W.state(h, key), U, list(zip(*W.inputs(h, U))), [np.flatnonzero(o) for o in W.g.initiating(U)[0]]


def family(U, i):
    return family_index(U[i], A.W.g.nl)[0].astype(np.int32) if i.size else np.zeros(0, np.int32)


def chain_task(a):
    """Failures in n direct runs of one schedule, with position, kind, and family."""
    h, key, ss, n = a
    t0 = time.process_time()
    st, U, X, out = draw(h, key, ss, n)
    kind = np.array([first_failure(st, x, o) for x, o in zip(X, out)])
    i = np.flatnonzero(kind)
    return dict(n=n, i=i, kind=kind[i], fam=family(U, i), sec=time.process_time() - t0)


def truth_task(a):
    """All losses of n direct runs of one schedule; the runs above TAIL_MIN are kept."""
    h, key, ss, n = a
    t0 = time.process_time()
    st, U, X, out = draw(h, key, ss, n)
    e = np.array([losses(st, x, o) for x, o in zip(X, out)])
    e[~np.isfinite(e)] = np.inf
    i = np.flatnonzero(e.max(1) > A.TAIL_MIN)
    return dict(n=n, e=e[i], fam=family(U, i), sec=time.process_time() - t0)


def compare_task(a):
    """Test of the code. Inputs, failures, and differences between the short evaluation and four full runs of each input."""
    h, key, ss, n, two = a
    st, U, X, out = draw(h, key, ss, n, two)
    run, bad, fail = A.W.ac.run, 0, 0
    for x, o in zip(X, out):
        e = np.array([run(st, *x, o, factor=f, local=c)["ens"] for f in (LOW, 1.0) for c in (False, True)])
        k = first_failure(st, x, o)
        j = np.flatnonzero(~(e <= ELL))
        bad += k != (j[0] + 1 if j.size else 0) or not np.allclose(e, losses(st, x, o), rtol=0, atol=1e-9)
        fail += k > 0
    return n, fail, bad


# ------------------------------------------------------------------ chain of one hour
def bar(k, j):
    """Left side of the rule of the search at N_SEARCH runs with k failures after j rejected verifications."""
    return ((1 + HALF) * k + (1 + j) * np.sqrt(max(k, 1))) / N_SEARCH


def gather(R):
    """Failure indicator, kinds, and families of a list of tasks, in their order."""
    x, at = np.zeros(sum(r["n"] for r in R), bool), 0
    for r in R:
        x[at + r["i"]] = True
        at += r["n"]
    return x, np.concatenate([r["kind"] for r in R]), np.concatenate([r["fam"] for r in R])


def hour_chain(h, order, sq, rec):
    """Yields lists of run tasks, receives their results, and fills the record rec with the searches and verifications of the hour."""
    for i in order:
        n, j, e = 0, len(rec["ver"]), dict(i=i, n=0, k=0, kind=[], fam=[])
        rec["est"].append(e)
        while e["n"] < N_SEARCH:
            R = yield [(h, i, s, TASK) for s in sq.spawn(N_BLOCK // TASK)]
            x, kind, fam = gather(R)
            rec["sec"] += sum(r["sec"] for r in R)
            e["n"] += N_BLOCK; e["k"] += int(x.sum()); e["kind"] += kind.tolist(); e["fam"] += fam.tolist()
            if stats.poisson.sf(e["k"] - 1, e["n"] * EPS) < P_DROP or bar(e["k"], j) > EPS:
                break
        if e["n"] < N_SEARCH or bar(e["k"], j) > EPS:
            continue
        level = DELTA / 24 * 2.0 ** (-j - 1)
        goal, gain = -np.log(level), np.log1p(BET_MAX / (1.0 - EPS) * EPS)     # gain is the largest growth of the log stake in one run
        v = dict(i=i, state=None, n=0, k=0, made=0, level=level, kind=[], fam=[])
        rec["ver"].append(v)
        K = 0.0
        while v["state"] is None:
            R = yield [(h, i, s, TASK) for s in sq.spawn(N_CALL // TASK)]
            x, kind, fam = gather(R)
            rec["sec"] += sum(r["sec"] for r in R)
            v["made"] += N_CALL; v["kind"] += kind.tolist(); v["fam"] += fam.tolist()
            for y in x.reshape(-1, BLOCK).sum(1):
                p = (v["k"] + 0.5 * EPS * N_PRIOR) / (v["n"] + N_PRIOR)        # from the earlier blocks only
                b = min(max(1.0 - p / EPS, 0.0), BET_MAX) / (1.0 - EPS)
                K += (BLOCK - y) * np.log1p(b * EPS) + y * np.log1p(b * (EPS - 1.0))
                v["n"] += BLOCK; v["k"] += int(y)
                n, k = v["n"], v["k"]
                v["state"] = ("accepted" if K >= goal else "above" if n >= N_HIGH and k - 4 * np.sqrt(k) > n * EPS else
                              "no decision" if n >= N_STOP or K + (N_STOP - n) * gain < goal else None)
                if v["state"]:
                    break
        if v["state"] == "accepted" or len(rec["ver"]) == J_MAX:
            break
    rec["done"] = True


def accepted(a):
    return a["ver"][-1]["i"] if a["done"] and a["ver"] and a["ver"][-1]["state"] == "accepted" else None


def drive(pool, room, order, seeds, n_batch, path, t_chain, t_end):
    """Chains of all hours in their order of priority. Processes that they leave free make the direct runs of the accepted schedules."""
    hours, t0 = list(order), time.time()
    rec = {h: dict(h=h, est=[], ver=[], sec=0.0, done=False) for h in hours}
    live, jobs, queue, truth, first = {}, [], [], {}, True
    for h in hours:
        c = hour_chain(h, order[h], np.random.SeedSequence([seeds["chain"], h]), rec[h])
        x = next(c)
        live[h] = [c, list(enumerate(x)), [None] * len(x)]
    while live or queue or jobs:
        if live and time.time() > t_chain:
            P(f"time limit of the chain, hours not finished {sorted(live)}, {time.time() - t0:.0f} s")
            live = {}
        if time.time() > t_end:
            P(f"time limit of the direct runs, {time.time() - t0:.0f} s")
            break
        if first and not live:
            first = False
            gd.store(path("chain"), rec)
            P(f"chain stored, {time.time() - t0:.0f} s")
        for job in [j for j in jobs if j[0].ready()]:
            jobs.remove(job)
            r, kind, h, at = job[0].get(), *job[1:]
            if kind == "truth":
                truth[h, at[0]][at[1]] = r
                continue
            if h not in live:
                continue
            c, todo, got = live[h]
            got[at] = r
            if todo or any(g is None for g in got):
                continue
            try:
                x = c.send(got)
                live[h] = [c, list(enumerate(x)), [None] * len(x)]
            except StopIteration:
                del live[h]
                i = accepted(rec[h])
                P(f"  hour {h}, {len(rec[h]['est'])} settings searched, {len(rec[h]['ver'])} verifications, "
                  + (f"accepted {SETTINGS[i]}" if i is not None else "NO VERIFIED ACTION") + f", {time.time() - t0:.0f} s")
                gd.store(path("chain"), rec)
                for b in range(BATCHES if i is not None else 0):
                    ss = np.random.SeedSequence([seeds["truth"], h, b]).spawn(n_batch // TASK)
                    truth[h, b] = [None] * len(ss)
                    for s, q in enumerate(ss):
                        heapq.heappush(queue, (b, len(truth), s, (h, i, q, TASK)))
        while len(jobs) < room:
            h = next((h for h in hours if h in live and live[h][1]), None)
            if h is not None:
                at, t = live[h][1].pop(0)
                jobs.append((pool.apply_async(chain_task, (t,)), "chain", h, at))
            elif queue:
                b, _, s, t = heapq.heappop(queue)
                jobs.append((pool.apply_async(truth_task, (t,)), "truth", t[0], (b, s)))
            else:
                break
        time.sleep(0.01)
    if first:
        gd.store(path("chain"), rec)
    out = {}
    for (h, b), R in sorted(truth.items()):
        if all(r is not None for r in R):
            o = out.setdefault(h, dict(n=0, sec=0.0, e=[], fam=[]))
            o["n"] += sum(r["n"] for r in R); o["sec"] += sum(r["sec"] for r in R)
            o["e"] += [r["e"] for r in R]; o["fam"] += [r["fam"] for r in R]
    gd.store(path("truth"), {h: dict(o, e=np.concatenate(o["e"]), fam=np.concatenate(o["fam"])) for h, o in out.items()})
    P(f"direct runs stored, {sum(o['n'] for o in out.values()):.3e} runs, {time.time() - t0:.0f} s")


# ------------------------------------------------------------------ schedules, order of the settings, and tables
def orders(sch, hours, old):
    """Settings of every hour in the order of the search. old has the settings that verified_actions.py searched, its accepted one last."""
    same, out = lambda h, i, k: np.abs(sch[h, i]["pg"] - sch[h, k]["pg"]).max() < 1e-4, {}
    for h in hours:
        o = [old[h][-1]]
        for i in sorted((i for i in range(len(SETTINGS)) if sch[h, i] is not None), key=lambda i: (round(sch[h, i]["cost"], 4), i)):
            if not any(same(h, i, k) for k in old[h] + o):
                o.append(i)
        out[h] = o
    return out


def risk(T, which):
    """Failures of the direct runs T at the levels and rules which (positions in KINDS), with the estimate and its exact 95% interval."""
    k = int((T["e"][:, which].max(1) > ELL).sum())
    return k, k / T["n"], *A.interval(k, T["n"])


def show(r):
    return f"{r[1]:.2e} [{r[2]:.1e}, {r[3]:.1e}]"


def report(sch, order, rec, truth, start, quick):
    H, acc = sorted(rec), {h: accepted(rec[h]) for h in rec}
    ok = [h for h in H if acc[h] is not None]
    size = np.array([len(f) for f in family_list(186)])
    n1 = None if quick else np.genfromtxt(folders.table("ac_model_studies", "day_ac_n1.dat"), names=True)
    base, pct = {h: sch[h, 0] for h in H}, lambda h, i: 100 * (sch[h, i]["cost"] / sch[h, 0]["cost"] - 1)
    last = {h: acc[h] if acc[h] is not None else (rec[h]["ver"] or rec[h]["est"])[-1]["i"] for h in H}
    P("=" * 100); P("Accepted setting (r, m) by hour, with the one of verified_actions.py; added energy cost; units in operation; largest excess over a post-outage limit")
    for h in H:
        a, i, j = rec[h], acc[h], start[h]
        att = "; ".join(f"{SETTINGS[v['i']]} {v['state'] or 'not finished'}, {v['k']} failures in {v['n']} runs" for v in a["ver"])
        head = f"  {h:2d} h  {SETTINGS[i] if i is not None else 'NO VERIFIED ACTION' + ('' if a['done'] else ' (not finished)')} (earlier {SETTINGS[j]}), {len(a['est'])} of {len(order[h])} searched"
        x = sch[h, last[h]]
        P(f"{head}; {att or 'no verification'}; cost {pct(h, last[h]):+.2f}% (earlier {pct(h, j):+.2f}%" + (f", N-1 {n1['added_cost_pct'][h]:+.2f}%" if n1 is not None else "")
          + f"); units {base[h]['units']} to {x['units']} (earlier {sch[h, j]['units']}); excess {x['over']:.1f} MW")
        if i is None:
            b = min((e for e in a["est"] if e["n"]), key=lambda e: e["k"] / e["n"], default=dict(k=0, n=0, i=j))
            kinds = np.bincount([k for e in a["est"] + a["ver"] for k in e["kind"]], minlength=5)[1:]
            fam = np.array([f for e in a["est"] + a["ver"] for f in e["fam"]], int)
            top = sorted(((int((fam == f).sum()), family_list(186)[f]) for f in set(fam.tolist())), reverse=True)[:5]
            P(f"        lowest estimate in the search {b['k']} in {b['n']} at {SETTINGS[b['i']]}; first failing run of each failure " + ", ".join(f"{n} {k}" for n, k in zip(KINDS, kinds))
              + f"; most frequent outages (failures, branches) {top}")
    n_ok = len(ok)
    P(f"hours with a verified action {n_ok} of {len(H)}; not finished {[h for h in H if not rec[h]['done']]}; finished without one {[h for h in H if rec[h]['done'] and acc[h] is None]}")
    P(f"accepted setting equal to that of verified_actions.py at {sum(acc[h] == start[h] for h in ok)} hours {[h for h in ok if acc[h] == start[h]]}; verifications needed "
      + ", ".join(f"{j} at {sum(len(rec[h]['ver']) == j for h in ok)}" for j in range(1, 5)) + " hours")
    if not quick:
        P("OUTCOME by the rule set in advance  " + ("met at most hours" if n_ok >= 20 else "met at some hours" if n_ok else "not met"))
    est, ver = [e for a in rec.values() for e in a["est"]], [v for a in rec.values() for v in a["ver"]]
    runs = sum(e["n"] for e in est) + sum(v["made"] for v in ver)
    P(f"inputs of the chain, search {sum(e['n'] for e in est):.3e} ({len(est)} settings), verification {sum(v['made'] for v in ver):.3e} ({len(ver)} verifications, "
      f"{sum(v['state'] == 'accepted' for v in ver)} accepted); {sum(a['sec'] for a in rec.values()) / 3600:.2f} core-hours, {1e3 * sum(a['sec'] for a in rec.values()) / max(runs, 1):.2f} ms an input")
    P("-" * 100); P(f"Direct runs of the accepted schedules, Pr(ENS > {ELL:.0f} MWh) with exact 95% intervals; either level of the thresholds; thresholds of the model "
                    "(uniform rule, local rule); thresholds 10% lower (uniform rule, local rule)")
    R = {h: {n: risk(truth[h], w) for n, w in (("any", [0, 1, 2, 3]), ("low", [0, 1]), ("lu", [0]), ("ll", [1]), ("model", [2, 3]), ("mu", [2]), ("ml", [3]))} for h in ok if h in truth}
    for h, r in R.items():
        P(f"  {h:2d} h  {truth[h]['n']} runs; {show(r['any'])}; {show(r['model'])} ({r['mu'][1]:.1e}, {r['ml'][1]:.1e}); {show(r['low'])} ({r['lu'][1]:.1e}, {r['ll'][1]:.1e})")
    for name, n in (("either level", "any"), ("thresholds of the model", "model"), ("thresholds 10% lower", "low"), ("thresholds of the model, uniform rule", "mu"),
                    ("thresholds of the model, local rule", "ml"), ("thresholds 10% lower, uniform rule", "lu"), ("thresholds 10% lower, local rule", "ll")):
        if R:
            x = {h: r[n] for h, r in R.items()}
            t, s = max(x, key=lambda h: x[h][1]), min(x, key=lambda h: x[h][1])
            P(f"  {name}, hours with an estimate above the limit {sum(v[1] > EPS for v in x.values())}, whole interval below it {sum(v[3] < EPS for v in x.values())} of {len(x)}; largest "
              f"{show(x[t])} at {t} h; smallest {show(x[s])} at {s} h; mean {np.mean([v[1] for v in x.values()]):.2e}")
    if R:
        F = [(truth[h]["e"] > ELL, truth[h]["fam"]) for h in R]
        lo, mo, out = (np.concatenate(x) for x in ([f[:, :2].any(1) for f, _ in F], [f[:, 2:].any(1) for f, _ in F], [size[g] for _, g in F]))
        P(f"  failures at either level {(lo | mo).sum()}, at both {(lo & mo).sum()}, only at the lower thresholds {(lo & ~mo).sum()}, only at those of the model {(mo & ~lo).sum()}; with two "
          f"initiating outages {((lo | mo) & (out == 2)).sum()}, one {((lo | mo) & (out == 1)).sum()}, none {((lo | mo) & (out == 0)).sum()}")
        P(f"  direct runs {sum(truth[h]['n'] for h in R):.3e}, {sum(truth[h]['sec'] for h in R) / 3600:.2f} core-hours, {1e3 * sum(truth[h]['sec'] for h in R) / sum(truth[h]['n'] for h in R):.2f} ms an input")
    P("-" * 100); P("Energy cost, over the hours with a verified action and over the day (hours without one have the setting of their last attempt)")
    for name, X in (("hours with a verified action", ok), ("all hours", H)):
        if not X:
            continue
        c0, c, e = (sum(sch[h, f(h)]["cost"] for h in X) for f in (lambda h: 0, lambda h: last[h], lambda h: start[h]))
        u0, u, ue = (sum(sch[h, f(h)]["units"] for h in X) for f in (lambda h: 0, lambda h: last[h], lambda h: start[h]))
        P(f"  {name} ({len(X)}), without action {c0:,.0f} $; this study {100 * (c / c0 - 1):+.3f}% (by hour {min(pct(h, last[h]) for h in X):+.2f}% to {max(pct(h, last[h]) for h in X):+.2f}%), "
          f"actions of verified_actions.py {100 * (e / c0 - 1):+.3f}%, this study against them {100 * (c / e - 1):+.3f}%; unit-hours {u0}, {u}, {ue}")
        P(f"    with {N1.NO_LOAD:.0f} $ for each added unit-hour {100 * ((c + N1.NO_LOAD * (u - u0)) / c0 - 1):+.3f}%, actions of verified_actions.py {100 * ((e + N1.NO_LOAD * (ue - u0)) / c0 - 1):+.3f}%")
        if n1 is not None:
            q, uq = sum(sch[h, 0]["cost"] * (1 + n1["added_cost_pct"][h] / 100) for h in X), int(sum(n1["units"][h] for h in X))
            lower = [h for h in X if pct(h, last[h]) < n1["added_cost_pct"][h]]
            P(f"    AC N-1 secure dispatch at the same hours {100 * (q / c0 - 1):+.3f}%, this study against it {100 * (c / q - 1):+.3f}% (lower at {len(lower)} of {len(X)} hours {lower}); unit-hours {uq}, "
              f"with {N1.NO_LOAD:.0f} $ for each added unit-hour {100 * ((q + N1.NO_LOAD * (uq - u0)) / c0 - 1):+.3f}%")
    if len(H) == 24:
        c0 = sum(sch[h, 0]["cost"] for h in H)
        s0, u0 = N1.starts([sch[h, 0]["pg"] for h in H]), sum(sch[h, 0]["units"] for h in H)
        for name, f in (("this study", last), ("actions of verified_actions.py", start)):
            c, u, s = sum(sch[h, f[h]]["cost"] for h in H), sum(sch[h, f[h]]["units"] for h in H), N1.starts([sch[h, f[h]]["pg"] for h in H])
            P(f"  day, {name}, energy {100 * (c / c0 - 1):+.3f}%; unit-hours {u} (added {u - u0}); start-ups within the day {s} (added {s - s0}); with {N1.START_UP:,.0f} $ for each added "
              f"start-up {100 * ((c + N1.START_UP * (s - s0)) / c0 - 1):+.3f}%, with both assumed values {100 * ((c + N1.NO_LOAD * (u - u0) + N1.START_UP * (s - s0)) / c0 - 1):+.3f}%")
    if quick:
        return
    nan, rows = np.nan, []
    for h in H:
        i, r = acc[h], R.get(h)
        rows.append([h, int(i is not None), *(SETTINGS[i] if i is not None else (nan, nan)), pct(h, i) if i is not None else nan, base[h]["units"], sch[h, i]["units"] if i is not None else nan,
                     sch[h, i]["over"] if i is not None else nan, *SETTINGS[start[h]], pct(h, start[h]), sch[h, start[h]]["units"], n1["added_cost_pct"][h], n1["units"][h],
                     len(rec[h]["est"]), len(rec[h]["ver"]), truth[h]["n"] if r else 0, *((*r["any"][1:], *r["model"][1:], r["mu"][1], r["ml"][1], *r["low"][1:], r["lu"][1], r["ll"][1]) if r else [nan] * 13)])
    gd.write_table(folders.table("ac_model_studies", "day_ac_thresholds.dat"), ["h", "verified", "reserve", "post_limit", "added_cost_pct", "units_before", "units_after", "excess_mw", "earlier_reserve",
                   "earlier_post_limit", "earlier_cost_pct", "earlier_units", "n1_cost_pct", "n1_units", "searched", "verifications", "runs", "risk_either", "either_lo", "either_hi", "risk_model",
                   "model_lo", "model_hi", "model_uniform", "model_local", "risk_lower", "lower_lo", "lower_hi", "lower_uniform", "lower_local"], rows)


def clock(t):
    """Time of today given as HH:MM, in seconds."""
    if not t:
        return np.inf
    x = time.localtime()
    return time.mktime((x.tm_year, x.tm_mon, x.tm_mday, int(t[:2]), int(t[3:]), 0, 0, 0, -1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=21)
    ap.add_argument("--stage", default="all", choices=("all", "tables"))
    ap.add_argument("--chain-until"); ap.add_argument("--until")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    quick, day, T0, ctx = args.quick, 2 if args.quick else A.DAY, time.time(), get_context("spawn")
    if quick:
        globals().update(A.QUICK)
    seeds, hours = dict(chain=20261403, truth=[20261403, 1]) if quick else SEEDS, QUICK_HOURS if quick else HOURS
    build = os.path.join(HERE, "build", "day_ac_thresholds" + ("_quick" if quick else ""))
    os.makedirs(build, exist_ok=True)
    path = lambda n: os.path.join(build, n + ".pkl")
    P("=" * 100); P(f"Limit at two levels of the trip thresholds (factors 1.0 and {LOW}), day {day}{' (QUICK TEST, other seeds)' if quick else ''}; Pr(ENS > {ELL:.0f} MWh) <= {EPS:g} at every hour "
                    f"for a failure at either level and with either collapse rule; started {time.strftime('%H:%M')}")
    if quick:
        old = {h: [SETTINGS.index(QUICK_START)] for h in hours}
    else:
        chain = gd.load(os.path.join(HERE, "build", "day_ac", "chain.pkl"))
        old = {h: [e["i"] for e in chain[h]["est"]] for h in hours}
        assert all(chain[h]["ver"][-1]["state"] == "accepted" and old[h][-1] == chain[h]["ver"][-1]["i"] for h in hours)
    if not os.path.exists(path("schedules")):
        sch = {} if quick else {(h, k): v for (h, k), v in gd.load(os.path.join(HERE, "build", "day_ac", "schedules.pkl")).items() if not isinstance(k, tuple)}
        with ctx.Pool(args.procs, A._init, (day, {})) as pool:
            sch.update({(h, k): v for h, k, v in pool.imap_unordered(A.schedule_task, [(h, i) for h in hours for i in range(len(SETTINGS)) if (h, i) not in sch], chunksize=2)})
        gd.store(path("schedules"), sch)
        P(f"schedules stored, {time.time() - T0:.0f} s")
    sch = gd.load(path("schedules"))
    order, start = orders(sch, hours, old), {h: old[h][-1] for h in hours}
    less = {h: [SETTINGS[i] for i in order[h] if sch[h, i]["cost"] < sch[h, start[h]]["cost"]] for h in sorted(hours)}
    P(f"settings to search by hour {[len(order[h]) for h in sorted(hours)]}; settings among them that cost less than the start { {h: x for h, x in less.items() if x} or 'none'}")
    new = [(h, i) for h in hours for i in range(N_OLD, len(SETTINGS)) if sch[h, i]]
    P(f"base cases of the new schedules, largest loading {max(sch[x]['first'] for x in new):.2f}, largest shed load {max(sch[x]['ens'] for x in new):.1f} MW, lowest voltage "
      f"{min(sch[x]['vmin'] for x in new):.3f} p.u., losses covered to {max(abs(sch[x]['gap']) for x in new):.2f} MW; new settings without a schedule {15 * len(hours) - len(new)}")
    if args.stage == "all":
        with ctx.Pool(args.procs, A._init, (day, sch)) as pool:
            if quick:
                x = np.array(pool.map(compare_task, [(h, start[h], [20261403, 2, h, j], 500, j > 0) for h in hours for j in range(5)], chunksize=1)).sum(0)
                P(f"test of the short evaluation, inputs {x[0]}, failures {x[1]}, differences {x[2]}")
            t_chain, t_end = clock(args.chain_until), clock(args.until)
            drive(pool, args.procs + 4, {h: order[h] for h in hours}, seeds, 10000 if quick else N_BATCH, path, t_chain, t_end)
    report(sch, order, gd.load(path("chain")), gd.load(path("truth")), start, quick)
    P(f"elapsed {time.time() - T0:.0f} s, ended {time.strftime('%H:%M')}")


if __name__ == "__main__":
    main()
