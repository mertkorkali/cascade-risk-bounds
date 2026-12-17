#!/usr/bin/env python3
"""Importance sampling guided from hour to hour by the failures of the earlier hours (IEEE 118-bus system, AC model, schedule without action).

Run:   python3 -I ac_model_studies/risk_estimation/warm_start_ac.py [--procs 18] [--days 3 4 5 6]
It needs dl/case118.m, trained_score_small_set.npz, and in build/ the stored stages of verified_actions.py, random_accurate_runs.py, random_accurate_runs_day4.py, and
random_accurate_runs_small_set.py. It stores its runs in build/day_ac_warm/. With all four days it writes tables/ac_model_studies/day_ac_warm.dat. numpy and scipy only.

Question. The failures of the AC model at one hour show where those of the next hour may lie, and importance sampling can use them. But the commitment of the units and the
threshold change in steps, so the failure region can jump. Over the 24 hours of a day, how many AC runs does importance sampling need whose mixture is fitted to the runs of
the earlier hours, compared with direct sampling, for a 10% coefficient of variation at each hour? At which hours does it fail, and what does a preset rule that replaces it
there give?

Estimator W. At each hour 20,000 inputs are drawn from a mixture, the AC model runs on every one, and the estimate is the mean of w Y. Y is 1 if the larger loss of the two
collapse rules exceeds the threshold of the hour. w is the probability of the input in the model over that in the mixture. The mixture changes only the probabilities of
the 17,392 initiating families, and the 13 standard normal errors of load and solar output keep their distribution. Its parts are
  10%  the probabilities mu of the model,
   5%  the 186 single outages with equal probabilities,
  20%  the 17,205 pairs of outages with equal probabilities,
  25%  the pairs in proportion to the sum of the shares that their two branches have in the earlier near failures,
  40%  the families in proportion to mu sqrt(k/(n + 1)), with n earlier runs of a family and k near failures among them.
A near failure is a run with a loss above half the threshold of the new hour. The shares of the branches are shares of the weights w, averaged over the earlier hours. In both
learned parts an earlier hour counts half as much for every unit whose commitment differs from that of the new hour. The mixture depends on earlier runs alone, so the estimate
is unbiased. w is at most 1.1 for a pair, 3.3 for a single outage, and 10 for an input without an outage.

Start. A library starts the chain. It holds the 20,935 AC runs of days 1 and 2 that trained the score of random_accurate_runs_small_set.py, with their families, losses, and weights.
Its hours stay in the mixture of every hour with the further factor 0.3, and its runs are counted once. The chain uses neither the score nor the fast model, but both had helped
to choose the inputs of the library.

Comparisons
  L  the mixture of the library alone, without the runs of the earlier hours of the day.
  D  no library. The 1,000,000 stored direct runs of the first hour start the chain, and at least these runs are counted for that hour.
  P  as D, but the mixture uses the runs of the hour before alone.
  A  random routing of every input with the score that the same 20,935 runs trained (random_accurate_runs_small_set.py). Its AC runs are computed from the stored inputs, and its
     training runs are counted once.

Rule for abrupt changes (W+, D+, P+). A family is new at an hour if none of its earlier runs was a near failure. The rule looks at the runs of the hour whose loss lies between half
the threshold and the threshold. If new families hold more than 30% of the sum of their weights, the chain is not trusted at this hour, and estimator A gives the estimate. The
20,000 runs of the chain are still counted, and the chain goes on with them. The rule does not look at the failures, since a choice by them would bias the estimates that remain.

Main count. A chain that misses failures looks precise in its own runs. As in random_accurate_runs_gains.py, the runs needed are therefore computed from the failures of the 1,000,000
stored direct runs at each hour. With p their share, direct sampling needs 100 (1/p - 1) runs for a 10% coefficient of variation, and a mixture needs 100 (m/p - 1), with m the
mean of w over the same failures. The sums over the hours are compared for each day, without and with the library, and also with at least 20,000 runs at each hour. W is the
mean over four independent chains, and D and P are one chain each. The 95% intervals come from 4,000 resamples with Poisson counts of the direct failures, the same for all
estimators. The resamples also draw the chains of W with replacement.

Further results
  Tests of the chains. Their estimates against the direct ones (z at each hour, chi-square over the hours of a day). The runs that the chains predict from their own failures,
  and the variance between the four chains, both against the main count.
  Movement of the failure region. The share of the direct failures whose family, or one of whose branches, had a failure at the hour before. The same two shares with another
  failure of the same hour show how much is due to the limited number of failures.
  Processor time for the same precision, from the times of the chains and of 4,000 direct runs at each hour in the same stage.

Rules for the outcome on days 4 to 6, set in advance, with the library counted wherever it is used
  1. W needs fewer AC runs than direct sampling if the lower end of the 95% interval of the ratio of the sums is above 1 on all three days, and in part if this holds on one or two
     days. The same is stated for a ratio of 10.
  2. The number of hours at which W needs more AC runs than direct sampling, for each day.
  3. to 10. The rule of point 1 with a ratio of 1 for the use of the earlier hours (W against L), of the library (W against D), and of the rule for abrupt changes (W+ against W and D+
     against D), and for W and W+ against A in both directions.
The results are stated whatever they are.

Settings. All were chosen on day 3, from a few chains and from refits of the mixture to their stored runs. docs/RESULTS.md lists every setting tried. Three findings led to the form.
(1) Without a library, failures of new families cause nearly all AC runs of a chain. Therefore 35% of the inputs go to the three parts that do not depend on earlier runs.
Smaller shares would have lowered the runs of W on day 3 by up to 10%. They were not taken, since new families can be more frequent on other days.
(2) About three quarters of the failures come from families that fail with a probability above 0.1, and the errors of the failures differ little from those of all inputs. A shift of
the errors promises little, and none is used.
(3) Many new families are pairs of a branch that had already taken part in near failures. Without the part for them, W would need 2.8 times as many runs on day 3.
With 5,000, 10,000, and 20,000 runs at each hour, the totals hardly differ if at least these runs are counted. W needs about 20,000 runs at an average hour of day 3.
The rule for abrupt changes does not lower the runs of W on day 3, since the runs of the chain are still counted and W needs only 23,000 to 41,000 runs at the hours that the rule
replaces. Its limit of 30% was set with the chain without library. In the chain D of day 3, the rule finds seven of the nine later hours with more than 90,000 runs.

What was known before. All results for days 1 to 6 that existed by then had been read, among them the thresholds, the risks, and the runs of A at each hour. A first look at the stored families
of day 3 had shown that the failures of one hour alone guide the next hour well at most hours and badly at a few. No AC run and no analysis of a warm start had been made for
days 4, 5, and 6 before this script was stored.

Limits. The direct runs give about 100 failures at each hour, so the gain at a single hour is uncertain. A family that fails rarely and has a large weight can be missing among them, and the
intervals do not show this. The families can be listed here, with at most two outages among 186 branches. The parts with equal probabilities keep the weights of new families small only
because the model gives all pairs, and all single outages, the same probability. The thresholds come from the direct runs, whose number is not counted. The library and the test days
share the network, the outage model, and the kind of schedule. One AC run is one input under both collapse rules, as in the other scripts.

Added after the runs and after second calculations of their results, in this description only. The intervals of D and P hold for the one chain that was run and leave out the variation
between chains. The main count takes the runs that a 10% coefficient of variation needs, which are known only afterwards, while a chain makes 20,000 runs at each hour. docs/RESULTS.md
therefore also compares W with L and A with at least these runs of W counted. Twelve of the 69 hours of the test days have the load, the solar output, and the dispatch of an hour of the
library. The chains of day 3 that served to choose the settings are not counted.
Seeds: 20261481 (chains), 20261482 (processor time), 20261483 (resamples), each with the day. --quick tests the code on day 3 with 2,000 runs at each hour and other entropies, and writes
no table.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, argparse
from multiprocessing import get_context
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from scipy import stats
import verified_actions as A
import stratified_sampling_day as gd
import random_accurate_runs as R
import random_accurate_runs_missed as M
import random_accurate_runs_gains as Q
import random_accurate_runs_small_set as S                                   # also sets the load profiles of days 4 to 6
from stratified_sampling_one_hour import family_index, family_list

# ------------------------------------------------------------------ preset values (stated in the docstring)
DESIGN, TEST = 3, (4, 5, 6)                                            # day of the design, test days
N_RUNS, N_CHAIN = 20000, dict(W=4, D=1, P=1)                           # AC runs of a chain at each hour, independent chains of each kind
SET = dict(own=0.10, one=0.05, two=0.20, line=0.25, near=0.5, unit=0.5, library=0.3, prior=1.0)
NEW_MAX = 0.3                                                          # estimator A replaces a chain if new families hold a larger share (docstring)
N_DIRECT, N_TIME, N_BOOT, TENFOLD = 10 ** 6, 4000, 4000, 10.0          # stored and timed direct runs at each hour, resamples, limit of a rule for the outcome
LIBRARY = ("W", "W+", "L", "A", "D+", "P+")                            # estimators that use the runs of days 1 and 2
SEEDS = dict(chain=20261481, time=20261482, boot=20261483)
BUILD = os.path.join(HERE, "build", "day_ac_warm")

MU, FAMS, NL = gd.mu_exact(186), family_list(186), 186                 # probabilities of the initiating families, their branches, number of branches
NF = len(FAMS)
LINE = np.array([[f[0], f[-1]] if f else [0, 0] for f in FAMS])        # the two branches of a family (the same one twice for a single outage)
ONE, TWO = (np.array([len(f) == k for f in FAMS]) for k in (1, 2))


# ------------------------------------------------------------------ mixture of the next hour
def mixture(sets, on, l, s=SET):
    """Probabilities q of the initiating families at an hour with commitment on and threshold l, and the families with an earlier near failure.

    sets: one dict for every earlier hour, with the family fam and the loss of each AC run, its weight w (probability of its family over the one with which
    the run was drawn, divided by the number of runs), the commitment on of that hour, and factor (1, or that of the library)."""
    n, k, share = np.zeros(NF), np.zeros(NF), np.zeros(NL)
    for a in sets:
        c = a["factor"] * s["unit"] ** int((a["on"] != on).sum())
        y = (a["loss"] > s["near"] * l) & (a["fam"] > 0)                # near failures
        f, w = a["fam"][y], a["w"][y]
        n += c * np.bincount(a["fam"], minlength=NF)
        k += c * np.bincount(f, minlength=NF)
        if y.any():                                                    # shares of the branches in the near failures of this hour
            two = TWO[f]
            x = np.bincount(LINE[f, 0], w, NL) + np.bincount(LINE[f[two], 1], w[two], NL)
            share += c * x / w.sum()
    q = s["own"] * MU + s["one"] * ONE / ONE.sum() + s["two"] * TWO / TWO.sum()
    rest = 1 - s["own"] - s["one"] - s["two"]
    if not k.any():                                                    # nothing to learn from
        return q + rest * TWO / TWO.sum(), k > 0
    line = np.where(TWO, share[LINE].sum(1), 0.0)
    exact = MU * np.sqrt(k / (n + s["prior"]))
    return q + s["line"] * line / line.sum() + (rest - s["line"]) * exact / exact.sum(), k > 0


def library():
    """The training runs of random_accurate_runs_small_set.py (days 1 and 2), one data set for each hour and round, and their number."""
    sched, out = gd.load(os.path.join(S.BUILD, "schedules.pkl")), []
    for k in ("round0", "round1"):
        for (d, h), a in gd.load(os.path.join(S.BUILD, k + ".pkl")).items():
            out.append(dict(fam=a["fam"], loss=a["ens"].max(0), w=1 / a["r"] / a["n"], on=sched[d, h, 0]["pg"] > 1e-6, factor=SET["library"]))
    return out, sum(a["fam"].size for a in out)


# ------------------------------------------------------------------ stored runs of a day
def load_day(d):
    """Direct runs by hour, schedules, routed runs of estimator A, and the seed of the direct runs."""
    if d in (3, 4):
        before, sched, P, _, seed, _ = S.L.load_day(d)
    else:
        load = lambda k: gd.load(os.path.join(S.BUILD, f"day{d}", k + ".pkl"))
        base = load("direct")
        before, sched, P, seed = {h: base[h, 0] for h in range(24)}, load("schedules"), load("ac"), [S.SEEDS["direct"], d]
    return before, {(h, 0): sched[h, 0] for h in range(24)}, P, seed


def blocks(seed, h):
    return np.random.SeedSequence(seed).spawn(24)[h].spawn(N_DIRECT // A.TASK)


def first_set(B, seed, h, on):
    """The stored direct runs of one hour as a data set. Runs up to 100 MWh are stored by their number alone, so their families are drawn again."""
    n = sum(np.bincount(family_index(np.random.default_rng(s).standard_normal((A.TASK, 16)), NL)[0], minlength=NF) for s in blocks(seed, h))
    rest = n - np.bincount(B["fam"], minlength=NF)
    if rest.min() < 0 or n.sum() != B["n"]:
        raise SystemExit(f"{h} h, the families drawn again do not match the stored ones")
    fam = np.concatenate([np.repeat(np.arange(NF), rest), B["fam"]])
    return dict(fam=fam, loss=np.concatenate([np.zeros(rest.sum()), np.maximum(B["u"], B["l"])]), w=np.full(fam.size, 1 / fam.size), on=on, factor=1.0)


def direct_failures(pool, d, before, use, seed):
    """Families and features of the failures of the direct runs. Their inputs are drawn again from the seeds, run again, and compared with the stored families."""
    old = {h: np.sort(before[h]["fam"][np.maximum(before[h]["u"], before[h]["l"]) > l]) for h, l in use.items()}
    C = {h: ([], []) for h in use}
    for h, f, E in pool.imap(M.draw, [(h, s, A.TASK, np.unique(old[h])) for h in use for s in blocks(seed, h)], chunksize=8):
        C[h][0].append(f); C[h][1].append(E)
    runs = {(d, h): dict(fam=np.concatenate(f), E=np.concatenate(E)) for h, (f, E) in C.items()}
    R.ac_stage(pool, runs, {(d, h): l for h, l in use.items()}, size=100)
    fails = {}
    for (_, h), a in runs.items():
        y = a["ens"].max(0) > use[h]
        if not np.array_equal(old[h], np.sort(a["fam"][y])):
            raise SystemExit(f"day {d}, {h} h, the repeated failures differ from the stored ones")
        fails[d, h] = dict(fam=a["fam"][y], E=a["E"][y])
    R.renew(pool, fails)
    return {h: dict(fam=a["fam"], X=a["X"]) for (_, h), a in fails.items()}


# ------------------------------------------------------------------ chains
def chains(pool, d, use, on, starts, seed, say):
    """New AC runs of several independent chains. starts: {name: (data sets at the start, hour whose stored direct runs they are or None, earlier hours kept or None)}.
    Returns by chain and hour the mixture q, the families with an earlier near failure, and the families, losses, and seconds of the AC runs."""
    t0, sets, out = time.time(), {c: list(a[0]) for c, a in starts.items()}, {c: {} for c in starts}
    rng = {c: [np.random.default_rng(s) for s in np.random.SeedSequence([*seed, i]).spawn(len(use))] for i, c in enumerate(starts)}
    for j, (h, l) in enumerate(use.items()):
        now, run = [], dict(fam=[], E=[])
        for c, (_, direct, keep) in starts.items():
            if h != direct:
                q, seen = mixture(sets[c][-keep:] if keep else sets[c], on[h], l)
                now.append((c, q, seen))
                run["fam"].append(rng[c][j].choice(NF, size=N_RUNS, p=q / q.sum()))
                run["E"].append(rng[c][j].standard_normal((N_RUNS, 13)))
        if not now:
            continue
        run = {(d, h): {k: np.concatenate(x) for k, x in run.items()}}
        R.ac_stage(pool, run, {(d, h): l}, size=50)
        a = run[d, h]
        for i, (c, q, seen) in enumerate(now):
            k = slice(i * N_RUNS, (i + 1) * N_RUNS)
            f, loss = a["fam"][k], a["ens"][:, k].max(0)
            out[c][h] = dict(q=q, seen=seen, fam=f.astype(np.int32), loss=loss, sec=float(a["sec_ac"][k].sum()))
            sets[c].append(dict(fam=f, loss=loss, w=MU[f] / q[f] / N_RUNS, on=on[h], factor=1.0))
        say(f"  day {d}, {h} h, {len(now)} chains, {time.time() - t0:.0f} s")
    return out


def stage(d, procs, build, add, say):
    """Runs of one day: features of the direct failures, chains, and processor time of direct runs. Every step is stored and not repeated."""
    before, sched, P, seed = load_day(d)
    use, left = R.thresholds(before)
    on = {h: sched[h, 0]["pg"] > 1e-6 for h in range(24)}
    lib, n_lib = library()
    path = lambda k: os.path.join(build, k + ".pkl")
    os.makedirs(build, exist_ok=True)
    if not all(os.path.exists(path(k)) for k in ("features", "chains", "time")):
        with get_context("spawn").Pool(procs, M.start, (d, sched)) as pool:
            if not os.path.exists(path("features")):
                gd.store(path("features"), direct_failures(pool, d, before, use, seed))
            if not os.path.exists(path("chains")):
                h0 = min(use)
                first = [first_set(before[h0], seed, h0, on[h0])]
                start = dict(W=(lib, None, None), D=(first, h0, None), P=(first, h0, 1))
                starts = {f"{k}{i + 1}": start[k] for k, m in N_CHAIN.items() for i in range(m)}
                gd.store(path("chains"), chains(pool, d, use, on, starts, [SEEDS["chain"] + add, d], say))
            if not os.path.exists(path("time")):
                T = {h: np.zeros(2) for h in use}
                tasks = [(d, h, 250, s, use[h]) for h, q in zip(use, np.random.SeedSequence([SEEDS["time"] + add, d]).spawn(len(use))) for s in q.spawn(N_TIME // 250)]
                for h, k, s, _ in pool.imap_unordered(R.direct_task, tasks):
                    T[h] += k, s
                gd.store(path("time"), T)
    X, C, T = (gd.load(path(k)) for k in ("features", "chains", "time"))
    return dict(use=use, left=left, on=on, P=P, X=X, C=C, T=T, lib=lib, n_lib=n_lib)


# ------------------------------------------------------------------ analysis of one day
def need(w, x, q):
    """AC runs for a 10% coefficient of variation from the weights x of the direct failures, their counts w (resamples x failures), and their probability q."""
    return 100 * np.maximum((w * x).sum(1) / np.maximum(w.sum(1), 1e-9) / q - 1, 0)


def moved(F, G):
    """Shares of the failures F whose family, or one of whose branches, is among the failures G, and the same two shares for another failure of F itself."""
    n_f, b = np.bincount(F, minlength=NF), np.zeros(NL)
    lines = [np.unique(LINE[f]) if f else np.zeros(0, int) for f in F]
    for x in lines:
        b[x] += 1
    g = np.isin(np.arange(NL), LINE[G[G > 0]])
    return np.isin(F, G).mean(), np.mean([g[x].any() for x in lines]), (n_f[F] > 1).mean(), np.mean([(b[x] > 1).any() for x in lines])


def count(d, Z, score):
    """Main count of one day from the failures of its direct runs. Returns
      V    AC runs by estimator (chains x hours x resamples, the first resample is the estimate)
      T    their sums over the hours, with the mean over the chains, and some further sums
      new  for the chains W, D, and P the share of new families in the direct failures, in the weights of these failures, and in the runs that the rule looks at
      out  hours at which estimator A replaces a chain"""
    use, on, X, C = Z["use"], Z["on"], Z["X"], Z["C"]
    H, rng, t_dir = list(use), np.random.default_rng([SEEDS["boot"], d]), np.array([Z["T"][h][1] / Z["T"][h][0] for h in use])
    G = {k: [C[c] for c in C if c[0] == k] for k in "WDP"}
    V = {k: np.zeros((len(G.get(k, "1")), len(H), 1 + N_BOOT)) for k in ("direct", "A", "L", "W", "D", "P")}
    new = {k: np.zeros((len(x), len(H), 3)) for k, x in G.items()}
    for j, (h, l) in enumerate(use.items()):
        F, a = X[h]["fam"], Z["P"][h]
        w = Q.counts(rng, F.size, N_BOOT)                              # Poisson counts of the direct failures, the same for all estimators
        q = np.maximum(w.sum(1), 0.5) / N_DIRECT
        rate = lambda x: R.rates(R.predict(score, x, l), R.C_RATE, R.R_MIN)
        V["direct"][0, j] = 100 * (1 / q - 1)
        V["A"][0, j] = Q.runs(w, 1 / rate(X[h]["X"]), q, (rate(a["X"]) / a["r"]).sum() / a["n"])
        V["L"][0, j] = need(w, (MU / mixture(Z["lib"], on[h], l)[0])[F], q)
        for k, x in G.items():
            for i, y in enumerate(x):
                if h not in y:                                         # first hour of a chain that starts from direct runs
                    V[k][i, j], new[k][i, j] = np.maximum(V["direct"][0, j], N_DIRECT), (1.0, 1.0, 0.0)
                    continue
                r, z, loss = MU / y[h]["q"], ~y[h]["seen"], y[h]["loss"]
                f = y[h]["fam"][(loss > SET["near"] * l) & (loss <= l) & (y[h]["fam"] > 0)]                                # runs that the rule looks at
                V[k][i, j] = need(w, r[F], q)
                new[k][i, j] = z[F].mean(), (r * z)[F].sum() / r[F].sum(), (r * z)[f].sum() / r[f].sum() if f.size else 1.0
    out = {k: new[k][:, :, 2] > NEW_MAX for k in G}
    V.update({k + "+": np.where(out[k][:, :, None], N_RUNS + V["A"], V[k]) for k in G})
    pick = {m: np.concatenate([np.arange(m)[:, None], rng.integers(0, m, (m, N_BOOT))], 1) for m in sorted({v.shape[0] for v in V.values()})}
    total = lambda v: np.take_along_axis(v.sum(1), pick[v.shape[0]], 0).mean(0)         # in the resamples, the mean over chains drawn with replacement
    T = {k: total(v) for k, v in V.items()}
    T.update({k + " later": total(V[k][:, 1:]) for k in ("direct", "D", "P", "D+", "P+")})                                  # without the first hour
    T.update({k + " at least": total(np.maximum(V[k], N_RUNS)) for k in ("W", "W+")})
    sec = np.array([[y[h]["sec"] / y[h]["fam"].size for h in H] for y in G["W"]])
    T.update({"direct time": total(V["direct"] * t_dir[:, None]), "W time": total(V["W"] * sec[:, :, None])})
    return V, T, new, out


def tests(Z):
    """Estimates of the chains W by chain and hour, their variances for one run, and the AC runs that each chain predicts from its own failures."""
    est, var = np.zeros((2, sum(c[0] == "W" for c in Z["C"]), len(Z["use"])))
    for i, y in enumerate([Z["C"][c] for c in Z["C"] if c[0] == "W"]):
        for j, (h, l) in enumerate(Z["use"].items()):
            Y = (MU / y[h]["q"])[y[h]["fam"]] * (y[h]["loss"] > l)
            est[i, j], var[i, j] = Y.mean(), Y.var()
    return est, var, np.where(est > 0, 100 * var / np.maximum(est, 1e-30) ** 2, np.inf)


def analyse(d, Z, score, say):
    """Results of one day. Returns the sums T, the rows of the table, the hours with more runs than direct sampling, and sums for the tests."""
    use, on, X, c, H = Z["use"], Z["on"], Z["X"], Z["n_lib"], list(Z["use"])
    V, T, new, out = count(d, Z, score)
    est, var, own = tests(Z)
    v = {m: x[:, :, 0].mean(0) for m, x in V.items()}                   # AC runs by hour, mean over the chains
    gain, names = {m: v["direct"] / x for m, x in v.items()}, ("W", "L", "D", "P", "A", "W+", "D+", "P+")
    k = np.array([X[h]["fam"].size for h in H])
    p, pw, se = k / N_DIRECT, est.mean(0), np.sqrt(var.sum(0) / N_RUNS) / len(est)
    z = (pw - p) / np.sqrt(se ** 2 + p * (1 - p) / N_DIRECT)
    units = np.array([0] + [int((on[b] != on[a]).sum()) for a, b in zip(H, H[1:])])
    move = np.array([[np.nan] * 4] + [moved(X[b]["fam"], X[a]["fam"]) for a, b in zip(H, H[1:])])
    fam = np.concatenate([X[h]["fam"] for h in H])
    say("=" * 190)
    say(f"Day {d}, {'used for the design' if d == DESIGN else 'test day'}: {len(H)} hours, {k.sum()} direct failures from {np.unique(fam).size} families, {(fam == 0).sum()} of them without an outage and {ONE[fam].sum()} "
        "from single outages; hours left out " + (", ".join(f"{h} h ({x} failures above {l:.0f} MWh)" for h, l, x in Z["left"]) or "none"))
    say("  h: hour, l: threshold (MWh), units: units on (changed since the hour before), failed: direct failures, then the shares of them whose family or branch had failed at the hour before, the shares from new families, the")
    say("  ratios of direct sampling to each estimator (*: hour at which the rule replaces the chain), runs that the chains predict over the calculated ones, share of new families by the rule, chains replaced, and the risks in 1e-4")
    say("   h     l   units   failed | family branch | new W     D     P |     W  lowest highest      L       D        P        A | predicted   rule  replaced | risk W    (se)  direct      z")
    for j, (h, l) in enumerate(use.items()):
        one = V["direct"][0, j, 0] / V["W"][:, j, 0]
        star = {m: "*" if out[m][:, j].any() else " " for m in "DP"}
        say(f"  {h:2d}  {l:4.0f}  {on[h].sum():2d} ({units[j]:2d})  {k[j]:5d}  |  {move[j, 0]:4.2f}   {move[j, 1]:4.2f}  |  " + "  ".join(f"{new[m][:, j, 0].mean():4.2f}" for m in "WDP") + f" | {gain['W'][j]:5.1f}   {one.min():5.1f}   {one.max():5.1f}  "
            f"{gain['L'][j]:5.1f}  {gain['D'][j]:6.1f}{star['D']}  {gain['P'][j]:6.1f}{star['P']}  {gain['A'][j]:6.1f} |   {own[:, j].mean() / v['W'][j]:5.2f}     {new['W'][:, j, 2].mean():4.2f}    {out['W'][:, j].sum()} of {len(est)}  | "
            f" {1e4 * pw[j]:5.2f}  ({1e4 * se[j]:4.2f})  {1e4 * p[j]:5.2f}  {z[j]:5.2f}")
    say("  AC runs for a 10% coefficient of variation, summed over the hours: " + ", ".join(f"{m} {Q.text(T[m], '{:.3e}')}" for m in ("direct",) + names) + f"; library {c}")
    show(T, c, say)

    # where the runs go
    worse = {m: [h for j, h in enumerate(H) if gain[m][j] < 1] for m in names}
    say("  hours with more AC runs than direct sampling: " + ", ".join(f"{m} {len(x)}" + (f" ({', '.join(f'{h} h' for h in x)})" if x else "") for m, x in worse.items())
        + f"; hours at which W needs fewer runs than A: {(v['W'] < v['A']).sum()}")
    say("  new families after the first hour: " + ", ".join(f"{m} {100 * np.average(new[m][:, 1:, 0].mean(0), weights=k[1:]):.1f}% of the failures, {100 * np.average(new[m][:, 1:, 1].mean(0), weights=v[m][1:]):.0f}% of the AC runs" for m in "WDP"))
    for m in "WDP":
        x = [Z["C"][i] for i in Z["C"] if i[0] == m]
        for j in [j for j in np.argsort(gain[m]) if H[j] in x[0]][:4]:
            F = X[H[j]]["fam"]
            y = np.mean([np.where(i[H[j]]["seen"][F], 0, MU[F] / i[H[j]]["q"][F]) for i in x], 0)                           # weights of the failures from new families
            b = np.bincount(LINE[F, 0], y * (F > 0), NL) + np.bincount(LINE[F, 1], y * TWO[F], NL)
            say(f"  low ratio of {m}: {H[j]:2d} h, {gain[m][j]:.1f}; new families hold {100 * new[m][:, j, 0].mean():.0f}% of the failures and {100 * new[m][:, j, 1].mean():.0f}% of the weights, {100 * y[ONE[F]].sum() / max(y.sum(), 1e-9):.0f}% "
                "of this part from single outages" + "".join(f"; branch {i} in {100 * b[i] / y.sum():.0f}%" for i in np.argsort(-b)[:3] if b[i] > 0))
    for m, x in out.items():
        say(f"  hours at which the rule replaces {m}: " + (", ".join(f"{h} h" + f" in {x[:, j].sum()} of {len(x)}" * (len(x) > 1) for j, h in enumerate(H) if x[:, j].any()) or "none"))
    m = np.average(move[1:], axis=0, weights=k[1:])
    rank = lambda x: stats.spearmanr(units[1:], x[1:])[0]
    say(f"  direct failures whose family had failed at the hour before {m[0]:.2f}, with a branch that had failed there {m[1]:.2f}; with another failure of the same family at the same hour {m[2]:.2f}, of the same branch {m[3]:.2f}; "
        f"rank correlation of the number of changed units with the first share {rank(move[:, 0]):.2f}, with the ratio of P {rank(gain['P']):.2f}, with the ratio of W {rank(gain['W']):.2f}")

    # tests of the chains
    chi, between = float((z ** 2).sum()), (est.var(0, ddof=1) / p ** 2 * 100 * N_RUNS).sum()
    say(f"  estimates of the {len(est)} chains W against direct sampling: chi-square {chi:.1f} over {len(H)} hours (p = {stats.chi2.sf(chi, len(H)):.2f}), largest |z| {np.abs(z).max():.2f}, sum of the risks over the direct one "
        f"{pw.sum() / p.sum():.3f} (standard error {np.sqrt((se ** 2).sum() + (p / N_DIRECT).sum()) / p.sum():.3f})")
    say(f"  AC runs that the chains predict over the calculated ones {own.sum(1).mean() / v['W'].sum():.2f} (single chains " + ", ".join(f"{x:.2f}" for x in own.sum(1) / V["W"][:, :, 0].sum(1)) + "); variance between the chains over the "
        f"calculated one {between / v['W'].sum():.2f} (standard error for normal errors {np.sqrt(2 / (len(est) - 1) * (v['W'] ** 2).sum()) / v['W'].sum():.2f})")
    t_lib = S.training()[1]
    say(f"  processor time: direct {T['direct time'][0] / 3600:.2f} core-hours ({1e3 * T['direct time'][0] / T['direct'][0]:.2f} ms a run), W {T['W time'][0] / 3600:.2f} ({1e3 * T['W time'][0] / T['W'][0]:.2f} ms a run), library "
        f"{t_lib / 3600:.2f}; direct over W {Q.text(T['direct time'] / T['W time'])}, with the library {Q.text(T['direct time'] / (T['W time'] + t_lib))}")
    rows = [[d, h, l, float(p[j]), int(on[h].sum()), int(units[j]), int(k[j]), *map(float, move[j]), *(float(new[m][:, j, 0].mean()) for m in "WDP"), *(float(v[m][j]) for m in ("direct",) + names),
             *(int(out[m][:, j].sum()) for m in "WDP"), float(own[:, j].mean()), float(pw[j]), float(se[j]), float(z[j])] for j, (h, l) in enumerate(use.items())]
    return T, rows, worse, np.array([chi, len(H), own.sum(1).mean(), between, v["W"].sum(), (2 / (len(est) - 1) * v["W"] ** 2).sum()])


# ------------------------------------------------------------------ ratios and outcome
def cost(T, m, c):
    """AC runs of estimator m, with the library if it uses it."""
    return T[m] + c * (m.split(" ")[0] in LIBRARY)


def show(T, c, say):
    """Ratios of the sums T; c: runs of the library."""
    D, t = T["direct"], lambda a, b, f="{:.1f}": Q.text(a / b, f)
    for m in ("W", "W+"):
        say(f"  direct over {m} {t(D, T[m])}, with the library {t(D, T[m] + c)}, with the library and at least {N_RUNS} runs at each hour {t(D, T[m + ' at least'] + c)}; with the library, against direct sampling that omits the "
            f"inputs without an outage {t(D / 2, T[m] + c)}")
    say(f"  direct over L {t(D, T['L'])}, with the library {t(D, T['L'] + c)}; direct over A {t(D, T['A'])}, with its training runs (the library) {t(D, T['A'] + c)}")
    say("  " + "; ".join(f"direct over {m} {t(D, cost(T, m, c))}, without the first hour {t(T['direct later'], cost(T, m + ' later', c))}" for m in ("D", "P", "D+", "P+")) + " (D+ and P+ with the training runs of A)")
    pairs = (("L", "W"), ("D", "W"), ("P", "D"), ("W", "W+"), ("D", "D+"), ("P", "P+"), ("A", "W"), ("A", "W+"))
    say("  with the library where it is used: " + ", ".join(f"{a} over {b} {t(cost(T, a, c), cost(T, b, c), '{:.2f}')}" for a, b in pairs))


def outcome(T, c, worse, say):
    """Outcome by the preset rules. T: sums by day."""
    def rule(a, b, lim=1.0):
        k = sum(np.percentile((cost(T[d], a, c) / cost(T[d], b, c))[1:], 2.5) > lim for d in TEST)
        return "yes" if k == len(TEST) else f"in part ({k} of {len(TEST)} days)" if k else "no"
    say("OUTCOME BY THE PRESET RULES, with the library where it is used")
    say(f"  1. W needs fewer AC runs than direct sampling: {rule('direct', 'W')}; by more than a factor of {TENFOLD:.0f}: {rule('direct', 'W', TENFOLD)}")
    say("  2. hours at which W needs more AC runs than direct sampling: " + ", ".join(f"{len(worse[d]['W'])} on day {d}" for d in TEST))
    pairs = (("L", "W", "W, with the earlier hours of the day, needs fewer AC runs than the library alone (L)"), ("D", "W", "W, with the library, needs fewer AC runs than the chain without it (D)"),
             ("W", "W+", "W+, with the rule for abrupt changes, needs fewer AC runs than W"), ("D", "D+", "D+, with this rule, needs fewer AC runs than D"), ("A", "W", "W needs fewer AC runs than A"),
             ("W", "A", "A needs fewer AC runs than W"), ("A", "W+", "W+ needs fewer AC runs than A"), ("W+", "A", "A needs fewer AC runs than W+"))
    for i, (a, b, what) in enumerate(pairs, 3):
        say(f"  {i}. {what}: {rule(a, b)}")


def main():
    global N_RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=18)
    ap.add_argument("--days", type=int, nargs="+", default=[DESIGN, *TEST], choices=[DESIGN, *TEST])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0, say = time.time(), lambda t: print(t, flush=True)
    if args.quick:
        args.days, N_RUNS = [DESIGN], 2000
    say("=" * 190)
    say("Importance sampling guided from hour to hour by the failures of the earlier hours, AC model" + time.strftime(", started %Y-%m-%d %H:%M"))
    say(f"{N_RUNS} AC runs of a chain at each hour, chains {N_CHAIN}, mixture {SET}, limit of the rule {NEW_MAX}")
    score, T, rows, worse, stat = R.load_model(S.MODEL), {}, [], {}, {}
    for d in args.days:
        Z = stage(d, args.procs, os.path.join(BUILD, f"day{d}" + "_quick" * args.quick), 5000 * args.quick, say)
        T[d], r, worse[d], stat[d] = analyse(d, Z, score, say)
        rows += r
        say(f"elapsed {time.time() - t0:.0f} s")
    if set(TEST) <= set(args.days):
        say("=" * 190)
        say("Days " + ", ".join(map(str, TEST)) + " together, library counted once")
        show({k: sum(T[d][k] for d in TEST) for k in T[TEST[0]]}, Z["n_lib"], say)
        chi, hours, own, between, w, v2 = sum(stat[d] for d in TEST)
        say(f"  chains W: chi-square {chi:.1f} over {hours:.0f} hours (p = {stats.chi2.sf(chi, hours):.2f}), AC runs that the chains predict over the calculated ones {own / w:.2f}, variance between the chains over the calculated one "
            f"{between / w:.2f} (standard error for normal errors {np.sqrt(v2) / w:.2f})")
        say("-" * 190)
        outcome(T, Z["n_lib"], worse, say)
    if set(args.days) == {DESIGN, *TEST}:
        gd.write_table(folders.table("ac_model_studies", "day_ac_warm.dat"), ["day", "h", "threshold", "risk", "units", "units_changed", "direct_failures", "family_before", "branch_before", "family_same", "branch_same",
                       "new_W", "new_D", "new_P", "runs_direct", "runs_W", "runs_L", "runs_D", "runs_P", "runs_A", "runs_Wplus", "runs_Dplus", "runs_Pplus", "replaced_W", "replaced_D", "replaced_P", "runs_W_own",
                       "risk_W", "se_W", "z_W"], rows)
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
