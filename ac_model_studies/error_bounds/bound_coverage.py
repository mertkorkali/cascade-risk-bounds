#!/usr/bin/env python3
"""Error level of the anytime-valid bound with a declared relative variance on estimates of the cascade risk in the AC model (IEEE 118-bus system,
days 3 and 4, schedule without action).

Run:   python3 -I ac_model_studies/error_bounds/bound_coverage.py [--procs 8]     (--quick tests the code on two synthetic populations and writes no table)
       python3 -I ac_model_studies/error_bounds/bound_coverage.py --stage added   (added after the results of the first call had been read, see below)
The first call makes no run of a cascade model. It needs the stored routed runs of random_accurate_runs.py (build/day_ac_routing/test/), random_accurate_runs_day4.py
(build/day_ac_routing_day4/), and verified_actions_random_accurate_runs.py (build/day_ac_routing_verify/), the stored direct runs that set the thresholds, and the
tables of variance_safeguard.py and early_stopping.py. It writes tables/ac_model_studies/day_ac_coverage.dat. numpy and scipy only.

Question. Panel (e) of the summary figure shows the anytime-valid sequence with a declared relative variance on synthetic repetitions. Does its upper
bound keep the same error level on estimates of the cascade risk from random routing to the AC model, with every rule of the method unchanged?

Populations. At each hour the stored sample of N = 3,000,000 inputs is the population. An input has the value 1/r if it was sent to the AC model (with
its known probability r) and failed, and 0 otherwise. A failure is a loss above the threshold of the hour in random_accurate_runs.py (500 to 4,000 MWh).
One repetition Z is the mean of these values over a block of M = 240,000 inputs, drawn independently and with replacement from the stored inputs of
the hour. The true value p is the mean over all N stored inputs, so E[Z] = p.
  A   all inputs, the unbiased estimator of the risk.
  B   only the inputs with a score above the level that 2% of the inputs exceed (function level of random_accurate_runs_level.py). Its p is the risk above
      the level. B is the main estimator.
  There are 47 hours, 23 of day 3 (7 h is left out there, as in random_accurate_runs.py) and 24 of day 4. A and B use the same draws, so they are the same
  wherever no stored failure lies below the level. They differ at 4 of the 47 hours, with one failure each (12, 13, and 17 h of day 3, 9 h of day 4).
Block size. M was chosen from the stored values alone, before any sequence was run. The relative variance of the value of one input of B has the median
22,729 over the 47 hours. Divided by 0.0953, the relative variance of one repetition in the panel (e) study, it gives 238,499 inputs, rounded to
240,000 for all hours and both estimators. The relative variance v of one repetition of B then has the median 0.0947 and lies between 0.026 and 0.45. For
A it goes up to 2.45 (9 h of day 4).

Method, the one of variance_safeguard.py with the variance of a pilot, unchanged (delta = 0.05). Nothing is tuned on these populations.
  Declared variance. v_d = k v_hat, with v_hat the squared sample coefficient of variation (ddof = 1) of a pilot of 20 further repetitions for each
  sequence, drawn independently, and k = 1.878 the 95th percentile of v/v_hat over 100,000 pilots of the benchmark of panel (e), computed again from
  its seed. The pilot is not counted in n.
  Sequence. After each repetition n up to 400, a candidate value is retained if its Catoni sum has an absolute value below n c^2/2 + log(4/delta), with
  c = sqrt(2 log(4/delta)/100). The candidates are 1,600 values, log-spaced from 0.02 to 50 times the true value.
  Safeguard. The betting e-process on halved squared differences of paired repetitions, at level delta/2, removes a candidate for good once it
  reaches 2/delta.
  Upper bound. The largest retained candidate. An error is an upper bound below p after any repetition from 2 to 400 (the false acceptance of panel (e)).
  Its nominal level is delta/4 = 1.25% if v_d is at least v.
  Comparison. The nonsequential bound of panel (e), that is, the mean plus the 0.975 quantile of Student's t times the standard error, with the same
  definition of an error. Its nominal level is 2.5% at one n that is set in advance.
  Test of the code at the start of each run. On the sequences and pilots of variance_safeguard.py, the functions used here must reproduce the stored tables
  e_g4_pilot.dat, e_g4_pilot_guard.dat, and e_estimated_variance.dat byte for byte, or the script stops.

Reported for A and B, over 10,000 sequences at each hour
  1. The share of sequences with an error, pooled over the 470,000 sequences with its exact (Clopper-Pearson) 95% interval, and by hour. A second interval
     from 2,000 resamples of the 47 hours shows how much the pooled share depends on the hours.
  2. The number of hours significantly above 1.25%, by a one-sided exact binomial test at level 0.05/47 for each hour. With 10,000 sequences this holds
     from 161 errors (1.61%) on.
  3. The share of sequences that end without a bound. Either the set has been empty after some repetition, which signals that the declared variance is
     too small, or after repetition 400 it still holds the largest candidate (50 p). Both parts are printed.
  4. The median half-width (largest minus smallest retained candidate, divided by 2 p) after repetition 400 over the sequences with a bound.
  5. The same error share for the nonsequential bound.
  6. The relation of the errors to the share of the second moment held by the largest single contribution (groups below 0.25, from 0.25 to 0.5, and from
     0.5 on, and the rank correlation over the hours), to the pilots that did not meet this contribution, and to the pilots whose v_d lies below v.
     The share of p that 400 repetitions are unlikely to meet follows from M and N alone, since every stored input is drawn with the same
     probability. Here 400 repetitions draw each stored input 32 times on average, so this share is zero at every hour. A pilot draws each of them
     1.6 times on average and does not meet a given stored failure with probability 0.20.
  As information, the errors without the safeguard, those before the set was first empty, those at the stop of panel (e) (first n with a relative half-width
  of 20%), and the same numbers for a third set of 24 populations, the verified actions of day 3 (inputs above the level with r of at least 0.1, limit
  500 MWh, 1.5 to 9 million stored inputs at each hour, same M).

Rule for the outcome, set in advance. For B, the bound "keeps its level" if the pooled share is at most 1.25% and no hour lies significantly above
it, "mostly keeps its level" if the pooled share is at most 1.25% but some hour lies significantly above it, and "does not keep its level" otherwise. A is
stated in the same way as the second result.

What was known before. The results of the routing studies of both days had been read, among them the single failures that hold 19% of the estimate (12 h of
day 3), 77% of the second moment (17 h of day 3), and 99% of the second moment (9 h of day 4). For the block size, the mean, the second moment, and
the largest contribution of every population were computed. No sequence had been run on any of them. rare_failure_mode.py had shown that a pilot's
variance fails when a mode with 10% to 25% of the risk is reached by only a few percent of the repetitions. In these populations one repetition meets a given
stored failure with probability 0.077. The largest contribution holds up to 12% of p for B and up to 44% for A. A worse result is therefore expected for A,
and errors above the nominal level are possible for B at the hours where one contribution holds much of the second moment.

Stage added, WRITTEN AFTER THE RESULTS OF THE FIRST CALL HAD BEEN READ. It changes no setting of the method and no earlier result. In the first call the bound
kept its level for B (0.25% errors) and failed for A at 17 h of day 3 and at 9 h of day 4, where one stored failure holds most of the second moment.
  1. The true relative variance v in place of the pilot's value, on the same sequences and without the safeguard, shows whether these errors come from the
     pilot. A separate calculation with other code had already given about 0.7% errors for A and B with the true v, and at most 0.9% at one hour.
  2. The stored sample can hold a failure with a low r far more or far less often than the model. The failures of the 1,000,000 direct runs of each hour
     were met without regard to the score. In a second set of 47 populations each of them stands for one in 1,000,000 inputs and has the value 1/r with
     probability r, so the rare large values have their natural frequency as far as the direct runs show it. Every failure then holds the same share of p.
     The scores come from random_accurate_runs_level.py (function scores, which repeats these failures from their seeds). The method, the block
     size, the estimators, and the definitions are the same, with 5,000 sequences at each hour. Here the share of p that 400 repetitions are
     unlikely to meet (failures met with a probability below one half) need not be zero, and it is printed. After a first run of this stage, which gave
     the same errors, the last two lines of each estimator were extended to B and to the expected share of p that 400 repetitions do not meet.

Limits. The populations are finite samples of the stored runs, and p is their mean and not the risk in the model. Failures that the stored inputs did not
meet are absent, so the test shows nothing about their effect on the bound. B bounds the risk above the level only. The hours belong to two days of one
network and one outage model, and they depend on each other. Both cascade models are prototypes that have not been compared with real cascades.
Seeds: 20261381 (sequences), 20261382 (pilots), 20261383 (resamples of the hours), 20261384 (--quick). The verified actions and part 2 of the stage added
use the entropies (seed, 1) and (seed, 2). The seeds 20261371 to 20261373 belong to n1_dispatch.py. The benchmark of panel (e) uses its own seeds.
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
import rare_failure_mode as G                                          # benchmark, sequence, and Student-t bound of variance_safeguard.py as functions

N_SEQ, BLOCK, M_INPUT, SHARE, N_BOOT = 10000, 250, 240000, 0.02, 2000
NOMINAL, ALPHA, GROUPS = G.DELTA / 4, 0.05, (0.0, 0.25, 0.5, 1.01)
SEEDS = dict(sequence=20261381, pilot=20261382, hours=20261383, quick=20261384)
LATE = G.TMAX + 1                                                     # time of an event that does not occur


# ------------------------------------------------------------------ populations
def day_populations():
    """Values 1/r of the stored failures of A and B by (day, hour), from the routed runs of both days."""
    import random_accurate_runs as R
    import random_accurate_runs_level as L
    out = {}
    for d in (3, 4):
        before, _, P, _, _, _ = L.load_day(d)
        for h, l in R.thresholds(before)[0].items():
            a = P[h]
            e = L.level(a, SHARE)[0]
            y, inside = a["ens"].max(0) > l, a["p"] >= e
            x = 1.0 / a["r"][y]
            X = np.stack([x, x * inside[y]]) if (y & ~inside).any() else x[None]          # one row if A and B are the same
            out[d, h] = dict(n=a["n"], X=X, l=l, e=e, runs=(len(a["r"]) / a["n"] * M_INPUT, inside.sum() / a["n"] * M_INPUT))
    return out


def action_populations():
    """The same for the stored inputs of the test with the verified actions of day 3, where only inputs above the level went to the AC model."""
    import verified_actions_random_accurate_runs as V
    import stratified_sampling_day as gd
    out = {}
    for h, blocks in gd.load(os.path.join(HERE, "build", "day_ac_routing_verify", "test.pkl")).items():
        n, m = sum(b["n"] for b in blocks), sum(len(b["r"]) for b in blocks)
        out[3, h] = dict(n=n, X=np.concatenate([V.weights(b) for b in blocks])[None], l=V.ELL, e=np.nan, runs=(m / n * M_INPUT,) * 2)
    return out


def direct_populations(procs):
    """A and B by (day, hour) with the failures of the direct runs. Each stands for one of the n direct runs and has the value 1/r with probability r."""
    import random_accurate_runs as R
    import random_accurate_runs_level as L
    out = {}
    for d in (3, 4):
        before, sched, P, _, seed, n_direct = L.load_day(d)
        use = R.thresholds(before)[0]
        score = L.scores(d, before, sched, use, seed, n_direct, procs)[0]
        for h, l in use.items():
            e, r = L.level(P[h], SHARE)[0], R.rates(score[h], R.C_RATE, R.R_MIN)
            inside = score[h] >= e
            out[d, h] = dict(n=before[h]["n"], X=(1.0 / r)[None] if inside.all() else np.stack([1.0 / r, inside / r]), r=r, l=l, e=e)
    return out


def moments(x, n, r=1.0):
    """Mean, relative variance of one repetition, number of failures, and largest shares of the mean and of the second moment in one contribution. The values
    x have the probability r/n for one input, with r = 1 for the stored routed runs."""
    p, q = (x * r).sum() / n, x * x * r
    return p, (q.sum() / n / p ** 2 - 1) / M_INPUT, int((x > 0).sum()), (x * r).max() / (x * r).sum(), q.max() / q.sum()


# ------------------------------------------------------------------ sequences (in the worker processes)
def repetitions(gen, m, reps, n, X, r=None):
    """Repetitions of m sequences, the means of M_INPUT values drawn with replacement from n stored inputs whose nonzero values are the columns of X (one row
    for each estimator, same draws). With r, the value of column i has the probability r[i]/n. Returns a matrix (m, reps) for each row, and the sequence and the
    stored failure of every nonzero draw."""
    c = gen.binomial(M_INPUT, (X.shape[1] if r is None else r.sum()) / n, m * reps)
    at = np.repeat(np.arange(m * reps), c)
    i = gen.integers(0, X.shape[1], c.sum()) if r is None else np.minimum(np.searchsorted(np.cumsum(r) / r.sum(), gen.random(c.sum()), side="right"), r.size - 1)
    return [np.bincount(at, x[i], m * reps).reshape(m, reps) / M_INPUT for x in X], at // reps, i


def evaluate(Z, vd):
    """The sequence of variance_safeguard.py without and with its safeguard, as in sequence_pass of rare_failure_mode.py, with the ends of the set after
    the last repetition in addition, and the Student-t bound. The true value is G.P. Times are LATE for events that do not occur."""
    m, grid = len(Z), G.PGRID
    cb, sv, inv = np.sqrt(2 * G.LOG_C / G.TSTAR), np.sqrt(vd)[:, None], 1.0 / (vd[:, None] * grid[None, :] ** 2)
    S, logK, removed = np.zeros((m, grid.size)), np.zeros((m, grid.size)), np.zeros((m, grid.size), bool)
    s1, s2, cnt = np.ones((m, grid.size)), np.full((m, grid.size), 2.0), 1
    recs = [dict(error=np.full(m, LATE), empty=np.full(m, LATE), stop=np.full(m, LATE), state=np.full(m, G.NO_STOP)) for _ in range(2)]
    for n in range(1, G.TMAX + 1):
        z = Z[:, n - 1][:, None]
        S += G.psi(cb * (z / grid[None, :] - 1.0) / sv)
        if n % 2 == 0:
            x = 0.5 * (z - Z[:, n - 2][:, None]) ** 2 * inv
            mean = s1 / cnt
            var = np.maximum(s2 / cnt - mean * mean, 1e-12)
            logK += np.log1p(np.clip((mean - 1.0) / (var + (mean - 1.0) ** 2), 0.0, G.LAM_MAX) * (x - 1.0))
            s1 += x; s2 += x * x; cnt += 1
            removed |= logK >= np.log(2 / G.DELTA)
        if n < 2:
            continue
        catoni = np.abs(S) < n * cb ** 2 / 2 + G.LOG_C
        for r, keep in zip(recs, (catoni, catoni & ~removed)):
            some = keep.any(1)
            up, lo = np.where(some, grid.size - 1 - np.argmax(keep[:, ::-1], 1), 0), np.where(some, np.argmax(keep, 1), 0)
            error = some & (up < G.IP)
            G.mark_first(r["error"], error, n)
            G.mark_first(r["empty"], ~some, n)
            new = (r["stop"] == LATE) & (r["empty"] == LATE) & ((grid[up] - grid[lo]) / (grid[up] + grid[lo]) <= G.HW_STOP)
            r["stop"][new], r["state"][new] = n, np.where(error, G.FALSE_ACC, np.where(grid[lo] > G.P, G.BELOW, G.INSIDE))[new]
            r["open"], r["half"] = some & (up == grid.size - 1), np.where(some, (grid[up] - grid[lo]) / (2 * G.P), np.nan)
    out = {k + s: v for s, r in zip(("_plain", ""), recs) for k, v in r.items()}
    return dict(out, student=G.student_t_pass(Z)["first_fa"])


def task(a):
    """One block of sequences of one population, for every estimator that differs."""
    key, n, X, seeds, k, r = a
    (Z, _, _), (Zp, seq, i) = (repetitions(np.random.default_rng(s), BLOCK, reps, n, X, r) for s, reps in zip(seeds, (G.TMAX, G.PILOT)))
    out, r = [], 1.0 if r is None else r
    for x, z, zp in zip(X, Z, Zp):
        p, v = moments(x, n, r)[:2]
        vd = k * zp.var(axis=1, ddof=1) / zp.mean(axis=1) ** 2
        out.append(dict(evaluate(z * (G.P / p), vd), under=vd < v, met=np.bincount(seq, i == (x * x * r).argmax(), BLOCK) > 0, y=(z / p).mean(1), y2=((z / p - 1) ** 2).mean(1)))
    return key, out


def first_error(Z, vd):
    """The times error_plain of evaluate from one candidate, the first one above the true value. The Catoni sum decreases in the candidate, so the largest
    retained candidate lies below this one if and only if its sum is at or below minus the threshold."""
    n, cb = np.arange(1, G.TMAX + 1), np.sqrt(2 * G.LOG_C / G.TSTAR)
    S = np.cumsum(G.psi(cb * (Z / G.PGRID[G.IP] - 1.0) / np.sqrt(vd)[:, None]), 1)
    out = (S <= -(n * cb ** 2 / 2 + G.LOG_C)) & (n >= 2)
    return np.where(out.any(1), out.argmax(1) + 1, LATE)


def true_task(a):
    """The sequences of task with the true relative variance and with the pilot's value, both without the safeguard."""
    key, n, X, seeds, k, _ = a
    (Z, _, _), (Zp, _, _) = (repetitions(np.random.default_rng(s), BLOCK, reps, n, X) for s, reps in zip(seeds, (G.TMAX, G.PILOT)))
    out = []
    for x, z, zp in zip(X, Z, Zp):
        p, v = moments(x, n)[:2]
        out.append(dict(true=first_error(z * (G.P / p), np.full(BLOCK, v)), pilot=first_error(z * (G.P / p), k * zp.var(axis=1, ddof=1) / zp.mean(axis=1) ** 2)))
    return key, out


def benchmark_task(a):
    key, Z, vd = a
    return key, [dict(evaluate(Z, vd), short=first_error(Z, vd))]


def collect(pool, function, tasks):
    """Joins the blocks of every population in order, for every estimator."""
    out = {}
    for (key, b), res in pool.imap_unordered(function, tasks, chunksize=1):
        out.setdefault(key, {})[b] = res
    return {key: [{k: np.concatenate([v[b][j][k] for b in sorted(v)]) for k in v[0][j]} for j in range(len(v[0]))] for key, v in out.items()}


def run(pool, pops, entropy, n_seq, k, function=task):
    """Sequences of every population. Returns their records by population and estimator (A, B)."""
    S, Q = (np.random.SeedSequence(e).spawn(len(pops)) for e in entropy)
    tasks = [((key, b), a["n"], a["X"], seeds, k, a.get("r")) for (key, a), s, q in zip(pops.items(), S, Q) for b, seeds in enumerate(zip(s.spawn(n_seq // BLOCK), q.spawn(n_seq // BLOCK)))]
    res = collect(pool, function, tasks)
    return {key: (res[key][0], res[key][-1]) for key in pops}


# ------------------------------------------------------------------ test of the code on the benchmark of panel (e)
def inflation():
    """Inflation factor of panel (e), with the draws of variance_safeguard.py."""
    gen, ratio = np.random.default_rng(G.SEED_CAL), []
    for _ in range(G.N_CAL // G.CAL_DRAW):
        zp = G.draw((G.CAL_DRAW, G.PILOT, G.N), gen)
        ratio.append(G.V_A / (zp.var(axis=1, ddof=1) / zp.mean(axis=1) ** 2))
    return float(np.quantile(np.concatenate(ratio), G.Q_CAL))


def benchmark(pool, k, say):
    Z = G.draw((G.R_GUARD, G.TMAX, G.N), np.random.default_rng(G.SEED_GUARD))
    zp = G.draw((G.R_GUARD, G.PILOT, G.N), np.random.default_rng(G.SEED_PILOT_A))
    vd = k * (zp.var(axis=1, ddof=1) / zp.mean(axis=1) ** 2)
    r = collect(pool, benchmark_task, [((0, b), Z[i:i + BLOCK], vd[i:i + BLOCK]) for b, i in enumerate(range(0, G.R_GUARD, BLOCK))])[0][0]
    for key, name in (("error_plain", "e_g4_pilot.dat"), ("error", "e_g4_pilot_guard.dat"), ("student", "e_estimated_variance.dat")):
        with open(folders.table("method_benchmarks", name)) as f:
            if f.read() != G.table_text(G.curve(r[key])):
                sys.exit(f"the functions of this script do not reproduce {name}")
    if not np.array_equal(r["short"], r["error_plain"]):
        sys.exit("the calculation from one candidate differs from that from all candidates")
    n = G.R_GUARD
    say(f"Test of the code passed. The functions reproduce e_g4_pilot.dat, e_g4_pilot_guard.dat, and e_estimated_variance.dat byte for byte. On this benchmark (v = {G.V_A:.4f}, {n} sequences) "
        f"the share of errors is {G.pct(G.share((r['error'] < LATE).sum(), n))}, {100 * (r['empty'] < LATE).mean():.2f}% of the sets have been empty, the median final half-width is "
        f"{100 * np.nanmedian(r['half']):.1f}%, and the nonsequential bound has {100 * (r['student'] < LATE).mean():.2f}% errors")


# ------------------------------------------------------------------ results
def summary(pops, res, j):
    """One row of numbers for each population; j = 0 for A and 1 for B."""
    rows = {}
    for key, a in pops.items():
        r, x = res[key][j], a["X"][-j]                                # the last row of X is B
        m, wrong, gone = r["error"].size, r["error"] < LATE, r["empty"] < LATE
        none = gone | r["open"]
        p, v, f, b1, s1 = moments(x, a["n"], a.get("r", 1.0))
        kw = int(wrong.sum())
        _, lo, hi = G.share(kw, m)
        rows[key] = dict(p=p, v=v, f=f, b1=b1, s1=s1, m=m, k=kw, lo=lo, hi=hi, above=stats.binom.sf(kw - 1, m, NOMINAL) < ALPHA / len(pops), none=none.mean(), gone=gone.mean(),
                         open=(r["open"] & ~gone).mean(), half=np.nanmedian(np.where(none, np.nan, r["half"])), student=int((r["student"] < LATE).sum()), plain=int((r["error_plain"] < LATE).sum()),
                         early=int((r["error"] < r["empty"]).sum()), stop=int((r["state"] == G.FALSE_ACC).sum()), stopped=int((r["stop"] < LATE).sum()), under=r["under"].mean(),
                         k_under=int((wrong & r["under"]).sum()), unmet=(~r["met"]).mean(), k_unmet=int((wrong & ~r["met"]).sum()), first=r["error"][wrong],
                         z=(r["y"].mean() - 1) / np.sqrt(v / m / G.TMAX), vr=r["y2"].mean() / v)
    return rows


def outcome(rows):
    pooled, above = sum(q["k"] for q in rows.values()) / sum(q["m"] for q in rows.values()), sum(q["above"] for q in rows.values())
    return "keeps its level" if pooled <= NOMINAL and not above else "mostly keeps its level" if pooled <= NOMINAL else "does not keep its level"


def describe(name, rows, rng, say, rule="OUTCOME BY THE PRESET RULE"):
    Q, T = list(rows.values()), lambda k: sum(q[k] for q in rows.values())
    m, e = T("m"), np.array([q["k"] / q["m"] for q in Q])
    boot = 100 * np.percentile(e[rng.integers(0, len(Q), (N_BOOT, len(Q)))].mean(1), [2.5, 97.5])
    up = [key for key, q in rows.items() if q["above"]]
    say(f"{name}, {len(Q)} populations, {m} sequences")
    say(f"    errors {G.pct(G.share(T('k'), m))} ({T('k')} sequences, nominal level {100 * NOMINAL:.2f}%), interval over resampled hours [{boot[0]:.2f}, {boot[1]:.2f}]; by hour median {100 * np.median(e):.2f}%, "
        f"largest {100 * e.max():.2f}%")
    say(f"    hours significantly above the nominal level {len(up)} of {len(Q)}" + (" (" + ", ".join(f"day {d} {h} h {100 * rows[d, h]['k'] / rows[d, h]['m']:.2f}%" for d, h in up) + ")" if up else "")
        + f"; hours with a share above it {int((e > NOMINAL).sum())}")
    say(f"    {rule}, the bound {outcome(rows)}")
    none, gone, opened = (np.mean([q[k] for q in Q]) for k in ("none", "gone", "open"))
    w = max(rows, key=lambda key: rows[key]["none"])
    say(f"    without a bound at the end {100 * none:.2f}% (set empty after some repetition {100 * gone:.2f}%, no upper end within the candidates {100 * opened:.2f}%), largest share {100 * rows[w]['none']:.1f}% at day "
        f"{w[0]} {w[1]} h; final half-width, median over the hours of their medians {100 * np.median([q['half'] for q in Q]):.1f}%, from {100 * min(q['half'] for q in Q):.1f}% to {100 * max(q['half'] for q in Q):.1f}%")
    s = np.array([q["student"] / q["m"] for q in Q])
    say(f"    nonsequential bound, errors {G.pct(G.share(T('student'), m))}, by hour {100 * s.min():.1f}% to {100 * s.max():.1f}%")
    say(f"    as information, errors without the safeguard {100 * T('plain') / m:.2f}%, errors before the set was first empty {100 * T('early') / m:.2f}%; at the stop with a 20% half-width, errors "
        f"{G.pct(G.share(T('stop'), m))} of all sequences, of which {100 * T('stopped') / m:.1f}% stop")
    for lo, hi in zip(GROUPS[:-1], GROUPS[1:]):
        g = [q for q in Q if lo <= q["s1"] < hi]
        if g:
            say(f"    largest contribution with {100 * lo:.0f}% to {min(100 * hi, 100):.0f}% of the second moment, {len(g)} hours, errors {G.pct(G.share(sum(q['k'] for q in g), sum(q['m'] for q in g)))}, hours "
                f"significantly above the nominal level {sum(q['above'] for q in g)}")
    if len(Q) > 2:
        say("    rank correlation over the hours of the error share with " + ", ".join(f"{t} {stats.spearmanr(e, [q[k] for q in Q])[0]:.2f}" for t, k in (
            ("the share of the second moment of the largest contribution", "s1"), ("its share of p", "b1"), ("the relative variance v", "v"))))
    part = lambda k, n, t: f"errors {100 * k / max(n, 1):.2f}% among the {n} sequences {t}"
    nu, nm = (int(round(sum(q[k] * q["m"] for q in Q))) for k in ("under", "unmet"))
    say(f"    pilots, {100 * nu / m:.2f}% declare less than v, " + part(T("k_under"), nu, "with such a pilot") + " and " + part(T("k") - T("k_under"), m - nu, "with another one"))
    say(f"    pilots, {100 * nm / m:.2f}% do not meet the largest contribution, " + part(T("k_unmet"), nm, "with such a pilot") + " and " + part(T("k") - T("k_unmet"), m - nm, "with another one"))
    first = np.concatenate([q["first"] for q in Q])
    if first.size:
        say(f"    first repetition with an error, median {np.median(first):.0f}, 5th to 95th percentile {np.percentile(first, 5):.0f} to {np.percentile(first, 95):.0f}")
    say(f"    simulated repetitions, mean of Z/p within {max(abs(q['z']) for q in Q):.1f} standard errors of 1 at every hour, sample variance {min(q['vr'] for q in Q):.3f} to {max(q['vr'] for q in Q):.3f} times v")


def by_hour(rows, pops, say):
    for (d, h), q in rows.items():
        say(f"  day {d} {h:2d} h  p {q['p']:.2e}, v {q['v']:.3f}, {q['f']} failures, largest contribution {100 * q['b1']:.1f}% of p and {100 * q['s1']:.1f}% of the second moment; errors {100 * q['k'] / q['m']:.2f}% "
            f"[{q['lo']:.2f}, {q['hi']:.2f}]{' ABOVE THE NOMINAL LEVEL' if q['above'] else ''}; without a bound {100 * q['none']:.2f}%; half-width {100 * q['half']:.1f}%; nonsequential "
            f"{100 * q['student'] / q['m']:.1f}%; pilots below v {100 * q['under']:.1f}%")


def added(pool, k, direct, say):
    """Stage added, written after the results of the first call had been read. direct holds the populations of part 2."""
    pops = day_populations()
    res = run(pool, pops, (SEEDS["sequence"], SEEDS["pilot"]), N_SEQ, k, true_task)
    say("-" * 100)
    say(f"1. The true relative variance on the same {len(pops) * N_SEQ} sequences, without the safeguard")
    for j, name in ((1, "B"), (0, "A")):
        e = {c: np.array([(res[key][j][c] < LATE).sum() for key in pops]) for c in ("true", "pilot")}
        up = {c: [f"day {d} {h} h {100 * x / N_SEQ:.2f}%" for (d, h), x in zip(pops, e[c]) if stats.binom.sf(x - 1, N_SEQ, NOMINAL) < ALPHA / len(pops)] for c in e}
        say(f"    {name}, errors with the true v {G.pct(G.share(e['true'].sum(), len(pops) * N_SEQ))}, by hour {100 * e['true'].min() / N_SEQ:.2f}% to {100 * e['true'].max() / N_SEQ:.2f}%, hours significantly above the "
            f"nominal level {', '.join(up['true']) or 'none'}; with the pilot's value {G.pct(G.share(e['pilot'].sum(), len(pops) * N_SEQ))}, such hours {', '.join(up['pilot']) or 'none'}")
    pops = direct
    res = run(pool, pops, ([SEEDS["sequence"], 2], [SEEDS["pilot"], 2]), N_SEQ // 2, k)
    say("-" * 100)
    f = np.array([a["r"].size for a in pops.values()])
    say(f"2. Populations from the failures of the direct runs, {f.sum()} failures at {len(pops)} hours ({f.min()} to {f.max()} at one hour); hours at which A and B differ {sum(len(a['X']) > 1 for a in pops.values())}")
    rng = np.random.default_rng([SEEDS["hours"], 2])
    for j, name in ((1, "B, inputs above the level"), (0, "A, all inputs")):
        rows = summary(pops, res, j)
        say("-" * 100)
        describe(name + ", failures of the direct runs", rows, rng, say, "by the same rule")
        e, few, open_ = [], [], []                                    # errors, failures that 400 repetitions are unlikely to meet, expected share of p that they do not meet
        for key, a in pops.items():
            t = a["r"][a["X"][-j] > 0] / a["n"] * G.TMAX * M_INPUT    # expected number of meetings of every failure; each holds the same share of p
            e.append(rows[key]["k"] / rows[key]["m"]); few.append(((t < np.log(2)).sum(), t.size)); open_.append(np.exp(-t).mean())
        few, e, open_ = np.array(few), np.array(e), np.array(open_)
        w = int((few[:, 0] / few[:, 1]).argmax())
        say(f"    share of p that {G.TMAX} repetitions are unlikely to meet, {few[:, 0].sum()} of {few[:, 1].sum()} failures ({100 * few[:, 0].sum() / few[:, 1].sum():.2f}%) at {(few[:, 0] > 0).sum()} hours, largest share "
            f"{100 * few[w, 0] / few[w, 1]:.1f}% ({few[w, 0]} of {few[w, 1]} at day {list(pops)[w][0]} {list(pops)[w][1]} h)")
        say(f"    expected share of p that {G.TMAX} repetitions do not meet, by hour median {100 * np.median(open_):.2f}%, rank correlation with the error share {stats.spearmanr(e, open_)[0]:.2f}; hours with the largest shares "
            + ", ".join(f"day {list(pops)[i][0]} {list(pops)[i][1]} h {100 * open_[i]:.1f}% (errors {100 * e[i]:.2f}%)" for i in np.argsort(-open_)[:6]))
        say("  by hour" if j else "  by hour, only where A differs from B")
        by_hour({key: q for key, q in rows.items() if j or len(pops[key]["X"]) > 1}, pops, say)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--stage", default="main", choices=["main", "added"])
    ap.add_argument("--quick", action="store_true", help="two synthetic populations, 500 sequences each, no table")
    args = ap.parse_args()
    t0, say = time.time(), lambda t: print(t, flush=True)
    say("=" * 100)
    say("Error level of the anytime-valid bound on estimates of the cascade risk in the AC model" + (", QUICK TEST on synthetic populations" if args.quick else ", days 3 and 4" + (", STAGE ADDED AFTER THE RESULTS" if args.stage == "added" else "")) + time.strftime(", started %Y-%m-%d %H:%M"))
    k = inflation()
    say(f"inflation factor {k:.4f}, pilots of {G.PILOT} repetitions, up to {G.TMAX} repetitions, delta {G.DELTA}, {M_INPUT} inputs in one repetition")
    direct = direct_populations(args.procs) if args.stage == "added" and not args.quick else None     # has its own pool
    with get_context("spawn").Pool(args.procs) as pool:
        benchmark(pool, k, say)
        if args.quick:
            g = np.random.default_rng(SEEDS["quick"])
            x = np.minimum(60.0, 1.0 / g.random(240))
            pops = {(0, 0): dict(n=3 * 10 ** 6, X=np.ones((1, 240))), (0, 1): dict(n=3 * 10 ** 6, X=np.stack([x, x * (x < x.max())]))}
            res = run(pool, pops, ([SEEDS["quick"], 0], [SEEDS["quick"], 1]), 500, k)
            for j, name in enumerate("AB"):
                rows = summary(pops, res, j)
                describe(f"{name}, synthetic", rows, g, say)
                by_hour(rows, pops, say)
            say(f"elapsed {time.time() - t0:.0f} s")
            return
        if args.stage == "added":
            added(pool, k, direct, say)
            say(f"elapsed {time.time() - t0:.0f} s")
            return
        pops = day_populations()
        say("-" * 100)
        v = {j: np.array([moments(a["X"][-j], a["n"])[1] for a in pops.values()]) for j in (0, 1)}
        miss = lambda reps: (1 - 1 / 3e6) ** (reps * M_INPUT)
        say(f"{len(pops)} populations of 3000000 stored inputs; relative variance of one repetition, {G.V_A:.4f} in the panel (e) study, B median {np.median(v[1]):.4f}, {v[1].min():.4f} to {v[1].max():.4f}, A median {np.median(v[0]):.4f}, {v[0].min():.4f} to "
            f"{v[0].max():.4f}; AC runs behind one repetition, median over the hours, A {np.median([a['runs'][0] for a in pops.values()]):.0f}, B {np.median([a['runs'][1] for a in pops.values()]):.0f}")
        say("hours at which A and B differ: " + ", ".join(f"day {d} {h} h ({int((a['X'][0] > 0).sum() - (a['X'][1] > 0).sum())} failure below the level)" for (d, h), a in pops.items() if len(a["X"]) > 1))
        say(f"a given stored failure is not met by one repetition with probability {miss(1):.3f}, by a pilot with {miss(G.PILOT):.3f}, and by {G.TMAX} repetitions with {miss(G.TMAX):.0e}, so the share of p that {G.TMAX} "
            f"repetitions are unlikely to meet is zero at every hour")
        res = run(pool, pops, (SEEDS["sequence"], SEEDS["pilot"]), N_SEQ, k)
        say(f"{len(pops) * N_SEQ} sequences finished, {time.time() - t0:.0f} s")
        rng = np.random.default_rng(SEEDS["hours"])
        R = {name: summary(pops, res, j) for j, name in enumerate("AB")}
        for name, text in (("B", "B, inputs above the level (main result)"), ("A", "A, all inputs (second result)")):
            say("-" * 100)
            describe(text, R[name], rng, say)
            say("  by hour" if name == "B" else "  by hour, only where A differs from B")
            by_hour({key: q for key, q in R[name].items() if name == "B" or len(pops[key]["X"]) > 1}, pops, say)
        cols = dict(risk="p", relvar="v", failures="f", top_p="b1", top_m2="s1", error="k", lo="lo", hi="hi", above="above", nobound="none", half="half", student="student", under="under")
        pct = {"b1", "s1", "none", "half", "under"}                   # shares printed in percent
        val = lambda q, c: 100 * q[c] / q["m"] if c in ("k", "student") else 100 * q[c] if c in pct else int(q[c]) if c in ("f", "above") else q[c]
        import stratified_sampling_day as gd
        gd.write_table(folders.table("ac_model_studies", "day_ac_coverage.dat"), ["day", "h", "threshold"] + [f"{c}_{name}" for name in "AB" for c in cols],
                       [[d, h, pops[d, h]["l"]] + [val(R[name][d, h], c) for name in "AB" for c in cols.values()] for d, h in pops])
        say("wrote tables/ac_model_studies/day_ac_coverage.dat")
        acts = action_populations()
        res = run(pool, acts, ([SEEDS["sequence"], 1], [SEEDS["pilot"], 1]), N_SEQ, k)
        rows = summary(acts, res, 1)
        say("-" * 100)
        describe("As information, the verified actions of day 3, inputs above the level with r of at least 0.1", rows, rng, say)
        n = [a["n"] for a in acts.values()]
        say(f"    stored inputs at one hour {min(n)} to {max(n)}, so 400 repetitions draw each of them {G.TMAX * M_INPUT / max(n):.1f} to {G.TMAX * M_INPUT / min(n):.1f} times on average")
        say("  by hour")
        by_hour(rows, acts, say)
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
