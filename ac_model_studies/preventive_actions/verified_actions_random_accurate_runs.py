#!/usr/bin/env python3
"""Verification of the actions of the test day from the inputs with a high score of a fast model alone, with a declared share of missed failures
(IEEE 118-bus system, AC model, day 3).

Run:   python3 -I ac_model_studies/preventive_actions/verified_actions_random_accurate_runs.py [--procs 14] [--stage all|repeat|day4|level|quick] [--quick]
It needs dl/case118.m, trained_score.npz, the stages schedules, chain, truth, and base of verified_actions.py (build/day_ac/), and the stage
test of random_accurate_runs.py (build/day_ac_routing/test/). The stage day4 needs the stages schedules, direct, and ac (or pool) of
random_accurate_runs_day4.py (build/day_ac_routing_day4/). Stage results are stored in build/day_ac_routing_verify/. The stage all writes
tables/ac_model_studies/day_ac_routing_verify.dat. The stage level tests the procedure on synthetic populations. --quick (or --stage quick) tests the code
on two hours with small numbers and writes no table. numpy and scipy only.

Question. A preventive action can be verified by sampling only the inputs whose score from a fast model exceeds a level (region B), bounding
the probability of a failure in B by a bound that holds at any stopping time, and dividing it by 1 - chi, with chi a declared upper limit on
the share of the failures outside B. verified_actions.py verified 24 actions with direct runs of the AC model. Does this second way work for the same
actions, how many AC runs does it take, and does the declared chi hold under the actions?

Setting of verified_actions.py. Day 3 with its inputs, AC model, trip thresholds, and the accepted schedule of every hour. A failure is a loss above
500 MWh for the larger loss of the two collapse rules, and the limit is Pr(failure) <= 1e-4. The actions were chosen there with direct AC runs,
which are not counted here, and the direct runs had shown that their risks lie below the limit (2.6e-5 to 7.5e-5).
Score. The probability p that the stored classifier of random_accurate_runs.py (trained on days 1 and 2 without action, not fitted again) gives
to a loss above 500 MWh, from the fast model with the schedule of the action.

Settings, fixed before the script was stored.
  Level e of every hour. The value of p that 2% of the inputs exceed, from 1,000,000 fast runs with the schedule of the action and no AC run. It is
  taken at the nearest edge of the score classes of random_accurate_runs.py (width 0.02 in log10 p), as in the calculations on earlier data, and
  the share of inputs above it is printed.
  Sampling. No AC run for p < e. For p >= e the AC model runs with probability r = min(1, max(0.1, 3 sqrt(p))). The constant 3 is the one of
  random_accurate_runs.py. Its lowest rate of 0.002 is replaced by 0.1, so that no weight 1/r exceeds 10.
  Declared share of missed failures. chi = 0.10 at every hour.
  Test. Level 0.025/24 at every hour, so the statements of all accepted hours hold jointly with a confidence of at least 97.5%. One attempt at each
  hour, in blocks of 500,000 inputs, and no decision after 30,000,000 inputs.
Where the settings come from. They were chosen on December 12, 2026, after the results for day 3 without action and the number of failures of the
actions in the stage truth of verified_actions.py had been read, and before any score of a run with an action had been computed. The calculations
used the stored runs of day 3 without action only, at the thresholds of random_accurate_runs.py (500 to 4,000 MWh, with risks near 1e-4).
  Level. The top 0.5%, 1%, 2%, and 3% of the inputs missed 99, 68, 22, and 9 of 2,938 direct failures (3.4%, 2.3%, 0.75%, and 0.31%), and the
  estimates of 2, 1, 0, and 0 hours were above 10%. The top 2% missed at most 5 of 96 failures at one hour (12 h).
  Sampling. With the top 2% and the rule above, a risk of 5e-5 needed an expected number of 2.2 million inputs and 5,900 AC runs, and a risk of 7.5e-5
  needed 9.8 million inputs and 24,800 AC runs (medians over the hours).
Nothing is changed after the script is stored.

Test of one hour. Let B be the result of the draw with probability r, and X = (B/r) 1{failure} 1{p >= e}, which lies in [0, 10]. A stake that
starts at 1 is multiplied by 1 + b (m0 - X) for every input, with m0 = (1 - chi) 1e-4 = 0.9e-4. The action is accepted at the end of the first
block at which the stake reaches 24/0.025 = 960.
  Validity. Suppose that Pr(failure) >= 1e-4 and that the declared share holds, that is, Pr(failure and p < e) <= chi Pr(failure). The draw does not
  depend on the AC model once the input is given, so E[X] = Pr(failure and p >= e) >= (1 - chi) Pr(failure) >= m0. The share b of a block is
  set from the earlier blocks only and lies in [0, 0.09], so every factor is at least 1 - 0.9 > 0, and its mean, given the past, is
  1 + b (m0 - E[X]) <= 1. The stake is a nonnegative supermartingale with the initial value 1, also if it is read at the block ends only. By
  Ville's inequality, it reaches 960 at any time with probability at most 0.025/24, whatever the stopping rule. The order of the inputs within a
  block does not matter, since b is constant there. The sum over the 24 hours is at most 0.025. The argument needs no property of the score
  other than the declared share, and neither a normal approximation nor a limit on a variance.
  Share b. b = min(0.09, max(0, g/(v + g^2))), with g = m0 minus the mean and v the variance of X over the earlier blocks and one artificial block with
  mean 0.55e-4 and second moment 1.5e-4. This is close to the fastest growth of the stake. It changes the power and not the level.

Parts
1. Levels e.
2. Share of missed failures. The direct runs of the stage truth (2,000,000 at each hour) whose initiating family had a failure are repeated from their
   seeds. The number and the families of the failures must equal the stored ones, or the script stops. The failures are then scored, and the
   share with p < e is given with exact (Clopper-Pearson) limits. The same follows for day 3 without action, from the stage base, at the thresholds of
   random_accurate_runs.py and the level of the top 2% of its stored scores (23 hours; known result 22 of 2,938).
3. The test above on new samples, for every hour. After the test the estimate of Pr(failure and p >= e) is compared with the direct estimate. It
   is slightly low on average, since the test ends after a favorable run of samples.
4. Comparison with direct sampling, (i) with the direct runs of the accepted verifications of verified_actions.py, whose levels were lower by factors of 2 to
   8, and (ii) with the expected number of runs of the direct test of verified_actions.py (its stake and its rule for b, without its rule for a rejection) at the
   level 0.025/24, from 2,000 synthetic sequences at each hour with the failure probability of the stage truth and at most 10,000,000 runs. The main ratio
   is (ii) divided by the AC runs of part 3 over the accepted hours. Its interval comes from 2,000 resamples of the hours. It shows how much the
   ratio depends on the hours and on the random stopping times, and it is no interval for other days. The ratio of the processor times
   uses stored times of direct runs, which were measured at other times and with other loads of the machine.
Stage repeat, ADDED AFTER THE RESULTS OF PARTS 1 TO 4 HAD BEEN READ. Part 4 divides an expected number of direct runs by the AC runs of a single day of
   tests. This stage gives the expected numbers for both, from 2,000 synthetic tests at each hour in which the failures of the stage truth, with
   their scores, stand for the failures of the model. A test without acceptance counts with 30,000,000 inputs. The 95% interval comes from
   400 resamples with Poisson numbers of copies of these failures. The stage changes no setting and makes no run of a cascade model. It was
   added because the day of part 3 was a favorable one. It needed fewer AC runs than 91% of the repetitions, mainly at 14 h, where the direct estimate
   of the risk is largest and only 60% of the repetitions accept. The ratio of the expected numbers (72) is therefore a better summary
   than the main ratio of part 4 (89).
Stage day4. The share of missed failures of the top 2% on day 4 without action, as in part 2, from the 1,000,000 direct runs at each hour and the
   stored scores of random_accurate_runs_day4.py.

Level on synthetic populations (stage level, before the script was stored). The stored routed runs of day 3 without action, reweighted to the sampling rule above
and scaled so that E[X] = m0 exactly, gave 20,000 synthetic tests at each of 23 hours. The stake reached 40 (level 0.025) in 1.42% of the tests
(1.2% to 1.7% by hour) and 960 (level 1.04e-3) in 0.052% (0.03% to 0.08% by hour), so the test keeps its level there.

Limits. The verified statement rests on the declared share of missed failures, which the test itself cannot show to be wrong. Part 2 estimates
this share, and it needs more direct AC runs than a direct verification, so it is a test of the method and not a step of it. The share at a single
hour is known from 52 to 150 failures only. The day is run once. Both models are prototypes that have not been compared with real
cascades, and half of their inputs start with an outage, so the limit is one within this model. The ratio of
the processor times is much smaller than the ratio of the AC runs, since most of the time goes to the fast runs (reason corrected after the run).
--quick runs 3 and 8 h of day 3 without action, whose results had been read, with a limit of 1e-3 and other seeds, so that no run with an
action is scored before the script is stored.
Seeds: 20261331 (levels), 20261332 (inputs and sampling of the test; block j draws from the entropy (20261332, j)), 20261333 (synthetic sequences),
20261334 (bootstrap). --quick adds 1,000, the stage level uses 20261333 + 1,000, and the stage repeat uses the entropies (20261333, 1) and
(20261334, 1).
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
import verified_actions as A
import stratified_sampling_day as gd
import random_accurate_runs as R
import random_accurate_runs_missed as M
import random_accurate_runs_day4 as D4                                 # also sets the profile of day 4 in every worker

DAY, ELL, EPS, DELTA, CHI = 3, 500.0, 1e-4, 0.025, 0.10
TOP, N_LEVEL, C_RATE, R_LOW, B_MAX = 0.02, 10 ** 6, 3.0, 0.1, 0.09
BLOCK, N_STOP, PRIOR = 500000, 3 * 10 ** 7, (0.55, 1.5)               # inputs; mean and second moment of the artificial block in multiples of EPS
N_SEQ, N_SEQ_LEVEL, N_DIRECT_MAX, N_BOOT, TRAIN = 2000, 20000, 10 ** 7, 2000, 163822
N_RESAMPLE = 400                                                      # resamples of the direct failures in the stage repeat
SEEDS = dict(level=20261331, test=20261332, synthetic=20261333, boot=20261334)
QUICK, QUICK_HOURS = dict(EPS=1e-3, N_LEVEL=10 ** 5, BLOCK=50000, N_STOP=10 ** 6, N_SEQ=200, N_DIRECT_MAX=10 ** 6), (3, 8)


# ------------------------------------------------------------------ sampling rule in the workers
def rule(p, c, r_min):
    """Probability of an AC run, 0 below the level; c holds the constant and the level."""
    return np.where(p >= c[1], np.minimum(1.0, np.maximum(r_min, c[0] * np.sqrt(p))), 0.0)


def start(day, schedules):
    """Models of one day, with the schedule of every hour under the key 0, and the sampling rule above in the fast stage."""
    M.start(day, schedules)
    R.rates = rule


def level_of(hist, n):
    """Edge of the score classes that a share TOP of the n inputs exceeds (nearest one), and the share above it."""
    g = np.concatenate([hist[::-1].cumsum()[::-1], [0]])
    i = int(np.argmin(np.abs(g - TOP * n)))
    return float(10.0 ** R.EDGES[i]), float(g[i] / n)


# ------------------------------------------------------------------ part 2: scores of the failures of direct runs
def failure_scores(pool, day, stored, use, seed, n_direct, model):
    """Repeats from their seeds the direct runs whose initiating family had a failure (loss above use[h]) and scores the failures. Returns p by hour
    and the number of repeated runs. The stored runs are those of all 24 hours in their order."""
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
            raise SystemExit(f"day {day}, {k[1]} h, the repeated failures differ from the stored ones ({int(y.sum())} and {old[k[1]].size})")
        fails[k] = dict(fam=a["fam"][y], E=a["E"][y])
    R.renew(pool, fails)
    return {k[1]: R.predict(model, a["X"], use[k[1]]) for k, a in fails.items()}, sum(len(a["fam"]) for a in runs.values())


def show_missed(name, p, e, say):
    """Share of the failures with p below the level e, pooled and by hour. Returns (number below, number of failures) by hour."""
    k = {h: (int((p[h] < e[h]).sum()), len(p[h])) for h in p}
    a, n = (sum(v[i] for v in k.values()) for i in (0, 1))
    lo, hi, up = M.limits(a, n)
    say(f"share of missed failures, {name}, {a} of {n}, {100 * a / n:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}], one-sided 95% upper limit {100 * up:.2f}%")
    say("    by hour " + ", ".join(f"{h} h {x}/{m}" for h, (x, m) in k.items()))
    w = max(k, key=lambda h: k[h][0] / max(k[h][1], 1))
    lo, hi, _ = M.limits(*k[w])
    say(f"    largest share of one hour {100 * k[w][0] / k[w][1]:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] at {w} h; hours without a missed failure {sum(x == 0 for x, _ in k.values())} of "
        f"{len(k)}; hours with an estimate above {100 * CHI:.0f}% {sum(x > CHI * m for x, m in k.values())}; hours whose one-sided 95% upper limit is above {100 * CHI:.0f}% "
        f"{sum(M.limits(x, m)[2] > CHI for x, m in k.values())}")
    return k


# ------------------------------------------------------------------ part 3: the test
def prior():
    return np.array([1.0, PRIOR[0] * EPS, PRIOR[1] * EPS]) * BLOCK    # inputs, sum, and sum of squares of X of the artificial block


def share(s):
    """b from the number of inputs, the sum of their X, and the sum of their squares (last axis of s)."""
    m = s[..., 1] / s[..., 0]
    g = (1.0 - CHI) * EPS - m
    return np.clip(g / (s[..., 2] / s[..., 0] - m * m + g * g), 0.0, B_MAX)


def replay(blocks):
    """Logarithm of the stake and b after and for every block; b of a block uses the earlier blocks only."""
    s, K, path, m0 = prior(), 0.0, [], (1.0 - CHI) * EPS
    for a in blocks:
        x, b = weights(a), float(share(s))
        K += (a["n"] - x.size) * np.log1p(b * m0) + np.log1p(b * (m0 - x)).sum()
        s = s + (a["n"], x.sum(), (x * x).sum())
        path.append((K, b))
    return np.array(path).reshape(-1, 2)


def weights(a):
    """Values X > 0 of a block, that is, 1/r of every failure."""
    return 1.0 / a["r"][a["ens"].max(0) > ELL]


def accepted(blocks):
    return bool(len(blocks)) and replay(blocks)[-1, 0] >= np.log(24 / DELTA)


def run_test(pool, hours, e, model, seed, path, say):
    """New samples in blocks for the open hours, side by side; the blocks are stored as they are completed."""
    data, t0 = gd.load(path) if os.path.exists(path) else {h: [] for h in hours}, time.time()
    for j in range(N_STOP // BLOCK):
        if all(len(data[h]) > j or accepted(data[h]) for h in hours):
            continue
        todo = [h for h in hours if len(data[h]) == j and not accepted(data[h])]
        # every hour keeps its place in the list, so the draws of a block do not depend on the other hours
        P = R.pool_stage(pool, {(DAY, h): (BLOCK if h in todo else 0, ELL, model, (C_RATE, e[h]), R_LOW) for h in hours}, [seed, j])
        P = {k: a for k, a in P.items() if k[1] in todo}
        R.ac_stage(pool, P, {k: ELL for k in P})
        for (_, h), a in P.items():
            data[h].append(dict({k: a[k] for k in ("n", "fam", "p", "r", "ens", "hist", "sec")}, sec_ac=a["sec_ac"].sum()))
        gd.store(path, data)
        say(f"  block {j + 1}, {len(todo)} hours sampled, accepted so far {sum(accepted(data[h]) for h in hours)} of {len(hours)}, {time.time() - t0:.0f} s")
    return data


# ------------------------------------------------------------------ synthetic sequences
def routed_sequences(x, q, n_seq, rng):
    """Tests with X = x[i] with probability q[i] for every input, and 0 otherwise. Returns the inputs to the stakes 1/DELTA and 24/DELTA (inf if
    not reached)."""
    s, K, m0 = np.tile(prior(), (n_seq, 1)), np.zeros(n_seq), (1.0 - CHI) * EPS
    first, act, cdf = np.full((n_seq, 2), np.inf), np.arange(n_seq), np.cumsum(q) / q.sum()
    cdf[-1] = 1.0
    for j in range(N_STOP // BLOCK):
        b, k = share(s[act]), rng.binomial(BLOCK, q.sum(), act.size)
        at = np.repeat(np.arange(act.size), k)
        v = x[np.searchsorted(cdf, rng.random(at.size), side="right")]
        K[act] += (BLOCK - k) * np.log1p(b * m0) + np.bincount(at, np.log1p(b[at] * (m0 - v)), act.size)
        s[act] += np.stack([np.full(act.size, float(BLOCK)), np.bincount(at, v, act.size), np.bincount(at, v * v, act.size)], 1)
        for c, a in enumerate((1 / DELTA, 24 / DELTA)):
            new = act[(K[act] >= np.log(a)) & np.isinf(first[act, c])]
            first[new, c] = (j + 1) * BLOCK
        act = act[np.isinf(first[act, 1])]
        if not act.size:
            break
    return first


def level_task(a):
    """Synthetic tests whose mean of X equals m0, from the routed runs of one hour without action."""
    h, x, q, ss = a
    q = q * ((1.0 - CHI) * EPS / (x * q).sum())
    f = routed_sequences(x, q, N_SEQ_LEVEL, np.random.default_rng(ss))
    return h, np.isfinite(f).sum(0), x.size, (x * q).sum(), (x * x * q).sum()


def level_test(procs, say):
    """False acceptances at E[X] = m0 for the stored routed runs of day 3 without action under the sampling rule of this script."""
    P = gd.load(os.path.join(HERE, "build", "day_ac_routing", "test", "ac.pkl"))
    use = R.thresholds(no_action())[0]
    jobs = []
    for (h, l), ss in zip(use.items(), np.random.SeedSequence(SEEDS["synthetic"] + 1000).spawn(len(use))):
        a, e = P[h], level_of(P[h]["hist"], P[h]["n"])[0]
        y = (a["ens"].max(0) > l) & (a["p"] >= e)
        r = rule(a["p"][y], (C_RATE, e), R_LOW)
        jobs.append((h, 1 / r, r / a["r"][y] / a["n"], ss))            # value of X and its probability for one input
    with get_context("spawn").Pool(procs) as pool:
        res = pool.map(level_task, jobs, chunksize=1)
    k, n = np.array([r[1] for r in res]), N_SEQ_LEVEL * len(res)
    for c, a in enumerate((1 / DELTA, 24 / DELTA)):
        lo, hi = A.interval(int(k[:, c].sum()), n)
        say(f"stake {a:.0f}, level {1 / a:.3e}, false acceptances {k[:, c].sum()} of {n}, {k[:, c].sum() / n:.2e} [{lo:.2e}, {hi:.2e}]; by hour {k[:, c].min() / N_SEQ_LEVEL:.2e} to "
            f"{k[:, c].max() / N_SEQ_LEVEL:.2e}")
    say(f"mean of X {min(r[3] for r in res):.3e} to {max(r[3] for r in res):.3e}, second moment {min(r[4] for r in res):.2e} to {max(r[4] for r in res):.2e}, failures that give the "
        f"values of X {min(r[2] for r in res)} to {max(r[2] for r in res)} by hour")


def direct_sequences(p, rng, n_seq=None):
    """Runs of the direct test of verified_actions.py at the level DELTA/24 in n_seq (N_SEQ) synthetic sequences with the failure probability p;
    N_DIRECT_MAX where it has not accepted by then, and the number of these sequences."""
    m = n_seq or N_SEQ
    K, k, out, act, n = np.zeros(m), np.zeros(m), np.full(m, float(N_DIRECT_MAX)), np.arange(m), 0
    while act.size and n < N_DIRECT_MAX:
        b = np.clip(1.0 - (k[act] + 0.5 * EPS * A.N_PRIOR) / (n + A.N_PRIOR) / EPS, 0.0, A.BET_MAX) / (1.0 - EPS)
        y = rng.binomial(A.BLOCK, p, act.size)
        K[act] += (A.BLOCK - y) * np.log1p(b * EPS) + y * np.log1p(b * (EPS - 1.0))
        k[act] += y; n += A.BLOCK
        done = K[act] >= np.log(24 / DELTA)
        out[act[done]] = n
        act = act[~done]
    return out, act.size


# ------------------------------------------------------------------ results
def no_action():
    base = gd.load(os.path.join(HERE, "build", "day_ac", "base.pkl"))
    return {h: base[h, 0] for h in range(24)}


def report(hours, acc, stored, chain, data, e, missed, seeds, table, say):
    say("-" * 100)
    say(f"3. Test on new samples; stake needed {24 / DELTA:.0f}, declared share of missed failures {100 * CHI:.0f}%, blocks of {BLOCK} inputs, at most {N_STOP}")
    S, est = {}, {}
    for h in hours:
        a, D = data[h], stored[h]
        n, m, x = sum(b["n"] for b in a), sum(len(b["r"]) for b in a), np.concatenate([weights(b) for b in a])
        path, kd = replay(a), A.count(D, ELL)
        ok = path[-1, 0] >= np.log(24 / DELTA)
        pd, se = kd / D["n"], np.sqrt((x * x).sum()) / n
        S[h] = dict(ok=ok, n=n, m=m, fast=sum(b["sec"] for b in a), ac=sum(b["sec_ac"] for b in a))
        est[h] = (x.sum() / n, se, pd, (kd - missed[h][0]) / D["n"])
        above = sum(b["hist"][np.searchsorted(R.EDGES, np.log10(e[h]) - 1e-9):].sum() for b in a) / n
        say(f"  {h:2d} h  setting {A.SETTINGS[acc[h]]}, level {e[h]:.2e}; {n} inputs ({100 * above:.2f}% above the level), {m} AC runs, {x.size} failures, largest weight "
            f"{x.max() if x.size else 0:.1f}; {'accepted' if ok else 'NO DECISION'}, stake {np.exp(path[-1, 0]):.3g}, b {path[:, 1].min():.3f} to {path[:, 1].max():.3f}; "
            f"Pr(failure in B) {x.sum() / n:.2e} (standard error {se:.1e}), {x.sum() / n / pd:.2f} times the direct estimate {pd:.2e} of Pr(failure); core-seconds "
            f"{S[h]['fast']:.0f} fast, {S[h]['ac']:.0f} AC")
    H = [h for h in hours if S[h]["ok"]]
    tot = {k: sum(S[h][k] for h in hours) for k in ("n", "m", "fast", "ac")}
    say(f"accepted {len(H)} of {len(S)} hours; no decision at {[h for h in hours if not S[h]['ok']] or 'none'}; inputs {tot['n']:.4e}, AC runs {tot['m']} ({100 * tot['m'] / tot['n']:.3f}% of the inputs), "
        f"by hour {min(v['m'] for v in S.values())} to {max(v['m'] for v in S.values())}; core-hours {tot['fast'] / 3600:.2f} for the fast runs and their scores and {tot['ac'] / 3600:.2f} for the AC runs "
        f"({1e3 * tot['fast'] / tot['n']:.3f} ms and {1e3 * tot['ac'] / tot['m']:.1f} ms for one run)")
    q = np.array([est[h] for h in hours])
    for name, c in (("Pr(failure)", 2), ("Pr(failure in B)", 3)):
        d = q[:, c].sum()
        s = np.sqrt((q[:, 1] ** 2).sum() + sum(est[h][c] / stored[h]["n"] for h in hours)) / d
        say(f"sum over the hours of the estimates of Pr(failure in B), relative to the direct estimate of {name}, {q[:, 0].sum() / d:.3f} (standard error {s:.3f})")
    if not H:
        say("no hour accepted, so part 4 is left out")
        return
    say("-" * 100)
    say("4. Comparison with direct sampling over the accepted hours")
    X, late = {}, 0
    for h, ss in zip(hours, np.random.SeedSequence(seeds["synthetic"]).spawn(len(hours))):
        x, k = direct_sequences(est[h][2], np.random.default_rng(ss))
        X[h] = x.mean(); late += k
    old = {h: chain[h]["ver"][-1]["n"] for h in hours}
    say("    expected direct runs at the level of this script / direct runs made at the levels of verified_actions.py / AC runs of part 3, by hour " +
        ", ".join(f"{h} h {X[h]:.3g} / {old[h]} / {S[h]['m']}" for h in hours))
    say(f"    synthetic sequences without an acceptance after {N_DIRECT_MAX} runs, counted with this number, {late} of {N_SEQ * len(X)}")
    m = np.array([S[h]["m"] for h in H], float)
    pick = np.random.default_rng(seeds["boot"]).integers(0, len(H), (N_BOOT, len(H)))
    for name, D in (("(ii) expected direct runs at the same level", X), ("(i) direct runs made by the accepted verifications", old)):
        d = np.array([D[h] for h in H], float)
        for extra, text in ((0, "without the training runs"), (TRAIN, f"with the {TRAIN} training AC runs counted once")):
            b = d[pick].sum(1) / (m[pick].sum(1) + extra)
            say(f"  {name}, {d.sum():.4e}, divided by the AC runs {text}, {m.sum() + extra:.4e}, ratio {d.sum() / (m.sum() + extra):.1f} (hours resampled [{np.percentile(b, 2.5):.1f}, "
                f"{np.percentile(b, 97.5):.1f}])")
        say(f"    by hour without the training runs {min(d / m):.1f} to {max(d / m):.1f}")
    T = gd.load(os.path.join(HERE, "build", "day_ac_routing", "test", "time.pkl"))
    ms = {h: T[h][1] / T[h][0] for h in T}
    sec = sum(S[h]["fast"] + S[h]["ac"] for h in H)
    for name, t in (("with the schedule without action, timed for random_accurate_runs.py", {h: ms.get(h, np.mean(list(ms.values()))) for h in H}),
                    ("with the actions, timed in the stage truth", {h: stored[h]["sec"] / stored[h]["n"] for h in H})):
        d = sum(X[h] * t[h] for h in H)
        say(f"  processor time, expected direct runs {d / 3600:.2f} core-hours ({1e3 * np.mean(list(t.values())):.2f} ms for one run {name}), this test {sec / 3600:.2f} core-hours, ratio {d / sec:.2f}")
    if table:
        rows = []
        for h in hours:
            D, (a, k) = stored[h], missed[h]
            lo, hi, _ = M.limits(a, k)
            rows.append([h, *A.SETTINGS[acc[h]], est[h][2], *A.interval(A.count(D, ELL), D["n"]), e[h], int(S[h]["ok"]), S[h]["n"], S[h]["m"], est[h][0], a, k, a / k, lo, hi, X[h], old[h]])
        gd.write_table(folders.table("ac_model_studies", "day_ac_routing_verify.dat"), ["h", "reserve", "post_limit", "risk", "risk_lo", "risk_hi", "level", "accepted", "inputs", "ac_runs",
                       "risk_region", "missed", "direct_failures", "missed_share", "missed_lo", "missed_hi", "direct_runs_expected", "direct_runs_made"], rows)


def repeat_task(a):
    """Synthetic repetitions at one hour whose failures are c copies of the direct failures (sampling probabilities r, 0 below the level) among n
    runs. Returns the inputs of the test of this script (inf without acceptance) and the mean number of runs of the direct test."""
    h, j, r, c, n, n_seq, ss = a
    rng, y = np.random.default_rng(ss), (r > 0) & (c > 0)
    f = routed_sequences(1 / r[y], c[y] * r[y] / n, n_seq, rng)[:, 1]
    return h, j, f, direct_sequences(c.sum() / n, rng, n_seq)[0].mean()


def repetitions(procs, say):
    """Expected AC runs of the test over repetitions, from the scores of the failures of the stage truth, against the expected direct runs."""
    build = os.path.join(HERE, "build", "day_ac_routing_verify")
    lev, (p, _), data = (gd.load(os.path.join(build, k + ".pkl")) for k in ("levels", "missed", "test"))
    n = {h: sum(b["n"] for b in data[h]) for h in data}
    m = np.array([sum(len(b["r"]) for b in data[h]) for h in data], float)
    per = m / np.array(list(n.values()))                              # AC runs for one input, from part 3
    rng, jobs = np.random.default_rng([SEEDS["boot"], 1]), []
    for h, sq in zip(p, np.random.SeedSequence([SEEDS["synthetic"], 1]).spawn(len(p))):
        r = rule(p[h], (C_RATE, lev[h][0]), R_LOW)
        for j, ss in enumerate(sq.spawn(1 + N_RESAMPLE)):             # j = 0: the failures themselves; others: Poisson numbers of copies
            jobs.append((h, j, r, rng.poisson(1.0, r.size) if j else np.ones(r.size, int), A.N_TRUTH, N_SEQ if j == 0 else N_SEQ // 10, ss))
    I, D, F = np.zeros((24, 1 + N_RESAMPLE)), np.zeros((24, 1 + N_RESAMPLE)), np.zeros((24, N_SEQ))
    with get_context("spawn").Pool(procs) as pool:
        for h, j, f, d in pool.imap_unordered(repeat_task, jobs, chunksize=4):
            I[h, j], D[h, j] = np.where(np.isfinite(f), f, N_STOP).mean(), d
            if j == 0:
                F[h] = f
    z = []
    for h in data:
        x = np.concatenate([weights(b) for b in data[h]])
        z.append((x.sum() / n[h] - len(p[h]) / A.N_TRUTH) / np.sqrt((x * x).sum() / n[h] ** 2 + len(p[h]) / A.N_TRUTH ** 2))
    say(f"estimates of part 3 against the direct estimates by hour, chi-square {np.sum(np.square(z)):.1f} with 24 degrees of freedom, p = {stats.chi2.sf(np.sum(np.square(z)), 24):.2f}; "
        f"largest deviation {max(z, key=abs):+.1f} standard errors at {int(np.argmax(np.abs(z)))} h")
    Q = I * per[:, None]
    ok = np.isfinite(F)
    say(f"expected over repetitions, {N_SEQ} synthetic tests an hour; by hour, AC runs made / expected AC runs / expected direct runs / share of the tests that accept within {N_STOP} inputs")
    say("    " + ", ".join(f"{h} h {m[h]:.0f} / {Q[h, 0]:.0f} / {D[h, 0]:.3g} / {ok[h].mean():.3f}" for h in range(24)))
    day = (np.where(ok, F, N_STOP) * per[:, None]).sum(0)
    say(f"AC runs of a day, made {m.sum():.0f}, expected {Q[:, 0].sum():.0f} (5% to 95% of the repetitions {np.quantile(day, 0.05):.0f} to {np.quantile(day, 0.95):.0f}), fewer than made in "
        f"{100 * (day < m.sum()).mean():.0f}% of the repetitions; all 24 hours accepted in {100 * ok.all(0).mean():.0f}% of them; tests without acceptance count with {N_STOP} inputs")
    for name, use in (("24 hours", np.ones(24, bool)), ("without 14 h", np.arange(24) != 14)):
        for extra, text in ((0, "without the training runs"), (TRAIN, "with the training runs counted once")):
            q = D[use].sum(0) / (Q[use].sum(0) + extra)
            say(f"  ratio of the expected numbers of AC runs, direct {D[use, 0].sum():.4e} and here {Q[use, 0].sum() + extra:.4e}, {name}, {text}, {q[0]:.1f} (failures resampled "
                f"[{np.percentile(q[1:], 2.5):.1f}, {np.percentile(q[1:], 97.5):.1f}])")
    fast, ac, level = sum(b["sec"] for a in data.values() for b in a), sum(b["sec_ac"] for a in data.values() for b in a), sum(v[3] for v in lev.values())
    chain, truth = (gd.load(os.path.join(HERE, "build", "day_ac", k + ".pkl")) for k in ("chain", "truth"))
    t = np.array([truth[h, chain[h]["ver"][-1]["i"]]["sec"] / A.N_TRUTH for h in range(24)])
    one = np.array([sum(b["sec"] + b["sec_ac"] for b in data[h]) / n[h] for h in range(24)])
    say(f"processor time with the {N_LEVEL * 24} fast runs for the levels, made {(fast + ac + level) / 3600:.2f} core-hours ({100 * (fast + level) / (fast + ac + level):.0f}% of it for the fast model); "
        f"expected {((I[:, 0] * one).sum() + level) / 3600:.2f}, against {(D[:, 0] * t).sum() / 3600:.2f} for the expected direct runs at the times of the stage truth, ratio of the expected times "
        f"{(D[:, 0] * t).sum() / ((I[:, 0] * one).sum() + level):.1f}")


def day4(procs, model, say):
    """Share of missed failures of the top 2% on day 4 without action."""
    src = lambda k: os.path.join(HERE, "build", "day_ac_routing_day4", k + ".pkl")
    sched, direct = gd.load(src("schedules")), gd.load(src("direct"))
    P = gd.load(src("ac") if os.path.exists(src("ac")) else src("pool"))
    use, left = R.thresholds({h: direct[h, 0] for h in range(24)})
    lev = {h: level_of(P[h]["hist"], P[h]["n"]) for h in use}
    say(f"day 4 without action; thresholds {sorted(set(use.values()))} MWh, hours left out (hour, threshold, failures) {left or 'none'}; levels {min(v[0] for v in lev.values()):.2e} to "
        f"{max(v[0] for v in lev.values()):.2e}, share of inputs above them {100 * min(v[1] for v in lev.values()):.2f}% to {100 * max(v[1] for v in lev.values()):.2f}%")
    with get_context("spawn").Pool(procs, start, (4, {k: v for k, v in sched.items() if k[1] == 0})) as pool:
        p, n = failure_scores(pool, 4, {h: direct[h, 0] for h in range(24)}, use, D4.SEEDS["direct"], D4.N_DIRECT, model)
    say(f"{n} direct runs repeated, all failures equal the stored ones")
    show_missed("day 4 without action", p, {h: lev[h][0] for h in use}, say)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--stage", default="all", choices=["all", "repeat", "day4", "level", "quick"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    stage = "quick" if args.quick else args.stage
    quick, t0, ctx, say = stage == "quick", time.time(), get_context("spawn"), lambda t: print(t, flush=True)
    say("=" * 100)
    say(f"Verification from the inputs with a high score, stage {stage}" + (" (QUICK TEST, two hours without action, limit 1e-3, other seeds)" if quick else "")
        + time.strftime(", started %Y-%m-%d %H:%M"))
    model = R.load_model(R.MODEL)
    if stage in ("level", "day4", "repeat"):
        {"level": lambda: level_test(args.procs, say), "day4": lambda: day4(args.procs, model, say), "repeat": lambda: repetitions(args.procs, say)}[stage]()
        say(f"elapsed {time.time() - t0:.0f} s")
        return
    if quick:
        globals().update(QUICK)
    seeds = {k: v + 1000 * quick for k, v in SEEDS.items()}
    build = os.path.join(HERE, "build", "day_ac_routing_verify" + ("_quick" if quick else ""))
    os.makedirs(build, exist_ok=True)
    path = lambda k: os.path.join(build, k + ".pkl")
    sch, chain = (gd.load(os.path.join(HERE, "build", "day_ac", k + ".pkl")) for k in ("schedules", "chain"))
    before = no_action()
    if quick:
        hours, acc, stored, seed, n_direct = QUICK_HOURS, dict.fromkeys(QUICK_HOURS, 0), {h: before[h] for h in QUICK_HOURS}, A.SEEDS["base"], A.N_BASE
    else:
        truth, hours = gd.load(os.path.join(HERE, "build", "day_ac", "truth.pkl")), tuple(range(24))
        assert all(chain[h]["ver"][-1]["state"] == "accepted" for h in hours)
        acc = {h: chain[h]["ver"][-1]["i"] for h in hours}
        stored, seed, n_direct = {h: truth[h, acc[h]] for h in hours}, A.SEEDS["truth"], A.N_TRUTH
    with ctx.Pool(args.procs, start, (DAY, {(h, 0): sch[h, acc[h]] for h in hours})) as pool:
        if not os.path.exists(path("levels")):
            P = R.pool_stage(pool, {(DAY, h): (N_LEVEL, ELL, model, (C_RATE, 2.0), R_LOW) for h in hours}, seeds["level"])     # level 2, no AC run
            gd.store(path("levels"), {h: (*level_of(P[DAY, h]["hist"], N_LEVEL), P[DAY, h]["hist"], P[DAY, h]["sec"]) for h in hours})
        lev = gd.load(path("levels"))
        e = {h: lev[h][0] for h in hours}
        say(f"1. Levels that {100 * TOP:.0f}% of the inputs exceed, from {N_LEVEL} fast runs at each hour ({sum(v[3] for v in lev.values()) / 3600:.2f} core-hours), {time.time() - t0:.0f} s")
        say("    by hour, level and share of inputs above it " + ", ".join(f"{h} h {v[0]:.2e} {100 * v[1]:.2f}%" for h, v in lev.items()))
        say("-" * 100)
        say(f"2. Direct failures (loss above {ELL:.0f} MWh) below the level")
        if not os.path.exists(path("missed")):
            gd.store(path("missed"), failure_scores(pool, DAY, stored, dict.fromkeys(hours, ELL), seed, n_direct, model))
        p, n = gd.load(path("missed"))
        say(f"{n} direct runs repeated, all failures equal the stored ones, {time.time() - t0:.0f} s")
        missed = show_missed("with the verified actions" if not quick else "quick test", p, e, say)
        data = run_test(pool, hours, e, model, seeds["test"], path("test"), say)
    use, left = R.thresholds(before)
    use = {h: l for h, l in use.items() if h in hours}
    P = gd.load(os.path.join(HERE, "build", "day_ac_routing", "test", "ac.pkl"))
    e0 = {h: level_of(P[h]["hist"], P[h]["n"]) for h in use}
    if not os.path.exists(path("missed_base")):
        with ctx.Pool(args.procs, start, (DAY, {(h, 0): sch[h, 0] for h in range(24)})) as pool:
            gd.store(path("missed_base"), failure_scores(pool, DAY, before, use, A.SEEDS["base"], A.N_BASE, model))
    p, n = gd.load(path("missed_base"))
    say(f"without action, thresholds of random_accurate_runs.py, {n} direct runs repeated, all failures equal the stored ones; hours left out (hour, threshold, failures) {left}; share of "
        f"inputs above the levels {100 * min(v[1] for v in e0.values()):.2f}% to {100 * max(v[1] for v in e0.values()):.2f}%")
    show_missed("day 3 without action", p, {h: e0[h][0] for h in use}, say)
    report(hours, acc, stored, chain, data, e, missed, seeds, not quick, say)
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
