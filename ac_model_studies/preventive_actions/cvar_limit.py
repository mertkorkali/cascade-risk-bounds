#!/usr/bin/env python3
"""A limit on the conditional value-at-risk (CVaR), verified for the actions of the test day in the AC cascade model (IEEE 118-bus system,
day 3).

Run:   python3 -I ac_model_studies/preventive_actions/cvar_limit.py [--procs 11] [--stage all|design|test|tables] [--quick]
It needs dl/case118.m and the stored stages schedules, chain, truth, base, and sens of verified_actions.py (build/day_ac/). It prints every
number and writes tables/ac_model_studies/day_ac_cvar.dat. numpy and scipy only. The new runs are stored in build/day_ac_cvar/ after every block, so
a run that was stopped continues from there. The stage all makes the new runs and prints the results. The stage design makes no run of
a cascade model and is not part of all. --quick runs three hours of day 2 with one setting, a tail fraction of 1e-3, smaller sizes,
and other seeds in build/day_ac_cvar_quick/ and writes no table.

Question. verified_actions.py chose a tighter least-cost schedule at each of the 24 hours of day 3 and verified that its risk
Pr(ENS > 500 MWh) is below 1e-4, with ENS the energy not served. Such a limit does not say how large the losses above 500 MWh are. Here the
same 24 actions are tested against a limit on the CVaR, the mean of the worst fraction BETA of the ENS outcomes,
  CVaR = min over t of t + E[(ENS - t)+] / BETA, with BETA = 1e-4.
The statement to verify is that CVaR <= LIMIT = 1,000 MWh at every hour, for all accepted hours jointly with confidence of at least 97.5%
(DELTA = 0.025). The actions, the schedules, and the model are those of the stored stages, and nothing is chosen again. ENS is the larger
loss of the two collapse rules, as in verified_actions.py.

What had been seen. Set on December 12, 2026, before any new run of this script on day 3. The results of verified_actions.py for day 3 had been
read, including the estimates of the CVaR from its stored runs, about 420 to 820 MWh with the actions (stage truth, 2,000,000 runs an hour)
and about 825 to 4,260 MWh without (stage base, 1,000,000 runs an hour), and from the stage sens with lower trip thresholds. The limit of
1,000 MWh and every t below were set after these estimates were read. The limit is therefore no independent choice, and an acceptance says,
with the stated confidence, that this limit holds in the model under both collapse rules, and not that another limit would have been met. The
earlier runs serve for the design only, and the test uses new runs alone.
For the larger loss, the stored runs without action give an estimate above the limit at 20 hours, but for the local rule alone at one hour
(17 h). The contrast between the days with and without action therefore rests mainly on the uniform rule. The limit was set after these
estimates had been read, so the number of hours above it without action is a description and no independent test.

Constants of each hour, set from the earlier runs.
  t    the 200th largest loss of the 2,000,000 stored runs of the action, rounded to 1 MWh and at least 100 MWh. It minimizes the
       estimated CVaR expression. For any fixed t the expression is at least the CVaR, so E[(ENS - t)+] <= BETA (LIMIT - t) implies
       CVaR <= LIMIT.
  M    the cap on ENS, CAP = 1.15 times the forecast load of the hour (4,878 MWh at the peak).
  r    an upper bound on E[(ENS - M)+], the part of the mean above the cap. ENS cannot exceed the load D of the run, since every rule of
       ac_cascade_model.py sheds a share of the remaining load, for one hour. D is the sum of w_z L m_z over six zones, with L the forecast load, w_z the
       share of zone z, and m_z = exp(s Z_z - s^2/2), where s = 0.03 and Z_z is standard normal. Since (x - M)+ is convex and the shares add to 1,
       (D - M)+ is at most the sum of w_z (L m_z - M)+. All m_z have the same distribution, so
         E[(ENS - M)+] <= E[(L m - M)+] = L F(d) - M F(d - s) = r, with d = (log(L/M) + s^2/2) / s
       and F the standard normal distribution function. The bound holds for any dependence between the zones. It is at most 4.3e-5 MWh, less
       than 0.1% of BETA (LIMIT - t).
  A run without a finite loss (none has occurred) counts as a loss at the cap. Its ENS is taken as its load, so the bound holds for it too.

Test of one hour. In every new run, X = (min(ENS, M) - t)+ / (M - t) lies in [0, 1]. With m0 = (BETA (LIMIT - t) - r) / (M - t), a stake that
starts at 1 is multiplied by 1 + b (m0 - X).
  Validity. Suppose that the CVaR exceeds LIMIT. Then t + E[(ENS - t)+] / BETA > LIMIT, so E[(min(ENS, M) - t)+] = E[(ENS - t)+] - E[(ENS - M)+]
  > BETA (LIMIT - t) - r, that is, E[X] > m0. The share b is set before each block from earlier runs only and lies between 0 and B_MAX = 0.8. Each
  factor is then positive, and given the past its mean is 1 + b (m0 - E[X]) <= 1. The stake is a nonnegative supermartingale that starts at 1. By
  Ville's inequality, the probability that it ever reaches 24/DELTA = 960 is at most DELTA/24, whatever the stopping rule. The sum over the 24
  hours is at most DELTA. This argument uses no normal approximation, no declared variance, and no assumption on the earlier runs, which only
  set t and b and so affect the power of the test but not its level.
  Share. b = HALF g / (v + g^2), at most B_MAX and at least 0, with g = m0 minus the mean of X and v its variance over the 2,000,000 earlier runs, the
  new runs of the earlier blocks, and one added run with X = 1. Without HALF = 0.5 this is the usual approximation of the share with the
  fastest growth of the stake. The factor 0.5, the added run, and B_MAX limit the damage of a rare blackout that the earlier runs do not show. At
  b = 0.8, one loss of the whole capped load divides the stake by 5.
  Runs. Blocks of 100,000 direct runs from the model's own distribution. The stake is compared with 960 after every block, and the action is
  accepted at the first block at which it is reached. The attempt ends without a decision after N_STOP = 20,000,000 runs. An hour
  that is accepted earlier continues to N_MIN = 1,000,000 runs, for the estimates only.
Before the new runs, the first 5,000 of the earlier runs of every action are repeated with their old seed. The script stops if a loss above
100 MWh differs from the stored ones, which would show that the model or a schedule had changed. These runs are not used again.

Estimates after the test, all with 95% intervals.
  With the actions, from the new runs only: CVaR and Pr(ENS > 500 MWh) at every hour. The CVaR estimate is the mean of the BETA n largest of n losses. Its
  interval is the percentile interval of 2,000 bootstrap resamples (Poisson(1) copies of every run), and that of the probability is exact
  (Clopper-Pearson). At hours with more than N_MIN runs the number of runs depends on the losses, so the estimates are slightly low (see the
  design results). The verified statement is the one of the test, not that of these intervals.
  Without action, from the stage base: the number of hours whose estimated CVaR, whole interval, or neither lies above the limit, for the larger
  loss, for each collapse rule alone, and for both.
  With the actions and trip thresholds 10% lower, from the stage sens (400,000 runs an hour): the same counts. These are estimates from few
  losses, the 40 largest of each hour, and no verified statement.
  Only losses above 100 MWh were stored. Where fewer than BETA n runs lose more, the estimate counts 100 MWh for the others and is an
  upper value. This can occur for the local rule alone.
  The bootstrap intervals hold for each hour separately and not jointly. They cover slightly less than 95%, and they miss more often because
  the upper end is too low, so counts of intervals below the limit are slightly optimistic (see the design results).

Design results (stage design, seed 20261283; synthetic tests that draw from the earlier runs, so these numbers are not results).
  False acceptance. For three populations whose CVaR expression at t equals the limit exactly (the earlier losses made more frequent, the earlier
  losses with additional losses of the whole capped load, and only such losses), with b still set from the earlier runs, which are then
  misleading, 20,000 tests an hour reached the stake 960 in 5.0e-4 to 6.8e-4 of the cases over all hours. The largest share at one hour was
  1.15e-3 [7.3e-4, 1.7e-3], in agreement with the level DELTA/24 = 1.04e-3. At the stake 40, whose level is 0.025, the shares were 0.014 to 0.018, and at
  most 0.020 at one hour.
  A first version of this simulation gave shares of up to 4.4e-3 at one hour. The cause was an error in the simulation, not in the test. It
  drew one number of losses for all replications of a block, so they were not independent. The numbers above are those after the correction.
  Power. If the model behaves as in the earlier runs, every hour was accepted in all 2,000 tests, with 3.6e7 runs over the day. If the earlier runs are
  resampled, which includes their own sampling error, all 24 hours were accepted in 90% of the cases, with 3.9e7 runs (3.1e7 to 5.3e7). The
  attempts without a decision occur mainly at 20 h (accepted in 93%) and at 12 h (97%). With N_STOP = 12,000,000, the first setting, all 24
  hours were accepted in 81% of the cases, so N_STOP was raised. Values of HALF between 0.35 and 1 and of B_MAX between 0.6 and 0.95 were
  compared at five hours, and the preset pair was among the best.
  Intervals. With the stopping rule above, the 95% intervals covered the CVaR in 93% (lowest hour 89%) and the probability in 96% (94%) of 400
  tests an hour, and the estimates were on average 0.8% and 0.7% low (at one hour by at most 2.6%). For the numbers of runs of the stages base
  and sens, with their stored losses as the population, the intervals covered the CVaR in 94% (lowest hour 92%) and 93% (88%) of 400 samples
  an hour. The value lay above the interval in 4.1% and 6.0% of the samples, and below it in 1.9% and 1.2%.
  A small test of every stage on day 2 (--quick) came last.

Limits. The statement holds for this model, its two collapse rules, its trip thresholds, and its input distribution, in which half of the runs
start with an outage. It is no statement on real blackouts. The AC model is a prototype that has not been compared with real cascades. The day
is run once, and the confidence level rests on the argument above.
Seeds: 20261281 (new runs; block j of hour h draws from child (h, j)), 20261282 (bootstrap), 20261283 (design), 20261284 to 20261286 (earlier runs
of --quick, whose other seeds are 1,000 higher).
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
from dc_cascade_model import SIG_LOAD

BETA, LIMIT, DELTA, DAY = 1e-4, 1000.0, 0.025, 3
CAP, T_MIN = 1.15, A.TAIL_MIN                                        # cap on ENS in multiples of the forecast load; smallest t (MWh)
BLOCK, N_MIN, N_STOP, B_MAX, HALF = 100000, 1000000, 20000000, 0.8, 0.5
N_BOOT = 2000
SEED_TEST, SEED_BOOT, SEED_DESIGN, SEED_QUICK = 20261281, 20261282, 20261283, 20261284
R_NULL, R_POWER, R_COVER, B_COVER = 20000, 2000, 400, 500            # replications of the design stage
QUICK = dict(BETA=1e-3, BLOCK=20000, N_MIN=40000, N_STOP=200000)     # sizes of --quick
QUICK_HOURS, QUICK_KEY, QUICK_N = (4, 12, 19), A.SETTINGS.index((0.20, 0.70)), (100000, 60000, 20000)
RULES = (("larger loss", "max"), ("uniform rule alone", "u"), ("local rule alone", "l"))


# ------------------------------------------------------------------ quantities of the test
def loss(r, rule="max"):
    """ENS of the stored runs; a run without a finite loss has the value inf until a cap acts on it."""
    return np.maximum(r["u"], r["l"]) if rule == "max" else r[rule]


def tail_mean(load, M):
    """Upper bound on E[(load - M)+] for a load that is a sum of zonal lognormal terms with any dependence, see the docstring."""
    d = (np.log(load / M) + 0.5 * SIG_LOAD ** 2) / SIG_LOAD
    return load * stats.norm.cdf(d) - M * stats.norm.cdf(d - SIG_LOAD)


def threshold(x, n):
    """The ceil(BETA n)-th largest loss, rounded to 1 MWh and at least T_MIN, which minimizes the estimated CVaR expression."""
    m = int(np.ceil(BETA * n - 1e-9))
    return max(T_MIN, float(np.round(np.sort(x)[::-1][m - 1]))) if x.size >= m else T_MIN


class Plan:
    """Preset constants of the test of one hour, from the forecast load and the earlier runs (losses x above T_MIN among n runs)."""

    def __init__(self, load, x, n):
        self.load, self.M = load, CAP * load
        self.t = threshold(x, n)
        self.r = tail_mean(load, self.M)
        self.m0 = (BETA * (LIMIT - self.t) - self.r) / (self.M - self.t)
        assert 0.0 < self.m0 < 1.0
        z = self.scaled(x)
        self.s0 = np.array([n + 1.0, z.sum() + 1.0, (z ** 2).sum() + 1.0])     # earlier runs and one added run with X = 1

    def scaled(self, x):
        """X = (min(ENS, M) - t)+ / (M - t)."""
        return np.clip((np.minimum(x, self.M) - self.t) / (self.M - self.t), 0.0, 1.0)


def stake_share(s, m0):
    """The share b from the number of earlier runs, the sum of their X, and the sum of their squares (last axis of s)."""
    m = s[..., 1] / s[..., 0]
    gap = m0 - m
    return np.clip(HALF * gap / (s[..., 2] / s[..., 0] - m * m + gap ** 2), 0.0, B_MAX)


def cvar(x, n, w=None):
    """CVaR of n runs with losses x above T_MIN: mean of the BETA n largest losses, with T_MIN in place of every smaller loss. It is
    the minimum over t >= T_MIN of the CVaR expression. Rows of w hold the numbers of copies of each loss (bootstrap)."""
    o, m = np.argsort(-x)[:int(2 * BETA * n) + 60], BETA * n
    v = x[o]
    W = np.ones((1, v.size)) if w is None else w(v.size)
    top = np.diff(np.minimum(np.cumsum(W, 1), m), axis=1, prepend=0.0)          # share of each loss in the BETA n largest
    c = T_MIN + top @ (v - T_MIN) / m
    return float(c[0]) if w is None else c


def cvar_interval(x, n, rng, size=None):
    """Estimate and 95% percentile interval; Poisson(1) copies of every run stand for resampling with replacement."""
    c = cvar(x, n, lambda k: rng.poisson(1.0, (size or N_BOOT, k)).astype(float))
    return cvar(x, n), float(np.percentile(c, 2.5)), float(np.percentile(c, 97.5))


# ------------------------------------------------------------------ the test on new runs
def replay(plan, blocks):
    """Logarithm of the stake after every block; b of a block uses the earlier blocks only."""
    s, K, path, bets = plan.s0.copy(), 0.0, [], []
    for r in blocks:
        z = plan.scaled(loss(r))
        b = float(stake_share(s, plan.m0))
        K += (r["n"] - z.size) * np.log1p(b * plan.m0) + np.log1p(b * (plan.m0 - z)).sum()
        s += (r["n"], z.sum(), (z ** 2).sum())
        path.append(K); bets.append(b)
    return np.array(path), np.array(bets)


def decision(plan, blocks):
    """(accepted, runs to the decision, whether the hour is finished)."""
    n = np.cumsum([r["n"] for r in blocks])
    hit = np.flatnonzero(replay(plan, blocks)[0] >= np.log(24 / DELTA)) if len(blocks) else np.zeros(0, int)
    if hit.size:
        return True, int(n[hit[0]]), n[-1] >= N_MIN
    return False, int(n[-1]) if len(blocks) else 0, bool(len(blocks)) and n[-1] >= N_STOP


def merge(parts):
    """One record from the records of several tasks or blocks, in their order."""
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("u", "l", "c", "fam")}
    return dict(out, n=sum(p["n"] for p in parts), acted=sum(p["acted"] for p in parts), sec=sum(p["sec"] for p in parts))


def run_test(pool, cases, plans, seed, build, say):
    """New runs of every case (hour, schedule) in blocks until its decision; blocks are stored as they are completed."""
    path = {h: os.path.join(build, f"test_{h:02d}.pkl") for h, _ in cases}
    data = {h: gd.load(path[h]) if os.path.exists(path[h]) else [] for h, _ in cases}
    t0, wait, shown = time.time(), {}, time.time()

    def submit(h, key):
        """Starts the next block of the hour unless the hour is finished. Block j of hour h has its own child of the seed."""
        ok, n, done = decision(plans[h], data[h])
        if done:
            say(f"  hour {h}: {'accepted after' if ok else 'no decision in'} {n} runs; {sum(r['n'] for r in data[h])} runs made; {time.time() - t0:.0f} s")
            return
        sq = np.random.SeedSequence(seed, spawn_key=(h, len(data[h]))).spawn(BLOCK // A.TASK)
        wait[h] = (key, [pool.apply_async(A.run_task, ((h, key, s, A.TASK, 1.0),)) for s in sq])

    for h, key in cases:
        submit(h, key)
    while wait:
        for h in list(wait):
            key, jobs = wait[h]
            if all(j.ready() for j in jobs):
                data[h].append(merge([j.get() for j in jobs]))
                gd.store(path[h], data[h])
                del wait[h]
                submit(h, key)
        if wait and time.time() - shown > 600:                        # progress only, without stakes or losses
            shown = time.time()
            say(f"    progress: {sum(r['n'] for v in data.values() for r in v):.3e} runs made, {len(wait)} hours open, {shown - t0:.0f} s")
        time.sleep(0.02)
    return data


def repeat_earlier(pool, cases, earlier, n, seed, say):
    """Repeats the first task of the earlier runs of every case with its old seed; every loss must be among the stored ones."""
    tasks = [(h, key, s.spawn(n // A.TASK)[0], A.TASK, 1.0) for (h, key), s in zip(cases, np.random.SeedSequence(seed).spawn(len(cases)))]
    k = 0
    for r in pool.imap_unordered(A.run_task, tasks):
        e = earlier[r["h"], r["key"]]
        old = set(zip(e["u"].tolist(), e["l"].tolist(), e["fam"].tolist()))
        assert all(v in old for v in zip(r["u"].tolist(), r["l"].tolist(), r["fam"].tolist())), f"hour {r['h']}: earlier runs not reproduced"
        k += r["u"].size
    say(f"model and schedules reproduce the earlier runs: {len(tasks)} tasks of {A.TASK} runs repeated, {k} losses above {T_MIN:.0f} MWh identical")


# ------------------------------------------------------------------ design stage: synthetic data only, no run of a cascade model
def paths(plan, z, q, R, rng, pops=None):
    """R synthetic tests. A run has X > 0 with probability q, and X is then one of the values z with equal probability (or, with pops,
    one of the values of the population of its replication: index matrix and sizes). Returns the runs to the stakes 1/DELTA and 24/DELTA
    (inf if not reached)."""
    s, K = np.tile(plan.s0, (R, 1)), np.zeros(R)
    first, act = np.full((R, 2), np.inf), np.arange(R)
    for j in range(N_STOP // BLOCK):
        k = rng.binomial(BLOCK, q if pops is None else pops[1][act] * q / z.size, act.size)     # one count for each test
        at = np.repeat(np.arange(act.size), k)
        if pops is None:
            v = z[rng.integers(0, z.size, at.size)]
        else:
            v = z[pops[0][act[at], (rng.random(at.size) * pops[1][act[at]]).astype(int)]]
        b = stake_share(s[act], plan.m0)
        K[act] += (BLOCK - k) * np.log1p(b * plan.m0) + np.bincount(at, np.log1p(b[at] * (plan.m0 - v)), act.size)
        s[act] += np.stack([np.full(act.size, float(BLOCK)), np.bincount(at, v, act.size), np.bincount(at, v * v, act.size)], 1)
        for c, a in enumerate((1 / DELTA, 24 / DELTA)):
            new = act[(K[act] >= np.log(a)) & np.isinf(first[act, c])]
            first[new, c] = (j + 1) * BLOCK
        act = act[np.isinf(first[act, 1])]
        if not act.size:
            break
    return first


def design_task(a):
    """Synthetic tests for one hour from the earlier runs (losses x among n runs)."""
    h, load, x, n, others, ss = a
    rng, plan, out = np.random.default_rng(ss), Plan(load, x, n), {}
    z = plan.scaled(x); z = z[z > 0]
    q, mean = z.size / n, z.sum() / n
    # populations whose CVaR expression at t equals the limit (mean of X equal to m0)
    out["null", "losses of the earlier runs, more frequent"] = paths(plan, z, q * plan.m0 / mean, R_NULL, rng)
    black = int(round((plan.m0 - mean) * n * 1000))                   # blackouts for each 1,000 n runs
    zz, qq = np.concatenate([np.repeat(z, 1000), np.ones(black)]), (1000 * z.size + black) / (1000 * n)
    assert abs(zz.mean() * qq / plan.m0 - 1) < 1e-2
    qq *= plan.m0 / (zz.mean() * qq)                                  # removes the rounding of the number of blackouts
    out["null", "earlier runs and additional blackouts"] = paths(plan, zz, qq, R_NULL, rng)
    out["null", "blackouts only"] = paths(plan, np.ones(1), plan.m0, R_NULL, rng)
    # power
    out["power", "earlier runs"] = paths(plan, z, q, R_POWER, rng)
    size = np.maximum(rng.poisson(z.size, R_POWER), 1)
    idx = rng.integers(0, z.size, (R_POWER, size.max()))
    out["power", "resampled earlier runs"] = paths(plan, z, q, R_POWER, rng, (idx, size))
    out["power", "earlier runs and one blackout in 2,000,000"] = paths(plan, np.append(z, 1.0), (z.size + n / 2e6) / n, R_POWER, rng)
    # 95% intervals of the estimates after the test, for runs that end with the rule of the test
    true, p500, hit = cvar(x, n), (x > A.ELL).mean() * x.size / n, np.zeros(4)
    for _ in range(R_COVER):
        blocks, done = [], False
        while not done:
            v = x[rng.integers(0, x.size, rng.binomial(BLOCK, x.size / n))]
            blocks.append(dict(n=BLOCK, u=v, l=v))
            done = len(blocks) * BLOCK >= N_MIN and decision(plan, blocks)[2]
        v, m = np.concatenate([b["u"] for b in blocks]), len(blocks) * BLOCK
        c, lo, hi = cvar_interval(v, m, rng, B_COVER)
        plo, phi = A.interval(int((v > A.ELL).sum()), m)
        hit += (lo <= true <= hi, plo <= p500 <= phi, c / true - 1, (v > A.ELL).mean() * v.size / m / p500 - 1)
    # 95% intervals for the numbers of runs of the stages base and sens, with their stored losses as the population
    side = np.zeros((2, 4))
    for c, (y, m) in enumerate(others):
        y = np.minimum(y, plan.M); ref = cvar(y, m)
        for _ in range(R_COVER):
            e, lo, hi = cvar_interval(y[rng.integers(0, y.size, rng.binomial(m, y.size / m))], m, rng, B_COVER)
            side[c] += (lo <= ref <= hi, ref > hi, ref < lo, e / ref - 1)
    return h, plan, out, hit / R_COVER, true, side / R_COVER


def design(pool, load, earlier, others, say):
    """Prints the design results. They use the earlier runs and synthetic data only."""
    say("DESIGN STAGE: synthetic tests; these numbers are not results")
    sq = np.random.SeedSequence(SEED_DESIGN).spawn(24)
    res = sorted(pool.map(design_task, [(h, load[h], loss(r), r["n"], others[h], sq[h]) for (h, _), r in sorted(earlier.items())], chunksize=1), key=lambda a: a[0])
    names = [k for k in res[0][2]]
    say(f"False acceptances at the limit, {R_NULL} tests an hour of at most {N_STOP} runs; share that reaches the stake 1/{DELTA} (level {DELTA}) and 24/{DELTA} (level "
        f"{DELTA / 24:.2e}): all hours together, largest hour [95% interval]")
    for k in names:
        if k[0] != "null":
            continue
        f = np.array([np.isfinite(o[k]).sum(0) for _, _, o, _, _, _ in res])
        for c, lev in enumerate((DELTA, DELTA / 24)):
            i = int(f[:, c].argmax())
            ci = [v for v in A.interval(int(f[i, c]), R_NULL)]
            say(f"  {k[1]}: level {lev:.2e}: {f[:, c].sum() / (len(res) * R_NULL):.2e}; hour {res[i][0]} {f[i, c] / R_NULL:.2e} [{ci[0]:.1e}, {ci[1]:.1e}]")
    say("hour, t, cap M, r, m0, first b; for each population: share accepted, mean runs, 90th percentile of the runs (million)")
    tot = {k: np.zeros(R_POWER) for k in names if k[0] == "power"}
    allh = {k: np.ones(R_POWER, bool) for k in tot}
    for h, p, o, _, true, _ in res:
        s = f"  {h:2d}  {p.t:.0f}  {p.M:.0f}  {p.r:.1e}  {p.m0:.3e}  {stake_share(p.s0, p.m0):.2f}  (estimated CVaR of the earlier runs {true:.0f})"
        for k in tot:
            n = np.minimum(o[k][:, 1], N_STOP)
            tot[k] += np.maximum(n, N_MIN); allh[k] &= np.isfinite(o[k][:, 1])
            s += f"; {np.isfinite(o[k][:, 1]).mean():.3f} {n.mean() / 1e6:.2f} {np.percentile(n, 90) / 1e6:.1f}"
        say(s)
    for k in tot:
        say(f"  {k[1]}: all 24 hours accepted in {allh[k].mean():.3f}; runs over the day, mean {tot[k].mean():.3e}, 5th to 95th percentile "
            f"{np.percentile(tot[k], 5):.2e} to {np.percentile(tot[k], 95):.2e}")
    c = np.array([a[3] for a in res])
    say(f"95% intervals after the test, {R_COVER} tests an hour: coverage of the CVaR {c[:, 0].mean():.3f} (lowest hour {c[:, 0].min():.3f}), of Pr(ENS > 500 MWh) "
        f"{c[:, 1].mean():.3f} ({c[:, 1].min():.3f}); mean relative error of the estimates {c[:, 2].mean():+.3f} and {c[:, 3].mean():+.3f}, extremes "
        f"{c[:, 2].min():+.3f} to {c[:, 2].max():+.3f} and {c[:, 3].min():+.3f} to {c[:, 3].max():+.3f}")
    c = np.array([a[5] for a in res])
    for i, name in enumerate(("base", "sens")):
        v = c[:, i]
        say(f"95% intervals of the CVaR for the size of stage {name}, {R_COVER} samples an hour: coverage {v[:, 0].mean():.3f} (lowest hour {v[:, 0].min():.3f}), value above the interval "
            f"{v[:, 1].mean():.3f}, below it {v[:, 2].mean():.3f}; mean relative error of the estimate {v[:, 3].mean():+.3f}, extremes {v[:, 3].min():+.3f} to {v[:, 3].max():+.3f}")


# ------------------------------------------------------------------ results
def results(hours, acc, plans, data, earlier, before, sens, seed, quick, say):
    rng = {k: np.random.default_rng(s) for k, s in zip(("new", "base", "sens"), np.random.SeedSequence(seed).spawn(3))}
    say("=" * 100)
    say(f"Test of CVaR <= {LIMIT:.0f} MWh at BETA = {BETA:g} for the stored actions; losses are the larger of the two rules unless stated")
    new = {h: merge(data[h]) for h in hours}
    dec = {h: decision(plans[h], data[h]) for h in hours}
    say("hour, setting (reserve, post-outage limit), t, earlier estimate of the CVaR, decision; NEW RUNS: CVaR [95% interval], Pr(ENS > 500 MWh) [95% interval] "
        "(count of runs); CVaR without action [95% interval]")
    C, P, B, rows = {}, {}, {}, []
    for h in hours:
        r, p, b, s = new[h], plans[h], before[h], sens[h]
        for _, k in RULES:
            C[h, k] = cvar_interval(np.minimum(loss(r, k), p.M), r["n"], rng["new"])
            B[h, k] = cvar_interval(np.minimum(loss(b, k), p.M), b["n"], rng["base"])
        k5 = A.count(r, A.ELL)
        P[h] = (k5 / r["n"], *A.interval(k5, r["n"]))
        old = earlier[h]
        K, bets = replay(p, data[h])
        last = int(np.searchsorted(np.cumsum([r["n"] for r in data[h]]), dec[h][1]))         # block of the decision
        say(f"  {h:2d} h  {A.SETTINGS[acc[h]]}  {p.t:.0f}  {cvar(np.minimum(loss(old), p.M), old['n']):.0f}  {'accepted after' if dec[h][0] else 'NO DECISION in'} {dec[h][1]} runs "
            f"({f'stake {np.exp(K[last]):.0f} at the decision' if dec[h][0] else f'largest stake {np.exp(K.max()):.0f}'}, b {bets[:last + 1].min():.2f} to "
            f"{bets[:last + 1].max():.2f}); {C[h, 'max'][0]:.0f} [{C[h, 'max'][1]:.0f}, {C[h, 'max'][2]:.0f}]; "
            f"{P[h][0]:.2e} [{P[h][1]:.2e}, {P[h][2]:.2e}] ({k5} of {r['n']}); {B[h, 'max'][0]:.0f} [{B[h, 'max'][1]:.0f}, {B[h, 'max'][2]:.0f}]; largest loss {loss(r).max():.0f} MWh")
    ok = [h for h in hours if dec[h][0]]
    n = np.array([dec[h][1] for h in hours])
    say(f"accepted at {len(ok)} of {len(hours)} hours, jointly with confidence of at least {100 * (1 - DELTA):.1f}%" + ("" if len(ok) == len(hours) else
        f"; no decision at {[h for h in hours if not dec[h][0]]}"))
    say(f"runs to the decision: total {n.sum():.4e}, {n.min()} to {n.max()} by hour, median {np.median(n):.0f}; runs made {sum(r['n'] for r in new.values()):.4e} "
        f"(at least {N_MIN} an hour); {sum(r['sec'] for r in new.values()) / 3600:.2f} core-hours, {1e3 * sum(r['sec'] for r in new.values()) / sum(r['n'] for r in new.values()):.2f} ms a run")
    say(f"runs in which a collapse rule acted: {sum(r['acted'] for r in new.values())}; runs without a finite loss {sum(int(np.isinf(loss(r)).sum()) for r in new.values())}; "
        f"losses above the cap {sum(int((loss(new[h]) > plans[h].M).sum()) for h in hours)}; largest bound r, as a share of BETA (LIMIT - t): "
        f"{max(p.r / (BETA * (LIMIT - p.t)) for p in plans.values()):.1e}")
    say("-" * 100)

    def both(T):
        say(f"  with both rules: estimate above at {sum(min(T[h, 'u'][0], T[h, 'l'][0]) > LIMIT for h in hours)} hours, both intervals above at "
            f"{sum(min(T[h, 'u'][1], T[h, 'l'][1]) > LIMIT for h in hours)}, both intervals below at {sum(max(T[h, 'u'][2], T[h, 'l'][2]) < LIMIT for h in hours)}")

    for name, T in (("with the actions, new runs", C), ("without action, earlier runs of verified_actions.py", B)):
        for label, k in RULES:
            v = {h: T[h, k] for h in hours}
            top, low = max(v, key=lambda h: v[h][0]), min(v, key=lambda h: v[h][0])
            say(f"CVaR {name}, {label}: {v[low][0]:.0f} [{v[low][1]:.0f}, {v[low][2]:.0f}] at {low} h to {v[top][0]:.0f} [{v[top][1]:.0f}, {v[top][2]:.0f}] at {top} h; estimate above "
                f"{LIMIT:.0f} MWh at {sum(a[0] > LIMIT for a in v.values())} of {len(v)} hours, whole 95% interval above it at {sum(a[1] > LIMIT for a in v.values())}, "
                f"whole interval below it at {sum(a[2] < LIMIT for a in v.values())}; hours above (estimate) {[h for h in hours if v[h][0] > LIMIT]}")
        both(T)
    say("the bootstrap intervals hold for each hour separately, cover slightly less than 95%, and miss more often because the upper end is too low")
    say("a CVaR of a single rule is the minimum of the CVaR expression over t of at least 100 MWh, and so an upper value if fewer than a share BETA of the runs lose more")
    top = max(hours, key=lambda h: P[h][0])
    say(f"Pr(ENS > 500 MWh) with the actions, new runs: largest {P[top][0]:.2e} [{P[top][1]:.2e}, {P[top][2]:.2e}] at {top} h, smallest {min(p[0] for p in P.values()):.2e}; estimate above "
        f"{A.EPS:g} at {sum(p[0] > A.EPS for p in P.values())} hours, whole interval below it at {sum(p[2] < A.EPS for p in P.values())}")
    q = [B[h, "max"][0] / C[h, "max"][0] for h in hours]
    say(f"ratio of the CVaR without action to that with the action (estimates): {min(q):.2f} to {max(q):.2f}, median {np.median(q):.2f}; mean CVaR over the hours "
        f"{np.mean([B[h, 'max'][0] for h in hours]):.0f} and {np.mean([C[h, 'max'][0] for h in hours]):.0f} MWh")
    d = [(C[h, "max"][0] / cvar(np.minimum(loss(earlier[h]), plans[h].M), earlier[h]["n"]) - 1, h) for h in hours]
    say(f"new estimate against the earlier one: {100 * min(d)[0]:+.0f}% at {min(d)[1]} h to {100 * max(d)[0]:+.0f}% at {max(d)[1]} h, mean {100 * np.mean([a for a, _ in d]):+.1f}%")
    say("-" * 100)
    S = {(h, k): cvar_interval(np.minimum(loss(sens[h], k), plans[h].M), sens[h]["n"], rng["sens"]) for h in hours for _, k in RULES}
    for label, k in RULES:
        v = {h: S[h, k] for h in hours}
        top = max(v, key=lambda h: v[h][0])
        say(f"trip thresholds 10% lower, with the actions, {label} (estimates from {sens[hours[0]]['n']} earlier runs an hour, no verified statement): CVaR above {LIMIT:.0f} MWh at "
            f"{sum(a[0] > LIMIT for a in v.values())} of {len(v)} hours, whole 95% interval above it at {sum(a[1] > LIMIT for a in v.values())}, below it at "
            f"{sum(a[2] < LIMIT for a in v.values())}; largest {v[top][0]:.0f} [{v[top][1]:.0f}, {v[top][2]:.0f}] at {top} h; hours above {[h for h in hours if v[h][0] > LIMIT]}")
    both(S)
    say("  by hour, larger loss: " + " ".join(f"{S[h, 'max'][0]:.0f}" for h in hours))
    for h in hours:
        rows.append([h, *B[h, "max"], *C[h, "max"], plans[h].t, dec[h][1], int(dec[h][0]), new[h]["n"], *P[h], B[h, "u"][0], B[h, "l"][0], C[h, "u"][0], C[h, "l"][0], *S[h, "max"]])
    if not quick:
        gd.write_table(folders.table("ac_model_studies", "day_ac_cvar.dat"), ["h", "cvar_before", "before_lo", "before_hi", "cvar_after", "after_lo", "after_hi", "t", "runs_decision",
                       "accepted", "runs_made", "risk500_after", "risk500_lo", "risk500_hi", "before_uniform", "before_local", "after_uniform", "after_local", "lower_trip",
                       "lower_trip_lo", "lower_trip_hi"], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=11)
    ap.add_argument("--stage", default="all", choices=["all", "design", "test", "tables"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick and args.stage == "design":
        ap.error("the design stage has no quick version")
    quick, stage, day = args.quick, args.stage, 2 if args.quick else DAY
    T0, ctx = time.time(), get_context("spawn")
    say = lambda t: print(t, flush=True)
    build = os.path.join(HERE, "build", "day_ac_cvar" + ("_quick" if quick else ""))
    os.makedirs(build, exist_ok=True)
    load = gd.DayGrid(day).Pload.sum(1)
    say("=" * 100)
    say(f"CVaR of the actions in the AC model, day {day}{' (QUICK TEST, other day, seeds, and tail fraction)' if quick else ''}; stage {stage}")
    if quick:                                                         # three hours of day 2 with one setting and their own earlier runs
        globals().update(QUICK)
        hours, acc, seed_old = list(QUICK_HOURS), {h: QUICK_KEY for h in QUICK_HOURS}, SEED_QUICK
        path = os.path.join(build, "earlier.pkl")
        if not os.path.exists(path):
            keys = [(h, k) for h in hours for k in (0, QUICK_KEY)]
            with ctx.Pool(args.procs, initializer=A._init, initargs=(day, {})) as pool:
                sch = {(h, k): v for h, k, v in pool.imap_unordered(A.schedule_task, keys)}
            with ctx.Pool(args.procs, initializer=A._init, initargs=(day, sch)) as pool:
                gd.store(path, dict(schedules=sch, truth=A.direct(pool, keys[1::2], QUICK_N[0], seed_old), base=A.direct(pool, keys[::2], QUICK_N[1], seed_old + 1),
                                    sens=A.direct(pool, keys[1::2], QUICK_N[2], seed_old + 2, A.FACTOR_SENS)))
        stored = gd.load(path)
    else:
        stored = {k: gd.load(os.path.join(HERE, "build", "day_ac", f"{k}.pkl")) for k in ("schedules", "chain", "truth", "base", "sens")}
        hours, seed_old = list(range(24)), A.SEEDS["truth"]
        assert all(stored["chain"][h]["ver"][-1]["state"] == "accepted" for h in hours)
        acc = {h: stored["chain"][h]["ver"][-1]["i"] for h in hours}
    cases = [(h, acc[h]) for h in hours]
    earlier = {c: stored["truth"][c] for c in cases}
    if stage == "design":
        with ctx.Pool(args.procs) as pool:
            design(pool, load, earlier, {h: [(loss(stored[k][c]), stored[k][c]["n"]) for k, c in (("base", (h, 0)), ("sens", (h, i)))] for h, i in cases}, say)
        say(f"elapsed {time.time() - T0:.0f} s")
        return
    plans = {h: Plan(load[h], loss(earlier[h, k]), earlier[h, k]["n"]) for h, k in cases}
    if stage in ("all", "test"):
        with ctx.Pool(args.procs, initializer=A._init, initargs=(day, {c: stored["schedules"][c] for c in cases})) as pool:
            repeat_earlier(pool, cases, earlier, earlier[cases[0]]["n"], seed_old, say)
            run_test(pool, cases, plans, SEED_TEST + 1000 * quick, build, say)
    if stage in ("all", "tables"):
        data = {h: gd.load(os.path.join(build, f"test_{h:02d}.pkl")) for h in hours}
        assert all(decision(plans[h], data[h])[2] for h in hours)
        results(hours, acc, plans, data, {h: earlier[h, acc[h]] for h in hours}, {h: stored["base"][h, 0] for h in hours},
                {h: stored["sens"][h, acc[h]] for h in hours}, SEED_BOOT + 1000 * quick, quick, say)
    say(f"elapsed {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
