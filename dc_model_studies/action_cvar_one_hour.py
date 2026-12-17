#!/usr/bin/env python3
"""Select-then-verify choice of a two-dimensional preventive action on the grid model, with anytime-valid bounds.

PURPOSE. A select-then-verify loop chooses the least-cost preventive action whose estimated CVaR of the energy not served (ENS) meets
a limit, and returns it only if a check on new samples confirms the limit. This script tests that loop on the cascade model of
dc_cascade_model.py. The check uses anytime-valid confidence sequences (Catoni tests with a declared variance and a betting safeguard) on
every rung of a ladder of thresholds. It measures (1) how often the returned action violates the
limit, for a choice by point estimates and for the verified choice, (2) how often a check accepts, (3) the extra dispatch cost,
(4) the accurate runs of each check against direct sampling with exact binomial bounds, and (5) which rungs decide the width of
the bound at the tail fractions 1e-4 and 1e-3.

COMMAND, from the repository folder (needs dl/case118.m):
    python3 -I dc_model_studies/action_cvar_one_hour.py all --procs 29          (or the stages pool, screen, experiment, tables in this order)
Every stage stores its parts in build/run_action_cvar/, and a rerun continues from them. The tables are tables/dc_model_studies/cvar_*.dat.
--quick tests every stage with other seeds and small samples; --tune runs the experiment on the stored pool of action_one_hour.py.

Preset on December 12, 2026, before any archived run of this script. A review of the script on the same day, also before any archived
run, led to these additions: the second design, the planning constants, and most numbers of runs of the direct check, the variants
with chi = 0, and the reported size of the declared variance and of the true miss shares. The settings that were tuned are listed at
the end with the data used. Both tail fractions, all limits, and all variants are reported, and nothing is selected after the run.

MODEL AND ACTIONS. dc_cascade_model unchanged, hour 19, common-factor loading LAMBDA_H[19]. An action is a pair (r, m). In the dispatch,
every unit keeps the reserve fraction r (0.10, 0.14, 0.18, 0.22, 0.26, 0.30), and the base-case loading of every branch is at most m
times its rating (m = 1, 0.64, 0.56, 0.48, 0.40). (0.10, 1) is the rule of the model ("no action"). No limit m binds at r = 0.10, so
the 30 pairs give 26 distinct dispatches, ordered by cost. An action also decides which units run, from 10 units with 5,012 MW
without action to 27 units with 7,027 MW, and a running unit offers its whole capacity in the cascade. The cost is the dispatch
cost. It has no start-up or no-load terms, so it leaves out a part of the cost of an action. The running units of every action are
reported.

POPULATION. 10^7 direct runs of every action (100 chunks of 10^5, seed 2026121201, the same inputs for every action). A run with
ENS above 100 MWh is stored with its index, its family of initial outages (17,392 families, stratified_sampling_one_hour.py), and its ENS. The
experiment draws from this finite population: the probability of a cell (tier of families, ENS bin) is its share of the pool
runs, and the probability of a tier is exact. The exceedance probabilities and the CVaR of every action in the population are
therefore known, and they are the truth in every statement. The standard error of these CVaRs for the model itself is printed.

SCREENS. For every action, each family is simulated at the median forecast and with the common factor at its 99.999th percentile
(other forecast errors zero). Its score s is the larger ENS. These 34,784 runs count once for each distinct candidate of a decision.

LIMITS. CVaR_beta(ENS) with beta = 1e-4 (main case) and 1e-3 is at most f times that of no action, f = 0.9, 0.8, 0.7, 0.6, 0.5.

SEARCH. A search sample has 10^6 draws from the pool with replacement, the same draws for every action. The pool holds runs of the
accurate model, so the sample stands for runs of a fast model without error, and a fast model with errors would lower the acceptance
and raise the cost. The sample is the same for every method and is not counted as accurate runs. It gives for each action the
empirical VaR t, the empirical CVaR, and its standard error se.
  Point-estimate choice: the least-cost action whose empirical CVaR meets the limit.
  Verified choice, j = 1, ..., 8: on a new search sample (the first is the one of the point-estimate choice), the least-cost action
  with empirical CVaR + D + W + j se at most the limit, where D is the excess of the ladder sum over the CVaR on the search
  sample and W is the planned half-width below. It is returned if its check at level 0.025 x 2^-j accepts. If no check accepts, no
  action is returned; such cases are reported separately and are not violations.

CHECK.
  Ladder: l_0 = t rounded down to a multiple of 50 MWh, steps of 10 MWh that grow by 10% each (rounded to 1 MWh) up to 2,400 MWh,
  and the end point E_max = 1.15 x the forecast load of the hour = 4,878 MWh. The load exceeds E_max with a probability near 1e-8
  (printed, by importance sampling, seed 2026121205). Then E(ENS - l_0)_+ <= sum_k (l_{k+1} - l_k) Pr(ENS > l_k), so
  U+ = l_0 + sum_k (l_{k+1} - l_k) p_k+ / beta bounds the CVaR if every p_k+ bounds Pr(ENS > l_k). Each of the J rungs gets the level
  a = delta_j/J. The check accepts at the first look at which U+ meets the limit.
  Sampler: tiers of s/l_0 with edges 0.3, 0.5, 0.75, 1, 1.5 (five scored tiers) and the rest. With mu the natural probability,
  q = 0.3 mu + 0.6 mu(.|scored) + 0.1 sum_T a_T mu(.|T), where a_T is proportional to mu(T) times the root mean square of the ladder
  payoff among 100 pilot runs in tier T, with a floor of 0.05 before the last normalization. The weight mu/q is the same for all
  families of a tier, at most w_max in the scored tiers and w_0 = 1/0.3 in the rest. A repetition Z is the mean of the weight times
  1{ENS > l_k} over M = 440 runs, drawn exactly as multinomial counts over the cells (tier, number of rungs exceeded).
  Declaration: Var(Z) <= V_k(p) = v_k p^2 + w_0 chi p/M at p = Pr(ENS > l_k). v_k is 1.878 (declared_variance.py) times the relative
  variance of 20 pilot repetitions. chi = 0.02 is the declared miss share, the largest share of the exceedances of a rung that
  unscored families may cause; each such run has the weight w_0, so they add at most w_0 chi p/M to the variance.
  Looks at n = 50, 100, 200, 400, 800 repetitions; rejection at the last. With pilots and screens a check has at most 396,084 runs.

BOUNDS at level a, for all looks together.
  (i) Rungs with at least 10 exceedances in the pilot repetitions. With psi(x) = sign(x) log(1 + |x| + x^2/2), at the true p both
  exp(+-sum_i psi(c_b (Z_i - p)/V_k(p)^0.5) - n c_b^2/2) are nonnegative supermartingales, so each ever reaches 4/a with probability
  at most a/4; c_b = (2 log(4/a)/600)^0.5. With x_j = (Z_2j - Z_2j-1)^2/(2 V_k(p)) and bets lambda_j in [0, 0.8] from past pairs
  (variance_safeguard.py), prod_j (1 + lambda_j (x_j - 1)) is one too and reaches 2/a with probability at most a/2. The bound is the
  largest p that the Catoni tests retain. If the safeguard rejects this p, the set is taken as empty, which contradicts the
  declaration, and the check is rejected.
  (ii) Other rungs have no usable variance estimate. Y = weight x 1{scored, ENS > l_k}/w_max lies in [0, 1] with mean y = p_scored/w_max.
  Since exp(sY) is convex, E exp(sY) <= 1 - y + y e^s, and Chernoff's method gives Pr(mean of N values <= x) <= exp(-N KL(x||y)) for
  x <= y. The bound is w_max u/(1 - chi) with N KL(x||u) = log(1/a_look), since p_scored >= (1 - chi) p. Without exceedances it is
  w_max (1 - a_look^(1/N))/(1 - chi), which is also the floor of the bounds in (i). The level a is split over the looks in proportion
  to the repetitions added, 1/16, 1/16, 1/8, 1/4, 1/2.
  (iii) Pr(ENS > l) does not increase with l, so a rung's bound is at most that of every lower rung (running minimum).

PLANNED HALF-WIDTH. W = [(2 omega L1/N)^0.5 sum_k (l_{k+1} - l_k) p_k^0.5 + w L2 (E_max - l_0)/N]/beta with the exceedance shares p_k
of the search sample, N = 800 M, L1 = log(4/a), L2 = log(2/a). The first term is the width of the Catoni sequence with
v = omega/(M p), the second the range bound without exceedances. omega = 0.11 and 0.15, w = 0.05 and 0.07 (beta = 1e-4 and 1e-3).

DIRECT CHECK. The same loop with direct runs and one-sided Clopper-Pearson bounds on every rung, in two designs. With one look, a
check has n_d runs and the level a. With five looks, it has at most n_d runs and stops at the first acceptance. The looks are at
1/16, 1/8, 1/4, 1/2, and 1 times n_d, as in the verified check, and the level a is split over them in proportion to the runs added,
as in (ii). n_d has 25 values between 1e5 and 3e7. W has omega = 0.72, w = 0.95, N = n_d, and L1 = L2 = log(1/a_last), where a_last
is the level of the last look, a or a/2. Two comparisons give the least mean number of direct runs of a check that reaches a level
set by the verified choice, and its ratio to the mean number of runs of the verified check.
  Equal acceptance, the main comparison: direct checks at level 0.0125 of the first candidates of the verified choice, for 49 values
  of n_d between 1e5 and 1e8, accept as often as the verified check, or in 99% of the cases if the verified check accepts more
  often. This depends on no planning constant of the direct check.
  Equal cost: the mean extra cost over the least-cost feasible action falls to 1.02 times that of the verified choice (the factor
  avoids ties). This uses the n_d that return an action in at least 95% of the replications, and it is not computed if the verified
  choice does so in fewer. It depends on the planned half-widths of both checks, which follow the same rule (see the end). On the
  tuning pool, a narrower plan for the direct check (omega = w = 0.45) lowered its runs for each check at equal cost by up to 34%,
  with more rejected checks.
  The number of runs is interpolated in its logarithm between the first n_d that reaches the level and the one before it. The mean
  at a larger n_d is taken if it is smaller, which can happen with five looks. If the number is the mean at one of the n_d, for this
  reason, since the level is met exactly (as when both extra costs are zero), or since the smallest n_d already reaches it, it
  is only an upper bound and is printed with "at most".
  Runs are not seconds. In this code, runs that share an outage set are solved together, and half of the direct runs have no outage.
  In a short timing on tuning actions, a run of the stratified sampler took 3 to 5 times as long as a direct run when the 22,000
  runs of a first look were solved together and 6 to 12 times as long in batches of 440. The sampler of stratified_sampling_one_hour.py
  took about 9 times as long (docs/RESULTS.md). In seconds, most of the gain in runs therefore disappears.

VARIANTS. The verified choice is repeated with other declarations. The two numbers in parentheses are the median ratios of the
declared to the exact variance of a repetition on the tuning pool, over the rungs in (i) of five actions, for beta = 1e-4 and 1e-3.
They are 6.9 and 4.0 for the preset, owing to the factor 1.878 and, above all, of the term for the declared miss share, which for
most actions lies far above the true one.
  v halved (6.1, 3.1), and chi ten times smaller, 0.002 (2.3, 2.0): the declared variance stays above the exact one in nearly all
  rungs. These two show what the margins cost. They do not test an under-declared variance.
  v halved with chi = 0 (0.8, 0.9), and v at one quarter with chi = 0 (0.4, 0.4): the declared variance lies below the exact one in
  64% to 70% and in 98% to 99% of the rungs, and nothing is declared for the unscored families. The bounds have no guarantee here.
  These two test the safeguard, which should contradict the declaration.
  Range bounds (ii) on every rung, with omega = 0.05 and 0.07: they need chi but no variance, and they contain no test that could
  contradict chi. This variant shows whether the declared variance saves runs. On the tuning pool the declared variance lowered the
  mean runs of a check by more than 1% only for f = 0.9, and it did not lower the extra cost for any f.

EXPERIMENT. 2,000 replications for each tail fraction, in 40 blocks with independent streams (seed 2026121202). The variants share
the random numbers of a block. For five fixed actions at evenly spaced ranks of cost, the bounds are also computed at level 0.025 at
all looks, without selection, and each rung's bound on its own at level 0.05, to count bounds below the truth at any look. For these
actions and every variant, V_k at the true p is divided by the exact variance of a repetition, which follows from the population and
the weights of the sampler, and the median and the 5th percentile of this ratio over the rungs in (i) are reported.
Reported for each limit: violations, decisions without an action, acceptance, checks, emptied sets, the share of checks whose ladder
has a rung with a true miss share above the declared one (among rungs with at least 100 exceedances in the pool), runs, extra cost
against the point-estimate choice and against the least-cost feasible action (in percent of the preventive cost, which is the cost
above that of no action, and of the dispatch cost), and the parts of U+ minus the true CVaR (ladder, rungs in (i), rungs in (ii),
last rung).
Uncertainty: 95% Clopper-Pearson intervals for shares, 95% normal intervals for means, and for numbers of direct runs and their
ratios to the runs of the verified check the 95% interval of 1,000 resamples of blocks (equal acceptance) or replications (equal
cost), seed 2026121206.

TABLES. cvar_actions: cost, running units, risks, and miss shares of the actions (suffix 0 for beta = 1e-4 and 1 for 1e-3). The other
tables exist for each beta. cvar_limits: violations of the point-estimate (pv) and the verified choice (vv), decisions without an
action (none), first acceptance (acc), extra cost over the point-estimate choice (pp, dp) and over the least-cost feasible action
(ps, ds) in percent of the preventive and of the dispatch cost, runs for each check (runs) and decision (dec), and the direct runs
at equal acceptance (eqacc) and equal cost (eqcost) with their ratios for one look and five looks (suffix 1 and 5; most = 1 marks an
upper bound). cvar_direct: the direct checks. cvar_parts: the variants, 0 the preset and 1 to 5 in the order above, with the parts of
U+ minus the true CVaR. cvar_equal: acceptance against direct runs. cvar_fixed: the bounds on fixed actions. The suffixes lo and hi
mark 95% intervals, and nan marks a number that does not exist.

TUNED SETTINGS. The values of m come from dispatch computations alone: 0.64 is the largest limit (to 0.01) that binds at every
reserve above 0.10, 0.40 is the smallest feasible limit, and the others are evenly spaced. The following settings were tuned on the
stored pool of action_one_hour.py (21 reserve levels, m = 1, 2 x 10^7 runs each, already examined there) and on screens of these 21
actions: the second screening point (at the 99th percentile of stratified_sampling_one_hour.py, unscored families caused up to 17% of the
exceedances of a rung; at the 99.999th, at most 1.0%), chi (twice this 1.0%, and 33 times the share 6.1e-4 at 1,000 MWh in the
10^8-run reference), the first tier edge, the shares 0.3 and 0.6 of q, M, the 600 in c_b, the steps of the ladder, the split of the
level in (ii), and omega and w of all checks. omega and w were set so that the planned half-width agrees with the realized one on
average over the 21 actions. The mean ratio of the realized to the planned half-width is 1.02 and 0.99 for the verified check (beta
= 1e-4 and 1e-3) and 0.99 to 1.01 for the direct checks with 7e5 to 1e7 runs (0.92 to 1.06 for single actions). The other settings
were not tuned.
Six of the 26 actions of this script, those with m = 1, are among these 21 actions. Their new runs have other seeds, so no run is
used twice, but the design has seen these actions, this hour, and this model, and the results are no test at another operating
point. chi rests on about 5 x 10^8 earlier runs, which no number of runs reported here includes.
On the tuning pool (seed 2026121203, 600 replications) the first check accepted in 88% to 100% of the cases for f = 0.9 to 0.6 and
both tail fractions, but for f = 0.5 the loop returned no action in 96% (beta = 1e-4) and 69% (1e-3) of the replications, since
the margins of the check are about as large as the distance between this limit and the least CVaR of the actions. beta = 1e-4 stays
the main case, and this weakness is reported with the other limits.
"""
import argparse
import hashlib
import os
import pickle
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
from multiprocessing import get_context
from scipy.special import ndtri
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import dc_cascade_model as c118  # noqa: E402
import stratified_sampling_one_hour as gs  # noqa: E402  (families, their probabilities, and the inputs that represent them)

DATA = os.path.join(HERE, "tables", "dc_model_studies")
CASE = os.path.join(HERE, "dl", "case118.m")

# ---------------------------------------------------------------- settings (all preset; see the docstring)
H, LAM = 19, float(c118.LAMBDA_H[19])
R_LEVELS, M_LIMITS = (0.10, 0.14, 0.18, 0.22, 0.26, 0.30), (1.00, 0.64, 0.56, 0.48, 0.40)
CHUNK, N_CHUNK, BLOCK_CHUNKS, KEEP_MWH = 100_000, 100, 10, 100.0
U3_SCREEN = (0.0, float(ndtri(0.99999)))                    # median forecast; common factor at its 99.999th percentile
BETAS, FRACTIONS = (1e-4, 1e-3), (0.9, 0.8, 0.7, 0.6, 0.5)
N_SEARCH, J_MAX, N_SIGMA, DELTA_H = 1_000_000, 8, 1, 0.025
REPS, BLOCKS = 2000, 40
E_CAP, L_TOP, H0, GROW, T_ROUND = 1.15, 2400.0, 10.0, 1.10, 50.0
KMAX = 36                                                   # largest number of rungs held in the arrays
N_DIRECT = tuple(int(1e5 * k) for k in (1, 2, 3, 4, 5, 6, 7, 8.5, 10, 12, 14, 17, 20, 25, 30, 35, 40, 50, 60, 70, 85, 100, 150, 200,
                                        300))
N_EQUAL = tuple(int(x) for x in np.round(np.logspace(5, 8, 49)))
VARIANTS = {"preset": (1.0, 1.0, False), "v halved": (0.5, 1.0, False), "chi ten times smaller": (1.0, 0.1, False),
            "v halved, chi zero": (0.5, 0.0, False), "v at one quarter, chi zero": (0.25, 0.0, False),
            "range bounds only": (1.0, 1.0, True)}           # factors on v and chi; range bounds on every rung
SEEDS = {"pool": 2026121201, "experiment": 2026121202, "tune": 2026121203, "quick": 2026121204, "load": 2026121205,
         "resampling": 2026121206}
CFG = dict(EDGES=(0.3, 0.5, 0.75, 1.0, 1.5), C=0.3, B=0.6, A_MIN=0.05, M_TIER=100, N_PILOT=20, MIN_FAIL=10, M=440,
           LOOKS=(50, 100, 200, 400, 800), N_STAR=600, KAPPA=1.878, CHI=0.02, LAM_MAX=0.8,
           N_PLAN=800, OMEGA=(0.11, 0.15), OMEGA_RANGE=(0.05, 0.07), W_PLAN=(0.05, 0.07), OMEGA_DIRECT=0.72, W_DIRECT=0.95)
DIRECT = {"one look": (1.0,), "five looks": tuple(n / CFG["LOOKS"][-1] for n in CFG["LOOKS"])}    # shares of n_d at the looks
COMPARISONS = [(q, d) for q in ("acc", "cost") for d in DIRECT]       # equal acceptance (the main one) and equal extra cost


# ================================================================ actions, pool, screens
def all_actions():
    return [(r, m) for r in R_LEVELS for m in M_LIMITS]


def dispatch(G, actions):
    """Dispatch of each action (r, m): the DC OPF of the model with reserve r and every rating times m."""
    rating, reserve = G.rating, c118.RESERVE
    try:
        out = []
        for r, m in actions:
            c118.RESERVE, G.rating = r, m * rating
            out.append(G.dcopf(H)[0])
    finally:
        c118.RESERVE, G.rating = reserve, rating
    return np.array(out)


def distinct_actions(G):
    """Actions with distinct dispatches (the first of each group of equals), in the order of their costs."""
    acts = all_actions()
    pg = dispatch(G, acts)
    keep = [i for i in range(len(acts)) if not any(np.abs(pg[i] - pg[k]).max() < 1e-6 for k in range(i))]
    keep = sorted(keep, key=lambda i: pg[i] @ G.cost)
    return [acts[i] for i in keep], pg[keep], pg[keep] @ G.cost


G = PG = REP = None


def _init_model(pg):
    global G, PG, REP
    G, PG = c118.Grid118(CASE, verbose=False), pg
    REP = gs.representatives(G.nl)


def pool_task(args):
    """Runs of one action on a block of chunks; chunk k has the same inputs for every action."""
    a, chunks, seqs, size, path = args
    t0, G.Pg0[H] = time.perf_counter(), PG[a]
    idx, fam, ens = [], [], []
    for k, ss in zip(chunks, seqs):
        U = np.random.default_rng(ss).standard_normal((size, G.udim))
        e = G.simulate(H, LAM, U)["ens"]
        i = np.flatnonzero(e > KEEP_MWH)
        idx.append(k * size + i)
        fam.append(gs.family_index(U[i], G.nl)[0])
        ens.append(e[i])
    np.savez(path + ".tmp.npz", idx=np.concatenate(idx).astype(np.int32), fam=np.concatenate(fam).astype(np.int32),
             ens=np.concatenate(ens).astype(np.float32), busy=time.perf_counter() - t0)
    os.replace(path + ".tmp.npz", path)
    return a


def screen_task(args):
    """ENS of every family at one screening point, under one action."""
    a, j, path = args
    G.Pg0[H] = PG[a]
    U = np.zeros((len(REP), G.udim))
    U[:, :3], U[:, 3] = REP, U3_SCREEN[j]
    np.save(path + ".tmp.npy", G.simulate(H, LAM, U)["ens"])
    os.replace(path + ".tmp.npy", path)
    return a


def run_tasks(pool, fn, tasks, label, every=29):
    t0 = time.time()
    for i, _ in enumerate(pool.imap_unordered(fn, tasks)):
        if (i + 1) % every == 0 or i + 1 == len(tasks):
            print(f"  {label}: {i + 1}/{len(tasks)} tasks, {time.time() - t0:.0f} s", flush=True)


def stage_pool(build, procs, acts, pg, cost, size, n_chunk, seed):
    parts = os.path.join(build, "pool_parts")
    os.makedirs(parts, exist_ok=True)
    seqs = np.random.SeedSequence(seed).spawn(n_chunk)
    blocks = np.array_split(np.arange(n_chunk), max(1, n_chunk // BLOCK_CHUNKS))
    name = lambda a, i: os.path.join(parts, f"a{a:02d}_b{i:02d}.npz")
    tasks = [(a, b.tolist(), [seqs[k] for k in b], size, name(a, i)) for i, b in enumerate(blocks) for a in range(len(acts))]
    todo = [t for t in tasks if not os.path.exists(t[4])]
    print(f"pool: {len(acts)} actions x {size * n_chunk:,} runs; {len(tasks) - len(todo)} of {len(tasks)} blocks stored")
    if todo:
        with get_context("spawn").Pool(procs, initializer=_init_model, initargs=(pg,)) as pool:
            run_tasks(pool, pool_task, todo, "pool")
    out, busy = {}, 0.0
    for a in range(len(acts)):
        z = [np.load(name(a, i)) for i in range(len(blocks))]
        for k in ("idx", "fam", "ens"):
            out[f"{k}{a}"] = np.concatenate([x[k] for x in z])
        busy += sum(float(x["busy"]) for x in z)
    np.savez(os.path.join(build, "pool.npz"), n_pool=size * n_chunk, actions=np.array(acts), cost=cost, pg=pg, busy=busy, **out)
    print(f"pool stored; {busy / 3600:.2f} core-hours, {1e3 * busy / (size * n_chunk * len(acts)):.4f} ms per run")


def stage_screen(build, procs, pg):
    parts = os.path.join(build, "screen_parts")
    os.makedirs(parts, exist_ok=True)
    name = lambda a, j: os.path.join(parts, f"a{a:02d}_p{j}.npy")
    tasks = [(a, j, name(a, j)) for a in range(len(pg)) for j in range(2)]
    todo = [t for t in tasks if not os.path.exists(t[2])]
    print(f"screen: {len(pg)} actions x 2 points x {gs.n_families(186):,} families; {len(tasks) - len(todo)} of {len(tasks)} stored")
    if todo:
        with get_context("spawn").Pool(min(procs, len(todo)), initializer=_init_model, initargs=(pg,)) as pool:
            run_tasks(pool, screen_task, todo, "screen")
    np.save(os.path.join(build, "screen.npy"), np.array([[np.load(name(a, j)) for j in range(2)] for a in range(len(pg))]))


# ================================================================ population of one tail fraction
def ladder(l0):
    """Rungs from l0: steps H0, H0 GROW, ..., up to L_TOP, then E_MAX; padded with E_MAX to KMAX + 1 values."""
    l, h = [float(l0)], H0
    while l[-1] + round(h) <= L_TOP:
        l.append(l[-1] + round(h))
        h *= GROW
    assert len(l) <= KMAX
    return np.array(l + [E_MAX] * (KMAX + 1 - len(l))), len(l)


E_MAX = E_CAP * float(c118.LOAD_PROFILE[H]) * 4242.0        # checked against the case data in main()


def make_tail(z, beta):
    """What the searches and checks of one tail fraction need: runs above a cut that lies below every ladder."""
    n_pool, A = int(z["n_pool"]), len(z["cost"])
    var, cvar, se, cut, idx, fam, ens = [], [], [], [], [], [], []
    for a in range(A):
        i, f, e = z[f"idx{a}"], z[f"fam{a}"], z[f"ens{a}"]
        need = int(2.2 * beta * n_pool) + 1
        s = np.sort(np.concatenate([e.astype(float), np.full(max(need - len(e), 0), KEEP_MWH)]))[::-1]
        v = s[int(round(beta * n_pool)) - 1]
        var.append(v)
        ex = np.maximum(s - v, 0)
        cvar.append(v + ex.sum() / n_pool / beta)
        se.append(np.sqrt((ex @ ex / n_pool - (ex.sum() / n_pool) ** 2) / n_pool) / beta)
        cut.append(T_ROUND * np.floor(s[need - 1] / T_ROUND))
        k = e > cut[-1]
        idx.append(i[k]), fam.append(f[k]), ens.append(e[k])
    rows = np.unique(np.concatenate(idx))
    X = np.zeros((rows.size, A), np.float32)                  # ENS of every action (0 below its cut)
    for a in range(A):
        X[np.searchsorted(rows, idx[a]), a] = ens[a]
    return dict(beta=beta, n_pool=n_pool, var=np.array(var), cvar=np.array(cvar), se=np.array(se), cut=np.array(cut), fam=fam,
                ens=ens, X=X, q=rows.size / n_pool)


T = SCORE = MU = cfg = None                                  # tail, screen scores, family probabilities, settings (workers)
STATES = {}


def state(a, l0):
    """Ladder, tiers, and probabilities P[tier, number of rungs exceeded] for action a and first rung l0."""
    if (a, l0) in STATES:
        return STATES[a, l0]
    assert l0 >= T["cut"][a], "ladder starts below the stored tail"
    l, J = ladder(l0)
    nt = len(cfg["EDGES"]) + 1
    tier = np.searchsorted(cfg["EDGES"], SCORE[a] / l0, side="right")        # 0 the rest, 1, 2, ... the scored tiers
    e, f = T["ens"][a], T["fam"][a]
    k = e > l0
    b = np.searchsorted(l[:-1], e[k], side="left")
    P = np.bincount(tier[f[k]] * (KMAX + 1) + b, minlength=nt * (KMAX + 1)).reshape(nt, KMAX + 1) / T["n_pool"]
    p, p_rest = (x[::-1].cumsum()[::-1][1:] for x in (P.sum(0), P[0]))
    big = p >= min(100 / T["n_pool"], p[0])                    # rungs with 100 pool exceedances (the first one if none has)
    s = dict(l0=l0, step=np.diff(l), J=J, mu=np.bincount(tier, weights=MU, minlength=nt), P=P, p=p,
             miss=(p_rest[big] / p[big]).max(), cvar=T["cvar"][a])
    STATES[a, l0] = s
    return s


def states(a, l0):
    s = [state(int(x), float(y)) for x, y in zip(a, l0)]
    return {k: np.array([x[k] for x in s]) for k in s[0]}


# ================================================================ search
def search(rng):
    """One search sample, the same draws for every action: t_hat, CVaR and its standard error, and ladder sums."""
    beta, X = T["beta"], T["X"]
    x = np.sort(X[rng.integers(0, X.shape[0], rng.binomial(N_SEARCH, T["q"]))], axis=0).astype(float)
    k = int(round(beta * N_SEARCH))
    t = np.maximum(x[-k], KEEP_MWH)
    ex = np.maximum(x[-k:] - t, 0)
    m1, m2 = ex.sum(0) / N_SEARCH, (ex ** 2).sum(0) / N_SEARCH
    l0 = T_ROUND * np.floor(t / T_ROUND)
    out = np.empty((5, X.shape[1]))
    out[0], out[1], out[2] = l0, t + m1 / beta, np.sqrt((m2 - m1 ** 2) / N_SEARCH) / beta
    for a in range(X.shape[1]):
        l, _ = ladder(l0[a])
        ph = (x.shape[0] - np.searchsorted(x[:, a], l[:-1], side="right")) / N_SEARCH
        out[3, a], out[4, a] = l0[a] + (np.diff(l) * ph).sum() / beta, (np.diff(l) * np.sqrt(ph)).sum()
    return out


def half_width(sr, N, omega, w, L1, L2):
    """Planned half-width W of the check of every action (see the docstring)."""
    return (np.sqrt(2 * omega * L1 / N) * sr[4] + w * L2 / N * (E_MAX - sr[0])) / T["beta"]


# ================================================================ bounds and checks
def psi(x):
    return np.sign(x) * np.log1p(np.abs(x) + 0.5 * x * x)


def catoni_upper(Z, v, d, L1, steps=26):
    """Upper end of the candidates p that the two-sided Catoni tests retain, with declared variance v p^2 + d p. The sum
    of psi falls as p grows, so the end is found by bisection in log p between 1e-9 and 1 (1 if p = 1 is retained)."""
    n = Z.shape[1]
    cb = np.sqrt(2 * L1 / cfg["N_STAR"])
    thr = n * cb ** 2 / 2 + L1
    lo, hi = np.full(len(Z), np.log(1e-9)), np.zeros(len(Z))
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        p = np.exp(mid)
        keep = -psi((cb / np.sqrt(v * p * p + d * p))[:, None] * (Z - p[:, None])).sum(1) < thr
        lo, hi = np.where(keep, mid, lo), np.where(keep, hi, mid)
    return np.exp(hi)


def safeguard_rejects(Z, V, L3):
    """Betting e-process on halved squared differences of paired repetitions against the declared variance V (as in
    variance_safeguard.py); True when it reaches exp(L3) at any pair."""
    x = 0.5 * (Z[:, 1::2] - Z[:, ::2]) ** 2 / V[:, None]
    j = np.arange(1, x.shape[1] + 1)
    m = (1 + np.cumsum(x, 1) - x) / j                          # past pairs and one prior pseudo-observation
    var = np.maximum((2 + np.cumsum(x * x, 1) - x * x) / j - m * m, 1e-12)
    lam = np.clip((m - 1) / (var + (m - 1) ** 2), 0, cfg["LAM_MAX"])
    return np.cumsum(np.log1p(lam * (x - 1)), 1).max(1) >= L3


def kl_upper(x, r, steps=50):
    """Largest u with KL(x || u) <= r, by bisection."""
    lo, hi = np.array(x, float), np.ones_like(x)
    for _ in range(steps):
        u = 0.5 * (lo + hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            kl = np.where(x > 0, x * np.log(x / u), 0) + (1 - x) * np.log((1 - x) / (1 - u))
        lo, hi = np.where(kl <= r, u, lo), np.where(kl <= r, hi, u)
    return hi


def strat_check(rng, S, level, eps, fv=1.0, fchi=1.0, range_only=False, mono=True):
    """Check by the stratified sampler, with the Catoni, safeguard, and range bounds on every rung, for R replications.
    It stops a replication at the first look whose bound U+ is at most eps, or whose set is empty for some rung."""
    c, b, M, chi, beta = cfg["C"], cfg["B"], cfg["M"], cfg["CHI"] * fchi, T["beta"]
    P, mu, step, J, l0, p_true = (S[k] for k in ("P", "mu", "step", "J", "l0", "p"))
    R, nt, K = P.shape[0], P.shape[1], P.shape[2] - 1
    lev = np.broadcast_to(np.asarray(level, float), (R,)) / J     # level of each rung
    L1, L3 = np.log(4 / lev), np.log(2 / lev)
    # tier pilot and sampler
    pay = np.cumsum(step, 1)
    pc = P[:, 1:, 1:] / np.maximum(np.maximum(mu[:, 1:], P[:, 1:, 1:].sum(2)), 1e-300)[:, :, None]
    cnt = rng.multinomial(cfg["M_TIER"], np.concatenate([np.maximum(1 - pc.sum(2, keepdims=True), 0), pc], 2))[:, :, 1:]
    full = mu[:, 1:] > 0
    a = mu[:, 1:] * np.sqrt((cnt * pay[:, None, :] ** 2).sum(2) / cfg["M_TIER"])
    a = np.where(a.sum(1, keepdims=True) > 0, a, full)
    a = np.where(full, np.maximum(a / a.sum(1, keepdims=True), cfg["A_MIN"]), 0)
    a /= a.sum(1, keepdims=True)
    w = np.full((R, nt), 1 / c)
    with np.errstate(divide="ignore", invalid="ignore"):
        w[:, 1:] = np.where(full, 1 / (c + b / mu[:, 1:].sum(1, keepdims=True) + (1 - b - c) * a / mu[:, 1:]), 0)
    wmax = w[:, 1:].max(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(w[:, :, None] > 0, P[:, :, 1:] / w[:, :, None], 0).reshape(R, nt * K)
    pv = np.concatenate([1 - q.sum(1, keepdims=True), q], 1)

    def draw(i, n):
        """n repetitions for replications i: means of weight times indicator, scored weighted sums, failure counts."""
        C = rng.multinomial(M, pv[i][:, None, :], size=(len(i), n))[:, :, 1:].reshape(len(i), n, nt, K)
        E = C[..., ::-1].cumsum(-1)[..., ::-1]                # runs of each tier above each rung
        wE = w[i][:, None, :, None] * E
        return wE.sum(2) / M, wE[:, :, 1:].sum((1, 2)), E.sum((1, 2))

    every = np.arange(R)
    Zp, _, fail = draw(every, cfg["N_PILOT"])
    use = (fail >= cfg["MIN_FAIL"]) & (step > 0) & (not range_only)      # rungs with a usable variance estimate
    top = np.arange(K) == (J - 1)[:, None]                     # the last rung, up to E_MAX
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(use, fv * cfg["KAPPA"] * Zp.var(1, ddof=1) / Zp.mean(1) ** 2, 0)
    d = chi / c / M
    var = ((w[:, :, None] * P[:, :, ::-1].cumsum(2)[:, :, ::-1][:, :, 1:]).sum(1) - p_true ** 2) / M      # exact variance of Z
    ratio = np.stack([(v * p_true + x) * p_true / np.where(use, var, np.nan) for x in (d, 0)], 2)[use]
    Z, sc = np.empty((R, cfg["LOOKS"][-1], K)), np.zeros((R, K))
    out = dict(acc=np.zeros(R, bool), empty=np.zeros(R, bool), n=np.zeros(R, int), U=np.full(R, np.nan), low=np.full(R, np.inf),
               miss=np.zeros((R, K), bool), use=use, parts=np.full((R, 4), np.nan), wmax=wmax, ratio=ratio,
               runs=cfg["M_TIER"] * full.sum(1) + cfg["N_PILOT"] * M)
    act, n0 = every, 0
    for n in cfg["LOOKS"]:
        z, s, _ = draw(act, n - n0)
        Z[act, n0:n], sc[act], out["n"][act] = z, sc[act] + s, n
        N, r_, k_ = n * M, *np.nonzero(use[act])
        L2 = np.log(cfg["LOOKS"][-1] / (n - n0) / lev[act])       # share (n - n0)/n_max of the level for this look
        bound = wmax[act, None] * kl_upper(np.minimum(sc[act] / (N * wmax[act, None]), 1), (L2 / N)[:, None]) / (1 - chi)
        free = wmax[act] * -np.expm1(-L2 / N) / (1 - chi)         # range bound without failures
        i = act[r_]
        zz = Z[i, :n, k_]
        up = catoni_upper(zz, v[i, k_], d, L1[i])
        rej = safeguard_rejects(zz, v[i, k_] * up ** 2 + d * up, L3[i])
        bound[r_, k_] = np.maximum(up, free[r_])
        bound = np.minimum(bound, 1)
        if mono:
            bound = np.minimum.accumulate(bound, 1)
        empty = np.zeros(len(act), bool)
        empty[r_[rej]] = True
        U = l0[act] + (step[act] * bound).sum(1) / beta
        acc = ~empty & (U <= eps)
        out["empty"][act], out["acc"][act], out["U"][act] = empty, acc, U
        out["low"][act] = np.where(empty, out["low"][act], np.minimum(out["low"][act], U - S["cvar"][act]))
        out["miss"][act] |= ~empty[:, None] & (bound < p_true[act]) & (step[act] > 0)
        gap = step[act] * (bound - p_true[act]) / beta
        out["parts"][act] = np.stack([l0[act] + (step[act] * p_true[act]).sum(1) / beta - S["cvar"][act],
                                      (gap * (use & ~top)[act]).sum(1), (gap * (~use & ~top)[act]).sum(1),
                                      (gap * top[act]).sum(1)], 1)
        act, n0 = act[~acc & ~empty], n
        if act.size == 0:
            break
    out["runs"] = out["runs"] + out["n"] * M
    return out


def direct_check(rng, S, level, eps, n_d, looks):
    """Check by at most n_d direct runs with exact one-sided binomial (Clopper-Pearson) bounds on every rung. A look is made
    after each share of n_d in looks, with the level level/J times the share added since the last look."""
    pb = S["P"].sum(1)[:, 1:]
    pv, R = np.concatenate([1 - pb.sum(1, keepdims=True), pb], 1), len(pb)
    C, acc, runs, act, s0 = np.zeros(pb.shape, int), np.zeros(R, bool), np.zeros(R, int), np.arange(R), 0.0
    for s in looks:
        n = int(round(s * n_d))
        C[act] += rng.multinomial(n - int(round(s0 * n_d)), pv[act])[:, 1:]
        k = C[act][:, ::-1].cumsum(1)[:, ::-1]
        up = beta_dist.ppf(1 - (level * (s - s0) / S["J"][act])[:, None], k + 1, n - k)
        runs[act], acc[act], s0 = n, S["l0"][act] + (S["step"][act] * up).sum(1) / T["beta"] <= eps, s
        act = act[~acc[act]]
        if act.size == 0:
            break
    return dict(acc=acc, empty=np.zeros(R, bool), n=np.zeros(R, int), parts=np.full((R, 4), np.nan), runs=runs)


# ================================================================ one block of replications
def loop(ss, sr, eps, check, width, n_screen):
    """Select-then-verify loop for the replications of a block; sr has shape (5, R, J_MAX, A)."""
    rng = np.random.default_rng(ss)
    R, A = sr.shape[1], sr.shape[3]
    sel, active, seen, rows = np.full(R, -1), np.arange(R), np.zeros((R, A), bool), []
    for j in range(J_MAX):
        level = DELTA_H * 2.0 ** -(j + 1)
        s = sr[:, active, j]
        ok = s[3] + width(s, level) + (N_SIGMA + j) * s[2] <= eps
        has = ok.any(1)
        rep, a = active[has], ok[has].argmax(1)
        if rep.size == 0:
            continue
        l0 = sr[0, rep, j, a]
        S = states(a, l0)
        res = check(rng, S, level, eps)
        runs = res["runs"] + n_screen * ~seen[rep, a]
        seen[rep, a] = True
        rows.append(np.column_stack([rep, np.full(rep.size, j + 1), a, l0, res["acc"], res["empty"], res["n"], runs, res["parts"],
                                     S["miss"]]))
        sel[rep[res["acc"]]] = a[res["acc"]]
        active = np.setdiff1d(active, rep[res["acc"]])
        if active.size == 0:
            break
    return sel, (np.concatenate(rows) if rows else np.zeros((0, 13)))


def block_task(args):
    """Every computation for one block of replications at one tail fraction."""
    ib, block, reps, ss, fixed, path = args
    t0 = time.perf_counter()
    load_tail(ib)
    s_search, s_loop, s_fix, s_direct = ss.spawn(4)
    rng = np.random.default_rng(s_search)
    sr = np.array([[search(rng) for _ in range(J_MAX)] for _ in range(reps)]).transpose(2, 0, 1, 3)
    out = dict(ib=ib, block=block, point={}, strat={}, direct={}, equal={}, fixed={}, ratio={}, rung={})
    A, N = sr.shape[3], cfg["N_PLAN"] * cfg["M"]
    last = 1 - cfg["LOOKS"][-2] / cfg["LOOKS"][-1]             # share of the level of the range bounds at the last look
    n_rungs = np.vectorize(lambda x: ladder(x)[1])
    JJ = {x: n for x, n in zip(*(lambda u: (u, n_rungs(u)))(np.unique(sr[0])))}
    JS = np.vectorize(JJ.get)
    w_strat = {ro: lambda s, lev, omega=cfg["OMEGA_RANGE" if ro else "OMEGA"][ib]:
               half_width(s, N, omega, cfg["W_PLAN"][ib], np.log(4 * JS(s[0]) / lev), np.log(JS(s[0]) / last / lev))
               for ro in (False, True)}
    for i_f, f in enumerate(FRACTIONS):
        eps = f * T["cvar"][0]
        ok = sr[1, :, 0] <= eps
        out["point"][f] = np.where(ok.any(1), ok.argmax(1), -1)
        c_loop, c_dir = s_loop.spawn(1)[0], s_direct.spawn(1)[0]
        for name, var in VARIANTS.items():                    # the same streams for all variants
            chk = lambda rng, S, lev, e: strat_check(rng, S, lev, e, *var)
            out["strat"][f, name] = loop(c_loop, sr, eps, chk, w_strat[var[2]], 2 * len(MU))
        first = out["strat"][f, "preset"][1]
        first = first[first[:, 1] == 1]                       # first candidates of the stratified check
        for name, looks in DIRECT.items():
            a_last = 1 - (0, *looks)[-2]                      # share of the level at the last look
            for n_d in N_DIRECT:
                chk = lambda rng, S, lev, e: direct_check(rng, S, lev, e, n_d, looks)
                w_dir = lambda s, lev: half_width(s, n_d, cfg["OMEGA_DIRECT"], cfg["W_DIRECT"], *[np.log(JS(s[0]) / a_last / lev)] * 2)
                out["direct"][f, name, n_d] = loop(c_dir.spawn(1)[0], sr, eps, chk, w_dir, 0)
            rng, out["equal"][f, name] = np.random.default_rng(c_dir.spawn(1)[0]), np.zeros((len(N_EQUAL), 2))
            if len(first):                                    # checks accepted and runs made, for each number of runs
                S = states(first[:, 2], first[:, 3])
                res = [direct_check(rng, S, DELTA_H / 2, eps, n, looks) for n in N_EQUAL]
                out["equal"][f, name][:] = [(x["acc"].sum(), x["runs"].sum()) for x in res]
    for a in fixed:                                           # bounds on fixed actions, all looks, no selection
        c_fix = s_fix.spawn(1)[0]
        S = states(np.full(reps, a), sr[0, :, 0, a])
        for name, var in VARIANTS.items():
            r = strat_check(np.random.default_rng(c_fix), S, DELTA_H, -np.inf, *var)
            out["fixed"][a, name] = np.column_stack([r["low"], r["empty"], r["miss"].any(1), r["U"] - T["cvar"][a], r["parts"],
                                                     S["miss"], r["wmax"]])
            out["ratio"][a, name] = r["ratio"].astype(np.float32)
        r = strat_check(np.random.default_rng(c_fix), S, 0.05 * S["J"], -np.inf, mono=False)      # each rung at 5%
        on = S["step"] > 0
        out["rung"][a] = np.array([(on & r["use"]).sum(0), (r["miss"] & r["use"]).sum(0), (on & ~r["use"]).sum(0),
                                   (r["miss"] & ~r["use"]).sum(0)])
    out["seconds"] = time.perf_counter() - t0
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(out, fh)
    os.replace(path + ".tmp", path)
    return block


TAILS = None


def _init_block(tail_path, settings):
    global TAILS, MU, SCORE, cfg
    with open(tail_path, "rb") as f:
        TAILS, SCORE = pickle.load(f)
    MU, cfg = gs.mu_exact(186), settings


def load_tail(ib):
    global T
    if T is not TAILS[ib]:
        T = TAILS[ib]
        STATES.clear()


def stage_experiment(build, procs, reps, blocks, seed, fixed):
    """Replications in blocks; every block of every tail fraction is one task, stored on its own."""
    z = np.load(os.path.join(build, "pool.npz"))
    score = np.load(os.path.join(build, "screen.npy")).max(1)
    tails = [make_tail(z, beta) for beta in BETAS]
    tail_path = os.path.join(build, "tails.pkl")
    with open(tail_path, "wb") as f:
        pickle.dump((tails, score), f, protocol=4)
    settings = repr((sorted(CFG.items()), BETAS, FRACTIONS, N_SEARCH, J_MAX, N_SIGMA, DELTA_H, E_CAP, L_TOP, H0, GROW, T_ROUND,
                     N_DIRECT, N_EQUAL, DIRECT, VARIANTS, reps, blocks, seed, fixed, int(z["n_pool"]), z["actions"].tolist()))
    parts = os.path.join(build, "blocks_" + hashlib.sha1(settings.encode()).hexdigest()[:8])     # one folder for each setting
    os.makedirs(parts, exist_ok=True)
    seqs = np.random.SeedSequence(seed).spawn(len(BETAS) * blocks)
    tasks = [(ib, b, reps // blocks, seqs[ib * blocks + b], fixed, os.path.join(parts, f"beta{ib}_{b:02d}.pkl"))
             for ib in range(len(BETAS)) for b in range(blocks)]
    todo = [t for t in tasks if not os.path.exists(t[5])]
    print(f"experiment: {reps:,} replications for each tail fraction; {len(tasks) - len(todo)} of {len(tasks)} blocks stored")
    for ib, t in enumerate(tails):
        print(f"  beta = {t['beta']:g}: {t['X'].shape[0]:,} pool runs above the cuts under some action")
    if todo:
        with get_context("spawn").Pool(min(procs, len(todo)), initializer=_init_block, initargs=(tail_path, CFG)) as pool:
            run_tasks(pool, block_task, todo, "experiment", every=max(1, min(procs, 10)))
    res = []
    for t in tasks:
        with open(t[5], "rb") as f:
            res.append(pickle.load(f))
    return res


# ================================================================ tables and summary
CONDITIONS = """What these results rest on and what they leave out:
  (1) The verified choice is valid only if the declared variance and miss share hold. The miss share was set from about 5 x 10^8
      earlier direct runs (21 actions and a reference run), which no number of runs above includes. The direct check needs neither.
  (2) A variant tests an under-declared variance only where the ratio of the declared to the exact variance, printed for the fixed
      actions, lies below 1. If no bound misses in any replication, the bounds are conservative. They are not shown to be sharp.
  (3) The search samples, 10^6 draws each, come from the accurate model itself, and no number of runs above includes them. A fast
      model with errors would lower the acceptance and raise the cost.
  (4) The sampler was tuned at the same hour on 21 actions, and six of the actions of this script are among them. The results say
      nothing about other hours or other models.
  (5) The cost has no start-up and no-load terms, although the actions change the number of running units.
  (6) All ratios count runs. In this code a run of the stratified sampler takes several times as long as a direct run, since runs
      that share an outage set are solved together and half of the direct runs have no outage. In seconds, most of the gain disappears.
      The ratio at equal extra cost also depends on the planned half-widths of both checks. The ratio at equal acceptance does not
      depend on the planning of the direct check."""


def cp_ci(k, n):
    """Share in percent with its 95% Clopper-Pearson interval."""
    if n == 0:
        return np.nan, np.nan, np.nan
    lo, hi = binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")
    return 100 * k / n, 100 * lo, 100 * hi


def mean_ci(x):
    """Mean with its 95% normal interval over the replications (or checks)."""
    x = np.asarray(x, float)
    if x.size < 2:
        return np.nan, np.nan, np.nan
    s = 1.96 * x.std(ddof=1) / np.sqrt(x.size)
    return x.mean(), x.mean() - s, x.mean() + s


def fmt(t, d=2):
    return f"{t[0]:.{d}f}% [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def merge(res, key, k):
    """Choices of all replications, and one row for each check with the replication number (over all blocks) as last column."""
    sel = [r[key][k][0] for r in res]
    rows = [np.column_stack([r[key][k][1], r["block"] * len(s) + r[key][k][1][:, 0]]) for r, s in zip(res, sel)]
    return np.concatenate(sel), np.concatenate(rows)


def summarize(sel, rows, point, cost, cvar, eps, star):
    """Every number of one method at one limit. Extra costs are in percent: pp and ps of the preventive cost of the
    point-estimate choice and of the least-cost feasible action, dp and ds of the dispatch cost without action."""
    n, got, ok = len(sel), sel >= 0, rows[:, 4] > 0
    first = rows[rows[:, 1] == 1]
    both = got & (point >= 0) & (cost[point] > cost[0])
    over_point, over_star = cost[sel[both]] - cost[point[both]], cost[sel[got]] - cost[star]
    rep = rows[:, -1].astype(int)
    per, cnt = np.bincount(rep, weights=rows[:, 7], minlength=n), np.bincount(rep, minlength=n)      # runs and checks of each decision
    stat = lambda x: (*mean_ci(x), np.median(x), np.quantile(x, 0.95)) if x.size else (np.nan,) * 5
    return dict(viol=cp_ci((cvar[sel[got]] > eps).sum(), n), none=cp_ci((~got).sum(), n), checks=len(rows) / n,
                acc1=cp_ci(first[:, 4].sum(), len(first)), cand1=len(first), runs1=first[:, 7].mean() if len(first) else np.nan,
                empty=cp_ci(rows[:, 5].sum(), len(rows)), c=np.where(got, cost[sel], np.nan),
                pp=mean_ci(100 * over_point / (cost[point[both]] - cost[0])), dp=mean_ci(100 * over_point / cost[0]),
                ps=mean_ci(100 * over_star / (cost[star] - cost[0])), ds=mean_ci(100 * over_star / cost[0]),
                check=stat(rows[:, 7]), decision=stat(per), reps=stat(rows[:, 6]), per=per, cnt=cnt,
                parts=rows[ok, 8:12].mean(0) if ok.any() else np.full(4, np.nan), gap=mean_ci(rows[ok, 8:12].sum(1)))


def crossing(runs, y, level, rising, verified):
    """Least mean number of direct runs at which y, rising or falling with n_d, reaches the level (infinity if it never does), and its
    ratio to the runs of the verified check. It is interpolated in the logarithm of the runs where y first reaches the level, or is the
    mean at a larger n_d if that is smaller. The third value is 1 if it is only an upper bound, the mean at one of the n_d."""
    d = (1 if rising else -1) * (np.asarray(y) - level)
    i = int(np.argmax(d >= 0))
    if d[i] < 0:
        return np.inf, np.inf, 0
    if i == 0 or (d[i] == 0 and not rising):                   # reached at the smallest n_d, or a tie (both costs are zero)
        x, bound = runs[i], 1
    else:
        x, bound = np.exp(np.interp(0, d[i - 1:i + 1], np.log(runs[i - 1:i + 1]))), 0
    least = runs[d >= 0].min()
    if least < (1 - 1e-9) * x:                                 # a larger n_d with fewer runs (not a rounding error)
        x, bound = least, 1
    return x, x / verified, bound


def resampled(fun, n, rng, reps=1000):
    """The values fun(all n units), and below them the 2.5% and 97.5% quantiles over resamples of the units with replacement."""
    x = np.sort([fun(rng.integers(0, n, n)) for _ in range(reps)], 0)
    return np.vstack([fun(np.arange(n)), x[[round(0.025 * (reps - 1)), round(0.975 * (reps - 1))]]])


def runs_text(t):
    if not np.isfinite(t[0, 0]):
        return "not reached with these numbers of direct runs" if t[0, 0] == np.inf else "no candidate"
    most, one = "at most " if t[0, 2] else "", lambda x, d: f"{x:,.{d}f}" if np.isfinite(x) else "not reached"
    return (f"{most}{one(t[0, 0], 0)} [{one(t[1, 0], 0)}, {one(t[2, 0], 0)}] direct runs, {most}{one(t[0, 1], 1)} "
            f"[{one(t[1, 1], 1)}, {one(t[2, 1], 1)}] times the runs of the verified check")


def load_above_cap(G):
    """Probability that the load itself exceeds E_MAX and its mean excess (MWh), by importance sampling along the
    direction of steepest increase of the total load (10^6 draws)."""
    s = np.array([G.Pload[H][G.zone == z].sum() for z in range(c118.NZONE)]) / G.Pload[H].sum()
    g = c118.SIG_LOAD * np.concatenate([[LAM], np.sqrt(1 - LAM ** 2) * s])
    shift = g / (g @ g) * np.log(E_CAP)
    u = np.random.default_rng(SEEDS["load"]).standard_normal((10 ** 6, len(g))) + shift
    U = np.zeros((10 ** 6, G.udim))
    U[:, 3:3 + len(g)] = u
    x = (G.errors(U, LAM)[0] @ s) * G.Pload[H].sum()
    wt = np.exp(-u @ shift + shift @ shift / 2)
    return np.mean(wt * (x > E_MAX)), np.mean(wt * np.maximum(x - E_MAX, 0))


def table_actions(acts, cost, tails, pg, pmax):
    """Costs, running units, risks, and miss shares of all actions."""
    global T
    print(f"\nActions ({len(cost)}, in the order of their dispatch costs; {tails[0]['n_pool']:,} pool runs each). Cost in $/h and its "
          "increase over no action (dispatch cost, without start-up and no-load costs); units that run and their capacity in MW; VaR, "
          "CVaR, and the standard error of the pool's CVaR in MWh; scored: probability of the scored families; miss: largest share of "
          "the exceedances of a rung (at least 100 pool exceedances) that unscored families cause, for the ladder of the true VaR.")
    print("  no   r     m       cost extra(%) units    MW " + "".join(f"|  beta={b:g}: VaR  CVaR    se  of none  scored   miss "
                                                                        for b in BETAS))
    on = pg > 1e-6                                             # the rule of dc_cascade_model.py for a unit that runs
    lines = [[a, *acts[a], cost[a], 100 * (cost[a] - cost[0]) / cost[0], on[a].sum(), on[a] @ pmax] for a in range(len(cost))]
    for t in tails:
        T = t
        STATES.clear()
        for a, row in enumerate(lines):
            s = state(a, float(T_ROUND * np.floor(t["var"][a] / T_ROUND)))
            row += [t["var"][a], t["cvar"][a], t["se"][a], s["mu"][1:].sum(), s["miss"]]
    for row in lines:
        print(f"  {row[0]:2d}  {row[1]:.2f}  {row[2]:.2f}  {row[3]:9.0f}  {row[4]:6.3f}  {row[5]:4d}  {row[6]:5.0f} " + "".join(
            f"|          {v:7.0f}  {c:5.0f}  {e:4.0f}   {c / lines[0][8 + 5 * i]:6.3f}  {m:.4f}  {x:.4f} "
            for i, (v, c, e, m, x) in enumerate(np.reshape(row[7:], (-1, 5)))))
    miss = np.array(lines)[:, 11::5]
    for i, b in enumerate(BETAS):
        print(f"beta = {b:g}: largest miss share {miss[:, i].max():.4f} (action {miss[:, i].argmax()}); the declared share is "
              f"{cfg['CHI']}, and {(miss[:, i] > cfg['CHI']).sum()} of {len(cost)} actions exceed it on this ladder (the ladders of "
              "the checks are counted at each limit)")
    return "no r m cost extrapct units mw " + " ".join(f"var{i} cvar{i} se{i} scored{i} miss{i}" for i in range(len(BETAS))), lines


def table_limit(R, f, acts, cost, cvar, rng):
    """Prints every number of one limit; returns rows for the tables of limits, direct checks, variants, and acceptance."""
    eps, c0 = f * cvar[0], cost[0]
    meets = np.flatnonzero(cvar <= eps)
    print(f"\nLimit {f:.1f} x CVaR(no action) = {eps:.0f} MWh: ", end="")
    if meets.size == 0:
        print("no action meets the limit")
        return None
    star, name = int(meets[0]), lambda a: f"no. {a} (r = {acts[a][0]:.2f}, m = {acts[a][1]:.2f})"
    print(f"{meets.size} of {len(cost)} actions meet it; the least-cost one is {name(star)}, CVaR {cvar[star]:.0f} MWh, preventive cost "
          f"{100 * (cost[star] - c0) / c0:.3f}% of the dispatch cost")

    def choices(sel):
        u, k = np.unique(sel[sel >= 0], return_counts=True)
        return ", ".join(f"{name(u[i])} {100 * k[i] / len(sel):.1f}%" for i in np.argsort(-k)[:4])

    point = np.concatenate([r["point"][f] for r in R])
    pv, pc = cp_ci((cvar[point[point >= 0]] > eps).sum(), len(point)), mean_ci(100 * (cost[point[point >= 0]] - cost[star]) / c0)
    print(f"  point-estimate choice: violations {fmt(pv)}; no action returned {100 * np.mean(point < 0):.2f}%; cost minus that of the "
          f"least-cost feasible action {fmt(pc, 3)} of the dispatch cost; returned {choices(point)}")
    parts, dirl, equal, comp = [], [], [], {}
    for i, v in enumerate(VARIANTS):
        sel, rows = merge(R, "strat", (f, v))
        s, chi = summarize(sel, rows, point, cost, cvar, eps, star), cfg["CHI"] * VARIANTS[v][1]
        over = cp_ci((rows[:, 12] > chi).sum(), len(rows))     # checks whose ladder has a true miss share above the declared one
        if i == 0:
            main = s
        print(f"  verified choice ({v}): violations {fmt(s['viol'])}; no action returned {fmt(s['none'])}; first check accepts "
              f"{fmt(s['acc1'], 1)} of {s['cand1']}; checks for each decision {s['checks']:.2f}; sets emptied in {fmt(s['empty'])} of "
              f"checks; true miss share of a rung above the declared {chi:g} in {fmt(over)} of checks")
        print(f"      extra cost over the point-estimate choice {fmt(s['pp'])} of its preventive cost and {fmt(s['dp'], 3)} of the "
              f"dispatch cost; over the least-cost feasible action {fmt(s['ps'])} and {fmt(s['ds'], 3)}")
        for key, text in (("check", "runs for each check"), ("decision", "runs for each decision"), ("reps", "repetitions")):
            print(f"      {text}: mean {s[key][0]:,.0f} [{s[key][1]:,.0f}, {s[key][2]:,.0f}], median {s[key][3]:,.0f}, 95th percentile "
                  f"{s[key][4]:,.0f}")
        g = s["parts"]
        print(f"      accepted checks, U+ minus the true CVaR: {s['gap'][0]:.1f} [{s['gap'][1]:.1f}, {s['gap'][2]:.1f}] MWh = ladder "
              f"{g[0]:.1f} + Catoni rungs {g[1]:.1f} + range-bounded rungs below the last {g[2]:.1f} + last rung {g[3]:.1f}; share of the "
              f"two range parts {100 * g[2:].sum() / g.sum():.0f}%")
        print(f"      returned {choices(sel)}")
        parts.append([f, i, eps, *g, s["empty"][0], *s["viol"], s["none"][0], s["acc1"][0], s["ds"][0], s["check"][0], over[0]])
    D = {d: [summarize(*merge(R, "direct", (f, d, k)), point, cost, cvar, eps, star) for k in N_DIRECT] for d in DIRECT}
    print("  direct checks with " + " | ".join(DIRECT) + ": runs at most, violations, no action, and first acceptance in percent, checks, "
          "extra cost over the least-cost feasible action in percent of the dispatch cost, mean runs of a check")
    for i, k in enumerate(N_DIRECT):
        print(f"    {k:>10,} " + " | ".join(
            f"{x['viol'][0]:5.2f} [{x['viol'][1]:.2f}, {x['viol'][2]:.2f}] {x['none'][0]:6.2f} {x['acc1'][0]:6.1f} {x['checks']:5.2f}  "
            f"{x['ds'][0]:.3f} [{x['ds'][1]:.3f}, {x['ds'][2]:.3f}] {x['check'][0]:>10,.0f}" for x in (D[d][i] for d in DIRECT)))
        dirl += [[f, len(DIRECT[d]), k, *x["viol"], x["none"][0], x["acc1"][0], x["checks"], x["pp"][0], x["dp"][0], x["ps"][0],
                  *x["ds"], x["check"][0], x["decision"][0]] for d, x in ((d, D[d][i]) for d in DIRECT)]
    # direct runs for each check at equal acceptance (resampling blocks) and at equal mean extra cost (resampling replications)
    first = [x[x[:, 1] == 1] for x in (r["strat"][f, "preset"][1] for r in R)]
    has = [i for i, x in enumerate(first) if len(x)]           # blocks with a first candidate
    F = np.array([[len(first[i]), first[i][:, 4].sum(), first[i][:, 7].sum()] for i in has])
    for d in DIRECT:
        comp["acc", d], comp["cost", d] = np.full((2, 3, 3), np.nan)
        if has:
            E = np.array([R[i]["equal"][f, d] for i in has])   # for each block and number of runs: checks accepted, runs made

            def same_acceptance(i):
                (k, acc, runs), e = F[i].sum(0), E[i].sum(0)
                return crossing(e[:, 1] / k, e[:, 0] / k, min(acc / k, 0.99), True, runs / k)
            comp["acc", d] = resampled(same_acceptance, len(F), rng)
            equal += [[f, len(DIRECT[d]), n, runs, 100 * acc, main["acc1"][0]]
                      for n, (acc, runs) in zip(N_EQUAL, E.sum(0) / F[:, 0].sum())]
        print(f"  equal acceptance (at most 99%) of the same first candidates, direct checks with {d}: {runs_text(comp['acc', d])}")
    for d in DIRECT:
        use = [x for x in D[d] if x["none"][0] <= 5]
        if use and main["none"][0] <= 5:
            c, (C, per, cnt) = main["c"] - cost[star], (np.array([x[k] for x in use], float) for k in ("c", "per", "cnt"))

            def same_cost(i):
                return crossing(per[:, i].sum(1) / cnt[:, i].sum(1), np.nanmean(C[:, i] - cost[star], 1), 1.02 * np.nanmean(c[i]), False,
                                main["per"][i].sum() / main["cnt"][i].sum())
            comp["cost", d] = resampled(same_cost, len(point), rng)
            print(f"  equal mean extra cost, direct checks with {d}: {runs_text(comp['cost', d])}")
        else:
            print(f"  equal mean extra cost, direct checks with {d}: not compared, since more than 5% of the decisions return no action")
    lim = [f, eps, star, meets.size, *pv, *main["viol"], *main["none"], *main["acc1"], main["checks"], *main["pp"], *main["dp"],
           *main["ps"], *main["ds"], *main["check"], *main["decision"]]
    for key in COMPARISONS:
        lim += [*comp[key][:, 0], *comp[key][:, 1], comp[key][0, 2]]
    return lim, dirl, parts, equal


def ratio_text(q):
    """Declared over exact variance of a repetition at the true p, over rungs and replications (second column: no chi term)."""
    if len(q) == 0:
        return "no variance declared"
    return (f"declared over exact variance: median {np.median(q[:, 0]):.2f}, 5th percentile {np.quantile(q[:, 0], 0.05):.2f}, below 1 in "
            f"{100 * np.mean(q[:, 0] < 1):.2f}% of the rungs (the first term of V_k alone in {100 * np.mean(q[:, 1] < 1):.2f}%)")


def table_fixed(R, beta):
    """Validity of the bounds and size of the declared variance on fixed actions, without selection."""
    print(f"\nBounds on fixed actions (beta = {beta:g}, level {DELTA_H}, all looks, no selection). Misses are counted at any look "
          "before a set empties; U+ and its parts (MWh) are those of the last look, for the sets that do not empty.")
    lines, ratio = [], {v: [] for v in VARIANTS}
    for a, v in R[0]["fixed"]:
        x, q = (np.concatenate([r[key][a, v] for r in R]) for key in ("fixed", "ratio"))
        ratio[v].append(q)
        low, rung, emp = (cp_ci(k, len(x)) for k in ((x[:, 0] < 0).sum(), x[:, 2].sum(), x[:, 1].sum()))
        left = x[x[:, 1] == 0]                                 # replications whose set is not empty at the last look
        g = left[:, 3:8].mean(0) if len(left) else np.full(5, np.nan)
        text = (f"U+ minus CVaR {g[0]:.1f} = ladder {g[1]:.1f} + Catoni {g[2]:.1f} + range {g[3]:.1f} + last rung {g[4]:.1f}"
                if len(left) else "no set left at the last look")
        print(f"  action {a:2d} ({v}): U+ below the true CVaR {fmt(low)}; the bound of some rung below its probability {fmt(rung)}; set "
              f"emptied {fmt(emp)}; {text}; {ratio_text(q)}; largest true miss share of a rung {x[:, 8].max():.4f}; largest scored "
              f"weight {x[:, 9].mean():.4f}")
        lines.append([a, list(VARIANTS).index(v), *low, *rung, *emp, *g, *(np.quantile(q[:, 0], (0.5, 0.05)) if len(q) else (np.nan,) * 2),
                      x[:, 8].max(), x[:, 9].mean()])
    print("  All five actions together:")
    for i, v in enumerate(VARIANTS):
        x = np.concatenate([r["fixed"][k] for r in R for k in r["fixed"] if k[1] == v])
        print(f"    {v}: U+ below the true CVaR {fmt(cp_ci((x[:, 0] < 0).sum(), len(x)))}; set emptied "
              f"{fmt(cp_ci(x[:, 1].sum(), len(x)))}; {ratio_text(np.concatenate(ratio[v]))}")
    for a in R[0]["rung"]:
        x, out = np.sum([r["rung"][a] for r in R], 0), []
        for i, name in ((0, "Catoni and safeguard"), (2, "range")):
            k = x[i] >= max(1, min(100, x[i].max()))
            j = int(np.argmax(np.where(k, x[i + 1] / np.maximum(x[i], 1), -1)))
            out.append(f"{name} bounds on {k.sum()} rungs, largest share of misses {fmt(cp_ci(x[i + 1][j], x[i][j]))}"
                       if k.any() else f"{name} bounds: none")
        print(f"  action {a:2d}, each rung bounded on its own at level 5%, misses at any look: " + "; ".join(out))
    return lines


def stage_tables(build, res, pmax, write):
    global MU, SCORE, cfg
    z = np.load(os.path.join(build, "pool.npz"))
    acts, cost, cfg = z["actions"], z["cost"], CFG
    SCORE, MU = np.load(os.path.join(build, "screen.npy")).max(1), gs.mu_exact(186)
    with open(os.path.join(build, "tails.pkl"), "rb") as fh:
        tails = pickle.load(fh)[0]
    print(f"\nLargest ENS of the pool {max(z[f'ens{a}'].max() for a in range(len(cost))):.0f} MWh (E_MAX = {E_MAX:.0f} MWh)")
    files = {"actions": table_actions(acts, cost, tails, z["pg"], pmax)}
    rng = np.random.default_rng(SEEDS["resampling"])
    ci = lambda *names: " ".join(f"{x} {x}lo {x}hi" for x in names)
    for ib, (beta, t) in enumerate(zip(BETAS, tails)):
        R = [r for r in res if r["ib"] == ib]
        print("\n" + "=" * 118 + f"\nbeta = {beta:g}: CVaR without action {t['cvar'][0]:.0f} MWh")
        out = [x for x in (table_limit(R, f, acts, cost, t["cvar"], rng) for f in FRACTIONS) if x]
        tag = f"1e-{round(-np.log10(beta))}"
        comp = [f"{q}{len(DIRECT[d])}" for q, d in COMPARISONS]             # acc1, acc5, cost1, cost5 (1 or 5 looks)
        head = (f"f eps star nfeasible {ci('pv', 'vv', 'none', 'acc')} checks {ci('pp', 'dp', 'ps', 'ds')} {ci('runs')} runsmed runs95 "
                f"{ci('dec')} decmed dec95 " + " ".join(f"{ci('eq' + c, 'ratio' + c)} most{c}" for c in comp))
        files[f"limits_{tag}"] = head, [x[0] for x in out]
        files[f"direct_{tag}"] = f"f looks nmax {ci('viol')} none acc checks pp dp ps {ci('ds')} runs dec", sum((x[1] for x in out), [])
        files[f"parts_{tag}"] = (f"f variant eps ladder catoni range last empty {ci('viol')} none acc ds runs missover",
                                 sum((x[2] for x in out), []))
        files[f"equal_{tag}"] = "f looks nmax runs accdirect accverified", sum((x[3] for x in out), [])
        files[f"fixed_{tag}"] = (f"action variant {ci('low', 'rung', 'empty')} gap ladder catoni range last ratiomed ratio05 miss wmax",
                                 table_fixed(R, beta))
        print(f"\nSummary, beta = {beta:g}. Violations of the point-estimate (pv) and verified (vv, upper end vvhi) choices, decisions "
              "without an action, and first acceptance in percent; extra cost ds over the least-cost feasible action in percent of the "
              "dispatch cost; runs for each check and decision; ratio of the direct runs of a check (one look, five looks) to the runs of "
              "the verified check at equal acceptance, the main comparison, and at equal extra cost (< marks an upper bound; nan: not "
              "compared; inf: not reached with these numbers of direct runs).")
        cols = "pv vv vvhi none acc checks ds runs dec".split() + [f"ratio{c}" for c in comp]
        wide, digits = (7, 7, 7, 7, 7, 7, 7, 10, 10, 11, 11, 12, 12), (2, 2, 2, 2, 1, 2, 3, 0, 0, 1, 1, 1, 1)
        print("  limit" + "".join(f"{c:>{w}}" for c, w in zip(cols, wide)))
        for x in (dict(zip(head.split(), x[0])) for x in out):
            text = {c: ("<" if c[:5] == "ratio" and x["most" + c[5:]] == 1 else "") + f"{x[c]:,.{d}f}" for c, d in zip(cols, digits)}
            print(f"    {x['f']:.1f}" + "".join(f"{text[c]:>{w}}" for c, w in zip(cols, wide)))
    print("\nVariants in the tables: " + ", ".join(f"{i} = {v}" for i, v in enumerate(VARIANTS)) + "\n" + CONDITIONS)
    if write:
        os.makedirs(DATA, exist_ok=True)
    print()
    for name, (header, rows) in files.items():
        with open(os.path.join(DATA if write else build, f"cvar_{name}.dat"), "w") as fh:
            fh.write(header + "\n" + "".join(" ".join(f"{float(v) if np.isfinite(v) else np.nan:.6g}" for v in row) + "\n" for row in rows))
        print(f"wrote {'tables/dc_model_studies/' if write else ''}cvar_{name}.dat ({len(rows)} rows)")


# ================================================================ main
def old_pool(build):
    """Tuning only: the stored pool of action_one_hour.py (21 reserve levels, 2 x 10^7 runs each) with the family of every
    stored run, recomputed from the seeds of that script."""
    path = os.path.join(build, "pool.npz")
    z = np.load(os.path.join(HERE, "build", "action_one_hour", "pool.npz"))
    if not os.path.exists(path):
        seqs, fam = np.random.SeedSequence(20261211).spawn(200), []
        for ss in seqs:
            fam.append(gs.family_index(np.random.default_rng(ss).standard_normal((CHUNK, 16)), 186)[0].astype(np.int32))
        fam = np.concatenate(fam)
        out = {f"{k}{a}": z[f"{k}{a}"] for a in range(len(z["r"])) for k in ("idx", "ens")}
        out.update({f"fam{a}": fam[z[f"idx{a}"]] for a in range(len(z["r"]))})
        np.savez(path, n_pool=z["n_pool"], actions=np.array([(r, 1.0) for r in z["r"]]), cost=z["cost"], pg=z["pg"], **out)
    return z["pg"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", default="all", choices=("all", "pool", "screen", "experiment", "tables"))
    ap.add_argument("--procs", type=int, default=29)
    ap.add_argument("--quick", action="store_true", help="small test of every stage with other seeds; writes no table of results")
    ap.add_argument("--tune", action="store_true", help="the experiment on the stored pool of action_one_hour.py")
    ap.add_argument("--reps", type=int, default=None, help="replications (tuning and quick tests only)")
    args = ap.parse_args()
    if not os.path.isfile(CASE):
        sys.exit("dl/case118.m not found (see README)")
    t0 = time.time()
    mode = "tune" if args.tune else "quick" if args.quick else ""
    build = os.path.join(HERE, "build", "run_action_cvar" + ("_" + mode if mode else ""))
    os.makedirs(build, exist_ok=True)
    print(f"Select-then-verify loop with anytime-valid bounds and a CVaR ladder, hour {H}"
          + (f" ({mode.upper()} TEST, NOT A RESULT)" if mode else ""))
    print("settings of the check: " + ", ".join(f"{k} = {v}" for k, v in CFG.items()))
    G = c118.Grid118(CASE, verbose=False)
    assert abs(E_MAX - E_CAP * G.Pload[H].sum()) < 1e-6
    pr, ex = load_above_cap(G)
    print(f"E_MAX = {E_MAX:.1f} MWh; the load itself exceeds it with probability {pr:.2e}, with mean excess {ex:.2e} MWh (at most "
          f"{ex / min(BETAS):.2e} MWh of the CVaR at beta = {min(BETAS):g})")
    stages = ("pool", "screen", "experiment", "tables") if args.stage == "all" else (args.stage,)
    if args.tune:
        pg = old_pool(build)
        stages = tuple(s for s in stages if s != "pool")
    else:
        acts, pg, cost = distinct_actions(G)
        assert acts[0] == (0.10, 1.00) and np.all(np.diff(cost) > 0)
        print(f"{len(acts)} actions with distinct dispatches among {len(all_actions())} pairs (r, m)")
        if args.quick:
            acts, pg, cost = acts[::5], pg[::5], cost[::5]
    if "pool" in stages:
        stage_pool(build, args.procs, acts, pg, cost, CHUNK, 2 if args.quick else N_CHUNK, SEEDS["quick" if args.quick else "pool"])
    if "screen" in stages:
        stage_screen(build, args.procs, pg)
    if "experiment" in stages or "tables" in stages:
        reps, blocks = REPS, BLOCKS
        if mode:
            reps, blocks = args.reps or 60, 6
        fixed = np.unique(np.round(np.linspace(0, len(pg) - 1, 5)).astype(int)).tolist()
        res = stage_experiment(build, args.procs, reps, blocks, SEEDS[mode or "experiment"] + (100 if args.quick else 0), fixed)
        if "tables" in stages:
            stage_tables(build, res, G.Pmax, write=not mode)
    print(f"runtime {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
