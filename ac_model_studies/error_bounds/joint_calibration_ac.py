#!/usr/bin/env python3
"""One joint calibration for all generations of AC cascades of random depth, compared with a union bound over the generations (IEEE 118-bus system, AC
model, days 3 and 4, schedule without action).

Run:   python3 -I ac_model_studies/error_bounds/joint_calibration_ac.py [--procs 9] [--stage all|nested] [--quick|--repeat]
It needs dl/case118.m and the stored schedules of verified_actions.py (build/day_ac/) and random_accurate_runs_day4.py (build/day_ac_routing_day4/). The
runs are stored in build/day_ac_joint_calibration/, so a second call repeats the analysis alone. It writes
tables/ac_model_studies/day_ac_joint_calibration.dat (with the ending _nested for the stage nested) and prints every number. numpy and scipy only. --quick runs
day 2 with other seeds in build/day_ac_joint_calibration_quick/ and writes no table.

Question. joint_calibration.py showed on synthetic errors that one calibration over all generations of a cascade allows each generation a larger error than a
union bound over the generations. Does one joint calibration cover all generations of the cascades of the AC model, whose depth is random, and
does it give smaller predicted sets than a union bound?

Population. Inputs (forecast errors and initiating outages) are drawn from the model's own distribution, and the hour is drawn uniformly from the 24 hours
of both days. The AC model, its trip thresholds, and the schedule without action are those of verified_actions.py and random_accurate_runs_day4.py. The
loss is the larger one of the two collapse rules, and the generations are those of the run with this loss (the uniform rule in a tie). A cascade
belongs to the population if its loss exceeds 100 MWh and at least one branch trips after the initiating outage. F_k is the set of branches
that trip in generation k, and K is the number of generations. A branch that the local collapse rule opens is no trip and belongs to no F_k.
1,350,000 inputs are drawn, and all cascades of the population among them are used. About 12,000 are expected, since 1.2% of the stored direct runs of
the two days lose more than 100 MWh and three quarters of such runs had a trip on day 2.

Fast prediction. The DC cascade of dc_cascade_model.py for the same input, schedule, and initiating outage (load raised by the losses of the schedule, as in
verified_actions.py), with all trip thresholds multiplied by 1 - s, for s = 0, 0.025, ..., 0.9. The lines predicted by generation k at s are those that
have tripped in the first k generations of this DC cascade. The initiating outage is not counted in the size of a set.
Score. e_k is the smallest s on the grid at and beyond which the lines predicted by generation k include F_k, and e_k = 1 if there is none. The set at
s = 1 is the set of all lines in service after the initiating outage. Between two entries of the grid the set is that of the lower one, so the
set at every s >= e_k includes F_k.

Splits. The cascades are split at random into thirds (scale, calibration, test), 200 times. Error levels alpha = 0.10 (main case) and 0.02.
Scale rule, chosen on day 2. The scales sigma_k are the shares t_k with the smallest mean set, over the generations of the scale third, that leave at most
the share alpha of its cascades with a generation not covered. A search finds them. It starts with the set of all lines at every generation
and takes, again and again, the step of one t_k with the largest fall of the sizes for each newly missed cascade, until no step is left. The
last generation that at least 200 cascades of the scale third reach has its share in common with all later ones. No scale is below 0.025.
Joint calibration. q is the ceil((n + 1)(1 - alpha))-th smallest value of max over k <= K of e_k/sigma_k over the n cascades of the calibration third. The
set of generation k is that at s = q sigma_k.
Union bound. K_max is the smallest depth that at most 1% of the cascades of the scale third exceed. For every generation k <= K_max the set is that at the
quantile of e_k at the level 1 - alpha/K_max, the ceil((n_k + 1)(1 - alpha/K_max))-th smallest of the n_k values of the calibration cascades that
reach generation k, and the set of all lines if n_k is too small for this. Later generations have no set. The two methods are therefore compared
over the generations k <= K_max, and a generation without a set counts as not covered.
Output for both methods and for the prediction without calibration (s = 0): the share of the test cascades whose every generation is covered (F_k lies in its
set), the share of those with e_k <= q sigma_k at every generation, the mean size of the sets over the generations of the test cascades and by
generation, and the share of cascades covered by depth. Intervals are the middle 95% of the 200 splits. The splits share their cascades,
so these intervals describe one split and not the mean.

Preset rule, for alpha = 0.10. The joint calibration "holds" if it covers at least 89.5% of the test cascades on average and its mean set is at least 5% smaller
than that of the union bound, "partly" if it covers but its sets are not at least 5% smaller, and otherwise it "fails". Stated separately is
whether the mean error allowance at depth 4 is at least 1.25 times alpha/4. For this, the cascades of depth exactly 4 are split, scaled, and
calibrated alone (every generation has its own scale), and the allowance is the share of the test cascades with e_k > q sigma_k, divided by alpha/4
and averaged over the four generations.

Further comparisons, for description only. They do not change the outcome.
  - Scales from quantiles of e_k (50%, 75%, and 90%) in place of the rule above.
  - A union bound with the level alpha/E[K] at every generation k <= K_max, with the mean depth E[K] of the scale third. It suffices for a random depth.
  - A union bound with chosen levels. The same search as for the scales, with the misses of the generations added and not counted once for each cascade, gives a
    level for every generation from the scale third, and the levels, weighted with the share of the cascades that reach the generation, have the
    sum alpha. It shows how much of a gain comes from the free choice of the levels and how much from errors that the generations share.

Known before the script was stored. The results of all earlier scripts for days 3 and 4 had been read, among them the losses of the direct runs, the risks by hour,
and, for day 3, the number of generations of the failures near a risk of 1e-4 (median 3). No trips by generation had been compared with a DC
cascade, and no score had been computed for these days.
Tests on day 2 (--quick, 1,200,000 inputs, 12,754 cascades, mean depth 3.25). The generations and the lines lost of the DC cascades equal those of
dc_cascade_model.simulate at four values of s in 400 test inputs. The score is 1 for 4% of the cascades that reach generation 2 and for 17% to 40% of those that
reach a generation from 3 to 9, so at alpha = 0.10 every method gave the set of all lines from generation 3 on. The mean sets, over k <= K_max = 8, were as follows.
  alpha = 0.10: rule above 93.8 lines, quantiles of 50%, 75%, and 90% 95.0, 101.3, and 126.9; union bound 127.9, with alpha/E[K] 127.8, with chosen levels 93.5
  alpha = 0.02: rule above 127.9 lines, quantiles of 50%, 75%, and 90% 184.3, 128.0, and 127.9; union bound 128.1, with alpha/E[K] 128.0, with chosen levels 127.9
The rule above was chosen since it had the smallest mean sets at both levels. A first version pooled only the generations that fewer than 200 cascades reach.
At alpha = 0.02 it left 29% to 40% of the generations from the 8th on uncovered, which is the reason for the pooling above. The mean error allowance at
depth 4 was 0.88. On day 2 the gain of the joint calibration thus came from the free choice of the levels alone, and the scores of two generations
had no clear rank correlation at depth 4 (mean 0.01). A failure of the last statement of the preset rule was therefore expected on days 3 and 4.

What the test can show. The coverage of the joint calibration holds on average by the exchangeability of the cascades in the three thirds, so it tests the code and the
use of a whole cascade as the unit. The sizes of the sets are the open question. The coverage is an average over the population. It is not
guaranteed for every hour, outage, or depth, nor for another day or schedule.
Limits. One system, two days, one schedule for each hour, and one fast prediction, which leaves out voltages and reactive flows. The forecast errors are taken as
known for the prediction. Both models are prototypes that have not been compared with real cascades.
Seeds: 20261421 (inputs), 20261422 (splits), 20261423 (--quick).

Stage nested, ADDED AFTER THE RESULTS OF THE STAGE all FOR DAYS 3 AND 4 HAD BEEN READ. It makes no run of a cascade model and changes no setting and no result of
the stage all. There, both methods gave the set of all lines from generation 3 on, since e_k = 1 in 13% to 34% of the cascades that reach generations 3
to 7. The form of the sets is one cause. At low thresholds many lines trip at once, the network falls apart, and some lines that trip at a
higher threshold carry little flow, so the lines predicted at s are not contained in those at a larger s. In this stage the set of generation k at s
holds every line that trips in the first k generations of the DC cascade at any share s' <= s of the grid, so the sets grow with s. The score
is again the smallest s at and beyond which the set includes F_k. The scale rule, the calibrations, the comparisons, the splits, and their seeds
are unchanged, and the preset rule is applied for description only.
The form was chosen on the stored cascades of day 2. There, e_k = 1 at some generation in 0.5% of the cascades in place of 24%, and the mean sets at
alpha = 0.10 had 18.1 lines with the joint calibration, 57.2 with the union bound, 31.0 with alpha/E[K], and 23.1 with chosen levels (66.7, 123.5, 107.9,
and 82.8 at alpha = 0.02). The mean error allowance at depth 4 was 1.06. The stage was stored before its first run on the cascades of days 3 and 4.

Repetition with new inputs (--repeat), ADDED AFTER THE RESULTS OF BOTH STAGES HAD BEEN READ and stored before its run. It repeats both stages with 1,350,000 new
inputs of days 3 and 4 and new splits (seeds plus 1,000) in build/day_ac_joint_calibration_repeat/ and writes no table. No setting differs. It shows how far
the numbers depend on the one set of cascades, and its cascades played no part in the addition of the stage nested. It also prints the mean set of
the joint calibration relative to that of the union bound with chosen levels, split by split.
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
import random_accurate_runs_day4  # noqa: F401  (sets the profile of day 4 in stratified_sampling_day.PROFILE)

S = np.append(np.round(0.025 * np.arange(37), 3), 1.0)                # shares s of the grid; the last entry stands for the set of all lines
NS = len(S) - 1
L_MIN = 100.0                                                        # smallest loss of the population (MWh)
NEVER, OPENED = 255, 254                                             # lines that do not trip, lines opened by the local collapse rule
DAYS, N_INPUT, N_QUICK, N_TASK = (3, 4), 1350000, 1200000, 2000       # days of the study, inputs, inputs of --quick, inputs of one task
ALPHA, N_SPLIT, N_POOL, DEPTH = (0.10, 0.02), 200, 200, 4             # error levels, random splits, smallest number of cascades for a scale, fixed depth
LEVELS, N_LOW = (0.5, 0.75, 0.9), 5                                   # quantile rules for the scale, for comparison; see least_sets
SEEDS = dict(inputs=20261421, splits=20261422, quick=20261423)
W = None                                                             # models of a worker, by day


class Traced(A.Grid):
    """AC model that records the branches above their trip threshold at every test for trips."""
    trips = None

    def flows(self, st, ins, on):
        Sf, St = super().flows(st, ins, on)
        if self.trips is not None:
            self.trips.append(np.maximum(np.abs(Sf), np.abs(St)) / self.rate > 1.0)
        return Sf, St


def start(schedules):
    global W
    A.Grid, W = Traced, {}
    for d in sorted({k[0] for k in schedules}):
        W[d] = A.Worker(d, {k[1:]: v for k, v in schedules.items() if k[0] == d})
    first = W[min(W)]                                                 # the days share the network and the trip thresholds
    for w in W.values():
        w.ac, w.g.topo_cache = first.ac, first.g.topo_cache


# ------------------------------------------------------------------ runs
def ac_run(w, st, Pl, Ql, Ps, o, local):
    """One AC run: loss, number of generations, and the generation in which every branch trips (0 for the initiating outage)."""
    w.ac.trips = []
    r = w.ac.run(st, Pl, Ql, Ps, o, factor=1.0, local=local)
    T = [t for t in w.ac.trips if t.any()]
    w.ac.trips = None
    g = np.full(w.g.nl, NEVER, np.uint8)
    g[o] = 0
    for k, t in enumerate(T):
        g[t] = k + 1
    if len(T) != r["ngen"] or (g != NEVER).sum() + r["open"] != r["nlost"]:
        raise RuntimeError("the recorded trips differ from those of the run")
    return (r["ens"] if np.isfinite(r["ens"]) else np.inf), r["ngen"], g, r


def dc_generations(g, h, s, U, out):
    """Generation in which every line trips in the DC cascade of dc_cascade_model.py, for the thresholds (1 - s) times the trip thresholds, with s
    on the grid S[:-1] (rows). The load is raised by the losses of the schedule, as in verified_actions.py."""
    n = NS
    mL, mS = g.errors(U[None, :], float(c118.LAMBDA_H[h]))
    Pl = np.tile((1.0 + s["share"]) * g.Pload[h] * mL[0, g.zone], (n, 1))
    Ps = np.tile(g.Psol[h] * mS[0, np.maximum(g.solar_zone_index, 0)], (n, 1))
    Pg, comm = np.tile(s["pg"], (n, 1)), s["pg"] > 1e-6
    off = np.tile(out, (n, 1))
    G = np.where(off, 0, NEVER).astype(np.uint8)
    limit = (1.0 - S[:-1])[:, None] * g.rating
    active = np.arange(n)
    for k in range(1, c118.MAX_GEN + 1):
        _, inv = np.unique(np.packbits(off[active], axis=1), axis=0, return_inverse=True)
        o = np.argsort(inv, kind="stable")
        alive = []
        for sel in np.split(active[o], np.flatnonzero(np.diff(inv[o])) + 1):
            ins, labels, K, keep, Binv = g.topology(off[sel[0]])
            Pgs, Pls, Pss = Pg[sel], Pl[sel], Ps[sel]
            g.balance(labels, K, Pgs, Pls, Pss, comm)
            Pg[sel], Pl[sel], Ps[sel] = Pgs, Pls, Pss
            trips = np.abs(g.flows(ins, keep, Binv, Pgs @ g.Cg - Pls + Pss)) > limit[sel]
            a = trips.any(1)
            off[sel] |= trips
            x = G[sel]; x[trips] = k; G[sel] = x
            alive.append(sel[a])
        active = np.concatenate(alive)
        if not active.size:
            break
    return G


def collect(a):
    """One block of inputs: AC runs of all inputs, and the DC cascades of those that belong to the population."""
    seed, b, n, cells = a
    rng, t0, rows, t_dc, n_loss = np.random.default_rng([seed, b]), time.process_time(), [], 0.0, 0
    g0 = W[cells[0][0]].g
    c, U = rng.integers(len(cells), size=n), rng.standard_normal((n, g0.udim))
    out = g0.initiating(U)[0]
    for j in np.unique(c):
        d, h = cells[j]
        w, i = W[d], np.flatnonzero(c == j)
        st = w.state(h, 0)
        Pl, Ql, Ps = w.inputs(h, U[i])
        for m, q in enumerate(i):
            o = np.flatnonzero(out[q])
            R = [ac_run(w, st, Pl[m], Ql[m], Ps[m], o, False)]
            if R[0][3]["collapse"]:
                R.append(ac_run(w, st, Pl[m], Ql[m], Ps[m], o, True))
            x = int(np.argmax([r[0] for r in R]))
            loss, K, gen, r = R[x]
            if not loss > L_MIN:
                continue
            n_loss += 1
            if K == 0:
                continue
            t1 = time.process_time()
            D = dc_generations(w.g, h, w.sched[h, 0], U[q], out[q])
            t_dc += time.process_time() - t1
            rows.append(dict(d=d, h=h, at=int(b * n + q), loss=loss, rule=x, K=K, gen=gen, dc=D, collapse=R[0][3]["collapse"] > 0, opened=r["open"],
                             capped=r["capped"]))
    return b, n, n_loss, rows, time.process_time() - t0 - t_dc, t_dc


# ------------------------------------------------------------------ scores
def scores(r):
    """Scores e_k, coverage at every s, and sizes of the predicted sets, for the generations k = 1, ..., K of one cascade."""
    K = r["K"]
    e, cov, size = np.zeros(K), np.ones((K, NS + 1), bool), np.zeros((K, NS + 1), np.uint8)
    for k in range(1, K + 1):
        c = cov[k - 1, :-1] = (r["dc"][:, r["gen"] == k] <= k).all(1)
        bad = np.flatnonzero(~c)
        e[k - 1] = S[bad[-1] + 1] if bad.size else 0.0
        size[k - 1, :-1] = ((r["dc"] > 0) & (r["dc"] <= k)).sum(1)
    size[:, -1] = (r["gen"] != 0).sum()                               # all lines that are in service after the initiating outage
    return e, cov, size

def nested(r):
    """Stage nested: the earliest generation in which every line trips over all shares up to s, in place of the generation at s alone."""
    return dict(r, dc=np.minimum.accumulate(r["dc"], 0))


# ------------------------------------------------------------------ calibration
def arrays(R):
    """Depth of every cascade, and by cascade and generation the index of the score on the grid S (-1 beyond the depth), the coverage at every entry of
    S, and the size of the predicted set."""
    n, KM = len(R), max(r["K"] for r in R)
    K = np.array([r["K"] for r in R])
    e, cov, size = np.full((n, KM), -1), np.ones((n, KM, NS + 1), bool), np.zeros((n, KM, NS + 1), np.int16)
    for i, r in enumerate(R):
        a, cov[i, :r["K"]], size[i, :r["K"]] = scores(r)
        e[i, :r["K"]] = at_share(a)
    return K, e, cov, size


def at_share(t):
    """Index of the largest entry of S that is at most t (the last one, the set of all lines, for t of 1 or more)."""
    return np.minimum(np.searchsorted(S, np.asarray(t, float) + 1e-9, side="right") - 1, NS)


def order_value(v, level):
    """The ceil((n + 1) level)-th smallest of the n values v, infinite if n is too small."""
    m = max(int(np.ceil((v.size + 1) * level - 1e-9)), 1)
    return float(np.sort(v)[m - 1]) if m <= v.size else np.inf


def groups(K, KM):
    """Generations that share a scale. The last generation that at least N_POOL cascades reach has its scale in common with all later ones, and every
    earlier one has its own. If all cascades have the same depth, every generation has its own."""
    k0 = KM - 1 if K.min() == KM else max(sum((K > k).sum() >= N_POOL for k in range(KM)) - 1, 0)
    return [[k] for k in range(k0)] + [list(range(k0, KM))]


def quantile_scale(e, K, level):
    """Scale rule for comparison: the quantile of the scores at the given level in every group."""
    s = np.ones(e.shape[1])
    for g in groups(K, e.shape[1]):
        v = np.concatenate([e[K > k, k] for k in g])
        if v.size:
            s[g] = S[np.sort(v)[int(np.ceil(level * v.size)) - 1]]
    return np.maximum(s, S[1])


def least_sets(e, K, size, alpha, add=False):
    """Chosen scale rule: the shares t_k with the smallest mean set that leave at most the share alpha of the cascades with a missed generation. The search
    starts from the set of all lines at every generation, and the step with the largest fall of the sizes for each newly missed cascade comes
    first, until no step is left. With add, the misses of the generations are added, at least N_LOW for every set that is not the set of all lines."""
    G = groups(K, e.shape[1])
    x = np.stack([e[:, g].max(1) for g in G], 1)
    z = np.stack([size[:, g].sum((0, 1), dtype=np.int64) for g in G])
    left, j, seen = int(np.floor(alpha * len(K) + 1e-9)), np.full(len(G), NS), np.zeros(len(K), bool)
    while True:
        best = None
        for q, g in enumerate(G):
            v = e[:, g][K[:, None] > np.array(g)] if add else x[~seen, q]
            above = np.bincount(np.maximum(v, 0), minlength=NS + 1)[::-1].cumsum()[::-1]      # number of scores at or above every entry
            above = np.maximum(above, N_LOW) if add else above
            for i in range(j[q]):
                new = above[i + 1] - (above[j[q] + 1] if add and j[q] < NS else 0)
                fall = z[q, j[q]] - z[q, i]
                if new <= left and fall > 0 and (best is None or fall / (new + 1e-3) > best[0]):
                    best = (fall / (new + 1e-3), q, i, new)
        if best is None:
            break
        _, q, i, new = best
        j[q], left, seen = i, left - new, seen | (x[:, q] > i)
    t = np.ones(e.shape[1])
    for q, g in enumerate(G):
        t[g] = S[j[q]]
    return np.maximum(t, S[1])


def joint(e, K, scale, alpha):
    """Joint calibration: the factor q and the index of the set of every generation."""
    live = K[:, None] > np.arange(e.shape[1])
    q = order_value(np.where(live, S[np.maximum(e, 0)] / scale, 0.0).max(1), 1.0 - alpha)
    return q, at_share(np.minimum(q * scale, 1.0))


def union(e, K, levels):
    """Union bound: for every generation the order value of its own scores at its level; -1 (no set) beyond the last level."""
    j = np.full(e.shape[1], -1)
    for k, a in enumerate(levels):
        v = e[K > k, k]
        x = order_value(v, 1.0 - a)
        j[k] = int(x) if np.isfinite(x) else NS
    return j


def chosen_levels(e, K, size, alpha):
    """Levels of the union bound with chosen levels: the share of the generations of every group that least_sets leaves uncovered if the misses are
    added (0 for the set of all lines), scaled so that the levels, weighted with the share of the cascades that reach k, have the sum alpha."""
    t, n = least_sets(e, K, size, alpha, add=True), np.array([(K > k).sum() for k in range(e.shape[1])])
    a = np.zeros(e.shape[1])
    for g in groups(K, e.shape[1]):
        if t[g[0]] < 1.0:
            a[g] = max(sum((e[K > k, k] > at_share(t[k])).sum() for k in g), N_LOW) / max(n[g].sum(), N_LOW)
    return np.minimum(a * alpha / max((a * n).sum() / len(K), 1e-12), 1.0)


def measure(j, D, kmax):
    """Share of the cascades with all generations covered, and sizes of the sets. Generations without a set (j = -1) count as not covered."""
    K, e, cov, size = D
    k = np.arange(e.shape[1])
    live = K[:, None] > k
    ok, z = cov[:, k, j] & (j >= 0), np.where(j >= 0, size[:, k, j], 0)
    use, n = live & (k < kmax), np.maximum(live.sum(0), 1)
    low, covered = (e > j) & live, (ok | ~live).all(1)
    return dict(all=covered.mean(), depth=np.array([covered[K == q + 1].mean() if (K == q + 1).any() else np.nan for q in k]),
                upto=(ok | ~use).all(1).mean(), score=(~low).all(1).mean(), size=z[use].mean(), size_all=z[live].mean(),
                full=(j == NS)[np.nonzero(use)[1]].mean(), by=np.where(live.any(0), (z * live).sum(0) / n, np.nan),
                miss=np.where(live.any(0), (~ok & live).sum(0) / n, np.nan), miss_score=np.where(live.any(0), low.sum(0) / n, np.nan), j=j)


def one_split(D, alpha, rng, fixed=None):
    """One random split into thirds (scale, calibration, test). fixed: a depth shared by all cascades (levels alpha/fixed for the union bound)."""
    a, b, c = np.array_split(rng.permutation(len(D[0])), 3)
    (Ka, ea, _, za), (Kb, eb, _, _), T = (tuple(x[i] for x in D) for i in (a, b, c))
    KM = ea.shape[1]
    kmax = fixed or next(k for k in range(1, KM + 1) if (Ka > k).mean() <= 0.01)
    out = dict(kmax=kmax)
    for name, scale in [("joint", least_sets(ea, Ka, za, alpha))] + [(f"joint, quantile {p:g}", quantile_scale(ea, Ka, p)) for p in LEVELS]:
        q, j = joint(eb, Kb, scale, alpha)
        out[name] = dict(measure(j, T, kmax), q=q, scale=scale)
    out["union"] = measure(union(eb, Kb, np.full(kmax, alpha / kmax)), T, kmax)
    out["union, alpha/E[K]"] = measure(union(eb, Kb, np.full(kmax, alpha / Ka.mean())), T, kmax)
    out["union, chosen levels"] = measure(union(eb, Kb, chosen_levels(ea, Ka, za, alpha)), T, kmax)
    out["no calibration"] = measure(np.zeros(KM, int), T, kmax)
    return out


# ------------------------------------------------------------------ report
def ci(x, f="{:.1f}"):
    return (f + " [" + f + ", " + f + "]").format(np.mean(x), *np.quantile(x, [0.025, 0.975]))


def mean(x):
    """Mean of the finite values (nan if there is none)."""
    x = np.asarray(x, float)
    return x[np.isfinite(x)].mean() if np.isfinite(x).any() else np.nan


def report(R, n_input, n_loss, seed, table, say, pairs=False):
    D = K, e, cov, size = arrays(R)
    n, KM = e.shape
    say(f"{n_input:,} inputs, {n_loss:,} with a loss above {L_MIN:.0f} MWh, {n:,} of them with a trip after the initiating outage (population, "
        f"{100 * n / n_input:.2f}% of the inputs); by day " + ", ".join(f"day {d}: {sum(r['d'] == d for r in R):,}" for d in sorted({r['d'] for r in R})))
    say("loss in MWh, quantiles 10%, 50%, 90%: " + ", ".join(f"{v:.0f}" for v in np.quantile([min(r["loss"], 1e6) for r in R], [0.1, 0.5, 0.9]))
        + f"; above 500 MWh {100 * np.mean([r['loss'] > 500 for r in R]):.1f}%; with a voltage collapse {100 * np.mean([r['collapse'] for r in R]):.1f}%, run of the "
        f"local rule used {100 * np.mean([r['rule'] for r in R]):.1f}%; with lines opened by this rule {100 * np.mean([r['opened'] > 0 for r in R]):.1f}%; stopped after 20 "
        f"generations {sum(r['capped'] for r in R)}; two initiating outages {100 * np.mean([(r['gen'] == 0).sum() == 2 for r in R]):.1f}%")
    say("depth K, number of cascades: " + ", ".join(f"{k}: {(K == k).sum()}" for k in range(1, KM + 1)) + f"; mean {K.mean():.2f}, median {np.median(K):.0f}")
    say("-" * 100)
    say("Scores by generation k: cascades that reach k, mean number of branches in F_k, share covered without calibration (s = 0), shares with e_k = 0 and e_k = 1, "
        "quantiles 50%, 75%, 90%, 95% of e_k, mean size of the predicted set at s = 0, 0.25, 0.5, 0.75, 0.9")
    for k in range(KM):
        i = np.flatnonzero(K > k)
        say(f"  {k + 1:2d}  {i.size:6d}  {np.mean([(R[q]['gen'] == k + 1).sum() for q in i]):5.1f}  {100 * cov[i, k, 0].mean():5.1f}%  {100 * (e[i, k] == 0).mean():5.1f}%  "
            f"{100 * (e[i, k] == NS).mean():5.1f}%   " + " ".join(f"{v:.3f}" for v in S[np.quantile(e[i, k], [0.5, 0.75, 0.9, 0.95], method='higher')]) + "   "
            + " ".join(f"{v:.1f}" for v in size[i, k][:, [0, 10, 20, 30, 36]].mean(0)))
    say(f"e_k = 1 in {100 * (e[K[:, None] > np.arange(KM)] == NS).mean():.1f}% of all generations; cascades with e_k = 1 at some generation {100 * (e == NS).any(1).mean():.1f}%")
    rows, first = [], None
    for alpha in ALPHA:
        X = [one_split(D, alpha, np.random.default_rng([*seed, r])) for r in range(N_SPLIT)]
        get = lambda name, f: np.array([x[name][f] for x in X])
        say("-" * 100)
        say(f"alpha = {alpha:g}; {N_SPLIT} random splits into thirds; mean over the splits [middle 95% of the splits]; K_max of the union bound "
            + ", ".join(f"{k} in {c}" for k, c in zip(*np.unique([x["kmax"] for x in X], return_counts=True))) + " splits")
        say("  method: cascades with all generations covered in %; the same up to K_max; share by the scores e_k <= q sigma_k; mean size of the predicted sets up to K_max; "
            "relative to the union bound; over all generations; share of the generations up to K_max whose set is the set of all lines")
        u = get("union", "size")
        for name in X[0]:
            if name == "kmax":
                continue
            m = {f: get(name, f) for f in ("all", "upto", "score", "size", "size_all", "full")}
            say(f"  {name:22s} {ci(100 * m['all'])}; {ci(100 * m['upto'])}; {ci(100 * m['score'])}; {ci(m['size'])}; {ci(100 * (m['size'] / u - 1), '{:+.1f}')}%; "
                f"{np.mean(m['size_all']):.1f}; {100 * np.mean(m['full']):.0f}%" + (f"; q {ci(get(name, 'q'), '{:.2f}')}" if "q" in X[0][name] else ""))
        if pairs:
            v = get("union, chosen levels", "size")
            say(f"  mean set of the joint calibration relative to the union bound with chosen levels {ci(100 * (get('joint', 'size') / v - 1), '{:+.1f}')}%, smaller in "
                f"{100 * (get('joint', 'size') < v).mean():.0f}% of the splits")
        say("  by generation: mean share s and mean size of the set, joint calibration | union bound | union bound with chosen levels; size without calibration; "
            "generations not covered in %, joint | union | without calibration")
        for k in range(KM):
            s = {m: mean([S[x[m]["j"][k]] if x[m]["j"][k] >= 0 else np.nan for x in X]) for m in ("joint", "union", "union, chosen levels")}
            b = {m: mean([x[m]["by"][k] if x[m]["j"][k] >= 0 else np.nan for x in X]) for m in ("joint", "union", "union, chosen levels", "no calibration")}
            w = {m: 100 * mean([x[m]["miss"][k] for x in X]) for m in ("joint", "union", "no calibration")}
            say(f"  {k + 1:2d}  {s['joint']:.3f} {b['joint']:6.1f} | " + (f"{s['union']:.3f} {b['union']:6.1f}" if b["union"] == b["union"] else "      no set")
                + f" | {s['union, chosen levels']:.3f} {b['union, chosen levels']:6.1f}; {b['no calibration']:5.1f};  {w['joint']:.2f} | {w['union']:.2f} | {w['no calibration']:.1f}")
            rows.append([alpha, k + 1, int((K > k).sum()), (e[K > k, k] == NS).mean(), s["joint"], s["union"], s["union, chosen levels"], b["joint"], b["union"],
                         b["union, chosen levels"], b["no calibration"], w["joint"] / 100, w["union"] / 100, w["no calibration"] / 100])
        say("  cascades with all generations covered in %, by depth K = 1, 2, ...: " + "; ".join(
            f"{m} " + " ".join(f"{100 * mean([x[m]['depth'][k] for x in X]):.0f}" for k in range(KM)) for m in ("joint", "union", "no calibration")))
        if first is None:
            c, z = get("joint", "all").mean(), 1 - get("joint", "size").mean() / u.mean()
            first = "holds" if c >= 0.895 and z >= 0.05 else "partly" if c >= 0.895 else "fails"
            say(f"  PRESET RULE: coverage {100 * c:.2f}% (at least 89.5% required), mean set {100 * z:.1f}% smaller than that of the union bound (at least 5% required): {first}")
    say("-" * 100)
    i = K == DEPTH
    D4 = K[i], e[i][:, :DEPTH], cov[i][:, :DEPTH], size[i][:, :DEPTH]
    live = [stats.spearmanr(D4[1][:, a], D4[1][:, b])[0] for a in range(DEPTH) for b in range(a)]
    say(f"cascades of depth exactly {DEPTH}: {i.sum()}; e_k = 1 by generation " + ", ".join(f"{100 * v:.1f}%" for v in (D4[1] == NS).mean(0))
        + f", at some generation {100 * (D4[1] == NS).any(1).mean():.1f}%; rank correlation of the scores of two generations {min(live):.2f} to {max(live):.2f}, mean {np.mean(live):.2f}")
    for alpha in ALPHA:
        X = [one_split(D4, alpha, np.random.default_rng([*seed, N_SPLIT + r]), DEPTH) for r in range(N_SPLIT)]
        say(f"  alpha = {alpha:g}: error of each generation (share with e_k > q sigma_k) divided by alpha/{DEPTH}, generations 1 to {DEPTH}, and their mean [middle 95% of the splits]; "
            "the same mean for the sets themselves; cascades with all generations covered in %; mean size of the sets; mean s by generation")
        for name in X[0]:
            if name in ("kmax", "no calibration", "union, alpha/E[K]"):
                continue
            g, w = (np.array([x[name][f] for x in X]) / (alpha / DEPTH) for f in ("miss_score", "miss"))
            say(f"    {name:22s} " + ", ".join(f"{v:.2f}" for v in g.mean(0)) + f"; mean {ci(g.mean(1), '{:.2f}')}; {w.mean():.2f}; {ci([100 * x[name]['all'] for x in X])}; "
                f"{np.mean([x[name]['size'] for x in X]):.1f}; " + ", ".join(f"{v:.3f}" for v in np.mean([S[x[name]["j"]] for x in X], 0)))
            if name == "joint" and alpha == ALPHA[0]:
                v = g.mean()
        if alpha == ALPHA[0]:
            say(f"    mean error allowance at depth {DEPTH}, joint calibration: {v:.2f} times alpha/{DEPTH}, " + ("at least 1.25" if v >= 1.25 else "below 1.25"))
    if table:
        gd.write_table(folders.table("ac_model_studies", table), ["alpha", "k", "cascades", "share_e1", "s_joint", "s_union", "s_union_chosen", "size_joint",
                       "size_union", "size_union_chosen", "size_uncalibrated", "miss_joint", "miss_union", "miss_uncalibrated"], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=9)
    ap.add_argument("--stage", default="all", choices=["all", "nested"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeat", action="store_true")
    args = ap.parse_args()
    t0, ctx, say = time.time(), get_context("spawn"), lambda t: print(t, flush=True)
    days, n = ((2,), N_QUICK) if args.quick else (DAYS, N_INPUT)
    seed, split = (SEEDS["quick"], (SEEDS["quick"], 1, 1)) if args.quick else (SEEDS["inputs"], (SEEDS["splits"],))
    if args.repeat:
        seed, split = seed + 1000, (split[0] + 1000, *split[1:])
    build = os.path.join(HERE, "build", "day_ac_joint_calibration" + ("_quick" if args.quick else "") + ("_repeat" if args.repeat else ""))
    os.makedirs(build, exist_ok=True)
    path = os.path.join(build, "runs.pkl")
    say("=" * 100)
    say(f"One calibration for all generations of the AC cascades, day {' and '.join(map(str, days))}" + (" (TEST OF THE CODE AND CHOICE OF THE SCALE RULE)" if args.quick else "")
        + (" (REPETITION WITH NEW INPUTS)" if args.repeat else ""))
    if not os.path.exists(path):
        if args.quick:
            with ctx.Pool(args.procs, A._init, (2, {})) as pool:
                sched = {(2, h, k): v for h, k, v in pool.imap_unordered(A.schedule_task, [(h, 0) for h in range(24)])}
        else:
            old = {3: gd.load(os.path.join(HERE, "build", "day_ac", "schedules.pkl")), 4: gd.load(os.path.join(HERE, "build", "day_ac_routing_day4", "schedules.pkl"))}
            sched = {(d, h, 0): old[d][h, 0] for d in days for h in range(24)}
        cells = [(d, h) for d in days for h in range(24)]
        rows, loss, sec = [], 0, np.zeros(2)
        with ctx.Pool(args.procs, start, (sched,)) as pool:
            for b, _, m, r, s, t in pool.imap_unordered(collect, [(seed, b, N_TASK, cells) for b in range(n // N_TASK)]):
                rows += r; loss += m; sec += [s, t]
        rows.sort(key=lambda r: r["at"])
        gd.store(path, (rows, loss, sec))
        say(f"runs stored, {time.time() - t0:.0f} s")
    rows, loss, sec = gd.load(path)
    say(f"processor time: AC runs {sec[0]:.0f} s ({1e3 * sec[0] / n:.2f} ms for each input), DC cascades at {NS} thresholds {sec[1]:.0f} s ({1e3 * sec[1] / len(rows):.0f} ms for each cascade)")
    table = "day_ac_joint_calibration" + ("_nested" if args.stage == "nested" else "") + ".dat"
    if args.stage == "nested":
        say("STAGE nested (added after the results of days 3 and 4 had been read): the set at s holds the lines that trip at any share up to s; the preset rule is "
            "applied for description only")
        rows = [nested(r) for r in rows]
        x = [[((r["gen"] > 0) & (r["gen"] <= k)).sum() for k in range(1, r["K"] + 1)] for r in rows]
        say(f"branches that trip in the first k generations of the AC cascade, mean over all generations {np.mean(np.concatenate(x)):.1f}; by generation "
            + " ".join(f"{np.mean([v[k] for v in x if len(v) > k]):.1f}" for k in range(max(map(len, x)))))
    report(rows, n, loss, split, None if args.quick or args.repeat else table, say, args.repeat)
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
