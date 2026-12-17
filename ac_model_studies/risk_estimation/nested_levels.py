#!/usr/bin/env python3
"""Several nested levels of a learned score for hourly risks from about 5e-3 down to 1e-6 (IEEE 118-bus system, AC cascade model, days 3 and 4).

Run:   python3 -I ac_model_studies/risk_estimation/nested_levels.py [--stage run|direct|tables|all] [--day 3|4] [--procs 24]
It needs dl/case118.m, both scores in cascade_models/ (schedule_score_first.npz and schedule_score_second.npz from nested_levels_training.py), and the
stored stages of the scripts that made the schedules and the direct runs (those that n1_dispatch_double_outages.py names, and its own). The stages run
and direct (together: all) are made for each day, the stage tables for both days together. Results are stored in build/nested_levels/day<d>/, and
tables writes tables/ac_model_studies/day34_ac_nested_levels.dat. --hours and --kinds choose some hours and schedules, --reps another number of
estimates, --name another folder, and --models other scores. numpy and scipy only.

Question. The estimators of random_accurate_runs.py and random_accurate_runs_adaptive.py draw their inputs directly, so the number of fast runs grows like one over
the risk. Subset simulation replaces these draws by nested levels of a score, and theory says that a risk ten times smaller then needs about one more level and not
ten times as many runs. Does this hold for cascades of the AC model, whose initiating outages are discrete and whose risk can rest on a few pairs of outages? How
many accurate runs and how much processor time does an estimate with a coefficient of variation of 10% need when the risk falls from 1e-3 to 1e-5 and below?

Risks. Pr(ENS > 500 MWh), larger loss of the two collapse rules, at every hour of days 3 and 4 for six schedules, together 288 hourly risks: least-cost dispatch
without action, AC N-1 secure dispatch, dispatch with limits after pairs of outages at a common bus (B), the verified actions, and dispatch with limits after all pairs
of outages at the forecast (F) and at three net-load levels (S). Their means in the stored direct runs lie between 1.9e-3 and 1.0e-5.

Method
1. Screening of a schedule, once for all its estimates. A first score (24 features of the fast DC model and five of the outages) ranks all 17,392 families of
   initiating outages by its mean over 64 (pairs: 6) random errors. The 1,500 first ones get 32 further errors and three AC runs, one at the forecast and two at the
   errors with the largest first score. Their losses and the first score of an input against that at the forecast and at the worst error are further features of the second
   score. This is the usual contingency screening, with the score in place of a list.
2. Initiating outages are drawn from q = 0.3 mu + 0.7 c mu sqrt(mean second score), and every input has the weight mu/q.
3. A pilot of 9,000 and then 3,000 particles in each level sets the thresholds of the second score (level probability 0.1, until the mean score of a level is at
   least 0.1), the proposals for the families, and the constant a of step 5. It makes no accurate run.
4. The main run uses 32,000 inputs in the first level and 8,000 particles with 3 sweeps in each further level, at the preset thresholds of the pilot. The moves keep
   the input distribution given that the score stays above the threshold, so the product of the level shares is unbiased.
5. An input with the score s goes to the AC model with the probability min(1, a P_l w sqrt(s)), P_l the probability of its level and w its weight, and its outcome is
   divided by this probability. The constant a lets this choice add a relative variance of 0.005 according to the scores. Inputs with a score of at most 0.001
   get no accurate run, so the estimate leaves out the failures there (missed share chi).
All estimates of a risk are independent, with 10 for the first three schedules and 20 for the last three, whose verification is rehearsed.

Known before this script was stored. All stored direct results of these schedules on days 3 and 4 were known, among them the risk at every hour. The method, its
settings, and both scores come from days 1 and 2 only (schedules without action, N-1, B, F, and S; no verified actions). The scores were trained with 434,688 AC runs
and the 1,080,000 AC runs of the screening of the 240 schedules of these days. No score and no estimate had been calculated for days 3 and 4. On day 2, several versions
had been compared. Earlier ones failed at risks near 1e-5, since pairs of outages were hardly drawn from mu, and since the fast model missed pairs that fail at the
forecast or at moderate errors. The last version, with a second score trained on day 1 only, gave sums of 0.92 (standard error 0.08) and 1.02 (0.12) times the direct
ones for F and S on day 2, and coefficients of variation of 0.13 (root mean square over the hours).

Reference. The stored direct runs of every hour, 1,000,000 for the least-cost dispatch, 400,000 for N-1 dispatch, and the first 500,000 for the others, numbers that do not
depend on the outcomes. Their failures (for the least-cost dispatch those of the first 100,000 runs) are drawn again from their seeds and scored.

Rules for the outcome, set in advance
A. Agreement. For each of the 12 pairs of a day and a schedule, the sum of the 24 estimated risks is compared with the direct one. "No difference found" if the
   sum of the 12 squared z-values has a chi-square probability above 1%.
B. Effort. The accurate runs for a coefficient of variation of 10% are the squared coefficient of variation of the estimates over 0.01 times the accurate runs of one
   estimate, plus the 4,500 of the screening. The slope of their logarithm on that of one over the risk is 1 for direct sampling. The runs "hardly depend on the risk" if
   its 95% upper limit (2,000 resamples of the risks) lies below 0.25, and "grow more slowly than the square root of one over the risk" if it lies below 0.5. For
   comparison, a growth with the squared logarithm of the risk, as theory gives for independent draws, has a slope of about 0.22 between 1e-3 and 1e-5.
C. Missed share. "Holds" if the upper 95% limit of the share of the direct failures with a score of at most 0.001, all schedules pooled, lies below the declared 10%.
D. Rehearsal of a verification. The estimates of an hour are read one after another by a test that is valid at any stopping time, with the declared relative variance
   0.05, the declared missed share 10%, and the level of the direct verification (0.025/24/2). It shows Pr(ENS > 500 MWh) <= 1e-4 as soon as the test rejects
   1e-4 (1 - 0.10). "Wrong" if it does so at an hour whose direct runs lie above the limit (95% interval).
The gains in accurate runs and processor time are given by classes of the risk without a rule. Single hours are no results of their own.

Limits. One test system, two test days, assumed trip thresholds and outage probabilities (one or two outages in half of the runs), and an AC model that has not been
compared with real cascades. The coefficient of variation is that of 10 or 20 estimates and covers no error of the model and no missed share. The same screening serves
all estimates of a risk. Six schedules share the loads and solar output of an hour, so the 288 risks are not independent.

Changes after the runs. The program was stored before its runs on days 3 and 4. This version reads the scores from npz files with numpy in place of scikit-learn
and takes its paths from the place of the file. The method, the settings, the seeds, and the rules are those of the stored version. The count of the training runs
(N_TRAIN) is also the stored one. It leaves out 71,440 runs that helped only to choose the inputs of other training runs (nested_levels_supplement.py, part 5).
Two details are missing above. Step 2 adds 1e-6 to the mean second score, and in the comparison on day 2, only the second score was trained on day 1 alone, while
the first one had been trained on both days.
Seeds: 20261700 (screening), 20261701 (estimates), 20261702 (levels of the earlier classifiers), 20261703 (resamples).
"""
import os, sys, time, argparse, warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, ROOT)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
from scipy.special import expit
import stratified_sampling_day as gd
import verified_actions as A
import random_accurate_runs as R
import n1_dispatch_double_outages as D
warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ settings, chosen on days 1 and 2
ELL = 500.0                                                           # MWh, the larger loss of the two collapse rules
KINDS = (0, "n1", "B", "act", "F", "S")                               # schedules, in the order of NAMES below
REPS = {0: 10, "n1": 10, "B": 10, "act": 20, "F": 20, "S": 20}        # independent estimates of every hourly risk
# Screening: families with AC runs, their AC runs besides the one at the forecast, errors for every family with at most one outage, for every pair, and
# for the families with AC runs, and the width of the errors
N_AC, N_BAD, K1, K2, K3, WIDE = 1500, 2, 64, 6, 32, 1.2
C1, N_PILOT, SW_PILOT, N_LEVELS = 0.3, 3000, 3, 12                    # share of the input distribution in q, particles and sweeps of the pilot, largest number of levels
# Probability of a level, predicted share of failures at which the last level is reached, score below which no accurate run is made
P0, TOP, S_LOW = 0.1, 0.1, 1e-3
# Inputs of the first level, particles, sweeps, share of proposals from the pilot's list, relative variance allowed for the choice of the accurate runs
N0, N, SWEEPS, P_IND, V_AC = 32000, 8000, 3, 0.6, 0.005
# Limit of the rehearsal, declared relative variance of one estimate, declared missed share, level for one hour (first attempt)
EPS, V, CHI, LEVEL = 1e-4, 0.05, 0.10, 0.025 / 24 / 2
N_REF = {0: 100000, "n1": 400000, "act": 500000, "F": 500000, "S": 500000, "B": 500000}   # direct runs of every hour that serve as reference
# Classifiers trained without action on days 1 and 2, inputs for the level that 2% exceed
EARLIER, N_LEVEL = ("trained_score.npz", "trained_score_small_set.npz"), 40000
N_TRAIN = 434688 + 1080000                                            # accurate runs on days 1 and 2 behind both scores (see "Changes after the runs")
SEED = {"screen": 20261700, "run": 20261701, "level": 20261702, "boot": 20261703}
NAMES = {0: "least-cost dispatch", "n1": "N-1 secure dispatch", "B": "limits for pairs that share a bus", "act": "verified actions",
         "F": "limits for all pairs at the forecast", "S": "limits for all pairs at three net-load levels"}
SCORES = ("schedule_score_first.npz", "schedule_score_second.npz")
NF, NB = R.NF, 186
R.N_CACHE = 12000
FAM = R.family_list(NB)
B1 = np.array([f[0] if len(f) else -1 for f in FAM]); B2 = np.array([f[1] if len(f) == 2 else -1 for f in FAM])
BR = np.stack([B1, B2], 1); SIZE = (BR >= 0).sum(1)
PAIR = np.full((NB, NB), -1); _t = np.flatnonzero(SIZE == 2); PAIR[B1[_t], B2[_t]] = PAIR[B2[_t], B1[_t]] = _t
code = lambda k: KINDS.index(k)
build = lambda *n: os.path.join(ROOT, "build", "nested_levels", *n)


# ------------------------------------------------------------------ scores: boosted trees in npz files
def load_score(path):
    """Classifiers of a score. Every classifier has its start value, the edges of the bins of every feature, the leaves that a bin of a feature leaves possible in
    every tree (one bit for each leaf, 255 for a missing value), and the values of the leaves from left to right."""
    z = np.load(path); z = {k: z[k] for k in z.files}; out = []
    for i in range(len(z["start"])):
        (T, _), m = z["feature"][i].shape, len(z["edges"][i]); mask, value = np.full((m, 256, T), 0xFFFFFFFF, np.uint32), np.zeros((T, 32))
        for t in range(T):
            f, b, left, right, lost, v = (z[k][i, t] for k in ("feature", "bin", "left", "right", "missing_left", "value"))

            def walk(j, n):                                           # n: number of the first leaf below node j; returns the number after its last leaf
                if left[j] == 0: value[t, n] = v[j]; return n + 1
                k = walk(left[j], n); go_right = ~np.uint32((1 << k) - (1 << n)); mask[f[j], b[j] + 1:255, t] &= go_right
                if not lost[j]: mask[f[j], 255, t] &= go_right
                return walk(right[j], k)
            walk(0, 0)
        out.append((z["start"][i], z["edges"][i], mask, value))
    return out


def predict(model, X, block=1024):
    """Predicted probability of a failure, mean over the classifiers (the numbers of scikit-learn 1.2 to the last digit)."""
    p = []
    for start, edges, mask, value in model:
        B = [np.where(np.isnan(x), 255, np.searchsorted(e, x)) for e, x in zip(edges, X.T)]; s = np.empty(len(X)); t = np.arange(len(value))
        for i in range(0, len(X), block):
            m = mask[0][B[0][i:i + block]]
            for f in range(1, len(B)): m &= mask[f][B[f][i:i + block]]
            v = value[t, np.frexp((m & -m).astype(float))[1] - 1]; v[:, 0] += start; s[i:i + block] = np.cumsum(v, 1)[:, -1]
        p.append(expit(s))
    return np.mean(p, 0)


# ------------------------------------------------------------------ features, scores, accurate runs
def features(d, h, k, fam, E):
    """Features of the fast (DC) model for the families fam and the errors E, and five features of the outages in the forecast base case."""
    W = R.W; o = np.argsort(fam, kind="stable"); f, Z = fam[o], E[o]; cut = np.concatenate([[0], np.flatnonzero(np.diff(f)) + 1, [len(f)]])
    X = np.empty((len(f), len(R.FEATURES)), np.float32); s, fast = W.sched[d, h, k], W.fast[d]
    for a, b in zip(cut[:-1], cut[1:]):
        for i in range(a, b, R.N_MAX):
            j = min(b, i + R.N_MAX); X[i:j] = fast.run(h, s, W.out[f[i]], Z[i:j].astype(float))
    Y = np.empty((len(f), X.shape[1] + 5), np.float32); Y[o, :X.shape[1]] = X
    L, on, spare = base_case(d, h, k); a, b = L[B1[fam]], L[B2[fam]]; m = X.shape[1]
    Y[:, m], Y[:, m + 1], Y[:, m + 2], Y[:, m + 3], Y[:, m + 4] = SIZE[fam], np.maximum(a, b), a + b, on, spare
    return Y


_base = {}
def base_case(d, h, k):
    """DC loading of every branch at the forecast (and 0 for no branch), units in operation, unused share of their capacity."""
    if (d, h, k) not in _base:
        g = R.W.w[d].g; s = R.W.sched[d, h, k]; ins, labels, K, keep, Binv = g.topology(np.zeros(g.nl, bool))
        inj = s["pg"] @ g.Cg - (1.0 + s["share"]) * g.Pload[h] + g.Psol[h]; th = np.zeros(g.nb); th[keep] = Binv @ inj[keep]; on = s["pg"] > 1e-6
        _base[d, h, k] = np.append(np.abs(g.b * (th[g.f] - th[g.t])) / g.rating, 0.0), float(on.sum()), float(1 - s["pg"].sum() / g.Pmax[on].sum())
    return _base[d, h, k]


def logit(p): p = np.clip(p, 1e-7, 1 - 1e-7); return np.log(p / (1 - p))


def second_features(X, fam, q):
    """Features of the second score: those of the first one, the losses of the AC runs of the family, and the first score of the input against that at the
    forecast and at the worst error of the screening."""
    s = logit(predict(W1, X))
    return np.concatenate([X, q["ac"][fam], (s - q["at"][0][fam])[:, None], (s - q["at"][1][fam])[:, None]], 1).astype(np.float32)


def score(d, h, k, fam, E): return predict(W2, second_features(features(d, h, k, fam, E), fam, PREP[d, h, k]))


def accurate(d, h, k, fam, E):
    """Loss (MWh) in the AC model and whether the second collapse rule needed a cascade of its own."""
    W = A.W = R.W.w[d]; st = W.state(h, k); Pl, Ql, Ps = W.inputs(h, np.concatenate([np.zeros((len(fam), 3)), E.astype(float)], 1))
    e = np.array([W.cascade(st, Pl[j], Ql[j], Ps[j], np.array(FAM[fam[j]], int), 1.0) for j in range(len(fam))], float).reshape(-1, 3)
    e[~np.isfinite(e)] = np.inf
    return e[:, :2].max(1), e[:, 2] > 0


def dimension(d): return R.W.w[d].g.udim - 3


# ------------------------------------------------------------------ screening of a schedule
def prepare(c):
    """The first score ranks all families by its mean over a few errors. The N_AC first ones get K3 further errors and AC runs at the forecast and at the N_BAD
    errors with the largest first score. Their losses are features of the second score, whose mean over the errors sets the share of every family in q."""
    d, h, k = c; rng = np.random.default_rng([SEED["screen"], d, h, code(k)]); t0 = time.process_time()
    m, at, X, dim = np.zeros(NF), np.full((2, NF), np.nan), [], dimension(d)
    draw = lambda K: WIDE * rng.standard_normal((K, dim))
    for fam, K in ((np.flatnonzero(SIZE < 2), K1), (np.flatnonzero(SIZE == 2), K2)):
        E = np.concatenate([np.zeros((1, dim)), draw(K - 1)]).astype(np.float32); x = features(d, h, k, np.repeat(fam, K), np.tile(E, (fam.size, 1)))
        s = predict(W1, x).reshape(-1, K); m[fam] = s.mean(1); X.append([fam, E, x, s])
    top = np.sort(np.argsort(-m, kind="stable")[:N_AC]); E3 = draw(K3).astype(np.float32)
    x3 = features(d, h, k, np.repeat(top, K3), np.tile(E3, (top.size, 1))); s3 = predict(W1, x3).reshape(-1, K3); bad, worst = [], np.zeros(top.size)
    for i, f in enumerate(top):
        fam, E, x, s = X[int(SIZE[f] == 2)]; r = s[np.searchsorted(fam, f)]; v = np.concatenate([r, s3[i]])
        j = np.argsort(-v[1:], kind="stable")[:N_BAD] + 1; Z = np.concatenate([E, E3]); bad.append(Z[j]); worst[i] = v[j[0]]; at[0, f] = logit(r[0])
    at[1, top] = logit(worst); t1 = time.process_time()
    loss, two = accurate(d, h, k, np.repeat(top, N_BAD + 1), np.concatenate([np.concatenate([np.zeros((1, dim)), b]) for b in bad]).astype(np.float32))
    t2 = time.process_time(); loss = np.log1p(np.minimum(loss, 1e5)).reshape(-1, N_BAD + 1)
    ac = np.full((NF, 3), np.nan, np.float32); ac[top, 0], ac[top, 1], ac[top, 2] = loss[:, 0], loss[:, 1:].max(1), loss[:, 1:].min(1)
    q = dict(ac=ac, at=at, first=m, top=top, fast=sum(len(x[2]) for x in X) + len(x3), runs=loss.size, cascades=loss.size + int(two.sum()))
    if W2 is not None:
        m2 = np.zeros(NF)
        for fam, E, x, s in X: K = len(E); m2[fam] = predict(W2, second_features(x, np.repeat(fam, K), q)).reshape(-1, K).mean(1)
        e = predict(W2, second_features(x3, np.repeat(top, K3), q)).reshape(-1, K3).sum(1); n = np.where(SIZE[top] < 2, K1, K2)
        m2[top] = (m2[top] * n + e) / (n + K3); q["second"] = m2
    q["sec"] = (t1 - t0 + time.process_time() - t2, t2 - t1); return c, q


# ------------------------------------------------------------------ moves that keep nu(family) x normal(errors)
def family(b1, b2):
    lo, hi = np.minimum(b1, b2), np.maximum(b1, b2); f = np.where(hi < 0, 0, 1 + hi); two = lo >= 0; f[two] = PAIR[lo[two], hi[two]]; return f


def local(rng, f, E):
    """New errors (share 0.5), another branch (0.4), one branch more or less (0.1), with the factors that keep the input distribution mu."""
    n, dim = E.shape; g, F, ratio = f.copy(), E.copy(), np.ones(n); kind, k, size = rng.random(n), BR[f].copy(), SIZE[f]
    a = np.flatnonzero(kind < 0.5); b = rng.choice([0.25, 0.5, 1.0], size=a.size)[:, None]
    F[a] = (np.sqrt(1 - b * b) * E[a] + b * rng.standard_normal((a.size, dim))).astype(np.float32)
    rep = (kind >= 0.5) & (kind < 0.9); ratio[rep & (size == 0)] = 0.0; i = np.flatnonzero(rep & (size > 0))
    pos = np.where(size[i] == 2, rng.integers(0, 2, i.size), 0); c = rng.integers(0, NB, i.size); ok = (c != k[i, 0]) & (c != k[i, 1]); ratio[i[~ok]] = 0.0
    i, pos, c = i[ok], pos[ok], c[ok]; q = k[i]; q[np.arange(i.size), pos] = c; g[i] = family(q[:, 0], q[:, 1])
    up = (kind >= 0.9) & (kind < 0.95); ratio[up & (size == 2)] = 0.0
    i = np.flatnonzero(up & (size == 1)); c = rng.integers(0, NB, i.size); ok = c != k[i, 0]; ratio[i[~ok]] = 0.0; i, c = i[ok], c[ok]
    g[i] = family(k[i, 0], c); ratio[i] = (0.25 / 17205 * 0.5) / (0.25 / 186 / 186)
    i = np.flatnonzero(up & (size == 0)); g[i] = 1 + rng.integers(0, NB, i.size); ratio[i] = (0.25 / 186) / (0.5 / 186)
    dn = kind >= 0.95; ratio[dn & (size == 0)] = 0.0; i = np.flatnonzero(dn & (size == 1)); g[i] = 0; ratio[i] = (0.5 / 186) / (0.25 / 186)
    i = np.flatnonzero(dn & (size == 2)); pos = rng.integers(0, 2, i.size); g[i] = 1 + k[i, pos]; ratio[i] = (0.25 / 186 / 186) / (0.25 / 17205 * 0.5)
    return g, F, ratio


class Proposals:
    """Families proposed at one level: 0.5 from the pilot's list, 0.2 with the branches of this list, 0.3 from nu."""
    def __init__(self, fam, nu):
        one = fam[SIZE[fam] > 0]; w = np.bincount(BR[one][BR[one] >= 0], minlength=NB) + 1e-9; w = w / w.sum()
        p1 = float(np.clip((SIZE[fam] == 1).mean(), 0.05, 0.95))
        b = np.zeros(NF); s1, s2 = SIZE == 1, SIZE == 2; b[s1] = p1 * w[B1[s1]]; b[s2] = (1 - p1) * (w[B1[s2]] + w[B2[s2]]) / (NB - 1)
        self.q = 0.5 * np.bincount(fam, minlength=NF) / len(fam) + 0.2 * b + 0.3 * nu
        self.cum = np.cumsum(self.q); self.cum /= self.cum[-1]; self.r = nu / self.q
    def draw(self, rng, n): return np.minimum(np.searchsorted(self.cum, rng.random(n), side="right"), NF - 1)


def level(rng, c, x, t, sweeps, n, Q, w, pool):
    """Resampling of the particles x = (families, errors, scores) above t and sweeps of moves that stay above t. Returns the states after all sweeps (or the
    last), the fast runs, and the share of accepted moves."""
    f, e, s = x; up = np.flatnonzero(s > t); i = rng.permutation(up)[np.arange(n) % up.size]; f, e, s = f[i], e[i], s[i]; runs = moved = 0; out = []
    for j in range(sweeps):
        u = rng.random(n); g, F, q = local(rng, f, e); q = q * w[f] / w[g]
        a = np.flatnonzero(u < P_IND); y = Q.draw(rng, a.size); g[a] = y; q[a] = Q.r[y] / Q.r[f[a]]
        b = rng.choice([0.0, 0.25, 0.5, 1.0], size=a.size, p=[0.3, 0.25, 0.25, 0.2])[:, None]
        F[a] = (np.sqrt(1 - b * b) * e[a] + b * rng.standard_normal((a.size, e.shape[1]))).astype(np.float32)
        go = np.flatnonzero(rng.random(n) < q); new = score(*c, g[go], F[go]); ok = new > t; i = go[ok]; runs += go.size; moved += i.size
        f, e, s = f.copy(), e.copy(), s.copy(); f[i], e[i], s[i] = g[i], F[i], new[ok]
        if pool or j == sweeps - 1: out.append((f, e, s))
    return tuple(np.concatenate([o[m] for o in out]) for m in range(3)), runs, moved / n / sweeps


def systematic(rng, q, n): c = np.cumsum(q); return np.minimum(np.searchsorted(c / c[-1], (np.arange(n) + rng.random()) / n, side="right"), NF - 1)


# ------------------------------------------------------------------ pilot and estimate
def rate(s, w, P, a): return np.where(s > S_LOW, np.minimum(1.0, a * P * w * np.sqrt(s)), 0.0)


def pilot(rng, c):
    """Distribution nu of the families, thresholds, proposals of every level, and the constant of the probabilities of accurate runs, all from the scores."""
    mu = R.W.mu / R.W.mu.sum(); g = mu * np.sqrt(PREP[c]["second"] + 1e-6); nu = C1 * mu + (1 - C1) * g / g.sum(); w = mu / nu; n = 3 * N_PILOT
    f = systematic(rng, nu, n); e = rng.standard_normal((n, dimension(c[0]))).astype(np.float32); x = (f, e, score(*c, f, e)); runs = n
    T, Q, L = [], [], [(1.0, x)]
    while x[2].mean() < TOP and len(T) < N_LEVELS:
        t = float(np.quantile(x[2], 1 - P0)); u = x[2] > t
        if u.sum() < 20: break
        x, m, _ = level(rng, c, x, t, SW_PILOT, N_PILOT, Proposals(x[0][u], nu), w, False); runs += m
        T.append(t); Q.append(Proposals(x[0], nu)); L.append((L[-1][0] * u.mean(), x))
    p = L[-1][0] * (w[x[0]] * x[2]).mean(); size = [N0] + [N * SWEEPS] * len(T); part = []
    for l, (P, (f, e, s)) in enumerate(L):
        u = (s > S_LOW) & (s <= (T[l] if l < len(T) else np.inf)); part.append((P / p, w[f[u]], s[u], len(s), size[l]))
    var = lambda a: sum(P * P * (v * v * s * (1 / rate(s, v, P, a) - 1)).sum() / m / M for P, v, s, m, M in part)
    lo, hi = 1e-9, 1e9
    for _ in range(90): a = np.sqrt(lo * hi); lo, hi = (a, hi) if var(a) > V_AC else (lo, a)
    return T, Q, w, nu, [x[0] for x in part], hi, runs


def estimate(c, j):
    """One independent estimate of the risk of case c = (day, hour, schedule)."""
    rng = np.random.default_rng([SEED["run"], c[0], c[1], code(c[2]), j]); t0 = time.process_time()
    T, Q, w, nu, Prel, a, m0 = pilot(rng, c); t1 = time.process_time()
    f = systematic(rng, nu, N0); e = rng.standard_normal((N0, dimension(c[0]))).astype(np.float32); x = (f, e, score(*c, f, e))
    P, shares, fast, moved, tac, rec = 1.0, [], m0 + N0, [], 0.0, []; runs = cascades = 0
    for l in range(len(T) + 1):
        f, e, s = x; t2 = time.process_time(); r = rate(s, w[f], Prel[l], a); r[s > (T[l] if l < len(T) else np.inf)] = 0.0
        i = np.flatnonzero(rng.random(len(s)) < r); part = 0.0
        if i.size:
            _, first, back = np.unique(np.concatenate([f[i, None].astype(float), e[i, :3].astype(float)], 1), axis=0, return_index=True, return_inverse=True)
            loss, two = accurate(*c, f[i][first], e[i][first]); y = (loss > ELL)[back]; z = P * w[f[i]] / r[i] / len(s)
            runs += first.size; cascades += first.size + int(two.sum())
            rec.append((l, f[i][y].astype(np.int32), s[i][y].astype(np.float32), z[y], first.size)); part = float(z[y].sum())
        else: rec.append((l, np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0), 0))
        tac += time.process_time() - t2
        if l == len(T): break
        q = float((s > T[l]).mean()); shares.append(q); P *= q
        if q == 0: break
        x, m, v = level(rng, c, x, T[l], SWEEPS, N, Q[l], w, True); fast += m; moved.append(v)
    return dict(p=float(sum(z[3].sum() for z in rec)), T=T, shares=shares, moved=moved, rec=rec, runs=runs, cascades=cascades, fast=fast,
                sec=(time.process_time() - t0 - tac, tac), j=j)


# ------------------------------------------------------------------ processes
def _init(days, sched, models, prep):
    global W1, W2, PREP
    R._init(days, sched); W1, W2, PREP = models[0], models[1], prep
def _estimate(a): return a[0], estimate(*a)


def schedules(day):
    """Schedules of the earlier scripts and of the three variants of n1_dispatch_double_outages.py, by (day, hour, name)."""
    S = {k: s for k, s in D.stored(day)[0].items() if k[1] in KINDS}
    for v in "FSB":
        for h in range(24):
            p = os.path.join(ROOT, "build", "day_ac_n1_double" + D.NAME[day], f"rounds_{v}_{h}.pkl")
            if os.path.exists(p): S[h, v] = D.chosen(gd.load(p)[4])
    return {(day, *k): s for k, s in S.items()}


def run(day, procs, models, hours, kinds, reps, name):
    S = schedules(day); cases = [c for c in sorted(S, key=str) if c[1] in hours and c[2] in kinds]; folder = build(name); os.makedirs(folder, exist_ok=True)
    t0 = time.time(); file = lambda c: os.path.join(folder, f"{c[2]}_{c[1]}.pkl"); todo = [c for c in cases if not os.path.exists(file(c))]
    pre = os.path.join(folder, "screening.pkl"); prep = gd.load(pre) if os.path.exists(pre) else {}
    with get_context("spawn").Pool(procs, _init, ([day], S, models, {})) as pool:
        for c, p in pool.imap_unordered(prepare, [c for c in todo if c not in prep], chunksize=1): prep[c] = p
    gd.store(pre, prep)
    print(f"day {day}: screening of {len(prep)} schedules, {np.mean([p['sec'][0] for p in prep.values()]):.1f} s of fast and "
          f"{np.mean([p['sec'][1] for p in prep.values()]):.1f} s of AC runs each, {time.time()-t0:.0f} s", flush=True)
    res = {c: [] for c in todo}; count = {c: reps or REPS[c[2]] for c in todo}
    tasks = [(c, j) for j in range(max(count.values(), default=0)) for c in todo if j < count[c]]
    with get_context("spawn").Pool(procs, _init, ([day], S, models, prep)) as pool:
        for c, x in pool.imap_unordered(_estimate, tasks, chunksize=1):
            res[c].append(x)
            if len(res[c]) == count[c]:
                r = sorted(res.pop(c), key=lambda a: a["j"]); gd.store(file(c), r); p = np.array([a["p"] for a in r])
                print(f"  {c[1]:2d} h {str(c[2]):>3}: {p.mean():.2e}, coefficient of variation {p.std(ddof=1)/max(p.mean(), 1e-30):.3f}, levels "
                      f"{min(len(a['T']) for a in r)} to {max(len(a['T']) for a in r)}, {np.mean([a['runs'] for a in r]):.0f} AC and "
                      f"{np.mean([a['fast'] for a in r]):.0f} fast runs, {np.mean([a['sec'][0] for a in r]):.0f} and {np.mean([a['sec'][1] for a in r]):.0f} s, "
                      f"{time.time()-t0:.0f} s", flush=True)
    print(f"day {day}: {len(cases)} cases stored, {time.time()-t0:.0f} s", flush=True)


# ------------------------------------------------------------------ direct reference
def seeds_of(day, f):
    """Seeds of the first runs of the stored direct runs of every (hour, schedule), their planned number, and the stored runs themselves."""
    T, R0 = {}, {}; sch, runs = D.stored(day); ss = np.random.SeedSequence; n = lambda k: N_REF[k] // A.TASK
    base = ss(A.SEEDS["base"] if day == 3 else 20261324).spawn(24)
    for h in range(24): T[h, 0] = base[h].spawn(10 ** 6 // A.TASK); R0[h, 0] = runs["base"][h]
    batch = [ss(20261452)] if day == 4 else [ss([20261373, 0, j]) for j in range(4)]; batch = [b.spawn(24) for b in batch]
    for h in range(24): T[h, "n1"] = [x for b in batch for x in b[h].spawn(400000 // len(batch) // A.TASK)]; R0[h, "n1"] = runs["n1"][h]
    old = ss(D.RL.SEED[day]).spawn(24)
    for h in range(24):
        ver = f("day_ac_n1_risk" + D.NAME[day], f"hour{h}.pkl")["ver"]; v, q = ver[-1], old[h].spawn(4); calls = -(-v["n"] // A.N_CALL); R0[h, "act"] = v["runs"]
        T[h, "act"] = q[len(ver) - 1].spawn(calls * A.N_CALL // A.TASK) + (q[3].spawn(max(D.RL.N_LEAST - calls * A.N_CALL, 0) // A.TASK) if v["state"] == "accepted" else [])
    for v, q in zip(("F", "S", "n1", "B"), ss(D.SEED[day]).spawn(4)):
        for h, x in enumerate(q.spawn(24)):
            if v == "n1": continue
            r = f("day_ac_n1_double" + D.NAME[day], f"runs_{v}_{h}.pkl")["ver"][0]; a, b = x.spawn(2); q0 = a.spawn(2); calls = -(-r["n"] // A.N_CALL)
            rest = max(D.N_LEAST[day] - calls * A.N_CALL, 0) // A.TASK
            R0[h, v] = r["runs"]; T[h, v] = q0[0].spawn(calls * A.N_CALL // A.TASK) + (q0[1] if r["state"] == "accepted" else b).spawn(rest)
    for k in T: assert R0[k]["n"] == len(T[k]) * A.TASK, (day, k, R0[k]["n"], len(T[k]) * A.TASK)
    return {k: T[k][:n(k[1])] for k in T}, {k: len(T[k]) for k in T}, R0


def _draw(a):
    """Failures of one task of the stored direct runs, drawn again from its seed: number of the task, families, errors, losses."""
    c, i, seed, fams = a; W = A.W = R.W.w[c[0]]; U = np.random.default_rng(seed).standard_normal((A.TASK, W.g.udim)); fam = A.family_index(U, W.g.nl)[0]
    j = np.flatnonzero(np.isin(fam, fams)); E = U[j][:, 3:].astype(np.float32)
    if not j.size: return c, i, np.zeros(0, int), E, np.zeros(0)
    st = W.state(c[1], c[2]); Pl, Ql, Ps = W.inputs(c[1], U[j]); out = W.g.initiating(U[j])[0]
    e = np.array([W.cascade(st, Pl[m], Ql[m], Ps[m], np.flatnonzero(out[m]), 1.0)[:2] for m in range(j.size)], float)
    e[~np.isfinite(e)] = np.inf; e = e.max(1); u = e > ELL
    return c, i, fam[j][u], E[u], e[u]


def _scores(a):
    """Both scores of the failures of one case, and those of the two earlier classifiers with the levels that 2% of the inputs exceed."""
    c, fam, E = a; d, h, k = c; X = features(d, h, k, fam, E) if len(fam) else np.zeros((0, len(R.FEATURES) + 5), np.float32); m = len(R.FEATURES); out = {}
    out["first"] = predict(W1, X) if len(fam) else np.zeros(0); out["second"] = predict(W2, second_features(X, fam, PREP[c])) if len(fam) else np.zeros(0)
    rng = np.random.default_rng([SEED["level"], d, h, code(k)]); f = rng.choice(NF, size=N_LEVEL, p=R.W.mu / R.W.mu.sum())
    Y = features(d, h, k, f, rng.standard_normal((N_LEVEL, dimension(d))).astype(np.float32))[:, :m]
    for name in EARLIER:
        q = R.load_model(os.path.join(ROOT, "cascade_models", name))
        out[name] = (R.predict(q, X[:, :m].astype(float), ELL) if len(fam) else np.zeros(0), float(np.quantile(R.predict(q, Y.astype(float), ELL), 0.98)))
    return c, out


def direct(day, procs, models):
    """Stage direct: the failures of the first N_REF direct runs of every hourly risk with their scores."""
    t0 = time.time(); f = lambda *n: gd.load(os.path.join(ROOT, "build", *n)); S = schedules(day); prep = gd.load(build(f"day{day}", "screening.pkl"))
    T, total, R0 = seeds_of(day, f); bad = {k: np.maximum(r["u"], r["l"]) for k, r in R0.items()}; bad = {k: np.where(np.isnan(v), np.inf, v) for k, v in bad.items()}
    fams = {k: np.unique(R0[k]["fam"][bad[k] > ELL]) for k in T}
    tasks = [((day, *k), i, s, fams[k]) for k in T if fams[k].size for i, s in enumerate(T[k])]; res = {(day, *k): [] for k in T}
    with get_context("spawn").Pool(procs, _init, ([day], S, models, prep)) as pool:
        for c, i, fam, E, e in pool.imap_unordered(_draw, tasks, chunksize=4): res[c].append((fam, E, e))
        out, dim = {}, max(a[1].shape[1] for x in res.values() for a in x)
        for c, x in res.items():
            k = c[1:]; fam = np.concatenate([a[0] for a in x]).astype(int) if x else np.zeros(0, int)
            E = np.concatenate([a[1] for a in x]) if x else np.zeros((0, dim), np.float32); e = np.concatenate([a[2] for a in x]) if x else np.zeros(0)
            want = np.sort(bad[k][bad[k] > ELL]); pos = np.searchsorted(want, np.sort(e) - 1e-6); whole = len(T[k]) == total[k]
            assert ((len(e) == len(want) if whole else len(e) <= len(want))
                    and (not len(e) or np.allclose(want[np.minimum(pos, len(want) - 1)], np.sort(e), rtol=1e-6))), (c, len(e), len(want))
            out[c] = dict(n=len(T[k]) * A.TASK, fam=fam, E=E, loss=e, sec=R0[k]["sec"] / R0[k]["n"], all_n=R0[k]["n"], all_k=len(want))
        print(f"day {day}: {sum(len(v['fam']) for v in out.values())} failures drawn again, {time.time()-t0:.0f} s", flush=True)
        for c, s in pool.imap_unordered(_scores, [(c, v["fam"], v["E"]) for c, v in out.items()], chunksize=1): out[c]["score"] = s
    gd.store(build(f"day{day}", "direct.pkl"), out); print(f"day {day}: scores stored, {time.time()-t0:.0f} s", flush=True)


# ------------------------------------------------------------------ outcome
def phi(x): return np.where(x >= 0, 1, -1) * np.log1p(np.abs(x) + x * x / 2)


def verification(p, limit=EPS):
    """Anytime-valid test of Pr(failure) >= limit with the estimates p in their order, the declared relative variance V and missed share CHI. Returns the
    number of estimates used, or 0 if the limit is not shown."""
    z, K, grid = np.asarray(p) / (limit * (1 - CHI)), 0.0, np.geomspace(0.1, 40, 200)
    for i in range(len(z)):
        m = min((0.5 + z[:i].sum()) / (1 + i), 0.95); c = grid[np.argmax(phi(grid * (1 - m)) - grid ** 2 * V / 2)]; K += phi(c * (1 - z[i])) - c * c * V / 2
        if K >= np.log(1 / LEVEL): return i + 1
    return 0


def exact(k, n, a=0.05):
    from scipy import stats
    return (stats.beta.ppf(a / 2, k, n - k + 1) if k else 0.0), (stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0)


def tables(days, name="day{}", write=True):
    """Stage tables: all results and the outcome by the preset rules."""
    from scipy import stats
    P = lambda *a: print(*a, flush=True); C = {}; rng = np.random.default_rng(SEED["boot"])
    for d in days:
        prep, ref = gd.load(build(name.format(d), "screening.pkl")), gd.load(build(name.format(d), "direct.pkl"))   # K and M: all stored runs for the least-cost dispatch
        for c in prep:
            r = gd.load(build(name.format(d), f"{c[2]}_{c[1]}.pkl")); p = np.array([a["p"] for a in r]); q = ref[c]; s = q["score"]["second"]
            C[c] = dict(p=p, m=p.mean(), v=p.var(ddof=1), J=len(p), runs=np.array([a["runs"] for a in r]), casc=np.array([a["cascades"] for a in r]),
                        fast=np.array([a["fast"] for a in r]), sec=np.array([a["sec"] for a in r]), levels=np.mean([len(a["T"]) for a in r]),
                        moved=np.mean([np.mean(a["moved"]) for a in r if a["moved"]] or [np.nan]), k=len(q["fam"]), n=q["n"],
                        K=q["all_k"] if c[2] == 0 else len(q["fam"]), M=q["all_n"] if c[2] == 0 else q["n"], direct_sec=q["sec"], low=int((s <= S_LOW).sum()),
                        old={e: (int((q["score"][e][0] <= q["score"][e][1]).sum())) for e in EARLIER}, pre=prep[c])
    key = lambda c: (c[0], KINDS.index(c[2]), c[1]); cases = sorted(C, key=key); kinds = [k for k in KINDS if any(c[2] == k for c in cases)]
    for c in cases:
        x = C[c]; x["cv2"] = x["v"] / x["m"] ** 2 if x["m"] else np.nan; x["need"] = x["cv2"] * x["runs"].mean() / 0.01 + x["pre"]["runs"]
        x["direct"] = (1 - x["m"]) / x["m"] / 0.01; x["work"] = x["cv2"] * x["sec"].sum(1).mean() / 0.01 + sum(x["pre"]["sec"])
        x["fastn"] = x["cv2"] * x["fast"].mean() / 0.01 + x["pre"]["fast"]
    P("=" * 100); P(f"Several nested levels on the AC model, days {days}, {len(cases)} hourly risks, {sum(C[c]['J'] for c in cases)} estimates"); P("=" * 100)
    P("1. Agreement with direct sampling (sum over the hours of a day)"); Z = []
    for d in days:
        for k in kinds:
            x = [C[c] for c in cases if c[0] == d and c[2] == k]; e, f = sum(a["m"] for a in x), sum(a["K"] / a["M"] for a in x)
            se = np.sqrt(sum(a["v"] / a["J"] for a in x) + sum(max(a["K"], 1) / a["M"] ** 2 for a in x)); Z.append((e - f) / se)
            P(f"   day {d} {NAMES[k]:<58} mean risk {e/len(x):.2e} ({min(a['m'] for a in x):.1e} to {max(a['m'] for a in x):.1e}), direct {f/len(x):.2e} "
              f"({sum(a['K'] for a in x)} failures), ratio {e/f:.3f} (standard error {se/f:.3f}), z {Z[-1]:+.2f}")
    chi = float((np.square(Z)).sum()); pv = float(stats.chi2.sf(chi, len(Z))); u = [C[c] for c in cases]
    inv = [(a["m"] / (a["K"] / a["M"]), 1 / (a["v"] / a["J"] / a["m"] ** 2 + 1 / a["K"])) for a in u if a["m"] * a["M"] >= 30 and a["K"]]
    P(f"   chi-square {chi:.1f} with {len(Z)} degrees of freedom, p = {pv:.3f}; OUTCOME BY THE PRESET RULE (1% level): "
      f"{'no difference found' if pv > 0.01 else 'a difference is found'}")
    lg = sum(w * np.log(r) for r, w in inv) / max(sum(w for r, w in inv), 1e-9)
    P(f"   mean of the logarithmic ratios of the {len(inv)} risks with at least 30 expected direct failures: ratio {np.exp(lg):.3f} "
      f"(standard error {1/np.sqrt(max(sum(w for r, w in inv), 1e-9)):.3f})")
    h = [(stats.binom.cdf(a["K"], a["M"], min(a["m"], 1)), a) for a in u]
    P(f"   hourly risks whose direct count lies outside its central 99% range given the estimate (standard error of the estimate not counted): "
      f"{sum((q < 0.005) or (stats.binom.sf(a['K'] - 1, a['M'], a['m']) < 0.005) for q, a in h)} of {len(u)}")
    P("2. Accurate runs for a 10% coefficient of variation of one hourly risk, screening included")
    x = np.log10([1 / a["m"] for a in u]); y = np.log10([a["need"] for a in u]); t = np.log10([a["work"] for a in u])
    fit = lambda i, b: np.polyfit(x[i], b[i], 1)[0]; all_ = np.arange(len(x))
    B = [rng.integers(0, len(x), len(x)) for _ in range(2000)]; b1, b2 = np.quantile([fit(i, y) for i in B], [0.025, 0.975]), np.quantile([fit(i, t) for i in B], [0.025, 0.975])
    P(f"   slope of log10(accurate runs) on log10(1/risk): {fit(all_, y):.3f} [{b1[0]:.3f}, {b1[1]:.3f}] (direct sampling 1); processor time "
      f"{fit(all_, t):.3f} [{b2[0]:.3f}, {b2[1]:.3f}]")
    P(f"   OUTCOME BY THE PRESET RULE: the number of accurate runs {'hardly depends on the risk' if b1[1] < 0.25 else 'grows more slowly than the square root of one over the risk' if b1[1] < 0.5 else 'is not shown to grow more slowly than the square root of one over the risk'}")
    for lo, hi in ((1e-3, 1), (1e-4, 1e-3), (1e-5, 1e-4), (0, 1e-5)):
        g = [a for a in u if lo <= a["m"] < hi]
        if not g: continue
        s = lambda key: np.array([a[key] for a in g]); dt = np.array([a["direct"] * a["direct_sec"] for a in g])
        i = [rng.integers(0, len(g), len(g)) for _ in range(2000)]; r1, r2 = s("direct"), s("need")
        q = np.quantile([r1[j].sum() / r2[j].sum() for j in i], [0.025, 0.975]); w = np.quantile([dt[j].sum() / s("work")[j].sum() for j in i], [0.025, 0.975])
        P(f"   risks {lo:g} to {hi:g}: {len(g)} risks, levels {np.mean(s('levels')):.1f}, one estimate {np.mean([a['runs'].mean() for a in g]):.0f} accurate and "
          f"{np.mean([a['fast'].mean() for a in g]):.0f} fast runs, {np.mean([a['sec'].sum(1).mean() for a in g]):.0f} s, coefficient of variation "
          f"{np.sqrt(np.mean(s('cv2'))):.3f} (largest {np.sqrt(s('cv2').max()):.3f}); "
          f"for 10%: {r2.mean():.0f} accurate runs (median {np.median(r2):.0f}) against {r1.mean():.3g} direct ones, ratio {r1.sum()/r2.sum():.0f} "
          f"[{q[0]:.0f}, {q[1]:.0f}]; {np.mean(s('work')):.0f} s against {dt.mean():.0f} s, ratio {dt.sum()/s('work').sum():.1f} [{w[0]:.1f}, {w[1]:.1f}]; "
          f"fast runs {np.mean(s('fastn')):.3g}")
    tot = sum(a["direct"] for a in u); need = sum(a["need"] for a in u)
    P(f"   all {len(u)} risks: direct {tot:.3e}, levels {need:.3e}, ratio {tot/need:.0f}, with the {N_TRAIN} training runs counted once {tot/(need+N_TRAIN):.0f}; "
      f"largest coefficient of variation {np.sqrt(max(a['cv2'] for a in u)):.3f}, above 0.10 at {sum(a['cv2'] > 0.01 for a in u)} and above 0.20 at "
      f"{sum(a['cv2'] > 0.04 for a in u)} risks; second cascades {100*sum(a['casc'].sum()-a['runs'].sum() for a in u)/sum(a['runs'].sum() for a in u):.1f}% more")
    P(f"3. Share of the direct failures with a second score of at most {S_LOW:g} (no accurate run there)")
    for k in kinds + [None]:
        g = [C[c] for c in cases if k is None or c[2] == k]; a, n = sum(x["low"] for x in g), sum(x["k"] for x in g); lo, hi = exact(a, n)
        P(f"   {NAMES[k] if k is not None else 'all schedules':<58} {a} of {n}, {100*a/max(n,1):.2f}% [{100*lo:.2f}, {100*hi:.2f}]; below the level that 2% of the "
          "inputs exceed, earlier classifiers: " + ", ".join(f"{100*sum(x['old'][e] for x in g)/max(n,1):.1f}%" for e in EARLIER))
        if k is None: P(f"   OUTCOME BY THE PRESET RULE: a missed share of at most {100*CHI:.0f}% {'holds for the pooled failures' if hi < CHI else 'is not shown'}")
    P(f"4. Rehearsal of the verification of Pr(ENS > {ELL:g} MWh) <= {EPS:g} with the declared relative variance {V} and missed share {CHI}, level {LEVEL:.2e} for each hour")
    over = 0
    for d in days:
        for k in kinds:
            g = [c for c in cases if c[0] == d and c[2] == k]; r = {c: verification(C[c]["p"]) for c in g}; ok = [c for c in g if r[c]]
            hi = [c for c in g if exact(C[c]["K"], C[c]["M"])[0] > EPS]; over += sum(1 for c in hi if r[c])
            n = [int(C[c]["runs"][:r[c]].sum() + C[c]["pre"]["runs"]) for c in ok]; sec = [C[c]["sec"][:r[c]].sum() + sum(C[c]["pre"]["sec"]) for c in ok]
            P(f"   day {d} {NAMES[k]:<58} limit shown at {len(ok)} of {len(g)} hours"
              + (f" with {np.mean(n):.0f} accurate runs ({min(n)} to {max(n)}), {np.mean([r[c] for c in ok]):.1f} estimates, and {np.mean(sec):.0f} s each" if ok else "")
              + f"; hours whose direct risk lies above the limit (95% interval): {len(hi)}, shown there {sum(1 for c in hi if r[c])}"
              + (f"; not shown at {[c[1] for c in g if not r[c]]}" if 0 < len(g) - len(ok) < 12 else ""))
    P(f"   OUTCOME BY THE PRESET RULE: {'the limit was shown at no hour whose direct risk lies above it' if over == 0 else f'WRONG at {over} hours'}; "
      f"risks with an estimated relative variance above {V}: {sum(a['cv2'] > V for a in u)} of {len(u)}")
    P(f"5. Screening of a schedule: {np.mean([a['pre']['sec'][0] for a in u]):.1f} s of fast and {np.mean([a['pre']['sec'][1] for a in u]):.1f} s of accurate runs; "
      f"accepted moves {100*np.nanmean([a['moved'] for a in u]):.0f}%; processor time of all estimates {sum(a['sec'].sum() for a in u)/3600:.1f} core-hours")
    if write: gd.write_table(folders.table("ac_model_studies", "day34_ac_nested_levels.dat"), ["day", "h", "schedule", "risk", "cv", "levels", "runs", "fast", "sec", "screening_runs", "need10", "direct10", "direct_k", "direct_n", "low"],
        [[c[0], c[1], code(c[2]), C[c]["m"], np.sqrt(C[c]["cv2"]), C[c]["levels"], C[c]["runs"].mean(), C[c]["fast"].mean(), C[c]["sec"].sum(1).mean(),
          C[c]["pre"]["runs"], C[c]["need"], C[c]["direct"], C[c]["K"], C[c]["M"], C[c]["low"]] for c in cases])
    return C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="all", choices=["all", "run", "direct", "tables"]); ap.add_argument("--day", type=int, default=3)
    ap.add_argument("--procs", type=int, default=24); ap.add_argument("--hours", default=""); ap.add_argument("--kinds", default="")
    ap.add_argument("--reps", type=int, default=0); ap.add_argument("--models", default=""); ap.add_argument("--name", default=""); a = ap.parse_args(); t0 = time.time()
    m = [load_score(os.path.join(a.models or os.path.join(ROOT, "cascade_models"), n)) for n in SCORES]
    if a.stage in ("all", "run"): run(a.day, a.procs, m, [int(x) for x in a.hours.split(",")] if a.hours else list(range(24)), [0 if x == "0" else x for x in a.kinds.split(",")] if a.kinds else KINDS, a.reps, a.name or f"day{a.day}")
    if a.stage in ("all", "direct"): direct(a.day, a.procs, m)
    if a.stage == "tables": tables((3, 4))
    print(f"elapsed {time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
