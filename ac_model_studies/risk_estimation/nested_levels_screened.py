#!/usr/bin/env python3
"""Several nested levels with a score that every schedule corrects with its own accurate runs (IEEE 118-bus system, AC cascade model, test day 4).

Run:   python3 -I ac_model_studies/risk_estimation/nested_levels_screened.py [--stage run|direct|tables|all] [--day 4] [--procs 32]
It needs nested_levels.py (the first version), cascade_models/screened_score.npz, dl/case118.m and the stored schedules of the repository. The stage direct also needs
the results of nested_levels.py and nested_levels_reference.py in build/nested_levels and both scores of the first version (schedule_score_first.npz and
schedule_score_second.npz in cascade_models/). Results are stored in build/nested_levels_screened/day<d>/, and the stage tables writes
tables/ac_model_studies/day<d>_ac_nested_levels_screened.dat. SCREENED_OUT, SCREENED_MODELS, and FIRST_MODELS can name other folders. numpy and scipy only.

Question. An estimate of nested_levels.py makes no accurate run where its score is at most 0.001 and so leaves out the failures there. On day 3, this missed share was
18.6% for the dispatch with limits after all pairs of outages at the forecast (F) and 21.8% with limits at three net-load levels (S), far above the declared 10%, since
the score had never seen the branches that are weak in these schedules. Does the score below miss less than 10% of the failures for every one of six schedules on a new
day? Do the estimates still agree with direct sampling, and do they still need few accurate runs at every size of the risk?

Risks. Pr(ENS > 500 MWh), larger loss of the two collapse rules, at every hour of day 4 for six schedules, together 144 hourly risks: least-cost dispatch without action,
AC N-1 secure dispatch, dispatch with limits after pairs of outages at a common bus (B), the verified actions, F, and S.

Method. The estimator (pilot, levels, moves, weights, and random choice of the accurate runs) is that of nested_levels.py, whose functions are called without a change.
The score, its screening, and four numbers of the estimator are new.
1. Fast model with corrections. The DC cascade model with a linear reactive balance gets the differences between the AC model and itself at the forecast, for the loadings of
   all branches and the voltages of all buses, in the intact network and after each of the 186 single outages (187 AC states without a cascade). At every topology of a
   cascade, the differences of all branches that are out are added, limited to 0.3 of a trip threshold and 0.1 p.u.
2. First score. 400 boosted trees give the probability of failure from 32 features of this fast model and five of the outages.
3. Distance to the first trip. For each of the 17,392 families of initiating outages, a linear fit over 25 errors gives the loadings before any trip and from them the
   distance of the errors from the two nearest trip limits in standard deviations, as in the first-order reliability method. The first score is calculated at four errors
   beyond each limit that is closer than 3.5 standard deviations and at 16 random errors if a limit is closer than 0.5. The 25
   states of every family for the fit are not cascades. They are contained in the processor time of the screening and not in its number of fast runs.
4. Screening with the AC model. About 1,500 of these inputs get an accurate run. They are drawn with probabilities proportional to the probability that an input stands for
   times the root of its first score, which is where an estimate spends its accurate runs. Their outcomes correct the score: the second score is the first one with shifts of
   its logit for the schedule, for the branch that is most loaded at the first topology, and for this branch together with each initiating outage. The shifts are the most
   probable ones for independent normal priors with mean 0 and standard deviation 1 (a penalized logistic regression), so a shift stays near 0 without evidence.
5. The mean second score over the errors of step 3 sets the share of every family in the proposal q. One screening serves all estimates of a risk.
6. An estimate uses 320,000 inputs in the first level and 32,000 particles in each further one (32,000 and 8,000 in nested_levels.py), 6,000 in each level of the pilot (3,000), and
   allows the choice of the accurate runs a relative variance of 0.04 according to the scores (0.005). At risks near 1e-5, most of the variance comes from the few inputs of the
   first level that lead to a failure. More accurate runs in an estimate would not reduce it, and fast runs need little time.
All estimates of a risk are independent given the screening, with 10 for the first three schedules and 20 for the last three, whose verification is rehearsed.

Known before this script was stored
The first score comes from days 1 and 2 only: from the 434,688 accurate runs behind the first version, with new features, and 187 AC states for each of their 240
schedules (44,880). Earlier scores had selected the inputs of these training runs. They needed 20,935 accurate runs for the first round of them and 1,500 at the forecast
of each of the 240 schedules for the last round (360,000). The tables count all 860,503 once. Day 3 was a design day. All its direct failures were used to compare
versions, and 13 of its hours (S 9, 11, 12, 14, 16, F 10, 11, 12, 14, verified actions 4, 11, 12, 17) to choose the numbers of the screening and of the particles. Results
on day 3 are therefore too favorable for a new day.
Missed failures on day 3 (first version in brackets): 3 of 3,647 for the least-cost dispatch (5), 13 of 2,761 for N-1 dispatch (142), 8 of 2,305 for B (113), 2 of 326 for
the verified actions (18), 2 of 290 for F (54), and 3 of 119 for S (26), more than 10% at F 14 h (1 of 7) and S 16 h (1 of 2). On day 2, with a first score from day 1
only: 3 of 2,498 for N-1 dispatch, 5 of 155 for F, and 2 of 74 for S. The first score alone missed 40 failures on day 3 and 3 on day 2, the second one 31 and 10. The
shifts lower the number of accurate runs, not the missed share.
Estimates at 25 hours of day 3 (3 or 6 for each, other random numbers): their sums by schedule agree with the direct runs (sum of the six squared z-values 8.1). A
coefficient of variation of 10% needs 4,100 accurate runs (median), 5,300 (mean), and 20,200 (largest, F at 10 h), the screening included, against 9,900, 42,200, and
461,600 for nested_levels.py at the same hours. The slope of rule B is -0.01 with the screening and -0.25 without it. At B 4 h, where the stored direct runs (1.30e-4) lay
well below the estimates, 20 estimates gave 1.64e-4 (standard error 0.10e-4, squared coefficient of variation 0.08) and 1,000,000 new direct runs 1.66e-4 (0.13e-4). At
S 11 h, 24 estimates gave 2.39e-5 (0.08e-5) and 2,500,000 direct runs 1.72e-5 (0.26e-5). Random runs within the 65 most important families and the direct runs for the
other families gave 2.23e-5 (0.13e-5), so the direct count of this hour looks low by chance. An estimate takes 35 to 180 s of processor time.
A second reader repeated the screening of all 144 schedules of day 3 with other random numbers. The second score then missed 26 of the 9,448 failures (none for the
least-cost dispatch, 9 for N-1 dispatch, 9 for B, 4 for the verified actions, 1 for F, and 3 for S), and only 4 of them had been missed before. The number of missed
failures thus hardly depends on the random numbers of the screening, but which failures are missed does.
The 25 hours above contain 8 of the 12 risks for which nested_levels.py needs the most accurate runs on day 3, so they show more gain than a typical hour. At all 144 risks
of day 3 it needs 5,700 (median) and 13,500 (mean). At 24 other hours of day 3, with three new estimates each, this version needs 2,300 (median), 3,200 (mean), and 7,600
(largest), and nested_levels.py 5,800, 8,200, and 20,800. The sums of these estimates by schedule agree with the direct runs (sum of the six squared z-values 6.9).
At F 7 h, the stored direct runs (19 failures, 3.8e-5) lay above the new estimates. With 21 more, the mean of all 24 is 2.26e-5 (0.05e-5). In the 31 most important
families, 62,000 random accurate runs gave 2.22e-5 (0.08e-5) for scores above 0.001, where the estimates gave 2.20e-5 (0.04e-5). They gave another 0.08e-5 for lower
scores, a missed share of 3.5% at an hour where no direct failure was missed.
Versions with other corrections of the score are described in notes.md. No result of day 4 was read for this version: no direct run, no screening, no estimate, and no
score. Known were the ranges of the risks over days 3 and 4 together that the docstrings of nested_levels.py and nested_levels_reference.py state. The second reader saw the
mean stored direct risk of each schedule on day 4 by accident, in one line of the log of an earlier review. The changes after the second reading concern only the number of
training runs that the tables count and this text. They do not touch the method, its settings, the random numbers, or the rules.

Changes after the runs. The program was stored before its run on day 4. This version takes its paths from the place of the file: it imports nested_levels.py of the
repository, reads its score from cascade_models/, reads the two scores of the first version from the npz files that nested_levels.py reads without scikit-learn (the
stored program read the same classifiers from pickle files with scikit-learn), stores its results in build/nested_levels_screened/, and writes its table into
tables/ac_model_studies/. The method, the settings, the seeds, the rules, and the count of the training runs are those of the stored version. The file notes.md
that this description names is not part of the repository. docs/RESULTS.md summarizes the versions that it describes.

Reference. The stored direct runs of every hour (1,000,000 for the least-cost dispatch, of which the first 100,000 give the scored failures, 400,000 for N-1 dispatch, and
500,000 for the others) and, for S, F, and the verified actions, the 2,000,000 new ones of nested_levels_reference.py. These numbers do not depend on the outcomes.
The stored runs of the verified actions include those that accepted the action, so they may hold slightly too few failures. Day 3 shows no clear effect (151 failures in
these runs, where the other runs of the same hours lead to 182 with a standard error of 42). The new runs are free of it and outnumber them.

Rules for the outcome, set in advance
A. Agreement. For each of the six schedules, the sum of the 24 estimated risks is compared with the direct one: first with all direct failures, which tests the complete
   result, and then with those whose second score exceeds 0.001, which tests the estimator alone. In each of the two comparisons, "no difference found" if the sum of the
   six squared z-values has a chi-square probability above 1%.
B. Effort. The accurate runs for a coefficient of variation of 10% are the squared coefficient of variation of the estimates over 0.01 times the accurate runs of one
   estimate, with and without those of the screening. The slope of their logarithm on that of one over the risk is 1 for direct sampling. They "hardly depend on the risk" if
   the 95% upper limit of the slope (2,000 resamples of the risks) lies below 0.25 and "grow more slowly than the square root of one over the risk" if it lies below 0.5.
C. Missed share. The share of the direct failures with a second score of at most 0.001, with its exact 95% interval, for each schedule. A share of at most 10% "holds for every
   schedule" if all six upper limits lie below 10%, "holds for the pooled failures only" if just the one of all schedules together does, and "is not shown" otherwise.
   The hours with a larger share are printed without a rule, since most of them have few failures.
D. The same shares for the score of nested_levels.py on the same failures, calculated after the test from its stored models and screening.
E. Rehearsal of a verification. The estimates of an hour are read one after another by a test that is valid at any stopping time, with the declared relative variance 0.10
   (0.05 in nested_levels.py; here the choice of the accurate runs alone is allowed 0.04), the declared missed share 10%, and the level of the direct verification
   (0.025/24/2). It shows Pr(ENS > 500 MWh) <= 1e-4 as soon as the test rejects 1e-4 (1 - 0.10). "Wrong" if it does so at an hour whose direct runs lie above the
   limit (95% interval).
The gains in accurate runs and processor time are given by classes of the risk without a rule. Single hours are no results of their own.

Limits. One test system, one test day, assumed trip thresholds and outage probabilities (one or two outages in half of the runs), and an AC model that has not been compared
with real cascades. The coefficient of variation is that of 10 or 20 estimates with one screening. It covers no error of the model, no missed share, and no chance in the
screening. The six schedules share the loads and solar output of an hour, so the 144 risks are not independent. Failures of one hour often share their outages, so the
intervals of rule C, which take the failures as independent, are somewhat too narrow.
Seeds: 20261731 (screening), 20261732 (estimates), 20261733 (resamples).
"""
import os, sys, time, argparse, warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, ROOT)
import folders                                                         # puts the folders with code on sys.path
import nested_levels as X                                             # first version: estimator, moves, accurate runs, schedules. Nothing in it is changed.
import numpy as np
from multiprocessing import get_context
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
gd, A, R = X.gd, X.A, X.R
warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ settings, chosen on days 1 to 3
KINDS, NF, NB, FAM, B1, B2, SIZE, code = X.KINDS, X.NF, X.NB, X.FAM, X.B1, X.B2, X.SIZE, X.code
N_FAST, K_FIT = 32, 25                                                # features of the fast model, errors for the linear fit of the loadings
B_MAX, J, B_NEAR, K_NEAR = 3.5, 4, 0.5, 16                            # limits with a smaller distance get J errors beyond them, families with a first trip closer than B_NEAR get K_NEAR random errors
N_AC, SHIFT = 1500, 1.0                                               # expected accurate runs of the screening besides the 187 states, standard deviation of the shifts of the score
SIZES = dict(N0=320000, N=32000, N_PILOT=6000, V_AC=0.04)             # values for nested_levels.py: inputs of the first level, particles, particles of the pilot, relative variance allowed for the choice of the accurate runs
V = 0.10                                                              # declared relative variance of one estimate in the rehearsal of the verification (0.05 in nested_levels.py)
SEED = {"screen": 20261731, "run": 20261732, "boot": 20261733}
N_TRAIN = 434688 + 240 * 187 + 240 * 1500 + 20935                     # accurate runs behind the first score: training runs, AC states of their 240 schedules, and the runs behind the scores that selected the training inputs
MODEL = "screened_score.npz"
OUT = os.environ.get("SCREENED_OUT", os.path.join(ROOT, "build", "nested_levels_screened")); MODELS = os.environ.get("SCREENED_MODELS", os.path.join(ROOT, "cascade_models")); FIRST_MODELS = os.environ.get("FIRST_MODELS", os.path.join(X.ROOT, "cascade_models"))
build = lambda *n: os.path.join(OUT, *n)
# ------------------------------------------------------------------ fast model with corrections from AC states
class Fast:
    """DC cascade with a linear reactive balance at every topology, as in random_accurate_runs.py, for many inputs with different outages at once and with
    corrected loadings and voltages. D and DV hold the differences between the AC model and the fast one at the forecast before any trip. Row 0 is the
    base case, row 1 + b the further difference through the outage of branch b. At every topology the rows of all branches that are out are added."""
    LIMIT, LIMIT_V = 0.3, 0.1                                         # largest sum of the further differences (share of a trip threshold, p.u.)

    def __init__(self, w):
        g, ac = self.g, self.ac = w.g, w.ac; n, nl = g.nb, g.nl; assert np.array_equal(g.f, ac.f) and np.array_equal(g.t, ac.t)
        self.x, self.aA = 1.0 / g.b, np.abs(g.A); pq, pv = self.pq, self.pv = np.flatnonzero(~ac.isreg), np.flatnonzero(ac.isreg); self.pos, self.posv = np.full(n, -1), np.full(n, -1); self.pos[pq], self.posv[pv] = np.arange(pq.size), np.arange(pv.size)
        B = np.zeros((n, n)); np.add.at(B, (ac.Yr, ac.Yc), -ac.yfull.imag); self.yb, self.Vs, self.maxq = -ac.yval.imag, ac.Vset[pv], ac.Qmax[pv]          # reactive injection = B V for equal angles
        self.Bqq, self.Bvq, self.c0, self.Qv0 = B[np.ix_(pq, pq)], B[np.ix_(pv, pq)], -(B[np.ix_(pq, pv)] @ self.Vs), B[np.ix_(pv, pv)] @ self.Vs
        keep, Binv = g.topology(np.zeros(nl, bool))[3:]; self.Bf = np.zeros((n, n)); self.Bf[np.ix_(keep, keep)] = Binv; self.dB = self.Bf[:, g.f] - self.Bf[:, g.t]          # angles for a transfer over the ends of every branch
        self.H = g.b[:, None] * (self.dB[g.f] - self.dB[g.t]); self.adj, pairs = [0] * n, {}; self.ends = list(zip(g.f.tolist(), g.t.tolist()))                              # H[l, k]: flow on l for a transfer over the ends of k
        for l, (a, b) in enumerate(self.ends): self.adj[a] |= 1 << b; self.adj[b] |= 1 << a; pairs.setdefault((min(a, b), max(a, b)), []).append(l)
        self.twins = [pairs[min(e), max(e)] for e in self.ends]; self.voltage_matrices()

    def voltage_matrices(self):
        """Families that keep the network connected, and the inverse matrix of the reactive balance after their outages."""
        g, ac, pos, yb, d = self.g, self.ac, self.pos, self.yb, np.diag(self.H); t = np.flatnonzero(SIZE == 2); a, b = B1[t], B2[t]; ok1 = np.abs(1 - d) > 1e-6; det = (1 - d[a]) * (1 - d[b]) - self.H[a, b] * self.H[b, a]; ok2 = (np.abs(det) > 1e-6) & ok1[a] & ok1[b]
        F = self.whole = np.concatenate([1 + np.flatnonzero(ok1), t[ok2]]); self.place = np.full(NF, -1); self.place[F] = np.arange(F.size); self.split = np.setdiff1d(np.arange(NF), F); m = self.pq.size; self.Mi, self.v0 = np.empty((F.size, m, m), np.float32), np.empty((F.size, m), np.float32)
        for i in range(0, F.size, 500):
            G = F[i:i + 500]; M, c = np.tile(self.Bqq, (G.size, 1, 1)), np.tile(self.c0, (G.size, 1))
            for br in (B1[G], B2[G]):
                u = np.flatnonzero(br >= 0); l = br[u]; e = (g.f[l], g.t[l])
                for j in (0, 1):                                      # the two ends of the branch: rows of the matrix
                    for k in (0, 1):
                        y, r, q = yb[l, 2 * j + k], pos[e[j]], pos[e[k]]; w = (r >= 0) & (q >= 0); np.subtract.at(M, (u[w], r[w], q[w]), y[w]); w = (r >= 0) & (q < 0); np.add.at(c, (u[w], r[w]), y[w] * ac.Vset[e[k][w]])
            Mi = np.linalg.inv(M); self.Mi[i:i + 500] = Mi; self.v0[i:i + 500] = np.einsum("ijk,ik->ij", Mi, c)

    def inputs(self, h, s, E):
        """Loads, solar output, and dispatch for the errors E before the first balance (MW)."""
        g, ac, n = self.g, self.ac, len(E); mL, mS = g.errors(np.concatenate([np.zeros((n, 3)), E], 1).astype(float), float(R.c118.LAMBDA_H[h])); share = 1.0 + s["share"]; mb = mL[:, g.zone]; a = Inputs(); comm = s["pg"] > 1e-6
        a.Pl = share * g.Pload[h] * mb; a.Ql = ac.Qd * (g.Pload[h].sum() / g.Pd.sum()) * mb; a.Ps = g.Psol[h] * mS[:, np.maximum(g.solar_zone_index, 0)]; a.Pl0 = np.maximum(a.Pl, 1e-12); a.Pg = np.tile(s["pg"], (n, 1)); a.comm, a.share, a.cap = comm, share, float((g.Pmax * comm).sum())
        a.net = share * g.Pload[h].sum() - g.Psol[h].sum(); a.change = (a.Pl.sum(1) - a.Ps.sum(1)) / a.net - 1.0; return a

    def balance(self, a, Pg, Pl, Ps):
        """Balance of a connected network, in place (units by headroom, then load shedding; units by output, then solar curtailment). Returns the load shed."""
        load, G = Pl.sum(1), Pg.sum(1); gap = load - Ps.sum(1) - G; need = np.maximum(gap, 0.0); up = a.cap - G; take = np.minimum(need, up); Pg += np.where(up > 1e-12, take / np.maximum(up, 1e-12), 0.0)[:, None] * (self.g.Pmax - Pg) * a.comm; shed, down = need - take, np.maximum(-gap, 0.0)
        if shed.any(): Pl *= (1.0 - np.where(load > 1e-12, shed / np.maximum(load, 1e-12), 0.0))[:, None]
        if down.any():
            take = np.minimum(down, G); Pg *= (1.0 - np.where(G > 1e-12, take / np.maximum(G, 1e-12), 0.0))[:, None]; cut = down - take; sun = Ps.sum(1)
            if cut.any(): Ps *= (1.0 - np.where(sun > 1e-12, cut / np.maximum(sun, 1e-12), 0.0))[:, None]
        return shed

    def islands(self, lost):
        """Number of islands and the island of every bus without the branches lost (sets of buses as bits)."""
        adj, gone = self.adj.copy(), set(lost.tolist())
        for l in gone:
            if all(m in gone for m in self.twins[l]): a, b = self.ends[l]; adj[a] &= ~(1 << b); adj[b] &= ~(1 << a)
        n = len(adj); left, label, K = (1 << n) - 1, np.zeros(n, np.int64), 0
        while left:
            seen = front = left & -left
            while front:
                new = 0
                while front: b = front & -front; new |= adj[b.bit_length() - 1]; front ^= b
                front = new & ~seen; seen |= front
            left &= ~seen
            while K and seen: b = seen & -seen; label[b.bit_length() - 1] = K; seen ^= b
            K += 1
        return K, label

    def voltages(self, lost, dead, q):
        """Voltages of the load buses, reactive outputs, and which load buses have supply, for the reactive injections q without the branches lost."""
        pos, posv, ac, yb = self.pos, self.posv, self.ac, self.yb; M, c, Bvq, Qv = self.Bqq.copy(), self.c0.copy(), self.Bvq.copy(), self.Qv0.copy()
        for l in lost:
            f, t = self.ends[l]
            for i, y in ((f, yb[l, :2]), (t, yb[l, 2:])):
                for j, v in ((f, y[0]), (t, y[1])):
                    if pos[i] >= 0 and pos[j] >= 0: M[pos[i], pos[j]] -= v
                    elif pos[i] >= 0: c[pos[i]] += v * ac.Vset[j]
                    elif pos[j] >= 0: Bvq[posv[i], pos[j]] -= v
                    else: Qv[posv[i]] -= v * ac.Vset[j]
        on = np.ones(self.pq.size)
        if dead is not None: d = np.flatnonzero(dead[self.pq]); M[d] = 0.0; M[d, d] = 1.0; c[d] = 1.0; on[d] = 0.0
        V = np.linalg.solve(M, (c + q[:, self.pq] * on).T).T; Qg = V @ Bvq.T + Qv - q[:, self.pv]
        if dead is not None: Qg[:, dead[self.pv]] = 0.0
        return V, Qg, on

    def loading(self, f, ql, Va, ins):
        """Apparent power at the end with the larger reactive flow as a share of the trip threshold."""
        yb, Vf, Vt = self.yb, Va[:, self.g.f], Va[:, self.g.t]; return np.sqrt(f * f + np.maximum(np.abs(yb[:, 0] * Vf + yb[:, 1] * Vt + ql), np.abs(yb[:, 2] * Vf + yb[:, 3] * Vt + ql)) ** 2 * ins) * self.ac.base / self.g.rating

    def topology(self, a, i, lost, D, DV):
        """State of the inputs i of a without the branches lost (balanced in place): load shed, DC and corrected loadings, angles, losses, voltages, reactive excess, and all bus voltages without the correction."""
        g, ac, n = self.g, self.ac, len(i); Pg, Pl, Ps = a.Pg[i], a.Pl[i], a.Ps[i]; ins = np.ones(g.nl, bool); ins[lost] = False; A = np.eye(lost.size) - self.H[np.ix_(lost, lost)]; dead, live = None, ins
        if lost.size <= 60 and (not lost.size or abs(np.linalg.det(A)) > 1e-7):      # connected: flows from the intact network with the transfer factors
            shed = self.balance(a, Pg, Pl, Ps); th = (Pg @ g.Cg - Pl + Ps) @ self.Bf.T
            if lost.size: th += ((g.b[lost] * (th[:, g.f[lost]] - th[:, g.t[lost]])) @ np.linalg.inv(A).T) @ self.dB[:, lost].T
        else:
            K, label = self.islands(lost); shed = g.balance(label, K, Pg, Pl, Ps, a.comm); keep = np.ones(g.nb, bool); keep[np.unique(label, return_index=True)[1]] = False; keep = np.flatnonzero(keep); B = g.Bfull.copy()
            for l in lost: f, t = self.ends[l]; b = g.b[l]; B[f, f] -= b; B[t, t] -= b; B[f, t] += b; B[t, f] += b
            th = np.zeros((n, g.nb)); th[:, keep] = np.linalg.solve(B[np.ix_(keep, keep)], (Pg @ g.Cg - Pl + Ps)[:, keep].T).T; dead = (np.bincount(label[g.gbus], a.comm, K) == 0)[label]; live = ins & ~dead[g.f]
        a.Pg[i], a.Pl[i], a.Ps[i] = Pg, Pl, Ps; angle = (th[:, g.f] - th[:, g.t]) * ins; F = g.b * angle; f = F / ac.base; ql = 0.5 * f * f * self.x; q = -(ql @ self.aA) - a.Ql[i] * (Pl / a.Pl0[i]); V, Qg, on = self.voltages(lost, dead, q)
        Va = np.empty((n, g.nb)); Va[:, self.pq] = V; Va[:, self.pv] = self.Vs; lq = self.loading(f, ql, Va, ins) + np.clip(D[0] + D[1 + lost].sum(0), -self.LIMIT, self.LIMIT) * live
        return shed, np.abs(F) / g.rating, lq, angle, th, ql, V + (DV[0] + np.clip(DV[1 + lost].sum(0), -self.LIMIT_V, self.LIMIT_V))[self.pq] * on, Qg - self.maxq, Va

    def start(self, a, i, fam, D, DV):
        """As topology() for the first topology of inputs i whose outages (families fam) keep the network connected, all in one set of arrays."""
        g, ac, n, yb = self.g, self.ac, len(i), self.yb; r = np.arange(n); b1, b2 = B1[fam], B2[fam]; one, two = b1 >= 0, b2 >= 0; b1, b2 = np.where(one, b1, 0), np.where(two, b2, 0); Pg, Pl, Ps = a.Pg[i], a.Pl[i], a.Ps[i]; shed = self.balance(a, Pg, Pl, Ps); a.Pg[i], a.Pl[i], a.Ps[i] = Pg, Pl, Ps
        th = (Pg @ g.Cg - Pl + Ps) @ self.Bf.T; F1, F2 = (g.b[b] * (th[r, g.f[b]] - th[r, g.t[b]]) for b in (b1, b2)); F2 = F2 * two; d = np.diag(self.H); h1, h2, h12, h21 = 1 - d[b1], np.where(two, 1 - d[b2], 1.0), self.H[b1, b2] * two, self.H[b2, b1] * two; det = h1 * h2 - h12 * h21
        th += ((h2 * F1 + h12 * F2) / det)[:, None] * self.dB.T[b1] + ((h21 * F1 + h1 * F2) / det * two)[:, None] * self.dB.T[b2]; ins = np.ones((n, g.nl), bool); ins[r, b1] = False; ins[r[two], b2[two]] = False
        angle = (th[:, g.f] - th[:, g.t]) * ins; F = g.b * angle; f = F / ac.base; ql = 0.5 * f * f * self.x; q = -(ql @ self.aA) - a.Ql[i] * (Pl / a.Pl0[i]); p = self.place[fam]; V = self.v0[p] + np.einsum("nij,nj->ni", self.Mi[p], q[:, self.pq])
        Va = np.empty((n, g.nb)); Va[:, self.pq] = V; Va[:, self.pv] = self.Vs; Qg = V @ self.Bvq.T + self.Qv0 - q[:, self.pv]
        for b, u in ((b1, one), (b2, two)):
            for e, j in ((g.f[b], 0), (g.t[b], 2)): w = np.flatnonzero(u & (self.posv[e] >= 0)); l = b[w]; Qg[w, self.posv[e[w]]] -= yb[l, j] * Va[w, g.f[l]] + yb[l, j + 1] * Va[w, g.t[l]]
        more = lambda M, lim: np.clip(M[1 + b1] + np.where(two[:, None], M[1 + b2], 0.0), -lim, lim)
        return shed, np.abs(F) / g.rating, self.loading(f, ql, Va, ins) + np.clip(D[0] + D[1 + b1] + np.where(two[:, None], D[1 + b2], 0.0), -self.LIMIT, self.LIMIT) * ins, angle, th, ql, V + (DV[0] + more(DV, self.LIMIT_V))[:, self.pq], Qg - self.maxq, Va

    def cascade(self, h, s, fam, E, D, DV):
        """Features of complete cascades for the inputs (fam, E), and the most loaded branch at the first topology (-1 if its loading is at most 0.97)."""
        g, n = self.g, len(fam); a = self.inputs(h, s, E); Y = np.zeros((n, N_FAST)); Y[:, 19], Y[:, 20], Y[:, 23] = a.change, a.net / g.Pd.sum(), np.abs(E[:, 1:]).max(1); top = np.full(n, -1); out = np.zeros((n, g.nl), bool); r = np.arange(n)
        for b in (B1[fam], B2[fam]): out[r[b >= 0], b[b >= 0]] = True
        def measures(i, gen, shed, load, lq, angle, th, ql, V, ex, Va):
            trip = lq > 1.0; z = np.stack([load.max(1), lq.max(1), np.abs(angle).max(1) / self.ac.base, (th.max(1) - th.min(1)) / self.ac.base, ql.sum(1), V.min(1), ex.max(1), np.maximum(ex, 0.0).sum(1)], 1); near = ((lq > 0.95) & (lq <= 1.0)).sum(1); Y[i, 16] += shed / a.share
            if gen == 0: Y[i, :8] = z; Y[i, 8:16] = np.maximum(z, 0.0); Y[i, 21] = near; Y[i, 24] = trip.sum(1); Y[i, 31] = (np.maximum(lq - 1.0, 0) * g.rating).sum(1) / 100; top[i] = np.where(z[:, 1] > 0.97, lq.argmax(1), -1)
            else: low = np.minimum(Y[i, 13], z[:, 5]); Y[i, 8:16] = np.maximum(Y[i, 8:16], z); Y[i, 13] = low
            if gen < 2: Y[i, 25:31] = z[:, [1, 5, 3, 4, 7, 2]]
            Y[i, 22] = near; go = trip.any(1); out[i] |= trip; Y[i, 17] += go; return i[go]
        i = np.flatnonzero(self.place[fam] >= 0); later = measures(i, 0, *self.start(a, i, fam[i], D, DV)) if i.size else i; now = np.flatnonzero(self.place[fam] < 0)
        for gen in range(R.c118.MAX_GEN + 1):
            if gen == 1: now = np.concatenate([now, later])
            if not now.size: continue
            k = np.packbits(out[now], axis=1); k = np.concatenate([k, np.zeros((len(k), -k.shape[1] % 8), np.uint8)], 1).view(np.uint64); o = np.lexsort(k.T); k = k[o]; cut = np.flatnonzero((k[1:] != k[:-1]).any(1)) + 1      # groups of equal topology
            now = np.concatenate([measures(i, gen, *self.topology(a, i, np.flatnonzero(out[i[0]]), D, DV)) for i in np.split(now[o], cut)])
        Y[:, 18] = out.sum(1); return Y, top

    def nearest(self, h, s, E, D, DV, n=2, block=200):
        """Distance to the first trip. A linear fit over the errors E gives the corrected loading of every branch at the first topology as a + G e. The distance of a branch from its limit is
        (1 - a)/|G| standard deviations, in the direction G/|G|. Returns the n smallest distances of every family, the branches, and the directions."""
        g, m = self.g, len(E); P = np.linalg.pinv(np.concatenate([np.ones((m, 1)), E], 1)).astype(np.float32); beta, br, u = np.empty((NF, n), np.float32), np.empty((NF, n), np.int16), np.empty((NF, n, E.shape[1]), np.float32)
        def put(F, q):
            c = P @ q; a, G = c[:, 0], c[:, 1:]; L = np.maximum(np.sqrt((G * G).sum(1)), 1e-6); t = (1.0 - a) / L; l = np.argpartition(t, n, axis=1)[:, :n]; r = np.arange(len(F))[:, None]; l = l[r, np.argsort(t[r, l], axis=1)]; beta[F], br[F] = t[r, l], l; u[F] = G.transpose(0, 2, 1)[r, l] / L[r, l][:, :, None]
        a = self.inputs(h, s, E); Pg, Pl, Ps = a.Pg, a.Pl, a.Ps; self.balance(a, Pg, Pl, Ps); th = (Pg @ g.Cg - Pl + Ps) @ self.Bf.T; f32 = np.float32; F0 = (g.b * (th[:, g.f] - th[:, g.t])).astype(f32); Q0 = (a.Ql * (Pl / a.Pl0)).astype(f32); H, d, yb = self.H.astype(f32), np.diag(self.H), self.yb.astype(f32); base = f32(self.ac.base); D = D.astype(f32)
        for i in range(0, self.whole.size, block):
            F = self.whole[i:i + block]; b1, b2 = B1[F], B2[F]; k = F.size; r = np.arange(k); two = b2 >= 0; b2 = np.where(two, b2, 0); F1, F2 = F0[:, b1].T, F0[:, b2].T * two[:, None]; h1, h2, h12, h21 = 1 - d[b1], np.where(two, 1 - d[b2], 1.0), self.H[b1, b2] * two, self.H[b2, b1] * two; det = h1 * h2 - h12 * h21
            x1, x2 = ((h2[:, None] * F1 + h12[:, None] * F2) / det[:, None]).astype(f32), ((h21[:, None] * F1 + h1[:, None] * F2) / det[:, None] * two[:, None]).astype(f32); P_ = F0[None] + x1[:, :, None] * H[:, b1].T[:, None, :] + x2[:, :, None] * H[:, b2].T[:, None, :]; P_[r, :, b1] = 0; P_[r[two], :, b2[two]] = 0
            f = P_ / base; ql = 0.5 * f * f * self.x.astype(f32); q = -(ql @ self.aA.astype(f32)) - Q0[None]; Va = np.empty((k, m, g.nb), f32); Va[:, :, self.pq] = self.v0[i:i + block][:, None, :] + q[:, :, self.pq] @ self.Mi[i:i + block].transpose(0, 2, 1); Va[:, :, self.pv] = self.Vs; Vf, Vt = Va[:, :, g.f], Va[:, :, g.t]
            qq = np.maximum(np.abs(yb[:, 0] * Vf + yb[:, 1] * Vt + ql), np.abs(yb[:, 2] * Vf + yb[:, 3] * Vt + ql)); c = np.clip(D[0] + D[1 + b1] + np.where(two[:, None], D[1 + b2], 0), -self.LIMIT, self.LIMIT)
            for z in (qq, ): z[r, :, b1] = 0; z[r[two], :, b2[two]] = 0
            c[r, b1] = 0; c[r[two], b2[two]] = 0; put(F, np.sqrt(f * f + qq * qq) * (base / g.rating).astype(f32) + c[:, None, :])
        for F in self.split: a = self.inputs(h, s, E); put(np.array([F]), self.topology(a, np.arange(m), np.array(FAM[F], int), D, DV)[2][None].astype(f32))
        return beta, br, u


class Inputs: pass


def corrections(c):
    """Differences between the AC and the fast model at the forecast, before any trip: 187 AC states (no outage and every single outage). Loadings as shares of the trip threshold, voltages of all buses."""
    d, h, k = c; W = A.W = R.W.w[d]; ac, fast, s, st0 = W.ac, FAST[d], R.W.sched[c], W.state(h, k); Pl, Ql, Ps = (x[0] for x in W.inputs(h, np.zeros((1, 16)))); D, DV = np.zeros((1 + NB, NB), np.float32), np.zeros((1 + NB, W.g.nb), np.float32); zero = np.zeros((1 + NB, NB), np.float32), np.zeros((1 + NB, W.g.nb), np.float32)
    for f in range(1 + NB):
        st = st0.copy(); st.Pl, st.Ql, st.Ps = Pl.copy(), Ql.copy(), Ps.copy(); ins = ac.status.copy(); ins[np.array(FAM[f], int)] = False
        with np.errstate(all="ignore"): top = ac.topology(ins); live = ac.settle(top, st, dict.fromkeys(A.acqss.COUNTS, 0), np.zeros(4), None); Sf, St = A.acqss.ACGrid.flows(ac, st, ins, live[top[1]])
        r = fast.topology(fast.inputs(h, s, np.zeros((1, 13))), np.zeros(1, int), np.array(FAM[f], int), *zero); D[f] = np.maximum(np.abs(Sf), np.abs(St)) / ac.rate - r[2][0]; DV[f] = st.V - r[8][0]
    D[1:] -= D[0]; DV[1:] -= DV[0]; D[1 + np.arange(NB), np.arange(NB)] = 0.0; return D, DV


def features(c, fam, E, cor, block=1000):
    """Features of the first score: the fast model's 32 and five of the outages in the forecast base case; and the most loaded branch at the first topology."""
    d, h, k = c; m = N_FAST; Y, key = np.empty((len(fam), m + 5), np.float32), np.empty(len(fam), np.int16); o = np.argsort(fam, kind="stable")
    for i in range(0, len(fam), block): j = o[i:i + block]; Y[j, :m], key[j] = FAST[d].cascade(h, R.W.sched[c], fam[j], E[j].astype(float), *cor)
    L, on, spare = X.base_case(d, h, k); a, b = L[B1[fam]], L[B2[fam]]; Y[:, m], Y[:, m + 1], Y[:, m + 2], Y[:, m + 3], Y[:, m + 4] = SIZE[fam], np.maximum(a, b), a + b, on, spare; return Y, key


# ------------------------------------------------------------------ scores: boosted trees as arrays
_BIT = np.zeros(37, np.int64); _BIT[[pow(2, i, 37) for i in range(32)]] = np.arange(32)      # place of the only bit of a number below 2^32
def trees(name):
    with np.load(os.path.join(MODELS, name)) as z: return {k: z[k] for k in z.files}


def probability(T, Y, block=4096):
    """Mean probability of the classifiers in T for the rows of Y. Each classifier is a sum of trees with at most 32 leaves (fitted with scikit-learn, stored as arrays). For every inner node T holds the
    column, the threshold, the side of missing values, and the leaves that remain if the row goes to the right, as bits. The leaf of a row is the first one that remains."""
    out = np.zeros(len(Y)); K = len(T["base"]); first, start, col, thr, mis, keep, val = (T[k] for k in ("first", "start", "col", "thr", "mis", "keep", "val"))
    for i in range(0, len(Y), block):
        Z = np.asfortranarray(Y[i:i + block]).astype(np.float64); n = len(Z); C = [Z[:, j] for j in range(Z.shape[1])]; nan = [np.isnan(z) for z in C]; nan = [z if z.any() else None for z in nan]; p = np.zeros(n)
        for k in range(K):
            f = np.full(n, T["base"][k])
            for t in range(start[k], start[k + 1]):
                m = np.full(n, 0xFFFFFFFF, np.uint32)
                for a in range(first[t], first[t + 1]):
                    c = col[a]; left = C[c] <= thr[a]
                    if mis[a] and nan[c] is not None: left |= nan[c]
                    m &= (np.uint32(0) - left.astype(np.uint32)) | keep[a]
                f += val[t][_BIT[(m & (np.uint32(0) - m)).astype(np.int64) % 37]]
            p += 1.0 / (1.0 + np.exp(-f))
        out[i:i + block] = p / K
    return out


# ------------------------------------------------------------------ screening of a schedule
def screening_errors(rng, beta, u, split):
    """Errors at which the first score is calculated: the forecast, J errors beyond each of the nearest limits (stratified in the direction of the limit, random in the others), and
    K_NEAR random errors for families that trip near the forecast. Returns families, errors, and kind (0 forecast, 1 and 2 limits, 9 random)."""
    i = np.flatnonzero((beta[:, 0] < B_MAX) | split | (SIZE < 2)); dim = u.shape[2]; fam, E, kind = [i], [np.zeros((i.size, dim))], [np.zeros(i.size, int)]
    for j in range(beta.shape[1]):
        i = np.repeat(np.flatnonzero((beta[:, j] < B_MAX) | (SIZE < 2)), J); v = u[i, j].astype(float); p = (np.tile(np.arange(J), i.size // J) + rng.random(i.size)) / J; z = rng.standard_normal((i.size, dim))
        t = -ndtri(np.clip(ndtr(-beta[i, j].astype(float)) * p, 1e-15, 1 - 1e-12)); fam.append(i); E.append(z + (t - (z * v).sum(1))[:, None] * v); kind.append(np.full(i.size, 1 + j))
    i = np.repeat(np.flatnonzero(beta[:, 0] < B_NEAR), K_NEAR); fam.append(i); E.append(X.WIDE * rng.standard_normal((i.size, dim))); kind.append(np.full(i.size, 9)); return np.concatenate(fam), np.concatenate(E).astype(np.float32), np.concatenate(kind)


def family_means(fam, kind, s, beta, br, split):
    """Estimated probability of failure of every family from the scores s of the screening errors: the sum over its limits of the probability beyond the limit times the mean score there, or the
    mean over the random errors if larger. Families without errors get the probability of their nearest limit times the mean score beyond it in the other families with this limit."""
    part, done, has = np.zeros(NF), np.zeros(NF, bool), None; done[fam] = True
    for j in range(beta.shape[1]):
        i = kind == 1 + j; n = np.bincount(fam[i], minlength=NF); a = np.bincount(fam[i], s[i], NF) / np.maximum(n, 1); part += ndtr(-beta[:, j].astype(float)) * a
        if j == 0: first, has = a, n > 0
    i = kind == 9; m = np.maximum(part, np.bincount(fam[i], s[i], NF) / np.maximum(np.bincount(fam[i], minlength=NF), 1)); l = br[:, 0].astype(int); n = np.bincount(l[has], minlength=NB); t = np.where(n > 0, np.bincount(l[has], first[has], NB) / np.maximum(n, 1), first[has].mean())
    i = kind == 0; z = np.zeros(NF); z[fam[i]] = s[i]; m = np.where(done, m, ndtr(-beta[:, 0].astype(float)) * t[l]); return np.where(split, np.maximum(m, z), m)


def mass(fam, kind, beta, split):
    """Probability of the part of the input distribution for which every screening error stands."""
    mu = R.W.mu / R.W.mu.sum(); b = np.where(kind == 2, beta[fam, 1], beta[fam, 0]).astype(float)
    return mu[fam] * np.where(kind == 9, 1.0 / K_NEAR, np.where(kind == 0, split[fam].astype(float), ndtr(-b) / J))


def prepare(c):
    """Screening of a schedule, once for all its estimates: corrections of the fast model, distances of all families to the first trip, first scores at the screening errors, about N_AC AC runs of them,
    drawn with probabilities proportional to their mass times the root of the first score, the shifts of the score, and the family means of the second score."""
    d, h, k = c; rng = np.random.default_rng([SEED["screen"], d, h, code(k)]); t = [time.process_time()]; cor = corrections(c); t.append(time.process_time()); fast = FAST[d]; split = np.zeros(NF, bool); split[fast.split] = True
    beta, br, u = fast.nearest(h, R.W.sched[c], np.concatenate([np.zeros((1, 13)), rng.standard_normal((K_FIT - 1, 13))]), *cor); fam, E, kind = screening_errors(rng, beta, u, split); Y, key = features(c, fam, E, cor); s = probability(W1, Y)
    a = mass(fam, kind, beta, split) * np.sqrt(s) * (s > X.S_LOW); lo, hi = 1e-6, 1e15
    for _ in range(120): x = np.sqrt(lo * hi); lo, hi = (x, hi) if np.minimum(1.0, x * a).sum() < N_AC else (lo, x)
    i = np.flatnonzero(rng.random(len(s)) < np.minimum(1.0, lo * a)); t.append(time.process_time()); loss, two = X.accurate(*c, fam[i], E[i]) if i.size else (np.zeros(0), np.zeros(0, bool)); t.append(time.process_time())
    T = shifts(s[i], key[i], fam[i], loss > X.ELL); second = family_means(fam, kind, corrected(s, key, fam, T), beta, br, split); e = time.process_time()
    return c, dict(D=cor[0], DV=cor[1], shift=T, second=second, first=family_means(fam, kind, s, beta, br, split), runs=187 + len(i), cascades=187 + len(i) + int(two.sum()), fast=len(fam), found=int((loss > X.ELL).sum()), expected=float(s[i].sum()), sec=(t[2] - t[1] + e - t[3], t[1] - t[0] + t[3] - t[2]))


def shifts(s, key, fam, failed):
    """Second score: the logit of the first score plus a shift for the schedule, for the first trip (the most loaded branch at the first topology, NB if none is near its limit), and for the first trip together with each of the
    initiating outages. The shifts are the most probable ones for independent normal priors with mean 0 and standard deviation SHIFT and the AC runs of the screening (penalized logistic regression).
    Returns their table by first trip (row) and outage (column; the last one holds the shift of the schedule plus that of the first trip)."""
    n, w, k = len(s), NB + 1, np.where(key >= 0, key, NB).astype(int)
    if not n: return np.zeros((w, w), np.float32)
    z, y, a, b = X.logit(s), failed.astype(float), B1[fam], B2[fam]
    col = np.concatenate([np.zeros(n, int), 1 + k, 1 + w + k * w + np.where(a >= 0, a, NB), 1 + w + k * w + np.where(b >= 0, b, NB)]); val = SHIFT * np.concatenate([np.ones(2 * n), a >= 0, b >= 0])
    use, at = np.unique(col, return_inverse=True); M = sparse.csr_matrix((val, (np.tile(np.arange(n), 4), at)), shape=(n, use.size)); Mt = M.T.tocsr()
    def f(v): e = z + M @ v; return np.logaddexp(0, e).sum() - e @ y + v @ v / 2, Mt @ (1 / (1 + np.exp(-e)) - y) + v
    t = np.zeros(1 + w + w * w); t[use] = SHIFT * minimize(f, np.zeros(use.size), jac=True, method="L-BFGS-B", options=dict(maxiter=300)).x; T = t[1 + w:].reshape(w, w); T[:, NB] = t[0] + t[1:1 + w]; return T.astype(np.float32)


def corrected(s, key, fam, T):
    k, a, b = np.where(key >= 0, key, NB), B1[fam], B2[fam]; return 1.0 / (1.0 + np.exp(-(X.logit(s) + T[k, NB] + np.where(a >= 0, T[k, a], 0.0) + np.where(b >= 0, T[k, b], 0.0))))


def both_scores(c, fam, E):
    q = X.PREP[c]; Y, key = features(c, fam, E, (q["D"], q["DV"])); s = probability(W1, Y); return s, corrected(s, key, fam, q["shift"])
def score(d, h, k, fam, E): return both_scores((d, h, k), fam, E)[1]      # takes the place of the score of nested_levels.py


# ------------------------------------------------------------------ processes
class Stored(dict):
    """Screening results of the cases, read when they are needed. The last three are kept."""
    def __init__(self, folder): super().__init__(); self.folder = folder
    def __missing__(self, c):
        while len(self) > 2: self.pop(next(iter(self)))
        self[c] = q = gd.load(os.path.join(self.folder, f"screening_{c[2]}_{c[1]}.pkl")); return q


def _init(day, sched, folder, shift):
    """A worker: schedules, fast model, both scores, and the estimator of nested_levels.py with this score, screening, and seed."""
    global FAST, W1
    R._init([day], sched); FAST = {day: Fast(R.W.w[day])}; W1 = trees(MODEL); SEED["screen"] += shift; X.SEED["run"], X.PREP, X.score = SEED["run"] + shift, Stored(folder), score
    for name, value in SIZES.items(): setattr(X, name, value)
def _estimate(a): return a[0], X.estimate(*a)


def run(day, procs, wanted, reps, name, shift=0):
    """Stage run: screening and estimates. Every screening and the estimates of every risk are stored when they are complete, and a new call goes on with the same random numbers."""
    S = X.schedules(day); cases = [(day, h, k) for h, k in wanted if (day, h, k) in S]; folder = build(name); os.makedirs(folder, exist_ok=True); t0 = time.time(); file = lambda c, n="": os.path.join(folder, f"{n}{c[2]}_{c[1]}.pkl"); done = lambda n: [c for c in cases if not os.path.exists(file(c, n))]
    with get_context("spawn").Pool(procs, _init, (day, S, folder, shift)) as pool:
        for c, q in pool.imap_unordered(prepare, done("screening_"), chunksize=1): gd.store(file(c, "screening_"), q)
        q = [gd.load(file(c, "screening_")) for c in cases]; print(f"day {day}: screening of {len(q)} schedules, {np.mean([a['runs'] for a in q]):.0f} AC and {np.mean([a['fast'] for a in q]):.0f} fast runs, {np.mean([a['sec'][1] for a in q]):.1f} and {np.mean([a['sec'][0] for a in q]):.1f} s each, {time.time()-t0:.0f} s", flush=True); del q
        res = {c: [] for c in done("")}; count = {c: reps or X.REPS[c[2]] for c in res}
        for c, x in pool.imap_unordered(_estimate, [(c, j) for c in res for j in range(count[c])], chunksize=1):
            res[c].append(x)
            if len(res[c]) < count[c]: continue
            r = sorted(res.pop(c), key=lambda a: a["j"]); gd.store(file(c), r); p = np.array([a["p"] for a in r]); mean = lambda f: np.mean([f(a) for a in r])
            print(f"  {c[1]:2d} h {str(c[2]):>3}: {p.mean():.2e}, coefficient of variation {p.std(ddof=1)/max(p.mean(), 1e-30):.3f}, levels {min(len(a['T']) for a in r)} to {max(len(a['T']) for a in r)}, {mean(lambda a: a['runs']):.0f} AC and {mean(lambda a: a['fast']):.0f} fast runs, {mean(lambda a: a['sec'][1]):.0f} and {mean(lambda a: a['sec'][0]):.0f} s, {time.time()-t0:.0f} s", flush=True)
    print(f"day {day}: {len(cases)} cases stored, {time.time()-t0:.0f} s", flush=True)


# ------------------------------------------------------------------ scores of the direct failures
def _direct(a):
    """Both scores of the failures of one case."""
    c, fam, E = a; return (c, *both_scores(c, fam, E)) if len(fam) else (c, np.zeros(0), np.zeros(0))


def _init_first(day, sched, models): X._init([day], sched, models, {})
def _first_version(a):
    """Second score of nested_levels.py for the failures of one case, with the screening q of that program (made here if it is not stored)."""
    c, fam, E, q = a; q = X.prepare(c)[1] if q is None else q; return c, (X.predict(X.W2, X.second_features(X.features(*c, fam, E), fam, q)) if len(fam) else np.zeros(0))


def direct(day, procs, name, first_models, partial=False):
    """Stage direct: the failures of the direct runs that nested_levels.py and nested_levels_reference.py have stored, with the scores of this version and of the first one.
    It stops if estimates or new direct runs are missing, since the rules are for the complete test. With partial, it goes on with what is stored (design day)."""
    t0 = time.time(); S = X.schedules(day); folder = build(name); old = X.build(f"day{day}"); D = gd.load(os.path.join(old, "direct.pkl")); out = {}; p = os.path.join(old, "screening.pkl"); Q = gd.load(p) if os.path.exists(p) else {}
    missing = [c for c in S if not os.path.exists(os.path.join(folder, f"{c[2]}_{c[1]}.pkl"))]
    if missing and not partial: raise SystemExit(f"{len(missing)} of {len(S)} risks have no complete estimates in {folder}. Run the stage run again.")
    for k in KINDS:
        p = os.path.join(old, f"reference_{k}.pkl"); new = gd.load(p) if k in ("S", "F", "act") and os.path.exists(p) else {}
        if k in ("S", "F", "act") and not new and not partial: raise SystemExit(f"{p} does not exist. Run nested_levels_reference.py first.")
        print(f"   {X.NAMES[k]}: " + (f"{next(iter(new.values()))['n']:,} new direct runs an hour with the stored ones" if new else "stored direct runs"), flush=True)
        for c, v in D.items():
            if c[2] != k or not os.path.exists(os.path.join(folder, f"{k}_{c[1]}.pkl")): continue
            a = dict(fam=np.asarray(v["fam"]).astype(int), E=v["E"], loss=v["loss"], n=v["n"], K=v["all_k"] if k == 0 else len(v["fam"]), M=v["all_n"] if k == 0 else v["n"], sec=v["sec"])      # K failures of M runs; inputs and scores for those of the first n
            if c in new: r = new[c]; a = dict(fam=np.concatenate([a["fam"], r["fam"]]), E=np.concatenate([a["E"], r["E"]]), loss=np.concatenate([a["loss"], r["loss"]]), n=a["n"] + r["n"], K=a["K"] + len(r["fam"]), M=a["M"] + r["n"], sec=(a["sec"] * a["M"] + r["sec"]) / (a["M"] + r["n"]))
            out[c] = a
    with get_context("spawn").Pool(procs, _init, (day, S, folder, 0)) as pool:
        for c, s1, s in pool.imap_unordered(_direct, [(c, v["fam"], v["E"]) for c, v in out.items()], chunksize=1): out[c]["screened"], out[c]["score"] = s1, s
    with get_context("spawn").Pool(procs, _init_first, (day, S, [X.load_score(os.path.join(first_models, n)) for n in X.SCORES])) as pool:
        for c, s in pool.imap_unordered(_first_version, [(c, v["fam"], v["E"], Q.get(c)) for c, v in out.items()], chunksize=1): out[c]["first_version"] = s
    both = [np.abs(D[c]["score"]["second"] - out[c]["first_version"][:len(D[c]["fam"])]).max() for c in out if "score" in D[c] and len(D[c]["fam"])]; gd.store(os.path.join(folder, "direct.pkl"), out)
    print(f"day {day}: scores of {sum(len(v['fam']) for v in out.values())} failures stored, {time.time()-t0:.0f} s; largest difference from the stored scores of the first version {max(both, default=np.nan):.1e}", flush=True)


# ------------------------------------------------------------------ outcome
def tables(day, name):
    """Stage tables: all results and the outcome by the preset rules."""
    from scipy import stats
    X.V = V; P = lambda *a: print(*a, flush=True); rng = np.random.default_rng(SEED["boot"]); folder = build(name); ref = gd.load(os.path.join(folder, "direct.pkl")); C = {}
    for c, q in ref.items():
        r = gd.load(os.path.join(folder, f"{c[2]}_{c[1]}.pkl")); g = gd.load(os.path.join(folder, f"screening_{c[2]}_{c[1]}.pkl")); p = np.array([a["p"] for a in r]); low, old = q["score"] <= X.S_LOW, q["first_version"] <= X.S_LOW; arr = lambda f: np.array([f(a) for a in r])
        C[c] = x = dict(p=p, m=p.mean(), v=p.var(ddof=1), J=len(p), runs=arr(lambda a: a["runs"]), casc=arr(lambda a: a["cascades"]), fast=arr(lambda a: a["fast"]), sec=arr(lambda a: a["sec"]), levels=np.mean([len(a["T"]) for a in r]), moved=np.mean([np.mean(a["moved"]) for a in r if a["moved"]] or [np.nan]), K=q["K"], M=q["M"], k=len(low), n=q["n"], low=int(low.sum()), old=int(old.sum()), direct_sec=q["sec"], pre={a: g[a] for a in ("runs", "cascades", "fast", "sec")})
        x["cv2"] = x["v"] / x["m"] ** 2 if x["m"] else np.nan; x["bare"] = x["cv2"] * x["runs"].mean() / 0.01; x["need"] = x["bare"] + x["pre"]["runs"]; x["direct"] = (1 - x["m"]) / max(x["m"], 1e-30) / 0.01; x["work"] = x["cv2"] * x["sec"].sum(1).mean() / 0.01 + sum(x["pre"]["sec"]); x["fastn"] = x["cv2"] * x["fast"].mean() / 0.01 + x["pre"]["fast"]
    cases = sorted(C, key=lambda c: (code(c[2]), c[1])); kinds = [k for k in KINDS if any(c[2] == k for c in cases)]; u = [C[c] for c in cases]; of = lambda k: [C[c] for c in cases if k is None or c[2] == k]; label = lambda k: f"{X.NAMES[k] if k is not None else 'all schedules':<54}"
    P("=" * 100); P(f"Nested levels with a screened score, day {day}, {len(cases)} hourly risks, {sum(a['J'] for a in u)} estimates"); P("=" * 100)
    P("1. Agreement with direct sampling (sum over the hours of each schedule)")
    for text, K, M in (("all direct failures", "K", "M"), (f"direct failures with a score above {X.S_LOW:g}", "high", "n")):
        z = []; P(f"   {text}")
        for k in kinds:
            x = of(k); cnt = [a["K"] if K == "K" else a["k"] - a["low"] for a in x]; e, f = sum(a["m"] for a in x), sum(b / a[M] for a, b in zip(x, cnt)); se = np.sqrt(sum(a["v"] / a["J"] for a in x) + sum(max(b, 1) / a[M] ** 2 for a, b in zip(x, cnt))); z.append((e - f) / se)
            P(f"      {label(k)} mean risk {e/len(x):.2e} ({min(a['m'] for a in x):.1e} to {max(a['m'] for a in x):.1e}), direct {f/len(x):.2e} ({sum(cnt)} failures), ratio {e/max(f, 1e-30):.3f} (standard error {se/max(f, 1e-30):.3f}), z {z[-1]:+.2f}")
        q = float(np.square(z).sum()); pv = float(stats.chi2.sf(q, len(z))); P(f"      chi-square {q:.1f} with {len(z)} degrees of freedom, p = {pv:.4f}; OUTCOME BY THE PRESET RULE (1% level): {'no difference found' if pv > 0.01 else 'a difference is found'}")
    far = [(c, stats.binom.cdf(a["K"], a["M"], min(a["m"], 1)), stats.binom.sf(a["K"] - 1, a["M"], min(a["m"], 1))) for c, a in zip(cases, u)]; P(f"   hourly risks whose direct count lies outside its central 99% range given the estimate (standard error of the estimate not counted): {sum(min(a, b) < 0.005 for _, a, b in far)} of {len(u)}")
    pos = [a for a in u if a["m"] > 0]; P("2. Accurate runs for a 10% coefficient of variation of one hourly risk" + (f" ({len(u) - len(pos)} risks with an estimate of 0 are left out)" if len(pos) < len(u) else "")); x = np.log10([1 / a["m"] for a in pos]); every = np.arange(len(pos)); B = [rng.integers(0, len(x), len(x)) for _ in range(2000)]; low95 = {}
    for text, key in (("with the screening", "need"), ("without the screening", "bare"), ("processor time, with the screening", "work")):
        y = np.log10([a[key] for a in pos]); fit = lambda i: np.polyfit(x[i], y[i], 1)[0]; b = low95[key] = np.quantile([fit(i) for i in B], [0.025, 0.975]); P(f"   slope of the logarithm on that of one over the risk, {text}: {fit(every):.3f} [{b[0]:.3f}, {b[1]:.3f}] (direct sampling 1)")
    for text, key in (("with the screening", "need"), ("without the screening", "bare")): b = low95[key][1]; P(f"   OUTCOME BY THE PRESET RULE, {text}: the number of accurate runs {'hardly depends on the risk' if b < 0.25 else 'grows more slowly than the square root of one over the risk' if b < 0.5 else 'is not shown to grow more slowly than the square root of one over the risk'}")
    for lo, hi in ((1e-3, 1), (1e-4, 1e-3), (1e-5, 1e-4), (0, 1e-5)):
        g = [a for a in pos if lo <= a["m"] < hi]
        if not g: continue
        s = lambda key: np.array([a[key] for a in g]); dt = np.array([a["direct"] * a["direct_sec"] for a in g]); i = [rng.integers(0, len(g), len(g)) for _ in range(2000)]; r1, r2, w = s("direct"), s("need"), s("work"); q = np.quantile([r1[j].sum() / r2[j].sum() for j in i], [0.025, 0.975]); t = np.quantile([dt[j].sum() / w[j].sum() for j in i], [0.025, 0.975])
        P(f"   risks {lo:g} to {hi:g}: {len(g)} risks, levels {np.mean(s('levels')):.1f}, one estimate {np.mean([a['runs'].mean() for a in g]):.0f} accurate and {np.mean([a['fast'].mean() for a in g]):.0f} fast runs, {np.mean([a['sec'].sum(1).mean() for a in g]):.0f} s, coefficient of variation {np.sqrt(np.mean(s('cv2'))):.3f} (largest {np.sqrt(s('cv2').max()):.3f}); "
          f"for 10%: {r2.mean():.0f} accurate runs (median {np.median(r2):.0f}, largest {r2.max():.0f}) against {r1.mean():.3g} direct ones, ratio {r1.sum()/r2.sum():.0f} [{q[0]:.0f}, {q[1]:.0f}]; {w.mean():.0f} s against {dt.mean():.0f} s, ratio {dt.sum()/w.sum():.1f} [{t[0]:.1f}, {t[1]:.1f}]; fast runs {np.mean(s('fastn')):.3g}")
    tot, need = sum(a["direct"] for a in pos), sum(a["need"] for a in pos); P(f"   all {len(pos)} risks: direct {tot:.3e}, levels {need:.3e}, ratio {tot/need:.0f}, with the {N_TRAIN} accurate runs behind the first score counted once {tot/(need+N_TRAIN):.0f}; coefficient of variation above 0.10 at {sum(a['cv2'] > 0.01 for a in pos)} and above 0.20 at {sum(a['cv2'] > 0.04 for a in pos)} risks; "
      f"more than 15,000 accurate runs at {[(c[1], c[2]) for c in cases if C[c]['need'] > 15000]}; second cascades {100*sum(a['casc'].sum()-a['runs'].sum() for a in u)/sum(a['runs'].sum() for a in u):.1f}% more")
    P(f"3. Share of the direct failures with a score of at most {X.S_LOW:g} (no accurate run there)"); out = {}
    for text, key in (("this version", "low"), ("first version (nested_levels.py)", "old")):
        P(f"   {text}")
        for k in kinds + [None]:
            x = of(k); a, n = sum(b[key] for b in x), sum(b["k"] for b in x); lo, hi = X.exact(a, n); out[key, k] = hi; P(f"      {label(k)} {a} of {n}, {100*a/max(n, 1):.2f}% [{100*lo:.2f}, {100*hi:.2f}]" + (f"; hours above {100*X.CHI:.0f}%: {[(c[1], '%d of %d' % (C[c][key], C[c]['k'])) for c in cases if c[2] == k and C[c][key] > X.CHI * C[c]['k']] or 'none'}" if k is not None else ""))
    ok = all(out["low", k] < X.CHI for k in kinds); P(f"   OUTCOME BY THE PRESET RULE: a missed share of at most {100*X.CHI:.0f}% {'holds for every schedule' if ok else 'holds for the pooled failures only' if out['low', None] < X.CHI else 'is not shown'}")
    P(f"4. Rehearsal of the verification of Pr(ENS > {X.ELL:g} MWh) <= {X.EPS:g} with the declared relative variance {X.V} and missed share {X.CHI}, level {X.LEVEL:.2e} for each hour"); wrong = 0
    for k in kinds:
        g = [c for c in cases if c[2] == k]; r = {c: X.verification(C[c]["p"]) for c in g}; ok = [c for c in g if r[c]]; hi = [c for c in g if X.exact(C[c]["K"], C[c]["M"])[0] > X.EPS]; wrong += sum(1 for c in hi if r[c]); n = [int(C[c]["runs"][:r[c]].sum() + C[c]["pre"]["runs"]) for c in ok]; sec = [C[c]["sec"][:r[c]].sum() + sum(C[c]["pre"]["sec"]) for c in ok]
        P(f"   {label(k)} limit shown at {len(ok)} of {len(g)} hours" + (f" with {np.mean(n):.0f} accurate runs ({min(n)} to {max(n)}), {np.mean([r[c] for c in ok]):.1f} estimates, and {np.mean(sec):.0f} s each" if ok else "") + f"; hours whose direct risk lies above the limit (95% interval): {len(hi)}, shown there {sum(1 for c in hi if r[c])}" + (f"; not shown at {[c[1] for c in g if not r[c]]}" if 0 < len(g) - len(ok) < 12 else ""))
    P(f"   OUTCOME BY THE PRESET RULE: {'the limit was shown at no hour whose direct risk lies above it' if wrong == 0 else f'WRONG at {wrong} hours'}; risks with an estimated relative variance above {X.V}: {sum(a['cv2'] > X.V for a in u)} of {len(u)}")
    P(f"5. Screening of a schedule: {np.mean([a['pre']['runs'] for a in u]):.0f} accurate and {np.mean([a['pre']['fast'] for a in u]):.0f} fast runs, {np.mean([a['pre']['sec'][1] for a in u]):.1f} and {np.mean([a['pre']['sec'][0] for a in u]):.1f} s; accepted moves {100*np.nanmean([a['moved'] for a in u]):.0f}%; processor time of all estimates {sum(a['sec'].sum() for a in u)/3600:.1f} core-hours")
    with open(folders.table("ac_model_studies", f"{name}_ac_nested_levels_screened.dat") if name == f"day{day}" else os.path.join(folder, "nested_levels_screened.dat"), "w") as f:
        f.write("h schedule risk cv levels runs fast sec screening_runs need10 direct10 direct_k direct_n scored_k scored_n low low_first\n")
        for c in cases: a = C[c]; f.write(f"{c[1]} {c[2]} {a['m']:.6e} {np.sqrt(a['cv2']):.4f} {a['levels']:.2f} {a['runs'].mean():.1f} {a['fast'].mean():.0f} {a['sec'].sum(1).mean():.2f} {a['pre']['runs']} {a['need']:.1f} {a['direct']:.4e} {a['K']} {a['M']} {a['k']} {a['n']} {a['low']} {a['old']}\n")
    return C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="all", choices=["all", "run", "direct", "tables"]); ap.add_argument("--day", type=int, default=4); ap.add_argument("--procs", type=int, default=32); ap.add_argument("--hours", default=""); ap.add_argument("--kinds", default="")
    ap.add_argument("--reps", type=int, default=0); ap.add_argument("--name", default=""); ap.add_argument("--seed_shift", type=int, default=0, help="other random numbers, for design runs")
    ap.add_argument("--partial", action="store_true", help="stage direct with the stored estimates and direct runs only, for design runs"); a = ap.parse_args(); t0 = time.time(); name = a.name or f"day{a.day}"
    if a.stage in ("all", "run"): run(a.day, a.procs, [(h, k) for h in ([int(x) for x in a.hours.split(",")] if a.hours else range(24)) for k in ([0 if x == "0" else x for x in a.kinds.split(",")] if a.kinds else KINDS)], a.reps, name, a.seed_shift)
    if a.stage in ("all", "direct"): direct(a.day, a.procs, name, FIRST_MODELS, a.partial)
    if a.stage in ("all", "tables"): tables(a.day, name)
    print(f"elapsed {time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
