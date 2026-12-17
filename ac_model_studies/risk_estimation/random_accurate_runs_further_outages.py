#!/usr/bin/env python3
"""Random accurate runs with a learned score in a cascade model with further outages of branches next to a lost one, whose number follows from the outage
records of one utility: does the gain over direct sampling remain? (IEEE 118-bus system, AC model, schedule without action, one day)

Run:   python3 -u -B random_accurate_runs_further_outages.py --stage STAGE --out FOLDER [--repo ROOT] [--procs 18]
  --stage train      training runs on days 1 and 2 and the first classifier; the stages practice and test need them in the same FOLDER
  --stage practice   three hours of day 2 with fewer runs and other seeds, a test of the code of the stage test
  --stage test       day 7
  --stage tables     prints the tables, the outcome, and the last line again from the stored files
  --out FOLDER       folder for all results; nothing is written elsewhere
  --repo ROOT        root of the repository, if this file does not lie in ac_model_studies/risk_estimation/
  --design, --size N   training runs with other seeds, and numbers of runs divided by N, for functional tests; the stage test accepts neither
It needs dl/case118.m and the stored schedules of days 1, 2, and 7 (build/day_ac_routing_small/schedules.pkl, build/day_ac_adaptive/day7/schedules.pkl). Without the stored schedules,
it computes them with the same functions. numpy and scipy only. The direct runs and the chains are stored after every hour of the day, the training runs after each of their two rounds, and
the fast runs of the second round after every 8 hours. An interrupted stage goes on from there with the same random numbers, also with another number of processes.

Question. Random accurate runs estimate the risk of an hour, the probability that the energy not served (ENS) exceeds a threshold l. A fast model and a classifier give every input a score,
the AC model runs on the input with a known probability that depends on the score, and a failure that it finds counts with the inverse of this probability. random_accurate_runs_adaptive.py
(A) needed 185 times fewer AC runs than direct sampling for the same accuracy on day 7, training runs included. In its AC model, a branch goes out only by overload or by a collapse rule, and
outages spread less in generation 1 and more in generation 2 than utilities record (propagation_of_outages.py). Does the gain depend on this? further_outages_as_in_records.py (Z) adds
outages with other causes by one number p, chosen on days 1 and 2 so that generation 1 equals the records of one utility, Bonneville (BPA). The estimator is tested here once more in this
variant, on day 7, the day with the published result.

Mechanism, as defined in Z. Every input has, besides its outage at the start and its forecast errors, one uniform number x for each of the 186 branches, independent of everything else. After
each generation, every branch in service whose from-bus is energized and that shares a bus with a branch lost in the generation just before goes out if x < p. Since x stays the same, only
the first exposure of a branch counts. Branches lost in a generation are those out at the start, those that trip by overload, those that the local collapse rule opens, and these further
outages themselves. Overload trips and further outages at the same comparison with the trip thresholds form one generation. A branch that the local collapse rule opens counts in the next
generation and exposes its neighbors at the comparison after that. Everything else is ac_cascade_model.py as it is. p = 0.0230 for all branches, the value that Z found with all branches
counted alike. An input is thus (family, forecast errors, weak branches), with the weak branches, those with x < p, stored as bits. The family says which branches are out at the start: none
with the probability 0.5, one of 186 branches with 0.25, one of 17,205 pairs with 0.25.

Fast model. That of random_accurate_runs.py, a DC cascade with a linear estimate of the voltages and the reactive power, with the same further outages. It gets the same weak branches as the
AC model, applies the same rule of exposure, and thus needs no new features: the loss, the generations, the branches lost, and the loads after every generation already show the further
outages. To keep it fast, inputs with different outages are solved together, with a correction for the branches out. For p = 0 its features equal those of the earlier code.

Training. The two rounds of random_accurate_runs_small_set.py with further outages, with the same numbers, from days 1 and 2: 60,000 inputs at each hour with about 112 AC runs, chosen by the
tail shares of the stress features, then 1,000,000 inputs at each hour with about 312 AC runs, chosen by a classifier trained on the first round. All AC runs are new and all are counted. The
classifiers of the earlier studies, trained without further outages, are not used.

Estimator. That of A with all of its settings (factors SET, fits FIT, weights of the parts PART, aim for the coefficient of variation, first guess and limits of the number of inputs). A pass
over the hours of the day in their order is called a chain. At the first hour, its classifier is the one of the stage train, and at every later hour it is fitted again with the training runs
and the AC runs that the chain has made at the earlier hours. The score p_s of an input is 0.25 times the prediction of the first classifier plus 0.75 times that of the fitted one. Factors f
for every family follow from the failures met so far over those predicted, and the number of inputs of each of the 16 parts of an hour follows from the failures met in its earlier parts. The
AC model runs with the probability
  r = min(1, max(5e-4, 2.5 sqrt(min(1, p_s f))))  for an input with an outage, and r = 2.5e-4 for an input without one.
The estimate of an hour is the sum over its parts of w_k times the mean of (B/r) Y over the inputs of the part, with B ~ Bernoulli(r) and Y the failure indicator of the AC model. The
docstring of A gives the formulas and the reason why it has no bias: r is known, never zero, and depends only on the score and on earlier parts and hours. The weak branches are a part of the
input, so this does not change. A branch lost in the fast model alone or in the AC model alone changes r or Y and leaves the mean of (B/r) Y at Pr(Y = 1). A failure is a loss above the
threshold of the hour, for the larger loss of the two collapse rules.

Stage test, day 7 (spring/fall weekend)
1. 2,000,000 new direct runs at each hour. The threshold l of an hour is the one among 500, 750, ..., 4,000 MWh whose risk in these runs is nearest to 1e-4 on a logarithmic scale. Hours with
   a risk below 5e-5 there are left out and listed, as in A. The estimator uses nothing else from the direct runs.
2. 4 independent chains.
3. Main result, as item 3 of A. For every hour, the mean squared error V of a chain is calculated with the probabilities that the chain gives to the failures of the direct runs (direct
   failures), and direct sampling needs q (1 - q) / V runs for the same error at the risk q. The sum of these runs over the hours is divided by the AC runs that a chain made, with one run
   for the base case of every hour and with the training runs of days 1 and 2. The 95% interval of a ratio x runs from x^2/b to x^2/a, with a and b the 1% and 99% points of 4,000 resamples
   of the direct failures and the chains. In simulated tests for A, such an interval contained the true ratio in 95% of 1,200 cases.
4. Other counts, as in A: the stricter count for a 10% coefficient of variation at every hour (no credit for hours with a higher accuracy), the same as if the number of inputs were known in
   advance, also for two rules that learn nothing during the day, every cascade counted as a run, direct sampling that omits the inputs without an outage, and the processor time.
5. Test for a bias, as in A: the sum over the hours of the risks from the chains against the one from the direct runs. In simulated tests of A without an error, its p-value was below 1% in
   2% of 320 cases.
6. Direct failures with the smallest probability, and the main result if a kind of failure that is not among the direct failures held the upper 95% limit of its share, as in A.
7. New here: the share of the direct failures with at least one further outage (in the cascade with the larger loss), the main result for the risk of these failures alone and of the others
   alone, and the propagation in generations 1 to 4 of the direct runs, for the cascades that start with an outage, with the weights of the model and with weights close to those of the
   records in Z (93% one branch, 7% two that share a bus; the 2% with three branches in Z are counted as two, since this model starts with at most two).

Rules for the outcome, set on December 14, 2026, before any cascade with further outages on day 7
  - The gain stays above a hundredfold if the lower end of the 95% interval of the main result is above 100. It does so in part if the result itself is above 100. Otherwise it falls below a
    hundredfold. The result and its interval are stated in each case.
  - A bias is found if the test of item 5 is significant at the 1% level. The estimator has no bias by its construction, so this examines the code and the calculation.
The results are stated whatever they are. No run is repeated with other seeds. If an error in the code has to be corrected after the first run on day 7, the correction is stated with the
results before and after it.

What was known before. Day 7 and its result without further outages (p = 0): 22 hours with a risk of at least 5e-5, main result 185.4 [165.0, 196.5] with the 20,935 training runs, stricter
count 164.1 [148.8, 184.8], sum of the risks 1.04 times the direct one (p = 0.030), processor time of direct sampling 3.5 times that of a chain with the training. From Z, days 1 and 2 under
AC N-1 secure dispatch with p = 0.0230: generations 1 to 4 of 0.171, 0.317, 0.638, and 0.543 against 0.170, 0.369, 0.547, and 0.625 in the records. No cascade with further outages had been
run on day 7.

Design results. @@

Limits
  (a) Those of A. The ratios are estimates from about 200 direct failures at each hour, and in simulated tests of A the main result lay about 2% too high on average. They refer to plain
      direct sampling with the same AC model, and the fast model runs once for every input with an outage. A kind of failure that neither the direct runs nor the chains met would not show
      (item 6). Half of the runs start without an outage, the outage probabilities are far above real ones, and the model is a prototype of one test system that has not been compared with
      real cascades. The AC runs of the design are not counted. The processor times were measured with many processes at work and are rough.
  (b) One day. Its result without further outages was known, and the settings had been chosen on days 3 to 6 without further outages.
  (c) p is one number for all branches, hours, and states. It was chosen for generation 1 under AC N-1 secure dispatch, while this test uses the schedule without action, whose propagation
      differs.
  (d) The variant agrees with at most five numbers of the records of one utility. It is no calibrated model of a real grid. All further outages lie next to a lost branch, while in the
      records most of the next outages lie farther away (limits of Z). The test shows how the estimator behaves in this variant and nothing about the risk of a real grid.
  (e) The fast model uses the weak branches of each input. This is no knowledge about the result, since they are drawn with the input, also for direct sampling. If the further outages were
      drawn inside the AC model and were not known to the fast model, the score could not use them and the gain would be lower.

Seeds: 20261911 (direct runs), 20261912 (chains), 20261913 (inputs for the rules that learn nothing during the day), 20261914 (processor time), 20261915 (resamples), each with the day and,
where needed, the chain, the hour, and the lot; 20261916 and 20261917 (the two rounds of training runs), with the day and the hour. The stage practice and the option --design add 9,000,030
to them.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, argparse, hashlib
sys.dont_write_bytecode = True                                         # no files in the folders of the repository
HERE = os.path.abspath(sys.argv[sys.argv.index("--repo") + 1]) if "--repo" in sys.argv else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))     # root of the repository, here and in every worker
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
from scipy import stats
import ac_cascade_model as acqss
import dc_cascade_model as c118
import verified_actions as A
import stratified_sampling_day as gd
import random_accurate_runs as R
import random_accurate_runs_gains as Q
import random_accurate_runs_small_set as S
import random_accurate_runs_adaptive as T                              # the estimator without further outages; also sets the load profiles of days 4 to 8
from stratified_sampling_one_hour import family_index
from random_accurate_runs_adaptive import SET, FIT, PART, CV, LOT, NF, NL, NONE, MU, SIZE, LINE, BLOCK, MASS, History, rate, wanted, limit, need, ends

# ------------------------------------------------------------------ preset values (stated in the docstring)
P_FURTHER = 0.0230                                                     # probability p of a further outage of a branch next to a lost one
DAY, PRACTICE_DAY, PRACTICE_HOURS = 7, 2, (3, 8, 19)
N_DIRECT, N_CHAIN, N_PLAIN, N_TIME = 2 * 10 ** 6, 4, 2 * 10 ** 6, 4000  # direct runs of an hour, chains, inputs of an hour for the rules that learn nothing during the day, timed direct runs of an hour
N_ROUND0, N_ROUND1, M_ROUND0, M_ROUND1, R_ROUND0, R_ROUND1 = R.N_ROUND0, R.N_ROUND1, S.M_ROUND0, S.M_ROUND1, S.R_ROUND0, S.R_ROUND1      # training runs: inputs, aim of AC runs, and lowest probability of an hour
SEEDS = dict(direct=20261911, chains=20261912, plain=20261913, time=20261914, boot=20261915, round0=20261916, round1=20261917)
OTHER = 9000030                                                        # added to the seeds of the stage practice and with the option --design
LOW, TASK, RUNS, BATCH, N_GEN = 500.0, 5000, 15, 2000, acqss.MAX_GEN + 2      # losses above LOW (MWh) are stored; runs of a task (direct, AC); inputs that the fast model solves together; generations counted
K_TOGETHER, CUT = 8, 1e-6                                              # fast model: largest number of branches out that is solved together, distance of an eigenvalue from 1 that shows a connected network
RECORD = (0.170, 0.369, 0.547, 0.625)                                  # propagation of generations 1 to 4 in the records of BPA
R_SMALL = S.BUILD                                                      # stored schedules of days 1, 2, 5, and 6
W, FIRST, BASE = None, None, None                                      # in a worker: models, first classifier, its training rows


# ------------------------------------------------------------------ further outages
def neighbors(ac):
    """Truth values of "the two branches share a bus", without the diagonal."""
    N = (ac.f[:, None] == ac.f) | (ac.f[:, None] == ac.t) | (ac.t[:, None] == ac.f) | (ac.t[:, None] == ac.t)
    np.fill_diagonal(N, False)
    return N


def draw_weak(rng, n):
    """The branches with x < p for n inputs, as 186 bits for each input."""
    return np.concatenate([np.packbits(rng.random((min(20000, n - i), NL)) < P_FURTHER, axis=1) for i in range(0, n, 20000)] + [np.zeros((0, (NL + 7) // 8), np.uint8)])


def unpack(weak):
    return np.unpackbits(weak, axis=-1, count=NL).astype(bool)


def cascade(ac, near, start, Pl, Ql, Ps, out, weak, local=False):
    """One AC cascade as in ACGrid.run with the trip thresholds of the model (factor 1), and with further outages: after every comparison with the thresholds, the branches weak that are in service in an energized island and share a
    bus with a branch lost in the generation before go out too. Returns the energy not served (MWh), whether a collapse rule acted, and by generation the branches lost by overload or by the local collapse rule and the further ones."""
    st = start.copy()
    st.Pl, st.Ql, st.Ps = Pl.copy(), Ql.copy(), Ps.copy()
    ins = ac.status.copy()
    ins[out] = False
    n, shed = dict.fromkeys(acqss.COUNTS, 0), np.zeros(len(acqss.RULES))
    fresh, over, more = ac.status & ~ins, [], []                       # fresh: branches lost in the generation before
    with np.errstate(all="ignore"):                                    # diverging iterations may overflow
        while True:
            opened = []
            while True:                                                # rules 3 to 5 until the local collapse rule opens no further branch
                top, new = ac.topology(ins), [] if local else None
                live = ac.settle(top, st, n, shed, new)
                if not new:
                    break
                ins[new] = False
                opened += new
            if len(over) >= acqss.MAX_GEN:
                over.append(len(opened)); more.append(0)
                break
            on = ins & live[top[1]][ac.f]
            a, b = ac.flows(st, ins, live[top[1]])
            trip = np.maximum(np.abs(a), np.abs(b)) / ac.rate > 1.0
            far = on & weak & ~trip & near[fresh].any(0)
            over.append(len(opened) + int(trip.sum())); more.append(int(far.sum()))
            lost = trip | far
            fresh = lost.copy()
            fresh[opened] = True
            if opened and not lost.any() and len(over) < acqss.MAX_GEN:      # only the local rule opened branches: their neighbors follow in the same topology
                fresh = lost = on & weak & near[opened].any(0)
                over.append(0); more.append(int(lost.sum()))
            if not lost.any():
                break
            ins &= ~lost
    ens = shed.sum() * ac.base
    return float(ens) if np.isfinite(ens) else np.inf, n["collapse"] > 0, over, more      # a run without a finite loss counts as a failure


class Fast(R.Fast):
    """The fast model of random_accurate_runs.py with the same further outages as in the AC model, for inputs with different outages at once. With weak = 0, its features are those of R.Fast.run. Networks that stay connected are solved
    together, with the matrices of the network without outages and a correction for the branches out (Woodbury formula). Split networks are solved by topology, with the functions of R.Fast."""

    def __init__(self, w):
        super().__init__(w)
        g, ac = self.g, self.ac
        self.one = np.zeros(g.nb, int)                                 # label of the single island of a connected network
        self.X0 = np.zeros((g.nb, g.nb)); self.X0[1:, 1:] = np.linalg.inv(g.Bfull[1:, 1:])                  # angles for injections, bus 0 as reference
        self.XA = (self.X0 @ g.A.T).T                                  # angles for an injection at the two ends of a branch (branch x bus)
        self.H = g.A @ self.XA.T
        self.N = np.sqrt(g.b)[:, None] * self.H * np.sqrt(g.b)         # a set of branches splits the network if this matrix, for the set alone, has the eigenvalue 1
        self.G0 = np.zeros((g.nb, g.nb)); self.G0[np.ix_(self.pq, self.pq)] = np.linalg.inv(self.B[np.ix_(self.pq, self.pq)])
        held = np.where(ac.isreg, ac.Vset, 0.0)
        c = -(self.B @ held); c[self.pv] = 0.0
        self.V0, self.ends = self.G0 @ c + held, np.abs(g.A)
        self.Y = np.stack([self.yb[:, :2], self.yb[:, 2:]], 1)         # susceptances of a branch (2 x 2)

    def groups(self, out, at):
        """The runs at in groups: connected networks by the number of branches out, with these branches, and split networks by topology, with None."""
        k, res, rest = out[at].sum(1), [], []
        for j in np.unique(k):
            i = at[k == j]
            if j > K_TOGETHER:
                rest.append(i)
                continue
            b = np.nonzero(out[i])[1].reshape(i.size, j)
            whole = np.linalg.eigvalsh(self.N[b[:, :, None], b[:, None, :]])[:, -1] < 1 - CUT if j else np.ones(i.size, bool)
            if whole.any():
                res.append((i[whole], b[whole]))
            rest.append(i[~whole])
        rest = np.concatenate(rest) if rest else np.zeros(0, int)
        if rest.size:
            _, inv = np.unique(np.packbits(out[rest], axis=1), axis=0, return_inverse=True)
            o = np.argsort(inv, kind="stable")
            res += [(i, None) for i in np.split(rest[o], np.flatnonzero(np.diff(inv[o])) + 1)]
        return res

    def angles(self, P, b):
        """Bus angles for the injections P without the branches b (runs x branches)."""
        th, g, m, j = P @ self.X0.T, self.g, np.arange(len(b))[:, None], np.arange(b.shape[1])
        if j.size:
            K = -self.H[b[:, :, None], b[:, None, :]]
            K[:, j, j] += self.x[b]
            y = np.linalg.solve(K, (th[m, g.f[b]] - th[m, g.t[b]])[:, :, None])[:, :, 0]
            for i in j:
                th += y[:, i:i + 1] * self.XA[b[:, i]]
        return th

    def voltages(self, q, b):
        """Voltages at all buses and reactive outputs at the buses with units for the reactive injections q without the branches b."""
        V, Qg, (n, k) = q @ self.G0.T + self.V0, -q[:, self.pv], b.shape
        if k:
            bus, Y, m = np.stack([self.ac.f[b], self.ac.t[b]], 2).reshape(n, 2 * k), np.zeros((n, 2 * k, 2 * k)), np.arange(n)
            for i in range(k):
                Y[:, 2 * i:2 * i + 2, 2 * i:2 * i + 2] = self.Y[b[:, i]]
            z = np.linalg.solve(np.eye(2 * k) - Y @ self.G0[bus[:, :, None], bus[:, None, :]], Y @ V[m[:, None], bus][:, :, None])[:, :, 0]
            add = np.zeros_like(V)
            for i in range(2 * k):
                add[m, bus[:, i]] += z[:, i]
            V += add @ self.G0.T
            Qg -= add[:, self.pv]
        return V, Qg + V @ self.B[self.pv].T

    def run(self, h, s, out, E, weak):
        """Runs with the errors E (rows W, eps), the initiating outages out, and the branches weak (both runs x branches). Returns the matrix of R.FEATURES."""
        g, ac, n, pq, pv, yb = self.g, self.ac, E.shape[0], self.pq, self.pv, self.yb
        mL, mS = g.errors(np.concatenate([np.zeros((n, 3)), E], 1), float(c118.LAMBDA_H[h]))
        share, mb = 1.0 + s["share"], mL[:, g.zone]
        Pl, Ql, Ps = share * g.Pload[h] * mb, ac.Qd * (g.Pload[h].sum() / g.Pd.sum()) * mb, g.Psol[h] * mS[:, np.maximum(g.solar_zone_index, 0)]
        Pl0, Pg, comm, net0 = np.maximum(Pl, 1e-12), np.tile(s["pg"], (n, 1)), s["pg"] > 1e-6, share * g.Pload[h].sum() - g.Psol[h].sum()
        X = np.zeros((n, len(R.FEATURES)))
        X[:, 13], X[:, 19], X[:, 20], X[:, 23] = np.inf, (Pl.sum(1) - Ps.sum(1)) / net0 - 1.0, net0 / g.Pd.sum(), np.abs(E[:, 1:]).max(1)
        out, fresh, active = out.copy(), out.copy(), np.arange(n)      # fresh: branches lost in the generation before
        for gen in range(c118.MAX_GEN + 1):
            if not active.size:
                break
            alive = []
            for sel, b in self.groups(out, active):
                ins, row, Pgs, Pls, Pss = ~out[sel], out[sel[0]], Pg[sel], Pl[sel], Ps[sel]
                _, labels, K, keep, Binv = g.topology(row) if b is None else (None, self.one, 1, None, None)
                X[sel, 16] += g.balance(labels, K, Pgs, Pls, Pss, comm) / share
                Pg[sel], Pl[sel], Ps[sel] = Pgs, Pls, Pss
                P = Pgs @ g.Cg - Pls + Pss
                if b is None:
                    th = np.zeros((sel.size, g.nb))
                    th[:, keep] = P[:, keep] @ Binv.T
                else:
                    th = self.angles(P, b)
                ang = (th[:, g.f] - th[:, g.t]) * ins                  # MW times p.u. reactance
                load, f = np.abs(g.b * ang) / g.rating, g.b * ang / ac.base
                ql = 0.5 * f * f * self.x
                q = -(ql @ self.ends) - Ql[sel] * (Pls / Pl0[sel])
                if b is None:
                    dead = np.bincount(labels[g.gbus], comm, K) == 0
                    Mi, v0, on, Bgl, Qg0 = self.reactive(row, labels, dead)
                    V = np.empty((sel.size, g.nb))
                    V[:, pq], V[:, pv] = v0 + (q[:, pq] * on) @ Mi.T, ac.Vset[pv]
                    Qg = V[:, pq] @ Bgl.T + Qg0 - q[:, pv]
                    Qg[:, dead[labels[pv]]] = 0.0
                    live = ins & ~dead[labels[g.f]]
                else:
                    (V, Qg), live = self.voltages(q, b), ins
                ex, Vf, Vt = Qg - ac.Qmax[pv], V[:, g.f], V[:, g.t]
                qe = np.maximum(np.abs(yb[:, 0] * Vf + yb[:, 1] * Vt + ql), np.abs(yb[:, 2] * Vf + yb[:, 3] * Vt + ql))
                lq = np.sqrt(f * f + qe ** 2 * ins) * ac.base / g.rating
                z = (load.max(1), lq.max(1), np.abs(ang).max(1) / ac.base, (th.max(1) - th.min(1)) / ac.base, ql.sum(1), V[:, pq].min(1), ex.max(1), np.maximum(ex, 0.0).sum(1), ((lq > 0.95) & (lq <= 1.0)).sum(1))
                for j in range(8):
                    if gen == 0:
                        X[sel, j] = z[j]
                    X[sel, 8 + j] = np.minimum(X[sel, 8 + j], z[j]) if j == 5 else np.maximum(X[sel, 8 + j], z[j])
                if gen == 0:
                    X[sel, 21] = z[8]
                X[sel, 22] = z[8]
                bus = fresh[sel].astype(float) @ self.ends > 0         # ends of the branches lost in the generation before
                lost = lq > 1.0
                lost |= live & weak[sel] & (bus[:, g.f] | bus[:, g.t])
                a = lost.any(1)
                out[sel] |= lost
                fresh[sel] = lost
                X[sel, 17] += a
                alive.append(sel[a])
            active = np.concatenate(alive)
        X[:, 18] = out.sum(1)
        return X


# ------------------------------------------------------------------ workers
class Models:
    """Models of some days with their schedules sched, by day and hour."""

    def __init__(self, sched):
        days = sorted({d for d, _ in sched})
        self.sched, self.w = sched, {d: A.Worker(d, {(h, 0): s for (e, h), s in sched.items() if e == d}) for d in days}
        self.fast, self.near, self.out = {d: Fast(w) for d, w in self.w.items()}, neighbors(self.w[days[0]].ac), np.zeros((NF, NL), bool)
        first = self.fast[days[0]]                                     # all days share the network
        for f in self.fast.values():
            f.cache, f.g.topo_cache = first.cache, first.g.topo_cache
        for i, b in enumerate(T.FAMS):
            self.out[i, list(b)] = True
        self.dim = first.g.udim - 3


def start(sched, folder=None):
    """Models of a worker. folder: folder of the training runs with the first classifier, if it is needed."""
    global W, FIRST, BASE
    W, BASE = Models(sched), folder
    if folder and os.path.exists(os.path.join(folder, "classifier.npz")):
        FIRST = R.load_model(os.path.join(folder, "classifier.npz"))


def features(d, h, fam, E, weak):
    """Features of the fast model for the families fam, the errors E, and the weak branches."""
    return np.concatenate([W.fast[d].run(h, W.sched[d, h], W.out[fam[i:i + BATCH]], E[i:i + BATCH].astype(float), unpack(weak[i:i + BATCH])).astype(np.float32) for i in range(0, len(fam), BATCH)] + [np.zeros((0, len(R.FEATURES)), np.float32)])


def score(first, model, X, l):
    """As in random_accurate_runs_adaptive.py: FIT["share"] of the first classifier and the rest of the one that a chain fitted for this hour (None at the first hour)."""
    p = R.predict(first, X, l)
    return p if model is None else FIT["share"] * p + (1 - FIT["share"]) * R.predict(model, X, l)


def inputs(rng, lo, hi, n):
    """n inputs of the families lo to hi - 1 from the model's own distribution: family, errors, weak branches."""
    fam = np.repeat(np.arange(lo, hi), rng.multinomial(n, MU[lo:hi] / MU[lo:hi].sum())).astype(np.int32)
    return fam, rng.standard_normal((n, W.dim)).astype(np.float32), draw_weak(rng, n)


def pool_task(a):
    """Inputs of one block of families at one hour. With model None, all inputs with their features; otherwise those that a random selection with r = min(1, max(r_min, c sqrt(p))) keeps, and the sum of r."""
    key, lo, hi, n, ss, l, model, c, r_min = a
    t0, rng = time.process_time(), np.random.default_rng(ss)
    fam, E, weak = inputs(rng, lo, hi, n)
    x = dict(fam=fam, E=E, weak=weak, X=features(*key, fam, E, weak))
    if model is None:
        return key, x, n, 0.0, time.process_time() - t0
    p = R.predict(FIRST if model == "first" else model, x["X"], l)
    r = R.rates(p, c, r_min)
    b = rng.random(n) < r
    return key, {k: v[b] for k, v in dict(x, p=p, r=r).items()}, n, r.sum(), time.process_time() - t0


def draw(a):
    """As random_accurate_runs_adaptive.draw, with weak branches: inputs with an outage of one block of families, with the first selection at the probability rk = min(1, max(r_min, c sqrt(f_max p))), which is at least r."""
    k, d, h, l, model, n, ss = a
    t0, rng = time.process_time(), np.random.default_rng(ss)
    fam, E, weak = inputs(rng, *BLOCK[k], n)
    X = features(d, h, fam, E, weak)
    p = score(FIRST, model, X, l)
    r = R.rates(p, SET["c"] * np.sqrt(SET["f_max"]), SET["r_min"])
    b = rng.random(n) < r
    return dict(fam=fam[b], E=E[b], weak=weak[b], X=X[b], p=p[b], rk=r[b]), time.process_time() - t0


def accurate(a):
    """AC runs: losses with the uniform collapse rule and the larger one of the two rules, seconds, whether a second cascade was needed (it is left out if the first one loses more than stop), and the number of further outages in the
    first and in the second cascade (-1 without a second one). key: day, hour, and what else names the runs."""
    key, i, fam, E, weak, stop = a
    d, h = key[:2]
    w, t0, n = W.w[d], time.process_time(), len(fam)
    st, weak = w.state(h, 0), unpack(weak)
    Pl, Ql, Ps = w.inputs(h, np.concatenate([np.zeros((n, 3)), E.astype(float)], 1))
    e, sec, two, far = np.zeros((2, n)), np.zeros(n), np.zeros(n, bool), np.full((2, n), -1, np.int16)
    for j, f in enumerate(fam):
        t1, o = time.process_time(), np.flatnonzero(W.out[f])
        e[:, j], acted, _, x = cascade(w.ac, W.near, st, Pl[j], Ql[j], Ps[j], o, weak[j])
        far[0, j] = sum(x)
        if acted and not e[0, j] > stop:
            y, _, _, x = cascade(w.ac, W.near, st, Pl[j], Ql[j], Ps[j], o, weak[j], True)
            e[1, j], two[j], far[1, j] = max(e[0, j], y), True, sum(x)
        sec[j] = time.process_time() - t1
    return key, i, e, sec + (time.process_time() - t0 - sec.sum()) / max(n, 1), two, far


def ac_stage(pool, runs, stop):
    """Adds the AC results to the runs {key: dict(fam, E, weak, ...)}; stop by key."""
    for a in runs.values():
        n = len(a["fam"])
        a.update(ens=np.zeros((2, n)), sec_ac=np.zeros(n), two=np.zeros(n, bool), far=np.zeros((2, n), np.int16))
    tasks = [(k, i, a["fam"][i], a["E"][i], a["weak"][i], stop[k]) for k, a in runs.items() for i in np.split(np.arange(len(a["fam"])), range(RUNS, len(a["fam"]), RUNS)) if i.size]
    for k, i, e, s, two, far in pool.imap_unordered(accurate, tasks, chunksize=2):
        a = runs[k]
        a["ens"][:, i], a["sec_ac"][i], a["two"][i], a["far"][:, i] = e, s, two, far


def direct_task(a):
    """Direct runs of one hour, each with both collapse rules. Keeps the runs with a loss above LOW, with their inputs, and counts the branches lost by collapse rule, cause (overload or collapse rule, further outage), group, and
    generation. Groups: no outage, one branch, two branches that share a bus, two others."""
    d, h, ss, n = a
    w, t0, rng = W.w[d], time.process_time(), np.random.default_rng(ss)
    U = rng.standard_normal((n, w.g.udim))
    bits = draw_weak(rng, n)
    st, weak, fam, (Pl, Ql, Ps) = w.state(h, 0), unpack(bits), family_index(U, NL)[0], w.inputs(h, U)
    e, acted, far = np.zeros((2, n)), np.zeros(n, bool), np.zeros((2, n), np.int16)
    group = np.where(SIZE[fam] < 2, SIZE[fam], np.where(W.near[LINE[fam, 0], LINE[fam, 1]], 2, 3))
    count, after, number = np.zeros((2, 2, 4, N_GEN), np.int64), np.zeros((2, 4), np.int64), np.bincount(group, minlength=4)
    for i in range(n):
        x = Pl[i], Ql[i], Ps[i], np.flatnonzero(W.out[fam[i]]), weak[i]
        for r in (0, 1):
            if r == 0 or acted[i]:                                     # without a collapse, both rules give the same cascade
                e[r, i], hit, *z = cascade(w.ac, W.near, st, *x, bool(r))
                acted[i] |= hit
            else:
                e[1, i] = e[0, i]
            for k in (0, 1):
                count[r, k, group[i], :len(z[k])] += z[k]
            far[r, i] = sum(z[1])
            after[r, group[i]] += sum(z[0]) + sum(z[1]) > 0
    i = np.flatnonzero(e.max(0) > LOW)
    return dict(n=n, u=e[0, i], l=e[1, i], c=acted[i], fam=fam[i].astype(np.int32), E=U[i, 3:], weak=bits[i], far=far[:, i].T, acted=int(acted.sum()), count=count, after=after, number=number, sec=time.process_time() - t0)


def time_task(a):
    """Processor time of direct runs of one hour, with the second cascade only where it is needed, as in the AC runs of the chains."""
    d, h, n, ss, l = a
    t0, rng = time.process_time(), np.random.default_rng(ss)
    fam, E, weak = inputs(rng, 0, NF, n)
    accurate(((d, h), None, fam, E, weak, l))
    return h, n, time.process_time() - t0


def refit(own):
    """As random_accurate_runs_adaptive.refit, with the training runs of this script: the classifier from the training runs and the AC runs that a chain made at the earlier hours."""
    global BASE
    if isinstance(BASE, str):
        BASE = R.rows([gd.load(os.path.join(BASE, k + ".pkl"))[1] for k in ("round0", "round1")], R.DESIGN_DAYS)
    t0, X, y, w = time.process_time(), [BASE[0]], [BASE[1]], [BASE[2]]
    for a in own:
        for l in R.L_TRAIN:
            X.append(R.matrix(a["X"], l, R.LOAD_MW)); y.append(a["loss"] > l); w.append(FIT["weight"] * a["w"])
    return R.fit(np.concatenate(X), np.concatenate(y).astype(float), np.concatenate(w), FIT["trees"]), time.process_time() - t0


# ------------------------------------------------------------------ training runs on days 1 and 2
def schedules(day, procs, out):
    """Schedules without action of one day by day and hour: those stored by the earlier studies or, without them, computed by the same functions and stored in the folder out."""
    for p, key in ((os.path.join(R_SMALL, "schedules.pkl"), lambda k: k[:2] if k[0] == day else None), (os.path.join(R_SMALL, f"day{day}", "schedules.pkl"), lambda k: (day, k[0])),
                   (os.path.join(T.BUILD, f"day{day}", "schedules.pkl"), lambda k: (day, k[0])), (os.path.join(out, f"schedules_day{day}.pkl"), lambda k: (day, k[0]))):
        s = {key(k): v for k, v in gd.load(p).items() if key(k)} if os.path.exists(p) else {}
        if len(s) == 24:
            return {k: s[k] for k in sorted(s)}
    with get_context("spawn").Pool(min(procs, 24), S.start_direct, (day, {})) as pool:
        gd.store(os.path.join(out, f"schedules_day{day}.pkl"), {(h, k): v for h, k, v in pool.imap_unordered(A.schedule_task, [(h, 0) for h in range(24)])})
    return schedules(day, procs, out)


def pool_stage(pool, plan, seed):
    """Fast runs for the inputs of many hours. plan: by day and hour the number of inputs, the threshold, and model, c, and r_min of pool_task. Yields for every hour the kept inputs, their number before the selection, the sum of r,
    and the seconds."""
    blocks = [(0, 1)] * 25 + BLOCK
    mass = np.concatenate([np.full(25, NONE / 25), (1 - NONE) * MASS])
    tasks = []
    for (d, h), (n, *how) in plan.items():
        sub = np.random.SeedSequence([seed, d, h]).spawn(len(blocks) + 1)
        tasks += [((d, h), *b, int(m), s, *how) for b, m, s in zip(blocks, np.random.default_rng(sub[-1]).multinomial(n, mass / mass.sum()), sub)]
    got = []
    for x in pool.imap(pool_task, tasks, chunksize=1):
        got.append(x)
        if len(got) == len(blocks):
            yield got[0][0], {k: np.concatenate([g[1][k] for g in got]) for k in got[0][1]}, *(sum(g[j] for g in got) for j in (2, 3, 4))
            got = []


def mark_training(add=0, size=1):
    """Settings with which the training runs are stored."""
    return repr((P_FURTHER, N_ROUND0 // size, N_ROUND1 // size, M_ROUND0 / size, M_ROUND1 / size, R_ROUND0, R_ROUND1, R.STOP_TRAIN, SEEDS["round0"] + add, SEEDS["round1"] + add))


def train(procs, folder, out, add, say, size=1):
    """The two rounds of training runs of random_accurate_runs_small_set.py with further outages, and the first classifier. size divides all numbers (functional test). Every step is stored and not repeated, and the fast runs of
    round 1 are stored after every 8 hours."""
    path, days, t0, mark = lambda k: os.path.join(folder, k), R.DESIGN_DAYS, time.time(), mark_training(add, size)
    os.makedirs(folder, exist_ok=True)
    n0, n1, m0, m1 = N_ROUND0 // size, N_ROUND1 // size, M_ROUND0 / size, M_ROUND1 / size
    load = lambda k: known(path(k), mark)
    sched = {k: s for d in days for k, s in schedules(d, procs, out).items()}
    stop = {k: R.STOP_TRAIN for k in sched}
    with get_context("spawn").Pool(procs, start, (sched,)) as pool:
        if not os.path.exists(path("round0.pkl")):
            runs, seed = {}, SEEDS["round0"] + add
            for k, a, n, _, s in pool_stage(pool, {k: (n0, 500.0, None, 0.0, 0.0) for k in stop}, seed):
                u = R.tail_rank(a["X"])
                c = R.solve_c(lambda c: np.minimum(1.0, c / u).sum(), m0, 1.0, 40)
                r = np.maximum(np.minimum(1.0, c / u), R_ROUND0)
                b = np.random.default_rng([seed, *k, 1]).random(len(r)) < r
                runs[k] = dict({j: v[b] for j, v in a.items()}, r=r[b], n=n, sec=s)
            ac_stage(pool, runs, stop)
            gd.store(path("round0.pkl"), (mark, runs))
            say(f"round 0 stored, {sum(len(a['r']) for a in runs.values())} AC runs, {time.time() - t0:.0f} s")
        R0 = load("round0.pkl")
        if not os.path.exists(path("round1.pkl")):
            t1 = time.process_time()
            m, plan = R.fit(*R.rows([R0], days), R.N_TREE0, R.RIDGE0), {}
            sec_fit = time.process_time() - t1
            for k, a in R0.items():
                l = R.nearest(np.array([R.risk([a], l) for l in A.L_NEAR]))[0]
                p, om = R.predict(m, a["X"], l), 1 / a["r"] / a["n"]
                plan[k] = n1, l, m, R.solve_c(lambda c: (om * R.rates(p, c, R_ROUND1)).sum(), m1 / n1), R_ROUND1
            runs = load("round1_fast.pkl") if os.path.exists(path("round1_fast.pkl")) else {}
            for k, a, n, r, s in pool_stage(pool, {k: p for k, p in plan.items() if k not in runs}, SEEDS["round1"] + add):
                runs[k] = dict(a, n=n, sum_r=r, sec=s, l=plan[k][1])
                if len(runs) % 8 == 0:
                    gd.store(path("round1_fast.pkl"), (mark, runs))
                    say(f"round 1: fast runs of {len(runs)} of {len(plan)} hours stored, {time.time() - t0:.0f} s")
            runs[next(iter(runs))]["sec_fit"] = sec_fit
            ac_stage(pool, runs, stop)
            gd.store(path("round1.pkl"), (mark, runs))
            say(f"round 1 stored, {sum(len(a['r']) for a in runs.values())} AC runs, {time.time() - t0:.0f} s")
        R1 = load("round1.pkl")
    if not os.path.exists(path("training.pkl")):
        t1 = time.process_time()
        R.save_model(R.fit(*R.rows([R0, R1], days), R.N_TREE), path("classifier.npz"))
        sec_fit = time.process_time() - t1
        a = [a for r in (R0, R1) for a in r.values()]
        gd.store(path("training.pkl"), (mark, dict(p=P_FURTHER, runs=sum(len(x["r"]) for x in a), two=int(sum(x["two"].sum() for x in a)), fast=sum(x["sec"] for x in a), ac=sum(x["sec_ac"].sum() for x in a),
                                                   fit=sec_fit + sum(x.get("sec_fit", 0.0) for x in a))))
        say(f"classifier stored, {time.time() - t0:.0f} s")
    load("training.pkl")
    report(folder, say)


def training(folder, name):
    """Numbers and seconds of the training runs. The stage test accepts only those with the preset seeds and numbers."""
    path = os.path.join(folder, "training.pkl")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing, run the stage train first")
    return known(path, mark_training()) if name == "test" else gd.load(path)[1]


def report(folder, say):
    """Numbers of the training runs."""
    mark, x = gd.load(os.path.join(folder, "training.pkl"))
    R0, R1 = (known(os.path.join(folder, k + ".pkl"), mark) for k in ("round0", "round1"))
    fails = [int(sum((a["ens"][1] > LOW).sum() for a in r.values())) for r in (R0, R1)]
    more = [int(sum(((a["ens"][1] > LOW) & (a["far"].max(0) > 0)).sum() for a in r.values())) for r in (R0, R1)]
    say(f"training runs {x['runs']} ({' and '.join(str(sum(len(a['r']) for a in r.values())) for r in (R0, R1))} in the two rounds), {x['two']} of them with a second cascade; core-hours: fast runs {x['fast'] / 3600:.2f}, AC runs {x['ac'] / 3600:.2f}, "
        f"fits {x['fit'] / 3600:.2f}; losses above {LOW:.0f} MWh: {fails[0]} and {fails[1]}, {more[0]} and {more[1]} of them with a further outage; thresholds of the second round from {min(a['l'] for a in R1.values()):.0f} to "
        f"{max(a['l'] for a in R1.values()):.0f} MWh; settings {mark}")


def known(path, mark):
    """Stored results, if they were made with the settings mark."""
    old, x = gd.load(path)
    if old != mark:
        raise SystemExit(f"{path} was made with other settings: {old}, now {mark}")
    return x


# ------------------------------------------------------------------ chains and direct runs of one day
def chains(pool, d, use, seed, n_chain, part, mark, say):
    """As random_accurate_runs_adaptive.chains, with the weak branches of every input: the hours in their order, with the classifier, the factors, and the number of inputs that follow from the AC runs at earlier hours and parts. Returns
    for each chain by hour the classifier, the inputs of every part (n), the AC runs with family, errors, weak branches, score, probability, part, losses, further outages, seconds, and whether a second cascade was needed, the number of
    fast runs, and the seconds of the fast runs and of the fit. After every hour, the state of the chains is stored in the file part, and an interrupted run goes on from there with the same random numbers."""
    t0 = time.time()
    rng, H, own, out = [np.random.default_rng([*seed, c]) for c in range(n_chain)], [History() for _ in range(n_chain)], [[] for _ in range(n_chain)], [{} for _ in range(n_chain)]
    if os.path.exists(part):
        rng, H, own, out = known(part, mark)
        say(f"  day {d}: the chains go on after {max(out[0])} h")
    for h, l in use.items():
        if h in out[0]:
            continue
        fits = pool.map(refit, own, chunksize=1) if own[0] else [(None, 0.0)] * n_chain
        K, n_lot, sec = [None] * n_chain, np.zeros(n_chain, int), np.zeros(n_chain)
        at, done, sums, runs = np.zeros(n_chain, int), np.zeros((n_chain, PART.size), int), np.zeros((n_chain, 3)), [[] for _ in range(n_chain)]
        for x in H:
            x.new_hour()
        for k, w in enumerate(PART):
            m = [int(w * wanted(*sums[c]) / 2) for c in range(n_chain)]                                          # inputs with an outage in this part, and as many without one
            while True:                                                                                          # further lots of the fast model for the chains that need them
                c_new = [c for c in range(n_chain) if at[c] + m[c] > n_lot[c] * LOT]
                if not c_new:
                    break
                tasks = []
                for c in c_new:
                    sub = np.random.SeedSequence([*seed, c, h, int(n_lot[c])]).spawn(len(BLOCK) + 1)
                    n = np.random.default_rng(sub[-1]).multinomial(LOT, MASS)
                    tasks += [(j, d, h, l, fits[c][0], int(n[j]), sub[j]) for j in range(len(BLOCK))]
                got = pool.map(draw, tasks, chunksize=1)
                for i, c in enumerate(c_new):
                    g = got[i * len(BLOCK):(i + 1) * len(BLOCK)]
                    a = {key: np.concatenate([x[key] for x, _ in g]) for key in g[0][0]}
                    a["at"] = n_lot[c] * LOT + rng[c].choice(LOT, a["fam"].size, replace=False)                  # places of the kept inputs in a random order of all inputs of the lot
                    K[c] = a if K[c] is None else {key: np.concatenate([K[c][key], a[key]]) for key in a}
                    n_lot[c] += 1; sec[c] += sum(s for _, s in g)
            new = []
            for c in range(n_chain):
                g, a = rng[c], K[c]
                i = np.flatnonzero((a["at"] >= at[c]) & (a["at"] < at[c] + m[c]))
                r = rate(a["p"][i], a["fam"][i], H[c].factor())
                if (r > a["rk"][i] * (1 + 1e-9)).any():
                    raise SystemExit(f"day {d}, {h} h: an input needs a larger probability than that of its first selection")
                go = g.random(i.size) * a["rk"][i] < r
                i, r, z = i[go], r[go], g.binomial(m[c], SET["r_none"])                                          # z: AC runs for inputs without an outage, whose score is not used
                new.append(dict(fam=np.concatenate([a["fam"][i], np.zeros(z, np.int32)]), E=np.concatenate([a["E"][i], g.standard_normal((z, a["E"].shape[1])).astype(np.float32)]), weak=np.concatenate([a["weak"][i], draw_weak(g, z)]),
                                X=np.concatenate([a["X"][i], np.zeros((z, a["X"].shape[1]), np.float32)]), p=np.concatenate([a["p"][i], np.zeros(z)]), r=np.concatenate([r, np.full(z, SET["r_none"])])))
                at[c] += m[c]; done[c, k] = 2 * m[c]
            ac_stage(pool, {(d, h, c): b for c, b in enumerate(new)}, {(d, h, c): l for c in range(n_chain)})
            for c, b in enumerate(new):
                y = b["ens"][1] > l
                H[c].add(b["fam"], b["p"], y)
                sums[c] += done[c, k], (y / b["r"]).sum(), (y / b["r"] ** 2).sum()
                runs[c].append(dict(b, part=np.full(b["r"].size, k), ens=b["ens"].T, far=b["far"].T))
        for c in range(n_chain):
            b = {key: np.concatenate([x[key] for x in runs[c]]) for key in runs[c][0]}
            low = (b["r"] < FIT["low"]) & (b["ens"][:, 1] <= R.L_TRAIN[0])                                      # only a share of the runs with a small probability and a small loss is used in the later fits
            i = np.flatnonzero((b["fam"] > 0) & (~low | (rng[c].random(low.size) < FIT["keep"])))
            own[c].append(dict(X=b.pop("X")[i], loss=b["ens"][i, 1], w=(np.where(low, 1 / FIT["keep"], 1.0) * (PART / done[c])[b["part"]] / b["r"])[i]))
            out[c][h] = dict(b, n=done[c], model=fits[c][0], n_fast=int(n_lot[c]) * LOT, sec_fast=sec[c], sec_fit=fits[c][1])
        say(f"  day {d}, {h:2d} h: inputs (millions) {', '.join(f'{x.sum() / 1e6:.1f}' for x in done)}; AC runs {', '.join(str(x[h]['r'].size) for x in out)}; longest fit {max(x[1] for x in fits):.0f} s of processor time; {time.time() - t0:.0f} s since the start of the chains")
        gd.store(part, (mark, (rng, H, own, out)))
    return out


def direct_runs(pool, d, hours, n, seed, part, mark, say):
    """n direct runs at each hour, stored in the file part after every hour."""
    t0, res = time.time(), known(part, mark) if os.path.exists(part) else {}
    for h in hours:
        if h in res:
            continue
        a = list(pool.imap(direct_task, [(d, h, s, TASK) for s in np.random.SeedSequence([*seed, h]).spawn(n // TASK)], chunksize=1))
        res[h] = {k: np.concatenate([x[k] for x in a]) if k in ("u", "l", "c", "fam", "E", "weak", "far") else sum(x[k] for x in a) for k in a[0]}
        gd.store(part, (mark, res))
        say(f"  day {d}, {h:2d} h: {res[h]['n']} direct runs stored, {1e3 * res[h]['sec'] / res[h]['n']:.2f} ms a run, {time.time() - t0:.0f} s since the start of the direct runs")
    return res


def feature_task(a):
    return features(*a)


def stage(name, procs, out, say, size=1):
    """Runs of the stage name. Every step is stored and not repeated. size divides the numbers of runs (functional test)."""
    s = STAGES[name]
    d, hours, n_direct, n_chain, n_plain, n_time, add = (s[k] for k in ("day", "hours", "direct", "chains", "plain", "time", "add"))
    n_direct, n_plain, n_time = n_direct // size, n_plain // size, max(n_time // size, 250)
    folder, learned = os.path.join(out, f"day{d}" + "_practice" * (name == "practice")), os.path.join(out, "train")
    path, seed = lambda k: os.path.join(folder, k + ".pkl"), {k: [SEEDS[k] + add, d] for k in ("direct", "chains", "time")}
    training(learned, name)                                            # stops if the training runs are missing or were made with other settings
    os.makedirs(folder, exist_ok=True)
    sched, t0 = schedules(d, procs, out), time.time()
    with open(os.path.join(learned, "classifier.npz"), "rb") as f:
        first = hashlib.sha256(f.read()).hexdigest()
    mark_direct = repr((P_FURTHER, d, n_direct, TASK, LOW, seed["direct"]))
    with get_context("spawn").Pool(procs, start, (sched, learned)) as pool:
        before = direct_runs(pool, d, hours, n_direct, seed["direct"], path("direct"), mark_direct, say)
        use, left = R.thresholds(before)
        mark = repr((mark_direct, use, SET, FIT, PART.tolist(), CV, T.N_FIRST, T.NU, T.EPS, T.N_LOW, T.N_HIGH, LOT, n_chain, seed["chains"], first))
        chains(pool, d, use, seed["chains"], n_chain, path("chains"), mark, say)
        if not os.path.exists(path("features")):                      # features of the failures of the direct runs (direct failures)
            fails = {h: np.flatnonzero(np.maximum(before[h]["u"], before[h]["l"]) > l) for h, l in use.items()}
            X = pool.map(feature_task, [(d, h, *(before[h][k][i] for k in ("fam", "E", "weak"))) for h, i in fails.items()], chunksize=1)
            gd.store(path("features"), (mark, {h: dict(X=x, **{k: before[h][k][i] for k in ("u", "l", "fam", "far")}) for (h, i), x in zip(fails.items(), X)}))
        if not os.path.exists(path("plain")):                         # a sample of scored inputs, for the share of AC runs of the two rules that learn nothing during the day
            P = {k[1]: dict(fam=a["fam"], p=a["p"], r=a["r"], n=n) for k, a, n, _, _ in pool_stage(pool, {(d, h): (n_plain, l, "first", SET["c"], SET["r_min"]) for h, l in use.items()}, SEEDS["plain"] + add)}
            gd.store(path("plain"), (mark, P))
        if not os.path.exists(path("time")):                          # timed direct runs: number, seconds
            z = {h: np.zeros(2) for h in use}
            tasks = [(d, h, 250, q, use[h]) for h in use for q in np.random.SeedSequence([*seed["time"], h]).spawn(n_time // 250)]
            for h, k, q in pool.imap_unordered(time_task, tasks):
                z[h] += k, q
            gd.store(path("time"), (mark, z))
    say(f"  all runs of day {d} are stored, {time.time() - t0:.0f} s since the start of this command")
    return read(name, out)


def read(name, out):
    """Stored results of a stage."""
    d = STAGES[name]["day"]
    folder = os.path.join(out, f"day{d}" + "_practice" * (name == "practice"))
    for k in ("direct", "chains", "features", "plain", "time"):
        if not os.path.exists(os.path.join(folder, k + ".pkl")):
            raise SystemExit(f"stage {name}: {os.path.join(folder, k + '.pkl')} is missing, the runs of this stage are not complete")
    before = gd.load(os.path.join(folder, "direct.pkl"))[1]
    use, left = R.thresholds(before)
    mark, (_, _, _, C) = gd.load(os.path.join(folder, "chains.pkl"))
    X, P, Z = (known(os.path.join(folder, k + ".pkl"), mark) for k in ("features", "plain", "time"))
    if any(list(b) != list(use) for b in C) or len(before) != len(STAGES[name]["hours"]):
        raise SystemExit(f"stage {name}: the runs of this stage are not complete")
    return dict(d=d, use=use, left=left, before=before, C=C, X=X, P=P, T=Z, boot=[SEEDS["boot"] + STAGES[name]["add"], d], first=R.load_model(os.path.join(out, "train", "classifier.npz")), train=training(os.path.join(out, "train"), name), folder=folder)


# ------------------------------------------------------------------ analysis
def quotient(a, b, f="{:.1f}"):
    """Ratio a/b of two sums over the day, with its 95% interval from their resamples (random_accurate_runs_adaptive.ends)."""
    x = a / b
    return f"{f.format(x[0])} [{', '.join(f.format(v) for v in ends(x))}]" if x[0] > 0 else "none"


def propagation(before, say):
    """Generations 1 to 4 in the direct runs of the day, for the cascades that start with an outage, under both collapse rules."""
    D = list(before.values())
    count, number, after = (sum(r[k] for r in D) for k in ("count", "number", "after"))                       # count: collapse rule, cause, group, generation
    size = np.array([0, 1, 2, 2])                                      # branches out at the start in the four groups: no outage, one branch, two that share a bus, two others
    say(f"  Propagation in the direct runs of all {len(D)} hours, schedule without action: branches lost in a generation for each one lost in the generation before, generations 1 to 4 (records of one utility: {', '.join(f'{x:.3f}' for x in RECORD)})")
    for name, w in (("weights of the model, half of the outages with one branch and half with any two", np.where(size > 0, 1.0, 0.0)), ("weights close to those of the records, 93% with one branch and 7% with two that share a bus", np.array([0, 0.93, 0.07, 0]) / np.maximum(number, 1))):
        for r, rule in enumerate(("uniform", "local")):
            z = np.einsum("g,cgk->ck", w, count[r].astype(float))      # branches lost by cause and generation
            lost = np.concatenate([[(w * number * size).sum()], z.sum(0)])
            lam = lost[1:5] / np.maximum(lost[:4], 1e-300)
            say(f"    {name}, {rule} collapse rule: {', '.join(f'{x:.3f}' for x in lam)}; average over all generations {lost[1:].sum() / lost.sum():.3f}; share of further outages in generation 1 {100 * z[1, 0] / max(z[:, 0].sum(), 1e-300):.0f}% and in "
                f"generation 2 {100 * z[1, 1] / max(z[:, 1].sum(), 1e-300):.0f}%; cascades that go on after the first outage {100 * (w * after[r]).sum() / (w * number).sum():.1f}%")
    say(f"    inputs without an outage: {after[0, 0]} of {number[0]} cascades lose a branch")


def analyse(Z, say):
    """Results of a day as in random_accurate_runs_adaptive.analyse: the sums over the hours, with N_BOOT resamples behind the estimate, and in addition the ratio for the failures with and without a further outage."""
    d, use, C, H, rng, first, train = Z["d"], Z["use"], Z["C"], list(Z["use"]), np.random.default_rng(Z["boot"]), Z["first"], Z["train"]
    n_train, nc, nh, nb, n_dir = train["runs"], len(C), len(H), 1 + T.N_BOOT, Z["before"][H[0]]["n"]
    ones, hist = np.ones(NF), [History() for _ in C]
    rule = dict(first=SET, A=dict(SET, c=R.C_RATE, r_min=R.R_MIN, r_none=None))                                 # the two rules that learn nothing during the day
    q, V, N = np.zeros((nh, nb)), np.zeros((nc, nh, nb)), {k: np.zeros((nh, nb)) for k in rule}                 # risk, variance of the estimate of a chain, AC runs of the two rules
    qk, Vk, share = np.zeros((2, nh, nb)), np.zeros((2, nc, nh, nb)), np.zeros((2, nh), int)                     # the same for the failures with and without a further outage, and their numbers
    est, own, made, second, sec, inputs, lowest, unit = (np.zeros((nc, nh)) for _ in range(8))
    n_none, n_low, at_low, largest = 0, 0, np.zeros(2, int), 0.0
    for j, (h, l) in enumerate(use.items()):
        a, P = Z["X"][h], Z["P"][h]
        F, X, kind = a["fam"], a["X"], np.where(a["l"] > a["u"], a["far"][:, 1], a["far"][:, 0]) > 0            # kind: the cascade with the larger loss has a further outage
        kind = np.stack([kind, ~kind]).astype(float)
        share[:, j] = kind.sum(1)
        w, p = Q.counts(rng, F.size, T.N_BOOT), score(first, None, X, l)
        q[j], mean = np.maximum(w.sum(1), 0.5) / n_dir, lambda x: w @ x / np.maximum(w.sum(1), 1e-9)
        qk[:, j] = [w @ k / n_dir for k in kind]
        n_none += int((F == 0).sum())
        for k, s in rule.items():
            N[k][j] = need(mean(1 / rate(p, F, ones, s)), q[j], (rate(P["p"], P["fam"], ones, s) / P["r"]).sum() / P["n"])
        for c, (b, x) in enumerate(zip(C, hist)):
            b, u = b[h], np.zeros(F.size)
            p, g = score(first, b["model"], X, l), PART ** 2 / b["n"]
            x.new_hour()
            for k in range(PART.size):
                f, i = x.factor(), b["part"] == k
                r = rate(p, F, f)
                u += g[k] / r
                n_low += int((r[F > 0] <= SET["r_min"] * (1 + 1e-9)).sum())
                if not np.allclose(b["r"][i], rate(b["p"][i], b["fam"][i], f)):
                    raise SystemExit(f"day {d}, {h} h: the stored probabilities are not those of the repeated chain")
                x.add(b["fam"][i], b["p"][i], b["ens"][i, 1] > l)
            V[c, j], unit[c, j] = q[j] * mean(u) - q[j] ** 2 * g.sum(), g.sum()
            Vk[:, c, j] = [w @ (u * k) / n_dir - v ** 2 * g.sum() for k, v in zip(kind, qk[:, j])]
            y, z = (b["ens"][:, 1] > l) / b["r"], b["r"] <= SET["r_min"] * (1 + 1e-9)
            est[c, j] = (y * (PART / b["n"])[b["part"]]).sum()
            own[c, j] = (y ** 2 * (PART / b["n"])[b["part"]] ** 2).sum() - est[c, j] ** 2 * g.sum()
            made[c, j], second[c, j], lowest[c, j], inputs[c, j] = b["r"].size + 1, b["two"].sum(), z.sum(), b["n"].sum()
            at_low += int(z.sum()), int((y[z] > 0).sum())
            largest = max(largest, float((y * (PART / b["n"])[b["part"]]).max() / max(est[c, j], 1e-300)) if y.size else 0.0)
            sec[c, j] = b["sec_fast"] + b["sec_fit"] + b["sec_ac"].sum()
    pick = np.concatenate([np.arange(nc)[:, None], rng.integers(0, nc, (nc, T.N_BOOT))], 1)
    take = lambda v: np.take_along_axis(v, pick[:, None, :], 0)        # resampled chains: chain, hour, resample
    W, runs = take(V), made[pick].transpose(0, 2, 1)
    scale = W / (CV * q) ** 2                                          # inputs for the aim CV over the inputs used
    S = dict(equal=(q * (1 - q) / W.mean(0)).sum(0), aim=((1 / q - 1) / CV ** 2).sum(0), made=runs.sum(1).mean(0), strict=(np.maximum(1, scale) * runs).sum(1).mean(0), scaled=(scale * runs).sum(1).mean(0),
             first=N["first"].sum(0), A=N["A"].sum(0), second=second.sum(1)[pick].mean(0), strict_two=(np.maximum(1, scale) * (made + second)[pick].transpose(0, 2, 1)).sum(1).mean(0),
             day=nh * (q * (1 - q)).sum(0) / W.mean(0).sum(0))             # day: direct runs, equally many at every hour, for the accuracy of the sum over the day
    for k, key in enumerate(("with", "without")):
        v = take(Vk[k]).mean(0)
        S[key] = np.where(qk[k] > 0, qk[k] * (1 - qk[k]) / np.where(qk[k] > 0, v, 1.0), 0.0).sum(0)
    q0, v0, t_dir = q[:, 0], V[:, :, 0], np.array([Z["T"][h][1] / Z["T"][h][0] for h in H])
    equal, cv, total = q0 * (1 - q0) / v0.mean(0), np.sqrt(v0.mean(0)) / q0, int(round(q0.sum() * n_dir))

    say("=" * 190)
    say(f"Day {d}, with further outages of branches next to a lost one, p = {P_FURTHER}: {nh} hours, {total} direct failures in {n_dir} runs at each hour, {n_none} of them without an outage; hours left out "
        + (", ".join(f"{h} h ({x} failures above {l:.0f} MWh)" for h, l, x in Z["left"]) or "none") + f"; {nc} chains")
    say("  h: hour, l: threshold (MWh), failed: direct failures, further: share of them with a further outage; means of the chains: inputs (millions), AC runs made, and coefficient of variation (c.v.) reached; direct runs for the same accuracy (millions) and")
    say("  their ratio to the AC runs made, without the training runs; AC runs for a 10% c.v., number of inputs known in advance, for the chains, the first score alone, and estimator A; risks in 1e-4 from the chains (se: standard error) and from direct sampling;")
    say("  z: their difference over its standard error")
    say(f"{'':28s}|{'made by the chains':^26s}|{'same accuracy':^16s}|{'AC runs for a c.v. of 10%':^32s}|{'risk (1e-4)':^32s}")
    say("   h     l  failed  further |  inputs   AC runs   c.v. |  direct  ratio |   chains  first score        A |  chains   (se)  direct      z")
    pw, se = est.mean(0), np.sqrt(v0.sum(0)) / nc
    z, ten = (pw - q0) / np.sqrt(se ** 2 + q0 * (1 - q0) / n_dir), (v0 / (CV * q0) ** 2 * made).mean(0)        # ten: AC runs of a chain for the aim CV, number of inputs known in advance
    for j, h in enumerate(H):
        say(f"  {h:2d}  {use[h]:4.0f}   {int(round(q0[j] * n_dir)):5d}     {100 * share[0, j] / max(share[:, j].sum(), 1):3.0f}% |  {inputs[:, j].mean() / 1e6:6.2f}  {made[:, j].mean():8.0f}  {100 * cv[j]:4.1f}% |  {equal[j] / 1e6:6.2f}  {equal[j] / made[:, j].mean():5.0f} | {ten[j]:8.0f}     "
            f"{N['first'][j, 0]:8.0f} {N['A'][j, 0]:8.0f} |   {1e4 * pw[j]:5.3f} ({1e4 * se[j]:5.3f})  {1e4 * q0[j]:5.3f}  {z[j]:5.2f}")
    say(f"  AC runs made by the chains: {', '.join(f'{x:.0f}' for x in made.sum(1))}; training runs {n_train}; coefficient of variation of an hour {100 * cv.min():.1f}% to {100 * cv.max():.1f}%, above 10% at {(cv > CV).sum()} hours")

    # main result and the other counts
    two = S["second"] + n_train + train["two"]
    say(f"  MAIN RESULT, direct runs for the accuracy of the chains over the AC runs made: with the training runs {quotient(S['equal'], S['made'] + n_train)}, without the training runs {quotient(S['equal'], S['made'])}")
    say(f"  the same with the training runs and every cascade counted as a run {quotient(S['equal'], S['made'] + two)}; against direct sampling that omits the inputs without an outage {quotient(S['equal'] / 2, S['made'] + n_train)}; "
        f"with equally many direct runs at every hour, for the accuracy of the sum over the day {quotient(S['day'], S['made'] + n_train)}")
    say(f"  for a 10% coefficient of variation at every hour, with the training runs: stricter count {quotient(S['aim'], S['strict'] + n_train)}, and with every cascade counted as a run {quotient(S['aim'], S['strict_two'] + n_train + train['two'])}")
    say(f"  the same as if the number of inputs were known in advance: chains {quotient(S['aim'], S['scaled'] + n_train)}, first score alone {quotient(S['aim'], S['first'] + n_train)}, estimator A {quotient(S['aim'], S['A'] + n_train)}")
    say(f"  failures with at least one further outage: {share[0].sum()} of {total} direct failures ({100 * share[0].sum() / total:.1f}%), by hour {100 * (share[0] / share.sum(0)).min():.0f}% to {100 * (share[0] / share.sum(0)).max():.0f}%. Main result for the risk of these failures alone, with the training runs "
        f"{quotient(S['with'], S['made'] + n_train)}, and for the risk of the failures without one {quotient(S['without'], S['made'] + n_train)} (hours without such a failure, which count zero here: {(share[0] == 0).sum()} and {(share[1] == 0).sum()})")

    # tests of the estimates
    ratio, err = pw.sum() / q0.sum(), np.sqrt((se ** 2).sum() + (q0 * (1 - q0)).sum() / n_dir) / q0.sum()
    bias, chi = 2 * stats.norm.sf(abs(ratio - 1) / err), float((z ** 2).sum())
    say(f"  chains against direct sampling: sum of the risks over the direct one {ratio:.3f} (standard error {err:.3f}, p = {bias:.3f}), chi-square {chi:.1f} over {nh} hours (p = {stats.chi2.sf(chi, nh):.3f}), largest |z| {np.abs(z).max():.2f}")
    between = ((est - pw) ** 2 / v0.mean(0)).sum() if nc > 1 else np.nan
    say(f"  variance between the chains over the calculated one {between / max((nc - 1) * nh, 1):.2f} (one-sided p = {stats.chi2.sf(between, (nc - 1) * nh) if nc > 1 else np.nan:.3f}, a rough guide); coefficient of variation that a chain finds from its own failures over the calculated one, "
        f"median over the chains and hours {np.median(np.sqrt(np.maximum(own, 0)) / np.maximum(est, 1e-30) / cv):.2f}; largest share of one failure in the estimate of an hour {100 * largest:.0f}%")

    # failures that were not seen, and processor time
    top = limit(total)
    unseen = [(q0 * (1 - q0) / (v0.mean(0) + q0 * top * unit.mean(0) / r)).sum() / (S["made"][0] + n_train) for r in (SET["r_min"], SET["r_none"])]
    strict = [S["aim"][0] / ((np.maximum(1, (v0 + q0 * top * unit / r) / (CV * q0) ** 2) * made).sum(1).mean() + n_train) for r in (SET["r_min"], SET["r_none"])]
    say(f"  direct failures with an outage and the smallest probability, over all parts and chains: {n_low} of {(total - n_none) * PART.size * nc}; share of the AC runs with the smallest probabilities {lowest.sum() / made.sum():.2f}, failures among them {at_low[1]}; upper 95% limit "
        f"of the share of a kind of failure that is not among the {total} direct failures {100 * top:.3f}%. With this share at the smallest probability, the main result would be {unseen[0]:.1f} for inputs with an outage and {unseen[1]:.1f} for inputs without one, and the stricter count {strict[0]:.1f} and {strict[1]:.1f}")
    s_dir, s_c, s_t = (equal * t_dir).sum(), sec.sum(1).mean(), train["fast"] + train["ac"] + train["fit"]
    parts = [np.mean([sum(f(b[h]) for h in H) for b in C]) / 3600 for f in (lambda b: b["sec_ac"].sum(), lambda b: b["sec_fast"], lambda b: b["sec_fit"])]
    say(f"  processor time (core-hours) at the same accuracy: direct sampling {s_dir / 3600:.2f} ({1e3 * s_dir / equal.sum():.2f} ms a run); a chain {s_c / 3600:.2f}, of which AC runs {parts[0]:.2f}, fast runs {parts[1]:.2f}, and fits {parts[2]:.2f}; training {s_t / 3600:.2f}; "
        f"direct sampling over a chain {s_dir / s_c:.2f}, with the training {s_dir / (s_c + s_t):.2f}. All runs of the day took {sum(r['sec'] for r in Z['before'].values()) / 3600:.1f} for the direct runs and {sec.sum() / 3600:.1f} for the chains")
    propagation(Z["before"], say)
    gd.write_table(os.path.join(Z["folder"], "hours.dat"), ["day", "h", "threshold", "risk", "direct_failures", "with_further_outage", "inputs", "runs_made", "cv", "runs_direct_same_accuracy", "runs_10_chains", "runs_10_first_score", "runs_10_A", "risk_chains", "se_chains", "z"],
                   [[d, h, use[h], float(q0[j]), int(round(q0[j] * n_dir)), int(share[0, j]), float(inputs[:, j].mean()), float(made[:, j].mean()), float(cv[j]), float(equal[j]), float(ten[j]), float(N["first"][j, 0]), float(N["A"][j, 0]), float(pw[j]), float(se[j]), float(z[j])]
                    for j, h in enumerate(H)])
    return S, bias, s_dir / s_c, s_dir / (s_c + s_t), nh


def outcome(name, out, say):
    """Tables of a stage, the outcome by the preset rules, and the last line."""
    Z = read(name, out)
    S, bias, time_ratio, time_ratio_all, nh = analyse(Z, say)
    n_train = Z["train"]["runs"]
    x = S["equal"] / (S["made"] + n_train)
    say("-" * 190)
    say("OUTCOME BY THE PRESET RULES" + " (practice on three hours of a design day, the words have no meaning)" * (name == "practice"))
    word = "the gain stays above a hundredfold" if ends(x)[0] > 100 else "the gain stays above a hundredfold in part" if x[0] > 100 else "the gain falls below a hundredfold"
    say(f"  {word}: {quotient(S['equal'], S['made'] + n_train)} times fewer AC runs than direct sampling at equal mean squared error, training runs counted")
    found = "a bias is found" if bias < 0.01 else "no bias is found"
    say(f"  {found} at the 1% level: p = {bias:.3f} for the sum of the risks over the day")
    say(("SUMMARY" if name == "test" else "PRACTICE ONLY, no result:") + f" day {Z['d']}, {nh} hours, further outages with p = {P_FURTHER}: direct runs over AC runs at equal mean squared error, training runs counted, {quotient(S['equal'], S['made'] + n_train)} ({word}); stricter count for a 10% coefficient of variation "
        f"at every hour {quotient(S['aim'], S['strict'] + n_train)}; processor time of direct sampling over a chain {time_ratio:.2f}, with the training {time_ratio_all:.2f}; test for a bias p = {bias:.3f} ({found})")


# ------------------------------------------------------------------ stages
STAGES = dict(test=dict(day=DAY, hours=tuple(range(24)), direct=N_DIRECT, chains=N_CHAIN, plain=N_PLAIN, time=N_TIME, add=0),
              practice=dict(day=PRACTICE_DAY, hours=PRACTICE_HOURS, direct=N_DIRECT // 5, chains=2, plain=N_PLAIN // 5, time=N_TIME // 4, add=OTHER))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("train", "practice", "test", "tables"))
    ap.add_argument("--procs", type=int, default=18)
    ap.add_argument("--out", required=True, help="folder for all results")
    ap.add_argument("--repo", help="root of the repository, if the program does not lie in it")
    ap.add_argument("--design", action="store_true", help="training runs with the seeds of the design runs")
    ap.add_argument("--size", type=int, default=1, help="divides the numbers of runs in a functional test, not for the stage test")
    args = ap.parse_args()
    t0, say, out = time.time(), lambda t: print(t, flush=True), os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    say("=" * 190)
    say(f"Random accurate runs with further outages of branches next to a lost one, stage {args.stage}" + time.strftime(", started %Y-%m-%d %H:%M"))
    say(f"p = {P_FURTHER}; settings {SET}, {FIT}")
    if args.stage == "test" and (args.design or args.size != 1):
        raise SystemExit("the stage test has preset seeds and numbers of runs")
    if args.stage == "train":
        train(args.procs, os.path.join(out, "train"), out, OTHER if args.design else 0, say, args.size)
    elif args.stage in STAGES:
        stage(args.stage, args.procs, out, say, args.size)
        report(os.path.join(out, "train"), say)
        outcome(args.stage, out, say)
    else:
        report(os.path.join(out, "train"), say)
        outcome("test" if os.path.exists(os.path.join(out, f"day{DAY}", "chains.pkl")) else "practice", out, say)
    if args.stage != "tables":
        with open(os.path.join(out, "commands.log"), "a") as f:         # the last line printed stays the one above
            f.write(time.strftime("%Y-%m-%d %H:%M ") + " ".join(sys.argv[1:]) + f", {time.time() - t0:.0f} s\n")


if __name__ == "__main__":
    main()
