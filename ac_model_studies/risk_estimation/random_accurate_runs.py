#!/usr/bin/env python3
"""Random routing from a fast model to the AC cascade model on a full day, with every setting preset (IEEE 118-bus system).

Run:   python3 -I ac_model_studies/risk_estimation/random_accurate_runs.py --stage STAGE [--procs 9]
  --stage design      training runs on days 1 and 2, classifier, expected ratios
  --stage practice    small run of the test stage on three hours of day 2
  --stage test        day 3
It needs dl/case118.m and, for the stage test, trained_score.npz (the classifier), the stages schedules and base of verified_actions.py in
build/day_ac/, and the training runs of the stage design. Stage results are stored in build/day_ac_routing/. The stage test writes
tables/ac_model_studies/day_ac_routing.dat. numpy and scipy only. The stage design fits the classifier only if its file does not exist.

Question. The risk Pr(ENS > l) at one hour is estimated from N inputs u drawn from the model's own distribution. A fast model gives each input
a score without any AC run, and the AC model runs with a known probability r(u) that depends only on this score. The estimate is the mean of
(B/r) Y, with B ~ Bernoulli(r) and Y the failure indicator of the AC model. It is unbiased for every score as long as r >= r_min > 0. How many
times fewer AC runs than direct sampling does it need for a 10% coefficient of variation, and what bias results if only the inputs beyond a
preset margin go to the AC model? random_accurate_runs_one_hour.py gave a negative answer for a fast model that was a DC cascade stopped early.

AC model, schedule, and failures. Those of verified_actions.py for the schedule without action, that is, 10% reserve, post-outage limits at the trip
thresholds, and the larger loss of the two collapse rules. The second rule is omitted where the first one already gives a failure, since the
indicator is then known. Both models are prototypes that have not been compared with real cascades.

Fast model (class Fast). For the same input, the DC cascade of dc_cascade_model.py with the schedule and losses of the AC model. At every generation
of trips, a linear balance of reactive power is added. Every branch consumes F^2 x, with F its DC flow, half at each end; units hold the
voltage of their bus without a limit; and the other voltages, the reactive outputs, and the reactive flows follow from the susceptance matrix
of the remaining network. A branch trips when its estimated apparent power at either end exceeds the trip threshold of the AC model. With trips
on active power alone, the losses and trips equal those of dc_cascade_model.simulate (test on 300 runs of day 2).
The fast model gives 24 features. Eight describe the first topology, and the same eight, at their worst value over the cascade, describe the
whole run: the largest loading with active and with apparent power, the largest angle difference over a branch, the spread of the angles, the
reactive losses, the lowest voltage, and the largest and the summed excess of the units over their reactive limits. The others are the loss
of the fast model, the generations of trips, the branches lost, the deviation of the net load from its forecast, the forecast net load, the
number of branches loaded at 95% to 100% of their threshold at the first and at the last topology, and the largest normalized forecast error.
Classifier. 800 boosted symmetric trees of depth 3 on these features and on the threshold l as a share of the forecast net load (logistic loss,
64 classes for each feature, step 0.1, ridge penalty 6 on the leaf values with weights of mean one). It predicts the probability p of a
failure. Every training run is used at seven thresholds (500, 750, 1,000, 1,500, 2,000, 3,000, and 4,000 MWh) with its weight in the model's
own distribution.

Training runs, at all hours of days 1 and 2 (163,822 AC runs, counted once for the day in the comparison).
  Round 0. 60,000 inputs at each hour. The AC model runs with probability min(1, max(1e-3, c/t)), with t the smallest tail share of the input
  over the stress features (without the lowest voltage at the first topology) and c set for 900 runs at each hour. 43,295 AC runs.
  Round 1. 1,000,000 inputs at each hour, scored by a classifier with 400 trees (ridge penalty 2) trained on round 0, at the threshold whose
  risk in round 0 was nearest to 1e-4. The AC model runs with probability min(1, max(3e-4, c sqrt(p))), with c set for 2,500 runs at each hour.
  120,527 AC runs.
  Both rounds were routed with an earlier version of the fast model, in which branches tripped on active power alone. The AC runs and their
  probabilities stay valid, and the features were computed again with the final version.
  The stored runs were made with development versions of the functions below. In these versions a worker stored the reactive solution by the
  outage pattern alone, although it also depends on the islands without a committed unit, so the score of a few runs depended on the order of
  the tasks. A test on the design days found this before the script was stored, and it is corrected. Of 2,400 stored training runs, 2 had features that
  differ from the corrected ones. This can only make the score slightly worse, since the routing probabilities are recorded. The classifier
  was not fitted again. With the corrected features the ratios of the preset rule below are the same, and two calls of the fast stage with one
  seed give identical results. Its file in the repository is the one that is tested, and a run of the stage design from scratch can give a
  slightly different one.
  In both rounds the second collapse rule is omitted where the first one loses more than 2,160 MWh, so a few labels at 3,000 and 4,000 MWh can be
  too low. This can make the classifier worse, but it cannot bias the estimate.

Preset routing rule for all hours. r = min(1, max(R_MIN, C_RATE sqrt(p))), with C_RATE = 3 and R_MIN = 0.002.
Preset number of inputs. N = 3,000,000 at each hour, all of them scored, also those without an initiating outage.

How the values were chosen, on days 1 and 2 only. With a classifier trained on one day and the weighted AC runs of round 1 on the other day, the
ratio of direct to routed AC runs was computed for c from 0.5 to 50 and r_min from 1e-4 to 5e-3 (printed by the stage design). Round 1 was
routed with a classifier trained on round 0 of both days, which does not bias this comparison.
  The preset rule gave ratios of 124 on day 1 (22 hours) and 105 on day 2 (23 hours), without the training runs, with about 1.75 million
  inputs for a 10% coefficient of variation. The best values of the grid were 210 and 136, with c = 1 and r_min = 1e-4.
  R_MIN is thus 20 times the best value of the grid. It is the margin against failures that the score misses. If these hold a share x of the
  risk p, the relative variance grows by up to x/(N p R_MIN), so a share of 1% at p = 1e-4 adds 0.017. The training runs cannot bound this
  share well, since one missed failure in round 1 would have had a weight of 3,333.
  C_RATE = 3 needs a third of the inputs of c = 1 for about the same number of AC runs.
  With the earlier version of the fast model, 800 trees were better than 400, 1,200 gave no clear further gain, depth 4 and ridge penalties of 2
  and 6 made little difference, and a ridge penalty of 0.2 failed on the other day (ratios below 7). The larger penalty was kept.
  A first run of the stage practice (day 2, classifier of day 1, 500,000 inputs at each hour) had one failure with p = 1e-5 that held 88% of the
  estimate at 19 h. By the linear estimate, a branch had an apparent power above its threshold and an active power below it. The trip rule of
  the fast model was changed for this reason, and R_MIN was raised from 0.001 to 0.002.
  The stage practice with the final rule (day 2, classifier of day 1, 1,000,000 inputs at 3, 8, and 19 h) came last and changed no setting. Its
  ratio was 34 [22, 83] over these three hours, below the expected one, with most of the AC runs at 8 h. Its processor time was 1.7 times that of direct
  sampling. From the training runs, the expected processor time of the AC runs of the routed estimator is 0.7 core-hours on day 1 and 2.0 on day 2.
  N was lowered from 4,000,000 to 3,000,000 to keep the stage test within half an hour.

What was known before. The results of verified_actions.py, stratified_design_parts.py, and verified_actions_counts.py for day 3 had been read, among them the
risks by hour and the range of the thresholds, the counts of failures by family, the gains of the stratified design (4.6 and 5.1), the strong effect of its
loading cut-off, and the fact that all failures near 1e-4 involve a voltage collapse. This fact, which quick tests on day 2 had also shown for
most losses, is the reason for the reactive balance in the fast model. No run of day 3, with the fast or the AC model, was made for this
script before it was stored, and no setting was compared on day 3.

Test on day 3, set in advance. At each hour the threshold is the one of verified_actions.py, that is, the one among 500, 750, ..., 4,000 MWh whose risk in
the 1,000,000 stored direct runs is nearest to 1e-4. Hours with a risk below 5e-5 there are left out and counted. This choice uses the direct
runs, and the design does not.
  (a) Main result. The AC runs for a 10% coefficient of variation, summed over the hours, direct divided by routed. Direct sampling needs
      100 (1 - p)/p runs, with p the direct estimate. The routed estimator needs N* = 100 (E[(B/r)^2 Y] - p^2)/p^2 inputs, with both moments
      from the routed runs, times the AC runs for one input, plus the AC base case of the hour. The ratio is stated first without and then with the
      training runs counted once. No AC screens are used.
  (b) Bias. The routed estimate divided by the direct one, at each hour and for the sum over the hours, and a chi-square statistic.
  (c) Routing by a margin alone. The estimate from the runs with r = 1 (p of at least 1/9) and, as a second definition, the one from the runs above
      the score cut that sends as many inputs to the AC model as the preset rule. The cut follows from the scores alone. Both estimates come
      from the routed runs with their weights. For the fast model alone, the share of inputs with a loss of the fast model above the threshold,
      and the mean prediction of the classifier.
  (d) Processor time for the same error, with the fast runs, their scores, and the AC runs, against 4,000 direct AC runs at each hour that are
      timed in the same stage with the same rule for the second collapse rule. Other programs use the machine at the same time, so the times
      are approximate.
  (e) The ratio against direct sampling that omits the runs without an initiating outage, which are half of all runs.
  95% intervals come from 2,000 bootstrap resamples with Poisson counts of the routed failures, the AC runs, and the direct failures; those of
  the direct risks are Clopper-Pearson intervals. They cannot show failures with a low score that no routed run met. The comparison (b) with the
  direct runs is the test for these. The need of the routed estimator in (a) is therefore an estimate from the failures that were met; the
  script also prints how much it would grow with one more failure at r = R_MIN. The interval of the loss of the fast model is a Clopper-Pearson
  interval divided by the direct estimate.
  The fast model trips on estimated apparent power, so its loss in (c) is not the loss of dc_cascade_model.py, which was not computed.
  The direct estimate uses the 1,000,000 stored runs of each hour alone. The earlier verification runs of verified_actions.py at 3 and 4 h are not
  added, since their number depended on their results.
Not counted: the AC runs of quick tests on the design days and of the stage practice, which trained no classifier, and the direct runs that
select the thresholds.
Seeds: 101 and 102 (round 0), 201 (round 1), 20261301 (inputs and routing), 20261302 (times), 20261303 (bootstrap). The stage practice adds
1,000 to the last three.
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
from stratified_sampling_one_hour import family_list

NF = 1 + 186 + 186 * 185 // 2                                        # initiating families
N_BLOCK = 250                                                        # families of one task of the fast model
N_MAX = 20000                                                        # most runs that the fast model solves together
BLOCKS = [(0, 1)] + [(lo, min(lo + 31, 187)) for lo in range(1, 187, 31)] + [(lo, min(lo + N_BLOCK, NF)) for lo in range(187, NF, N_BLOCK)]
FEATURES = ("load1", "load1_q", "angle1", "spread1", "loss1", "vmin1", "qmax1", "qsum1", "load", "load_q", "angle", "spread", "loss", "vmin", "qmax",
            "qsum", "ens", "ngen", "nlost", "net", "total", "near1", "near", "zmax")
DESIGN_DAYS, LOAD_MW = (1, 2), 4242.0                                # days of the design, nominal load (MW)
N_ROUND0, M_ROUND0, R_ROUND0 = 60000, 900, 1e-3                      # first round of training runs: inputs, aim of AC runs at each hour, lowest rate
N_ROUND1, M_ROUND1, R_ROUND1, N_TREE0, RIDGE0 = 10 ** 6, 2500, 3e-4, 400, 2.0    # second round, classifier that routes it
STOP_TRAIN = 2160.0                                                  # training runs: a larger loss of the first collapse rule omits the second (MWh)
L_TRAIN = (500.0, 750.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0)     # thresholds of the training rows
N_BIN, DEPTH, N_TREE, RATE, RIDGE = 64, 3, 800, 0.1, 6.0             # classifier
C_RATE, R_MIN, N_INPUT = 3.0, 2e-3, 3 * 10 ** 6                      # routing rule and inputs at each hour
N_TIME, N_BOOT, N_CACHE = 4000, 2000, 1500                            # timed direct runs at each hour, resamples, stored reactive solutions
N_PRACTICE, N_PRACTICE_DIRECT, PRACTICE_HOURS = 10 ** 6, 10 ** 5, (3, 8, 19)
SEEDS = dict(round0=101, route0=102, round1=201, pool=20261301, time=20261302, boot=20261303)
MODEL = os.path.join(HERE, "cascade_models", "trained_score.npz")
EDGES = np.concatenate([[-99.0], np.linspace(-12, 0, 601)[1:-1], [1.0]])     # classes of log10 of the predicted probability
W = None                                                             # models of a worker, by day


# ------------------------------------------------------------------ fast model
class Fast:
    """DC cascade of dc_cascade_model.py for many runs at once, with a linear estimate of voltages and reactive flows at every step.

    Rules, dispatch, and losses are those of dc_cascade_model.simulate. In addition, at every topology and with the DC flows F (p.u.) the reactive
    balance is solved for voltages near 1 p.u.: every branch consumes F^2 x, half at each end, units hold the voltage of their bus without a
    limit, and the voltages at the other buses, the reactive outputs, and the reactive flows follow from linear equations. A branch trips when
    its estimated apparent power at either end exceeds its threshold, as in the AC model, or when its active power does if active is true."""
    active = False

    def __init__(self, w):
        g, ac = self.g, self.ac = w.g, w.ac
        self.w = w
        self.x = 1.0 / g.b
        self.pq, self.pv = np.flatnonzero(~ac.isreg), np.flatnonzero(ac.isreg)
        B = np.zeros((g.nb, g.nb))
        np.add.at(B, (ac.Yr, ac.Yc), -ac.yfull.imag)                  # reactive injection = B V for equal angles
        self.B, self.yb = B, -ac.yval.imag
        self.cache = {}

    def reactive(self, out_row, labels, dead):
        key = np.packbits(out_row).tobytes() + np.packbits(dead).tobytes()     # the islands without supply depend on the commitment
        r = self.cache.get(key)
        if r is None:
            B, ac = self.B.copy(), self.ac
            for l in np.flatnonzero(out_row):
                f, t, y = ac.f[l], ac.t[l], self.yb[l]
                B[f, f] -= y[0]; B[f, t] -= y[1]; B[t, f] -= y[2]; B[t, t] -= y[3]
            pq, pv = self.pq, self.pv
            M = B[np.ix_(pq, pq)]
            d = np.flatnonzero(dead[labels[pq]])                      # buses without supply keep 1 p.u.
            M[d] = 0.0; M[d, d] = 1.0
            Mi = np.linalg.inv(M)
            c = -(B[np.ix_(pq, pv)] @ ac.Vset[pv])
            off = np.zeros(pq.size); off[d] = 1.0; c[d] = 1.0
            # V_pq = Mi (c + q_pq); Q_pv = B_gl V_pq + B_gg Vset - q_pv
            Bgl = B[np.ix_(pv, pq)]
            r = (Mi, Mi @ c, 1.0 - off, Bgl, B[np.ix_(pv, pv)] @ ac.Vset[pv])
            if len(self.cache) >= N_CACHE:
                self.cache.clear()
            self.cache[key] = r
        return r

    def run(self, h, s, out_row, E):
        """Runs with the errors E (rows W, eps) and the common initiating outages out_row. Returns the matrix of FEATURES."""
        g, ac, w, n = self.g, self.ac, self.w, E.shape[0]
        U = np.concatenate([np.zeros((n, 3)), E], 1)
        mL, mS = g.errors(U, float(c118.LAMBDA_H[h]))
        share = 1.0 + s["share"]
        mb = mL[:, g.zone]
        Pl = share * g.Pload[h] * mb
        Ql = ac.Qd * (g.Pload[h].sum() / g.Pd.sum()) * mb
        Ps = g.Psol[h] * mS[:, np.maximum(g.solar_zone_index, 0)]
        Pl0 = np.maximum(share * g.Pload[h] * mb, 1e-12)
        Pg = np.tile(s["pg"], (n, 1))
        comm = s["pg"] > 1e-6
        net0 = share * g.Pload[h].sum() - g.Psol[h].sum()
        X = np.zeros((n, len(FEATURES)))
        X[:, 19] = (Pl.sum(1) - Ps.sum(1)) / net0 - 1.0
        X[:, 20] = net0 / g.Pd.sum()
        X[:, 23] = np.abs(E[:, 1:]).max(1)
        out = np.tile(out_row, (n, 1))
        active = np.arange(n)
        X[:, 13] = np.inf
        for gen in range(c118.MAX_GEN + 1):
            if not active.size:
                break
            if gen == 0:
                grp = [active]
            else:
                _, inv = np.unique(np.packbits(out[active], axis=1), axis=0, return_inverse=True)
                o = np.argsort(inv, kind="stable")
                grp = np.split(active[o], np.flatnonzero(np.diff(inv[o])) + 1)
            alive = []
            for sel in grp:
                row = out[sel[0]]
                ins, labels, K, keep, Binv = g.topology(row)
                Pgs, Pls, Pss = Pg[sel], Pl[sel], Ps[sel]
                X[sel, 16] += g.balance(labels, K, Pgs, Pls, Pss, comm) / share
                Pg[sel], Pl[sel], Ps[sel] = Pgs, Pls, Pss
                th = np.zeros((sel.size, g.nb))
                th[:, keep] = (Pgs @ g.Cg - Pls + Pss)[:, keep] @ Binv.T
                ang = (th[:, g.f] - th[:, g.t]) * ins                  # MW times p.u. reactance
                F = g.b * ang
                load = np.abs(F) / g.rating
                dead = np.bincount(labels[g.gbus], comm, K) == 0
                Mi, v0, on, Bgl, Qg0 = self.reactive(row, labels, dead)
                f = F / ac.base
                ql = 0.5 * f * f * self.x
                q = np.zeros((sel.size, g.nb))
                q = -(ql @ np.abs(g.A)) - Ql[sel] * (Pls / Pl0[sel])
                V = v0 + (q[:, self.pq] * on) @ Mi.T
                Qg = V @ Bgl.T + Qg0 - q[:, self.pv]
                Qg[:, dead[labels[self.pv]]] = 0.0
                ex = Qg - ac.Qmax[self.pv]
                Va = np.empty((sel.size, g.nb)); Va[:, self.pq] = V; Va[:, self.pv] = ac.Vset[self.pv]
                yb = self.yb
                qf = yb[:, 0] * Va[:, g.f] + yb[:, 1] * Va[:, g.t] + ql
                qt = yb[:, 2] * Va[:, g.f] + yb[:, 3] * Va[:, g.t] + ql
                lq = np.sqrt(f * f + np.maximum(np.abs(qf), np.abs(qt)) ** 2 * ins) * ac.base / g.rating
                z = (load.max(1), lq.max(1), np.abs(ang).max(1) / ac.base, (th.max(1) - th.min(1)) / ac.base, ql.sum(1), V.min(1), ex.max(1),
                     np.maximum(ex, 0.0).sum(1), ((lq > 0.95) & (self.active | (lq <= 1.0))).sum(1))
                for j in range(8):
                    if gen == 0:
                        X[sel, j] = z[j]
                    X[sel, 8 + j] = np.minimum(X[sel, 8 + j], z[j]) if j == 5 else np.maximum(X[sel, 8 + j], z[j])
                if gen == 0:
                    X[sel, 21] = z[8]
                X[sel, 22] = z[8]
                trip = load > 1.0 if self.active else lq > 1.0
                a = trip.any(1)
                out[sel] |= trip
                X[sel, 17] += a
                alive.append(sel[a])
            active = np.concatenate(alive)
        X[:, 18] = out.sum(1)
        return X


class Models:
    def __init__(self, days, sched):
        self.w = {d: A.Worker(d, {k[1:]: v for k, v in sched.items() if k[0] == d}) for d in days}
        self.sched = sched
        self.fast = {d: Fast(w) for d, w in self.w.items()}
        first = self.fast[days[0]]                                    # the three days share the network
        for f in self.fast.values():
            f.cache = first.cache
            f.g.topo_cache = first.g.topo_cache
        w = self.w[days[0]]
        self.mu = w.mu
        self.out = np.zeros((NF, 186), bool)
        for i, f in enumerate(family_list(186)):
            self.out[i, list(f)] = True


def _init(days, sched):
    global W
    W = Models(days, sched)


def schedule_task(a):
    d, h = a
    A.W = W.w[d]
    return (d, h, 0), A.schedule_task((h, 0))[2]


# ------------------------------------------------------------------ draws from the model's own distribution, scores, and routing
def rates(p, c, r_min):
    return np.minimum(1.0, np.maximum(r_min, c * np.sqrt(p)))


def pool_task(a):
    """Draws, features, scores, and routing of the runs of one block of families at all hours.

    jobs: day, hour, number of runs in the block, seed, threshold, model, c, r_min. The number of runs of a block is a multinomial count, so
    the runs are independent draws from the model's own distribution. Returns for each job the counts by score and the runs sent to the AC
    model with their probabilities; with model None, every run and its features."""
    k, jobs, Fast.active = a
    lo, hi = BLOCKS[k]
    mu = W.mu[lo:hi] / W.mu[lo:hi].sum()
    J, sec = [], np.zeros(len(jobs))
    for j, (d, h, n, ss, l, model, c, r_min) in enumerate(jobs):
        t0, rng = time.process_time(), np.random.default_rng(ss)
        cnt = rng.multinomial(n, mu)
        J.append((rng, cnt, np.concatenate([[0], np.cumsum(cnt)]), rng.standard_normal((n, W.w[d].g.udim - 3)).astype(np.float32), []))
        sec[j] += time.process_time() - t0
    for i in range(hi - lo):
        for j, (d, h, n, ss, l, model, c, r_min) in enumerate(jobs):
            rng, cnt, at, E, XX = J[j]
            t0 = time.process_time()
            for s in range(at[i], at[i + 1], N_MAX):
                XX.append(W.fast[d].run(h, W.sched[d, h, 0], W.out[lo + i], E[s:min(s + N_MAX, at[i + 1])].astype(float)).astype(np.float32))
            sec[j] += time.process_time() - t0
    res = []
    for j, (d, h, n, ss, l, model, c, r_min) in enumerate(jobs):
        rng, cnt, at, E, XX = J[j]
        t0 = time.process_time()
        X = np.concatenate(XX) if XX else np.zeros((0, len(FEATURES)), np.float32)
        fam = np.repeat(np.arange(lo, hi), cnt).astype(np.int32)
        if model is None:
            res.append(dict(d=d, h=h, n=n, fam=fam, E=E, X=X, sec=sec[j]))
            continue
        p = predict(model, X, l)
        r = rates(p, c, r_min)
        b = rng.random(n) < r
        x = dict(d=d, h=h, n=n, fam=fam[b], E=E[b], X=X[b], p=p[b], r=r[b])
        sec[j] += time.process_time() - t0
        res.append(dict(x, hist=np.histogram(np.log10(p), EDGES)[0], sum_p=p.sum(), sum_r=r.sum(), ones=int((r >= 1.0).sum()),
                        none=n if k == 0 else 0, loss=int((X[:, 16] > l).sum()), sec=sec[j]))
    return res


def pool_stage(pool, plan, seed, active=False):
    """Fast runs of every (day, hour) of plan: {(d, h): (N, l, model, c, r_min)}. Returns the merged results by (day, hour)."""
    keys = list(plan)
    mass = np.array([gd.mu_exact(186)[lo:hi].sum() for lo, hi in BLOCKS])
    jobs = [[] for _ in BLOCKS]
    for (d, h), sq in zip(keys, np.random.SeedSequence(seed).spawn(len(keys))):
        N, l, model, c, r_min = plan[d, h]
        sub = sq.spawn(len(BLOCKS) + 1)
        n = np.random.default_rng(sub[-1]).multinomial(N, mass / mass.sum())
        for k in range(len(BLOCKS)):
            jobs[k].append((d, h, int(n[k]), sub[k], l, model, c, r_min))
    # the first blocks hold most of the runs, so their hours are separate tasks
    tasks = [(k, [j], active) for k in range(7) for j in jobs[k]] + [(k, jobs[k][i::2], active) for k in range(7, len(BLOCKS)) for i in (0, 1)]
    out = {q: {} for q in keys}
    for R in pool.imap(pool_task, tasks, chunksize=1):
        for r in R:
            a = out[r.pop("d"), r.pop("h")]
            for k, v in r.items():
                if k in ("fam", "E", "X", "p", "r"):
                    a.setdefault(k, []).append(v)
                else:
                    a[k] = a.get(k, 0) + v
    for a in out.values():
        for k in ("fam", "E", "X", "p", "r"):
            if k in a:
                a[k] = np.concatenate(a[k])
    return out


def ac_task(a):
    """AC runs for the families fam and errors E. ENS of the uniform rule, the larger ENS of the two rules, and whether a rule acted. The second
    rule is omitted where the first one already loses more than stop."""
    d, h, i, fam, E, stop = a
    w, t0 = W.w[d], time.process_time()
    st = w.state(h, 0)
    U = np.concatenate([np.zeros((len(fam), 3)), E.astype(float)], 1)
    Pl, Ql, Ps = w.inputs(h, U)
    e, sec = np.zeros((2, len(fam))), np.zeros(len(fam))
    for j, f in enumerate(fam):
        t1, o = time.process_time(), np.flatnonzero(W.out[f])
        r = w.ac.run(st, Pl[j], Ql[j], Ps[j], o, factor=1.0)
        e[:, j] = r["ens"] if np.isfinite(r["ens"]) else np.inf
        if r["collapse"] and not e[0, j] > stop:
            x = w.ac.run(st, Pl[j], Ql[j], Ps[j], o, factor=1.0, local=True)["ens"]
            e[1, j] = max(e[0, j], x if np.isfinite(x) else np.inf)
        sec[j] = time.process_time() - t1
    return d, h, i, e, sec + (time.process_time() - t0 - sec.sum()) / max(len(fam), 1)     # the preparation of the inputs, in equal parts


def ac_stage(pool, runs, stop, size=50):
    """Adds the AC losses to the runs {(d, h): dict(fam, E, ...)}; stop by (day, hour)."""
    tasks = [(d, h, np.arange(i, min(i + size, len(a["fam"])))) for (d, h), a in runs.items() for i in range(0, len(a["fam"]), size)]
    for a in runs.values():
        a["ens"], a["sec_ac"] = np.zeros((2, len(a["fam"]))), np.zeros(len(a["fam"]))
    for d, h, i, e, s in pool.imap_unordered(ac_task, [(d, h, i, runs[d, h]["fam"][i], runs[d, h]["E"][i], stop[d, h]) for d, h, i in tasks]):
        runs[d, h]["ens"][:, i], runs[d, h]["sec_ac"][i] = e, s


# ------------------------------------------------------------------ classifier: boosted symmetric trees on binned features
def matrix(X, l, load_mw):
    """Features with the threshold as a share of the forecast net load."""
    return np.concatenate([X, np.full((len(X), 1), 0.0, np.float32) + (np.asarray(l, np.float32).reshape(-1, 1) / (X[:, 20:21] * load_mw))], 1)


def codes(Z, edges):
    return np.stack([np.searchsorted(e, Z[:, j], side="right") for j, e in enumerate(edges)]).astype(np.uint8)


def fit(Z, y, w, n_tree=N_TREE, ridge=RIDGE):
    """Logistic loss with weights w, Newton steps, ridge penalty on the leaf values."""
    edges = [np.unique(np.quantile(Z[:, j].astype(float), np.linspace(0, 1, N_BIN + 1)[1:-1])).astype(np.float32) for j in range(Z.shape[1])]
    C = codes(Z, edges).astype(np.int64)
    w = w / w.mean()
    f0 = np.log((w * y).sum() / (w * (1 - y)).sum())
    f, trees = np.full(len(y), f0), []
    for _ in range(n_tree):
        p = 1 / (1 + np.exp(-f))
        g, hs = w * (p - y), w * p * (1 - p)
        leaf, tree = np.zeros(len(y), np.int64), []
        for lev in range(DEPTH):
            best = (-np.inf,)
            for j in range(len(C)):
                b = leaf * N_BIN + C[j]
                G = np.bincount(b, g, (1 << lev) * N_BIN).reshape(-1, N_BIN).cumsum(1)
                H = np.bincount(b, hs, (1 << lev) * N_BIN).reshape(-1, N_BIN).cumsum(1)
                gain = (G ** 2 / (H + ridge) + (G[:, -1:] - G) ** 2 / (H[:, -1:] - H + ridge)).sum(0)[:len(edges[j])]
                if len(gain) and gain.max() > best[0]:
                    best = (gain.max(), j, int(gain.argmax()))
            tree.append(best[1:])
            leaf = leaf * 2 + (C[best[1]] > best[2])
        v = -RATE * np.bincount(leaf, g, 1 << DEPTH) / (np.bincount(leaf, hs, 1 << DEPTH) + ridge)
        f += v[leaf]
        trees.append((tree, v))
    return dict(edges=edges, f0=f0, trees=trees)


def predict(m, X, l):
    """Predicted probability of a failure of every row of X for the threshold l."""
    return np.concatenate([predict_part(m, X[i:i + 16384], l) for i in range(0, max(len(X), 1), 16384)])


def predict_part(m, X, l):
    C, memo = codes(matrix(X, l, LOAD_MW), m["edges"]), {}
    f = np.full(len(X), m["f0"])
    for tree, v in m["trees"]:
        leaf = np.zeros(len(X), np.uint8)
        for t in tree:
            if t not in memo:
                memo[t] = (C[t[0]] > t[1]).astype(np.uint8)
            leaf = leaf * 2 + memo[t]
        f += v[leaf]
    return np.clip(1 / (1 + np.exp(-f)), 1e-12, 1.0)


def save_model(m, path):
    n = max(len(e) for e in m["edges"])
    np.savez_compressed(path, f0=m["f0"], edges=np.array([np.pad(e, (0, n - len(e)), constant_values=np.inf) for e in m["edges"]], np.float32),
                        splits=np.array([t for t, _ in m["trees"]], np.int16), values=np.array([v for _, v in m["trees"]]))


def load_model(path):
    z = np.load(path)
    return dict(f0=float(z["f0"]), edges=[e[np.isfinite(e)] for e in z["edges"]],
                trees=[([(int(j), int(b)) for j, b in t], v) for t, v in zip(z["splits"], z["values"])])


# ------------------------------------------------------------------ training runs on days 1 and 2
def tail_rank(X):
    """Smallest tail share of a run over the features of the fast model that measure stress."""
    n, u = len(X), np.ones(len(X))
    for j in range(17):
        if FEATURES[j] != "vmin1":
            x = -X[:, j] if FEATURES[j] == "vmin" else X[:, j]
            o = np.sort(x)
            u = np.minimum(u, (n - np.searchsorted(o, x, side="left")) / n)
    return u


def solve_c(f, target, hi=1e3, steps=60):
    """c such that the increasing function f(c) equals target."""
    lo = 1e-6
    for _ in range(steps):
        c = np.sqrt(lo * hi)
        lo, hi = (c, hi) if f(c) < target else (lo, c)
    return c


def risk(runs, l):
    """Weighted estimate of Pr(ENS > l) from lists of routed runs of one hour."""
    return sum(((a["ens"][1] > l) / a["r"]).sum() for a in runs) / sum(a["n"] for a in runs)


def nearest(p):
    """Threshold whose risk is nearest to 1e-4; p by threshold of L_NEAR."""
    i = int(np.argmin(np.abs(np.log(np.maximum(p, 5e-7) / A.EPS))))
    return float(A.L_NEAR[i]), float(p[i])


def rows(sets, days):
    """Training rows: every AC run at every threshold of L_TRAIN, with its weight in the model's own distribution."""
    X, y, w = [], [], []
    for runs in sets:
        for (d, h), a in runs.items():
            for l in L_TRAIN if d in days else ():
                X.append(matrix(a["X"], l, LOAD_MW)); y.append(a["ens"][1] > l); w.append(1 / a["r"] / a["n"])
    return np.concatenate(X), np.concatenate(y).astype(float), np.concatenate(w)


def fit_task(a):
    return fit(*a)


def feature_task(a):
    d, h, fam, E = a
    Fast.active = False
    X = [W.fast[d].run(h, W.sched[d, h, 0], W.out[f], e[None].astype(float)) for f, e in zip(fam, E)]
    return np.concatenate(X).astype(np.float32)


def renew(pool, runs, size=250):
    """Features of the stored runs with the present fast model."""
    keys = [(k, i) for k in runs for i in range(0, len(runs[k]["fam"]), size)]
    out = {k: [] for k in runs}
    for (k, i), X in zip(keys, pool.imap(feature_task, [(*k, runs[k]["fam"][i:i + size], runs[k]["E"][i:i + size]) for k, i in keys])):
        out[k].append(X)
    for k in runs:
        runs[k]["X"] = np.concatenate(out[k])


def train(pool, build, say):
    """Stages round0, round1, and fit: AC runs of days 1 and 2 and the classifiers."""
    path = lambda k: os.path.join(build, k + ".pkl")
    stop = {(d, h): STOP_TRAIN for d in DESIGN_DAYS for h in range(24)}
    if not os.path.exists(path("raw0")):
        P = pool_stage(pool, {k: (N_ROUND0, 500.0, None, 0, 0) for k in stop}, SEEDS["round0"], active=True)
        rng, runs = np.random.default_rng(SEEDS["route0"]), {}
        for k, a in P.items():
            u = tail_rank(a["X"])
            c = solve_c(lambda c: np.minimum(1.0, c / u).sum(), M_ROUND0, 1.0, 40)
            r = np.maximum(np.minimum(1.0, c / u), R_ROUND0)
            b = rng.random(len(r)) < r
            runs[k] = dict(fam=a["fam"][b], E=a["E"][b], X=a["X"][b], r=r[b], n=N_ROUND0)
        ac_stage(pool, runs, stop)
        gd.store(path("raw0"), runs)
        say(f"round 0 stored, {sum(len(a['r']) for a in runs.values())} AC runs")
    R0 = gd.load(path("raw0"))
    if not os.path.exists(path("raw1")):
        m, plan = fit(*rows([R0], DESIGN_DAYS), N_TREE0, RIDGE0), {}
        for k, a in R0.items():
            l = nearest(np.array([risk([a], l) for l in A.L_NEAR]))[0]
            p, om = predict(m, a["X"], l), 1 / a["r"] / a["n"]
            plan[k] = (N_ROUND1, l, m, solve_c(lambda c: (om * rates(p, c, R_ROUND1)).sum(), M_ROUND1 / N_ROUND1), R_ROUND1)
        P = pool_stage(pool, plan, SEEDS["round1"], active=True)
        ac_stage(pool, P, stop)
        gd.store(path("raw1"), {k: dict(a, l=plan[k][1]) for k, a in P.items()})
        say(f"round 1 stored, {sum(len(a['r']) for a in P.values())} AC runs")
    for i in (0, 1):                                                  # the features of the final fast model for the stored AC runs
        if not os.path.exists(path(f"round{i}")):
            runs = gd.load(path(f"raw{i}"))
            renew(pool, runs)
            gd.store(path(f"round{i}"), runs)
    R0, R1 = gd.load(path("round0")), gd.load(path("round1"))
    if not os.path.exists(path("cross")):
        gd.store(path("cross"), dict(zip(DESIGN_DAYS, pool.map(fit_task, [(*rows([R0, R1], (d,)), N_TREE) for d in DESIGN_DAYS], chunksize=1))))
        say("classifiers of single days stored")
    if not os.path.exists(MODEL):
        save_model(fit(*rows([R0, R1], DESIGN_DAYS), N_TREE), MODEL)
        say("classifier stored")
    return R0, R1, gd.load(path("cross"))


def design_report(R0, R1, cross, say):
    """Expected gains on the design days, each with the classifier trained on the other day."""
    say(f"training: {sum(len(a['r']) for a in R0.values())} and {sum(len(a['r']) for a in R1.values())} AC runs, "
        f"{sum(a['sec_ac'].sum() for R in (R0, R1) for a in R.values()) / 3600:.2f} core-hours; fast runs {sum(a['n'] for a in R0.values())} and "
        f"{sum(a['n'] for a in R1.values())}")
    cs, rm = np.array([0.5, 1, 2, 3, 5, 10, 20, 50]), np.array([1e-4, 3e-4, 1e-3, 2e-3, 5e-3])
    for d in DESIGN_DAYS:
        tot, inp, direct, use, worst = np.zeros((cs.size, rm.size)), np.zeros((cs.size, rm.size)), 0.0, 0, []
        for h in range(24):
            a = R1[d, h]                                              # chosen with round 0, so its estimate is unbiased at a["l"]
            l, p, n = a["l"], risk([a], a["l"]), a["n"]
            if p < A.P_LOW:
                continue
            ph, y = predict(cross[3 - d], a["X"], l), a["ens"][1] > l
            for i, c in enumerate(cs):
                for j, q in enumerate(rm):
                    r = rates(ph, c, q)
                    need = 100 * ((y / a["r"] / r).sum() / n - p * p) / p ** 2
                    tot[i, j] += need * (r / a["r"]).sum() / n; inp[i, j] += need
            f = np.argsort(ph[y])[:3]
            worst += [(float(ph[y][i]), float(1 / a["r"][y][i]), h) for i in f]
            direct += 100 * (1 - p) / p; use += 1
        say(f"day {d} with the classifier of day {3 - d}: {use} hours, direct {direct:.3e} AC runs; ratio by c (rows {cs.tolist()}) and r_min "
            f"(columns {rm.tolist()}); then the mean number of inputs in millions")
        say(np.array2string((direct / tot).round(1)) + "\n" + np.array2string((inp / use / 1e6).round(2)))
        say("  failures with the lowest predicted probability (probability, weight, hour): " + ", ".join(f"({p:.1e}, {w:.0f}, {h})" for p, w, h in sorted(worst)[:8]))


# ------------------------------------------------------------------ test day
def direct_task(a):
    """Processor time of direct runs of one hour, with the rule of ac_task for the second collapse rule."""
    d, h, n, ss, l = a
    w, t0, rng = W.w[d], time.process_time(), np.random.default_rng(ss)
    U = rng.standard_normal((n, w.g.udim))
    fam = rng.choice(NF, size=n, p=W.mu / W.mu.sum())
    e = ac_task((d, h, None, fam, U[:, 3:], l))[3]
    return h, n, time.process_time() - t0, int((e.max(0) > l).sum())


def thresholds(before):
    """Threshold of every hour as in verified_actions.py; hours whose risk there is below P_LOW are left out."""
    use, left = {}, []
    for h, B in before.items():
        p = np.array([A.count(B, l) / B["n"] for l in A.L_NEAR])
        l = float(A.L_NEAR[np.argmin(np.abs(np.log(np.maximum(p, 0.5 / B["n"]) / A.EPS)))])
        if A.count(B, l) / B["n"] < A.P_LOW:
            left.append((h, l, A.count(B, l)))
        else:
            use[h] = l
    return use, left


def routed(pool, build, d, use, m, n, seeds, say):
    """Stages pool, ac, and time: fast runs with routing, AC runs, and the processor time of direct runs."""
    path = lambda k: os.path.join(build, k + ".pkl")
    t0 = time.time()
    if not os.path.exists(path("pool")):
        P = {h: a for (_, h), a in pool_stage(pool, {(d, h): (n, l, m, C_RATE, R_MIN) for h, l in use.items()}, seeds["pool"]).items()}
        gd.store(path("pool"), P)
        say(f"fast runs finished, {sum(len(a['r']) for a in P.values())} runs sent to the AC model, {time.time() - t0:.0f} s")
    if not os.path.exists(path("ac")):
        P = gd.load(path("pool"))
        runs = {(d, h): a for h, a in P.items()}
        ac_stage(pool, runs, {(d, h): l for h, l in use.items()})
        gd.store(path("ac"), P)
        say(f"AC runs stored, {time.time() - t0:.0f} s")
    if not os.path.exists(path("time")):
        tasks = [(d, h, 250, s, l) for (h, l), q in zip(use.items(), np.random.SeedSequence(seeds["time"]).spawn(len(use))) for s in q.spawn(N_TIME // 250)]
        T = {h: np.zeros(3) for h in use}
        for h, k, s, f in pool.imap_unordered(direct_task, tasks):
            T[h] += k, s, f
        gd.store(path("time"), T)
    return gd.load(path("ac")), gd.load(path("time"))


def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def report(P, T, before, use, left, R0, R1, seed, table, say):
    H, rng = list(use), np.random.default_rng(seed)
    say("=" * 100)
    say(f"hours left out, risk at their threshold below {A.P_LOW:g} (hour, threshold, failures of the direct runs): {left or 'none'}")
    train_runs = sum(len(a["r"]) for R in (R0, R1) for a in R.values())
    train_sec = sum(a["sec_ac"].sum() + a.get("sec", 0.0) for R in (R0, R1) for a in R.values())
    names = ("direct", "all", "margin", "cut", "dc", "class", "need", "need_direct", "need_out", "sec", "sec_direct", "inputs", "need_more")
    V = {k: np.zeros((len(H), 1 + N_BOOT)) for k in names}            # first column: estimate; others: bootstrap
    miss, low, top, dc_ci = np.zeros((len(H), 6)), [], [], {}
    for j, h in enumerate(H):
        a, B, l = P[h], before[h], use[h]
        n, k, nd = a["n"], A.count(B, l), B["n"]
        fam = B["fam"][np.maximum(B["u"], B["l"]) > l]
        k0 = int((fam == 0).sum())                                    # failures without an initiating outage
        pd = np.concatenate([[k], np.maximum(rng.poisson(k, N_BOOT), 0.5)]) / nd
        M = len(a["r"])
        y = a["ens"].max(0) > l
        g = np.concatenate([a["hist"][::-1].cumsum()[::-1], [0]])     # fast runs at or above every edge of EDGES
        t = EDGES[int(np.argmin(np.abs(g - a["sum_r"])))]             # cut that sends as many runs as the routing rule
        Y = y / a["r"]
        sel = (np.ones(M, bool), a["r"] >= 1.0, np.log10(a["p"]) >= t)
        f = np.flatnonzero(y)
        w = np.concatenate([np.ones((1, f.size)), rng.poisson(1.0, (N_BOOT, f.size))])
        s = [(w * (Y * z)[f]).sum(1) / n for z in sel]
        m2 = (w * Y[f] ** 2).sum(1) / n
        V["direct"][j], V["all"][j], V["margin"][j], V["cut"][j] = pd, *s
        V["dc"][j] = np.concatenate([[a["loss"]], rng.poisson(a["loss"], N_BOOT)]) / n
        V["class"][j] = a["sum_p"] / n
        p = np.maximum(s[0], 1e-9)
        N = V["inputs"][j] = 100 * np.maximum(m2 - p * p, 0) / p ** 2
        V["need"][j] = N * np.concatenate([[M], rng.poisson(M, N_BOOT)]) / n + 1
        p1, m1 = p + 1 / (R_MIN * n), m2 + 1 / (R_MIN ** 2 * n)           # as if one more failure with r = R_MIN had been met
        V["need_more"][j] = 100 * (m1 - p1 * p1) / p1 ** 2 * M / n + 1
        low.append(int((a["r"][y] <= R_MIN).sum())); top.append(Y.max() ** 2 / (Y ** 2).sum() if y.any() else 0.0)
        dc_ci[h] = np.array(A.interval(a["loss"], n)) / (k / nd)          # Clopper-Pearson interval, divided by the direct estimate
        V["need_direct"][j] = 100 * (1 - pd) / pd
        po = 2 * pd                                                   # risk given an initiating outage, with all failures assigned to it
        V["need_out"][j] = 100 * (1 - po) / po
        V["sec"][j] = N * (a["sec"] + a["sec_ac"].sum()) / n
        V["sec_direct"][j] = V["need_direct"][j] * T[h][1] / T[h][0]
        miss[j] = y.sum(), (y & ~sel[1]).sum(), (y & ~sel[2]).sum(), M, sel[1].sum(), g[int(np.argmin(np.abs(g - a["sum_r"])))]
        q = lambda x: f"{x[0]:.3f} [{ci(x[1:])[0]:.3f}, {ci(x[1:])[1]:.3f}]"
        lo, hi = A.interval(k, nd)
        say(f"  {h:2d} h  {l:.0f} MWh; direct {k} of {nd}, {k / nd:.2e} [{lo:.2e}, {hi:.2e}]; routed {p[0]:.2e} ({int(y.sum())} failures in {M} AC runs, {int(sel[1].sum())} "
            f"with r = 1; largest share of one run {(Y.max() / Y.sum() if y.any() else 0):.3f}, in the second moment {top[-1]:.3f}; failures with r = R_MIN {low[-1]}, outside r = 1 "
            f"{int(miss[j, 1])}, below the score cut {int(miss[j, 2])}); relative to direct: routed {q(s[0] / pd)}, margin alone {q(s[1] / pd)}, "
            f"score cut 10^{t:.2f} {q(s[2] / pd)}, loss of the fast model {V['dc'][j, 0] / pd[0]:.3f} [{dc_ci[h][0]:.3f}, {dc_ci[h][1]:.3f}] ({a['loss']} runs), classifier mean {V['class'][j, 0] / pd[0]:.3f}; AC runs for 10%: direct "
            f"{V['need_direct'][j, 0]:.2e}, routed {V['need'][j, 0]:.2e}, ratio {q(V['need_direct'][j] / V['need'][j])}, inputs {N[0]:.2e}; failures without an outage {k0}; "
            f"ms: fast run {1e3 * a['sec'] / n:.4f}, routed AC run {1e3 * a['sec_ac'].mean():.1f}, direct AC run {1e3 * T[h][1] / T[h][0]:.2f}")
    S = {k: v.sum(0) for k, v in V.items()}
    losses, n_all = sum(P[h]["loss"] for h in H), sum(P[h]["n"] for h in H)
    dc_ci[24] = np.array(A.interval(losses, n_all)) * len(H) / S["direct"][0]
    q = lambda x, f="{:.3f}": f"{f.format(x[0])} [{f.format(ci(x[1:])[0])}, {f.format(ci(x[1:])[1])}]"
    say("-" * 100)
    say(f"hours in the comparison {len(H)}; inputs at each hour {P[H[0]]['n']}; fast runs {sum(P[h]['n'] for h in H)}, AC runs made {int(miss[:, 3].sum())} "
        f"({100 * miss[:, 3].sum() / sum(P[h]['n'] for h in H):.3f}%), failures among them {int(miss[:, 0].sum())}")
    say(f"(a) AC runs for a 10% coefficient of variation at each hour: direct {q(S['need_direct'], '{:.3e}')}; routed {q(S['need'], '{:.3e}')}; ratio "
        f"{q(S['need_direct'] / S['need'], '{:.1f}')}; with the {train_runs} training runs counted once {q(S['need_direct'] / (S['need'] + train_runs), '{:.1f}')}; no AC screens "
        f"were used; by hour {min(V['need_direct'][:, 0] / V['need'][:, 0]):.1f} to {max(V['need_direct'][:, 0] / V['need'][:, 0]):.1f}; inputs for 10% by hour "
        f"{V['inputs'][:, 0].min():.2e} to {V['inputs'][:, 0].max():.2e}")
    say(f"    The routed number is an estimate from the failures that were met. Largest share of one run in the second moment of an hour {max(top):.3f} (at {H[int(np.argmax(top))]} h); met "
        f"failures with r = {R_MIN:g} {sum(low)} of {int(miss[:, 0].sum())}. With one more failure with r = {R_MIN:g} at a single hour, the routed sum would grow by a factor of "
        f"{1 + (V['need_more'][:, 0] - V['need'][:, 0]).min() / S['need'][0]:.2f} to {1 + (V['need_more'][:, 0] - V['need'][:, 0]).max() / S['need'][0]:.2f}, and with one more at every "
        f"hour by a factor of {S['need_more'][0] / S['need'][0]:.1f}, to a ratio of {S['need_direct'][0] / S['need_more'][0]:.1f}")
    z = (V["all"][:, 0] - V["direct"][:, 0]) / np.sqrt(V["all"][:, 1:].var(1) + V["direct"][:, 1:].var(1))
    say(f"(b) sum over the hours, relative to direct: routed {q(S['all'] / S['direct'])}; chi-square {np.sum(z ** 2):.1f} with {len(H)} degrees of freedom, p = "
        f"{stats.chi2.sf(np.sum(z ** 2), len(H)):.3f}; largest deviation {z[np.argmax(np.abs(z))]:+.2f} standard errors at {H[int(np.argmax(np.abs(z)))]} h")
    for name, k, c in (("region with r = 1", "margin", 1), ("score cut with the same number of AC runs", "cut", 2)):
        sh = 1 - S[k] / S["all"]
        by = 1 - V[k][:, 0] / V["all"][:, 0]
        say(f"(c) {name}: misses {100 * sh[0]:.2f}% [{100 * ci(sh[1:])[0]:.2f}, {100 * ci(sh[1:])[1]:.2f}] of the risk ({int(miss[:, c].sum())} of {int(miss[:, 0].sum())} failures of the routed "
            f"runs lie outside it); by hour {100 * by.min():.2f}% to {100 * by.max():.2f}%; estimate relative to direct {q(S[k] / S['direct'])}; AC runs at these N "
            f"{int(miss[:, 4 if c == 1 else 5].sum())}; hours without a met failure outside it {int((miss[:, c] == 0).sum())}, which is no proof that nothing is missed there")
    say(f"    fast model alone, relative to direct: loss of the fast model above the threshold {S['dc'][0] / S['direct'][0]:.4f} [{dc_ci[24][0]:.4f}, {dc_ci[24][1]:.4f}] ({losses} of {n_all} "
        f"runs; this is the DC cascade with trips on estimated apparent power, and the loss with trips on active power alone was not computed); mean prediction of the classifier {q(S['class'] / S['direct'])}, by hour "
        f"{min(V['class'][:, 0] / V['direct'][:, 0]):.3f} to {max(V['class'][:, 0] / V['direct'][:, 0]):.3f}")
    ac = sum(V["inputs"][j, 0] * P[h]["sec_ac"].sum() / P[h]["n"] for j, h in enumerate(H))
    say(f"(d) core-hours for 10% at each hour: direct {S['sec_direct'][0] / 3600:.2f}; routed {S['sec'][0] / 3600:.2f}, of which {ac / 3600:.2f} for AC runs; ratio "
        f"{q(S['sec_direct'] / S['sec'], '{:.2f}')}; with the {train_sec / 3600:.2f} core-hours of the training runs {q(S['sec_direct'] / (S['sec'] + train_sec), '{:.2f}')}; measured while "
        f"other programs were running; the second collapse rule is omitted in both methods where the first one gives a failure; the training time omits the fast runs of round 0 and the "
        f"fit of the classifier")
    none = sum(int((P[h]["fam"] == 0).sum()) for h in H)
    say(f"(e) against direct sampling that omits the runs without an initiating outage: ratio {q(S['need_out'] / S['need'], '{:.1f}')}, with the training runs "
        f"{q(S['need_out'] / (S['need'] + train_runs), '{:.1f}')}; failures of the direct runs without an outage "
        f"{sum(int((before[h]['fam'][np.maximum(before[h]['u'], before[h]['l']) > use[h]] == 0).sum()) for h in H)}; the routed runs still include inputs without an outage, {none} of the "
        f"{int(miss[:, 3].sum())} AC runs made, with {sum(int((P[h]['ens'].max(0)[P[h]['fam'] == 0] > use[h]).sum()) for h in H)} failures")
    if table:
        out = []
        for j, h in list(enumerate(H)) + [(None, 24)]:                # the last row (h = 24) is the sum over the hours
            X = {k: (S[k] if j is None else V[k][j]) for k in names}
            row = [h, 0 if j is None else use[h], X["direct"][0], *(ci(X["direct"][1:]) if j is None else A.interval(A.count(before[h], use[h]), before[h]["n"]))]
            for k in ("dc", "class", "margin", "cut", "all"):
                z = X[k] / X["direct"]
                row += [z[0], *(dc_ci[h] if k == "dc" else ci(z[1:]))]
            out.append(row + [X["need_direct"][0], X["need"][0], (X["need_direct"] / X["need"])[0], *ci((X["need_direct"] / X["need"])[1:]),
                              miss[:, 3].sum() if j is None else miss[j, 3]])
        col = [f"{k}{e}" for k in ("fastloss", "classifier", "margin", "cut", "routed") for e in ("", "_lo", "_hi")]
        gd.write_table(folders.table("ac_model_studies", "day_ac_routing.dat"), ["h", "threshold", "risk", "risk_lo", "risk_hi"] + col
                       + ["runs_direct", "runs_routed", "ratio", "ratio_lo", "ratio_hi", "ac_runs_made"], out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=9)
    ap.add_argument("--stage", default="design", choices=["design", "practice", "test"])
    args = ap.parse_args()
    t0, ctx, say = time.time(), get_context("spawn"), lambda t: print(t, flush=True)
    build = os.path.join(HERE, "build", "day_ac_routing")
    os.makedirs(build, exist_ok=True)
    say("=" * 100)
    say(f"Random routing from the fast model to the AC model, stage {args.stage}")
    path = os.path.join(build, "schedules.pkl")
    if not os.path.exists(path):
        with ctx.Pool(args.procs, _init, (DESIGN_DAYS, {})) as pool:
            gd.store(path, dict(pool.imap_unordered(schedule_task, [(d, h) for d in DESIGN_DAYS for h in range(24)])))
    sched = gd.load(path)
    if args.stage == "design":
        with ctx.Pool(args.procs, _init, (DESIGN_DAYS, sched)) as pool:
            design_report(*train(pool, build, say), say)
    else:
        R0, R1 = (gd.load(os.path.join(build, k + ".pkl")) for k in ("round0", "round1"))
        if args.stage == "practice":                                  # day 2 with the classifier of day 1, small sizes, other seeds
            d, n, seeds = 2, N_PRACTICE, {k: v + 1000 for k, v in SEEDS.items()}
            m = gd.load(os.path.join(build, "cross.pkl"))[1]
            before = None
        else:
            d, n, seeds, m = A.DAY, N_INPUT, SEEDS, load_model(MODEL)
            base = gd.load(os.path.join(HERE, "build", "day_ac", "base.pkl"))
            before = {h: base[h, 0] for h in range(24)}
            s3 = gd.load(os.path.join(HERE, "build", "day_ac", "schedules.pkl"))
            sched = {(d, h, 0): s3[h, 0] for h in range(24)}
        sub = os.path.join(build, args.stage)
        os.makedirs(sub, exist_ok=True)
        if before is None:
            with ctx.Pool(args.procs, A._init, (d, {(h, 0): sched[d, h, 0] for h in range(24)})) as pool:
                if not os.path.exists(os.path.join(sub, "base.pkl")):
                    gd.store(os.path.join(sub, "base.pkl"), A.direct(pool, [(h, 0) for h in PRACTICE_HOURS], N_PRACTICE_DIRECT, seeds["time"] + 1))
            base = gd.load(os.path.join(sub, "base.pkl"))
            before = {h: base[h, 0] for h in PRACTICE_HOURS}
        use, left = thresholds(before)
        with ctx.Pool(args.procs, _init, ((d,), sched)) as pool:
            P, T = routed(pool, sub, d, use, m, n, seeds, say)
        report(P, T, before, use, left, R0, R1, seeds["boot"], args.stage == "test", say)
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
