#!/usr/bin/env python3
"""Random accurate runs whose probabilities and number follow from the AC runs of the same day, tested on two new days (IEEE 118-bus system, AC
model, schedule without action).

Run:   python3 -I ac_model_studies/risk_estimation/random_accurate_runs_adaptive.py --stage STAGE [--procs 22] [--day D] [--chains C]
  --stage practice   complete chains on days 3 and 4, on which the settings were chosen, as a test of the code
  --stage test       days 7 and 8, always with 4 chains
  --day D            computes, stores, and analyzes the runs of day D alone. The same command without it then reads the stored runs and gives the
                     results of both days.
  --chains C         number of chains of the stage practice, 4 if not given
It needs dl/case118.m, the classifier trained_score_small_set.npz with its training runs in build/day_ac_routing_small/
(random_accurate_runs_small_set.py) and, for the stage practice, the stored runs of verified_actions.py, random_accurate_runs.py,
random_accurate_runs_day4.py, and warm_start_ac.py. Stage results are stored in build/day_ac_adaptive/. The direct runs and the chains are stored
after every hour of the day, and an interrupted stage goes on after the last stored hour with the same random numbers. The stage test writes
tables/ac_model_studies/day78_ac_adaptive.dat. numpy and scipy only.

Question. The risk of an hour is Pr(ENS > l), the probability that the energy not served (ENS) exceeds a threshold l. Random accurate runs estimate
it with two models. A fast model and a classifier give every input (initiating outage and forecast errors) a score, the AC model runs on the input
with a known probability that depends on the score, and a failure that it finds counts with the inverse of this probability. With a score trained on
20,935 AC runs, they gave an unbiased estimate with an estimated 51.6 and 59.5 times fewer AC runs than direct sampling on days 5 and 6, training
runs included (docs/RESULTS.md). These numbers count the AC runs that a 10% coefficient of variation needs, as if the number of inputs were known
in advance. Gains above 100 needed a level of the score below which no AC run is made, and the estimate then misses a small share of the failures.
Here, the estimator learns from all AC runs that it has made on the same day and sets its own number of inputs, and every AC run that it makes is
counted. Does it need more than a hundred times fewer AC runs than direct sampling at the same accuracy, without a bias, on days for which no such
estimate has been computed?

Estimator. The AC model, the schedule, and the two collapse rules are those of verified_actions.py, and the fast model is that of
random_accurate_runs.py, a DC cascade with a linear estimate of the voltages and the reactive power. Inputs are drawn from the model's own
distribution. Each input has a family F, that is, no initiating outage, one branch, or a pair of branches. The fast model and a classifier give
every input with an outage a score p, the predicted probability of a failure. A failure is a loss above the threshold l of its hour, for the
larger loss of the two collapse rules. One pass over the hours of a day in their order is called a chain. A chain uses its own AC runs in three
ways.
  Classifier. At the first hour, it is the one of random_accurate_runs_small_set.py, trained on two rounds of AC runs at all hours of days 1 and 2.
  At every later hour, it is fitted again by the same method with these 20,935 training runs and the AC runs that the chain made for inputs with an
  outage at the earlier hours of the day. Among the inputs with an outage, each of these hours has 20 times the weight that an hour of a training
  day has in one round. To shorten the fits, only a random fifth of the runs with a probability below 0.01 and a loss of at most 500 MWh is used,
  with five times the weight. The score p is 0.25 times the prediction of the first classifier plus 0.75 times that of the fitted one.
  Factors. The inputs of an hour are divided into 16 parts. The factor f_F compares the failures met so far with the score. With O_F the failures
  that the AC runs of family F have met, and E_F the sum of their scores, that is, the number of failures that the score had predicted for them,
    f_F = min(F_MAX, (O_F + a g_F) / (E_F + a)),
  where g_F = sqrt(g_i g_j) for a pair of branches i and j, g_F = g_i for one branch i, and g_i = (O_i + b) / (E_i + b) with the same two sums
  over all AC runs whose family contains branch i. Without AC runs, all factors are 1. The sums are updated after every part. At the start of
  every hour that is not left out, they are multiplied by DECAY.
  Number of inputs. Part k has the preset weight w_k (PART) in the estimate of its hour, and the 16 weights sum to 1. The part has w_k M inputs,
  half of them with an outage, as in the model. M is computed before every part as
    M = 100 (n + 300,000) (S_2 + 90) / (S_1 + 30)^2,
  limited to the range from 200,000 to 20,000,000, with n the number of inputs in the earlier parts of the hour, and S_1 and S_2 the sums of 1/r and
  1/r^2 over the failures met there. This is the number of inputs that a 10% coefficient of variation needs according to these failures and 10
  further ones with 1/r = 3, which stand for a first guess of 3,000,000 inputs at a risk of 1e-4.
The AC model runs with the probability
  r = min(1, max(R_MIN, C_RATE sqrt(min(1, p f_F))))   for an input with an outage, and r = R_NONE for an input without one.
The estimate of an hour is the sum over its parts of w_k times the mean of (B/r) Y over the inputs of the part, with B ~ Bernoulli(r) and Y the
failure indicator of the AC model. B has the mean r, and r is never zero. The classifier, the factors, and the number of inputs of a part depend
only on earlier parts and hours. Given these, the mean of every part has the expected value q = Pr(Y = 1), and so has the weighted sum, since its
weights are preset and sum to 1. The estimate therefore has no bias, whatever the classifier, the factors, and the numbers of inputs are. The mean
over all inputs of an hour could have one, since their number depends on the failures met. Estimates of different hours are uncorrelated. The mean
squared error of an hour is the expected value of V = sum_k w_k^2 (E[Y/r_k] - q^2) / N_k, with N_k the inputs of part k and r_k the probabilities
in it.
The fast model runs on lots of 1,000,000 inputs with an outage, and the inputs of the last lot that no part needs are left out. To save memory, an
input of a lot is first kept with the probability min(1, max(R_MIN, C_RATE sqrt(F_MAX p))), which is at least r, and a kept input then goes to the
AC model with probability r divided by this one.

Settings. a = 0.5, b = 0.25, DECAY = 0.6, C_RATE = 2.5, R_MIN = 5e-4, R_NONE = 2.5e-4, and F_MAX = 30 (all in SET, while R.C_RATE and R.R_MIN in
the code are the values of estimator A, item 4), and the values of the fits (FIT) and of the number of inputs (PART, CV, N_FIRST, NU, EPS, N_LOW,
N_HIGH). They were chosen on days 3 to 6 only, whose direct runs, AC runs, and results had all been read before. Chains were simulated with the
failures of the stored direct runs (about 100 at each hour) and the stored AC runs of the earlier estimators, thinned to those that the new rule
would make. These calculations are not part of this repository, and they served only to choose the settings. The numbers below are the expected main
results of item 3 on days 3, 4, 5, and 6, training runs included. Since the settings were chosen on these days, they can be higher than on new days.
  - With the settings of this script, they are 146, 151, 151, and 154, and by the stricter count of item 4 they are 120, 120, 126, and 130.
  - Without the later fits, they are 116, 129, 128, and 140, and without the factors 106, 109, 112, and 107. With the factors of the families
    alone, they are 134 to 146, and with those of the branches alone 131 to 139.
  - With the fitted classifiers alone, they are 153, 152, 148, and 148. A fitted classifier can give a score near zero to inputs that fail. With
    short fits (150 trees with the step 0.2 in place of 0.1, and the weight 5), 44 of the 154 direct failures at 23 h of day 5 had the smallest
    probability, and the stricter count of this day was 24. With the share 0.25 of the first classifier, no failure had it, and this count was 109.
    The share was therefore kept.
  - With 300 trees and the weight 5, they are 111 to 130, and with 800 trees and the weight 5, they are 130 to 152.
  - C_RATE = 2 and 3, F_MAX = 10 and 100, DECAY = 0.3 and 0.8, and other values of a and b changed them by at most 10.
  - With 5,000,000 inputs at every hour, they are 186 to 209, but only 63 to 87 by the stricter count, since the easy hours then get more inputs than
    a 10% coefficient of variation needs and the difficult ones fewer. First guesses of 2,000,000 and 4,000,000 inputs give 136 to 142 and 150 to
    164, and 119 to 129 and 110 to 127 by the stricter count.
  - R_MIN and R_NONE are larger than the best values for these numbers. None of the 10,780 direct failures of the four days started without an outage,
    and none had the smallest probability. A kind of failure that has not been seen can still exist, and it would raise the error through its
    large weight (item 6).

New days. Day 7 has the spring/fall weekend load profile of the IEEE Reliability Test System (RTS-96, Table 4, from the public Power Systems Test
Case Archive) times 0.935 and the solar output of day 1. Day 8 has the summer weekday profile of day 3 times 0.94 and 60% of the solar output of
day 1 in place of 140%, so its net load from 8 h to 16 h is higher than on day 3. From 1 h to 5 h, its net load is below that of every hour of the
training days 1 and 2. No hour has both the load and the solar output of an hour of an earlier day. Both differ by less than 20 MW from those of
such an hour at 9 hours of day 7 and 7 hours of day 8, and by less than 1 MW at 10 h of day 7 (9 h of day 6).
The spring/fall weekend profile also occurs in stress_variables_by_season.py, whose days voltage_margin.py uses too, with other peaks, solar
output, forecast errors, and units, for another question. Network, outage probabilities, and forecast errors are those of days 1 to 6. The
schedule is the one without action of verified_actions.py, computed by the same functions.

Stage test, for each new day
1. 2,000,000 direct runs at each hour. The threshold l of an hour is the one among 500, 750, ..., 4,000 MWh whose risk in these runs is nearest to
   1e-4 on a logarithmic scale, and hours with a risk below 5e-5 there are left out and listed, as in the earlier studies. The choice of l uses
   the direct runs, and the estimator uses nothing else from them.
2. 4 independent chains.
3. Main result, at the same accuracy. For every hour, with the risk q of the direct runs, V is calculated for each chain and averaged over the
   chains. E[Y/r_k] is q times the mean of 1/r_k over the failures of the direct runs (direct failures), whose inputs are drawn again and scored with
   the classifier that the chain had at this hour. Direct sampling needs q (1 - q) / V runs for the same error. The sum of these runs over the hours
   is divided by the AC runs that a chain made, with one run for the base case of every hour, without and with the 20,935 training runs, which are
   counted once for each day. The 95% interval of a ratio x is from x^2/b to x^2/a, with a and b the 1% and 99% points of 4,000 resamples, which have
   Poisson counts of the direct failures and chains drawn with replacement. Simulated tests on days 3 to 6 led to this rule. There, the interval of
   the main result contained the true ratio in 95% of 1,200 tests, that of the stricter count of item 4 in 96%, and that of the first score alone
   over the chains in 97% of 400. The 2.5% and 97.5% points themselves contained the true main result in only 67%, since the main result and its
   resamples lie too high on average, the main result by about 2%.
4. For a 10% coefficient of variation at every hour, direct sampling needs 100 (1/q - 1) runs. V is inversely proportional to the number of inputs,
   so a chain needs V / (0.1 q)^2 times the AC runs that it made at the hour, with the V of this chain. A chain cannot know this factor in advance,
   so there are two counts. The stricter count uses the factor only where it is above 1 and gives no credit for a higher accuracy. The count of the
   earlier studies uses it at every hour, as if the number of inputs had been known in advance. By this second count and with the same failures, the
   chains are compared with two rules that learn nothing during the day. The first score alone uses the first classifier, no factors, and the formula
   for r above. Estimator A of the earlier studies uses r = min(1, max(0.002, 3 sqrt(p))) for every input. The share of the inputs that these rules
   send to the AC model comes from the scores of 2,000,000 further inputs at each hour, without AC runs.
5. Test for a bias. The estimates of the chains are compared with the direct ones, for the sum over the hours and by hour (chi-square). Test of the
   error. The variance between the chains is divided by V, and the coefficient of variation that a chain finds from its own failures is divided by
   the one from V. A few failures with large weights dominate the variance between the chains. In 320 simulated tests without any error, the
   p-value of this comparison was below 1% in 6%, so it is only a rough guide. That of the test for a bias was below 5% in 5% and below 1% in 2%.
6. Failures that were not seen. The direct failures with the smallest probability are counted. The main result and the stricter count are calculated
   again for the case that a kind of failure that is not among the k direct failures of the day holds the share 1 - 0.05^(1/k) of the risk, the upper
   95% limit, and has the smallest probability, for inputs with and without an outage.
7. Other counts. The main result and the stricter count are given with every cascade counted as a run, since a run that ends in a voltage collapse
   can need a second cascade with the second rule. The 20,935 training runs had 3,718 second cascades, which are counted too. The main result is also
   given against direct sampling that omits the inputs without an outage, which are half of all inputs, and against direct sampling with equally many
   runs at every hour that gives the sum of the risks over the day with the accuracy of the chains. The processor time of the AC runs, the fast runs,
   and the fits is compared with that of direct sampling, from 4,000 timed direct runs at each hour.
The results of items 3, 4, and 7 are also given for both days together, with the training runs counted once. The rules below do not use them.

Rules for the outcome, set in advance
  Above a hundredfold at the same accuracy. "Yes" if, on both days, the lower end of the 95% interval of the main result with the training runs is
  above 100. "In part" if this holds on one day, or if the result itself is above 100 on both days. "No" otherwise.
  Above a hundredfold for a 10% coefficient of variation at every hour. The same rule applies to the stricter count of item 4 with the training runs.
  Fewer AC runs than with the first score alone. "Yes" if, on both days, the lower end of the 95% interval of the AC runs with the first score alone
  over those of the chains, both by the count of the earlier studies (item 4) and without the training runs, is above 1. "In part" if this holds on
  one day. "No" otherwise.
  Bias. The sum of the estimates over a day differs from direct sampling if the test of item 5 finds this at the 1% level. The estimator has no bias by
  its construction, so this test examines the code and the calculation. It would find a bias of about 6% on one day with a probability of 80%.
The results are stated whatever they are. Nothing is changed after the first run on day 7, and no run is repeated with other seeds. If an error in the
code has to be corrected after it, the correction is stated with the results before and after it.

What was known before. All results for days 1 to 6 were known. No schedule, run, or score of day 7 or 8 had been computed before this script was
stored. A review of the script, simulated tests of its intervals, and a second calculation with separate code, all on days 3 to 6, came first. The
complete practice on days 3 and 4 was interrupted after 15 and 16 hours of the day and was not finished.

Limits. The AC runs and direct runs of days 3 to 6, with which the settings were chosen, are not counted. The errors V, and with them the ratios,
are estimates from the failures of the direct runs, about 200 at each hour, and the ratio at a single hour is uncertain. A kind of failure that
neither the direct runs nor the chains met would not show in the ratio or in the test for a bias (item 6). The ratios refer to plain direct
sampling with the same AC model, and the fast model runs once for every input with an outage. The processor times were measured with many
processes at work and are rough. The outage probabilities of the model are far above real ones, half of the runs start without an outage, one test
system is used, and both models are prototypes that have not been compared with real cascades.
Seeds: 20261601 (direct runs), 20261602 (chains), 20261603 (inputs for the comparison of item 4), 20261604 (processor time), 20261605
(resamples), each with the day and, where needed, the chain, the hour, and the lot. The stage practice adds 5,000 to all of them.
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
import random_accurate_runs_gains as Q
import random_accurate_runs_small_set as S                             # also sets the load profiles of days 4 to 6
import warm_start_ac as WS
from stratified_sampling_one_hour import family_list

# ------------------------------------------------------------------ preset values (stated in the docstring)
SPRING_FALL_WEEKEND = np.array([75, 73, 69, 66, 65, 65, 68, 74, 83, 89, 92, 94, 91, 90, 90, 86, 85, 88, 92, 100, 97, 95, 90, 85]) / 100.0
gd.PROFILE[7] = 0.935 * SPRING_FALL_WEEKEND, 1.0                       # load profile, solar output relative to day 1 (also set in every worker)
gd.PROFILE[8] = 0.94 * gd.RTS_SUMMER_WEEKDAY, 0.6
TEST, PRACTICE = (7, 8), (3, 4)
SET = dict(a=0.5, b=0.25, decay=0.6, c=2.5, r_min=5e-4, r_none=2.5e-4, f_max=30.0)           # factors and probabilities
FIT = dict(weight=20.0, share=0.25, low=0.01, keep=0.2, trees=R.N_TREE)         # classifier of an hour
PART = np.array([1, 1, 2, 2, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6]) / 64.0      # weights of the parts of an hour
N_TRAIN_TWO = 3718                                                     # second cascades of the training runs, counted by repeating these runs
CV, N_FIRST, NU, EPS = 0.1, 3 * 10 ** 6, 10, 1e-4                      # aim for the coefficient of variation; first guess of the number of inputs, its weight in failures, and the risk it refers to
N_LOW, N_HIGH, LOT = 2 * 10 ** 5, 2 * 10 ** 7, 10 ** 6                 # lowest and highest number of inputs of an hour; inputs with an outage that the fast model solves in one lot
N_DIRECT, N_CHAIN, N_BOOT, N_PLAIN = 2 * 10 ** 6, 4, 4000, 2 * 10 ** 6
SEEDS = dict(direct=20261601, chains=20261602, plain=20261603, time=20261604, boot=20261605)
BUILD = os.path.join(HERE, "build", "day_ac_adaptive")

FAMS, NL, MU = family_list(186), 186, gd.mu_exact(186)
NF, NONE = len(FAMS), MU[0]                                            # families, probability of an input without an outage
assert NONE == 0.5                                                     # a part has as many inputs without an outage as inputs with one
SIZE, LINE = np.array([len(f) for f in FAMS]), np.array([[f[0], f[-1]] if f else [0, 0] for f in FAMS])    # for one branch, the same branch twice
BLOCK = [(lo, min(lo + 6, 187)) for lo in range(1, 187, 6)] + [(lo, min(lo + 250, NF)) for lo in range(187, NF, 250)]     # families of one task of the fast model
MASS = np.array([MU[lo:hi].sum() for lo, hi in BLOCK]) / MU[1:].sum()
SETTINGS = repr((SET, FIT, PART.tolist(), CV, N_FIRST, NU, EPS, N_LOW, N_HIGH, LOT, N_CHAIN))
FIRST, BASE = [], []                                                   # first classifier and its training rows, kept by a worker


# ------------------------------------------------------------------ factors, probabilities, and number of inputs
class History:
    """Failures met (O) and failures predicted by the score (E) among the AC runs made so far, by family and by branch."""

    def __init__(self, s=SET):
        self.s, self.O, self.E, self.Ob, self.Eb = s, np.zeros(NF), np.zeros(NF), np.zeros(NL), np.zeros(NL)

    def new_hour(self):
        for x in (self.O, self.E, self.Ob, self.Eb):
            x *= self.s["decay"]

    def add(self, fam, p, y):
        """AC runs of the families fam with the scores p and the failure indicators y. Inputs without an outage are left out."""
        k = fam > 0
        fam, o, e = fam[k], y[k].astype(float), p[k]
        two = SIZE[fam] == 2
        self.O += np.bincount(fam, o, NF); self.E += np.bincount(fam, e, NF)
        for x, v in ((self.Ob, o), (self.Eb, e)):
            x += np.bincount(LINE[fam, 0], v, NL) + np.bincount(LINE[fam[two], 1], v[two], NL)

    def factor(self):
        """Factors of all families."""
        g = (self.Ob + self.s["b"]) / (self.Eb + self.s["b"])
        g = np.where(SIZE > 0, np.sqrt(g[LINE[:, 0]] * g[LINE[:, 1]]), 1.0)
        return np.minimum((self.O + self.s["a"] * g) / (self.E + self.s["a"]), self.s["f_max"])


def rate(p, fam, f, s=SET):
    """Probability of an AC run for inputs with the scores p and the families fam; f holds the factors of all families. With s["r_none"] None, the rule for the inputs without an outage is that of all others."""
    r = np.minimum(1.0, np.maximum(s["r_min"], s["c"] * np.sqrt(np.minimum(1.0, p * f[fam]))))
    return r if s["r_none"] is None else np.where(fam == 0, s["r_none"], r)


def score(model, X, l):
    """Predicted probability of a failure: FIT["share"] of the first classifier and the rest of the one that the chain fitted for this hour (None at the first hour)."""
    if not FIRST:
        FIRST.append(R.load_model(S.MODEL))
    p = R.predict(FIRST[0], X, l)
    return p if model is None else FIT["share"] * p + (1 - FIT["share"]) * R.predict(model, X, l)


def wanted(n, s1, s2):
    """Number of inputs for the aim CV at this hour, from the sums s1 of 1/r and s2 of 1/r^2 over the failures met among the first n inputs. NU failures with the value u of 1/r are added to them, for which N_FIRST
    inputs would give the aim at the risk EPS."""
    u = CV ** 2 * N_FIRST * EPS
    return float(np.clip((n + NU * u / EPS) * (s2 + NU * u ** 2) / (s1 + NU * u) ** 2 / CV ** 2, N_LOW, N_HIGH))


def limit(k):
    """Upper 95% limit of a share that did not occur among k failures."""
    return 1 - 0.05 ** (1 / k)


def need(inv, q, m):
    """AC runs for the aim CV if the number of inputs is known in advance: inv is E[1/r | failure], q the risk, m the share of the inputs that go to the AC model. One run is the base case of the hour."""
    return np.maximum(inv / q - 1, 0) * m / CV ** 2 + 1


# ------------------------------------------------------------------ tasks of the workers
def draw(a):
    """Inputs with an outage of one block of families: fast model, score, and first selection with the probability rk = min(1, max(r_min, c sqrt(f_max p))), which is at least r (not the r_k of the docstring above, which is r in part k)."""
    k, d, h, l, model, n, ss = a
    t0, rng, R.Fast.active = time.process_time(), np.random.default_rng(ss), False
    lo, hi = BLOCK[k]
    cnt = rng.multinomial(n, MU[lo:hi] / MU[lo:hi].sum())
    at, E = np.concatenate([[0], np.cumsum(cnt)]), rng.standard_normal((n, R.W.w[d].g.udim - 3)).astype(np.float32)
    X = [R.W.fast[d].run(h, R.W.sched[d, h, 0], R.W.out[lo + i], E[s:min(s + R.N_MAX, at[i + 1])].astype(float)).astype(np.float32) for i in range(hi - lo) for s in range(at[i], at[i + 1], R.N_MAX)]
    X = np.concatenate(X + [np.zeros((0, len(R.FEATURES)), np.float32)])
    p = score(model, X, l)
    r = R.rates(p, SET["c"] * np.sqrt(SET["f_max"]), SET["r_min"])
    b = rng.random(n) < r
    return dict(fam=np.repeat(np.arange(lo, hi), cnt)[b].astype(np.int32), E=E[b], X=X[b], p=p[b], rk=r[b]), time.process_time() - t0


def accurate(a):
    """AC runs as in random_accurate_runs.ac_task, and whether a run needed a second cascade, with the second collapse rule."""
    d, h, i, fam, E, stop = a
    w, t0 = R.W.w[d], time.process_time()
    st = w.state(h, 0)
    Pl, Ql, Ps = w.inputs(h, np.concatenate([np.zeros((len(fam), 3)), E.astype(float)], 1))
    e, sec, two = np.zeros((2, len(fam))), np.zeros(len(fam)), np.zeros(len(fam), bool)
    for j, f in enumerate(fam):
        t1, o = time.process_time(), np.flatnonzero(R.W.out[f])
        r = w.ac.run(st, Pl[j], Ql[j], Ps[j], o, factor=1.0)
        e[:, j] = r["ens"] if np.isfinite(r["ens"]) else np.inf
        if r["collapse"] and not e[0, j] > stop:
            x, two[j] = w.ac.run(st, Pl[j], Ql[j], Ps[j], o, factor=1.0, local=True)["ens"], True
            e[1, j] = max(e[0, j], x if np.isfinite(x) else np.inf)
        sec[j] = time.process_time() - t1
    return i, e, sec + (time.process_time() - t0 - sec.sum()) / max(len(fam), 1), two


def refit(own):
    """The classifier of random_accurate_runs_small_set.py, fitted again with its training runs and the AC runs that a chain made at the earlier hours of the day."""
    if not BASE:
        BASE.append(R.rows([gd.load(os.path.join(S.BUILD, k + ".pkl")) for k in ("round0", "round1")], R.DESIGN_DAYS))
    t0, X, y, w = time.process_time(), [BASE[0][0]], [BASE[0][1]], [BASE[0][2]]
    for a in own:
        for l in R.L_TRAIN:
            X.append(R.matrix(a["X"], l, R.LOAD_MW)); y.append(a["loss"] > l); w.append(FIT["weight"] * a["w"])
    return R.fit(np.concatenate(X), np.concatenate(y).astype(float), np.concatenate(w), FIT["trees"]), time.process_time() - t0


# ------------------------------------------------------------------ chains
def chains(pool, d, use, seed, n_chain, say, part):
    """The hours in their order. Returns for each chain by hour the classifier, the inputs of every part (n), the AC runs with errors, family, score, probability, part, losses, seconds, and whether a second cascade
    was needed, the number of fast runs, and the seconds of the fast runs and of the fit. After every hour, the state of the chains is stored in the file part, and an interrupted run goes on from there."""
    t0 = time.time()
    rng, H, own, out = [np.random.default_rng([*seed, c]) for c in range(n_chain)], [History() for _ in range(n_chain)], [[] for _ in range(n_chain)], [{} for _ in range(n_chain)]
    if os.path.exists(part):
        old, rng, H, own, out = gd.load(part)
        if old != (SETTINGS, seed, n_chain, use):
            raise SystemExit(f"day {d}: the stored hours were made with other settings")
        say(f"  day {d}: goes on after {max(out[0])} h")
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
                i, r, z = i[go], r[go], g.binomial(m[c], SET["r_none"])
                new.append(dict(fam=np.concatenate([a["fam"][i], np.zeros(z, np.int32)]), E=np.concatenate([a["E"][i], g.standard_normal((z, a["E"].shape[1])).astype(np.float32)]),
                                X=np.concatenate([a["X"][i], np.zeros((z, a["X"].shape[1]), np.float32)]), p=np.concatenate([a["p"][i], np.zeros(z)]), r=np.concatenate([r, np.full(z, SET["r_none"])])))
                at[c] += m[c]; done[c, k] = 2 * m[c]
            fam, E, cut = np.concatenate([b["fam"] for b in new]), np.concatenate([b["E"] for b in new]), np.cumsum([0] + [b["fam"].size for b in new])
            ens, s, two = np.zeros((2, fam.size)), np.zeros(fam.size), np.zeros(fam.size, bool)
            for i, *v in pool.imap_unordered(accurate, [(d, h, np.arange(j, min(j + 15, fam.size)), fam[j:j + 15], E[j:j + 15], l) for j in range(0, fam.size, 15)]):
                ens[:, i], s[i], two[i] = v
            for c, b in enumerate(new):
                i = slice(cut[c], cut[c + 1])
                y = ens[1, i] > l
                H[c].add(b["fam"], b["p"], y)
                sums[c] += done[c, k], (y / b["r"]).sum(), (y / b["r"] ** 2).sum()
                runs[c].append(dict(fam=b["fam"], X=b["X"], E=b["E"], p=b["p"], r=b["r"], part=np.full(b["r"].size, k), ens=ens[:, i].T, sec=s[i], two=two[i]))
        for c in range(n_chain):
            b = {key: np.concatenate([x[key] for x in runs[c]]) for key in runs[c][0]}
            low = (b["r"] < FIT["low"]) & (b["ens"][:, 1] <= R.L_TRAIN[0])                                      # only a share of the runs with a small probability and a small loss is used in the later fits
            i = np.flatnonzero((b["fam"] > 0) & (~low | (rng[c].random(low.size) < FIT["keep"])))
            own[c].append(dict(X=b.pop("X")[i], loss=b["ens"][i, 1], w=(np.where(low, 1 / FIT["keep"], 1.0) * (PART / done[c])[b["part"]] / b["r"])[i]))
            out[c][h] = dict(b, n=done[c], model=fits[c][0], n_fast=int(n_lot[c]) * LOT, sec_fast=sec[c], sec_fit=fits[c][1])
        say(f"  day {d}, {h:2d} h: inputs (millions) {', '.join(f'{x.sum() / 1e6:.1f}' for x in done)}; AC runs {', '.join(str(x[h]['r'].size) for x in out)}; longest fit {max(x[1] for x in fits):.0f} s of processor time; {time.time() - t0:.0f} s since the start")
        gd.store(part, ((SETTINGS, seed, n_chain, use), rng, H, own, out))
    return out


def direct_runs(pool, d, seed, part, say):
    """N_DIRECT direct runs at each hour with the seeds of verified_actions.direct for 24 hours, stored in the file part after every hour."""
    t0, res = time.time(), gd.load(part) if os.path.exists(part) else {}
    for h, sq in enumerate(np.random.SeedSequence(seed).spawn(24)):
        if (h, 0) in res:
            continue
        r = dict(n=0, u=[], l=[], c=[], fam=[], acted=0, sec=0.0)
        for a in pool.imap_unordered(A.run_task, [(h, 0, s, A.TASK, 1.0) for s in sq.spawn(N_DIRECT // A.TASK)], chunksize=1):
            for k in ("n", "acted", "sec"):
                r[k] += a[k]
            for k in ("u", "l", "c", "fam"):
                r[k].append(a[k])
        res[h, 0] = {k: np.concatenate(v) if isinstance(v, list) else v for k, v in r.items()}
        gd.store(part, res)
        say(f"  day {d}, {h:2d} h: {res[h, 0]['n']} direct runs stored, {time.time() - t0:.0f} s since the start")
    return res


def direct_failures(pool, d, before, use, seed):
    """Families and features of the failures of the direct runs. As warm_start_ac.direct_failures, for N_DIRECT runs at each hour."""
    old = {h: np.sort(before[h]["fam"][np.maximum(before[h]["u"], before[h]["l"]) > l]) for h, l in use.items()}
    C, hours = {h: ([], []) for h in use}, np.random.SeedSequence(seed).spawn(24)
    for h, f, E in pool.imap(M.draw, [(h, s, A.TASK, np.unique(old[h])) for h in use for s in hours[h].spawn(N_DIRECT // A.TASK)], chunksize=8):
        C[h][0].append(f); C[h][1].append(E)
    runs, fails = {(d, h): dict(fam=np.concatenate(f), E=np.concatenate(E)) for h, (f, E) in C.items()}, {}
    R.ac_stage(pool, runs, {(d, h): l for h, l in use.items()}, size=100)
    for (_, h), a in runs.items():
        y = a["ens"].max(0) > use[h]
        if not np.array_equal(old[h], np.sort(a["fam"][y])):
            raise SystemExit(f"day {d}, {h} h, the repeated failures differ from the stored ones")
        fails[d, h] = dict(fam=a["fam"][y], E=a["E"][y])
    R.renew(pool, fails)
    return {h: dict(fam=a["fam"], X=a["X"]) for (_, h), a in fails.items()}


def stage(d, procs, build, n_chain, add, say):
    """Runs of one day. Every step is stored and not repeated. On days 3 and 4, the stored schedules, direct runs, and features are used."""
    path, seed = lambda k: os.path.join(build, k + ".pkl"), {k: [v + add, d] for k, v in SEEDS.items()}
    os.makedirs(build, exist_ok=True)
    ctx, t0 = get_context("spawn"), time.time()
    if d in TEST:
        if not os.path.exists(path("schedules")):
            with ctx.Pool(min(procs, 24), S.start_direct, (d, {})) as pool:
                gd.store(path("schedules"), {(h, k): v for h, k, v in pool.imap_unordered(A.schedule_task, [(h, 0) for h in range(24)])})
        sched = gd.load(path("schedules"))
        if not os.path.exists(path("direct")):
            with ctx.Pool(procs, S.start_direct, (d, sched)) as pool:
                gd.store(path("direct"), direct_runs(pool, d, seed["direct"], path("direct_by_hour"), say))
            say(f"direct runs of day {d} stored, {time.time() - t0:.0f} s")
        before = {h: a for (h, _), a in gd.load(path("direct")).items()}
    else:
        before, sched, _, _ = WS.load_day(d)
    use, left = R.thresholds(before)
    with ctx.Pool(procs, M.start, (d, sched)) as pool:
        if not os.path.exists(path("chains")):
            gd.store(path("chains"), (SETTINGS, chains(pool, d, use, seed["chains"], n_chain, say, path("chains_by_hour"))))
        if not os.path.exists(path("features")):
            gd.store(path("features"), direct_failures(pool, d, before, use, seed["direct"]) if d in TEST else gd.load(os.path.join(WS.BUILD, f"day{d}", "features.pkl")))
        if not os.path.exists(path("plain")):                         # a sample of scored inputs, for the share of AC runs of the two rules that learn nothing during the day
            P = R.pool_stage(pool, {(d, h): (N_PLAIN, l, R.load_model(S.MODEL), SET["c"], SET["r_min"]) for h, l in use.items()}, seed["plain"])
            gd.store(path("plain"), {h: {key: a[key] for key in ("fam", "p", "r", "n")} for (_, h), a in P.items()})
        if not os.path.exists(path("time")):                          # timed direct runs: number, seconds
            T = {h: np.zeros(2) for h in use}
            tasks = [(d, h, 250, s, use[h]) for h, q in zip(use, np.random.SeedSequence(seed["time"]).spawn(len(use))) for s in q.spawn(WS.N_TIME // 250)]
            for h, k, s, _ in pool.imap_unordered(R.direct_task, tasks):
                T[h] += k, s
            gd.store(path("time"), T)
    old, C = gd.load(path("chains"))
    if old != SETTINGS or len(C) != n_chain or any(list(b) != list(use) for b in C):
        raise SystemExit(f"day {d}: the stored chains were made with other settings")
    return dict(use=use, left=left, before=before, C=C, X=gd.load(path("features")), P=gd.load(path("plain")), T=gd.load(path("time")), seed=seed)


# ------------------------------------------------------------------ analysis of one day
def analyse(d, Z, say):
    """Results of one day: the sums over the hours, with 4,000 resamples behind the estimate, and the rows of the table."""
    use, C, H, rng, n_train = Z["use"], Z["C"], list(Z["use"]), np.random.default_rng(Z["seed"]["boot"]), S.training()[0]
    nc, nh, nb, n_dir = len(C), len(H), 1 + N_BOOT, Z["before"][H[0]]["n"]
    ones, hist = np.ones(NF), [History() for _ in C]
    rule = dict(first=SET, A=dict(SET, c=R.C_RATE, r_min=R.R_MIN, r_none=None))                                 # the two rules that learn nothing during the day
    q, V, N = np.zeros((nh, nb)), np.zeros((nc, nh, nb)), {k: np.zeros((nh, nb)) for k in rule}                 # risk, variance of the estimate of a chain, AC runs of the two rules
    est, own, made, second, sec, inputs, lowest, unit = (np.zeros((nc, nh)) for _ in range(8))
    n_none, n_low, at_low = 0, 0, np.zeros(2, int)
    for j, (h, l) in enumerate(use.items()):
        F, X, P = Z["X"][h]["fam"], Z["X"][h]["X"], Z["P"][h]
        w, p = Q.counts(rng, F.size, N_BOOT), score(None, X, l)
        q[j], mean = np.maximum(w.sum(1), 0.5) / n_dir, lambda x: w @ x / np.maximum(w.sum(1), 1e-9)
        n_none += int((F == 0).sum())
        for k, s in rule.items():
            N[k][j] = need(mean(1 / rate(p, F, ones, s)), q[j], (rate(P["p"], P["fam"], ones, s) / P["r"]).sum() / P["n"])
        for c, (b, x) in enumerate(zip(C, hist)):
            b, u = b[h], np.zeros(F.size)
            p, g = score(b["model"], X, l), PART ** 2 / b["n"]
            x.new_hour()
            for k in range(PART.size):
                f, i = x.factor(), b["part"] == k
                r = rate(p, F, f)
                u += g[k] / r
                n_low += int((r[F > 0] <= SET["r_min"] * (1 + 1e-9)).sum())
                assert np.allclose(b["r"][i], rate(b["p"][i], b["fam"][i], f))                                  # the stored probabilities are those of the repeated chain
                x.add(b["fam"][i], b["p"][i], b["ens"][i, 1] > l)
            V[c, j], unit[c, j] = q[j] * mean(u) - q[j] ** 2 * g.sum(), g.sum()
            y, z = (b["ens"][:, 1] > l) / b["r"], b["r"] <= SET["r_min"] * (1 + 1e-9)
            est[c, j] = (y * (PART / b["n"])[b["part"]]).sum()
            own[c, j] = (y ** 2 * (PART / b["n"])[b["part"]] ** 2).sum() - est[c, j] ** 2 * g.sum()
            made[c, j], second[c, j], lowest[c, j], inputs[c, j] = b["r"].size + 1, b["two"].sum(), z.sum(), b["n"].sum()
            at_low += int(z.sum()), int((y[z] > 0).sum())
            sec[c, j] = b["sec_fast"] + b["sec_fit"] + b["sec"].sum()
    pick = np.concatenate([np.arange(nc)[:, None], rng.integers(0, nc, (nc, N_BOOT))], 1)
    W, runs = np.take_along_axis(V, pick[:, None, :], 0), made[pick].transpose(0, 2, 1)                         # resampled chains: chain, hour, resample
    scale = W / (CV * q) ** 2                                          # inputs for the aim CV over the inputs used
    T = dict(equal=(q * (1 - q) / W.mean(0)).sum(0), aim=((1 / q - 1) / CV ** 2).sum(0), made=runs.sum(1).mean(0), strict=(np.maximum(1, scale) * runs).sum(1).mean(0), scaled=(scale * runs).sum(1).mean(0),
             first=N["first"].sum(0), A=N["A"].sum(0), second=second.sum(1)[pick].mean(0), strict_two=(np.maximum(1, scale) * (made + second)[pick].transpose(0, 2, 1)).sum(1).mean(0),
             day=nh * (q * (1 - q)).sum(0) / W.mean(0).sum(0))             # day: direct runs, equally many at every hour, for the accuracy of the sum over the day
    q0, v0, t_dir = q[:, 0], V[:, :, 0], np.array([Z["T"][h][1] / Z["T"][h][0] for h in H])
    equal, cv, total = q0 * (1 - q0) / v0.mean(0), np.sqrt(v0.mean(0)) / q0, int(round(q0.sum() * n_dir))

    say("=" * 190)
    say(f"Day {d}, {'test day' if d in TEST else 'a day on which the settings were chosen'}: {nh} hours, {total} direct failures in {n_dir} runs at each hour, {n_none} of them without an outage; hours left out "
        + (", ".join(f"{h} h ({x} failures above {l:.0f} MWh)" for h, l, x in Z["left"]) or "none") + f"; {nc} chains")
    say("  h: hour, l: threshold (MWh), failed: direct failures; means of the chains: inputs (millions), AC runs made, and coefficient of variation reached; direct runs for the same accuracy (millions) and their ratio to the AC runs made, without the training runs;")
    say("  AC runs for a 10% coefficient of variation, number of inputs known in advance, for the chains, the first score alone, and estimator A; risks in 1e-4 from the chains (se: standard error) and from direct sampling; z: their difference over its standard error")
    say(f"{'':19s}|{'made by the chains':^26s}|{'same accuracy':^16s}|{'AC runs for a c.v. of 10%':^32s}|{'risk (1e-4)':^32s}")
    say("   h     l  failed |  inputs   AC runs   c.v. |  direct  ratio |   chains  first score        A |  chains   (se)  direct      z")
    pw, se = est.mean(0), np.sqrt(v0.sum(0)) / nc
    z, ten = (pw - q0) / np.sqrt(se ** 2 + q0 * (1 - q0) / n_dir), (v0 / (CV * q0) ** 2 * made).mean(0)        # ten: AC runs of a chain for the aim CV, number of inputs known in advance
    for j, h in enumerate(H):
        say(f"  {h:2d}  {use[h]:4.0f}   {int(round(q0[j] * n_dir)):5d} |  {inputs[:, j].mean() / 1e6:6.2f}  {made[:, j].mean():8.0f}  {100 * cv[j]:4.1f}% |  {equal[j] / 1e6:6.2f}  {equal[j] / made[:, j].mean():5.0f} | {ten[j]:8.0f}     {N['first'][j, 0]:8.0f} {N['A'][j, 0]:8.0f} |"
            f"   {1e4 * pw[j]:5.3f} ({1e4 * se[j]:5.3f})  {1e4 * q0[j]:5.3f}  {z[j]:5.2f}")
    say(f"  AC runs made by the chains: {', '.join(f'{x:.0f}' for x in made.sum(1))}; training runs {n_train}; coefficient of variation of an hour {100 * cv.min():.1f}% to {100 * cv.max():.1f}%, above 10% at {(cv > CV).sum()} hours")
    show(T, n_train, say)

    # tests of the estimates
    ratio, err = pw.sum() / q0.sum(), np.sqrt((se ** 2).sum() + (q0 * (1 - q0)).sum() / n_dir) / q0.sum()
    bias, chi = 2 * stats.norm.sf(abs(ratio - 1) / err), float((z ** 2).sum())
    say(f"  chains against direct sampling: sum of the risks over the direct one {ratio:.3f} (standard error {err:.3f}, p = {bias:.3f}), chi-square {chi:.1f} over {nh} hours (p = {stats.chi2.sf(chi, nh):.3f}), largest |z| {np.abs(z).max():.2f}")
    between = ((est - pw) ** 2 / v0.mean(0)).sum() if nc > 1 else np.nan
    say(f"  variance between the chains over the calculated one {between / max((nc - 1) * nh, 1):.2f} (one-sided p = {stats.chi2.sf(between, (nc - 1) * nh) if nc > 1 else np.nan:.3f}, a rough guide); coefficient of variation that a chain finds from its own failures over the calculated one, "
        f"median over the chains and hours {np.median(np.sqrt(np.maximum(own, 0)) / np.maximum(est, 1e-30) / cv):.2f}")

    # failures that were not seen, and processor time
    top = limit(total)
    unseen = [(q0 * (1 - q0) / (v0.mean(0) + q0 * top * unit.mean(0) / r)).sum() / (T["made"][0] + n_train) for r in (SET["r_min"], SET["r_none"])]
    strict = [T["aim"][0] / ((np.maximum(1, (v0 + q0 * top * unit / r) / (CV * q0) ** 2) * made).sum(1).mean() + n_train) for r in (SET["r_min"], SET["r_none"])]
    say(f"  direct failures with an outage and the smallest probability, over all parts and chains: {n_low} of {(total - n_none) * PART.size * nc}; share of the AC runs with the smallest probabilities {lowest.sum() / made.sum():.2f}, failures among them {at_low[1]}; upper 95% limit "
        f"of the share of a kind of failure that is not among the {total} direct failures {100 * top:.3f}%. With this share at the smallest probability, the ratio at the same accuracy, training runs included, would be {unseen[0]:.1f} for inputs with an outage and {unseen[1]:.1f} for inputs without one, and that by the stricter count {strict[0]:.1f} and {strict[1]:.1f}")
    s_dir, s_c, s_t = (equal * t_dir).sum(), sec.sum(1).mean(), S.training()[1]
    parts = [np.mean([sum(f(b[h]) for h in H) for b in C]) / 3600 for f in (lambda b: b["sec"].sum(), lambda b: b["sec_fast"], lambda b: b["sec_fit"])]
    say(f"  processor time (core-hours) at the same accuracy: direct sampling {s_dir / 3600:.2f} ({1e3 * s_dir / equal.sum():.2f} ms a run); a chain {s_c / 3600:.2f}, of which AC runs {parts[0]:.2f}, fast runs {parts[1]:.2f}, and fits {parts[2]:.2f}; training {s_t / 3600:.2f}; "
        f"direct sampling over a chain {s_dir / s_c:.2f}, with the training {s_dir / (s_c + s_t):.2f}")
    rows = [[d, h, use[h], float(q0[j]), int(round(q0[j] * n_dir)), float(inputs[:, j].mean()), float(made[:, j].mean()), float(cv[j]), float(equal[j]), float(ten[j]), float(N["first"][j, 0]), float(N["A"][j, 0]), float(pw[j]), float(se[j]), float(z[j])]
            for j, h in enumerate(H)]
    return T, rows, bias, np.array([s_dir, s_c, s_t])


def ends(x):
    """Ends of the 95% interval of a ratio with the value x[0] and the resamples x[1:] (item 3)."""
    a, b = np.percentile(x[1:], [1, 99])
    return x[0] ** 2 / b, x[0] ** 2 / a


def show(T, n_train, say):
    def t(a, b, f="{:.1f}"):
        x = a / b
        return f"{f.format(x[0])} [{', '.join(f.format(v) for v in ends(x))}]"
    two = T["second"] + n_train + N_TRAIN_TWO
    say(f"  MAIN RESULT, direct runs for the accuracy of the chains over the AC runs made: without the training runs {t(T['equal'], T['made'])}, with the training runs {t(T['equal'], T['made'] + n_train)}")
    say(f"  the same with the training runs and every cascade counted as a run {t(T['equal'], T['made'] + two)}; against direct sampling that omits the inputs without an outage {t(T['equal'] / 2, T['made'] + n_train)}; "
        f"with equally many direct runs at every hour, for the accuracy of the sum over the day {t(T['day'], T['made'] + n_train)}")
    say(f"  for a 10% coefficient of variation at every hour, with the training runs: stricter count {t(T['aim'], T['strict'] + n_train)}, and with every cascade counted as a run {t(T['aim'], T['strict_two'] + n_train + N_TRAIN_TWO)}")
    say(f"  the same as if the number of inputs were known in advance: chains {t(T['aim'], T['scaled'] + n_train)}, first score alone {t(T['aim'], T['first'] + n_train)}, estimator A {t(T['aim'], T['A'] + n_train)}")
    say(f"  AC runs with the first score alone over those of the chains, number of inputs known in advance in both: without the training runs {t(T['first'], T['scaled'], '{:.2f}')}, with the training runs {t(T['first'] + n_train, T['scaled'] + n_train, '{:.2f}')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=22)
    ap.add_argument("--stage", required=True, choices=("practice", "test"))
    ap.add_argument("--day", type=int, help="computes and stores the runs of this day alone")
    ap.add_argument("--chains", type=int, default=N_CHAIN)
    args = ap.parse_args()
    t0, say = time.time(), lambda t: print(t, flush=True)
    say("=" * 190)
    say(f"Random accurate runs that learn during the day, AC model, stage {args.stage}" + time.strftime(", started %Y-%m-%d %H:%M"))
    say(f"settings {SET}, {FIT}")
    days, add = (TEST, 0) if args.stage == "test" else (PRACTICE, 5000)
    if args.stage == "test" and args.chains != N_CHAIN:
        raise SystemExit("the stage test has a preset number of chains")
    T, rows, bias, sec, n_train = {}, [], {}, {}, S.training()[0]
    for d in days if args.day is None else (args.day,):
        if d not in days:
            raise SystemExit(f"day {d} does not belong to the stage {args.stage}")
        Z = stage(d, args.procs, os.path.join(BUILD, f"day{d}" + "_practice" * (args.stage == "practice")), args.chains, add, say)
        T[d], r, bias[d], sec[d] = analyse(d, Z, say)
        rows += r
        say(f"elapsed {time.time() - t0:.0f} s")
    if args.day is not None:
        return
    say("=" * 190)
    say(f"Days {days[0]} and {days[1]} together, training runs counted once")
    show({k: sum(T[d][k] for d in days) for k in T[days[0]]}, n_train, say)
    s_dir, s_c, s_t = sec[days[0]][0] + sec[days[1]][0], sec[days[0]][1] + sec[days[1]][1], sec[days[0]][2]
    say(f"  processor time, direct sampling over a chain {s_dir / s_c:.2f}, with the training {s_dir / (s_c + s_t):.2f}")
    if args.stage == "test":
        low = lambda a, b, x, n: [ends(T[d][a] / (T[d][b] + n))[0] > x for d in days]
        over = lambda a, b: all(T[d][a][0] / (T[d][b][0] + n_train) > 100 for d in days)
        grade = lambda ok, part=False: "yes" if all(ok) else "in part" if any(ok) or part else "no"
        say("-" * 190)
        say("OUTCOME BY THE PRESET RULES")
        say(f"  above a hundredfold at the same accuracy: {grade(low('equal', 'made', 100, n_train), over('equal', 'made'))}")
        say(f"  above a hundredfold for a 10% coefficient of variation at every hour: {grade(low('aim', 'strict', 100, n_train), over('aim', 'strict'))}")
        say(f"  fewer AC runs than with the first score alone: {grade(low('first', 'scaled', 1, 0))}")
        say("  difference from direct sampling at the 1% level: " + ("found on neither day" if min(bias.values()) >= 0.01 else "found on day " + " and day ".join(str(d) for d in days if bias[d] < 0.01)))
        gd.write_table(folders.table("ac_model_studies", "day78_ac_adaptive.dat"), ["day", "h", "threshold", "risk", "direct_failures", "inputs", "runs_made", "cv", "runs_direct_same_accuracy", "runs_10_chains", "runs_10_first_score", "runs_10_A", "risk_chains", "se_chains", "z"], rows)
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
