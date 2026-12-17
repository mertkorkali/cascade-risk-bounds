#!/usr/bin/env python3
"""A stratified sampling design for the AC cascade model, set on days 1 to 3 and tested on day 4 (IEEE 118-bus system, schedule without
action of verified_actions.py).

Run:   python3 -I ac_model_studies/risk_estimation/stratified_design.py [--procs 11] [--stage day|fit|verify] [--day 4|3|2|1] [--quick]
It needs dl/case118.m; day 3 and the stages fit and verify also need build/day_ac/base.pkl of verified_actions.py. It prints every number and
writes tables/ac_model_studies/day_ac_design.dat on day 4. numpy and scipy only. Stage results are stored in build/day_ac_design/ and reused. --quick uses
5,000 main runs at each hour and works on days 1 to 3 only. The stage fit makes the direct runs of days 1 and 2 and the table PRIOR below;
the stage verify compares the runs that end early with complete runs on day 3. Neither uses day 4.

Question. The design of stratified_sampling_day.py needs 44 times fewer runs than direct sampling in the DC model, but only 4.6 times fewer in the AC
model (day 3, implied by the families of the direct failures), where it takes 8.5 times the processor time of direct sampling. Does a
design that was set for the AC model do better on a day that it has not seen?

Set on December 12, 2026, before any result of day 4 was read and before this script made any dispatch, screen, or run of day 4, and stored
with this file. Another script, random_accurate_runs_day4.py, had started its direct runs of day 4 shortly before this file was stored,
and nothing of them had been read. What had been seen before: all results of verified_actions.py, stratified_design_parts.py, and
verified_actions_counts.py for day 3, which is now a design day, and the runs on days 1 to 3 that are described next. The profiles of day 4 were
known, since they are written below.

What the design days showed.
  - Failures are not monotone in the net load. Of the 2,979 direct failures of day 3 at the thresholds of the hours, 1,030 come from families
    that fail in the AC model at the median of the forecast errors, 1,024 from families that fail at the 99% high point of net load, 959 from
    families that fail at 3.5 standard deviations, and only 1,525 from families that fail at one of the three or more (the median was run only
    for families that lost at least 100 MWh at the 99% point). In the 1,516 direct
    failures of days 1 and 2, the standard score of the net load has mean 0.31 and standard deviation 1.01, close to its values over all
    runs, and 2.6% lie above the 99% point. AC screens at extreme points therefore find half of the failures, and forecast errors that are
    shifted toward a failure point were not used.
  - The depth of the cascade in the DC model is a good sign at no AC run. With DC screens at the 15 points below, the 499 families of an hour
    (mean) with at least five generations of trips at some point contain 2,661 of the 2,979 failures of day 3. Screens with a high load in one
    zone matter most, since the zones are nearly independent at midday.
  - A family that fails at one hour often fails at other hours with similar flows, so the pilots of similar hours are used together.

Days. Days 1 to 3 are those of stratified_sampling_day.py. Day 4 has the spring/fall weekday load profile of the IEEE Reliability Test System, in
percent of the daily peak from midnight 63, 62, 60, 58, 59, 65, 72, 85, 95, 99, 100, 99, 93, 92, 90, 88, 90, 92, 96, 98, 96, 90, 80, 70,
scaled to the same peak as days 1 to 3, and 100% of day 1's solar output. The schedule is the schedule without action of verified_actions.py
(reserve 0.10, post-outage limits at the trip thresholds, losses covered), computed by the same functions.
AC model, trip thresholds, forecast errors, and initiating outages are those of verified_actions.py. The loss of a run is the larger loss of the
two collapse rules of ac_cascade_model.py. Families are the 17,392 initiating events with probabilities mu. The models are prototypes that have not been
compared with real cascades, and outages are far more frequent than in a real grid.

Runs that end early. A run ends as soon as its loss exceeds the threshold l, and the second collapse rule runs only if the first loss is at
most l and a collapse rule acted. The indicator of a failure does not change, for three reasons.
  (i) In ac_cascade_model.py the loss of a run is the sum of the four entries of the array shed, times the base power. The array starts at zero, and the
      code changes it only by additions: the load of an island without a unit, the load that the slack of an island cannot cover (a share between
      0 and 1 of the load), undervoltage shedding, and shedding after a collapse. All loads are nonnegative in case118.m and stay so, since they
      are only multiplied by factors between 0 and 1. No rule restores load. The loss therefore never decreases during a run, also in
      floating-point arithmetic, and a run whose loss exceeds l ends above l.
  (ii) The larger loss of the two rules counts, so a first loss above l decides the indicator.
  (iii) If no collapse rule acted, the two rules give the same run.
A loss that is not finite counts as a failure, as in verified_actions.py. The class FastGrid below tests the loss before every power flow and before
every test for trips; ac_cascade_model.py is unchanged. The stage verify found no difference between the indicators and losses with and without the early
end in 14,400 runs on day 3, at the threshold of the hour, at 500 MWh, and at 4,000 MWh. The same runs are used for direct sampling and for the
design when times are compared.

Design. All of its values are below. At hour h with threshold l:
  1. DC screens, no AC run. Every family is run in the DC model with the schedule and losses of the hour at 15 forecast errors: the median, the
     most likely errors with a net load of 2.33 and 3.5 standard deviations, and for each of the 6 load zones and 6 solar zones the most
     likely errors with this zone 3 standard deviations on the high side for load and on the low side for solar. Four numbers are kept, each over
     the 15 points: the largest loading before any trip (as a share of the trip threshold), the largest and the mean number of generations of
     trips, and the largest loss.
  2. Classes. Two outages with a trip at some point: 27 classes by the largest number of generations (below 3, 3 or 4, at least 5), the
     mean number (below 0.5, below 2, at least 2), and the loss (below 0.1 l, below 0.25 l, at least 0.25 l). Two outages without a trip: three
     classes by the largest loading (below 0.8, below 0.95, at least 0.95). At most one outage: a class with a trip, and four without one by
     the loading (below 0.8, below 0.9, below 0.95, at least 0.95).
  3. Prior. Each class has a share of failures pi, the table PRIOR. It is (k + 0.1) / (m + 1000), with k the direct failures of the class on
     days 1 to 3 at the thresholds of the hours and m the number of direct runs that drew a family of the class (expected). The classes 5, 8,
     and 11 have few data (m of 49, 360, and 215), so their shares come almost only from the smoothing and lie below those of classes with
     milder signs. If day 4 has many such families, they are sampled too rarely. This can lower the gain, but the estimate stays unbiased.
  4. Pilot. 2,000 AC runs at each hour, with families from the mixture q = 0.9 r + 0.1 mu, where r is proportional to mu pi^(1/2), and with
     forecast errors from their own distribution. A run ends above 4,000 MWh, the largest threshold, so that other hours can use its loss.
  5. Update. The pilots of all hours whose base-case flows (DC) differ from those of hour h by at most 0.3 of the trip threshold on every
     branch are used together, each at the threshold of hour h. A family with k failures in n such runs has the share
     pi = (k + 0.05) / (n + 0.05 / prior), a gamma prior with shape 0.05. Units in operation may differ between these hours.
  6. Main stage. 100,000 AC runs at each hour from the same mixture with the updated shares. The estimate is the mean of (mu / q) times the
     indicator of a failure. The pilots and the DC screens choose q before the main stage and are not used in the estimate, so it is unbiased for
     any table and any pilot. Since q is at least 0.1 mu, no weight exceeds 10.
The threshold of an hour is, as in verified_actions.py, the one among 500, 750, ..., 4,000 MWh whose direct risk is nearest to 1e-4 on a logarithmic
scale. It comes from the direct reference, and these runs are not charged to the design. In use, the threshold would be given. Hours with a
direct risk below 5e-5 there are left out of the comparison and counted.

Cost of the table. The table PRIOR rests on 28.8 million AC runs: 1,000,000 at each hour of day 3 and 100,000 runs with an outage at each hour
of days 1 and 2. If the omitted runs without an outage are counted too, as they are for direct sampling, the number is 33.6 million. Further
exploratory runs on the design days are not in these numbers. This is more than direct sampling needs for one day (about 2.1e7 to 2.6e7 runs). The main result therefore holds
only once the table exists. The number of similar days after which the design, with its table, needs fewer runs than direct sampling is printed
with it, and so is the ratio if the table were charged to the one test day. Smaller samples for the table cost some of the gain: with the table from
the other two days and no pilot, the implied gain on days 1, 2, and 3 is 44, 41, and 17, with a tenth of these runs 34, 33, and 17, and with a hundredth
17, 16, and 8 (found in a review of this script by thinning the direct failures).

Design values (days 1 to 3, NOT results, since the design and its table were set on these days).
  - The table rests on 200,000 direct runs at each hour of days 1 and 2 (100,000 runs with an outage, which stand for twice as many; no failure
    of day 3 had no outage) and on the 1,000,000 of day 3 in build/day_ac/base.pkl, with 1,038, 478, and 2,979 failures.
  - Ratio of direct runs to AC runs of the design without any pilot, implied by the direct failures: 43, 44, and 41 on days 1, 2, and 3. With the
    table from the other two days only: 44, 41, and 17. Days 1 and 2 together have half of the failures of day 3, so a table from them alone
    misses some classes.
  - With pilots of 2,000 runs at each hour and the table from the other two days only (leave-one-day-out, implied by the direct failures): 72.6,
    57.9, and 24.1. All values with pilots below use a table that was fitted on the same days. The gain on day 4 may therefore lie well below that of
    the complete design on the design days.
  - With exploratory pilots of 2,000 runs (from an earlier mixture): 74, 64, and 55. With 1,000 pilot runs 66, 60, and 53, and with 4,000 on day 3
    53. With the pilots of the own hour only 48, 51, and 42; with flow differences up to 0.15 67, 58, and 47, up to 0.5 78, 69, and 50. With a share
    of 0.05 or 0.2 in place of 0.1 for the direct distribution 77, 67, and 58, or 67, 58, and 51. The value 0.1 of stratified_sampling_day.py was kept, for
    smaller weights.
  - The complete design with 10,000 main runs at each hour. Ratio measured in its own runs with its 95% interval, and implied by the
    direct failures: day 1, 92.9 [75.9, 113.7] and 72.4 at 23 hours; day 2, 64.3 [48.8, 84.7] and 63.6 at 24 hours; day 3, 53.5 [44.8, 63.7] and
    57.0 at 23 hours, where the old design has 4.6 with DC and 5.1 with AC screens. The largest weight of a failure was 0.43. The sum of the 24
    estimates was 0.99, 1.05, and 1.09 times the direct one (-0.2, +0.9, and +2.4 standard errors). Because of the last value,
    the main stage of day 3 was repeated with other random numbers and 12,000 runs at each hour: the sum was 1.00 times the direct one (-0.03
    standard errors), and the ratio was 62.9.
  - Processor time on day 3, with the early end for both: 0.99 ms for a direct run and 8.5 ms for a main run of the design, 5.95 and 1.02
    core-hours for the day, a ratio of 5.8. With complete runs the times are 1.02 and 10.5 ms and the ratio is 5.2, so the early end saves
    little, since only 3% of the main runs exceed the threshold.
  - None of the 1,029, 478, and 2,938 direct failures at the hours in the comparison came from a family without any sign as defined below (one
    failure of day 3 came from a family with a largest loading of 0.94). With the upper limit for this share, the ratio is 25, 13,
    and 35. No such failure was seen, so these values follow from the number of direct failures and not from a weakness that was found. Families
    without a trip in any DC screen have 0.2%, 0.6%, and 0.7% of the failures.
  - Tried and not used: AC screens of all families at the high points (see above), AC screens of single outages at the 15 points (they
    predict few failures), AC runs at random forecast errors for every family with at least four DC generations (a gain similar to that of
    pilots from the mixture, which need fewer rules), and a regression of the failure share on the DC numbers (less gain than the table).

Test on day 4, in this order, after this file was stored.
  (a) Direct reference, 1,000,000 runs at each hour.
  (b) The design with its DC screens, pilots, and main stage at all 24 hours, and a comparison of its estimates with the direct ones by hour.
      The direct runs also choose the thresholds, so the direct risks there are drawn slightly toward 1e-4. With
      1,000,000 runs this changes the sum of the risks by about 0.2% (resampled on day 3), so it cannot explain a difference of some percent.
  (c) Its cost implied by the families of the direct failures, as in verified_actions.py, a second estimate from other runs.
  (d) Processor time. At each hour, 10,000 direct runs and 2,000 main runs of the design are repeated in the same processes, with and without the
      early end; each half of the runs meets each of the two kinds once first and once second. The time for the day adds the DC screens and
      the pilots to the main stage.
  (e) The comparison with direct sampling that omits the runs without an initiating outage.
  (f) The design of verified_actions.py on day 4, with DC and with AC screens, implied cost only.
Main result, set in advance: the number of direct AC runs for a 10% coefficient of variation, (1 - p)/(0.01 p) with the direct risk p, summed over
the hours in the comparison, divided by the AC runs of the design, that is, the pilots of all 24 hours and 100 times the relative variance
of one weighted run, measured in the main stage, summed over the same hours. Its 95% interval uses the standard deviation of the logarithm of
the ratio over 2,000 bootstrap resamples of the direct failures and of the main runs at every hour; the
pilots are kept, so it does not include the variation between pilots. Both counts assume that the variance is known; a rule that sets the number of
runs from the pilots is not tested here. A relative variance from 100,000 runs can miss rare failures with a large weight. The ratio implied by
the direct failures (c) and the ratio at the upper limit of the share without any sign (next paragraph) are therefore stated directly beside the main
result.
Share without any sign. Families whose largest DC loading stays below 0.9 at all 15 points show no sign of a loss. Their share of the direct
failures at the hours in the comparison is stated with its one-sided 95% upper limit (Clopper-Pearson), together with the ratio that
follows if the share were at this limit at every hour and each of these failures had the largest weight. If no such failure is seen, this ratio
reflects the number of direct failures only, but it is the one statement here that covers failures which the main stage can miss. The definition is
wide, since a loading of 0.9 to 1 without a trip counts as a sign. The share of failures from families without a trip in any DC screen is stated too.
Not counted as runs in the main result: the DC screens, the 28.8 million runs of the design days behind the table, and the direct reference that
sets the thresholds. The design estimates one risk at each hour, whereas direct runs give the risk at every threshold.
Seeds: 20261271 (direct), 20261272 (pilots), 20261273 (main stage), 20261274 (times), 20261275 (bootstrap), 20261276 (design of verified_actions.py),
20261277 (verification of the early end), 777001 and 777002 (direct runs of days 1 and 2).
A review of the script, made on days 1 to 3 and on an invented day, came before this file was stored. It led to the paragraph on the cost of the table,
the values with leave-one-day-out tables, the interval of the implied ratio, and a test that stored runs belong to the sampling probabilities and
thresholds in use. The design and its settings did not change.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, zlib, argparse
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
from scipy import stats
from scipy.special import ndtri
import dc_cascade_model as c118
import verified_actions as A
import stratified_sampling_day as gd
from n1_dispatch_day import transfer_factors
from stratified_sampling_one_hour import family_index

# ------------------------------------------------------------------ preset values (stated in the docstring)
RTS_SPRING_FALL_WEEKDAY = np.array([63, 62, 60, 58, 59, 65, 72, 85, 95, 99, 100, 99,
                                    93, 92, 90, 88, 90, 92, 96, 98, 96, 90, 80, 70]) / 100.0
TEST_DAY, DESIGN_DAYS = 4, (1, 2, 3)
gd.PROFILE[TEST_DAY] = (RTS_SPRING_FALL_WEEKDAY, 1.0)                  # load profile, solar output relative to day 1
NF, NL = 17392, 186
L_TOP = float(A.L_NEAR[-1])                                          # largest threshold (4,000 MWh)
Z_NET, Z_ZONE = (0.0, 2.33, 3.5), 3.0                                # points of the DC screens
E_DEPTH, E_MEAN, E_LOSS, E_LOAD = (3, 5), (0.5, 2.0), (0.1, 0.25), (0.8, 0.9, 0.95)          # edges of the classes
NO_SIGN = 0.9                                                        # largest DC loading of a family without any sign
B_TABLE, P_TABLE = 0.1, 1e-4                                         # smoothing of the table of failure shares
A_POST, FLOW_DIST = 0.05, 0.3                                        # update after the pilot, and hours that share their pilots
D_MIN, N_PILOT, N_MAIN = 0.1, 2000, 100000
N_DIRECT, N_FIT, N_TRIAL = 10 ** 6, 100000, 10000
N_TIME, N_VERIFY, N_BOOT = (10000, 2000), (400, 200), 2000
TASK = 2500
SEEDS = dict(direct=20261271, pilot=20261272, main=20261273, time=20261274, boot=20261275, old=20261276, verify=20261277)
SEED_FIT = 777000                                                    # plus the number of the day
PRIOR = {0: 2.00e-08, 1: 6.29e-07, 2: 3.76e-05, 3: 1.53e-04, 4: 8.46e-06, 5: 9.53e-05, 6: 6.74e-05, 7: 2.11e-03, 8: 7.35e-05, 9: 1.11e-05,
         10: 2.44e-04, 11: 8.23e-05, 12: 3.21e-04, 13: 7.42e-04, 14: 5.19e-03, 15: 5.15e-04, 16: 1.37e-04, 17: 5.89e-03, 18: 2.33e-03,
         19: 4.55e-03, 20: 2.85e-02, 21: 2.84e-03, 22: 2.17e-02, 23: 4.53e-03, 24: 4.53e-04, 25: 1.07e-02, 26: 6.64e-03, 27: 1.25e-03,
         28: 1.40e-02, 29: 8.17e-02, 100: 5.05e-09, 101: 8.19e-08, 102: 3.02e-08, 103: 4.65e-05, 104: 8.70e-04}                        # share of failures by class, from the stage fit
N_TABLE = (24 * (10 ** 6 + 2 * N_FIT), 24 * (10 ** 6 + 4 * N_FIT))   # AC runs behind PRIOR: as made, and with the omitted runs without an outage
BUILD = os.path.join(HERE, "build", "day_ac_design")
MU = gd.mu_exact(NL)
SINGLE = np.arange(NF) <= NL                                         # no outage or one outage
DC = None


# ------------------------------------------------------------------ AC model that ends a run above a threshold
class Over(Exception):
    """The loss of a run is above the limit."""


class FastGrid(A.Grid):
    """ac_cascade_model.ACGrid that ends a run as soon as its loss exceeds limit (MWh); without a limit it is the model of verified_actions.py."""
    limit = shed = None

    def above(self):
        return self.limit is not None and self.shed is not None and self.shed.sum() * self.base > self.limit

    def solve(self, top, st, act, live, n, shed, opened):
        self.shed = shed                                             # the array to which every rule adds its load shed
        return super().solve(top, st, act, live, n, shed, opened)

    def newton(self, *a, **k):
        if self.above():
            raise Over
        return super().newton(*a, **k)

    def flows(self, *a):
        if self.above():
            raise Over
        return super().flows(*a)

    def loss(self, st, Pl, Ql, Ps, out, limit):
        """Larger loss of the two collapse rules, or inf if it is above limit."""
        self.limit, worst = limit, 0.0
        try:
            for local in (False, True):
                self.shed = None
                r = self.run(st, Pl, Ql, Ps, out, factor=1.0, local=local)
                if not r["ens"] <= limit:                            # also a loss that is not finite
                    return np.inf
                worst = max(worst, r["ens"])
                if not r["collapse"]:                                # the two rules give the same run
                    break
            return worst
        except Over:
            return np.inf
        finally:
            self.limit = self.shed = None


class ScreenGrid(gd.DayGrid):
    """DC model that also records the largest loading of every run before any trip."""
    first = None

    def flows(self, ins, keep, Binv, Pinj):
        F = c118.Grid118.flows(self, ins, keep, Binv, Pinj)
        if self.first is None:
            self.first = (np.abs(F) / self.rating).max(1)
        return F


def _init(day, schedules, screens=False):
    global DC
    A.W = A.Worker(day, schedules)
    ac = FastGrid(c118.parse_matpower(os.path.join(HERE, "dl", "case118.m")))
    ac.rate = A.W.ac.rate
    A.W.ac = ac
    DC = ScreenGrid(day) if screens else None


# ------------------------------------------------------------------ DC screens and classes
def screen_points(g, h):
    """The 15 error vectors (common factor, zones) of the DC screens at hour h."""
    hp, lam = g.high_point(h) / gd.Q99, float(c118.LAMBDA_H[h])
    P = [z * hp for z in Z_NET]
    for z in range(g.d):                                             # most likely vector with the error of one zone at 3 standard deviations
        v = np.zeros(1 + g.d)
        v[0], v[1 + z] = lam, np.sqrt(1 - lam * lam)
        P.append((Z_ZONE if z < c118.NZONE else -Z_ZONE) * v)
    return np.array(P)


def dc_task(a):
    """Largest first loading, largest and mean number of generations of trips, and largest loss over the 15 points, by family."""
    h, lo, hi = a
    g, s, lam, t0 = DC, A.W.sched[h, 0], float(c118.LAMBDA_H[h]), time.process_time()
    P = screen_points(g, h)
    U, X = np.zeros((len(P), g.udim)), np.zeros((4, hi - lo))
    U[:, 3:] = P
    load, pg0 = g.Pload[h].copy(), g.Pg0[h].copy()
    try:                                                             # losses are additional load in the DC model
        g.Pload[h], g.Pg0[h] = (1.0 + s["share"]) * load, s["pg"]
        for i in range(hi - lo):
            U[:, :3], g.first = A.W.rep[lo + i], None
            r = g.simulate(h, lam, U)
            X[:, i] = g.first.max(), r["ngen"].max(), r["ngen"].mean(), r["ens"].max()
    finally:
        g.Pload[h], g.Pg0[h] = load, pg0
    return h, lo, X, time.process_time() - t0


def classes(X, l):
    """Class of every family: number in 0 to 29 for two outages, 100 to 104 for at most one."""
    first, depth, mean, ens = X
    trip = depth > 0
    two = np.where(trip, 3 + 9 * np.digitize(depth, E_DEPTH) + 3 * np.digitize(mean, E_MEAN) + np.digitize(ens / l, E_LOSS),
                   np.digitize(first, (E_LOAD[0], E_LOAD[2])))
    one = 100 + np.where(trip, 4, np.digitize(first, E_LOAD))
    return np.where(SINGLE, one, two)


def fit_table(C, K, N):
    """Share of failures by class from the failures K (hour, family) of N equivalent direct runs at each hour."""
    T = {}
    for c in np.unique(np.concatenate([np.unique(x) for x in C])):
        k = sum(float(K[i][C[i] == c].sum()) for i in range(len(C)))
        m = sum(float(N[i] * MU[C[i] == c].sum()) for i in range(len(C)))
        T[int(c)] = (k, m, (k + B_TABLE) / (m + B_TABLE / P_TABLE))
    return T


def prior_of(C, table):
    low = min(table.values())
    return np.array([table.get(int(c), low) for c in range(105)])[C]


def mixture(pi):
    """Sampling probabilities of the families: proportional to mu sqrt(pi), with a share D_MIN of the direct distribution."""
    r = MU * np.sqrt(pi)
    q = (1.0 - D_MIN) * r / r.sum() + D_MIN * MU
    return q / q.sum()


# ------------------------------------------------------------------ AC runs
def losses(h, U, limit, full=False):
    """Larger loss of every row of U at hour h; full uses the model of verified_actions.py without the limit."""
    W = A.W
    st, (Pl, Ql, Ps), out = W.state(h, 0), W.inputs(h, U), W.g.initiating(U)[0]
    e = np.zeros(len(U))
    for i in range(len(U)):
        o = np.flatnonzero(out[i])
        e[i] = max(W.cascade(st, Pl[i], Ql[i], Ps[i], o)[:2]) if full else W.ac.loss(st, Pl[i], Ql[i], Ps[i], o, limit)
    return e


def direct_task(a):
    """Direct runs (all, or only runs with an outage); returns loss and family of the runs above the smallest threshold."""
    h, ss, n, outage = a
    rng, t0 = np.random.default_rng(ss), time.process_time()
    U = rng.standard_normal((n, A.W.g.udim))
    if outage:
        U[:, 0] = ndtri(0.5 + 0.5 * rng.random(n))
    e = losses(h, U, L_TOP)
    i = np.flatnonzero(~(e <= A.L_NEAR[0]))
    f = family_index(U[i], NL)[0] if i.size else np.zeros(0, np.int64)
    return h, n, e[i], f, time.process_time() - t0


def family_task(a):
    """Runs of the given families with new forecast errors: family and loss of every run; the loss is inf if it is above the limit."""
    h, fam, ss, limit = a
    t0 = time.process_time()
    U = np.random.default_rng(ss).standard_normal((len(fam), A.W.g.udim))
    U[:, :3] = A.W.rep[fam]
    e = losses(h, U, limit)
    return h, fam, e, time.process_time() - t0


def sample(pool, q, n, seed, limit):
    """n runs at each hour with families from q[h]; returns family, loss, and seconds by hour, in a fixed order."""
    tasks = []
    for h, sq in zip(range(24), np.random.SeedSequence(seed).spawn(24)):
        a, b = sq.spawn(2)
        f = np.random.default_rng(a).choice(NF, size=n, p=q[h])
        m = max(n // 500, 1)
        tasks += [(h, x, s, limit[h]) for x, s in zip(np.array_split(f, m), b.spawn(m))]
    res = {h: [[], [], 0.0] for h in range(24)}
    for h, f, e, s in pool.imap(family_task, tasks, chunksize=1):
        res[h][0].append(f); res[h][1].append(e); res[h][2] += s
    return {h: (np.concatenate(r[0]), np.concatenate(r[1]), r[2]) for h, r in res.items()}


def time_task(a):
    """Seconds per run of direct sampling (runs without and with an outage) and of the design at the threshold l, with runs that end above l
    and with complete runs of both collapse rules."""
    h, l, q, n, ss = a
    r1, r2 = (np.random.default_rng(s) for s in ss.spawn(2))
    U = r1.standard_normal((n[0], A.W.g.udim))
    none = A.W.g.initiating(U)[1] == 0
    V = r2.standard_normal((n[1], A.W.g.udim))
    V[:, :3] = A.W.rep[r2.choice(NF, size=n[1], p=q)]
    losses(h, U[:50], l)                                             # warm start of the caches
    t = np.zeros((2, 3))
    for j, x in enumerate((U[none], U[~none], V)):
        m = len(x) // 2
        for full, part in ((0, x[:m]), (1, x[m:]), (0, x[m:]), (1, x[:m])):      # each kind of run meets each half once first and once second
            t0 = time.process_time()
            losses(h, part, l, full=bool(full))
            t[full, j] += (time.process_time() - t0) / len(x)
    return h, t, float(none.mean())


def verify_task(a):
    """Failure indicators with and without the early end, for direct runs and for runs of the pilot distribution."""
    h, limits, q, n, ss = a
    r = np.random.default_rng(ss)
    U = r.standard_normal((sum(n), A.W.g.udim))
    U[n[0]:, :3] = A.W.rep[r.choice(NF, size=n[1], p=q)]
    e, t, bad = losses(h, U, None, full=True), [], 0
    t0 = time.process_time(); losses(h, U, None, full=True); t.append(time.process_time() - t0)
    for l in limits:
        t0 = time.process_time(); x = losses(h, U, l); t.append(time.process_time() - t0)
        bad += int(((x <= l) != (e <= l)).sum()) + int((x[x <= l] != e[x <= l]).sum())
    return h, len(U), [int((~(e <= l)).sum()) for l in limits], bad, t


# ------------------------------------------------------------------ stages
def cached(name, make, key=None):
    """Stored result of a stage; with a key, the script stops if the stored result was made with other sampling probabilities or thresholds."""
    path = os.path.join(BUILD, name + ".pkl")
    if not os.path.exists(path):
        t0 = time.time()
        gd.store(path, make() if key is None else (key, make()))
        print(f"stage {name} stored, {time.time() - t0:.0f} s", flush=True)
    r = gd.load(path)
    if key is None:
        return r
    if r[0] != key:
        raise SystemExit(f"stage {name} was stored for other sampling probabilities or thresholds; delete {path}")
    return r[1]


def schedules(day, procs):
    """Schedule without action of verified_actions.py at every hour, and the largest difference of the base-case flows between hours."""
    def make():
        with get_context("spawn").Pool(procs, A._init, (day, {})) as pool:
            s = {(h, k): v for h, k, v in pool.imap_unordered(A.schedule_task, [(h, 0) for h in range(24)])}
        g = gd.DayGrid(day)
        ptdf = transfer_factors(g)[0]
        F = np.array([ptdf @ (g.Cg.T @ s[h, 0]["pg"] - (1.0 + s[h, 0]["share"]) * g.Pload[h] + g.Psol[h]) for h in range(24)]) / g.rating
        return s, np.abs(F[:, None] - F[None]).max(-1)
    return cached(f"schedules_{day}", make)


def dc_screens(day, sch, procs):
    def make():
        X, sec = np.zeros((24, 4, NF)), np.zeros(24)
        with get_context("spawn").Pool(procs, _init, (day, sch, True)) as pool:
            for h, lo, x, s in pool.imap_unordered(dc_task, [(h, lo, min(lo + 500, NF)) for h in range(24) for lo in range(0, NF, 500)]):
                X[h, :, lo:lo + x.shape[1]] = x
                sec[h] += s
        return X, sec
    return cached(f"screens_{day}", make)


def direct_runs(name, day, sch, procs, n, outage, sq):
    """Loss and family of the failures by hour; n counts all direct runs, also if only those with an outage are run."""
    def make():
        tasks = [(j % 24, s, TASK, outage) for j, s in enumerate(sq.spawn(24 * (n // TASK)))]
        res = {h: dict(n=0, e=[], fam=[], sec=0.0) for h in range(24)}
        with get_context("spawn").Pool(procs, _init, (day, sch)) as pool:
            for h, m, e, f, s in pool.imap(direct_task, tasks, chunksize=1):
                r = res[h]
                r["n"] += 2 * m if outage else m
                r["e"].append(e); r["fam"].append(f); r["sec"] += s
        for r in res.values():
            r["e"], r["fam"] = np.concatenate(r["e"]), np.concatenate(r["fam"])
        return res
    return cached(name, make)


def reference(day, sch, procs, n=None):
    """Direct failures: days 1 and 2 from runs with an outage, day 3 from verified_actions.py, day 4 from all direct runs."""
    if day == 3:
        base = gd.load(os.path.join(HERE, "build", "day_ac", "base.pkl"))
        return {h: dict(n=base[h, 0]["n"], e=np.maximum(base[h, 0]["u"], base[h, 0]["l"]), fam=base[h, 0]["fam"]) for h in range(24)}
    if day in DESIGN_DAYS:
        return direct_runs(f"fit_{day}", day, sch, procs, N_FIT, True, np.random.SeedSequence(SEED_FIT + day))
    return direct_runs("direct", day, sch, procs, n or N_DIRECT, False, np.random.SeedSequence(SEEDS["direct"]))


def thresholds(ref):
    """Threshold of every hour whose direct risk is nearest to 1e-4, and the number of failures of every family above it."""
    L, K, N = np.zeros(24), np.zeros((24, NF)), np.zeros(24)
    for h in range(24):
        r = ref[h]
        p = np.array([(~(r["e"] <= l)).sum() for l in A.L_NEAR]) / r["n"]
        L[h] = A.L_NEAR[np.argmin(np.abs(np.log(np.maximum(p, 0.5 / r["n"]) / A.EPS)))]
        K[h], N[h] = np.bincount(r["fam"][~(r["e"] <= L[h])], minlength=NF), r["n"]
    return L, K, N


def implied(q, K, n):
    """Main runs for a 10% coefficient of variation from the direct failures K by family."""
    p = K.sum() / n
    return 100 * ((MU / q * K).sum() / n - p * p) / p ** 2


def update(prior, pilot, L, D):
    """Failure share of every family after the pilots of all hours whose base-case flows differ by at most FLOW_DIST."""
    pi = np.zeros((24, NF))
    for h in range(24):
        n, k = np.zeros(NF), np.zeros(NF)
        for s in np.flatnonzero(D[h] <= FLOW_DIST):
            f, e = pilot[s][:2]
            n += np.bincount(f, minlength=NF)
            k += np.bincount(f[~(e <= L[h])], minlength=NF)
        pi[h] = (k + A_POST) / (n + A_POST / prior[h])
    return pi


def upper(k, n, level=0.95):
    return stats.beta.ppf(level, k + 1, n - k)


# ------------------------------------------------------------------ fit of the table on the design days
def fit(procs):
    """Data of the design days, the table of failure shares, and the gains that it implies without any AC run."""
    C, K, N, D0 = {}, {}, {}, {}
    for d in DESIGN_DAYS:
        sch, _ = schedules(d, procs)
        X, _ = dc_screens(d, sch, procs)
        L, K[d], N[d] = thresholds(reference(d, sch, procs))
        C[d] = [classes(X[h], L[h]) for h in range(24)]
        p = K[d].sum(1) / N[d]
        D0[d] = np.where(p >= A.P_LOW, 100 * (1 - p) / np.maximum(p, 1e-12), 0.0)
        print(f"day {d}: {N[d][0]:.0f} direct runs (or their equivalent) at each hour, {int(K[d].sum())} failures at the thresholds {L.astype(int).tolist()}; "
              f"{(p < A.P_LOW).sum()} hours with a risk below {A.P_LOW:g}", flush=True)
    data = lambda days: fit_table(sum((C[d] for d in days), []), sum((list(K[d]) for d in days), []), sum((list(N[d]) for d in days), []))
    T = data(DESIGN_DAYS)
    fam = sum((C[d] for d in DESIGN_DAYS), [])
    print("class, families at one hour (mean), failures, expected number of runs, share")
    for c, (k, m, s) in T.items():
        print(f"  {c:3d}  {np.mean([(x == c).sum() for x in fam]):8.1f}  {k:5.0f}  {m:10.0f}  {s:.2e}")
    print("PRIOR = {" + ", ".join(f"{c}: {s:.2e}" for c, (_, _, s) in T.items()) + "}")
    for name, table in [("preset table", PRIOR)] * bool(PRIOR) + [("all design days", {c: v[2] for c, v in T.items()})] + [
            (f"all design days except day {d}", {c: v[2] for c, v in data([x for x in DESIGN_DAYS if x != d]).items()}) for d in DESIGN_DAYS]:
        print(f"gain without any AC run, {name}: " + ", ".join(
            f"day {d} {D0[d].sum() / sum(implied(mixture(prior_of(C[d][h], table)), K[d][h], N[d][h]) for h in range(24) if D0[d][h] > 0):.1f}" for d in DESIGN_DAYS))


# ------------------------------------------------------------------ verification of the early end on a design day
def verify(procs):
    day = 3
    sch, _ = schedules(day, procs)
    X, _ = dc_screens(day, sch, procs)
    L = thresholds(reference(day, sch, procs))[0]
    jobs = [(h, (float(L[h]), 500.0, L_TOP), mixture(prior_of(classes(X[h], L[h]), PRIOR)), N_VERIFY, s)
            for h, s in zip(range(24), np.random.SeedSequence(SEEDS["verify"]).spawn(24))]
    with get_context("spawn").Pool(procs, _init, (day, sch)) as pool:
        R = pool.map(verify_task, jobs, chunksize=1)
    n, t = sum(r[1] for r in R), np.sum([r[4] for r in R], 0)
    k = np.sum([r[2] for r in R], 0)
    print(f"early end, day {day}: {n} runs ({N_VERIFY[0]} direct runs and {N_VERIFY[1]} runs of the pilot distribution at each hour); failures above the threshold of "
          f"the hour, 500 MWh, and 4,000 MWh {k.tolist()}; indicators or losses that differ {sum(r[3] for r in R)}; seconds: complete runs {t[0]:.1f}, with the early end {t[1]:.1f}, "
          f"{t[2]:.1f}, {t[3]:.1f}", flush=True)


# ------------------------------------------------------------------ the design on one day
def design_day(day, procs, quick):
    say = lambda t: print(t, flush=True)
    test = day == TEST_DAY
    n_main, tag = (N_MAIN if test else N_TRIAL), f"{day}{'_quick' if quick else ''}"
    if quick:
        n_main = 5000
    n_time = (500, 100) if quick else N_TIME
    say("=" * 100)
    say(f"Day {day} ({'TEST DAY' if test else 'design day: no number below is a result'}); {N_PILOT} pilot runs and {n_main} main runs at each hour")
    sch, D = schedules(day, procs)
    say(f"schedules: units by hour {[sch[h, 0]['units'] for h in range(24)]}; largest base-case loading {max(sch[h, 0]['first'] for h in range(24)):.2f}; shed load in a base case "
        f"{max(sch[h, 0]['ens'] for h in range(24)):.1f} MW; largest excess over a post-outage limit {max(sch[h, 0]['over'] for h in range(24)):.1f} MW; losses covered to "
        f"{max(abs(sch[h, 0]['gap']) for h in range(24)):.2f} MW; hours that share their pilots, by hour {[int((D[h] <= FLOW_DIST).sum()) for h in range(24)]}")
    X, dc_sec = dc_screens(day, sch, procs)
    ref = reference(day, sch, procs)
    L, K, N = thresholds(ref)
    C = [classes(X[h], L[h]) for h in range(24)]
    prior = np.array([prior_of(C[h], PRIOR) for h in range(24)])
    with get_context("spawn").Pool(procs, _init, (day, sch)) as pool:
        pilot = cached(f"pilot_{tag}", lambda: sample(pool, [mixture(prior[h]) for h in range(24)], N_PILOT, [SEEDS["pilot"], day], [L_TOP] * 24))
        pi = update(prior, pilot, L, D)
        q = np.array([mixture(pi[h]) for h in range(24)])
        key = zlib.crc32(q.tobytes() + L.tobytes())
        main = cached(f"main_{tag}", lambda: sample(pool, q, n_main, [SEEDS["main"], day], L), key)
        tim = cached(f"time_{tag}", lambda: {h: (t, s) for h, t, s in pool.imap_unordered(
            time_task, [(h, L[h], q[h], n_time, s) for h, s in zip(range(24), np.random.SeedSequence([SEEDS["time"], day]).spawn(24))])}, key) if quick or day in (3, TEST_DAY) else None
        old = cached(f"old_{tag}", lambda: old_design(pool, L), key) if day in (3, TEST_DAY) and not quick else None
    tables(day, L, K, N, X, C, prior, q, pilot, main, tim, old, dc_sec, n_main, say)


def old_design(pool, L):
    """Screens and pilots of the design of verified_actions.py (both models), with its functions."""
    S = {h: (np.zeros((2, 2, NF)), np.zeros((2, NF)), np.zeros(2)) for h in range(24)}
    for h, _, lo, e, m, s in pool.imap_unordered(A.screen_task, [(h, 0, lo, min(lo + 500, NF)) for h in range(24) for lo in range(0, NF, 500)]):
        S[h][0][:, :, lo:lo + e.shape[2]], S[h][1][:, lo:lo + e.shape[2]] = e, m
        S[h][2][:] += s
    jobs = []
    for h, sq in zip(range(24), np.random.SeedSequence(SEEDS["old"]).spawn(24)):
        jobs += [(h, 0, L[h], A.groups(S[h][0][m], S[h][1][m], L[h]), ss) for m, ss in zip((0, 1), sq.spawn(2))]
    R = pool.map(A.pilot_task, jobs, chunksize=1)
    return {h: [(jobs[2 * h + m][3].astype(np.int8), R[2 * h + m][2], R[2 * h + m][3], R[2 * h + m][4], int((S[h][0][1, 1] >= gd.KAPPA * L[h]).sum()), S[h][2])
                for m in (0, 1)] for h in range(24)}


def tables(day, L, K, N, X, C, prior, q, pilot, main, tim, old, dc_sec, n_main, say):
    H = range(24)
    k, p = K.sum(1), K.sum(1) / N
    use = [h for h in H if p[h] >= A.P_LOW]
    say(f"direct reference: {N[0]:.0f} runs at each hour; hours left out since their direct risk is below {A.P_LOW:g}: {[h for h in H if h not in use]}; failures without an initiating "
        f"outage {int(K[:, 0].sum())} of {int(k.sum())}")
    say("hour, threshold (MWh), failures, direct risk [95% interval]; estimate of the design [95% interval], its failures, difference in standard errors; runs for a 10% coefficient of "
        "variation: direct, main stage of the design from its own runs, and implied by the direct failures")
    W, est, var, own, imp, z, hit, rows = {}, np.zeros(24), np.zeros(24), np.full(24, np.nan), np.full(24, np.nan), np.full(24, np.nan), 0, []
    direct = np.array([100 * (1 - p[h]) / p[h] if h in use else np.nan for h in H])
    for h in H:
        f, e, _ = main[h]
        bad = ~(e <= L[h])
        W[h] = MU[f[bad]] / q[h][f[bad]]
        est[h] = W[h].sum() / n_main
        var[h] = (W[h] ** 2).sum() / n_main - est[h] ** 2
        lo, hi = A.interval(int(k[h]), int(N[h]))
        se = np.sqrt(var[h] / n_main)
        z[h] = (est[h] - p[h]) / np.sqrt(var[h] / n_main + p[h] * (1 - p[h]) / N[h]) if k[h] else np.nan
        t = f"  {h:2d} h  {L[h]:4.0f}  {int(k[h]):4d}  {p[h]:.2e} [{lo:.2e}, {hi:.2e}]; {est[h]:.3e} [{est[h] - 1.96 * se:.3e}, {est[h] + 1.96 * se:.3e}], {W[h].size:5d}, {z[h]:+.2f}"
        if h in use:
            own[h], imp[h] = 100 * var[h] / est[h] ** 2, implied(q[h], K[h], N[h])
            t += f"; {direct[h]:.2e}, {own[h]:.2e}, {imp[h]:.2e}; gain of the hour {direct[h] / (own[h] + N_PILOT):.0f}"
        say(t)
        rows.append([h, L[h], p[h], lo, hi, est[h], est[h] - 1.96 * se, est[h] + 1.96 * se, direct[h], own[h] + N_PILOT, imp[h] + N_PILOT])
    zz = z[np.isfinite(z)]
    say(f"differences between the two estimates: within 1.96 standard errors at {(np.abs(zz) < 1.96).sum()} of {zz.size} hours, sum of squares {np.sum(zz ** 2):.1f} "
        f"(p-value {stats.chi2.sf(np.sum(zz ** 2), zz.size):.2f}); sum of the risks {est.sum():.4e} and {p.sum():.4e}, ratio {est.sum() / p.sum():.3f}, difference "
        f"{(est.sum() - p.sum()) / np.sqrt((var / n_main).sum() + (p * (1 - p) / N).sum()):+.2f} standard errors; largest weight of a failure {max(w.max() for w in W.values() if w.size):.2f} (bound "
        f"{1 / D_MIN:.0f}), coefficient of variation of the estimates {100 * np.nanmin(np.sqrt(own / 100 / n_main)):.1f}% to {100 * np.nanmax(np.sqrt(own / 100 / n_main)):.1f}%")
    # main result
    n_pilot = 24 * N_PILOT                                           # the pilots of the hours that are left out are charged too
    D, M, I = np.nansum(direct), np.nansum(own), np.nansum(imp)
    rng, g = np.random.default_rng([SEEDS["boot"], day]), np.zeros((N_BOOT, 2))
    for b in range(N_BOOT):                                          # direct failures and main runs are resampled, the pilots are kept
        d = m = 0.0
        for h in use:
            pb = max(rng.binomial(int(N[h]), p[h]), 1) / N[h]
            d += 100 * (1 - pb) / pb
            w = W[h][rng.integers(0, W[h].size, rng.binomial(n_main, W[h].size / n_main))]
            m += 100 * ((w ** 2).sum() * n_main / w.sum() ** 2 - 1.0)
        g[b] = d / (m + n_pilot), m
    ratio, spread = D / (M + n_pilot), 1.96 * np.log(g).std(0)        # intervals that are symmetric on a logarithmic scale
    say("-" * 100)
    say(f"MAIN RESULT: AC runs for a 10% coefficient of variation at each of {len(use)} hours: direct {D:.3e}; design {M + n_pilot:.3e} (pilots of all 24 hours {n_pilot}, main stage {M:.3e} "
        f"[{M * np.exp(-spread[1]):.3e}, {M * np.exp(spread[1]):.3e}]); ratio {ratio:.1f} [{ratio * np.exp(-spread[0]):.1f}, {ratio * np.exp(spread[0]):.1f}]")
    say(f"by hour, with the pilot of the hour: ratio {np.nanmin(direct / (own + N_PILOT)):.0f} to {np.nanmax(direct / (own + N_PILOT)):.0f}, median {np.nanmedian(direct / (own + N_PILOT)):.0f}")
    rng, g = np.random.default_rng([SEEDS["boot"], day, 1]), np.zeros(N_BOOT)
    for b in range(N_BOOT):                                          # Poisson resamples of the direct failures by family
        d = m = 0.0
        for h in use:
            j = np.flatnonzero(K[h])
            x = rng.poisson(K[h][j]).astype(float)
            pb = max(x.sum(), 1.0) / N[h]
            d += 100 * (1 - pb) / pb
            m += 100 * ((MU[j] / q[h][j] * x).sum() / N[h] - pb * pb) / pb ** 2
        g[b] = d / (m + n_pilot)
    r_imp, w = D / (I + n_pilot), np.exp(1.96 * np.log(g).std())
    say(f"implied by the direct failures: main stage {I:.3e}, ratio {r_imp:.1f} [{r_imp / w:.1f}, {r_imp * w:.1f}] (bootstrap of the direct failures), by hour {np.nanmin(direct / (imp + N_PILOT)):.0f} to "
        f"{np.nanmax(direct / (imp + N_PILOT)):.0f}; without any pilot (prior table alone) ratio {D / sum(implied(mixture(prior[h]), K[h], N[h]) for h in use):.1f}")
    for m, name in zip(N_TABLE, ("as made", "with the omitted runs without an outage, the footing of direct sampling")):
        say(f"AC runs of the design days behind the table (not counted above), {name}: {m:.3e}; ratio if they were charged to this one day {D / (M + n_pilot + m):.2f}; the design with its table "
            f"needs fewer runs than direct sampling after {m / (D - M - n_pilot):.2f} such days")
    cost = {}                                                        # classes that cause most of the implied main stage
    for h in use:
        for c in np.unique(C[h][K[h] > 0]):
            j = C[h] == c
            a = cost.setdefault(int(c), [0.0, 0.0])
            a[0] += 100 * (MU[j] / q[h][j] * K[h][j]).sum() / N[h] / p[h] ** 2
            a[1] += K[h][j].sum()
    tot = np.sum(list(cost.values()), 0)
    say("classes with the largest shares of the implied main stage (share of the runs, share of the direct failures): " + ", ".join(
        f"{c}: {100 * a[0] / tot[0]:.1f}%, {100 * a[1] / tot[1]:.1f}%" for c, a in sorted(cost.items(), key=lambda t: -t[1][0])[:6]))
    out = np.array([100 * (1 - 2 * p[h]) / (2 * p[h]) if h in use else np.nan for h in H])
    say(f"against direct sampling that omits the runs without an initiating outage: {np.nansum(out):.3e} runs, ratio {np.nansum(out) / (M + n_pilot):.1f}")
    # families without any sign
    none = X[:, 0] < NO_SIGN
    say(f"families without any sign (largest DC loading below {NO_SIGN} at all points): {none.sum(1).min()} to {none.sum(1).max()} of {NF} by hour")
    for name, cond in ((f"largest DC loading below {NO_SIGN}", none), ("no trip in any DC screen", X[:, 1] == 0)):
        a, n = int(sum(K[h][cond[h]].sum() for h in use)), int(sum(k[h] for h in use))
        s = [(W[h], cond[h][main[h][0][~(main[h][1] <= L[h])]]) for h in use]
        say(f"  {name}: {a} of {n} direct failures, {100 * a / n:.3f}%, one-sided 95% upper limit {100 * upper(a, n):.3f}%; in the main stage {sum(int(c.sum()) for _, c in s)} of "
            f"{sum(c.size for _, c in s)} failures, share of the risk {100 * np.mean([w[c].sum() / w.sum() for w, c in s]):.3f}%")
    a, n = int(sum(K[h][none[h]].sum() for h in use)), int(sum(k[h] for h in use))
    extra = sum(100 * (upper(a, n) - a / n) / (D_MIN * p[h]) for h in use)
    say(f"  ratio if this share were at its upper limit at every hour and all these failures had the largest weight: {D / (M + n_pilot + extra):.1f}")
    # processor time
    if tim:
        T, s0 = np.array([tim[h][0] for h in H]), np.array([tim[h][1] for h in H])
        dc, pil = dc_sec.sum() / 3600, sum(pilot[h][2] for h in H) / 3600
        for full, name in ((0, "runs that end above the threshold"), (1, "complete runs with both collapse rules")):
            td = s0 * T[:, full, 0] + (1 - s0) * T[:, full, 1]
            hd, ho, hm = (np.nansum(x) / 3600 for x in (direct * td, out * T[:, full, 1], own * T[:, full, 2]))
            say(f"processor time, {name}: a direct run {1e3 * td.mean():.2f} ms ({1e3 * T[:, full, 0].mean():.2f} without and {1e3 * T[:, full, 1].mean():.2f} with an outage), a main run of the design "
                f"{1e3 * T[:, full, 2].mean():.2f} ms; core-hours for the day: direct {hd:.2f}, without the runs without an outage {ho:.2f}; design {hm + dc + pil:.2f} (DC screens {dc:.2f}, pilots {pil:.2f}, "
                f"main stage {hm:.2f}); ratios {hd / (hm + dc + pil):.1f} and {ho / (hm + dc + pil):.1f}")
    say(f"the main stage as run: {sum(main[h][2] for h in H) / 3600:.2f} core-hours, {1e3 * sum(main[h][2] for h in H) / (24 * n_main):.2f} ms a run")
    if old:
        for m, name in enumerate(("DC", "AC")):
            r = t = 0.0
            for h in use:
                G, x, s_p, s_r, n_med, s_scr = old[h][m]
                f = np.repeat(np.arange(NF), K[h].astype(int))
                n = A.implied(MU, G.astype(int), x, f, N[h])
                c = gd.M_PILOT * int(sum((G == j).any() for j in range(gd.NT)))
                r += n + (NF + n_med if m else 0)
                t += s_scr[m] + s_p + (n - c) * s_r
            G = [old[h][m][0] for h in H]
            say(f"design of verified_actions.py with {name} screens, implied by the direct failures: {r:.3e} AC runs, ratio {D / r:.1f}; failures from its group rest "
                f"{int(sum(K[h][G[h] == gd.REST].sum() for h in use))} of {n_fail(K, use)}; {t / 3600:.2f} core-hours with complete runs")
    if day == TEST_DAY and n_main == N_MAIN:
        gd.write_table(folders.table("ac_model_studies", "day_ac_design.dat"), ["h", "threshold", "direct", "direct_lo", "direct_hi", "design", "design_lo", "design_hi", "runs_direct", "runs_design",
                                                                   "runs_design_implied"], rows)


def n_fail(K, use):
    return int(sum(K[h].sum() for h in use))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=11)
    ap.add_argument("--stage", default="day", choices=["fit", "verify", "day"])
    ap.add_argument("--day", type=int, default=TEST_DAY, choices=[1, 2, 3, 4])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(BUILD, exist_ok=True)
    t0 = time.time()
    if a.quick and a.day == TEST_DAY:
        ap.error("--quick runs on the design days only")
    if a.stage == "fit":
        fit(a.procs)
    elif a.stage == "verify":
        verify(a.procs)
    else:
        design_day(a.day, a.procs, a.quick)
    print(f"elapsed {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
