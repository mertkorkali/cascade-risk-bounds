#!/usr/bin/env python3
"""A blind test of a two-variable model of the hourly cascade risk on new seasons (IEEE 118-bus system, AC model).

Run:   python3 -I ac_model_studies/stress_variables/stress_variables_new_seasons.py --data test [--procs 30] [--out FOLDER]       (the test)
       python3 -I ac_model_studies/stress_variables/stress_variables_new_seasons.py --data functional --runs 5000                (functional test on old winter days)
       python3 -I ac_model_studies/stress_variables/stress_variables_new_seasons.py --data old                                   (the old hours alone, no run)
With --no_runs, the first two stop when the predictions are stored, before the first run. The root of the repository follows from the place of this file or from
--root. The script needs dl/case118.m and the stored stages of stress_variables_by_season.py (P below) and voltage_margin.py (VM below) in
build/stress_variables/ and build/voltage_margin/, which it compares with the sha256 values in its code. It prints every number and writes only into FOLDER
(default build/stress_variables_new_seasons/<data>/), where it stores the result of every stage and the runs of every day. The same command goes on after an
interruption, with the same random numbers. This file must not change while it runs. numpy and scipy only.

Question. The hypothesis is that, given the family of the initiating event, the hour and the season affect the risk that the energy not served (ENS) exceeds a
threshold only through a few physical stress variables and not through clock time. Here the variables are net load and the voltage-stability margin M_V. A
regression on these two is fitted on the 192 old hours of P and predicts the risk of the hours of new seasons. At how many of these hours does the direct risk
lie within a factor of 1.5 of the prediction, and at how many more than with net load alone and with clock time?

Set on December 14, 2026, before any cascade run of a new day. What was known before:
  - All results of P and VM on the old hours (four seasons, a weekday and a weekend day each, 40,000 runs for each hour and family, every season predicted from
    the other three). Over both families these are 384 cases. Losses above 100 MWh lay within a factor of 1.5 of the prediction in 361 cases with net load and
    M_V, 330 with net load, reserve margin, and U95, 328 with net load alone, and 258 with clock time. Losses above the second threshold (below) lay within a
    factor of 2 in 222, 191, 171, and 175 cases.
  - These counts are not blind, since the direct risks of the old hours had been read before M_V was studied. By the rule of VM, which asked for a gain of 20 of
    192 hours in a case, M_V had no clear effect in any of its four cases. This test asks the question again on new seasons, with the model that was already
    chosen.
  - The independent verification of VM found that the penalty of its regression only lowered the number of hours within the factor. The main model below
    therefore has almost none, as net load alone has none either. This had been set before the following counts of it were known. With the functions of this
    program (--data old), it lies within a factor of 1.5 in 366 of the 384 old cases at 100 MWh and within a factor of 2 in 233 at the second threshold. Net
    load, reserve margin, and U95 with almost no penalty reach 326 and 194.
  - The old hours were looked at once more on the day of this design, with regressions on hourly counts. For the larger losses, net load and M_V alone did as
    well as any form with further variables. A third variable, the share of first trips below, added 6 of 384 cases at 100 MWh there. In the regression of this
    program, it adds 2 (368) and loses 9 at the second threshold (224). The main model stays the one with two variables.
  - For the new days, the dispatch, the AC base cases, the margins, the shares of first trips, and the predictions had been computed when this program was
    stored. They are the inputs and the results of the prediction and need no cascade. No cascade had been run on a new day.

New days (main part). Four groups with a weekday and a weekend day each, 192 hours. The hourly load shapes are those of P, in percent of the daily peak, and a
weekend peak is the weekend factor times the weekday peak, which is relative to the annual peak. The solar output is the squared cosine of P between sunrise and
sunset, with an amplitude relative to the noon output of day 1, as there. The standard deviations are those of the zonal errors of load and solar output. The
units out give neither active power nor voltage support.
    group         shapes   weekday peak   weekend factor   sunrise, sunset, amplitude   standard deviations   units out (buses)
    cold          winter   0.95           0.94             7.0 h, 17.0 h, 0.8           0.030, 0.25           none
    early spring  mild     0.90           0.94             6.3 h, 17.9 h, 0.8           0.035, 0.15           65, 25
    hot           summer   0.99           0.90             5.0 h, 19.0 h, 1.2           0.025, 0.15           none
    late fall     mild     0.93           0.94             6.6 h, 17.2 h, 0.7           0.030, 0.20           61, 59
  The old seasons with the same load shapes have other peaks, a weekend factor of 0.92, other solar output, and other standard deviations. The units out there
  are those at buses 26 and 80 (spring) and 10 and 100 (fall). A value was to be changed only if an hour had no dispatch, or an AC base case without a solution
  or with load shedding. This occurred at no hour. One value was changed for another reason, the units out in late fall. All new hours lie in the range of the
  old ones in net load and in M_V, and 16 of the 192 lie outside the convex hull of the old hours in the logarithms of both.
  The units out in late fall had first been those at buses 66 and 59. The dispatch limits active flows only. With the unit at bus 66 out, branch 65-66 carries
  88 to 95 Mvar next to its active flow, and its loading in the AC base case is 0.95 to 1.03 of its trip threshold over the 48 hours, above 1 at 18 of them.
  The largest loading of any branch at an old hour is 0.93. Power flows at 2,400 sampled inputs without an outage had a loading above 1 in 48% of them (at most
  1.2% on an old day). The model opens such a branch without any other cause. Such an hour is no valid operating point, and one line outage would mean at least
  two there. The rule for a change should have named this case as well. The unit at bus 61 therefore took the place of that at bus 66. The largest loading of
  the base cases is now 0.64 to 0.81, and none of 4,800 sampled inputs has a loading above 1 before an outage. The change was decided on December 14, 2026, at
  10:46 CST, before any cascade run of a new hour. Base cases, margins, and predictions were known for both choices then, but no risk of a new hour.
Data centers (second part). 48 further hours, reported separately, with a load pattern that the old hours do not have. The present loads have the summer shapes
with a weekday peak of 0.90 and a weekend factor of 0.92. Sunrise is at 5.0 h, sunset at 19.0 h, and the amplitude 1.2. The standard deviations are 0.025 and
0.15, and no unit is out. Two flat loads of 100 MW each at buses 5 and 94 are added, with a power factor of 0.98 and without a forecast error. The two buses
have the strongest branches among the 138-kV buses without a unit and with at least five branches, measured by the sum of the trip thresholds of their branches
without the largest one (983 and 781 MVA). At all 48 hours, the dispatch with them keeps every limit, the base case sheds no load, and its lowest voltage (0.946
p.u.) and largest loading (0.89) lie in the range of the old hours. The two buses were chosen from the dispatch and the AC base cases only, which were computed
for 66 pairs of 12 buses. Ten of the 48 hours have a larger M_V than any old hour (up to 183% against 167% of the load), and none lies outside the old range in
net load.
First choice of units (third part, information only). The two days of late fall with the units at buses 66 and 59 out, as first set, so that the effect of the
change is visible. These 48 hours are reported under a name of their own and enter neither a rule nor a count of the main part.
Schedule, families of initiating events, AC model, and runs are those of P: the schedule without action of verified_actions.py, one or two line outages uniform
over the branches, the larger loss of the two collapse rules, and 40,000 runs for each hour and family.

Variables. Net load of a run with its losses, divided by the nominal load of 4,242 MW, as in P. M_V of a run as in VM, from the mean of the five smallest
margins over the 177 single branch outages that do not split the network, computed for the forecast of the hour.
Models. All regressions are fitted on the single runs of the 192 old hours with the function fit of P, unchanged (Poisson likelihood, log link). The prediction
for an hour is the mean over its sampled inputs. Fits and predictions are stored before the first run of a new hour, from the same random numbers that its runs
use later. No run of a new hour enters a fit.
  Main model. Log net load and log M_V, with almost no penalty (kind "free" of P). For a run, Pr(ENS > l | family) = exp(a) (net load)^b (M_V)^c.
  Compared with it. Net load alone; net load, reserve margin, and U95 (the full model of P) with almost no penalty and with the penalty of P; clock time (mean
    risk of the eight old days at the same hour of the day); one pooled value (mean risk of the old hours).
  As information. The main model with the penalty of VM, and a model with a third variable, the logarithm of the share of first trips. This is the share of the
    initiating outages of the family after which a further branch lies above its trip threshold in the DC model, as a mean over 200 sampled inputs of the hour.
    An outage that splits the network counts as one without a first trip.
Cases. For both families, losses above 100 MWh (factor of 1.5), above the second threshold (factor of 2), and, as information, above 500 MWh (factor of 2). The
second threshold is the one among 100, 150, ..., 4,000 MWh at which the median risk of the 192 old hours is nearest to 1e-3 on a logarithmic scale, one value
for each family. These are 350 MWh after one outage and 950 MWh after two.

Outcome, set in advance. A case is an hour and a family. It lies within a factor if neither the ratio of the direct risk to the prediction nor its inverse
exceeds the factor. A ratio of exactly the factor counts as within it. An hour without a failure in its runs has an infinite factor and counts as outside, also
where less than one failure was expected.
  (a) Losses above 100 MWh, 384 cases of the main part. "The model carries over to new seasons" if at least 90% of the cases (346) lie within a factor of 1.5,
      "in part" from 80% (308) on, and "does not carry over" below.
  (b) The same cases. "The voltage margin adds to net load" if the main model has at least 20 cases more within the factor than net load alone. It "harms" with
      20 or more fewer. Otherwise it "has no clear effect". "The physical variables replace the clock" if the main model has at least 20 cases more than clock
      time. With 20 or more fewer, "clock time predicts better", and otherwise there is no clear difference.
  (c) Losses above the second threshold. The model "holds for larger losses" if at least 80% of the 384 cases (308) lie within a factor of 2, "in part" from 50%
      (192) on, and "does not hold" below.
  (d) Second part. The same counts for its 96 cases, without a decision.
The line SUMMARY gives the counts of (a) to (c) for the main part, and then without the 96 cases of late fall, as information. The counts for the 96 cases of the
third part are also information only.
Printed for every family, case, and model are the number of hours within the factor, in all and by group, and the number expected if the prediction were exact
and only the sampling error of the direct risk remained; the hours at which the exact 95% interval of the direct risk, divided by the prediction, lies wholly
inside the band, wholly outside it, or neither (undecided); the number of hours outside the factor at which the direct risk lies above and below the prediction;
the median and the largest factor; and the share of the variance of the log risk that the prediction explains (an hour without a failure counts with half a
failure). The exact 95% interval of a share of cases treats the cases as independent draws. They are not, since the hours of a day depend on each other and the
two families share loads, solar output, and outages, so this interval is too narrow. As information, the 95% range of the two differences of (b) is given when
the failures of every hour are drawn anew from a Poisson distribution with the observed number as its mean.

Limits. The models are prototypes that have not been compared with real cascades. The risks are conditional on one or two line outages and are no rates of real
blackouts. M_V comes from the same AC model as the risks. The new days are preset and not drawn from a distribution of days, so the shares hold for these days
only. They differ from the old ones in level, solar output, forecast errors, and units on maintenance, but not in the load shapes, and all loads of the main
part change in proportion. Net load is therefore a stronger single predictor here than in a real system. Inertia and short-circuit ratios are missing, and the
network is the same. An outcome in favor of the model does not prove the hypothesis, since it shows only that these two variables suffice for such days. A
log-linear model cannot represent the step at a forecast load of 0.5435 of the annual peak, below which the outage of branch 68-116 disconnects less than 100
MWh (see P). Four hours of the main part, nine of the second part, and one of the third have a forecast below it.
Seeds: 20261861, 20261862, and 20261865 (runs of the three parts), 20261863 (inputs for the shares of first trips), and 20261864 (redrawn failures). The
functional test and --data old use these plus 9,000,000.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, copy, hashlib, argparse
HERE = (os.path.abspath(sys.argv[sys.argv.index("--root") + 1]) if "--root" in sys.argv[:-1]
        else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))          # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
from scipy import stats
from scipy.spatial import Delaunay
import verified_actions as A
import stratified_sampling_day as gd
import stress_variables_by_season as P
import voltage_margin as VM

# ------------------------------------------------------------------ days of the test (stated in the docstring)
# group: load shapes of P, weekday peak, weekend factor, sun (rise, set, amplitude), standard deviations (load, solar), units out
NEW = {"cold": ("winter", 0.95, 0.94, (7.0, 17.0, 0.8), (0.030, 0.25), ()),
       "early spring": ("mild", 0.90, 0.94, (6.3, 17.9, 0.8), (0.035, 0.15), (65, 25)),
       "hot": ("summer", 0.99, 0.90, (5.0, 19.0, 1.2), (0.025, 0.15), ()),
       "late fall": ("mild", 0.93, 0.94, (6.6, 17.2, 0.7), (0.030, 0.20), (61, 59))}
CENTERS = {"data centers": ("summer", 0.90, 0.92, (5.0, 19.0, 1.2), (0.025, 0.15), ())}
CENTER_LOADS, POWER_FACTOR = {5: 100.0, 94: 100.0}, 0.98                             # bus: MW without a forecast error
FIRST_CHOICE = {"late fall, first choice": (*NEW["late fall"][:5], (66, 59))}        # units out as first set, information only
MAIN, SECOND, THIRD = "main part", "second part", "first choice of units"

# ------------------------------------------------------------------ preset values of the models and of the outcome (stated in the docstring)
MV, MV_P = "net load and M_V (main model)", "the same, penalty of VM"
NET, FULL, FULL_P = "net load alone", "net load, reserve margin, U95", "the same, penalty of P"
CLOCK, POOLED, TRIPS = "clock time", "one pooled value", "net load, first trips, M_V"
# columns of the regression (forms of VM, or with the share of first trips) and penalty (kinds of P: "free" almost none, "full" that of P and VM)
MODELS = {MV: (VM.FORMS[VM.CHOSEN], "free"), MV_P: (VM.FORMS[VM.CHOSEN], "full"), NET: (VM.BASE[VM.NET], "free"),
          FULL: (VM.BASE[VM.FORMER], "free"), FULL_P: (VM.BASE[VM.FORMER], "full"), TRIPS: ("trips", "free")}
CASES = {"100 MWh": 1.5, "second threshold": 2.0, "500 MWh": 2.0}                    # losses above, and the factor of the case
BANDS = (1.5, 2.0)
CARRIES, IN_PART = 0.90, 0.80                                                        # (a) shares of the cases at 100 MWh
MORE = 20                                                                            # (b) cases that count as an effect
HOLDS, HALF = 0.80, 0.50                                                             # (c) shares of the cases at the second threshold
N_RUNS, BLOCK, N_TRIPS, DRAWS = P.N_AC, P.TASK_AC, 200, 10000
SEED = {MAIN: 20261861, SECOND: 20261862, THIRD: 20261865, "trips": 20261863, "redrawn": 20261864}
DESIGN = 9000000                                                                     # added to every seed outside the test
INPUTS = {"dl/case118.m": "bc2e6f22b4b9e776572885ee4b50e4f4ab2ee0c5577e9126e86d906f14c4b5f7",
          "build/stress_variables/schedules.pkl": "423fa03a60dc50b93a3d626e5c6de59fb0952ef956be90ac63a4f9c871b135b5",
          "build/stress_variables/ac_winter_weekday.pkl": "4f6cee84f68e02956c1a4580e89ab05aa9087b0993900ca42529b560bbf15e7e",
          "build/stress_variables/ac_winter_weekend.pkl": "f76d7528d2ee83480d9b636b02aa00c8c3fd4a079341766aeef8cfcb23e5399b",
          "build/stress_variables/ac_spring_weekday.pkl": "e5f7ccd551eb01f731cdf28eed99de7606803b4ba30e281b1361482f40fbda3d",
          "build/stress_variables/ac_spring_weekend.pkl": "e449124621e365d2403c3b8d33027ad1fb0fb7403a287a50f80d11bb827e0a1a",
          "build/stress_variables/ac_summer_weekday.pkl": "aa3835032f17efe72b40a03ba17eea71647872e2570a050c517b96d285fc3f94",
          "build/stress_variables/ac_summer_weekend.pkl": "f85d4baf3ad54d2614d048aef9bc09c4623b5b3f8bd1ef50cc0aa01bd19f2582",
          "build/stress_variables/ac_fall_weekday.pkl": "e5a10b8549ac4b69f4d87ce91b55f713f1d2aef248eb51ce801d6bd22e999945",
          "build/stress_variables/ac_fall_weekend.pkl": "c38427b4c8108d845ecc70317a844bf4cf3cac2d2492ee2733a65633044868e0",
          "build/voltage_margin/margins.pkl": "63041e86be75370fd575e9dd9627c96d10bd0f096e75d976c9dcbc3ef781bece"}


def days_of(table, flat=None):
    """Days in the form of P.days, with the loads (bus: MW) that stay the same at all hours and have no forecast error."""
    return {(g, t): dict(load=P.RTS[s, t] * peak * (weekend if t == "weekend" else 1.0), solar=P.sun(*sun), sigma=sigma, out=out, flat=flat)
            for g, (s, peak, weekend, sun, sigma, out) in table.items() for t in ("weekday", "weekend")}


def days(data):
    """The old days that the models are fitted on, and the days of the three parts. In the functional test, the two old winter days take the place of the
    new days, the second one with flat loads of 0 MW and the first one again in the third part, and the models are fitted on the other three seasons."""
    old = P.days("test")
    if data == "test":
        return old, {MAIN: days_of(NEW), SECOND: days_of(CENTERS, CENTER_LOADS), THIRD: days_of(FIRST_CHOICE)}
    a, b = ("winter", "weekday"), ("winter", "weekend")
    again = dict(old[b], flat=dict.fromkeys(CENTER_LOADS, 0.0))
    return ({d: v for d, v in old.items() if d not in (a, b)},
            {MAIN: {("winter as new", "weekday"): old[a]}, SECOND: {("winter as new, flat loads", "weekend"): again}, THIRD: {("winter as new, again", "weekday"): old[a]}})


# ------------------------------------------------------------------ models of one worker process
class Flat(A.Worker):
    """The worker of one day with loads that stay the same at all hours next to those of the case file. Every function of P and VM takes its loads from
    g.Pload (forecast) or from inputs (sampled), and both hold the flat loads here."""

    def __init__(self, w, flat):
        self.__dict__.update(w.__dict__)
        self.plain, self.flat = w, np.array([flat.get(int(b), 0.0) for b in w.g.bus_id])
        self.g = copy.copy(w.g)
        self.g.Pload = w.g.Pload + self.flat

    def inputs(self, h, U, **kw):
        Pl, Ql, Ps = self.plain.inputs(h, U, **kw)
        x = self.flat / self.mva
        return Pl + x, Ql + np.tan(np.arccos(POWER_FACTOR)) * x, Ps


class Models(P.Models):
    """The models of P for the days of this program."""

    def __init__(self, D, sched):
        super().__init__("test", sched)
        self.days = D

    def of(self, day):
        new, w = day not in self.made, super().of(day)
        if new and self.days[day].get("flat") is not None:
            w = self.made[day] = Flat(w, self.days[day]["flat"])
        return w


def _init(D, sched):
    P.X = Models(D, sched)                                                           # the tasks of P and VM take their models from P.X


# ------------------------------------------------------------------ share of first trips (information only)
def first_trips(g, pg, Pl, Ps):
    """Shares of the single outages and of the pairs of outages after which a further branch lies above its trip threshold in the DC model, means over the
    runs. Pl (with the losses) and Ps are in MW. An outage that splits the network counts as one without a further trip."""
    ptdf, _, splits = P.X.factors
    n, on, thr = len(Pl), pg > 1e-6, g.rating[:, None]
    Pg, Pl, Ps = np.tile(np.where(on, pg, 0.0), (n, 1)), Pl.copy(), Ps.copy()
    g.balance(np.zeros(g.nb, int), 1, Pg, Pl, Ps, on)                                # the units move as before the outage in P.variables
    F = (Pg @ g.Cg - Pl + Ps) @ ptdf.T
    T = ptdf @ g.A.T                                                                 # flow on a branch for 1 MW sent from end to end of another one
    k, d = np.flatnonzero(~splits), 1.0 - np.diag(T)
    a, b = (k[i] for i in np.triu_indices(k.size, 1))
    det = d[a] * d[b] - T[a, b] * T[b, a]
    i = np.abs(det) > 1e-6 * d[a] * d[b]                                             # the other pairs split the network
    a, b, det = a[i], b[i], det[i]
    T1, Ta, Tb, at = T[:, k], T[:, a].astype(np.float32), T[:, b].astype(np.float32), np.arange(a.size)
    one = two = 0
    for x in F:
        f = np.abs(x[:, None] + T1 * (x[k] / d[k]))
        f[k, np.arange(k.size)] = 0.0
        one += int((f > thr).any(0).sum())
        ya, yb = (d[b] * x[a] + T[a, b] * x[b]) / det, (d[a] * x[b] + T[b, a] * x[a]) / det        # sent from end to end in place of the two branches
        f = np.abs(x[:, None].astype(np.float32) + Ta * ya.astype(np.float32) + Tb * yb.astype(np.float32))
        f[a, at] = f[b, at] = 0.0
        two += int((f > thr).any(0).sum())
    return np.array([one / (n * g.nl), two / (n * g.nl * (g.nl - 1) / 2)])


def trips_task(a):
    day, h, ss = a
    w = P.X.of(day)
    s = w.sched[h, 0]
    Pl, _, Ps = w.inputs(h, np.random.default_rng(ss).standard_normal((N_TRIPS, w.g.udim)), sig_load=w.sigma[0], sig_solar=w.sigma[1])
    return day, h, first_trips(w.g, s["pg"], (1.0 + s["share"]) * w.mva * Pl, w.mva * Ps)


def sample_task(a):
    """The task of P without its cascades: sampled inputs and variables of the runs, from the same random numbers."""
    kept, P.FAMILIES = P.FAMILIES, ()
    try:
        return P.run_task(a)
    finally:
        P.FAMILIES = kept


def run_tasks(D, runs, seed):
    """Tasks of the runs of every day, with the random numbers that simulate of P gives them."""
    return [("ac", d, h, BLOCK, c) for d, sq in zip(D, np.random.SeedSequence(seed).spawn(len(D)))
            for h, sh in enumerate(sq.spawn(24)) for c in sh.spawn(runs // BLOCK)]


# ------------------------------------------------------------------ predictors
def attach(d, v, trips):
    """The stored hour with its two margins (as in VM) and its two shares of first trips as further variables of every bin and of every failing run."""
    d = VM.attach(d, v)
    add = lambda x: np.column_stack([x, np.tile(trips, (len(x), 1))])
    return dict(d, bins=add(d["bins"]), fam={f: (add(x), e) for f, (x, e) in d["fam"].items()})


def columns(x, form, f):
    """Regression columns without the constant. The variables are net load, reserve margin, U95, the two margins, and the shares of first trips after one
    and after two outages."""
    if form == "trips":
        return np.log(np.column_stack([x[:, 0], x[:, 5 + P.FAMILIES.index(f)], x[:, 4]]))
    return VM.columns(x, form)


def fit(H, f, ell, form, kind):
    """The regression of P, unchanged, with the columns of a form. Returns the prediction for an hour with its relative standard error from the training
    runs, and the constant with the coefficients in the units of the columns."""
    def use(call, *a):                                                               # P reads its columns from a function of this name, as in VM
        first, P.columns = P.columns, lambda x, _: columns(x, form, f)
        try:
            return call(*a)
        finally:
            P.columns = first
    predict, b = use(P.fit, H, f, ell, kind)
    x = H[0]["bins"][:1]
    a = np.log(use(predict, dict(bins=x))[0]) - columns(x[:, 1:], form, f)[0] @ b
    return (lambda d: use(predict, d)), np.append(a, b)


def predictions(train, hours):
    """Thresholds, coefficients, largest relative standard errors, and predictions of every model for the given hours, from the training hours alone. Both
    are lists of (day, hour, stored hour). Of the hours to be predicted, only the sampled inputs are read."""
    H, clock, fits, Q = [d for _, _, d in train], np.array([h for _, h, _ in train]), {}, {}
    for f in P.FAMILIES:
        for case in CASES:
            ell = {"100 MWh": P.ELL1, "500 MWh": 500.0}.get(case) or P.second_threshold(H, f)
            p = np.array([np.divide(*P.risk(d, f, ell)) for d in H])
            for m, (form, kind) in MODELS.items():
                q, b = fit(H, f, ell, form, kind)
                Q[f, case, m], e = np.array([q(d) for _, _, d in hours]).T
                fits[f, case, m] = ell, b, e.max()
            Q[f, case, CLOCK] = np.array([p[clock == h].mean() for _, h, _ in hours])
            Q[f, case, POOLED] = np.full(len(hours), p.mean())
            fits[f, case] = ell
    return fits, Q


# ------------------------------------------------------------------ comparison with the direct runs
def compare(k, n, ci, q, band):
    """Direct risk k / n of every hour, with its 95% interval ci, against its prediction q, with the measures of P. A factor of exactly the band counts
    as within it, and an hour without a failure has an infinite factor."""
    p, mean = k / n, n * q
    with np.errstate(divide="ignore"):
        fac = np.where((k > 0) & (q > 0), np.exp(np.abs(np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(q, 1e-300)))), np.inf)
    y = np.log(np.maximum(k, 0.5) / n)
    expected = np.where(mean > 0, stats.poisson.cdf(np.floor(band * mean + 1e-9), mean) - stats.poisson.cdf(np.ceil(mean / band - 1e-9) - 1, mean), 0.0)
    within = fac <= band * (1 + 1e-9)
    return dict(fac=fac, within=within, above=int((~within & (p > q)).sum()), below=int((~within & (p < q)).sum()), expected=float(expected.sum()),
                noise=float((1.0 / np.maximum(k, 0.5)).mean() / y.var()),
                inside=int(((ci[:, 0] * band >= q) & (ci[:, 1] <= band * q)).sum()), outside=int(((ci[:, 0] > band * q) | (ci[:, 1] * band < q)).sum()),
                share=float(1.0 - ((y - np.log(np.maximum(q, 0.5 / n))) ** 2).sum() / ((y - y.mean()) ** 2).sum()))


def interval(c, N):
    """Exact 95% interval of a share, also for a count of N."""
    lo, hi = A.interval(c, N)
    return lo, 1.0 if c == N else hi


def other(band):
    return next(b for b in BANDS if b != band)


def named(case):
    return case if case.endswith("MWh") else "the " + case


def by_group(within, group):
    return ", ".join(f"{g} {int(within[group == g].sum())} of {int((group == g).sum())}" for g in dict.fromkeys(group))


def report(R, hours, Q, ells, say):
    """Prints all measures of both families and all cases. Returns for every family, case, model, and factor whether an hour lies within the factor, and the
    failures and runs of every family and case. ells gives the threshold of every hour."""
    W, K, N, names = {}, {}, len(hours), list(dict.fromkeys(m for _, _, m in Q))
    group = np.array([d[0] for d, _ in hours])
    label = lambda i: f"{hours[i][0][0]} {hours[i][0][1]} {hours[i][1]} h"
    for case, band in CASES.items():
        for f in P.FAMILIES:
            ell = ells[f, case]
            k, n = K[f, case] = tuple(np.array(v, float) for v in zip(*(P.risk(R[d][h], f, l) for (d, h), l in zip(hours, ell))))
            ci = np.array([A.interval(int(a), int(b)) for a, b in zip(k, n)])
            apart = sum(int((e[0] != e[1])[e.max(0) > l].sum()) for e, l in ((R[d][h]["fam"][f][1], l) for (d, h), l in zip(hours, ell)))
            E = {(m, b): compare(k, n, ci, Q[f, case, m], b) for m in names for b in BANDS}
            W.update({(f, case, m, b): e["within"] for (m, b), e in E.items()})
            i, j = int(np.argmin(k / n)), int(np.argmax(k / n))
            levels = "" if case.endswith("MWh") else " (" + ", ".join(f"{l:.0f} MWh" for l in dict.fromkeys(ell)) + ")"
            say("-" * 100)
            say(f"{f} line outage{'s' if f == 'two' else ''}, losses above {named(case)}{levels}" + (", as information" if case == "500 MWh" else ""))
            say(f"  direct risk {k[i] / n[i]:.2e} [{ci[i][0]:.1e}, {ci[i][1]:.1e}] ({label(i)}) to {k[j] / n[j]:.2e} [{ci[j][0]:.1e}, {ci[j][1]:.1e}] ({label(j)}), median "
                f"{np.median(k / n):.2e}; failures {int(k.sum())}, of which the two collapse rules give different losses in {apart}; failures at an hour {int(k.min())} to "
                f"{int(k.max())}; hours without a failure {int((k == 0).sum())}; 95% interval narrower than the band of a factor of {band:g} at "
                f"{int((ci[:, 1] < band ** 2 * ci[:, 0]).sum())} hours; share of the variance of the log risk that sampling error makes up {E[MV, band]['noise']:.3f}")
            for m in names:
                o, fac, c = E[m, band], E[m, band]["fac"], int(E[m, band]["within"].sum())
                lo, hi = interval(c, N)
                say(f"  {m:30s} within a factor of {band:g} at {c} of {N} hours ({100 * c / N:.1f}%, interval {100 * lo:.1f}% to {100 * hi:.1f}% as if independent; expected "
                    f"{o['expected']:.0f} if the prediction were exact); by group {by_group(o['within'], group)}; outside it, direct risk above the prediction at {o['above']} "
                    f"hours, below at {o['below']}; whole 95% interval of the risk inside {o['inside']}, outside {o['outside']}, undecided {N - o['inside'] - o['outside']}; "
                    f"median factor {np.median(fac):.2f}, largest {fac.max():.2f} ({label(int(np.argmax(fac)))}); share of the variance of the log risk {o['share']:+.2f}; "
                    f"within a factor of {other(band):g} at {int(E[m, other(band)]['within'].sum())} hours")
    return W, K


def both(W, case, m, band, take=slice(None)):
    """Cases of both families within a factor, and their number."""
    x = np.concatenate([W[f, case, m, band][take] for f in P.FAMILIES])
    return int(x.sum()), x.size


def totals(W, hours, names, say):
    """The counts over both families. The exact interval treats the cases as independent draws, which they are not."""
    group = np.array([d[0] for d, _ in hours] * len(P.FAMILIES))
    for case, band in CASES.items():
        say(f"both families, losses above {named(case)}, within a factor of {band:g}" + (", as information" if case == "500 MWh" else "")
            + " (share of the cases with its exact 95% interval as if the cases were independent, which they are not)")
        for m in names:
            c, N = both(W, case, m, band)
            lo, hi = interval(c, N)
            say(f"  {m:30s} {c} of {N} cases ({100 * c / N:.1f}%, {100 * lo:.1f}% to {100 * hi:.1f}%); by group "
                f"{by_group(np.concatenate([W[f, case, m, band] for f in P.FAMILIES]), group)}; within a factor of {other(band):g} {both(W, case, m, other(band))[0]}")


def counts(W, take=slice(None)):
    """The counts that the rules use, over both families, for all hours or for the hours take."""
    near, far = "100 MWh", "second threshold"
    (a, N), (b, _), (c, _), (e, _) = (both(W, case, m, CASES[case], take) for case, m in ((near, MV), (near, NET), (near, CLOCK), (far, MV)))
    return (f"{N} cases: at 100 MWh within a factor of {CASES[near]:g} main model {a}, net load alone {b}, clock time {c}; at the second threshold within a factor of "
            f"{CASES[far]:g} main model {e}")


def reach(x, N, high, low, words):
    """The first word if x of N cases reach the share high, the second if they reach the share low, and the third otherwise."""
    return words[0] if x >= high * N - 1e-9 else words[1] if x >= low * N - 1e-9 else words[2]


def effect(more, words):
    """The first word at MORE or more cases more, the second at MORE or more cases fewer, and the third otherwise."""
    return words[0] if more >= MORE else words[1] if more <= -MORE else words[2]


def outcome(W, K, Q, hours, rng, say):
    """The rules set in advance, on the cases of the main part. Returns the line SUMMARY."""
    band, large = CASES["100 MWh"], CASES["second threshold"]
    (a, N), (b, _), (c, _) = (both(W, "100 MWh", m, band) for m in (MV, NET, CLOCK))
    e, _ = both(W, "second threshold", MV, large)
    say("=" * 100)
    say(f"Outcome by the rules set in advance, {N} cases of the main part (both families)")
    say(f"(a) losses above 100 MWh, main model within a factor of {band:g} at {a} of {N} cases ({100 * a / N:.1f}%): the model "
        + reach(a, N, CARRIES, IN_PART, ("carries over to new seasons", "carries over to new seasons in part", "does not carry over to new seasons")))
    say(f"(b) losses above 100 MWh, main model {a - b:+d} cases against net load alone ({b}): the voltage margin "
        + effect(a - b, ("adds to net load", "harms", "has no clear effect")))
    say(f"    main model {a - c:+d} cases against clock time ({c}): "
        + effect(a - c, ("the physical variables replace the clock", "clock time predicts better", "no clear difference between the physical variables and the clock")))
    say(f"(c) losses above the second threshold, main model within a factor of {large:g} at {e} of {N} cases ({100 * e / N:.1f}%): the model "
        + reach(e, N, HOLDS, HALF, ("holds for larger losses", "holds for larger losses in part", "does not hold for larger losses")))
    hit = dict.fromkeys((MV, NET, CLOCK), 0)
    for f in P.FAMILIES:
        k, n = K[f, "100 MWh"]
        z = np.log(np.maximum(rng.poisson(k, (DRAWS, k.size)), 1e-9) / n)
        for m in hit:
            hit[m] = hit[m] + (np.abs(z - np.log(Q[f, "100 MWh", m])) <= np.log(band) + 1e-9).sum(1)
    say("as information, 95% range of the two differences of (b) with redrawn failures: "
        + ", ".join("{} {:+.0f} to {:+.0f}".format(m, *np.percentile(hit[MV] - hit[m], [2.5, 97.5])) for m in (NET, CLOCK)))
    return f"SUMMARY main part, {counts(W)}; without late fall, {counts(W, np.array([d[0] != 'late fall' for d, _ in hours]))}"


# ------------------------------------------------------------------ main
def digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def stored(path, make):
    """The result of a stage, from its file if it exists."""
    if not os.path.exists(path):
        gd.store(path, make())
    return gd.load(path)


def base_cases(D, S, say):
    for d in D:
        s = [S[d, h] for h in range(24)]
        lo, hi = (lambda key: min(x[key] for x in s)), (lambda key: max(x[key] for x in s))
        flat = f" and {sum(D[d]['flat'].values()):.0f} MW of flat loads" if D[d].get("flat") else ""
        say(f"  {d[0]} {d[1]}: units out (buses) {', '.join(map(str, D[d]['out'])) or 'none'}; forecast load {D[d]['load'].min():.3f} to {D[d]['load'].max():.3f} of the "
            f"annual peak{flat}; units in operation {lo('units')} to {hi('units')}; "
            f"hours with an excess over a post-outage limit {sum(x['over'] > 0.01 for x in s)}, largest {hi('over'):.1f} MW; base cases: lowest voltage {lo('vmin'):.3f} p.u., "
            f"largest loading {lo('first'):.2f} to {hi('first'):.2f} of the trip threshold (above 1 at {sum(x['first'] > 1 for x in s)} hours), load shed {hi('ens'):.1f} MW, "
            f"losses covered to {max(abs(x['gap']) for x in s):.2f} MW")


def ranges(D, V, T, say, old=None):
    """Forecast net load, M_V, and shares of first trips by day, and hours outside the range of the old hours."""
    z = lambda days: np.array([[V[d, h]["net"], VM.two_margins(V[d, h])[1], *T[d, h]] for d in days for h in range(24)])
    for d in D:
        (a, m, s1, s2), (b, n, t1, t2) = z([d]).min(0), z([d]).max(0)
        say(f"  {d[0]} {d[1]}: forecast net load {a:.3f} to {b:.3f} of the nominal load, M_V {100 * m:.1f}% to {100 * n:.1f}% of the load, share of first trips {100 * s1:.1f}% "
            f"to {100 * t1:.1f}% (one outage) and {100 * s2:.1f}% to {100 * t2:.1f}% (two)")
    x = z(D)
    if old is None:
        say(f"  correlation over the {len(x)} hours of log M_V with log net load {np.corrcoef(np.log(x[:, 0]), np.log(x[:, 1]))[0, 1]:+.2f}")
    else:
        y = z(old)
        a, b = y.min(0), y.max(0)
        out, beyond = (x < a) | (x > b), Delaunay(np.log(y[:, :2])).find_simplex(np.log(x[:, :2])) < 0
        say(f"  of these {len(x)} hours, {int(out[:, 0].sum())} lie outside the range of the old hours in net load ({a[0]:.3f} to {b[0]:.3f}), {int(out[:, 1].sum())} in M_V "
            f"({100 * a[1]:.1f}% to {100 * b[1]:.1f}%), and {int(beyond.sum())} outside the convex hull of the old hours in the logarithms of both")


def coefficients(fits, say):
    say("models fitted on the old hours: Pr(ENS > l | family) = exp(a) (net load)^b (M_V)^c for the main model, and exp(a) (net load)^b for net load alone")
    show = lambda b: ", ".join(f"{v:+.3f}" for v in b)
    for f in P.FAMILIES:
        for case in CASES:
            ell, (a, b, c), error = fits[f, case, MV]
            say(f"  {f} line outage{'s' if f == 'two' else ''}, l = {ell:.0f} MWh: a {a:+.3f}, b {b:+.3f}, c {c:+.3f} (relative standard error of a prediction from the "
                f"training runs at most {100 * error:.1f}%); with the penalty of VM {show(fits[f, case, MV_P][1])}; net load alone "
                f"{show(fits[f, case, NET][1])}; constant, net load, first trips, and M_V {show(fits[f, case, TRIPS][1])}")
    for note in P.NOTES:
        say(note)
    P.NOTES.clear()


def known(H, say):
    """The old hours, each season predicted from the other three with the functions of this program (numbers of the docstring)."""
    R, Q, ells = {}, {}, {}
    for d, h, r in H:
        R.setdefault(d, {})[h] = r
    for s in dict.fromkeys(d[0] for d, _, _ in H):
        test = [x for x in H if x[0][0] == s]
        fits, q = predictions([x for x in H if x[0][0] != s], test)
        for key, v in q.items():
            Q[key] = np.append(Q.get(key, []), v)
        for key in ((f, case) for f in P.FAMILIES for case in CASES):
            ells[key] = ells.get(key, []) + [fits[key]] * len(test)                  # the second threshold is chosen anew for every season, as in P and VM
    hours = [(d, h) for d, h, _ in H]
    W, _ = report(R, hours, Q, ells, say)
    say("=" * 100)
    totals(W, hours, list(dict.fromkeys(m for _, _, m in Q)), say)
    for note in P.NOTES:
        say(note)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="functional", choices=["test", "functional", "old"], help="old: each season of the old hours predicted from the other three, no run")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--out", help="folder of the stored results and of the table (default build/stress_variables_new_seasons/<data>)")
    ap.add_argument("--root", default=HERE, help="root of the repository, if this file lies elsewhere")
    ap.add_argument("--runs", type=int, default=N_RUNS, help="runs for each hour and family (functional test only)")
    ap.add_argument("--no_runs", action="store_true", help="stop when the predictions are stored, before the first run")
    args = ap.parse_args()
    data, T0, ctx = args.data, time.time(), get_context("spawn")
    if args.runs % BLOCK or (data == "test" and args.runs != N_RUNS):
        ap.error(f"the test uses the preset number of runs, and a functional test a multiple of {BLOCK}")
    if "--root" in sys.argv and not args.out:
        ap.error("with --root, give the folder of the results with --out")
    build = os.path.abspath(args.out or os.path.join(HERE, "build", "stress_variables_new_seasons", data))
    os.makedirs(build, exist_ok=True)
    say = lambda t: print(t, flush=True)
    old, parts = (P.days("test"), {}) if data == "old" else days(data)
    seed = {k: s + (0 if data == "test" else DESIGN) for k, s in SEED.items()}
    say("=" * 100)
    say(f"Two-variable model of the hourly cascade risk on new seasons, {data} data, {time.strftime('%B %d, %Y, %H:%M %Z')}; sha256 of this program "
        + digest(os.path.abspath(__file__)))
    for name, value in INPUTS.items():
        if digest(os.path.join(HERE, name)) != value:
            raise RuntimeError(f"{name} does not have the sha256 value of this program")
    say(f"the {len(INPUTS)} stored inputs have the sha256 values of this program; code read from {HERE}: "
        + ", ".join(f"{m.__name__}.py {digest(m.__file__)[:16]}" for m in (P, VM, A, A.acqss, A.c118)))
    note, path = f"{data}, {args.runs} runs, seeds {seed}, days {NEW} {CENTERS} {CENTER_LOADS} {FIRST_CHOICE}\n", os.path.join(build, "settings.txt")
    if os.path.exists(path) and open(path).read() != note:
        raise RuntimeError(f"{build} holds results with other settings")
    with open(path, "w") as file:
        file.write(note)
    new = {d: v for part in parts.values() for d, v in part.items()}
    D, S0 = {**old, **new}, gd.load(os.path.join(HERE, "build", "stress_variables", "schedules.pkl"))
    S0 = {k: s for k, s in S0.items() if k[0] in old}
    hours = [(d, h) for d in new for h in range(24)]

    # dispatch, base cases, margins, and shares of first trips
    def dispatch():
        with ctx.Pool(args.procs, initializer=_init, initargs=(D, {})) as pool:
            S = {(d, h): s for d, h, s in pool.imap_unordered(P.dispatch_task, hours)}
        bad = [k for k, s in S.items() if s is None or not s["ens"] <= 1e-6]
        if bad:
            raise RuntimeError(f"no dispatch, or a base case that sheds load, at {bad}")
        return S
    S = stored(os.path.join(build, "schedules.pkl"), dispatch)
    if new:
        say(f"dispatch and AC base cases of the {len(hours)} new hours")
        base_cases(new, S, say)
    with ctx.Pool(args.procs, initializer=_init, initargs=(D, {**S0, **S})) as pool:
        V = {**gd.load(os.path.join(HERE, "build", "voltage_margin", "margins.pkl"))[0],
             **stored(os.path.join(build, "margins.pkl"), lambda: {(d, h): v for d, h, v in pool.imap_unordered(VM.margin_task, hours, chunksize=1)})}
        every = [(d, h) for d in D for h in range(24)]
        T = stored(os.path.join(build, "first_trips.pkl"), lambda: {(d, h): t for d, h, t in pool.imap_unordered(
            trips_task, [(d, h, s) for (d, h), s in zip(every, np.random.SeedSequence(seed["trips"]).spawn(len(every)))], chunksize=1)})
        say(f"margins and shares of first trips computed, {time.time() - T0:.0f} s; old hours of the fit")
        ranges(old, V, T, say)
        for part, days_ in parts.items():
            say(f"new hours, {part}")
            ranges(days_, V, T, say, old)
        H = [(d, h, attach(r, V[d, h], T[d, h])) for d in old
             for h, r in sorted(gd.load(os.path.join(HERE, "build", "stress_variables", f"ac_{d[0]}_{d[1]}.pkl")).items())]
        if data == "old":
            return known(H, say)

        # predictions, from the sampled inputs of the runs and before the first run
        def predict():
            tasks = [t for part, days_ in parts.items() for t in run_tasks(days_, args.runs, seed[part])]
            bins = {}
            for r in pool.imap(sample_task, tasks, chunksize=4):
                bins.setdefault((r["day"], r["h"]), []).append(r["bins"])
            X = {k: np.vstack(b) for k, b in bins.items()}
            fits, Q = predictions(H, [(d, h, attach(dict(n=args.runs, bins=X[d, h], fam={}), V[d, h], T[d, h])) for d, h in hours])
            return fits, Q, hours, {k: x[:, 0] @ x / args.runs for k, x in X.items()}  # the last entry identifies the sampled inputs
        path = os.path.join(build, "predictions.pkl")
        fits, Q, _, means = stored(path, predict)
        coefficients(fits, say)
        say(f"predictions of the {len(hours)} new hours stored, before the first run of these hours; sha256 of predictions.pkl {digest(path)}, {time.time() - T0:.0f} s")
        if args.no_runs:
            return

        # direct runs
        R, file = {}, lambda d: os.path.join(build, "ac_" + "_".join(d).replace(",", "").replace(" ", "_") + ".pkl")
        for part, days_ in parts.items():
            t0 = time.time()

            def done(d, res):
                gd.store(file(d), res)
                say(f"  runs of {d[0]} {d[1]} stored, {time.time() - t0:.0f} s")
            todo = {d: not os.path.exists(file(d)) for d in days_}
            if any(todo.values()):
                P.simulate(pool, "ac", todo, args.runs, BLOCK, seed[part], done)
            R.update({d: gd.load(file(d)) for d in days_})
    sec = sum(R[d][h]["sec"] for d, h in hours)
    m = len(hours) * args.runs
    say(f"{args.runs} runs for each hour and family, {2 * m} in all; mean time {1e3 * sec[1] / m:.2f} ms with one outage, {1e3 * sec[2] / m:.2f} ms with two, "
        f"{1e3 * sec[0] / m:.2f} ms for the variables; {sec.sum() / 3600:.2f} core-hours")
    far = max(np.abs(x[:, 0] @ x / args.runs - means[d, h]).max() for d, h in hours for x in [R[d][h]["bins"]])
    if not far < 1e-6 or any(R[d][h]["n"] != args.runs for d, h in hours):
        raise RuntimeError("the runs do not have the sampled inputs of the predictions")

    # comparison and outcome
    names, rows, last, at = [*MODELS, CLOCK, POOLED], [], [], 0
    for part, days_ in parts.items():
        hp = [(d, h) for d in days_ for h in range(24)]
        q = {key: v[at:at + len(hp)] for key, v in Q.items()}
        at += len(hp)
        ells = {(f, case): np.full(len(hp), fits[f, case]) for f in P.FAMILIES for case in CASES}
        say("=" * 100)
        say(f"{part}: {len(hp)} hours, predicted from the {len(H)} old hours")
        W, K = report(R, hp, q, ells, say)
        say("-" * 100)
        totals(W, hp, names, say)
        if part == MAIN:
            last.append(outcome(W, K, q, hp, np.random.default_rng(seed["redrawn"]), say))
        else:
            last.append(f"{part}, without a decision, {counts(W)}")
        for f in P.FAMILIES:
            for case in CASES:
                k, n = K[f, case]
                for i, (d, h) in enumerate(hp):
                    rows.append([*(x.replace(",", "").replace(" ", "_") for x in (part, f, case, *d)), h, fits[f, case], int(k[i]), int(n[i]), float(k[i] / n[i]),
                                 *map(float, A.interval(int(k[i]), int(n[i]))), *(float(q[f, case, m][i]) for m in names),
                                 float(D[d]["load"][h]), V[d, h]["net"], *map(float, VM.two_margins(V[d, h])), *map(float, T[d, h]), S[d, h]["first"]])
    gd.write_table(os.path.join(build, "stress_variables_new_seasons.dat"), ["part", "family", "case", "group", "day_type", "hour", "threshold", "failures", "runs", "risk",
                   "risk_lo", "risk_hi", "main_model", "main_model_penalty", "net_load_alone", "net_reserve_u95", "net_reserve_u95_penalty", "net_trips_mv", "clock_time", "pooled",
                   "forecast_load", "forecast_net_load", "mv_smallest", "mv_mean_of_five", "first_trips_one", "first_trips_two", "base_case_loading"], rows)
    say("=" * 100)
    for line in last:
        say(line)
    say(f"elapsed {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
