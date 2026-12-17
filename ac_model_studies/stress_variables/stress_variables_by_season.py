#!/usr/bin/env python3
"""Test whether a few physical stress variables explain the hourly cascade risk across seasons (IEEE 118-bus system, AC model and
DC model).

Run:   python3 -I ac_model_studies/stress_variables/stress_variables_by_season.py --data test [--procs 11] [--models ac,dc]
       python3 -I ac_model_studies/stress_variables/stress_variables_by_season.py --data design --runs 0.5        (design days, half of the AC and of the DC runs, no table)
It needs dl/case118.m, writes tables/ac_model_studies/stress_variables.dat and stress_variables_all.dat, and prints every number. numpy and scipy only. Stage results
are stored in build/stress_variables/ (test) or build/stress_variables_design_<share>/ (design) and reused.

Hypothesis. Given the family of the initiating event, the hour and the season affect the risk that the energy not served (ENS) exceeds a
threshold only through a few physical stress variables and not through clock time. This study uses three variables, net load, the
operating reserve margin, and the 95th percentile of the post-contingency line utilization (U95). Inertia and short-circuit ratios may also
matter in real systems. They cannot be studied here, since the models of this repository do not represent them.

Set on December 12, 2026, before any dispatch, screen, or run of the 192 test hours. What had been seen before the design was set:
  - All stored results of the repository, among them the AC runs of day 3 of stratified_sampling_day.py.
  - Runs of this script on five design days: days 1 to 3 of stratified_sampling_day.py, and day 1 with all loads at 0.92 of their values and the units of
    the spring or of the fall maintenance below out of operation. There were 2,500 and then 20,000 AC runs and 10,000, 80,000, and then
    100,000 DC runs for each hour and family. Each design day was left out in turn, as the seasons are in the test.
  - On these design days the full model did not predict better than net load alone. With 20,000 AC runs at 100 MWh, the full model in its final
    form lay within the factor of 1.5 at 103 (one outage) and 112 (two outages) of 120 hours, and net load alone at 100 and 114.
    With 100,000 DC runs, the full model had 95 and 97 hours, with largest factors of 2.28 and 2.13, and net load alone 98 and 105.
    The rule below was not met on the design days, in either model. A negative result of the test was therefore expected when the design was set.
    With almost no penalty, the full model had 96 and 107 (AC) and 93 and 95 (DC).
  - At the second threshold, no predictor lay within the factor at more than 52 of the 120 hours.
  - The form of the predictor was chosen among about 80 variants on these days (below).
The test uses new random numbers, other daily load shapes, other solar output, and other forecast errors. Only the winter and summer weekday load
shapes also occur among the design days, there with other daily peaks (1.00 instead of 0.98 and 0.96). All loads of an hour change in
proportion, so a test hour without solar output and without maintenance has the same dispatch as a design hour with the same total load.

Days of the test. Four seasons with a weekday and a weekend day each, 24 hours a day, 192 hours.
  Load. Hourly shapes of the IEEE Reliability Test System in percent of the daily peak (one shape for spring and fall), listed below in the code.
    The weekday peaks are 0.98 (winter), 0.92 (spring), 0.96 (summer), and 0.94 (fall) of the annual peak, and a weekend peak is 0.92 of the
    weekday peak of its season. These levels are milder than those of the test system (0.80 in spring and fall, and 0.77 for a Saturday).
    The reason is a property of this network. The outage of branch 68-116 disconnects a load of 184 MW at the annual peak, which
    makes up most of the risk at 100 MWh at night. Below 0.5435 of the annual peak (100 MWh divided by 184 MW), its loss falls under 100 MWh and
    hardly any risk with one outage remains. With the levels above, four hours have a forecast slightly below 0.5435 (0.534 and 0.543 on the
    spring weekday, 0.538 twice on the summer weekday). Some further hours lie so close to it, for example one of the fall weekday at
    0.545, that forecast errors put many of their runs below it. A log-linear model cannot represent such a step.
    The winter weekday has 0.98 and not 1.00, so that its load does not repeat that of design day 2.
  Solar output. Squared cosine between sunrise and sunset, at 25 buses as in dc_cascade_model.py, with sunrise, sunset, and amplitude relative to
    noon of day 1 of 7.3 h, 16.7 h, 0.6 (winter), 5.6 h, 18.6 h, 1.0 (spring), 4.6 h, 19.4 h, 1.4 (summer), and 6.1 h, 17.7 h, 1.0 (fall),
    about the standard-time sun hours at 40 degrees north.
  Forecast errors. Copula loadings by hour of dc_cascade_model.py. The standard deviations of the zonal load and solar errors are 0.035 and 0.20
    (winter), 0.025 and 0.20 (spring), 0.030 and 0.10 (summer), and 0.025 and 0.15 (fall). They are assumptions without data behind
    them. dc_cascade_model.py uses 0.03 and 0.15. A predictor that is averaged over the sampled inputs of an hour should cover such a difference.
  Maintenance. In spring, the units at buses 26 (414 MW) and 80 (577 MW) are out, and in fall those at buses 10 (550 MW) and 100 (352 MW). They
    give neither active power nor voltage support.
  The trip thresholds are those of day 1 at all hours. Seasons differ in level and shape of the load, solar output, forecast errors, and units on
  maintenance. They do not differ in the regional pattern of the load, which real seasons do.
Schedule. The schedule without action of verified_actions.py at every hour. This is a least-cost DC dispatch with a reserve of 10% in every unit, flows after every
single branch outage that does not split the network at most at the trip thresholds at forecast load, and the losses of the AC base case covered.
Families. One line outage and two line outages, uniform over branches as in dc_cascade_model.py, each with its own runs and its own risk. Runs without an
outage are left out, since the hypothesis conditions on the family. The two families share the sampled loads and solar output, and the
first branch of a pair is the branch of the single outage. The intervals treat one family at a time, so this does not affect them.
Models. The AC model ac_cascade_model.py (main result) with the larger loss of its two collapse rules in every run, as in verified_actions.py, and the DC model
dc_cascade_model.py with the same schedule, losses as additional load, and trip thresholds (second result).
Runs. 40,000 for each hour and family with the AC model and 200,000 with the DC model, with separate random numbers. With 50,000 AC runs, the
computation could have passed 10 core-hours on a machine shared with other studies.

Variables, for the load and solar output of each single run, after the units moved as in dc_cascade_model.balance and before any outage.
  Net load     load with losses minus solar output, divided by the nominal load (4,242 MW).
  Reserve      capacity of the units in operation minus net load, divided by net load.
  U95          95th percentile of the DC post-outage flow divided by the trip threshold, over the 32,745 pairs of a branch and a single outage of
               another branch that does not split the network. It is the smallest value that at least
               95% of the pairs do not exceed.
In this model the three variables are functions of the load level, the solar output, and the units on maintenance. Within one hour, the reserve
margin is a function of net load.

Predictor (full model). log Pr(ENS > l | family, variables) = b0 + b1 log(net load) + b2 reserve + b3 U95 + b4 max(U95 - 0.42, 0). It is fitted by Poisson
likelihood on the single runs of the training hours, separately for each family, model, and threshold, with the penalty
0.15 F (b2^2 + b3^2 + b4^2) on the coefficients of the standardized variables, F being the number of failures in the training runs. The sum over
all runs uses bins of 0.004 in net load and U95 at each hour. Each failure is included with its own values. The prediction for an hour is the mean of the
fitted probability over its sampled inputs. Neither the clock time nor the season is an input.
  How it was chosen on the design days. Net load in logarithms gave more hours within the band than net load itself. The kink 0.42 is close to
  the median of U95 over the design hours (0.43). Kinks from 0.38 to 0.46 gave between 96 and 98 (one outage) and 106 and 109 (two outages) of 120 hours
  within the band at 100 MWh without a penalty. A penalty of 0.3 F/2 raised this to 103 and 112 for a kink of 0.42. A still larger one would
  turn the full model into that of net load alone. Weights that give each hour about the same influence changed little and were left out.
  The penalty was chosen at 100 MWh with the AC model only, and it has a price. If the log-linear form with three variables held exactly, the penalty would still move single predictions, in a
  simulated example with steep coefficients by a factor of up to 1.26. This value holds for that example only. At the second threshold the price
  is larger. Fitted to all 120 design hours, the two fits differ there by a factor of up to 1.6 and 4.8 (AC, one and two outages) and 15 and
  3.7 (DC). Out of sample, the penalty lowered the number of design hours within the band in all four cases at the second threshold, from 33
  to 29 and from 52 to 34 (AC) and from 25 to 22 and from 51 to 45 (DC). The full model is therefore also fitted with almost no penalty
  (0.0001 in place of 0.3), as information only, and its result at the second threshold is always given next to that of the penalized fit.
  The decision below uses the penalized fit.
  If the iteration of a regression does not converge in 100 steps, its last step is used, and the log says so.
Validation. Leave-one-season-out: the two days of a season are predicted from the six days of the other three.
Baselines. Net load alone (the same regression with b2 = b3 = b4 = 0), one pooled value (mean risk of the training hours), and clock time (mean risk of
the six training days at the same hour of the day).
Thresholds. 100 MWh, and the threshold among 100, 150, ..., 4,000 MWh at which the median risk of the training hours is nearest to 1e-3 on a
logarithmic scale. The second threshold is chosen anew for each season that is left out, from the training hours only. The range of the direct
risk and the share of the variance of its logarithm there combine hours with different thresholds, so they describe no risk at one threshold.

Results, set in advance. For each family, model, and threshold, and for the full model and the baselines:
  - the number of the 192 hours at which the ratio of the direct risk to the prediction lies between 1/1.5 and 1.5, the median, and the largest factor
    (the ratio or its inverse, whichever is larger; infinite if an hour has no failure);
  - the number of hours at which the 95% interval of the ratio lies wholly inside the band, wholly outside it, or neither (undecided). The interval
    is the exact binomial interval of the direct risk divided by the prediction. The sampling error of the prediction is small and is stated;
  - the number of hours expected within the band if the prediction were exact and only the sampling error of the direct risk remained, and the number of
    hours at which the interval is narrower than the band. These two show whether the runs suffice for a decision at the second threshold;
  - the share of the variance of the logarithm of the direct risk over the 192 hours that a predictor explains out of sample (one minus the
    squared error over the variance; an hour without a failure counts with half a failure), and the range of the direct risk.
Decision at 100 MWh, AC model, for each family. The hypothesis is supported if the full model lies within the band at all 192 hours and net load
alone is clearly worse, which means that it has at least 10% of the hours (20) fewer within the band and a larger median factor. Otherwise it is not
supported. The same rule is stated for the DC model as the second result. No decision is tied to the second threshold.
In addition, as information only, the two regressions fitted to all 192 hours at once, which shows whether a miss comes from the step to a new season or from
the form of the model, the full model with almost no penalty, for which the two conditions
of the rule are also printed, and at 100 MWh the results with each collapse rule alone.

Limits. The models are prototypes that have not been compared with real cascades. The risks are conditional on the family and are no rates of real
blackouts. The models represent neither inertia nor short-circuit ratios, which may matter in real systems. All loads change in proportion, and one
schedule rule holds at all hours. A result of this study therefore neither confirms nor refutes the hypothesis for a real system. With the regional
pattern of the load fixed, net load is a stronger single predictor here than it would be in a real system. A result in which net load alone does as
well as the full model must be read with this in mind.
If the dispatch of an hour has no solution, the script stops, and any change made for that reason is stated.
Seeds: 20261261 (AC runs) and 20261262 (DC runs); the design runs use these plus 1,000.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, copy, argparse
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

# ------------------------------------------------------------------ days (stated in the docstring)
pct = lambda s: np.array([float(v) for v in s.split()]) / 100.0
RTS = {("winter", "weekday"): gd.RTS_WINTER_WEEKDAY, ("summer", "weekday"): gd.RTS_SUMMER_WEEKDAY,
       ("winter", "weekend"): pct("78 72 68 66 64 65 66 70 80 88 90 91 90 88 87 87 91 100 99 97 94 92 87 81"),
       ("summer", "weekend"): pct("74 70 66 65 64 62 62 66 81 86 91 93 93 92 91 91 92 94 95 95 100 93 88 80"),
       ("mild", "weekday"): pct("63 62 60 58 59 65 72 85 95 99 100 99 93 92 90 88 90 92 96 98 96 90 80 70"),
       ("mild", "weekend"): pct("75 73 69 66 65 65 68 74 83 89 92 94 91 90 90 86 85 88 92 100 97 95 90 85")}
PEAK = dict(winter=0.98, spring=0.92, summer=0.96, fall=0.94)                         # weekday peak relative to the annual peak
WEEKEND = 0.92                                                                       # weekend peak relative to the weekday peak
SUN = dict(winter=(7.3, 16.7, 0.6), spring=(5.6, 18.6, 1.0), summer=(4.6, 19.4, 1.4), fall=(6.1, 17.7, 1.0))   # rise, set, amplitude
SIGMA = dict(winter=(0.035, 0.20), spring=(0.025, 0.20), summer=(0.030, 0.10), fall=(0.025, 0.15))             # load, solar
MAINT = dict(winter=(), spring=(26, 80), summer=(), fall=(10, 100))                  # buses of the units on maintenance
SEASONS = ("winter", "spring", "summer", "fall")


def sun(rise, down, amplitude):
    """Solar output by hour relative to the noon output of day 1."""
    h = np.arange(24)
    return amplitude * np.where((h > rise) & (h < down), np.cos(np.pi * (h - 0.5 * (rise + down)) / (down - rise)), 0.0) ** 2


def days(data):
    """Days of the design or of the test: group (season), load and solar output by hour, standard deviations, units out."""
    if data == "test":
        return {(s, t): dict(load=RTS["mild" if s in ("spring", "fall") else s, t] * PEAK[s] * (WEEKEND if t == "weekend" else 1.0),
                             solar=sun(*SUN[s]), sigma=SIGMA[s], out=MAINT[s]) for s in SEASONS for t in ("weekday", "weekend")}
    sig, sol = (c118.SIG_LOAD, c118.SIG_SOLAR), c118.SOLAR_SHAPE
    d = {("day1", "as_is"): dict(load=c118.LOAD_PROFILE, solar=sol, sigma=sig, out=()),
         ("day2", "as_is"): dict(load=gd.PROFILE[2][0], solar=gd.PROFILE[2][1] * sol, sigma=sig, out=()),
         ("day3", "as_is"): dict(load=gd.PROFILE[3][0], solar=gd.PROFILE[3][1] * sol, sigma=sig, out=())}
    for name, s in (("day1_spring_units", "spring"), ("day1_fall_units", "fall")):
        d[name, "scaled_0.92"] = dict(load=0.92 * c118.LOAD_PROFILE, solar=sol, sigma=sig, out=MAINT[s])
    return d


# ------------------------------------------------------------------ preset values of the runs and of the predictor
N_AC, TASK_AC, N_DC, TASK_DC = 40000, 2500, 200000, 100000                            # runs for each hour and family
ENS_MIN, ELL1, P2 = 50.0, 100.0, 1e-3                                                # losses kept, first threshold, risk at the second
L_GRID = np.arange(100.0, 4001.0, 50.0)
BAND, SHARE95, BIN = 1.5, 0.95, 0.004
HINGE, RIDGE = 0.42, 0.3                                                             # kink in U95; penalty as a share of the failures
WORSE = 0.10                                                                         # share of the hours that counts as clearly worse
SEED = dict(ac=20261261, dc=20261262)
FAMILIES = ("one", "two")
U0 = dict(one=float(ndtri(c118.P_NONE + 0.5 * c118.P_ONE)), two=float(ndtri(1.0 - 0.5 * (1.0 - c118.P_NONE - c118.P_ONE))))
X = None                                                                             # models of a worker
NOTES = []                                                                           # regressions that did not converge


# ------------------------------------------------------------------ models of one worker process
class Models:
    """The worker of verified_actions.py for every day of this script, with the same network and the same trip thresholds."""

    def __init__(self, data, sched):
        self.days, self.sched, self.made = days(data), sched, {}
        self.first = A.Worker(1, {})
        self.factors = transfer_factors(self.first.g)
        _, lodf, splits = self.factors
        ok = np.ones_like(lodf, bool); ok[:, splits] = False
        np.fill_diagonal(ok, False)
        self.l, self.k = np.nonzero(ok)
        thr = self.first.g.rating
        self.c = np.stack([1.0 / thr[self.l], lodf[self.l, self.k] / thr[self.l]])
        self.rank = int(np.floor((1.0 - SHARE95) * self.l.size + 1e-9)) + 1          # U95 is the value of this rank from above

    def of(self, day):
        w = self.made.get(day)
        if w is None:
            d, w = self.days[day], copy.copy(self.first)
            g = w.g = copy.copy(self.first.g)
            g.Pload, g.Psol = d["load"][:, None] * g.Pd[None, :], d["solar"][:, None] * g.solar_cap[None, :]
            out = np.isin(g.bus_id[g.gbus], d["out"])
            g.Pmax = np.where(out, 0.0, g.Pmax)
            g.Pg0 = np.full((24, g.ng), np.nan)
            mpc = c118.parse_matpower(os.path.join(HERE, "dl", "case118.m"))
            mpc["gen"][out, 7] = 0.0                                                 # no power and no voltage support
            mpc["gen"][out, 8] = 0.0
            w.ac = A.Grid(mpc)
            w.ac.rate = g.rating / w.mva
            w.sigma, w.start, w.factors = d["sigma"], {}, self.factors
            w.sched = {(h, 0): s for (x, h), s in self.sched.items() if x == day}
            self.made[day] = w
        return w


def _init(data, sched):
    global X
    X = Models(data, sched)


def dispatch_task(a):
    day, h = a
    A.W = X.of(day)
    return day, h, A.schedule_task((h, 0))[2]


def variables(w, s, Pl, Ps):
    """Net load (share of the annual peak load), reserve margin, and U95 of every run before any outage. Pl includes the losses; Pl and
    Ps are in MW. The units move as in dc_cascade_model.balance."""
    g, n = w.g, Pl.shape[0]
    comm = s["pg"] > 1e-6
    net = Pl.sum(1) - Ps.sum(1)
    Pg, Pl, Ps = np.tile(np.where(comm, s["pg"], 0.0), (n, 1)), Pl.copy(), Ps.copy()
    g.balance(np.zeros(g.nb, int), 1, Pg, Pl, Ps, comm)
    F = (Pg @ g.Cg - Pl + Ps) @ X.factors[0].T
    mid, half = 0.5 * (F.max(0) + F.min(0)), 0.5 * (F.max(0) - F.min(0))
    top = np.abs(X.c[0] * mid[X.l] + X.c[1] * mid[X.k]) + X.c[0] * half[X.l] + np.abs(X.c[1]) * half[X.k]   # bound over the runs
    tau = 0.8 * np.partition(np.abs(X.c[0] * mid[X.l] + X.c[1] * mid[X.k]), -X.rank)[-X.rank]
    while True:                                                                      # pairs below tau in every run cannot matter
        j = np.flatnonzero(top >= tau)
        if j.size >= X.rank:
            u = np.empty(n)
            cl, ck, l, k = X.c[0, j].astype(np.float32), X.c[1, j].astype(np.float32), X.l[j], X.k[j]
            for i in range(0, n, 250):
                f = F[i:i + 250].astype(np.float32)
                u[i:i + 250] = np.partition(np.abs(cl * f[:, l] + ck * f[:, k]), -X.rank, axis=1)[:, -X.rank]
            if u.min() >= tau * (1 + 1e-5):
                break
        tau = 0.7 * tau if tau > 0.01 else -1.0
    return np.stack([net / g.Pd.sum(), g.Pmax[comm].sum() / net - 1.0, u], 1)


def run_task(a):
    """Runs of both families at one hour with one model. The families share the sampled loads and solar output and the first branch.
    Returns the three variables in narrow bins (number of runs and mean) and, for the runs above ENS_MIN, variables and losses."""
    model, day, h, n, ss = a
    w = X.of(day)
    g, s, lam = w.g, w.sched[h, 0], float(c118.LAMBDA_H[h])
    U = np.random.default_rng(ss).standard_normal((n, g.udim))
    kw = dict(sig_load=w.sigma[0], sig_solar=w.sigma[1])
    Pl, Ql, Ps = w.inputs(h, U, **kw)
    t0 = time.process_time()
    x = variables(w, s, (1.0 + s["share"]) * w.mva * Pl, w.mva * Ps)
    sec = [time.process_time() - t0]
    key = np.floor(x[:, 0] / BIN) * 1e4 + np.floor(x[:, 2] / BIN)
    _, inv = np.unique(key, return_inverse=True)
    m = np.bincount(inv)
    res = dict(model=model, day=day, h=h, n=n, bins=np.column_stack([m] + [np.bincount(inv, x[:, j]) / m for j in range(3)]), fam={})
    for f in FAMILIES:
        U[:, 0] = U0[f]
        t0 = time.process_time()
        if model == "dc":
            load = g.Pload[h].copy()
            g.Pload[h], g.Pg0[h] = (1.0 + s["share"]) * load, s["pg"]                # losses are additional load in the DC model
            e = g.simulate(h, lam, U, **kw)["ens"][None, :] / (1.0 + s["share"])
            g.Pload[h] = load
        else:
            st, e, out = w.state(h, 0), np.zeros((2, n)), g.initiating(U)[0]
            for i in range(n):
                e[0, i], e[1, i], _ = w.cascade(st, Pl[i], Ql[i], Ps[i], np.flatnonzero(out[i]))
            e[~np.isfinite(e)] = np.inf                                              # a run without a finite loss counts as a failure
        i = np.flatnonzero(e.max(0) > ENS_MIN)
        res["fam"][f] = (x[i], e[:, i])
        sec.append(time.process_time() - t0)
    res["sec"] = np.array(sec)
    return res


def simulate(pool, model, todo, n, task, seed, done):
    """All runs of one model; done(day, hours) receives the results of a day as soon as they are complete."""
    tasks, wait = [], {}
    for day, sq in zip(todo, np.random.SeedSequence(seed).spawn(len(todo))):
        if todo[day]:
            wait[day] = {h: [] for h in range(24)}
            for h, sh in enumerate(sq.spawn(24)):
                tasks += [(model, day, h, task, c) for c in sh.spawn(n // task)]
    for r in pool.imap_unordered(run_task, tasks, chunksize=1):
        W = wait[r["day"]]
        W[r["h"]].append(r)
        if all(len(v) == n // task for v in W.values()):
            done(r["day"], {h: dict(n=sum(r["n"] for r in v), bins=np.vstack([r["bins"] for r in v]), sec=sum(r["sec"] for r in v),
                                    fam={f: (np.vstack([r["fam"][f][0] for r in v]), np.hstack([r["fam"][f][1] for r in v]))
                                         for f in FAMILIES}) for h, v in W.items()})
            del wait[r["day"]]


# ------------------------------------------------------------------ predictor
def columns(x, kind):
    """Regression columns without the constant, from net load, reserve margin, and U95 (kinds full and free) or net load alone (net)."""
    if kind == "net":
        return np.log(x[:, :1])
    return np.column_stack([np.log(x[:, 0]), x[:, 1], x[:, 2], np.maximum(x[:, 2] - HINGE, 0.0)])


def loss_of(e, rule="max"):
    return e.max(0) if rule == "max" or e.shape[0] == 1 else e[("u", "l").index(rule)]


def fit(H, f, ell, kind, rule="max"):
    """Poisson regression with log link on single runs: the sum over the failures of eta minus the sum over all runs of exp(eta), with a
    ridge penalty on the standardized coefficients of the reserve margin and U95 (kind full only). The second sum uses the bins. Returns the prediction for
    the inputs of an hour and the coefficients in the units of the variables."""
    m = np.concatenate([d["bins"][:, 0] for d in H])
    Z = columns(np.vstack([d["bins"][:, 1:] for d in H]), kind)
    c = m @ Z / m.sum()
    s = np.sqrt(m @ (Z - c) ** 2 / m.sum())
    s = np.where(s > 1e-9, s, 1.0)
    D = lambda x: np.column_stack([np.ones(len(x)), (columns(x, kind) - c) / s])
    Z = D(np.vstack([d["bins"][:, 1:] for d in H]))
    T = sum(D(d["fam"][f][0][loss_of(d["fam"][f][1], rule) > ell]).sum(0) for d in H)
    b = np.zeros(Z.shape[1]); b[0] = np.log(max(T[0], 0.5) / m.sum())
    P = (RIDGE if kind == "full" else 1e-4) * T[0] * np.diag((np.arange(b.size) >= 2).astype(float))     # none on the constant and on net load
    value = lambda b: T @ b - m @ np.exp(np.minimum(Z @ b, 50.0)) - 0.5 * b @ P @ b
    for _ in range(100):
        mu = m * np.exp(np.minimum(Z @ b, 50.0))
        J = Z.T @ (mu[:, None] * Z) + P
        grad = T - Z.T @ mu - P @ b
        step, t = np.linalg.solve(J, grad), 1.0
        while value(b + t * step) < value(b) - 1e-9 and t > 1e-6:
            t *= 0.5
        b = b + t * step
        if grad @ step < 1e-8:                                                       # gain left in the penalized log-likelihood
            break
    else:
        NOTES.append(f"  the regression did not converge and its last step is used: kind {kind}, collapse rule {rule}, threshold {ell:.0f} MWh, gain left "
                     f"in the penalized log-likelihood {grad @ step:.1e}")
    V = np.linalg.inv(J)
    V = V @ (J - P) @ V                                                              # sampling error of the penalized coefficients

    def predict(d):
        q, Zh = d["bins"][:, 0] / d["bins"][:, 0].sum(), D(d["bins"][:, 1:])
        r = q * np.exp(np.minimum(Zh @ b, 50.0))
        p = r.sum()
        g = r @ Zh / p
        return min(p, 1.0), float(np.sqrt(g @ V @ g))                                # prediction and its relative standard error
    return predict, b[1:] / s


def risk(d, f, ell, rule="max"):
    return int((loss_of(d["fam"][f][1], rule) > ell).sum()), d["n"]


def second_threshold(H, f):
    """Threshold of the grid at which the median risk of the training hours is nearest to P2 on a logarithmic scale."""
    p = np.array([np.median([max(risk(d, f, l)[0], 0.5) / d["n"] for d in H]) for l in L_GRID])
    return float(L_GRID[np.argmin(np.abs(np.log(p / P2)))])


def out_of_sample(R, f, which, rule="max"):
    """One row for each hour: group, day type, hour, threshold, failures, runs, and the predictions from the other groups."""
    rows, coef = [], {}
    groups = list(dict.fromkeys(day[0] for day in R))
    for s in groups:
        train = [(day, h) for day in R for h in range(24) if day[0] != s]
        H = [R[day][h] for day, h in train]
        ell = ELL1 if which == 1 else second_threshold(H, f)
        p = np.array([np.divide(*risk(d, f, ell, rule)) for d in H])
        hour = np.array([h for _, h in train])
        full, b = fit(H, f, ell, "full", rule)
        net, bn = fit(H, f, ell, "net", rule)
        free, _ = fit(H, f, ell, "free", rule)
        coef[s] = (ell, b, bn)
        for day in (d for d in R if d[0] == s):
            for h in range(24):
                d = R[day][h]
                (p1, e1), (p2, _) = full(d), net(d)
                x = d["bins"][:, 0] @ d["bins"][:, 1:] / d["bins"][:, 0].sum()
                rows.append((*day, h, ell, *risk(d, f, ell, rule), p1, p2, p.mean(), p[hour == h].mean(), free(d)[0], e1, *x))
    return rows, coef


NAMES = ("full model", "net load alone", "pooled value", "clock time", "full, no penalty")


def evaluate(rows):
    """Comparison of direct and predicted risk for every predictor."""
    k, n = np.array([r[4] for r in rows], float), np.array([r[5] for r in rows], float)
    P = np.array([r[6:11] for r in rows], float).T
    p = k / n
    ci = np.array([A.interval(int(a), int(b)) for a, b in zip(k, n)])
    y = np.log(np.maximum(k, 0.5) / n)
    out = []
    for q in P:
        with np.errstate(divide="ignore"):
            fac = np.where((k > 0) & (q > 0), np.exp(np.abs(np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(q, 1e-300)))), np.inf)
        exp = stats.poisson.cdf(np.floor(BAND * n * q + 1e-9), n * q) - stats.poisson.cdf(np.ceil(n * q / BAND - 1e-9) - 1, n * q)
        out.append(dict(within=int((fac <= BAND).sum()), largest=float(fac.max()), median=float(np.median(fac)), at=int(np.argmax(fac)),
                        inside=int(((ci[:, 0] * BAND >= q) & (ci[:, 1] <= BAND * q)).sum()),
                        outside=int(((ci[:, 0] > BAND * q) | (ci[:, 1] * BAND < q)).sum()), expected=float(exp.sum()),
                        share=float(1.0 - ((y - np.log(np.maximum(q, 0.5 / n))) ** 2).sum() / ((y - y.mean()) ** 2).sum()), fac=fac))
    noise = float((1.0 / np.maximum(k, 0.5)).mean() / y.var())
    return dict(p=p, ci=ci, k=k, out=out, noise=noise, narrow=int((ci[:, 1] < BAND ** 2 * ci[:, 0]).sum()))


# ------------------------------------------------------------------ output
def results(data, R, say):
    tab = []
    for model in R:
        for f in FAMILIES:
            for which in (1, 2):
                rows, coef = out_of_sample(R[model], f, which)
                E = evaluate(rows)
                N = len(rows)
                label = lambda i: f"{rows[i][0]} {rows[i][1]} {rows[i][2]} h"
                say("-" * 100)
                say(f"{model.upper()} model, {f} line outage{'s' if f == 'two' else ''}, "
                    + (f"threshold {ELL1:.0f} MWh" if which == 1 else "second threshold (median risk of the training hours nearest to 1e-3): "
                       + ", ".join(f"{c[0]:.0f} MWh for {s}" for s, c in coef.items())))
                if which == 2:
                    say("  the range, the median, and the variance shares of this block combine hours with different thresholds if the thresholds above differ")
                i, j = int(np.argmin(E["p"])), int(np.argmax(E["p"]))
                say(f"  direct risk over the {N} hours: {E['p'][i]:.2e} [{E['ci'][i][0]:.1e}, {E['ci'][i][1]:.1e}] ({label(i)}) to {E['p'][j]:.2e} "
                    f"[{E['ci'][j][0]:.1e}, {E['ci'][j][1]:.1e}] ({label(j)}), median {np.median(E['p']):.2e}; failures at an hour {int(E['k'].min())} to "
                    f"{int(E['k'].max())}, hours without a failure {int((E['k'] == 0).sum())}; 95% interval narrower than the band at {E['narrow']} hours")
                for name, o in zip(NAMES, E["out"]):
                    lo, hi = A.interval(o["within"], N)
                    say(f"  {name:16s} within a factor of {BAND} at {o['within']} of {N} hours (expected {o['expected']:.0f} from sampling error alone if the "
                        f"prediction were exact); whole 95% interval inside the band {o['inside']}, outside {o['outside']}, undecided {N - o['inside'] - o['outside']}; "
                        f"median factor {o['median']:.2f}, largest {o['largest']:.2f} ({label(o['at'])}); share of the variance of the log risk {o['share']:.2f}")
                by = lambda o: ", ".join(f"{s} {sum(v <= BAND for r, v in zip(rows, o['fac']) if r[0] == s)} of "
                                         f"{sum(r[0] == s for r in rows)}" for s in coef)
                say(f"  hours within the band by season left out: full model {by(E['out'][0])}; net load alone {by(E['out'][1])}")
                say(f"  share of the variance of the log risk that sampling error makes up {E['noise']:.3f}; relative standard error of the full model's "
                    f"prediction from the runs, median {np.median([r[11] for r in rows]):.3f}, largest {max(r[11] for r in rows):.3f}")
                for s, (_, b, bn) in coef.items():
                    say(f"  coefficients without {s}: log net load {b[0]:+.2f}, reserve margin {b[1]:+.2f}, U95 {b[2]:+.2f}, U95 above {HINGE} {b[3]:+.2f}; "
                        f"net load alone {bn[0]:+.2f}")
                a, b = E["out"][:2]
                if which == 1:
                    good = a["within"] == N
                    worse = b["within"] <= a["within"] - WORSE * N and b["median"] > a["median"]
                    H = [R[model][d][h] for d in R[model] for h in range(24)]
                    every = fit(H, f, ELL1, "full")[0], fit(H, f, ELL1, "net")[0]
                    c = [sum(1 / BAND <= np.divide(*risk(d, f, ELL1)) / q(d)[0] <= BAND for d in H) for q in every]
                    say(f"  for comparison, fitted to all hours, so not out of sample: within the band at {c[0]} hours (full model), {c[1]} (net load alone)")
                    say(f"  rule set in advance: the full model lies within the band at every hour: {'yes' if good else 'no'}; net load alone is clearly "
                        f"worse: {'yes' if worse else 'no'}; the hypothesis is {'supported' if good and worse else 'not supported'} in this model for this family")
                    q = E["out"][4]
                    say(f"  the two conditions for the full model with almost no penalty, as information only: within the band at every hour: "
                        f"{'yes' if q['within'] == N else 'no'}; net load alone clearly worse: "
                        f"{'yes' if b['within'] <= q['within'] - WORSE * N and b['median'] > q['median'] else 'no'}")
                if model == "ac" and which == 1:
                    for rule, name in (("u", "uniform"), ("l", "local")):
                        o = evaluate(out_of_sample(R[model], f, which, rule)[0])["out"]
                        say(f"  {name} collapse rule alone: within the band at {o[0]['within']} hours (full "
                            f"model), {o[1]['within']} (net load alone); largest factor {o[0]['largest']:.2f}, {o[1]['largest']:.2f}")
                for note in NOTES:
                    say(note)
                NOTES.clear()
                for r, p, ci in zip(rows, E["p"], E["ci"]):
                    tab.append([model, which, f, *r[:4], r[4], float(p), float(ci[0]), float(ci[1]), *map(float, r[6:11]), *map(float, r[12:15])])
    if data == "test" and set(R) == {"ac", "dc"}:                                    # the tables hold both models
        cols = ["season", "day_type", "hour", "threshold", "failures", "risk", "risk_lo", "risk_hi", "full", "net_load_alone", "pooled", "clock_time", "full_no_penalty",
                "net_load", "reserve_margin", "u95"]
        gd.write_table(folders.table("ac_model_studies", "stress_variables.dat"), ["family"] + cols, [t[2:] for t in tab if t[0] == "ac" and t[1] == 1])
        gd.write_table(folders.table("ac_model_studies", "stress_variables_all.dat"), ["model", "case", "family"] + cols, tab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="design", choices=["design", "test"])
    ap.add_argument("--procs", type=int, default=11)
    ap.add_argument("--models", default="ac,dc")
    ap.add_argument("--runs", type=float, default=1.0, help="share of the preset number of runs (design data only)")
    args = ap.parse_args()
    data, T0, ctx = args.data, time.time(), get_context("spawn")
    if data == "test" and args.runs != 1.0:
        ap.error("the test uses the preset number of runs")
    build = os.path.join(HERE, "build", "stress_variables" + ("" if data == "test" else f"_design_{args.runs:g}"))
    os.makedirs(build, exist_ok=True)
    say = lambda t: print(t, flush=True)
    D = days(data)
    say("=" * 100)
    say(f"Hourly risk from three stress variables, {data} data: {len(D)} days, {24 * len(D)} hours; the larger loss of the two collapse rules counts")
    path = os.path.join(build, "schedules.pkl")
    if not os.path.exists(path):
        with ctx.Pool(args.procs, initializer=_init, initargs=(data, {})) as pool:
            sch = {(d, h): s for d, h, s in pool.imap_unordered(dispatch_task, [(d, h) for d in D for h in range(24)])}
        if any(s is None for s in sch.values()):
            raise RuntimeError(f"no dispatch at {[k for k, s in sch.items() if s is None]}")
        gd.store(path, sch)
        say(f"schedules stored, {time.time() - T0:.0f} s")
    sch = gd.load(path)
    for d in D:
        S = [sch[d, h] for h in range(24)]
        say(f"  {d[0]} {d[1]}: forecast load {D[d]['load'].min():.3f} to {D[d]['load'].max():.3f} of the annual peak; units in operation "
            f"{min(s['units'] for s in S)} to {max(s['units'] for s in S)}; hours with an excess over a post-outage limit {sum(s['over'] > 0.01 for s in S)}, "
            f"largest {max(s['over'] for s in S):.1f} MW; base cases: lowest voltage {min(s['vmin'] for s in S):.3f} p.u., largest loading "
            f"{max(s['first'] for s in S):.2f}, load shed {max(s['ens'] for s in S):.1f} MW, losses covered to {max(abs(s['gap']) for s in S):.2f} MW")
    R = {}
    with ctx.Pool(args.procs, initializer=_init, initargs=(data, sch)) as pool:
        for model in args.models.split(","):
            n, task = (N_AC, TASK_AC) if model == "ac" else (N_DC, TASK_DC)
            n, task = int(n * args.runs), min(task, int(n * args.runs))
            file = lambda d: os.path.join(build, f"{model}_{d[0]}_{d[1]}.pkl")
            t0 = time.time()

            def done(d, res):
                gd.store(file(d), res)
                say(f"  {model} runs of {d[0]} {d[1]} stored, {time.time() - t0:.0f} s")
            todo = {d: not os.path.exists(file(d)) for d in D}
            if any(todo.values()):
                simulate(pool, model, todo, n, task, SEED[model] + (1000 if data == "design" else 0), done)
            R[model] = {d: gd.load(file(d)) for d in D}
            sec = sum(R[model][d][h]["sec"] for d in D for h in range(24))
            m = 24 * len(D) * n
            say(f"{model.upper()} model: {n} runs for each hour and family, {2 * m} in all; mean time {1e3 * sec[1] / m:.2f} ms with one outage, "
                f"{1e3 * sec[2] / m:.2f} ms with two, {1e3 * sec[0] / m:.2f} ms for the variables; {sec.sum() / 3600:.2f} core-hours")
    results(data, R, say)
    say(f"elapsed {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
