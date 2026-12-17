#!/usr/bin/env python3
"""Random accurate runs on a network with 2,000 buses (synthetic Texas system ACTIVSg2000, AC model), compared once with direct sampling.

Run:   CASCADE_REPO=REPOSITORY python3 random_accurate_runs_2000_bus.py --stage STAGE [--procs 28] [--out FOLDER]
  --stage practice   a small pass with design seeds, as a test of the code
  --stage test       the test
  --procs P          number of processes, 28 if not given
  --out FOLDER       folder for the results. If it is not given, they go to build/random_accurate_runs_2000_bus/STAGE in the repository.
CASCADE_REPO is the root of the repository. It is not needed when this file is in ac_model_studies/risk_estimation/ there. The script needs
dl/case_ACTIVSg2000.m. All results are stored in parts. The same command, given again, goes on after the last stored part with the same random
numbers, and it refuses a folder that holds results of another stage or of another version of this script. The results are in results.txt and
results.pkl of the folder. numpy and scipy only.

Question. Random accurate runs estimate the probability of a large loss with two models. A fast model runs on every input (outages and forecast
errors) and sets the probability with which the AC model runs on it, and a failure that the AC model finds counts with the inverse of this
probability. On the IEEE 118-bus system, this needed 194 times fewer AC runs than direct sampling at the same accuracy (179 times with its training
runs), but only 4.4 times less processor time (3.7 times with the training), since an AC run of that system takes only about 1.9 milliseconds
(random_accurate_runs_adaptive.py, days 7 and 8 together). An AC run of a network with 2,000 buses takes 20 to 30 milliseconds. Does the method still
save so many AC runs there, and does the processor time fall by a larger factor?

Event. One operating point is studied, the load and the schedule of the case file (67,109 MW of load, 432 units in service, all lines in service). The
AC model is ac_cascade_model.py with its preset trip limit of 1.5 times rateA. An input is a set of lines out of service and the errors of load and
renewable output. A failure is a loss above l = 1,000 MWh (1.5% of the load for one hour). An island whose power flow has no solution, neither from the
previous solution nor from a flat start, counts here as a loss of all its load. The collapse rules of the AC model are not used, since on this network
they often find no solution at any load level and then end in the same loss (docstring of ac_cascade_model.py). In the last two design populations,
3,420 of 3,425 failures were of this kind, so the risk of this study is in effect the probability that the AC model finds no solution of the power flow
after the outages, or after the trips and the undervoltage load shedding (rule 4 of the AC model) that follow. An AC run ends as soon as its loss is known
to exceed l, in direct sampling and in the method alike. A run that stops with a numerical error would count as a failure. No run of the design did so.
  Outages. A center line is drawn from the 2,345 lines of the case file with equal probability, and it is always out. Every other line is out with the
  probability 0.02 exp(-d/3), independently. Here, d is the distance of its farther end from the nearer end of the center line, counted in branches, and
  lines with d > 10 stay in service. This stands for a storm or another local event. An input has 2.6 lines out on average, and the center line alone
  is out in 26% of the inputs. Transformers start in service, and they can trip.
  Errors. The load of each of the eight areas has a lognormal error with a standard deviation of 2%, and the output of the wind and solar units of each
  area has a normal error of 15%. The errors of two areas have the correlation 0.5 (of the normal numbers behind them), and load and renewable output are
  independent. In the case file, all wind and solar units are at their largest output, so errors can only lower it. The committed units cover the
  difference by the balance rule of the AC model.

Fast model. The AC power-flow equations are solved in a region around the center line with one factorization for all inputs.
  1. The Jacobian of the base case is inverted once. A branch out of service is represented by the flows that it no longer takes, four unknowns for each
     branch (low-rank update), which gives a first estimate of the state.
  2. The mismatches of the AC equations are evaluated at the buses of the region only, that is, within 4 to 11 branches of the center line (more for
     outages farther away). The state is corrected with the same inverse, the branches out, and one unknown for each unit that has reached a reactive limit
     (at most 14 units). Most inputs need one or two corrections. The others get seven, with an extrapolation from the last two.
  3. Branches above the trip limit are removed, and the fast model runs again, for at most five topologies.
Classes. Every input gets one of four classes by measures of the fast model. The limits are in LIMITS.
  3, strong sign of stress: the last correction is still above 0.01 (ln V or rad), or the lowest voltage is below 0.80 p.u.
  2, clear sign: the last correction is above 0.008, the second one is above 0.04, a voltage is below 0.88 or above 1.12 p.u., or a loading is above 95%
     of the trip limit.
  1, weak sign: the second correction is above 0.02, a voltage is below 0.92 or above 1.10 p.u., a loading is above 85% of the trip limit, or the load of
     the system is more than 4% above its forecast.
  0, none of these signs.
An input for which the small systems of the fast model are singular, or with more than 40 branches out, would belong to class 3. None of the design did.

Estimator. A repetition draws N = 2,000,000 inputs from the distribution above and runs the fast model on all of them. The AC model runs in two rounds.
  Round 1. The AC model runs with the probabilities 0.001, 0.01, 0.02, and 0.2 for inputs of the classes 0, 1, 2, and 3.
  Score. Boosted trees (the method of random_accurate_runs.py) are fitted to the runs of the classes 2 and 3 of round 1. They start from a preset
  probability of a failure in each of the two classes (0.001 and 0.3) and give the predicted probability p of a failure from 52 numbers of the fast
  model.
  Round 2. The AC model runs on the remaining inputs of the classes 2 and 3 with the probability r = min(1, max(0.05, 1.5 sqrt(p))).
The estimate is a sum over all failures found, divided by N. A failure of class 0 counts 1,000 and one of class 1 counts 100. A failure of the classes 2
and 3 counts 1 if round 1 found it and 1/r if round 2 found it. The estimate has no bias, since every failure adds 1 to the expected value of this sum. In
the classes 0 and 1, this holds given the inputs. In the classes 2 and 3, a failure found in round 1 adds 1, and every other one adds 1 to the expected
value given the inputs and round 1, whatever the score is. All AC runs enter the estimate, also those that train the score, and all are counted. No
probability is zero. The mean squared error is V = (q E[w] - q^2) / N, with the risk q and the mean E[w] over the failures of their expected weight w, which
is 1,000 and 100 in the classes 0 and 1 and 1 + (1 - r_1)(1/r - 1) in the classes 2 and 3, with r_1 the probability of round 1.

Stage test
1. Direct sampling with 3,000,000 AC runs.
2. Eight independent repetitions, each with its own inputs and its own score. They are computed before the direct runs.
3. Main result, AC runs at the same accuracy. The failures of the direct runs (direct failures) get the class and the probabilities of every repetition,
   which gives V for each repetition. With the mean of these values, direct sampling needs q (1 - q) / V runs for the same error. This number is divided
   by the AC runs of a repetition, with one run for the base case. The ends of the 95% interval are the 1% and 99% points of 4,000 resamples, which have
   Poisson counts of the direct failures and repetitions drawn with replacement. In 1,000 simulated tests with the failures of the third design population,
   this interval contained the true ratio in 95%, and the 2.5% and 97.5% points did so in 91%. If 0.05% of the risk was in class 0, it contained the true
   ratio in 73% of 2,200 such tests only, since 27% of the direct samples then have no failure of this class, and the ratio comes out too high. Item 6 is for
   this case.
4. Processor time at the same accuracy. The time of a repetition includes the set-up of the AC model with the base case, the set-up of the fast model, the
   draws, the fast model, the AC runs, the fit, and the choice of the runs. Direct sampling needs the runs of item 3 times the time of one direct run,
   which comes from 24,000 further direct runs. These are mixed with the tasks of the repetitions, so that both meet the same processors and the same load
   of the machine. The interval is that of item 3, with the tasks of the timed runs drawn with replacement.
5. Test for a bias. The mean of the repetitions is compared with direct sampling (normal approximation). The variance between the repetitions is compared
   with V (chi-square). A few failures with large weights can dominate it, so this second comparison is only a rough guide.
6. Failures that were not seen. The direct failures in class 0, which have the smallest probability, are counted. The results of items 3 and 4 are calculated
   again for the case that a kind of failure that is not among the k direct failures holds the share 1 - 0.05^(1/k) of the risk, the upper 95% limit, and is
   in class 0.
7. The results of items 3 and 4 against direct sampling that leaves out the inputs with the center line alone, if no direct failure is one of them.

Rules for the outcome, set in advance
  AC runs. "Above a hundredfold" is answered "yes" if the lower end of the 95% interval of item 3 is above 100, "in part" if only the ratio itself is
  above 100, and "no" otherwise.
  Processor time. "Falls by a larger factor than on the 118-bus system" is answered "yes" if the lower end of the 95% interval of item 4 is above 4.4, "in
  part" if only the ratio itself is above 4.4, and "no" otherwise. "Above a tenfold" is answered in the same way with the number 10.
  Bias. The estimate differs from direct sampling if the test of item 5 finds this at the 1% level. The estimator has no bias by its construction, so this
  test examines the code. It would find a bias of about 8% with a probability of 80%. In a correct program, it finds a difference with a probability of 1%.
  If it finds one, this is stated together with the answers on the AC runs and the processor time.
The results are stated whatever they are. Nothing is changed after the first run of the stage test, and no run is repeated with other seeds. If an error
in the code has to be corrected after it, the correction is stated with the results before and after it.

Settings and design results. All settings were chosen on design runs with other seeds, that is, about 220,000 direct runs, 40,000 of them with the final
distribution of the inputs, and about 423,000 AC runs on inputs that the fast model had selected from three populations of 1,000,000, 2,000,000, and
2,000,000 inputs. They are not counted in the results of the test.
  - Event and inputs. None of the 3,206 single outages is a failure at the forecast. The direct runs with the final distribution had 26 failures (risk
    6.5e-4, standard error 1.3e-4), and the populations gave 8.4e-4, 8.3e-4, and 8.8e-4. With a load error of 3% in place of 2%, 4 of 43 failures had
    the center line alone out, at a load 5% to 9% above the forecast. About 80% of the failures had no solution at the first topology, and the others
    followed trips. In 30 of 450 failures, undervoltage load shedding came before.
  - Classes. The third population had 1,758 failures, 1,740 in class 3, 16 in class 2, 2 in class 1, and none in class 0. There, the AC model ran on all
    inputs of the classes 1 to 3, on all 209,269 inputs of class 0 whose measures were nearest to the limits of class 1, and on 6,824 of the other
    1,708,767 inputs of class 0. All 428 failures of the last six direct samples, five of them with other distributions, were in the classes 1 to 3.
  - Fast model. With regions that ended at the outages or one branch beyond them, 12 and 4 of 837 failures fell into the lowest class. Regions larger
    than the chosen ones took more time and gave no higher ratio. With 2,000,000 inputs, the fast model takes about 0.17 ms for an input
    on one fast processor core and 0.35 ms on a busy machine, and it takes longer with fewer inputs, since it solves those of a center line together.
  - Probabilities. A simulation of the two rounds with the third population gave the expected ratio 199 for the AC runs. A rehearsal with two
    repetitions at the size of the test and the failures of this population gave 199 for the AC runs and 29 for the processor time. In the simulation,
    the ratio of the AC runs was 228 and 159 with the probability of class 0 at 0.0005 and 0.002, 190 and 195 with that of class 1 at 0.005 and 0.02,
    206 and 182 with that of class 2 at 0.01 and 0.05, and 201 and 193 with that of class 3 at 0.1 and 0.3. Other values of R_NET, C_RATE, N_TREE,
    RIDGE, and P_START changed it by at most 7. The probability of class 0 is higher than the best value for this number, since a failure in this class
    has not been seen but can exist. With 0.05% and 0.2% of the risk in class 0, the ratio would be 145 and 80.
  - Number of inputs. With 1,000,000, 500,000, and 154,000 inputs in a repetition, the ratio of the AC runs was 192, 185, and 158 (coefficients of
    variation of 3.9%, 5.7%, and 11% in place of 2.7%), since the score then learns from fewer failures.

What was known before. No run of the stage test had been made when this script was stored. The results of the first study on the 118-bus system were
known. All settings were chosen on the design runs above, whose results are therefore not a test.

Limits. The fast model, the limits of the classes, and the probabilities were chosen on this network, at this operating point, and for this distribution of
the inputs. Elsewhere they would have to be chosen again, and the design runs that this takes are not counted. Nearly all failures are power flows
without a solution. That all load of the island is then lost is an assumption, and many of these collapses could stay local in reality, so the risk is no
estimate for the real system. In samples of the design, about 5% of the failures without a solution had one that Newton's method did not find, mostly
with voltages far above any operating range. In 19 of 900 failures, the AC model found a solution with low voltages before the last undervoltage load
shedding and none after it, although the load was smaller. Direct sampling and the method use the same AC model, so this does not affect their comparison.
The outage probabilities do not come from data, and one synthetic network is studied at one peak-load operating point. The ratios refer to plain direct
sampling and to the accuracy of a repetition. A kind of failure that neither the direct runs nor the repetitions met would not show in the ratios or in the
test for a bias (item 6). The processor times belong to two prototypes in Python, which were measured with many processes at work. A faster AC solver would
lower the ratio of the processor times, and a faster fast model would raise it.

Seeds (numpy SeedSequence entropies). Stage test: 20271801 direct runs, 20271802 repetitions and timed runs, 20271803 resamples. Stage practice: 20272801 to
20272803. The design runs used seeds below 10,000 and those of the stage practice.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, re, hashlib, pickle, argparse
_UP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.environ.get("CASCADE_REPO") or _UP                            # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
import ac_cascade_model as M
from dc_cascade_model import parse_matpower

# ------------------------------------------------------------------ preset values (stated in the docstring)
CASE_SHA = "8d00618de8fd10bf35a599f59d2deebfecd0d86e28fcff73219ad7c4ebab860b"
LIMIT = 1000.0                                                         # threshold l of the energy not served (MWh)
Q_OUT, S_OUT, D_OUT = 0.02, 3.0, 10                                    # outages around the center line
SIG_LOAD, SIG_REN, RHO = 0.02, 0.15, 0.5                               # errors of load and renewable output, share of the common part
M.CACHE_SIZE = 50                                                      # topologies that the AC model keeps in memory; most of them occur once
# fast model
FAR, RADIUS = np.array([0, 3, 6, 8, 10]), np.array([4, 6, 8, 10, 11])  # largest distance of a branch out from the center line, and radius of the region for it
SIZES = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 8), (9, 14), (15, 40))    # inputs with similar numbers of branches out are solved together
N_CORR, N_UNITS, N_GEN, N_BATCH = 7, 14, 5, 256                        # largest number of corrections, units at a limit with their own unknown, topologies of an input, inputs solved together
STOP_1, STOP_2, EXTRA_MAX = (2e-3, 3e-3), (4e-3, 8e-3), 10.0           # an input stops after a first or second correction below these values (ln V, rad); largest extrapolation
RES_MIN, Q_TOL = 5e-4, 1e-3                                            # smaller mismatches are left out; tolerance of the reactive limits (p.u.)
# estimator. Classes of the inputs by measures of the fast model: 3 strong, 2 clear, 1 weak sign of stress, 0 none. An input belongs to the highest class for which one measure passes its limit
LIMITS = {1: dict(early=0.02, v_min=0.92, v_max=1.10, loading=0.85, load=1.04),                    # early: second correction (ln V or rad), v: lowest and highest voltage (p.u.), loading: largest loading
          2: dict(last=0.008, early=0.04, v_min=0.88, v_max=1.12, loading=0.95),                    # relative to the trip limit, load: factor of the system load, last: last correction
          3: dict(last=0.01, v_min=0.80)}
R_FIRST = np.array([0.001, 0.01, 0.02, 0.2])                           # probability of an AC run in the first round, by class
R_NET, C_RATE = 0.05, 1.5                                              # second round (classes 2 and 3): smallest probability, and factor of the square root
P_START = np.array([1e-6, 1e-5, 1e-3, 0.3])                            # probability of a failure from which the score starts, by class (the score is used in the classes 2 and 3 only)
N_TREE, RIDGE, W_MAX = 200, 10.0, 20.0                                 # trees, ridge, largest weight of a run in the fit
HOW = ("", "collapse", "loss", "error")                                # how an AC run found a failure
# sizes of the tasks and of the stages
N_TASK, N_BLOCK, N_DRAW, N_AC = 200, 250, 98, 40                       # direct runs of a task, tasks of a stored block, blocks of center lines, AC tasks of a round of one repetition
N_BOOT = 4000                                                          # resamples
SIZE = dict(practice=dict(direct=20000, repetitions=2, inputs=200000, timed=(6, 3, 3), seed=20272801),                   # timed: tasks of timed direct runs among the draws and among the AC runs of the
            test=dict(direct=3000000, repetitions=8, inputs=2000000, timed=(60, 30, 30), seed=20271801))                 # two rounds
FIRST_TIME = 4.4                                                       # ratio of processor times on the 118-bus system (first study, days 7 and 8, without its training runs)


# ------------------------------------------------------------------ AC model and inputs
class Known(Exception):
    """The outcome of an AC run is known, and the run ends."""


class Grid(M.ACGrid):
    """AC cascade model with the event of this study: an island without a power-flow solution loses all its load, and a run ends as soon as its loss is known to exceed LIMIT."""
    now, generations = 0.0, 0

    def corridor(self, top, st, k, n):
        if (self.now + st.Pl[top[1] == k].sum()) * self.base > LIMIT:
            raise Known("collapse")
        return None, 1.0

    def solve(self, top, st, act, live, n, shed, opened):
        self.now = shed.sum()
        super().solve(top, st, act, live, n, shed, opened)

    def settle(self, top, st, n, shed, opened):
        live = super().settle(top, st, n, shed, opened)
        self.generations += 1
        if shed.sum() * self.base > LIMIT:
            raise Known("loss")
        return live

    def cascade(self, start, Pl, Ql, Ps, out):
        """One AC run: failure indicator, loss in MWh (nan for a failure), and how the failure was found ("" without one)."""
        self.now, self.generations = 0.0, 0
        try:
            loss = self.run(start, Pl, Ql, Ps, out, local=True)["ens"]
        except Known as e:
            return True, np.nan, str(e)
        return (True, np.nan, "loss") if loss > LIMIT else (False, loss, "")


def load_case():
    """The network, with the area of each bus (0 to 7), its nominal voltage, and the flags of the lines (the other branches are transformers)."""
    path = os.path.join(HERE, "dl", "case_ACTIVSg2000.m")
    if hashlib.sha256(open(path, "rb").read()).hexdigest() != CASE_SHA:
        raise SystemExit(f"{path} is not the case file of this study")
    mpc = parse_matpower(path)
    g, txt = Grid(mpc), open(path, encoding="utf-8", errors="replace").read()
    g.fuel = np.array(re.findall(r"'([^']*)'", re.search(r"mpc\.genfuel\s*=\s*\{(.*?)\};", txt, re.S).group(1)))
    g.area, g.kv, g.line = mpc["bus"][:, 6].astype(int) - 1, mpc["bus"][:, 9], mpc["branch"][:, 8] == 0
    return g


def base_case(g):
    """Solved base case of the case file. Wind and solar units are injections Ps of their buses, and all other units with output are committed. Returns the start of the runs and the solved state."""
    ren = np.isin(g.fuel, ("wind", "solar")) & g.unit_on
    comm = g.unit_on & (g.Pg_case > 0) & ~ren
    Ps = np.bincount(g.gbus, g.Pg_case * ren, g.nb)
    start, res = g.base_state(g.Pg_case * comm, comm, g.Pd, g.Qd, Ps)
    return start, res["state"], Ps


class Inputs:
    """Regional outages and errors of load and renewable output. P[c] holds the outage probabilities of all branches for the center line c."""

    def __init__(self, g, Ps):
        self.g, self.Ps = g, Ps
        adj = csr_matrix((np.ones(2 * g.nl), (np.r_[g.f, g.t], np.r_[g.t, g.f])), shape=(g.nb, g.nb))
        self.D = dijkstra(adj, unweighted=True).astype(np.int8)                # distance of two buses in branches
        e = np.minimum(self.D[g.f], self.D[g.t])                               # distance of every bus from the nearer end of a branch
        self.far = np.maximum(e[:, g.f], e[:, g.t])                            # and of the farther end of every other branch
        self.lines = np.flatnonzero(g.line)
        self.P = (np.where(self.far <= D_OUT, Q_OUT * np.exp(-self.far / S_OUT), 0.0) * g.line).astype(np.float32)
        self.P[self.lines, self.lines] = 1.0

    def draw(self, rng, n):
        """n independent inputs: center lines, outages (n x branches), and standard normal numbers z (common and area parts of load and renewable output)."""
        c = self.lines[rng.integers(self.lines.size, size=n)]
        return c, rng.random((n, self.g.nl), dtype=np.float32) < self.P[c], rng.standard_normal((n, 18)).astype(np.float32)

    def draw_center(self, rng, c, n):
        """n inputs with the center line c, as lists of the branches out, and their numbers z."""
        near = np.flatnonzero(self.P[c] > 0)
        out = rng.random((n, near.size), dtype=np.float32) < self.P[c, near]
        return [near[o].astype(np.int16) for o in out], rng.standard_normal((n, 18)).astype(np.float32)

    def factors(self, z):
        """Factors of the load and of the renewable output in the eight areas."""
        z, a, b = np.asarray(z, float), np.sqrt(RHO), np.sqrt(1 - RHO)
        return (np.exp(SIG_LOAD * (a * z[:, :1] + b * z[:, 1:9]) - 0.5 * SIG_LOAD ** 2),
                np.clip(1.0 + SIG_REN * (a * z[:, 9:10] + b * z[:, 10:18]), 0.0, 1.0))

    def injections(self, z):
        """Loads and renewable output of every bus (p.u.)."""
        mL, mS = self.factors(z)
        return self.g.Pd * mL[:, self.g.area], self.g.Qd * mL[:, self.g.area], self.Ps * mS[:, self.g.area]


# ------------------------------------------------------------------ fast model
MEASURES = ("separated", "load_lost", "output_lost", "ln_det", "ln_det_dc", "negative", "ln_det_q", "negative_q", "v_min", "v_max", "v_deficit", "load_90", "load_80", "loading", "excess", "n_above", "angle",
            "angle_out", "n_upper", "n_lower", "q_above", "q_below", "mis_p", "mis_q", "sum_p", "sum_q", "mis_p0", "mis_q0", "dv2", "dt2", "dv3", "dt3", "dv", "dt", "ratio_v", "ratio_t", "dv1", "dt1", "n_corr",
            "extra")                                                           # one value for each topology of an input; the worst one is kept
LOWEST = ("ln_det", "ln_det_dc", "ln_det_q", "v_min")                          # for these, the worst value is the lowest
GENERAL = ("n_out", "p_out", "q_out", "p_out_max", "load_system", "load_area", "wind_area", "v_center", "kv", "area", "n_gen", "n_trip")
FEATURES = GENERAL + MEASURES
SIGN = np.array([-1.0 if x in LOWEST else 1.0 for x in MEASURES], np.float32)
COL = {x: j for j, x in enumerate(FEATURES)}
F4 = np.float32


class FastModel:
    """AC power flow in a region around the center line, with the factorization of the base case for all inputs.

    State x: angles and ln V of all buses, as changes from the base case. J is the Jacobian of the base case (buses at a reactive limit have fixed reactive power, the reference bus gives the slack to the
    units in proportion to their headroom). Z holds the rows of the transposed inverse, that is, the response of the state to an injection of 1 p.u. at each bus. A branch out of service is represented by
    the four flows that it no longer takes (P and Q at both ends), which is a linear system with four unknowns for each branch, and a unit that reaches a reactive limit by one unknown change of its voltage.
    Every correction solves these small systems and needs no new factorization (chord or fixed-Jacobian iteration). The mismatches come from the full AC equations at the buses of the region."""

    def __init__(self, g, start, base, I):
        self.g, self.I = g, I
        nb, nl = g.nb, g.nl
        V, th, q = base.V, base.th, base.q
        Vc = V * np.exp(1j * th)
        T = Vc[g.Yr] * np.conj(g.yfull * Vc[g.Yc])
        S = np.add.reduceat(T, g.rowptr)
        P, Q, d = S.real, S.imag, g.diag
        dPt, dQt, dPv, dQv = T.imag.copy(), -T.real.copy(), T.real.copy(), T.imag.copy()      # derivatives by angle (t) and by ln V (v) on the pattern of the admittance matrix
        dPt[d] -= Q; dQt[d] += P; dPv[d] += P; dQv[d] += Q
        pv = self.pv = g.isreg & (q == 0)                                      # buses that hold their voltage
        ref = int(np.argmax(np.bincount(g.gbus, g.Pmax * start.comm, nb)))
        head, pg = np.bincount(g.gbus, (g.Pmax - start.Pg) * start.comm, nb), np.bincount(g.gbus, start.Pg * start.comm, nb)
        up, down = head / head.sum(), pg / pg.sum()                            # shares of the units in an additional (up) or lower (down) output
        r, c, v = np.r_[g.Yr, g.Yr + nb, g.Yr, g.Yr + nb], np.r_[g.Yc, g.Yc, g.Yc + nb, g.Yc + nb], np.r_[dPt, dQt, dPv, dQv]
        J = csr_matrix((v, (r, c)), shape=(2 * nb, 2 * nb))
        free_c, free_r, j = np.ones(2 * nb, bool), np.ones(2 * nb, bool), np.flatnonzero(pv) + nb
        free_c[j] = free_r[j] = free_c[ref] = False                            # fixed voltages; the column of the reference angle holds the slack
        k, u = free_c[c] & free_r[r], np.flatnonzero(up)
        A = csr_matrix((np.r_[v[k], np.ones(j.size), -up[u]], (np.r_[r[k], j, u], np.r_[c[k], j, np.full(u.size, ref)])), shape=(2 * nb, 2 * nb))
        Z = np.linalg.inv(A.toarray())
        Z[ref] = 0.0; Z[:, j] = 0.0; Z[j] = 0.0
        # units: response ZV of the state to a change of ln V at a bus that holds its voltage, reactive output for it (SQ), for injections (ZQ), and for the patterns below (XQ)
        JQ, ZV = J[j], -(Z @ J[:, j].toarray())
        ZV[j, np.arange(j.size)] += 1.0
        self.SQ, self.ZV, self.ZQ = np.asarray(JQ @ ZV), ZV.T.astype(F4).copy(), np.asarray(JQ @ Z).T.astype(F4).copy()
        self.unit = np.full(nb, -1); self.unit[pv] = np.arange(j.size)
        na = 8                                                                 # patterns: load and renewable output of each area, additional output, lower output
        B = np.zeros((2 * na + 2, 2 * nb))
        for a in range(na):
            m = g.area == a
            B[a, :nb], B[a, nb:], B[na + a, :nb] = -g.Pd * m, -g.Qd * (m & ~pv), I.Ps * m
        B[-2, :nb], B[-1, :nb] = up, down
        X0 = B @ Z.T
        self.X0, self.XQ, self.Z = X0.astype(F4), np.asarray(JQ @ X0.T).T.astype(F4), Z.T.astype(F4).copy()
        del Z, ZV, A
        # branches: flows in the base case, their derivatives by the angles and ln V of both ends, and the transfer matrix of the DC model for the test of islands; a dummy branch without flow fills short lists
        f, t = g.f, g.t
        Vf, Vt = Vc[f], Vc[t]
        Sf, St = Vf * np.conj(g.yff * Vf + g.yft * Vt), Vt * np.conj(g.ytf * Vf + g.ytt * Vt)
        cf, ct, df, dt = Vf * np.conj(g.yft * Vt), Vt * np.conj(g.ytf * Vf), np.abs(Vf) ** 2 * np.conj(g.yff), np.abs(Vt) ** 2 * np.conj(g.ytt)
        D = np.zeros((nl + 1, 4, 4))
        for a, row in enumerate(((1j * cf, -1j * cf, 2 * df + cf, cf), (-1j * ct, 1j * ct, ct, 2 * dt + ct))):
            for b, x in enumerate(row):
                D[:nl, 2 * a, b], D[:nl, 2 * a + 1, b] = x.real, x.imag
        self.Db, self.S0 = D.astype(F4), np.concatenate([np.stack([Sf.real, Sf.imag, St.real, St.imag], 1), np.zeros((1, 4))]).astype(F4)
        self.f1, self.t1 = np.r_[f, 0], np.r_[t, 0]
        b = np.abs(g.yft)
        L = np.zeros((nb, nb))
        np.add.at(L, (f, f), b); np.add.at(L, (t, t), b); np.add.at(L, (f, t), -b); np.add.at(L, (t, f), -b)
        keep = np.arange(nb) != ref
        X = np.zeros((nb, nb)); X[np.ix_(keep, keep)] = np.linalg.inv(L[np.ix_(keep, keep)])
        X = X[:, f] - X[:, t]
        self.H = np.zeros((nl + 1, nl + 1), F4); self.H[:nl, :nl] = (X[f] - X[t]) * b[:, None]
        # data of buses and branches in single precision
        s = self
        s.gff, s.bff, s.gft, s.bft, s.gtf, s.btf, s.gtt, s.btt = (x.astype(F4) for y in (g.yff, g.yft, g.ytf, g.ytt) for x in (y.real, y.imag))
        s.lim, s.gs, s.bs, s.V0, s.th0 = (np.asarray(x, F4) for x in (M.TRIP_FACTOR * g.rate, g.ysh.real, g.ysh.imag, V, th))
        s.Pd, s.Qd, s.Ps, s.pg, s.up, s.down, s.qmax, s.qmin = (np.asarray(x, F4) for x in (g.Pd, g.Qd, I.Ps, pg, up, down, g.Qmax, g.Qmin))
        s.q_fix = np.where(q > 0, g.Qmax, np.where(q < 0, g.Qmin, 0.0)).astype(F4)                                            # reactive output of the units at a limit
        s.at_limit, s.cap = q != 0, np.bincount(g.gbus, g.Pmax * start.comm, nb)
        s.La, s.Wa = np.bincount(g.area, g.Pd, na), np.bincount(g.area, I.Ps, na)

    # ---------------------------------------------------------------- one region
    def region(self, c, radius):
        """Matrices and data of the region: E, the buses within radius branches of an end of the center line c, whose equations are evaluated, and S, these and the far ends of their branches."""
        g, nb, s = self.g, self.g.nb, self
        near = np.minimum(s.I.D[g.f[c]], s.I.D[g.t[c]]) <= radius
        br = np.flatnonzero(near[g.f] | near[g.t])
        all_ = near.copy(); all_[g.f[br]] = True; all_[g.t[br]] = True
        E = np.flatnonzero(near)
        S = np.r_[E, np.flatnonzero(all_ & ~near)]
        nE, nS, m = E.size, S.size, br.size
        pos = np.full(nb, -1); pos[S] = np.arange(nS)
        lf, lt, b = pos[g.f[br]], pos[g.t[br]], np.arange(m)
        kf, kt = lf < nE, lt < nE
        u = np.flatnonzero(s.pv[E]); ku = s.unit[E[u]]                         # units of the region: position of their bus in E and their number
        place, unit = np.full(g.nl + 1, -1), np.full(nE, -1)
        place[br] = b; unit[u] = np.arange(u.size)
        cs, eq = np.r_[S, S + nb], np.r_[E, E + nb]
        return dict(nE=nE, nS=nS, br=br, pos=pos, lf=lf, lt=lt, u=u, place=place, unit=unit, inner=kf & kt,
                    inc=csr_matrix((np.ones(int(kf.sum() + kt.sum()), F4), (np.r_[lf[kf], lt[kt]], np.r_[b[kf], m + b[kt]])), shape=(nE, 2 * m)),
                    Z=np.concatenate([s.Z[np.ix_(eq, cs)], s.ZQ[np.ix_(eq, ku)]], 1),                                          # columns: angles of S, ln V of S, reactive output of the units
                    ZV=np.concatenate([s.ZV[np.ix_(ku, cs)], s.SQ[np.ix_(ku, ku)].T.astype(F4)], 1), SQ=s.SQ[np.ix_(ku, ku)].astype(F4),
                    X0=np.concatenate([s.X0[:, cs], s.XQ[:, ku]], 1), y=[x[br] for x in (s.gff, s.bff, s.gft, s.bft, s.gtf, s.btf, s.gtt, s.btt)], lim=s.lim[br], V0=s.V0[S], t0=s.th0[S], hold=s.pv[E],
                    gs=s.gs[E], bs=s.bs[E], q_fix=s.q_fix[E], qmax=s.qmax[E[u]], qmin=s.qmin[E[u]], area=g.area[E], pg=s.pg[E], up=s.up[E], down=s.down[E], Ps=s.Ps[E], Pd=s.Pd[E], Qd=s.Qd[E])

    def islands(self, o):
        """Island of each bus without the branches o, the main island, and one branch of o for every further island (None if the network stays connected)."""
        g, ins = self.g, np.ones(self.g.nl, bool)
        ins[o] = False
        K, lab = connected_components(csr_matrix((np.ones(int(ins.sum()), np.int8), (g.f[ins], g.t[ins])), shape=(g.nb, g.nb)), directed=False)
        if K == 1:
            return None
        root, ties = list(range(K)), []
        for l in o:
            a, b = int(lab[g.f[l]]), int(lab[g.t[l]])
            while root[a] != a:
                a = root[a]
            while root[b] != b:
                b = root[b]
            if a != b:
                root[a] = b; ties.append(l)
        return lab, K, int(np.bincount(lab).argmax()), ties

    def mismatch(self, R, x, q):
        """Voltages, angle differences and flows of the branches, mismatches of active and reactive power, and reactive outputs above (hi) and below (lo) the limits of the units, at the state x."""
        nS, nE, m, lf, lt = R["nS"], R["nE"], R["br"].size, R["lf"], R["lt"]
        gff, bff, gft, bft, gtf, btf, gtt, btt = R["y"]
        V, th = R["V0"] * np.exp(np.clip(x[:, nS:], -1.2, 1.2)), R["t0"] + np.clip(x[:, :nS], -20, 20)
        Vf, Vt, d = V.take(lf, 1), V.take(lt, 1), th.take(lf, 1) - th.take(lt, 1)
        VV = Vf * Vt
        a, b = VV * np.cos(d), VV * np.sin(d)
        Vf *= Vf; Vt *= Vt
        F, G = np.empty((len(x), 2 * m), F4), np.empty((len(x), 2 * m), F4)
        F[:, :m], F[:, m:] = Vf * gff + a * gft + b * bft, Vt * gtt + a * gtf - b * btf
        G[:, :m], G[:, m:] = b * gft - a * bft - Vf * bff, -Vt * btt - b * gtf - a * btf
        for y in (F, G):
            y[q["ro"], q["co"]] = 0.0; y[q["ro"], q["co"] + m] = 0.0           # branches out of service
        V2 = V[:, :nE] ** 2
        mP = q["P"] - (R["inc"] @ F.T).T - V2 * R["gs"]
        Qg = (R["inc"] @ G.T).T - V2 * R["bs"] + q["Ql"]                       # reactive output that the bus needs
        mQ = np.where(R["hold"], 0.0, R["q_fix"] - Qg)
        hi, lo = Qg[:, R["u"]] - R["qmax"], R["qmin"] - Qg[:, R["u"]]
        if q["dead"] is not None:                                              # buses of separated islands
            off = q["dead"][:, :nE]
            mP[off] = 0.0; mQ[off] = 0.0; hi[off[:, R["u"]]] = -9.0; lo[off[:, R["u"]]] = -9.0
        new = ((hi > Q_TOL) | (lo > Q_TOL)) & (q["side"] == 0)                 # a unit that has reached a limit stays there
        q["side"][new] = np.where(hi > lo, 1, -1)[new]
        return V, d, F, G, mP, mQ, hi, lo

    def correct(self, R, q, e, determinant):
        """One correction of the state for the mismatches e. Units at a limit: the one whose output is farthest from its limit first, at most N_UNITS."""
        mP, mQ, hi, lo = e[4:]
        n, nS, nu = len(mP), R["nS"], R["u"].size
        res = np.concatenate([mP, mQ], 1)
        res[np.abs(res) <= RES_MIN] = 0.0
        j = np.flatnonzero(res.any(0))
        y = res[:, j] @ R["Z"][j] if j.size < 0.7 * res.shape[1] else res @ R["Z"]
        dx, det, neg = np.empty((n, 2 * nS), F4), q["det"].copy(), q["neg"].copy()
        at = q["side"] != 0
        count = at.sum(1)
        gap = np.where(q["side"] > 0, -hi, lo)                                 # change of the reactive output that returns it to the limit
        for a in q["sets"]:
            k4 = a["R"].shape[1]
            for units in (False, True):
                sel = np.flatnonzero((count[a["i"]] > 0) == units)
                if not sel.size:
                    continue
                i, m = a["i"][sel], sel.size
                A, D, Rw, ZC = (a[x] if m == a["i"].size else a[x][sel] for x in ("A", "D", "R", "ZC"))
                yi = y[i]
                rhs = (D @ np.take_along_axis(yi, Rw, 1).reshape(m, -1, 4, 1)).reshape(m, k4)
                if not units:
                    w = np.clip(np.linalg.solve(A, rhs[..., None])[..., 0], -1e3, 1e3).astype(F4)
                    dx[i] = yi[:, :2 * nS] + (w[:, None] @ ZC[:, :, :2 * nS])[:, 0]
                    continue
                ni, me = np.arange(m)[:, None, None], min(N_UNITS, int(count[i].max()))
                order = np.where(at[i], 10.0 + np.abs(gap[i]), -100.0)
                U = np.argpartition(-order, me - 1, 1)[:, :me] if me < nu else np.broadcast_to(np.arange(nu), (m, nu))
                me = U.shape[1]
                on, ZU, dg = np.take_along_axis(at[i], U, 1), R["ZV"][U], np.arange(me)
                B = np.zeros((m, k4 + me, k4 + me), F4)
                B[:, :k4, :k4] = A
                B[:, :k4, k4:] = -(D @ ZU[ni, dg[None, :, None], Rw[:, None, :]].transpose(0, 2, 1).reshape(m, -1, 4, me)).reshape(m, k4, me) * on[:, None, :]
                B[:, k4:, :k4] = ZC[ni, np.arange(k4)[None, :, None], 2 * nS + U[:, None, :]].transpose(0, 2, 1) * on[:, :, None]
                SU = R["SQ"][U[:, :, None], U[:, None, :]] * (on[:, :, None] & on[:, None, :])
                SU[:, dg, dg] = np.where(on, SU[:, dg, dg], 1.0)
                B[:, k4:, k4:] = SU
                B[:, np.arange(k4 + me), np.arange(k4 + me)] += 1e-7
                rhs = np.concatenate([rhs, np.where(on, np.take_along_axis(gap[i], U, 1) - np.take_along_axis(yi, 2 * nS + U, 1), 0.0)], 1)
                w = np.clip(np.linalg.solve(B, rhs[..., None])[..., 0], -1e3, 1e3).astype(F4)
                dx[i] = yi[:, :2 * nS] + (w[:, None, :k4] @ ZC[:, :, :2 * nS])[:, 0] + (np.clip(w[:, None, k4:], -0.5, 0.5) @ ZU[:, :, :2 * nS])[:, 0]
                if determinant:                                                # relative to the units alone
                    (sg, ld), l0 = np.linalg.slogdet(B), np.linalg.slogdet(SU)[1]
                    det[i], neg[i] = np.where((sg == 0) | ~np.isfinite(ld), -30.0, ld - l0), sg < 0
        return np.where(np.isfinite(dx), np.clip(dx, -2, 2), 0.0), det, neg

    def measure(self, R, q, e):
        """Loadings relative to the trip limit, and the measures of stress at one state."""
        V, d, F, G, mP, mQ, hi, lo = e
        nE, m, n, ro, co = R["nE"], R["br"].size, len(V), q["ro"], q["co"]
        load, ad, V, Pl = np.sqrt(np.maximum(F[:, :m] ** 2 + G[:, :m] ** 2, F[:, m:] ** 2 + G[:, m:] ** 2)) / R["lim"], np.abs(d), V[:, :nE], q["Pl"]
        if q["dead"] is not None:
            b = q["dead"][:, R["lf"]] | q["dead"][:, R["lt"]]
            load[b] = 0.0; ad[b] = 0.0
            V, Pl = np.where(q["dead"][:, :nE], 1.0, V), Pl * ~q["dead"][:, :nE]
        out, low = np.zeros(n), V < 0.9
        np.maximum.at(out, ro, ad[ro, co])
        ad[ro, co] = 0.0
        top = lambda x: x.max(1) if x.shape[1] else np.zeros(n)
        return load, np.stack([V.min(1), V.max(1), (np.maximum(0.95 - V, 0) * Pl).sum(1), (Pl * low).sum(1), (Pl * (V < 0.8)).sum(1), load.max(1), np.maximum(load - 0.9, 0).sum(1), (load > 1).sum(1), ad.max(1), out,
                               (q["side"] > 0).sum(1), (q["side"] < 0).sum(1), top(hi), top(lo), np.abs(mP).max(1), np.abs(mQ).max(1), np.abs(mP).sum(1), np.abs(mQ).sum(1)], 1)

    def solve(self, R, O, mL, mS):
        """Loadings of the branches of the region and measures of stress (MEASURES) for inputs of one region: lists O of branches out, factors mL and mS of load and renewable output by area."""
        g, n, nE, nS, pos, nl = self.g, len(O), R["nE"], R["nS"], R["pos"], self.g.nl
        size = np.array([len(o) for o in O])
        short = (mL - 1) @ self.La - (mS - 1) @ self.Wa                        # output that the units have to add
        lost, gone, sep, det_dc, det, neg = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool)
        inj, dead, lists = None, None, []
        for lo, hi in SIZES:
            i = np.flatnonzero((size >= lo) & (size <= hi))
            if not i.size:
                continue
            L = np.full((i.size, int(size[i].max())), nl)
            for a, j in enumerate(i):
                L[a, :size[j]] = O[j]
            w = np.abs(np.linalg.det(np.eye(L.shape[1]) - self.H[L[:, :, None], L[:, None, :]]))
            det_dc[i] = np.log(np.maximum(w, 1e-9))
            for a in np.flatnonzero(w < 1e-4):                                 # possible islands; the tie branches stay in the linear model, and the injections of the separated buses become zero
                j, e = i[a], self.islands(O[i[a]])
                if e is None:
                    continue
                lab, K, main, ties = e
                U = np.flatnonzero(lab != main)
                z, k = g.area[U], lab[U]
                pl, ql, ps, pg = self.Pd[U] * mL[j][z], self.Qd[U] * mL[j][z], self.Ps[U] * mS[j][z], self.pg[U]
                have, need = np.bincount(k, self.cap[U], K), np.bincount(k, pl, K)
                lost[j], gone[j], sep[j] = np.where(have > 0, np.maximum(need - have, 0), need).sum(), pg.sum(), 1
                short[j] += pg.sum() + ps.sum() - pl.sum()
                rest = [l for l in O[j] if l not in ties]
                L[a] = nl; L[a, :len(rest)] = rest
                if inj is None:
                    inj, dead = np.zeros((n, 2 * nE), F4), np.zeros((n, nS), bool)
                u = pos[U]
                k = (u >= 0) & (u < nE)
                inj[j, u[k]] -= (pg + ps - pl)[k]
                inj[j, nE + u[k]] += (ql - np.where(self.at_limit[U], self.q_fix[U], 0.0))[k]
                dead[j, u[u >= 0]] = True
            lists.append((i, L))
        more, less = np.maximum(short, 0)[:, None].astype(F4), np.minimum(short, 0)[:, None].astype(F4)
        x = np.concatenate([(mL - 1).astype(F4), (mS - 1).astype(F4), more, less], 1) @ R["X0"]
        if inj is not None:
            j = np.flatnonzero(sep)
            x[j] += inj[j] @ R["Z"]
        sets = []
        for i, L in lists:                                                     # linear step: the state for which the branches out take no flow
            m, k4 = i.size, 4 * L.shape[1]
            f, t, dummy = pos[self.f1[L]], pos[self.t1[L]], np.repeat(L == nl, 4, 1)
            Rw, Cw = np.stack([f, t, f + nS, t + nS], 2).reshape(m, k4), np.stack([f, f + nE, t, t + nE], 2).reshape(m, k4)
            Rw[dummy] = 0; Cw[dummy] = 0
            D, ZC = self.Db[L], R["Z"][Cw]
            A = np.eye(k4, dtype=F4) - (D @ ZC[np.arange(m)[:, None, None], np.arange(k4)[None, :, None], Rw[:, None, :]].transpose(0, 2, 1).reshape(m, -1, 4, k4)).reshape(m, k4, k4)
            sg, ld = np.linalg.slogdet(A.astype(float))
            bad = (sg == 0) | ~np.isfinite(ld)
            A[bad] += 1e-5 * np.eye(k4, dtype=F4)
            det[i], neg[i] = np.where(bad, -30.0, ld), sg < 0
            unit = np.where(Cw >= nE, R["unit"][np.where(Cw >= nE, Cw - nE, 0)], -1)
            a, b = np.nonzero((unit >= 0) & ~dummy)
            ZC[a, b, 2 * nS + unit[a, b]] -= 1.0                               # the reactive flow of a branch that is out no longer loads the unit at its end
            xi = x[i]
            rhs = self.S0[L].reshape(m, k4) + (D @ np.take_along_axis(xi, Rw, 1).reshape(m, -1, 4, 1)).reshape(m, k4)
            w = np.clip(np.linalg.solve(A, rhs[..., None])[..., 0], -1e3, 1e3).astype(F4)
            x[i] = xi + (w[:, None] @ ZC)[:, 0]
            sets.append(dict(i=i, A=A, D=D, R=Rw, ZC=ZC))
        x = x[:, :2 * nS]
        ro, co = np.repeat(np.arange(n), size), R["place"][np.concatenate(O)]
        Pl = R["Pd"] * mL[:, R["area"]].astype(F4)
        q = dict(sets=sets, det=det, neg=neg, P=R["pg"] + more * R["up"] + less * R["down"] + R["Ps"] * mS[:, R["area"]].astype(F4) - Pl, Ql=R["Qd"] * mL[:, R["area"]].astype(F4), Pl=Pl,
                 dead=dead, ro=ro[co >= 0], co=co[co >= 0], side=np.zeros((n, R["u"].size), np.int8))

        def size_of(dx, dead):
            a = np.abs(dx) if dead is None else np.abs(dx) * ~np.concatenate([dead, dead], 1)
            return a[:, nS:].max(1), a[:, :nS].max(1)

        W = np.zeros((len(MEASURES), n))
        W[0], W[1], W[2], W[3], W[4], W[5] = sep, lost, gone, det, det_dc, neg
        (dv1, dt1), at = size_of(x, dead), {k: j for j, k in enumerate(MEASURES)}
        e = self.mismatch(R, x, q)
        W[at["mis_p0"]], W[at["mis_q0"]], W[at["dv1"]], W[at["dt1"]] = np.abs(e[4]).max(1), np.abs(e[5]).max(1), dv1, dt1
        dx, W[6], W[7] = self.correct(R, q, e, False)
        dv, dt = size_of(dx, dead)
        x = x + dx
        load, W[8:26] = (lambda a: (a[0], a[1].T))(self.measure(R, q, e))
        for k, y in (("dv2", dv), ("dt2", dt), ("dv3", dv), ("dt3", dt), ("dv", dv), ("dt", dt), ("n_corr", 1.0)):
            W[at[k]] = y
        J, go = np.arange(n), (dv > STOP_1[0]) | (dt > STOP_1[1])              # inputs that have not converged go on
        for it in range(2, N_CORR + 1):
            if it <= 3:
                go = np.flatnonzero(go)
                if not go.size:
                    break
                J, x, q = J[go], x[go], self.part(q, go, len(x))
                if it == 3:
                    step, last = step[go], last[go]
            e = self.mismatch(R, x, q)
            dx, d, s = self.correct(R, q, e, it in (2, N_CORR))
            dv, dt = size_of(dx, q["dead"])
            W[at["ratio_v"], J], W[at["ratio_t"], J] = dv / np.maximum(W[at["dv"], J], 1e-6), dt / np.maximum(W[at["dt"], J], 1e-6)
            W[at["dv"], J], W[at["dt"], J], W[at["n_corr"], J] = dv, dt, it
            if it in (2, N_CORR):
                W[6, J], W[7, J] = d, s
                load[J], a = self.measure(R, q, e)
                W[8:26, J] = a.T
            if it == 2:
                W[at["dv3"], J], W[at["dt3"], J], step, last, go = dv, dt, dx, dx, (dv > STOP_2[0]) | (dt > STOP_2[1])
            else:                                                              # extrapolation from the last two corrections (Anderson acceleration of depth one)
                df = dx - last
                a = np.clip((df * dx).sum(1) / np.maximum((df * df).sum(1), 1e-12), 1.0 - EXTRA_MAX, 0.5)[:, None]
                W[at["extra"], J] = np.maximum(W[at["extra"], J], -a[:, 0])
                step, last = dx - a * (step + df), dx
            x = x + step
        W = W.T
        return load, np.where(np.isfinite(W), W, 1e3 * SIGN)

    def safe(self, R, O, mL, mS):
        """solve, and a strong sign of stress (class 3) for an input whose small systems of equations are singular."""
        try:
            return self.solve(R, O, mL, mS)
        except np.linalg.LinAlgError:
            if len(O) > 1:
                a = [self.safe(R, O[j:j + 1], mL[j:j + 1], mS[j:j + 1]) for j in range(len(O))]
                return np.concatenate([x[0] for x in a]), np.concatenate([x[1] for x in a])
            Y = np.zeros((1, len(MEASURES)))
            Y[0, MEASURES.index("dv")] = 1e3
            return np.zeros((1, R["br"].size)), Y

    @staticmethod
    def part(q, j, n):
        """The inputs j of a batch of n."""
        new = np.full(n, -1); new[j] = np.arange(j.size)
        sets, k = [], new[q["ro"]] >= 0
        for a in q["sets"]:
            i = np.flatnonzero(new[a["i"]] >= 0)
            if i.size:
                sets.append(dict(i=new[a["i"][i]], **{x: a[x][i] for x in ("A", "D", "R", "ZC")}))
        return dict(sets=sets, ro=new[q["ro"][k]], co=q["co"][k], dead=None if q["dead"] is None else q["dead"][j], **{x: q[x][j] for x in ("det", "neg", "P", "Ql", "Pl", "side")})

    # ---------------------------------------------------------------- all inputs
    def run(self, c, O, z):
        """FEATURES of the inputs with the center lines c, the lists O of branches out, and the normal numbers z. A branch above its trip limit in a converged state is removed, and the fast model runs again, at
        most N_GEN times in all. For the measures of stress, the worst value over the topologies is kept."""
        g, s, n = self.g, self, len(O)
        O, (mL, mS) = [np.asarray(o, int) for o in O], s.I.factors(z)
        X, i, bus = np.zeros((n, len(FEATURES)), F4), np.arange(n), g.f[c]
        size = np.array([len(o) for o in O])
        all_, first = np.concatenate(O), np.r_[0, np.cumsum(size)[:-1]]
        p, r = np.abs(s.S0[:, 0]), np.abs(s.S0[:, 1])
        for j, y in enumerate((size, np.add.reduceat(p[all_], first), np.add.reduceat(r[all_], first), np.maximum.reduceat(p[all_], first), mL @ s.La / s.La.sum(), mL[i, g.area[bus]], mS[i, g.area[bus]],
                               s.V0[bus], g.kv[bus], g.area[bus])):
            X[:, j] = y
        far = np.searchsorted(FAR, np.maximum.reduceat(s.I.far[np.repeat(c, size), all_], first))
        order, ng = np.lexsort((far, c)), len(GENERAL)
        X[size > SIZES[-1][1], COL["dv"]] = 1e3                                # more branches out than the fast model can represent (practically impossible)
        order = order[size[order] <= SIZES[-1][1]]
        key, jv, jt = c[order] * 8 + far[order], MEASURES.index("dv"), MEASURES.index("dt")
        for group in np.split(order, np.flatnonzero(np.diff(key)) + 1) if order.size else ():
            R, todo = s.region(int(c[group[0]]), RADIUS[int(far[group[0]])]), group
            for gen in range(N_GEN):
                again = []
                for a in range(0, todo.size, N_BATCH):
                    j = todo[a:a + N_BATCH]
                    load, Y = s.safe(R, [O[k] for k in j], mL[j], mS[j])
                    X[j, ng:] = Y if gen == 0 else SIGN * np.maximum(SIGN * X[j, ng:], SIGN * Y)
                    trip = (load > 1) & R["inner"]
                    for k in np.flatnonzero(trip.any(1) & (Y[:, jv] < 0.02) & (Y[:, jt] < 0.05)):
                        O[j[k]] = np.union1d(O[j[k]], R["br"][trip[k]])
                        X[j[k], ng - 2] += 1; X[j[k], ng - 1] += trip[k].sum()
                        if len(O[j[k]]) <= SIZES[-1][1]:
                            again.append(j[k])
                if not again:
                    break
                todo = np.array(sorted(again))
        return X


# ------------------------------------------------------------------ score
def codes(X, edges):
    return np.stack([np.searchsorted(e, X[:, j], side="right") for j, e in enumerate(edges)]).astype(np.int64)


def fit(X, y, w, f0, n_tree, ridge, rate=0.1, depth=3, nbin=64):
    """Boosted symmetric trees as in random_accurate_runs.py (logistic loss, Newton steps, ridge penalty on the leaf values), which start from the log-odds f0 of the classes. w is the number of inputs that a run
    stands for, and the ridge has the same unit."""
    edges = [np.unique(np.quantile(X[:, j].astype(float), np.linspace(0, 1, nbin + 1)[1:-1])).astype(F4) for j in range(X.shape[1])]
    C, n, f, trees = codes(X, edges), X.shape[1], np.array(f0, float), []
    last = np.array([len(e) for e in edges])
    none = np.arange(nbin)[None] >= last[:, None]                              # cuts that do not exist
    at = C + np.arange(n)[:, None] * nbin
    for _ in range(n_tree):
        p = 1 / (1 + np.exp(-f))
        g, h = w * (p - y), w * p * (1 - p)
        leaf, tree = np.zeros(len(y), np.int64), []
        for lev in range(depth):
            k = 1 << lev
            b = (at * k + leaf).ravel()
            G, H = (np.bincount(b, np.broadcast_to(a, at.shape).ravel(), n * nbin * k).reshape(n, nbin, k).cumsum(1) for a in (g, h))
            gain = (G ** 2 / (H + ridge) + (G[:, -1:] - G) ** 2 / (H[:, -1:] - H + ridge)).sum(2)
            gain[none] = -np.inf
            j, cut = (int(a) for a in np.unravel_index(gain.argmax(), gain.shape))
            tree.append((j, cut))
            leaf = leaf * 2 + (C[j] > cut)
        v = -rate * np.bincount(leaf, g, 1 << depth) / (np.bincount(leaf, h, 1 << depth) + ridge)
        f += v[leaf]
        trees.append((tree, v))
    return dict(edges=edges, trees=trees)


def predict(model, X, f0):
    """Predicted probability of a failure."""
    C, f = codes(X, model["edges"]), np.array(f0, float)
    for tree, v in model["trees"]:
        leaf = np.zeros(len(f), np.int64)
        for j, cut in tree:
            leaf = leaf * 2 + (C[j] > cut)
        f += v[leaf]
    return 1 / (1 + np.exp(-np.clip(f, -30, 30)))


# ------------------------------------------------------------------ estimator
def classes(X):
    """Class of every input (LIMITS)."""
    x = {k: X[:, COL[k]] for k in ("v_min", "v_max", "loading")}
    x.update(last=np.maximum(X[:, COL["dv"]], X[:, COL["dt"]]), early=np.maximum(X[:, COL["dv3"]], X[:, COL["dt3"]]), load=X[:, COL["load_system"]])
    s = np.zeros(len(X), np.int8)
    for k in sorted(LIMITS):
        for name, limit in LIMITS[k].items():
            s[x[name] < limit if name == "v_min" else x[name] > limit] = k
    return s


def log_odds(s):
    """Start of the score for inputs of the classes s."""
    return np.log(P_START[s] / (1 - P_START[s]))


def second(model, X, s):
    """Probability of an AC run in the second round for inputs of the classes 2 and 3."""
    return np.minimum(1.0, np.maximum(R_NET, C_RATE * np.sqrt(predict(model, X, log_odds(s)))))


# ------------------------------------------------------------------ tasks of the workers
class W:
    """Objects of a worker: network g, start of the AC runs, inputs I, fast model F, and the processor time of their set-up."""
    g = start = I = F = None
    setup = {}


def start_worker():
    t0 = time.process_time()
    W.g = load_case()
    W.start, W.state, Ps = base_case(W.g)
    W.I = Inputs(W.g, Ps)
    W.setup = {"ac": time.process_time() - t0}


def fast():
    if W.F is None:
        t0 = time.process_time()
        W.F = FastModel(W.g, W.start, W.state, W.I)
        W.setup["fast"] = time.process_time() - t0
    return W.F


def runs(O, z):
    """AC runs: failure indicators, loss without a failure, how a failure was found, topologies solved, and seconds."""
    Pl, Ql, Ps = W.I.injections(z)
    y, loss, how, gen, sec = np.zeros(len(O), bool), np.zeros(len(O)), np.zeros(len(O), np.int8), np.zeros(len(O), np.int8), np.zeros(len(O))
    for j, o in enumerate(O):
        t0 = time.process_time()
        try:
            y[j], loss[j], a = W.g.cascade(W.start, Pl[j], Ql[j], Ps[j], np.asarray(o, int))
        except (ArithmeticError, RuntimeError, ValueError, IndexError, np.linalg.LinAlgError):
            y[j], loss[j], a = True, np.nan, "error"                           # a run that stops with a numerical error counts as a failure
        how[j], gen[j], sec[j] = HOW.index(a), W.g.generations, time.process_time() - t0
    return y, loss, how, gen, sec


def direct_task(a):
    """Direct runs i of a stage: their number, processor time, counts by number of branches out, and the inputs of the failures."""
    seed, i, n = a
    t0, rng = time.process_time(), np.random.default_rng([*seed, i])
    c, out, z = W.I.draw(rng, n)
    O = [np.flatnonzero(o).astype(np.int16) for o in out]
    y, loss, how, gen, sec = runs(O, z)
    k, f = np.array([len(o) for o in O]), np.flatnonzero(y)
    return i, dict(n=n, sec=time.process_time() - t0, sec_fail=sec[f].sum(), size=np.bincount(k, minlength=60), trips=int((gen[~y] > 1).sum()), large=int((loss > LIMIT / 2).sum()),
                   c=c[f], O=[O[j] for j in f], z=z[f], how=how[f], gen=gen[f])


def draw_task(a):
    """Inputs of one block of center lines of repetition k: fast model, classes, and the random choice of the AC runs in the classes 0 and 1. Returns these inputs and all inputs of the classes 2 and 3."""
    seed, k, b, lines, count = a
    F, t0 = fast(), time.process_time()
    rng, O, z = np.random.default_rng([*seed, k, 1, b]), [], []
    for c, m in zip(lines, count):
        o, x = W.I.draw_center(rng, c, m)
        O += o; z.append(x)
    c, z = np.repeat(lines, count), np.concatenate(z)
    t1 = time.process_time()
    X = F.run(c, O, z)
    t2 = time.process_time()
    s = classes(X)
    i = np.flatnonzero((s > 1) | (np.random.default_rng([*seed, k, 2, b]).random(s.size) < R_FIRST[s]))
    return (k, b), dict(n=s.size, count=np.bincount(s, minlength=4), c=c[i], O=[O[j] for j in i], z=z[i], X=X[i], s=s[i]), (t1 - t0, t2 - t1, time.process_time() - t2)


def ac_task(a):
    key, O, z = a
    t0 = time.process_time()
    y, loss, how, gen, sec = runs(O, z)
    return key, y, how, gen, sec + (time.process_time() - t0 - sec.sum()) / max(len(O), 1)


def fit_task(a):
    k, X, y, w, s = a
    t0 = time.process_time()
    model = fit(X, y, w, log_odds(s), N_TREE, RIDGE)
    return k, model, time.process_time() - t0


def feature_task(a):
    key, c, O, z = a
    return key, fast().run(c, O, z)


TASKS = dict(direct=direct_task, draw=draw_task, ac=ac_task, fit=fit_task, features=feature_task)


def do(a):
    return a[0], TASKS[a[0]](a[1]), dict(W.setup, pid=os.getpid())


# ------------------------------------------------------------------ stages
def store(path, x):
    with open(path + ".part", "wb") as f:
        pickle.dump(x, f, protocol=4)
    os.replace(path + ".part", path)


def stored(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def join(parts):
    """One record from the records of several tasks: arrays and lists are joined, and numbers and counts are added."""
    x = {k: sum(p[k] for p in parts) for k in ("n", "sec", "sec_fail", "size", "trips", "large")}
    return dict(x, O=[o for p in parts for o in p["O"]], **{k: np.concatenate([p[k] for p in parts]) for k in ("c", "z", "how", "gen")})


def mixed(tasks, timed):
    """The tasks with the timed direct runs spread evenly among them, so that both meet the same processors and the same load of the machine."""
    at = np.linspace(0, len(tasks), len(timed) + 2)[1:-1].astype(int).tolist()
    out = []
    for i, t in enumerate(tasks):
        while at and at[0] <= i:
            at.pop(0); out.append(timed[len(timed) - len(at) - 1])
        out.append(t)
    return out + timed[len(timed) - len(at):]


def direct_stage(pool, out, n, seed, say):
    """n direct runs in blocks that are stored one by one. An interrupted stage computes the blocks that are missing, with the same random numbers."""
    t0, nb = time.time(), -(-n // (N_TASK * N_BLOCK))
    path = lambda b: os.path.join(out, f"direct_{b:03d}.pkl")
    todo = [b for b in range(nb) if not os.path.exists(path(b))]
    size = {b: len(range(b * N_BLOCK, min((b + 1) * N_BLOCK, n // N_TASK))) for b in todo}
    part = {b: [] for b in todo}
    for _, (i, r), _ in pool.imap_unordered(do, [("direct", (seed, i, N_TASK)) for b in todo for i in range(b * N_BLOCK, b * N_BLOCK + size[b])]):
        b = i // N_BLOCK
        part[b].append((i, r))
        if len(part[b]) == size[b]:
            store(path(b), join([r for _, r in sorted(part.pop(b), key=lambda x: x[0])]))
            say(f"  direct runs: block {b + 1} of {nb} stored, {time.time() - t0:.0f} s since the start of this stage")
    return join([stored(path(b)) for b in range(nb)])


def repetitions(pool, out, K, N, n_timed, seed, say):
    """K independent repetitions of the method with N inputs each. The inputs and each of the two rounds of AC runs are stored, and an interrupted stage goes on after the last stored part with the same random numbers."""
    t0, path, lines = time.time(), lambda what, k: os.path.join(out, f"{what}_{k:02d}.pkl"), W.I.lines
    block = np.array_split(np.arange(lines.size), N_DRAW)
    timer = []

    def timed(part):                                                           # tasks of N_TASK direct runs for the processor time of one run
        return [("direct", ([*seed, 10 ** 6, part], i, N_TASK)) for i in range(n_timed[part])]

    def go(tasks, part, each):
        """Runs the tasks with timed direct runs among them and stores the times of the latter."""
        sec = []
        for what, r, setup in pool.imap_unordered(do, mixed(tasks, timed(part)) if tasks else []):
            timer.append(setup)
            if what == "direct":
                sec.append((r[0], r[1]["n"], r[1]["sec"]))
            else:
                each(*r)
        if tasks:
            old = stored(path("timed", part)) if os.path.exists(path("timed", part)) else []
            store(path("timed", part), old + sec)

    # inputs, fast model, and classes
    parts = {k: {} for k in range(K) if not os.path.exists(path("inputs", k))}
    count = {k: np.random.default_rng([*seed, k, 0]).multinomial(N, np.full(lines.size, 1 / lines.size)) for k in parts}

    def drawn(key, r, sec):
        k, b = key
        parts[k][b] = (r, sec)
        if len(parts[k]) == len(block):
            a = [parts[k][j][0] for j in range(len(block))]
            x = dict(n=sum(y["n"] for y in a), count=sum(y["count"] for y in a), O=[o for y in a for o in y["O"]], **{j: np.concatenate([y[j] for y in a]) for j in ("c", "z", "X", "s")})
            x["sec"] = dict(zip(("draw", "fast", "class"), np.sum([parts[k][j][1] for j in range(len(block))], 0)))
            store(path("inputs", k), x)
            parts[k] = None
            say(f"  repetition {k + 1}: {x['n']} inputs, by class {x['count'].tolist()}; fast model {1e6 * x['sec']['fast'] / x['n']:.0f} microseconds for an input; {time.time() - t0:.0f} s")

    go([("draw", (seed, k, b, lines[block[b]], count[k][block[b]])) for k in parts for b in range(len(block))], 0, drawn)
    if not os.path.exists(path("setup", 0)):                                   # processor time of the set-up of the workers
        setups = {s["pid"]: s for s in timer if "fast" in s}
        if not setups:
            fast(); setups[0] = W.setup
        store(path("setup", 0), list(setups.values()))

    # two rounds of AC runs
    for rnd in (1, 2):
        todo, chosen = [k for k in range(K) if not os.path.exists(path(f"round{rnd}", k))], {}
        for k in todo:
            t1, a = time.process_time(), stored(path("inputs", k))
            u = np.random.default_rng([*seed, k, 2 + rnd]).random(a["s"].size)
            if rnd == 1:
                r = np.where(a["s"] > 1, R_FIRST[a["s"]], 1.0)                 # in the classes 0 and 1, the choice has been made with the draws
                i, b = np.flatnonzero(u < r), {}
            else:
                b = stored(path("round1", k))
                r = second(b["model"], a["X"], a["s"])
                r[b["i"]] = 0.0                                                # the outcome of these inputs is known
                i = np.flatnonzero(u < r)
            chosen[k] = dict(i=i, r=r[i], y=np.zeros(i.size, bool), how=np.zeros(i.size, np.int8), gen=np.zeros(i.size, np.int8), sec=np.zeros(i.size), O=[a["O"][j] for j in i], z=a["z"][i], s=a["s"][i],
                             X=a["X"][i], main=time.process_time() - t1)

        def ran(key, y, how, gen, sec):
            k, j = key
            x = chosen[k]
            x["y"][j], x["how"][j], x["gen"][j], x["sec"][j] = y, how, gen, sec

        go([("ac", ((k, j), [x["O"][q] for q in j], x["z"][j])) for k, x in chosen.items() for j in np.array_split(np.arange(x["i"].size), N_AC) if j.size], rnd, ran)
        models = {}
        if rnd == 1 and chosen:
            rows = {k: x["s"] > 1 for k, x in chosen.items()}
            for _, (k, model, sec), _ in pool.imap_unordered(do, [("fit", (k, x["X"][rows[k]], x["y"][rows[k]].astype(float), np.minimum(1 / R_FIRST[x["s"][rows[k]]], W_MAX), x["s"][rows[k]])) for k, x in chosen.items()]):
                models[k] = dict(model=model, sec_fit=sec)
        for k, x in chosen.items():
            store(path(f"round{rnd}", k), dict({j: x[j] for j in ("i", "r", "y", "how", "gen", "sec", "s", "main")}, **models.get(k, {})))
            say(f"  repetition {k + 1}, round {rnd}: {x['i'].size} AC runs, {int(x['y'].sum())} failures; {time.time() - t0:.0f} s")
    timed_runs = [x for part in range(3) if os.path.exists(path("timed", part)) for x in stored(path("timed", part))]
    return [dict(inputs=stored(path("inputs", k)), first=stored(path("round1", k)), second=stored(path("round2", k))) for k in range(K)], timed_runs, stored(path("setup", 0))


# ------------------------------------------------------------------ analysis
def failure_weights(rep, s, X):
    """Expected weight of a failure with the class s and the features X in the estimate of a repetition. In the classes 2 and 3, the weight is 1 if the first round finds it, and the inverse of the probability of
    the second round otherwise."""
    return np.where(s < 2, 1 / R_FIRST[s], 1 + (1 - R_FIRST[s]) * (1 / second(rep["first"]["model"], X, s) - 1))


def summary(rep, setup):
    """Estimate of a repetition, its own estimate of the squared error, AC runs, failures found by class and round, and processor times."""
    a, one, two = rep["inputs"], rep["first"], rep["second"]
    w = np.concatenate([np.where(one["s"] < 2, 1 / R_FIRST[one["s"]], 1.0)[one["y"]], 1 / two["r"][two["y"]]])
    n = a["n"]
    q = w.sum() / n
    sec = dict(setup=setup, draw=a["sec"]["draw"] + a["sec"]["class"], fast=a["sec"]["fast"], ac=one["sec"].sum() + two["sec"].sum(), fit=one["sec_fit"], choice=one["main"] + two["main"])
    return dict(q=q, v=((w ** 2).sum() / n - q * q) / n, runs=one["i"].size + two["i"].size + 1, found=np.array([np.bincount(x["s"][x["y"]], minlength=4) for x in (one, two)]),
                made=np.array([np.bincount(x["s"], minlength=4) for x in (one, two)]), sec=sec, time=sum(sec.values()), count=a["count"])


def analysis(D, reps, timed, setups, X, seed, n_boot, say):
    """Results 1 to 7 of the docstring."""
    nD, kD, K, N = D["n"], len(D["c"]), len(reps), reps[0]["inputs"]["n"]
    q, s, size = kD / nD, classes(X), np.array([len(o) for o in D["O"]])
    setup = np.mean([x["ac"] + x["fast"] for x in setups if "fast" in x])
    S = [summary(r, setup) for r in reps]
    est, runs_, secs = np.array([x["q"] for x in S]), np.array([x["runs"] for x in S], float), np.array([x["time"] for x in S])
    w = np.array([failure_weights(r, s, X) for r in reps])                     # repetition x direct failure
    t = np.array([[a[1], a[2]] for a in timed], float)
    td = t[:, 1].sum() / t[:, 0].sum()
    V = (q * w.mean(1) - q * q) / N
    same = q * (1 - q) / V.mean()                                              # direct runs with the same mean squared error
    ratio, ratio_t = same / runs_.mean(), same * td / secs.mean()
    rng = np.random.default_rng(seed)
    pw = rng.poisson(1.0, (n_boot, kD)).astype(float)
    kb, pk, pt = pw.sum(1), rng.integers(K, size=(n_boot, K)), rng.integers(len(t), size=(n_boot, len(t)))
    qb, wb = kb / nD, (w @ pw.T) / kb
    Vb = np.take_along_axis((qb * wb - qb * qb) / N, pk.T, 0).mean(0)
    sb = qb * (1 - qb) / Vb
    boot, boot_t = sb / runs_[pk].mean(1), sb * t[pt, 1].sum(1) / t[pt, 0].sum(1) / secs[pk].mean(1)
    (lo, hi), (lo_t, hi_t) = (np.quantile(x, [0.01, 0.99]) for x in (boot, boot_t))
    se_d, se_m = np.sqrt(q * (1 - q) / nD), np.sqrt(V.mean() / K)
    z = (est.mean() - q) / np.hypot(se_d, se_m)
    p = 2 * stats.norm.sf(abs(z))
    chi = ((est - est.mean()) ** 2).sum() / V.mean()
    p_chi = 2 * min(stats.chi2.sf(chi, K - 1), stats.chi2.cdf(chi, K - 1))
    say(f"1. Direct sampling: {nD} AC runs, {kD} failures, risk {q:.3e} (standard error {se_d:.1e}); {1e3 * D['sec'] / nD:.1f} ms of processor time for one run, {1e3 * D['sec_fail'] / max(kD, 1):.0f} ms for a failure")
    say(f"   branches out: {(np.arange(60) * D['size']).sum() / nD:.2f} on average, only the center line in {D['size'][1] / nD:.3f} of the inputs; failures by number of branches out (1, 2, ...): {np.bincount(size)[1:].tolist()}")
    say(f"   failures found by a collapse {int((D['how'] == 1).sum())}, by the loss of separated parts and load shedding {int((D['how'] == 2).sum())}, by a numerical error {int((D['how'] == 3).sum())}; by number of topologies solved before the last one (0, 1, ...): {np.bincount(D['gen']).tolist()}")
    say(f"   runs without a failure: trips in {D['trips']}, loss above {LIMIT / 2:.0f} MWh in {D['large']}; center lines with a failure: {np.unique(D['c']).size}")
    say(f"2. Method: {K} repetitions with {N} inputs; estimates {' '.join(f'{x:.3e}' for x in est)}")
    say(f"   inputs by class (0 to 3) {np.mean([x['count'] for x in S], 0).round().astype(int).tolist()}; AC runs by class in round 1 {np.mean([x['made'][0] for x in S], 0).round().astype(int).tolist()} and round 2 "
        f"{np.mean([x['made'][1] for x in S], 0).round().astype(int).tolist()}; failures {np.mean([x['found'][0] for x in S], 0).round(1).tolist()} and {np.mean([x['found'][1] for x in S], 0).round(1).tolist()}")
    say(f"   AC runs of a repetition: {runs_.mean():.0f} ({runs_.min():.0f} to {runs_.max():.0f}), {1e6 * runs_.mean() / N:.0f} for a million inputs")
    cv, own = 100 * np.sqrt(V) / q, [100 * np.sqrt(x["v"]) / x["q"] for x in S]
    say(f"   coefficient of variation from the direct failures: {' '.join(f'{x:.2f}%' for x in cv)}; own value of the repetitions: {' '.join(f'{x:.2f}%' for x in own)}")
    say(f"3. AC runs of direct sampling with the same mean squared error: {same:.0f}. Ratio to the AC runs of the method: {ratio:.1f}, 95% interval {lo:.1f} to {hi:.1f}")
    say(f"   mean weight of a failure: {w.mean():.3f}; part of the classes 0 to 3: {' '.join(f'{(w * (s == a)).sum(1).mean() / kD:.3f}' for a in range(4))}")
    parts = {k: np.mean([x["sec"][k] for x in S]) for k in S[0]["sec"]}
    say(f"4. Processor time of a repetition: {secs.mean():.0f} s (" + ", ".join(f"{k} {v:.1f}" for k, v in parts.items()) + f"); fast model {1e6 * parts['fast'] / N:.0f} microseconds for an input")
    say(f"   one direct run {1e3 * td:.1f} ms from {t[:, 0].sum():.0f} timed runs during the repetitions. Ratio of the processor times: {ratio_t:.1f}, 95% interval {lo_t:.1f} to {hi_t:.1f}")
    say(f"5. Mean of the repetitions {est.mean():.3e} (standard error {se_m:.1e}), difference from direct sampling {100 * (est.mean() / q - 1):+.1f}%, z = {z:.2f}, p = {p:.3f}")
    say(f"   variance between the repetitions over the calculated one: {chi / (K - 1):.2f} (p = {p_chi:.3f})")
    low = int((s == 0).sum())
    say(f"6. Direct failures by class (0 to 3): {np.bincount(s, minlength=4).tolist()}; share with the smallest probability {low / kD:.4f}, 95% upper limit {stats.gamma.ppf(0.95, low + 1) / kD:.4f}")
    h = 1 - 0.05 ** (1 / kD)
    seen = lambda a: q * (1 - q) / ((q * ((1 - h) * w.mean() + h / R_FIRST[0]) - q * q) / N) * a
    say(f"   with a further kind of failure in class 0 that holds the share {h:.5f} of the risk: ratio of AC runs {seen(1 / runs_.mean()):.1f}, of processor times {seen(td / secs.mean()):.1f}")
    one = D["size"][1] / nD
    if not (size == 1).any():
        say(f"7. Against direct sampling that omits the inputs with the center line alone: ratio of AC runs {ratio * (1 - one):.1f}, of processor times {ratio_t * (1 - one):.1f}")
    else:
        say(f"7. {int((size == 1).sum())} direct failures have the center line alone, so these inputs cannot be omitted")
    say("Outcome by the rules of the docstring")
    rule = lambda x, low, limit: "yes" if low > limit else "in part" if x > limit else "no"
    say(f"   AC runs, above a hundredfold: {rule(ratio, lo, 100)}")
    say(f"   processor time, falls by a larger factor than on the 118-bus system ({FIRST_TIME}): {rule(ratio_t, lo_t, FIRST_TIME)}")
    say(f"   processor time, above a tenfold: {rule(ratio_t, lo_t, 10)}")
    say(f"   difference from direct sampling at the 1% level: {'yes' if p < 0.01 else 'no'}")
    return dict(q=q, kD=kD, nD=nD, est=est, V=V, runs=runs_, secs=secs, parts=parts, td=td, same=same, ratio=(ratio, lo, hi), ratio_t=(ratio_t, lo_t, hi_t), z=z, p=p, p_chi=p_chi, classes=np.bincount(s, minlength=4), w=w, s=s)


# ------------------------------------------------------------------ main program
def largest_loading(g, state):
    """Largest loading of a branch relative to its trip limit."""
    flow = np.maximum(*(np.abs(x) for x in g.flows(state, g.status, np.ones(g.nb, bool))))
    return float((flow / g.rate).max() / M.TRIP_FACTOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("practice", "test"), required=True)
    ap.add_argument("--procs", type=int, default=28)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    P = SIZE[a.stage]
    out = os.path.abspath(a.out or os.path.join(HERE, "build", "random_accurate_runs_2000_bus", a.stage))
    os.makedirs(out, exist_ok=True)
    program = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    mark = os.path.join(out, "program.txt")
    if os.path.exists(mark) and open(mark).read().split() != [program, a.stage]:
        raise SystemExit(f"{out} holds results of another stage or of another version of this program")
    open(mark, "w").write(f"{program} {a.stage}\n")
    log = open(os.path.join(out, "progress.txt"), "a")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n"); log.flush()

    t0 = time.time()
    say(f"{time.strftime('%Y-%m-%d %H:%M')}, stage {a.stage}, {a.procs} processes, program {program}")
    start_worker()                                                             # the main process needs the network and the inputs, but not the fast model
    say(f"base case: largest loading {largest_loading(W.g, W.state):.3f} of the trip limit, voltages {W.state.V.min():.3f} to {W.state.V.max():.3f} p.u., {int((W.state.q != 0).sum())} of {int(W.g.isreg.sum())} regulated buses at a reactive limit")
    with get_context("spawn").Pool(a.procs, initializer=start_worker) as pool:
        reps, timed, setups = repetitions(pool, out, P["repetitions"], P["inputs"], P["timed"], [P["seed"] + 1], say)
        D = direct_stage(pool, out, P["direct"], [P["seed"]], say)
        order = np.argsort(D["c"], kind="stable")
        X = np.zeros((len(order), len(FEATURES)), F4)
        for _, (j, x), _ in pool.imap_unordered(do, [("features", (j, D["c"][j], [D["O"][i] for i in j], D["z"][j])) for j in np.array_split(order, max(1, len(order) // 20)) if j.size]):
            X[j] = x
    lines = [f"stage {a.stage}, program {program}"]

    def report(text):
        say(text); lines.append(text)

    res = analysis(D, reps, timed, setups, X, P["seed"] + 2, N_BOOT, report)
    store(os.path.join(out, "results.pkl"), dict(res, X=X))
    open(os.path.join(out, "results.txt"), "w").write("\n".join(lines) + "\n")
    say(f"results in {out}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
