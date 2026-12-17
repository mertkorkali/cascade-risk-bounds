#!/usr/bin/env python3
"""AC quasi-steady-state (QSS) cascades: checks of the model ac_cascade_model.py, its run time on the IEEE 118-bus and the 2,000-bus
synthetic Texas system (ACTIVSg2000), and its hour-of-day risk curve on the 118-bus system next to that of the DC model.

Run, from the repository folder: python3 -I ac_model_studies/model_tests/ac_model_tests.py followed by
  all                  all stages, in the order validate, time118, time2000, hours, tables
  hours --procs 29     one stage (any of the five names)
  all --quick          small test with other seeds; writes only to build/run_ac_qss_quick/
The timing stages need an idle machine and accept a timing only under the conditions stated below. The script ends with exit
code 1 if a stage is not complete. numpy and scipy only.

Preset on December 12, 2026, before any archived run of this script. Values chosen after a quick test are marked (Q), and
those added after a review of the code on the same day are marked (R), each with the reason. Quick tests and the
review used other seeds, small samples, and at most six processes. They also printed risk estimates (at most 4,000 runs at
each hour). No (Q) value was chosen on their basis. Two (R) changes concern the model: the schedule covers losses, and a
second collapse rule is used. Their effects were known from tests before they were adopted: both lower the AC risk, and the
losses also change the DC risk at a few hours, up or down. They were adopted for the reasons stated below and not for these
effects.

Data (folder dl/, parsed as text, never executed; the script stops if a file has another sha256)
  case118.m                  MATPOWER data folder; network, units, loads, and voltage set points of the 118-bus system
                             sha256 bc2e6f22b4b9e776572885ee4b50e4f4ab2ee0c5577e9126e86d906f14c4b5f7
  pglib_opf_case118_ieee.m   PGLib-OPF v23.07; rateA of its 186 branches, the ratings used here. The library assigned them by
                             a statistical model; they are published benchmark values, not the ratings of real lines.
                             sha256 b1af0833849040c04babc3700631cff0d9afa66b79c5d3e13ae79bdf516cec78
  case_ACTIVSg2000.m         MATPOWER data folder; the 2,000-bus system with ratings, dispatch, and solved voltages
                             sha256 8d00618de8fd10bf35a599f59d2deebfecd0d86e28fcff73219ad7c4ebab860b
  pglib_opf_case118_ieee_acpf_solution_p_and_v.json
                             test data of the Egret package; a published AC power-flow solution of the PGLib case
                             sha256 ce8f17acaca1fd028d8cf6c944ca8273fd076a1f71f3b8611c3d81d2b36e624f

Model. ac_cascade_model.py, whose docstring states every rule. Trip factor 1.5 times rateA (sensitivity case 1.25), at most 20
generations of trips.

Operating points
  118-bus system: the 24 hours of dc_cascade_model.py, with its load profile, solar output at 25 load buses, zonal forecast errors
  (lognormal load errors of 3% and normal solar errors of 15%), hourly copula loading LAMBDA_H, and initiating events (no
  outage with probability 0.5, one random branch with 0.25, two distinct random branches with 0.25), all through the functions
  of Grid118, so the same Gaussian vector U gives the same errors and outages in the AC and the DC model. Reactive loads scale
  with active loads; solar output is at unity power factor. The schedule of each hour is the DC OPF of Grid118 (linear costs,
  each unit at most at 90% of its capacity) with the PGLib ratings as branch limits. Units with a positive schedule are
  committed for active power; every unit regulates voltage within its reactive limits, at the set points of case118.m.
    Losses (R). The OPF of Grid118 covers the load without losses, so the losses of the AC base case (85 to 162 MW) would come
    out of the reserve of the AC model only. The OPF of each hour is therefore solved N_LOSS = 3 more times, with all loads
    multiplied by 1 + s, where s is the ratio of losses to load in the AC base case of the schedule before. After the last
    time, the scheduled losses differ from those of the base case by about 0.1 MW or less. The DC model of the cascades counts
    the same losses as additional load in proportion to load, as its OPF does, and its ENS is divided by 1 + s. Both models
    thus start from the same schedule with the same reserve. (With the new schedule alone, the DC model would give up the
    scheduled losses at its first step and keep 85 to 162 MW more reserve than the AC model.)
    What the schedule does not cover. The OPF ignores reactive flows and the place of the losses, so a base case may exceed a
    rating; the script prints by how much and changes nothing. The schedule is not secure against single outages. The reserve
    of an hour depends on which units the OPF uses, since a unit with a small output adds its whole capacity to it. At
    15 h, for example, covering the losses commits one more unit, and the reserve of the AC model rises from 433 to 750 MW.
  2,000-bus system: the loads, schedule, and voltage set points of the case file, a peak-load case. Units in service with a
  positive schedule are committed. The only forecast error is one lognormal factor on all loads with a relative standard
  deviation of 3%, so that runs differ.

Two collapse rules (R). Where an island has no power-flow solution, the load that is lost follows from an assumption and not
from the AC equations. Stage hours uses two rules, which ac_cascade_model.py describes: the uniform rule, which was preset
first, and the local rule. The second was added after the review showed that the uniform rule sheds the load of the whole island
when a small area collapses, and that it acted in 83% of the AC exceedances of 250 MWh and in at least 98% of those of 500 MWh and
more (trip factor 1.5, schedule without losses). An AC result is stated only if it holds under both rules, and then with both
values. Two numbers do not depend on the rule: the share of runs in which ENS > l and no collapse rule acted is a lower bound
of Pr(ENS > l) for every such rule, and this share plus the share of runs in which a rule acted is an upper bound. The
comparison with the DC model is also made with these two bounds.
  The local rule is not used on the 2,000-bus system. Its shunts (18,309 Mvar) stay connected when a rule lowers the load,
  and in 14 test cases no power flow converged at 70% of the load or less, so the search of the local rule often fails there for
  a numerical reason. For the same reason, the uniform rule often sheds all load of this system. Its ENS is not a risk, and
  its time is also given for the runs in which the rule did not act. On the 118-bus system, the search worked in all of 295
  test cases: below the highest load level with a solution, every lower level had one too.

Stages
  validate  (a) Power flow of case118.m as given (slack at its reference bus, reactive limits on) against the voltages stored
            in its bus matrix, and the power mismatch of the stored voltages themselves.
            (b) The same for ACTIVSg2000, with the slack shared by the committed units and with the slack at the reference
            bus, and its branch flows against the stored flows.
            (c) Power flow of the PGLib case with the generation and voltages of the published solution (no reactive limits,
            slack at the reference bus), against that solution.
            (d) For N_BAL = 20 random cascades of each system, from severe events (class ii below), the largest errors of
            initial load = served + shed load; generation = served load + losses; active and reactive power balance of every
            energized bus, recomputed from branch flows; and the reactive limits. On the 118-bus system with both collapse
            rules (R). On the 2,000-bus system, the severe events of the tests caused no further trips, so this check is
            repeated with 20 stressed events (class iv below; R). The check also counts the buses that end on the wrong side
            of a reactive limit, for example an island of one bus whose unit cannot absorb the output of its shunt.
            (e) Power flows that do not converge. In N_FAIL = 2,000 runs of the 118-bus system at 19 h with trip factor 1.25
            and in 60 regional events (class iii below) of the 2,000-bus system (Q: the events in which the collapse rule acts
            often enough for a check), every island in which the collapse rule acts is solved again by continuation, from 2%
            of its load up to its full load in steps of 2%, each step started from the last solution found. The check counts
            the islands in which continuation finds a solution at full load, where the rule should not have acted, and at the
            lowest level at which the rule found none. For the local rule (R, 118-bus system) it also counts how often the last
            solution of continuation has its largest angle difference at the branch that the rule opened.
            (f) Cascade logic. With resistances, charging, shunts, and reactive loads set to zero, all voltages held at
            1 p.u., and loads, capacities, and ratings scaled by 0.02, the AC model must reproduce the DC model as it is used
            in stage hours, with losses as additional load (R). The check compares outages and ENS of 2,000 runs at 12 h and at
            19 h with trip factor 1.25.
  time118, time2000
            Wall-clock time of single runs, each on one core, one run after another in at most 8 processes at once. Reading
            the case and solving the base case are excluded, as are 5 warm-up runs of each process; the cache of topologies is
            emptied before every timed run. Classes of events: (i) the mixture of dc_cascade_model (0, 1, or 2 random branches),
            2,000 runs; (ii) severe events, 20 distinct random branches at once, 500 runs; (iii) regional events, the 20
            branches nearest to a random branch in number of lines, 500 runs (Q: added since the 20 random outages of class
            ii caused no further trip in the test runs of the 2,000-bus system, so they do not show the time of a long
            cascade); (iv) on the 2,000-bus system only, stressed events, which are regional events with trip factor 1.0, 500
            runs (R: in the review, 42 of 100 such events had further trips, against 27 of 200 in class iii). The 118-bus
            system runs at 19 h, and a run in which the collapse rule acts is timed with the uniform and with the local rule.
            Output: mean time with a 95% interval (normal approximation), median, 95th percentile, maximum; number and mean
            time of the runs with at least one further trip, and of those among them without the collapse rule; power flows and
            Newton iterations of a run, share of power flows that did not converge, share of runs in which the collapse rule
            acted, time of one power flow (total time over the number of power flows), and time of the base-case power flow
            from a flat start (median of 50).
            Conditions (R). A stage starts when the load average of the last minute is below LOAD_MAX = 8; it waits for this at
            most --wait minutes (15), and otherwise it is not run. The timing is accepted if the CPU time of the timed runs is
            also at least CPU_MIN = 95% of their wall-clock time. Only an accepted timing is stored, and the first accepted one
            is kept. With --quick, the stage always runs, and its timing is stored in any case.
            Reading. Most runs of the mixture have no further trip and need one power flow, so the mean of a class and the mean
            over the runs with further trips are always stated separately, the second with the number of runs. The times are
            those of this simple model, which has no line temperatures, redispatch, or relay dynamics.
  hours     N = 200,000 runs (--n, rounded up to whole chunks) at each of the 24 hours of the 118-bus system, with common
            random numbers across hours, models, trip factors, and collapse rules: run i uses the same vector U_i
            everywhere. The AC model and the DC model of dc_cascade_model use the same schedule, losses, ratings, trip factor, and
            U. The U_i come in chunks of 1,000 rows, chunk k from default_rng(SeedSequence(SEED_HOURS).spawn(n_chunks)[k]).
            Each chunk is stored in build/run_ac_qss/hours/, so a rerun continues; a stored chunk is reused only if the code
            of the two model files, of the 118-bus system, and of this stage, the schedule, the losses, the ratings, the
            data, and the settings are the same (R; comments and docstrings do not count). A run whose largest loading at
            the first check is at most 1.25 is the same for both trip factors, and a run in which the collapse rule does not
            act is the same for both rules; such a run is computed once.
  tables    Base case of each hour with its reserve. Pr(ENS > l) for l = 100, 250, 500, 750, 1,000, and 1,500 MWh at each hour
            for the AC model with each collapse rule and for the DC model, with 95% Clopper-Pearson intervals (for each hour
            and threshold separately). For every hour and threshold (R): the probability that ENS > l and no collapse rule
            acted, and the share of the exceedances in which it acted. All 186 single outages of each hour at forecast load
            (R): how many shed more than 100 and 500 MWh, whether the collapse rule acted, and the value of Pr(ENS > l) that
            these outages alone imply. A summary over both collapse rules: the hours of the largest and the smallest value,
            how often the hour of the largest value remains the same in 2,000 bootstrap resamples of the chunks, the ratio
            of the two values, and the ratio of the daily means of the AC and the DC model, with 95% intervals from the same
            resamples (the choice of the two hours is not resampled; no ratio is given when the smaller count is zero).
            Reading (R). The intervals cover the sampling error only. They do not cover the choice of schedule, ratings, trip
            factor, or collapse rule, which changes the values more. At 100 MWh, the value of an hour is mainly the number of
            its critical single outages, which depends on the schedule. The base cases and the single outages involve no
            random numbers, so their values were already known from the quick tests.
            Files. tables/ac_model_studies/ac_hours.dat (AC, uniform rule), ac_hours_local.dat (AC, local rule), ac_hours_dc.dat (DC
            with the same ratings), and ac_outages.dat (critical single outages) for the trip factor 1.5, the same four with
            the ending _f125 for 1.25, ac_base.dat (net load, reserve, and base case of each hour), and ac_time.dat (accepted
            timings only; without both, this stage ends as not complete). In the hourly tables, all values are in percent: p,
            lo, hi are Pr(ENS > l) and its interval, free is the probability that ENS > l and no collapse rule acted, acted
            is the share of the exceedances in which it acted (nan without exceedances), collapse is the probability that it
            acted, and lost that an island lost all load by it. Counts by hour and chunk are stored in
            build/run_ac_qss/hours_counts.npz. This stage rewrites the tables from the
            stored results in less than a minute.

Seeds (numpy SeedSequence entropies): 2026121231 validate, 2026121232 time118, 2026121233 time2000, 2026121234 hours,
2026121235 bootstrap; with --quick, 100 is added to each.
"""
import argparse
import ast
import hashlib
import inspect
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
from multiprocessing import get_context
import scipy
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import ac_cascade_model as acqss  # noqa: E402
import dc_cascade_model as c118  # noqa: E402

# ------------------------------------------------------------------ parameters (stated in the docstring)
CASE118, PGLIB118, TEXAS, EGRET = ("case118.m", "pglib_opf_case118_ieee.m", "case_ACTIVSg2000.m",
                                   "pglib_opf_case118_ieee_acpf_solution_p_and_v.json")
SHA256 = {CASE118: "bc2e6f22b4b9e776572885ee4b50e4f4ab2ee0c5577e9126e86d906f14c4b5f7",
          PGLIB118: "b1af0833849040c04babc3700631cff0d9afa66b79c5d3e13ae79bdf516cec78",
          TEXAS: "8d00618de8fd10bf35a599f59d2deebfecd0d86e28fcff73219ad7c4ebab860b",
          EGRET: "ce8f17acaca1fd028d8cf6c944ca8273fd076a1f71f3b8611c3d81d2b36e624f"}
FACTOR, FACTOR_SENS = acqss.TRIP_FACTOR, 1.25
THR = np.array([100.0, 250.0, 500.0, 750.0, 1000.0, 1500.0])
H_TIME = 19
SIG_TEXAS = 0.03
N_LOSS = 3
QUIET = dict(sig_load=0.0, sig_solar=0.0)                               # forecast conditions, no errors
N_SEVERE_OUT = 20
CLASSES = {"118": ("mixture", "severe", "regional"), "2000": ("mixture", "severe", "regional", "stressed")}
N_TIME = dict(mixture=2000, severe=500, regional=500, stressed=500)
FACTOR_STRESSED = 1.0
TIME_PROCS, WARM_UP, N_BASE_PF = 8, 5, 50
LOAD_MAX, CPU_MIN = 8.0, 0.95
THR_OUTAGES = (100.0, 500.0)
N_BAL, N_FAIL, N_FAIL_TEXAS, N_LOGIC, LOGIC_SCALE = 20, 2000, 60, 2000, 0.02
CHUNK = 1000
B_BOOT = 2000
SEED_VAL, SEED_T118, SEED_T2000, SEED_HOURS, SEED_BOOT = 2026121231, 2026121232, 2026121233, 2026121234, 2026121235
RULE_NAMES = ("uniform", "local")                                       # collapse rules of ac_cascade_model.py
COUNT_KEYS = ("pf", "iter", "flat", "root", "nonconv", "uvls", "collapse", "blackout", "open", "ngen", "nlost")
TIME_KEYS = ("class", "run", "seconds", "cpu_seconds", "seconds_local", "outages", "ens", "ngen_local") + COUNT_KEYS
T0 = time.time()


def _warning(message, category, filename, lineno, line=None):
    return f"{category.__name__}: {message}\n"


def _traceback(kind, value, tb):
    """Error messages without the folder names of this computer."""
    text = "".join(traceback.format_exception(kind, value, tb))
    sys.stderr.write(text.replace(HERE + os.sep, "").replace(sys.prefix, "python"))


warnings.formatwarning, sys.excepthook = _warning, _traceback


def say(text=""):
    print(text, flush=True)


def stamp():
    return f"[{time.time() - T0:7.1f} s]"


def dl(name):
    return os.path.join(HERE, "dl", name)


def processor():
    """Name of the processor, for the record of the timing."""
    try:
        name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
        name = name.stdout.strip()
    except Exception:
        name = ""
    return f"{name or platform.machine()}, {os.cpu_count()} cores"


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def code_hash(*objects):
    """Hash of the code of the two model files and of the given functions and classes of this script. Comments and docstrings do
    not count, so that a change of wording does not discard stored results."""
    text = [inspect.getsource(o) for o in (acqss, c118) + objects]
    for i, t in enumerate(text):
        tree = ast.parse(t)
        for x in ast.walk(tree):
            if isinstance(x, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(x) is not None:
                x.body = x.body[1:]
        text[i] = ast.dump(tree)
    return hashlib.sha256("".join(text).encode()).hexdigest()[:16]


def stored(path, config):
    """True if the file exists and was written with the same configuration."""
    if not os.path.isfile(path):
        return False
    try:
        with np.load(path) as z:
            return str(z["config"]) == config
    except Exception:
        return False


# ------------------------------------------------------------------ the two systems
class System118:
    """IEEE 118-bus system at the given hours of dc_cascade_model, for the AC model (grid) and the DC model (dc)."""

    def __init__(self, hours=range(24)):
        self.dc = c118.Grid118(dl(CASE118), verbose=False)
        self.rate = c118.parse_matpower(dl(PGLIB118))["branch"][:, 5].copy()
        self.grid = acqss.ACGrid(c118.parse_matpower(dl(CASE118)))
        self.mva = self.grid.base
        self.grid.rate = np.where(self.rate > 0, self.rate, np.inf) / self.mva
        self.dc.Pg0, self.dc.F0 = np.full((24, self.dc.ng), np.nan), np.full((24, self.dc.nl), np.nan)
        self.loss, self.loss_gap = np.zeros(24), np.full(24, np.nan)       # scheduled losses as a share of the load; gap in MW
        self.start, self.base = {}, {}
        for h in hours:
            Pl, Ql, Ps = (x[0] for x in self.inputs(h, np.zeros((1, self.dc.udim)), **QUIET))
            share = 0.0                                                    # the first OPF covers load only
            for _ in range(N_LOSS + 1):
                self.loss[h], self.dc.rating = share, self.rate.copy()
                Pg, F = self.with_losses(h, lambda: self.dc.dcopf(h))
                comm = Pg > 1e-6
                start, base = self.grid.base_state(np.where(comm, Pg, 0.0) / self.mva, comm, Pl, Ql, Ps)
                st = base["state"]
                share = (st.Pg.sum() + st.Ps.sum() - st.Pl.sum()) / Pl.sum()
            self.dc.Pg0[h], self.dc.F0[h], self.start[h], self.base[h] = Pg, F, start, base
            self.loss_gap[h] = (share - self.loss[h]) * Pl.sum() * self.mva

    def with_losses(self, h, call):
        """Calls the DC model with the scheduled losses as additional load, in proportion to load."""
        load = self.dc.Pload[h].copy()
        self.dc.Pload[h] = (1.0 + self.loss[h]) * load
        try:
            return call()
        finally:
            self.dc.Pload[h] = load

    def inputs(self, h, U, **kw):
        """Loads and solar output (p.u., runs by buses) for the Gaussian vectors U, as in Grid118.simulate."""
        mL, mS = self.dc.errors(U, float(c118.LAMBDA_H[h]), **kw)
        mb = mL[:, self.dc.zone]
        Ps = self.dc.Psol[h][None, :] * mS[:, np.maximum(self.dc.solar_zone_index, 0)]
        return self.dc.Pload[h] * mb / self.mva, self.grid.Qd * c118.LOAD_PROFILE[h] * mb, Ps / self.mva

    def dc_run(self, h, U, factor, **kw):
        """Results of the DC model with losses as additional load; ens counts the load that is shed without its losses."""
        self.dc.rating = factor * self.rate
        r = self.with_losses(h, lambda: self.dc.simulate(h, float(c118.LAMBDA_H[h]), U, **kw))
        return dict(r, ens=r["ens"] / (1.0 + self.loss[h]))


class SystemTexas:
    """ACTIVSg2000 with the loads, schedule, and set points of the case file."""

    def __init__(self):
        g = self.grid = acqss.ACGrid(c118.parse_matpower(dl(TEXAS)))
        self.mva = g.base
        self.comm = g.unit_on & (g.Pg_case > 0)
        self.zero = np.zeros(g.nb)
        self.start, self.base = g.base_state(g.Pg_case * self.comm, self.comm, g.Pd, g.Qd, self.zero)


def outage_sets(g, kind, n, rng):
    """Initiating outages of the class severe and of the classes regional and stressed, as a list of branch index arrays."""
    if kind == "severe":
        return [rng.choice(g.nl, N_SEVERE_OUT, replace=False) for _ in range(n)]
    adj = csr_matrix((np.ones(2 * g.nl), (np.r_[g.f, g.t], np.r_[g.t, g.f])), shape=(g.nb, g.nb))
    sets = []
    for l in rng.integers(g.nl, size=n):
        d = dijkstra(adj, unweighted=True, indices=[g.f[l], g.t[l]]).min(0)
        far, near = np.maximum(d[g.f], d[g.t]), np.minimum(d[g.f], d[g.t])
        sets.append(np.lexsort((np.arange(g.nl), near, far))[:N_SEVERE_OUT])
    return sets


def event_inputs(name, system, kind, n, seed_seq):
    """Function i -> (start, Pl, Ql, Ps, outages) for the n runs of one class of events of one system."""
    rng = np.random.default_rng(seed_seq)
    g = system.grid
    if name == "118":
        U = rng.standard_normal((n, system.dc.udim))
        Pl, Ql, Ps = system.inputs(H_TIME, U)
        out = [np.flatnonzero(o) for o in system.dc.initiating(U)[0]] if kind == "mixture" else outage_sets(g, kind, n, rng)
        return lambda i: (system.start[H_TIME], Pl[i], Ql[i], Ps[i], out[i])
    mult = np.exp(SIG_TEXAS * rng.standard_normal(n) - 0.5 * SIG_TEXAS ** 2)
    if kind == "mixture":
        v = rng.random(n)
        m = (v >= c118.P_NONE).astype(int) + (v >= c118.P_NONE + c118.P_ONE)
        out = [rng.choice(g.nl, k, replace=False) for k in m]
    else:
        out = outage_sets(g, kind, n, rng)
    return lambda i: (system.start, g.Pd * mult[i], g.Qd * mult[i], system.zero, out[i])


# ------------------------------------------------------------------ stage validate
def deg(x):
    return np.rad2deg(np.abs(x))


def case_flow(g, Pg, comm, limits, single_slack, st=None):
    """One power flow of a case file's loads from a flat start; returns the state, the convergence flag, and the counts."""
    st = acqss.State(V=np.ones(g.nb), th=np.zeros(g.nb), q=np.zeros(g.nb, int), Pg=Pg, comm=comm, Pl=g.Pd, Ql=g.Qd,
                     Ps=np.zeros(g.nb))
    g.flat(st, np.ones(g.nb, bool))
    n = dict.fromkeys(acqss.COUNTS, 0)
    ok = g.newton(g.topology(g.status), st, np.ones(1, bool), n, limits=limits, single_slack=single_slack)
    st.th += g.Va[g.ref] - st.th[g.ref]
    return st, bool(ok[0]), n


def injections(g, st, ins, on):
    """Complex power leaving every bus through its branches and shunt, from the branch flows (not the admittance matrix)."""
    Sf, St = g.flows(st, ins, on)
    s = (np.where(on, st.V, 0.0) ** 2) * np.conj(g.ysh)
    np.add.at(s, g.f, Sf)
    np.add.at(s, g.t, St)
    return s


def balance_errors(g, r, load0):
    """Largest errors of the balances of check (d) for the final state of a run (MW, Mvar, p.u.), and the number of buses on the
    wrong side of a reactive limit with the largest load (MW) of their islands."""
    st, on = r["state"], r["on"]
    s = injections(g, st, r["ins"], on)
    Pg = np.bincount(g.gbus, st.Pg * st.comm, g.nb)
    dP = np.where(on, Pg + st.Ps - st.Pl - s.real, 0.0)
    need = s.imag + st.Ql                                          # reactive output needed at each bus
    free = g.isreg & (st.q == 0) & on
    dQ = np.where(on & ~free, need - np.where(g.isreg, np.where(st.q > 0, g.Qmax, g.Qmin), 0.0), 0.0)
    over = np.where(free, np.maximum(need - g.Qmax, g.Qmin - need), 0.0)
    tol = 2 * acqss.LIMIT_TOL
    wrong = on & g.isreg & (((st.q > 0) & (st.V > g.Vset + tol)) | ((st.q < 0) & (st.V < g.Vset - tol)))
    lab = g.topology(r["ins"])[1]
    island = np.bincount(lab, st.Pl)[lab]                          # load of the island of each bus
    gen, served, losses = (st.Pg * st.comm).sum() + st.Ps.sum(), st.Pl.sum(), s.real.sum()
    b = g.base
    return dict(load=abs(load0 - served - r["ens"] / b) * b, generation=abs(gen - served - losses) * b,
                bus_p=np.abs(dP).max() * b, bus_q=np.abs(dQ).max() * b, limit=max(over.max(), 0.0) * b,
                set_point=np.abs(np.where(free, st.V - g.Vset, 0.0)).max(), wrong=int(wrong.sum()),
                wrong_load=np.where(wrong, island, 0.0).max() * b)


def continuation(g, top, start, k):
    """Highest load level (share of the load of island k) with a solution, going up in steps of 2% to full load, and this
    solution. Each power flow starts from the last solution found, and the first ones from a flat start."""
    lab, K = top[1], top[2]
    m, act, cur, best = lab == k, np.arange(K) == k, None, 0.0
    for x in np.arange(1, 51) / 50:
        st = (start if cur is None else cur).copy()
        st.Pl, st.Ql = np.where(m, start.Pl * x, start.Pl), np.where(m, start.Ql * x, start.Ql)
        if cur is None:
            g.flat(st, m)
        if g.newton(top, st, act, dict.fromkeys(acqss.COUNTS, 0))[k]:
            cur, best = st, x
    return best, cur


def failure_check(g, runs, factor, local):
    """Runs the given inputs and repeats by continuation every island in which a collapse rule acted. Counts: islands; those
    that lost all load; those with a solution at full load, at the lowest level at which the rule found none, and at no level;
    branches opened by the local rule, and those that have the largest angle difference in the last solution found too."""
    g.failures = []
    for inp in runs:
        g.run(*inp, factor=factor, local=local)
    fails, g.failures = g.failures, None
    n = dict(islands=len(fails), lost=0, full=0, level=0, none=0, opened=0, same=0)
    with np.errstate(all="ignore"):
        for top, start, k, level, branch, lost in fails:
            best, st = continuation(g, top, start, k)
            n["lost"] += int(lost)
            n["full"] += int(best == 1.0)
            n["level"] += int(best >= level - 1e-9)
            n["none"] += int(best == 0.0)
            if branch is not None:
                n["opened"] += 1
                n["same"] += int(st is not None and g.widest(top, st, k) == branch)
    return n


def dc_limit(system):
    """The AC model on a lossless copy of the 118-bus system with all voltages held at 1 p.u. and everything scaled down."""
    mpc = c118.parse_matpower(dl(CASE118))
    bus, gen, br = mpc["bus"].copy(), mpc["gen"][:, :10].copy(), mpc["branch"].copy()
    bus[:, 2] *= LOGIC_SCALE
    bus[:, 3:6] = 0.0
    gen[:, 8] *= LOGIC_SCALE
    gen[:, 5] = 1.0
    extra = np.zeros((len(bus), 10))                                 # a unit without output holds the voltage of every bus
    extra[:, 0], extra[:, 5], extra[:, 7] = bus[:, 0], 1.0, 1.0
    gen = np.vstack([gen, extra])
    gen[:, 3], gen[:, 4] = 1e6, -1e6
    br[:, 3] *= np.where(br[:, 8] == 0, 1.0, br[:, 8])
    br[:, 2] = br[:, 4] = br[:, 8] = 0.0
    g = acqss.ACGrid(dict(mpc, bus=bus, gen=gen, branch=br))
    g.rate = LOGIC_SCALE * system.rate / g.base
    return g, np.zeros(len(extra), bool)


def stage_validate(args, build):
    say(f"\n{stamp()} stage validate")
    ss = np.random.SeedSequence(args.seeds[0]).spawn(6)
    quick = args.quick
    res = {}
    # (a)
    s118 = System118()
    g = s118.grid
    st, ok, n = case_flow(g, g.Pg_case, g.unit_on, True, True)
    dv, da = np.abs(st.V - g.Vm), deg(st.th - g.Va)
    o = np.argsort(-dv)
    say(f"(a) case118.m, flat start, slack at bus {g.bus_id[g.ref]}, reactive limits on: converged {ok}, {n['iter']} iterations, "
        f"{int((st.q != 0).sum())} buses at a reactive limit, slack output "
        f"{(np.bincount(g.gbus, g.Pg_case, g.nb)[g.ref] + st.p[0]) * g.base:.2f} MW")
    say(f"    against the stored voltages: largest magnitude difference {dv[o[0]]:.5f} p.u. (bus {g.bus_id[o[0]]}), without "
        f"that bus {dv[o[1]]:.5f} p.u. (bus {g.bus_id[o[1]]}); largest angle difference {da.max():.4f} degrees "
        f"(bus {g.bus_id[da.argmax()]})")
    res["a"] = dict(dv=dv[o[0]], bus=int(g.bus_id[o[0]]), dv2=dv[o[1]], da=da.max())
    for label, Vm in (("as stored", g.Vm), (f"with the magnitude of bus {g.bus_id[o[0]]} replaced by the solution",
                                            np.where(np.arange(g.nb) == o[0], st.V, g.Vm))):
        s = injections(g, acqss.State(V=Vm, th=g.Va), g.status, np.ones(g.nb, bool))
        eP = np.where(np.arange(g.nb) == g.ref, 0.0, np.bincount(g.gbus, g.Pg_case, g.nb) - g.Pd - s.real) * g.base
        eQ = np.where(g.isreg, 0.0, -g.Qd - s.imag) * g.base
        a, b = np.abs(eP).argmax(), np.abs(eQ).argmax()
        say(f"    mismatch of the stored voltages {label}: active power at most {np.abs(eP[a]):.2f} MW (bus {g.bus_id[a]}), "
            f"reactive power at buses without a unit at most {np.abs(eQ[b]):.2f} Mvar (bus {g.bus_id[b]})")
    # (b)
    tx = SystemTexas()
    g = tx.grid
    br = c118.parse_matpower(dl(TEXAS))["branch"]
    for single, text in ((False, "slack shared by the committed units"), (True, "slack at the reference bus")):
        st, ok, n = case_flow(g, g.Pg_case * tx.comm, tx.comm, True, single)
        Sf, St = g.flows(st, g.status, np.ones(g.nb, bool))
        dS = max(np.abs(Sf * g.base - (br[:, 13] + 1j * br[:, 14])).max(),
                 np.abs(St * g.base - (br[:, 15] + 1j * br[:, 16])).max())
        dv, da = np.abs(st.V - g.Vm).max(), deg(st.th - g.Va).max()
        say(f"(b) ACTIVSg2000, flat start, {text}: converged {ok}, {n['iter']} iterations, buses at the upper and lower reactive "
            f"limit {int((st.q > 0).sum())} and {int((st.q < 0).sum())}; largest differences from the stored solution: magnitude "
            f"{dv:.2e} p.u., angle {da:.4f} degrees, branch flow {dS:.3f} MVA")
        res["b_single" if single else "b"] = dict(dv=dv, da=da, dS=dS)
    # (c)
    g = acqss.ACGrid(c118.parse_matpower(dl(PGLIB118)))
    with open(dl(EGRET)) as f:
        sol = json.load(f)
    vm, va = (np.array([sol[k][str(b)] for b in g.bus_id]) for k in ("vm", "va"))
    pg, qg = (np.array([sol[k][str(i + 1)] for i in range(g.ng)]) / g.base for k in ("pg", "qg"))
    st, ok, n = case_flow(g, g.Pg_case, g.unit_on, False, True)
    u = int(np.flatnonzero(g.gbus == g.ref)[0])
    slack = g.Pg_case[u] + st.p[0]
    qb = injections(g, st, g.status, np.ones(g.nb, bool)).imag + g.Qd
    dv, da, dq = np.abs(st.V - vm).max(), deg(st.th - st.th[g.ref] - np.deg2rad(va)).max(), np.abs(qb[g.gbus] - qg).max()
    say(f"(c) PGLib case, no reactive limits, slack at bus {g.bus_id[g.ref]}: converged {ok}, {n['iter']} iterations; largest "
        f"differences from the published solution: magnitude {dv:.2e} p.u., angle {da:.2e} degrees, reactive output "
        f"{dq * g.base:.2e} Mvar; slack output {slack * g.base:.3f} MW against {pg[u] * g.base:.2f} MW")
    res["c"] = dict(dv=dv, da=da, dq=dq * g.base)
    # (d)
    for name, system, sq, kind, fac in (("118", s118, ss[0], "severe", FACTOR), ("2000", tx, ss[1], "severe", FACTOR),
                                        ("2000", tx, ss[1], "stressed", FACTOR_STRESSED)):
        inp = event_inputs(name, system, kind, N_BAL, sq)
        worst, info, rules = {}, [], (False, True) if name == "118" else (False,)
        for i in range(N_BAL):
            for local in rules:
                r = system.grid.run(*inp(i), factor=fac, local=local, keep_state=True)
                info.append((r["ngen"], r["nlost"], r["ens"], r["collapse"] > 0, r["open"], local))
                for k, v in balance_errors(system.grid, r, inp(i)[1].sum()).items():
                    worst[k] = max(worst.get(k, 0), v)
        info = np.array(info, float)
        first = info[info[:, 5] == 0]
        say(f"(d) {name}-bus system, {N_BAL} {kind} events" + ", each with both collapse rules" * (len(rules) == 2) + " (up to "
            f"{info[:, 0].max():.0f} generations of trips, {info[:, 1].max():.0f} branches out, {(first[:, 2] > 0).sum()} events "
            f"with ENS, up to {info[:, 2].max():.0f} MWh; a collapse rule acted in {first[:, 3].sum():.0f} events" +
            (f", and the local one opened {info[:, 4].sum():.0f} branches" if len(rules) == 2 else "") + "): largest errors")
        say(f"    initial load = served + shed {worst['load']:.1e} MW; generation = served + losses "
            f"{worst['generation']:.1e} MW; active balance of a bus {worst['bus_p']:.1e} MW; reactive balance of a bus "
            f"{worst['bus_q']:.1e} Mvar; reactive limit exceeded by {worst['limit']:.1e} Mvar; voltage off its set point "
            f"{worst['set_point']:.1e} p.u.; buses of a run on the wrong side of a limit: at most {worst['wrong']}" +
            (f", in islands with at most {worst['wrong_load']:.1f} MW of load" if worst["wrong"] else ""))
        res[f"d_{name}_{kind}"] = worst
    # (e)
    nf = (200, 10) if quick else (N_FAIL, N_FAIL_TEXAS)
    for name, system, sq, kind, m, fac in (("118", s118, ss[2], "mixture", nf[0], FACTOR_SENS),
                                           ("2000", tx, ss[3], "regional", nf[1], FACTOR)):
        inp = event_inputs(name, system, kind, m, sq)
        for rule in RULE_NAMES if name == "118" else RULE_NAMES[:1]:
            c = failure_check(system.grid, (inp(i) for i in range(m)), fac, rule == "local")
            say(f"(e) {name}-bus system, {m} runs ({kind}, trip factor {fac}), {rule} collapse rule: it acted in {c['islands']} "
                f"islands, of which {c['lost']} lost all load. Continuation from low load found a solution at full load in "
                f"{c['full']} of them, at the lowest level at which the rule found none in {c['level']}, and at no level in "
                f"{c['none']}" + (" (there the check is not conclusive)" if c["none"] else ""))
            if c["opened"]:
                say(f"    of the {c['opened']} branches that the local rule opened, {c['same']} also have the largest angle "
                    f"difference in the solution of continuation at its highest level")
            res[f"e_{name}_{rule}"] = c
    # (f)
    g, extra = dc_limit(s118)
    m = 200 if quick else N_LOGIC
    for h, sq in ((12, ss[4]), (19, ss[5])):
        U = np.random.default_rng(sq).standard_normal((m, s118.dc.udim))
        comm = np.append(s118.dc.Pg0[h] > 1e-6, extra)
        Pg = np.append(s118.dc.Pg0[h], np.zeros(extra.size)) * comm * LOGIC_SCALE / g.base
        Pl, _, Ps = s118.inputs(h, U)
        more = 1.0 + s118.loss[h]                                        # losses as additional load, as in the DC model
        Pl, Ps, zero = more * Pl * LOGIC_SCALE, Ps * LOGIC_SCALE, np.zeros(g.nb)
        start, _ = g.base_state(Pg, comm, more * s118.dc.Pload[h] * LOGIC_SCALE / g.base, zero,
                                s118.dc.Psol[h] * LOGIC_SCALE / g.base)
        d, out = s118.dc_run(h, U, FACTOR_SENS), s118.dc.initiating(U)[0]
        r = [g.run(start, Pl[i], zero, Ps[i], np.flatnonzero(out[i]), factor=FACTOR_SENS) for i in range(m)]
        ens, lost, ngen = (np.array([x[k] for x in r]) for k in ("ens", "nlost", "ngen"))
        same = (lost == d["nlost"]) & (ngen == d["ngen"])
        diff = np.abs(ens / LOGIC_SCALE / more - d["ens"])
        say(f"(f) DC limit at {h} h, {m} runs, {(d['ngen'] > 0).sum()} with further trips and {(d['ens'] > 0.01).sum()} with "
            f"ENS (up to {d['ens'].max():.0f} MWh): branches out and generations equal in {same.sum()} runs; largest ENS "
            f"difference in these {diff[same].max():.3f} MWh, in all runs {diff.max():.3f} MWh")
        res[f"f_{h}"] = dict(same=int(same.sum()), runs=m, diff=float(diff[same].max()), diff_all=float(diff.max()))
    with open(os.path.join(build, "validate.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    say(f"{stamp()} stage validate done")
    return True


# ------------------------------------------------------------------ stages time118 and time2000
def time_task(a):
    """Timed runs b, b + nb, b + 2 nb, ... of every class of events, on one core."""
    name, b, nblock, counts, seed = a
    system = System118([H_TIME]) if name == "118" else SystemTexas()
    g = system.grid
    seqs = np.random.SeedSequence(seed).spawn(len(N_TIME) + 1)
    warm = event_inputs(name, system, "severe", WARM_UP, seqs[-1])
    for i in range(WARM_UP):
        g.run(*warm(i))

    def timed(x, **kw):
        g.cache.clear()
        t0, c0 = time.perf_counter(), time.process_time()
        r = g.run(*x, **kw)
        return r, time.perf_counter() - t0, time.process_time() - c0

    rows = []
    for c, kind in enumerate(CLASSES[name]):
        inp = event_inputs(name, system, kind, counts[kind], seqs[c])
        fac = FACTOR_STRESSED if kind == "stressed" else FACTOR
        for i in range(b, counts[kind], nblock):
            x = inp(i)
            r, dt, dc = timed(x, factor=fac)
            s, ds = r, dt
            if r["collapse"]:
                s, ds, _ = timed(x, factor=fac, local=True) if name == "118" else (dict(ngen=np.nan), np.nan, 0.0)
            rows.append([c, i, dt, dc, ds, len(x[4]), r["ens"], s["ngen"]] + [r[k] for k in COUNT_KEYS])
    base = []
    if b == 0:
        s = system.start[H_TIME] if name == "118" else system.start
        load = system.inputs(H_TIME, np.zeros((1, system.dc.udim)), **QUIET) if name == "118" else None
        Pl, Ql, Ps = (load[0][0], load[1][0], load[2][0]) if name == "118" else (g.Pd, g.Qd, system.zero)
        top = g.topology(g.status)
        for _ in range(N_BASE_PF):
            st = s.copy()
            st.Pl, st.Ql, st.Ps = Pl.copy(), Ql.copy(), Ps.copy()
            n = dict.fromkeys(acqss.COUNTS, 0)
            t0 = time.perf_counter()
            g.flat(st, np.ones(g.nb, bool))
            g.newton(top, st, np.ones(1, bool), n)
            base.append((time.perf_counter() - t0, n["iter"]))
    return np.array(rows), np.array(base)


def wait_idle(minutes):
    """Waits until the load average of the last minute is below LOAD_MAX; returns False if this takes longer than minutes."""
    t0, said = time.time(), -60.0
    while os.getloadavg()[0] >= LOAD_MAX:
        el = time.time() - t0
        if el > 60 * minutes:
            return False
        if el - said >= 60:
            say(f"  {stamp()} load average {os.getloadavg()[0]:.1f}, waiting until it is below {LOAD_MAX:g}")
            said = el
        time.sleep(5)
    return True


def time_file(args, build, name):
    """File and configuration of the timing of one system."""
    counts = {k: (N_TIME[k] // 50 if args.quick else N_TIME[k]) for k in CLASSES[name]}
    seed = args.seeds[1] if name == "118" else args.seeds[2]
    code = code_hash(System118 if name == "118" else SystemTexas, outage_sets, event_inputs, time_task)
    config = json.dumps(dict(counts=counts, seed=seed, code=code, procs=min(TIME_PROCS, args.procs), hour=H_TIME,
                             losses=N_LOSS, factors=(FACTOR, FACTOR_STRESSED), outages=N_SEVERE_OUT, sigma=SIG_TEXAS,
                             warm_up=WARM_UP, base=N_BASE_PF, columns=TIME_KEYS))
    return os.path.join(build, f"time{name}.npz"), config, counts, seed


def stage_time(args, build, name):
    """Returns True if an accepted timing is stored at the end."""
    say(f"\n{stamp()} stage time{name}")
    path, config, counts, seed = time_file(args, build, name)
    if not args.quick and stored(path, config):
        say("an accepted timing with these settings is already stored; it is kept, and the stage is not repeated")
        return True
    if not args.quick and not wait_idle(args.wait):
        say(f"NOT RUN: the load average {os.getloadavg()[0]:.1f} did not fall below {LOAD_MAX:g} within {args.wait:g} min. "
            f"Repeat this stage when no other program runs, and then the stage tables.")
        return False
    nblock = min(TIME_PROCS, args.procs)
    before = os.getloadavg()[0]
    with get_context("spawn").Pool(nblock) as pool:
        parts = pool.map(time_task, [(name, b, nblock, counts, seed) for b in range(nblock)], chunksize=1)
    rows = np.vstack([p[0] for p in parts])
    rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    base = parts[0][1]
    wall, cpu = rows[:, TIME_KEYS.index("seconds")].sum(), rows[:, TIME_KEYS.index("cpu_seconds")].sum()
    accepted = before < LOAD_MAX and cpu >= CPU_MIN * wall
    say(f"load average of the last minute before the timing {before:.1f} (limit {LOAD_MAX:g}), after it "
        f"{os.getloadavg()[0]:.1f}, on {os.cpu_count()} cores; CPU time {100 * cpu / wall:.1f}% of the wall-clock time (at least "
        f"{100 * CPU_MIN:g}% required): timing {'accepted' if accepted else 'NOT ACCEPTED'}")
    report_time(name, rows, base, nblock, accepted)
    if accepted or args.quick:
        np.savez(path, config=config, rows=rows, base=base, procs=nblock, accepted=accepted, load=before,
                 cpu_share=cpu / wall, columns=np.array(TIME_KEYS))
    else:
        say("The timing is not stored. Repeat this stage when no other program runs, and then the stage tables.")
    say(f"{stamp()} stage time{name} done")
    return accepted


def mean_half(x):
    """Mean, and half-width of its 95% interval (normal approximation)."""
    return x.mean() if x.size else np.nan, 1.96 * x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else np.nan


def pm(m, half, digits):
    """Text of a mean in ms with the half-width of its interval (a single run has none)."""
    return f"{m:.{digits}f}" + ("" if np.isnan(half) else f" +- {half:.{digits}f}") + " ms"


def report_time(name, rows, base, nblock, accepted):
    """Prints the timing of one system and returns its table rows."""
    lines, flat = [], 1e3 * np.median(base[:, 0])
    say(f"{name}-bus system, single runs on one core, {nblock} processes at once; base-case power flow from a flat start "
        f"{flat:.2f} ms (median of {len(base)}, {base[0, 1]:.0f} iterations)" +
        ("" if accepted else "; timing not accepted"))
    for c, kind in enumerate(CLASSES[name]):
        x = {k: rows[rows[:, 0] == c, i] for i, k in enumerate(TIME_KEYS)}
        fac = FACTOR_STRESSED if kind == "stressed" else FACTOR
        t, n, trip, act = 1e3 * x["seconds"], len(x["run"]), x["ngen"] > 0, x["collapse"] > 0
        pf, it, nc, k = x["pf"], x["iter"], x["nonconv"], int(act.sum())
        lo, hi = clopper(np.array([k]), n)
        (m, half), (mt, ht), (mf, hf) = (mean_half(v) for v in (t, t[trip], t[trip & ~act]))
        say(f"  {kind:8s} {n} runs (trip factor {fac:g}): mean {pm(m, half, 3)}, median {np.median(t):.3f}, 95th "
            f"percentile {np.quantile(t, 0.95):.3f}, maximum {t.max():.2f} ms (mean CPU time "
            f"{1e3 * x['cpu_seconds'].mean():.3f} ms)")
        free = trip & ~act
        say(f"           runs with further trips: {trip.sum()} of {n}" +
            (f", mean {pm(mt, ht, 2)}, up to {x['ngen'].max():.0f} generations and {x['nlost'].max():.0f} branches out; of "
             f"these, {free.sum()} without the collapse rule" + (f", mean {pm(mf, hf, 2)}" if free.any() else "")
             if trip.any() else "; the time is therefore not that of a cascade"))
        ml = mtl = np.nan
        if name == "118":
            u, tl = 1e3 * x["seconds_local"], x["ngen_local"] > 0
            (ml, hl), (mtl, htl) = mean_half(u), mean_half(u[tl])
            say(f"           with the local collapse rule: mean {pm(ml, hl, 3)}, maximum {u.max():.2f} ms; runs with further "
                f"trips: {tl.sum()} of {n}" + (f", mean {pm(mtl, htl, 2)}" if tl.any() else ""))
        say(f"           power flows in each run: mean {pf.mean():.3f}, maximum {pf.max():.0f}; Newton iterations: mean "
            f"{it.mean():.2f}; power flows that did not converge {100 * nc.sum() / pf.sum():.2f}% ({nc.sum():.0f} of "
            f"{pf.sum():.0f}); collapse rule acted in {k} runs, {100 * k / n:.2f}% [{100 * lo[0]:.2f}, {100 * hi[0]:.2f}], with "
            f"{100 * t[act].sum() / t.sum():.0f}% of the time; time of one power flow {t.sum() / pf.sum():.3f} ms, of one "
            f"iteration {t.sum() / it.sum():.3f} ms")
        lines.append([name, kind, fac, n, m, half, np.median(t), np.quantile(t, 0.95), t.max(), int(trip.sum()), mt, ht,
                      int(free.sum()), mf, pf.mean(), it.mean(), 100 * nc.sum() / pf.sum(), 100 * k / n,
                      t.sum() / pf.sum(), ml, mtl, flat, 1e3 * x["cpu_seconds"].mean(), int(accepted)])
    return lines


# ------------------------------------------------------------------ stage hours
SYS = None


def _init_hours():
    global SYS
    SYS = System118()


def both_rules(grid, x, factors):
    """Runs of the input x with every trip factor, under the uniform and under the local collapse rule. A run is repeated only
    if the trip factor or the collapse rule can change it."""
    low, uniform, local = min(factors), [], []
    for fac in factors:
        u = uniform[-1] if uniform and uniform[-1]["first"] <= low else grid.run(*x, factor=fac)
        if not u["collapse"]:
            v = u
        elif local and local[-1]["first"] <= low:
            v = local[-1]
        else:
            v = grid.run(*x, factor=fac, local=True)
        uniform.append(u)
        local.append(v)
    return uniform, local


def schedule_hash(system):
    """Hash of the schedule, the losses, and the ratings of the 118-bus system, rounded to 0.001 MW and 1e-7 of the load."""
    numbers = np.concatenate([system.dc.Pg0.ravel(), 1e4 * system.loss, system.rate])
    return hashlib.sha256((np.round(numbers, 3) + 0.0).tobytes()).hexdigest()[:16]


def hours_task(a):
    """One chunk of inputs at all 24 hours, for both models, both trip factors, and both collapse rules; stored in a file."""
    path, config, n, seed_seq, factors = a
    if schedule_hash(SYS) != json.loads(config)["schedule"]:
        raise RuntimeError("the schedule of this process differs from that of the configuration")
    SYS.dc.topo_cache.clear()                                        # topologies of the last chunk; bounds the memory
    U = np.random.default_rng(seed_seq).standard_normal((n, SYS.dc.udim))
    out = [np.flatnonzero(o) for o in SYS.dc.initiating(U)[0]]
    shape = (2, len(factors), 24)                                    # collapse rule, trip factor, hour
    ac, dc = np.zeros(shape + (n,), np.float32), np.zeros(shape[1:] + (n,), np.float32)
    coll = np.zeros(shape[1:] + (n,), bool)                          # a collapse rule acts under both rules or under neither
    lost, ngen = np.zeros(shape + (n,), np.uint8), np.zeros(shape + (n,), np.uint8)
    tot, shed = np.zeros(shape + (len(COUNT_KEYS),)), np.zeros(shape + (len(acqss.RULES),))
    acted = np.zeros(shape + (len(acqss.RULES),), int)
    sec, errors = 0.0, 0
    for h in range(24):
        for j, fac in enumerate(factors):
            dc[j, h] = SYS.dc_run(h, U, fac)["ens"]
        Pl, Ql, Ps = SYS.inputs(h, U)
        t0 = time.perf_counter()
        for i in range(n):
            try:
                res = both_rules(SYS.grid, (SYS.start[h], Pl[i], Ql[i], Ps[i], out[i]), factors)
            except Exception:                                        # counted and reported; none is expected
                errors += 1
                ac[:, :, h, i] = np.nan
                continue
            for u in range(2):
                for j in range(len(factors)):
                    r = res[u][j]
                    ac[u, j, h, i], lost[u, j, h, i], ngen[u, j, h, i] = r["ens"], r["blackout"] > 0, r["ngen"]
                    coll[j, h, i] = r["collapse"] > 0
                    tot[u, j, h] += [r[k] for k in COUNT_KEYS]
                    shed[u, j, h] += r["shed"]
                    acted[u, j, h] += r["shed"] > 1e-3
        sec += time.perf_counter() - t0
    np.savez_compressed(path + ".tmp.npz", config=config, ac=ac, dc=dc, coll=coll, lost=lost, ngen=ngen, tot=tot, shed=shed,
                        acted=acted, sec=sec, errors=errors)
    os.replace(path + ".tmp.npz", path)
    return sec, errors


def hours_files(args, build, system):
    """Files of the chunks of stage hours and their configuration, which holds everything that determines their content: the
    model files, the code of the 118-bus system and of the chunks, the schedule, the losses, the ratings, and the settings."""
    n_chunk, factors = args.n // args.chunk, (args.factor, args.sens)
    config = json.dumps(dict(chunk=args.chunk, seed=args.seeds[3], factors=factors, schedule=schedule_hash(system),
                             counts=COUNT_KEYS, code=code_hash(System118, both_rules, hours_task),
                             data=[SHA256[f][:16] for f in (CASE118, PGLIB118)]))
    return [os.path.join(build, "hours", f"chunk_{k:05d}.npz") for k in range(n_chunk)], config, factors


def stage_hours(args, build):
    say(f"\n{stamp()} stage hours: {args.n:,} runs at each of 24 hours, trip factors {args.factor} and {args.sens}, both "
        f"collapse rules")
    os.makedirs(os.path.join(build, "hours"), exist_ok=True)
    files, config, factors = hours_files(args, build, System118())
    seqs = np.random.SeedSequence(args.seeds[3]).spawn(len(files))
    todo = [(f, config, args.chunk, seqs[k], factors) for k, f in enumerate(files) if not stored(f, config)]
    say(f"{len(files)} chunks of {args.chunk} runs; {len(files) - len(todo)} already stored with this configuration")
    if todo:
        t0, sec = time.time(), 0.0
        with get_context("spawn").Pool(min(args.procs, len(todo)), initializer=_init_hours) as pool:
            for k, (x, err) in enumerate(pool.imap_unordered(hours_task, todo, chunksize=1), 1):
                sec += x
                if err:
                    say(f"  WARNING: {err} runs of one chunk stopped with an error")
                if k % max(1, len(todo) // 20) == 0 or k == len(todo):
                    el = time.time() - t0
                    say(f"  {stamp()} {k} of {len(todo)} chunks, about {el * (len(todo) - k) / k / 60:.1f} min left; "
                        f"{1e3 * sec / (k * args.chunk * 24):.2f} ms for each input and hour (both trip factors and rules)")
    say(f"{stamp()} stage hours done")
    return True


# ------------------------------------------------------------------ stage tables
def clopper(k, n, level=0.95):
    a = (1.0 - level) / 2.0
    k = np.asarray(k, float)
    with np.errstate(all="ignore"):
        lo = np.where(k > 0, stats.beta.ppf(a, k, n - k + 1), 0.0)
        hi = np.where(k < n, stats.beta.ppf(1 - a, k + 1, n - k), 1.0)
    return lo, hi


def write_table(path, header, rows):
    def text(x):
        return x if isinstance(x, str) else str(int(x)) if isinstance(x, (int, np.integer)) else f"{x:.6g}"
    with open(path, "w") as f:
        f.write(" ".join(header) + "\n")
        for r in rows:
            f.write(" ".join(text(x) for x in r) + "\n")


def base_table(system, out):
    """Base case of each hour: AC solution of the schedule without errors or outages. Returns the net load of each hour."""
    g, rows = system.grid, []
    for h in range(24):
        r = system.base[h]
        st, demand = r["state"], system.dc.Pload[h].sum()
        Sf, St = g.flows(st, r["ins"], r["on"])
        x = np.maximum(np.abs(Sf), np.abs(St)) / g.rate
        b, cap = int(x.argmax()), (g.Pmax * st.comm).sum() * g.base
        rows.append(dict(h=h, netload=demand - system.dc.Psol[h].sum(), units=int(st.comm.sum()),
                         losses=(st.Pg.sum() + st.Ps.sum() - st.Pl.sum()) * g.base, reserve=cap - st.Pg.sum() * g.base,
                         maxunit=st.Pg.max() * g.base, vmin=st.V.min(), vminbus=int(g.bus_id[st.V.argmin()]), vmax=st.V.max(),
                         loading=x.max(), branch=b + 1, nabove=int((x > 1).sum()),
                         dcloading=(np.abs(system.dc.F0[h]) / system.rate).max(),
                         dcreserve=cap - (1 + system.loss[h]) * demand + system.dc.Psol[h].sum(), collapse=r["collapse"],
                         uvls=r["uvls"], ens=r["ens"], ends=f"{g.bus_id[g.f[b]]}-{g.bus_id[g.t[b]]}"))
    say("Base case of each hour (AC power flow of the schedule, no errors, no outages). Loading in multiples of rateA; a value")
    say("above 1 exceeds the rating in the base case, since the DC OPF ignores reactive flows and the place of the losses. The")
    say("reserve is the committed capacity that is not in use; a unit with a small scheduled output adds its whole capacity.")
    say("   h  net load  units  losses  reserve  largest unit  V min (bus)    V max   largest loading (branch, buses)  "
        "above rateA  DC largest  ENS")
    for r in rows:
        say(f"  {r['h']:2d} {r['netload']:8.1f} MW {r['units']:3d} {r['losses']:7.1f} {r['reserve']:8.1f} {r['maxunit']:13.1f}  "
            f"{r['vmin']:.4f} ({r['vminbus']:3d})  {r['vmax']:.4f}  {r['loading']:.4f} ({r['branch']:3d}, {r['ends']}) "
            f"{r['nabove']:14d} {r['dcloading']:15.4f} {r['ens']:6.1f}")
    v = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "ends"}
    say(f"{(v['collapse'] == 0).sum()} of 24 base cases converged without a collapse rule; lowest voltage "
        f"{v['vmin'].min():.4f} p.u.; largest loading {v['loading'].max():.4f} at {v['loading'].argmax()} h, smallest "
        f"{v['loading'].min():.4f} at {v['loading'].argmin()} h; undervoltage shedding in {(v['uvls'] > 0).sum()} base cases")
    say(f"losses {v['losses'].min():.1f} to {v['losses'].max():.1f} MW, reserve {v['reserve'].min():.0f} MW (at "
        f"{v['reserve'].argmin()} h) to {v['reserve'].max():.0f} MW (at {v['reserve'].argmax()} h). The scheduled losses differ "
        f"from those of the base case by at most {np.abs(system.loss_gap).max():.2f} MW, and the reserve of the DC model from "
        f"that of the AC model by at most {np.abs(v['reserve'] - v['dcreserve']).max():.2f} MW")
    keys = "h netload units losses reserve maxunit vmin vminbus vmax loading branch nabove dcloading".split()
    write_table(os.path.join(out, "ac_base.dat"), keys, [[r[k] for k in keys] for r in rows])
    return v["netload"]


def time_tables(args, build, out):
    """Prints the stored timings and writes their table. Returns True if the timings of both systems are stored."""
    lines, missing = [], 0
    for name in ("118", "2000"):
        path, config, _, _ = time_file(args, build, name)
        if stored(path, config):
            with np.load(path) as z:
                lines += report_time(name, z["rows"], z["base"], int(z["procs"]), bool(z["accepted"]))
        else:
            missing += 1
            say(f"no accepted timing of the {name}-bus system with these settings is stored; run stage time{name} on an idle "
                f"machine, and then stage tables again")
    write_table(os.path.join(out, "ac_time.dat"),
                ("system class factor runs mean_ms half95_ms median_ms p95_ms max_ms runs_with_trips mean_ms_with_trips "
                 "half95_ms_with_trips runs_with_trips_no_collapse mean_ms_with_trips_no_collapse power_flows iterations "
                 "nonconverged_pct collapse_pct ms_power_flow mean_ms_local mean_ms_with_trips_local ms_base_flat mean_cpu_ms "
                 "accepted").split(), lines)
    for r in lines:
        if r[1] == "mixture":
            say(f"{r[0]}-bus system: 10^6 runs of the mixture (direct Monte Carlo, about 10% CoV at 10^-4) take "
                f"{r[4] * 1e6 / 3.6e6:.2f} core-hours at {r[4]:.2f} ms for each run; " +
                (f"{r[9]} of the {r[3]} timed runs had further trips, with a mean of {r[10]:.1f} ms" if r[9] else
                 "none of the timed runs had further trips, so this is the time of one power flow and not of a cascade"))
    return missing == 0


def outage_task(a):
    """All single outages of one hour at forecast load: ENS under the uniform and the local collapse rule and in the DC model,
    and whether a collapse rule acted, for every trip factor."""
    h, factors = a
    s = System118([h])
    nl = s.dc.nl
    U = np.zeros((nl, s.dc.udim))                                    # vectors that give the single outages 0, ..., nl - 1
    U[:, 0], U[:, 1] = stats.norm.ppf(c118.P_NONE + c118.P_ONE / 2), stats.norm.ppf((np.arange(nl) + 0.5) / nl)
    out = [np.flatnonzero(o) for o in s.dc.initiating(U)[0]]
    if [list(o) for o in out] != [[l] for l in range(nl)]:
        raise RuntimeError("the vectors do not give the single outages")
    Pl, Ql, Ps = s.inputs(h, U, **QUIET)
    res = np.zeros((len(factors), nl, 4))
    for l in range(nl):
        u, v = both_rules(s.grid, (s.start[h], Pl[l], Ql[l], Ps[l], out[l]), factors)
        for j in range(len(factors)):
            res[j, l, :3] = u[j]["ens"], v[j]["ens"], u[j]["collapse"] > 0
    for j, fac in enumerate(factors):
        res[j, :, 3] = s.dc_run(h, U, fac, **QUIET)["ens"]
    return res


def implied(m, nl):
    """Probability that the initiating event of dc_cascade_model contains at least one of m given branches."""
    return c118.P_ONE * m / nl + (1 - c118.P_NONE - c118.P_ONE) * (1 - (nl - m) * (nl - m - 1) / (nl * (nl - 1)))


TITLES = dict(uniform="AC model, uniform collapse rule", local="AC model, local collapse rule", dc="DC model")


def correlation(f, x, y):
    """Text of the correlation f (a function of scipy.stats) of two hourly series."""
    return f"{f(x, y)[0]:.2f}" if np.ptp(x) > 0 and np.ptp(y) > 0 else "undefined"


def triple(values, form=""):
    """The values of the AC model with the uniform and with the local rule and of the DC model, separated by slashes."""
    return "/".join(f"{v:{form}}" for v in values)


def outage_table(system, res, j, fac, out, suffix, share):
    """Prints the critical single outages of each hour and writes their table. share: sampled Pr(ENS > l) by model, or None."""
    g, nl = system.grid, system.dc.nl
    ens, acted = [res[:, j, :, q] for q in (0, 1, 3)], res[:, j, :, 2] > 0       # uniform, local, dc; hour by branch
    n = {l: np.array([(e > l).sum(1) for e in ens]) for l in THR_OUTAGES}        # model by hour
    rule = {l: ((ens[0] > l) & acted).sum(1) for l in THR_OUTAGES}
    imp = {l: 100 * implied(n[l], nl) for l in THR_OUTAGES}
    a, b = THR_OUTAGES
    say(f"\nSingle outages at forecast load, trip factor {fac}: number of the {nl} branches whose outage sheds more than {a:.0f} "
        f"and {b:.0f} MWh (AC uniform rule / AC local rule / DC; in brackets those in which the collapse rule acted, uniform "
        f"rule), the value of Pr(ENS > {a:.0f} MWh) in percent that these outages alone imply" +
        (", the sampled value," if share else "") + " and the outages with their ENS in MWh (* collapse rule acted)")
    for h in range(24):
        text = "; ".join(f"{g.bus_id[g.f[l]]}-{g.bus_id[g.t[l]]} {triple([e[h, l] for e in ens], '.0f')}" + "*" * int(acted[h, l])
                         for l in np.flatnonzero(np.max([e[h] for e in ens], axis=0) > a))
        say(f"  {h:2d} h  >{a:.0f}: {triple(n[a][:, h])} ({rule[a][h]})  >{b:.0f}: {triple(n[b][:, h])} ({rule[b][h]})  implied "
            f"{triple(imp[a][:, h], '.2f')}" +
            (f"  sampled {triple([100 * share[m][h, 0] for m in TITLES], '.2f')}" if share else "") + f"  {text}")
    some = (ens[0] > 0.1).sum(1)
    say(f"  The schedule is not secure against single outages: {some.min()} to {some.max()} of the {nl} single outages shed load "
        f"at each hour (AC, uniform rule).")
    if share:
        for l in THR_OUTAGES:
            i = int(np.flatnonzero(THR == l)[0])
            pairs = [(100 * share[m][:, i], imp[l][q]) for q, m in enumerate(TITLES)]
            say(f"  Pr(ENS > {l:.0f} MWh), sampled minus implied value over the hours in percentage points: " + " / ".join(
                f"{(x - y).min():+.2f} to {(x - y).max():+.2f}" for x, y in pairs) + "; correlation of the two over the hours: " +
                " / ".join(correlation(stats.pearsonr, x, y) for x, y in pairs))
    head = ["h"] + [f"{q}{l:.0f}_{m}" for l in THR_OUTAGES for q in ("n", "implied") for m in TITLES]
    write_table(os.path.join(out, f"ac_outages{suffix}.dat"), head + [f"n{l:.0f}_rule" for l in THR_OUTAGES],
                [[h] + [x for l in THR_OUTAGES for d in (n, imp) for x in d[l][:, h]] + [rule[l][h] for l in THR_OUTAGES]
                 for h in range(24)])


def ratio(x, y, boot):
    """Ratio of two counts given by chunk, with a 95% interval from resampled chunks (nan if the second count is zero)."""
    if y.sum() == 0:
        return np.full(3, np.nan)
    return np.append(x.sum() / y.sum(), np.quantile(x[boot].sum(1) / np.maximum(y[boot].sum(1), 0.5), [0.025, 0.975]))


def show(r):
    return "undefined" if np.isnan(r[0]) else f"{r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]"


def load_hours(files, nf):
    """Counts of ENS > l by model (trip factor, chunk, hour, threshold) and totals over the chunks. The name free counts the AC
    runs with ENS > l in which no collapse rule acted, and any counts these and all runs in which a rule acted; they are the
    bounds for any collapse rule. The names uniform_dc and local_dc count the runs that exceed l in both models."""
    names = ("uniform", "local", "dc", "free", "any", "uniform_dc", "local_dc")
    count, acc = {m: np.zeros((nf, len(files), 24, THR.size), int) for m in names}, None
    for c, f in enumerate(files):
        with np.load(f) as z:
            x = dict(uniform=z["ac"][0], local=z["ac"][1], dc=z["dc"], free=np.where(z["coll"], 0.0, z["ac"][0]),
                     any=np.where(z["coll"], np.inf, z["ac"][0]))
            add = {k: z[k] for k in ("tot", "shed", "acted", "sec", "errors")}
            add.update(coll=z["coll"].sum(2), lost=z["lost"].sum(3, dtype=int), trips=(z["ngen"] > 0).sum(3),
                       capped=(z["ngen"] >= acqss.MAX_GEN).sum(3),
                       ens=np.stack([np.nansum(x[m], axis=2, dtype=float) for m in ("uniform", "local", "dc")]))
        acc = add if acc is None else {k: acc[k] + v for k, v in add.items()}
        for i, l in enumerate(THR):
            e = {m: v > l for m, v in x.items()}
            e.update(uniform_dc=e["uniform"] & e["dc"], local_dc=e["local"] & e["dc"])
            for m, v in e.items():
                count[m][:, c, :, i] = v.sum(2)
    return count, acc


def hourly_table(m, j, fac, n, count, acc, net, out, suffix):
    """Prints the hourly counts of one model and writes its table (percent)."""
    q, ac = list(TITLES).index(m), m != "dc"
    k, free, ens = count[m][j].sum(0), count["free"][j].sum(0), acc["ens"][q, j]
    kc, kl = acc["coll"][j], acc["lost"][q if ac else 0, j]
    lo, hi = clopper(k, n)
    say(f"\n{TITLES[m]}, trip factor {fac}: runs with ENS > l among {n:,}, and mean ENS (MWh)")
    say("   h " + " ".join(f"{f'l={l:.0f}':>8s}" for l in THR) + "   mean ENS" + "  rule acted  all load lost" * ac)
    for h in range(24):
        say(f"  {h:2d} " + " ".join(f"{v:8d}" for v in k[h]) + f" {ens[h] / n:10.3f}" + f" {kc[h]:11d} {kl[h]:14d}" * ac)
    with np.errstate(all="ignore"):
        acted = np.where(k > 0, 100 * (k - free) / k, np.nan)
    head, body = ["h", "netload"], [[h, net[h]] for h in range(24)]
    for i, l in enumerate(THR):
        head += [f"{x}{l:.0f}" for x in ("p", "lo", "hi") + ("free", "acted") * ac]
        for h in range(24):
            body[h] += [100 * k[h, i] / n, 100 * lo[h, i], 100 * hi[h, i]] + [100 * free[h, i] / n, acted[h, i]] * ac
    if ac:
        clo, chi = clopper(kc, n)
        head += ["collapse", "collapse_lo", "collapse_hi", "lost"]
        for h in range(24):
            body[h] += [100 * kc[h] / n, 100 * clo[h], 100 * chi[h], 100 * kl[h] / n]
    write_table(os.path.join(out, "ac_hours" + ("", "_local", "_dc")[q] + suffix + ".dat"), head, body)


def rule_table(j, fac, n, count, acc):
    """Prints, for every hour and threshold, how far the AC values rest on the collapse rule."""
    ku, kl, kf = (count[m][j].sum(0) for m in ("uniform", "local", "free"))
    say(f"\nShare of the AC exceedances in which the collapse rule acted, trip factor {fac}. For each l: runs with ENS > l in "
        f"which it did not act, and share of the exceedances in which it acted, in percent, under the uniform / the local rule")
    say("   h " + " ".join(f"{f'l={l:.0f}':>18s}" for l in THR))

    def cell(u, v, f):
        return f"{f:6d} " + "/".join(f"{100 * (x - f) / x:5.1f}" if x else "    -" for x in (u, v))
    for h in range(24):
        say(f"  {h:2d} " + " ".join(f"{cell(ku[h, i], kl[h, i], kf[h, i]):>18s}" for i in range(THR.size)))
    say(" all " + " ".join(f"{cell(ku[:, i].sum(), kl[:, i].sum(), kf[:, i].sum()):>18s}" for i in range(THR.size)))
    pos, runs = {k: i for i, k in enumerate(COUNT_KEYS)}, 24 * n
    kc = acc["coll"][j]
    say(f"  a collapse rule acted in {100 * kc.sum() / runs:.3f}% of the runs over the day, largest {100 * kc.max() / n:.3f}% at "
        f"{kc.argmax()} h, smallest {100 * kc.min() / n:.3f}% at {kc.argmin()} h")
    for u, m in enumerate(RULE_NAMES):
        pk = acc["tot"][u, j].sum(0)
        say(f"  {m} rule: an island lost all load by it in {100 * acc['lost'][u, j].sum() / runs:.3f}% of the runs, branches "
            f"opened by it {pk[pos['open']]:.0f}; runs with further trips {100 * acc['trips'][u, j].sum() / runs:.3f}%; power "
            f"flows in each run {pk[pos['pf']] / runs:.3f}, Newton iterations {pk[pos['iter']] / runs:.2f}; power flows that did "
            f"not converge {100 * pk[pos['nonconv']] / pk[pos['pf']]:.2f}%; low-voltage roots replaced {pk[pos['root']]:.0f}; "
            f"runs with trips in all {acqss.MAX_GEN} generations {acc['capped'][u, j].sum()}")
        say("    rules that shed load, share of runs and mean load shed (MWh in each run) over the day: " + "; ".join(
            f"{a} {100 * x / runs:.3f}%, {v / runs:.3f}"
            for a, x, v in zip(acqss.RULES, acc["acted"][u, j].sum(0), acc["shed"][u, j].sum(0))))


def compare(low, high):
    """Wording of the comparison of the AC with the DC model, from the lowest and the highest ratio AC over DC with intervals."""
    return "AC is above DC" if low[1] > 1 else "AC is below DC" if high[2] < 1 else "no statement on AC against DC"


def range_summary(j, fac, n, count, net, boot):
    """Prints what holds under both collapse rules: hours of the extremes, their ratio, and the comparison with the DC model."""
    say(f"\nSummary, trip factor {fac}. The order is AC uniform rule / AC local rule / DC. An AC result may be stated only if it "
        f"holds under both collapse rules, and then with both values. Intervals (95%) cover the sampling error only, not the "
        f"choice of schedule, ratings, trip factor, or rules.")
    for i, l in enumerate(THR):
        c = [count[m][j][:, :, i] for m in TITLES]                                    # chunk by hour, for each model
        bound = [count[m][j][:, :, i] for m in ("free", "any")]
        k, limits = [x.sum(0) for x in c], [clopper(x.sum(0), n) for x in c]

        def resolved(x, h, extreme):
            y = x[boot].sum(1)                                                        # resample by hour
            return f"{100 * (y[:, h] == extreme(y, axis=1)).mean():.0f}%" if x.any() else "undefined"

        def at(q, h):
            return f"{100 * k[q][h] / n:.4f}% [{100 * limits[q][0][h]:.4f}, {100 * limits[q][1][h]:.4f}]"
        top, low = [int(x.argmax()) for x in k], [int(x.argmin()) for x in k]
        say(f"  ENS > {l:.0f} MWh")
        say("    largest hourly value: " + " / ".join(f"{at(q, h)} at {h} h" for q, h in enumerate(top)))
        say("    smallest hourly value: " + " / ".join(f"{at(q, h)} at {h} h" for q, h in enumerate(low)))
        agree = top[0] == top[1] and k[0][top[0]] > 0 and k[1][top[1]] > 0
        say(f"    hour of the largest value: {'the same under both rules' if agree else 'the rules DO NOT AGREE'}; share of the "
            f"resamples in which these hours have the largest value (ties count): " +
            " / ".join(resolved(x, h, np.max) for x, h in zip(c, top)) + "; the smallest value: " +
            " / ".join(resolved(x, h, np.min) for x, h in zip(c, low)))
        say("    largest over smallest: " + " / ".join(
            show(ratio(x[:, a], x[:, b], boot)) + " (fewer than 20 runs at the smaller)" * int(0 < y[b] < 20)
            for x, y, a, b in zip(c, k, top, low)))
        day, day_bound = [x.sum(1) for x in c], [x.sum(1) for x in bound]
        r = sorted((ratio(x, day[2], boot) for x in day[:2]), key=lambda x: x[0])
        rb = [ratio(x, day[2], boot) for x in day_bound]
        say("    mean over the day: " + " / ".join(f"{100 * x.sum() / (24 * n):.4f}%" for x in day) + "; AC over DC: " +
            " / ".join(show(ratio(x, day[2], boot)) for x in day[:2]) + f"; under both rules: {compare(*r)}")
        say("    for any collapse rule: mean over the day between " + " and ".join(
            f"{100 * x.sum() / (24 * n):.4f}%" for x in day_bound) + f", over DC between {show(rb[0])} and {show(rb[1])}: "
            f"{compare(*rb)}; at 19 h between " + " and ".join(f"{100 * x.sum(0)[19] / n:.4f}%" for x in bound))
        both = [count[m][j][:, :, i].sum() for m in ("uniform_dc", "local_dc")]
        say("    at 19 h: " + " / ".join(at(q, 19) for q in range(3)) + f"; hours with more runs above l in AC than in DC: "
            f"{(k[0] > k[2]).sum()} / {(k[1] > k[2]).sum()}; of {k[2].sum()} DC exceedances over the day, {both[0]} / {both[1]} "
            f"are also AC exceedances")
        d = np.abs(k[0] - k[1])
        rho = [correlation(stats.spearmanr, x, y)
               for x, y in ((k[0], k[1]), (k[0], k[2]), (k[1], k[2]), (k[0], net), (k[1], net))]
        say(f"    largest difference between the two rules {100 * d.max() / n:.4f} percentage points, at {d.argmax()} h; rank "
            f"correlation over the hours: uniform with local rule {rho[0]}; AC with DC {rho[1]} / {rho[2]}; AC with net load "
            f"{rho[3]} / {rho[4]}")


def stage_tables(args, build, out):
    say(f"\n{stamp()} stage tables")
    system = System118()
    net = base_table(system, out)
    timed = time_tables(args, build, out)
    files, config, factors = hours_files(args, build, system)
    suffixes = [""] + ["_f" + f"{fac:g}".replace(".", "") for fac in factors[1:]]
    with get_context("spawn").Pool(min(args.procs, 24)) as pool:                          # hour, trip factor, branch, value
        single = np.array(pool.map(outage_task, [(h, factors) for h in range(24)], chunksize=1))
    np.savez(os.path.join(build, "outages.npz"), ens=single, factors=factors,
             columns=np.array(("ens_uniform", "ens_local", "collapse", "ens_dc")))
    complete = all(stored(f, config) for f in files)
    if complete:
        n = len(files) * args.chunk
        count, acc = load_hours(files, len(factors))
        np.savez(os.path.join(build, "hours_counts.npz"), n=n, factors=factors, thresholds=THR, netload=net,
                 **{"count_" + m: v for m, v in count.items()}, **acc)
        say(f"\nHour-of-day risk of the 118-bus system: {n:,} runs at each hour, common random numbers across hours, models, "
            f"trip factors, and collapse rules; {acc['errors']} runs stopped with an error; mean time "
            f"{1e3 * acc['sec'] / (24 * n):.3f} ms for each input and hour with both trip factors and rules (many processes at "
            f"once; the stage time118 gives the run time)")
        boot = np.random.default_rng(args.seeds[4]).integers(0, len(files), size=(B_BOOT, len(files)))
    else:
        say("\nstage hours is incomplete for these settings; no hourly table written, and those of an earlier run remain")
    for j, fac in enumerate(factors):
        share = {m: count[m][j].sum(0) / n for m in TITLES} if complete else None
        if complete:
            for m in TITLES:
                hourly_table(m, j, fac, n, count, acc, net, out, suffixes[j])
            rule_table(j, fac, n, count, acc)
        outage_table(system, single, j, fac, out, suffixes[j], share)
        if complete:
            range_summary(j, fac, n, count, net, boot)
    say(f"\n{stamp()} stage tables done")
    return complete and timed


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="AC QSS cascades: checks, run time, and hour-of-day risk (see the docstring)")
    ap.add_argument("stage", choices=("validate", "time118", "time2000", "hours", "tables", "all"))
    ap.add_argument("--quick", action="store_true", help="small test with other seeds; writes only to build/run_ac_qss_quick/")
    ap.add_argument("--procs", type=int, default=29)
    ap.add_argument("--n", type=int, default=None, help="runs at each hour (default 200,000; 300 with --quick)")
    ap.add_argument("--factor", type=float, default=FACTOR, help="trip factor, a multiple of rateA")
    ap.add_argument("--sens", type=float, default=FACTOR_SENS, help="trip factor of the sensitivity case")
    ap.add_argument("--wait", type=float, default=15.0, help="minutes that a timing stage waits for an idle machine")
    args = ap.parse_args()
    args.n = args.n or (300 if args.quick else 200_000)
    args.chunk = 50 if args.quick else CHUNK
    args.n = -(-args.n // args.chunk) * args.chunk                    # whole chunks
    args.seeds = [s + 100 * args.quick for s in (SEED_VAL, SEED_T118, SEED_T2000, SEED_HOURS, SEED_BOOT)]
    if args.quick:
        args.procs = min(args.procs, 6)
    build = os.path.join(HERE, "build", "run_ac_qss" + ("_quick" if args.quick else ""))
    out = build if args.quick else os.path.join(HERE, "tables", "ac_model_studies")
    os.makedirs(build, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    for name, want in SHA256.items():
        if not os.path.isfile(dl(name)):
            sys.exit(f"dl/{name} not found (see the docstring)")
        if file_hash(dl(name)) != want:
            sys.exit(f"dl/{name} differs from the preset file (sha256)")
    say(f"ac_model_tests.py {args.stage}{' --quick (test values, not results)' if args.quick else ''}; numpy {np.__version__}, "
        f"scipy {scipy.__version__}; {processor()}; seeds {args.seeds}")
    todo = ("validate", "time118", "time2000", "hours", "tables") if args.stage == "all" else (args.stage,)
    missing = []
    for s in todo:
        if s == "validate":
            ok = stage_validate(args, build)
        elif s in ("time118", "time2000"):
            ok = stage_time(args, build, s[4:]) or args.quick
        elif s == "hours":
            ok = stage_hours(args, build)
        else:
            ok = stage_tables(args, build, out)
        missing += [] if ok else [s]
    say(f"{stamp()} finished" + (f"; NOT COMPLETE: {', '.join(missing)} (see above)" if missing else ""))
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
