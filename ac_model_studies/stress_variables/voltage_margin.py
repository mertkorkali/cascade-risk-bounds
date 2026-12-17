#!/usr/bin/env python3
"""Voltage-stability margin as a further stress variable for the hourly risk of large losses (IEEE 118-bus system, AC model).

Run:   python3 -I ac_model_studies/stress_variables/voltage_margin.py --data design [--procs 8]        (five design days, choice of the form, no table)
       python3 -I ac_model_studies/stress_variables/voltage_margin.py --data test [--procs 8]          (192 test hours)
It needs dl/case118.m and the stored stages of stress_variables_by_season.py in build/stress_variables/ (test) or build/stress_variables_design_0.5/ (design, from
stress_variables_by_season.py --data design --runs 0.5). The test writes tables/ac_model_studies/voltage_margin.dat. Both print every number. numpy and scipy only. The
margins are stored in build/voltage_margin/ or build/voltage_margin_design/ and reused.

Question. In stress_variables_by_season.py, a Poisson regression on net load, reserve margin, and the 95th percentile of post-outage line
utilization (U95), fitted on three seasons, predicted the risk of the fourth hardly better than net load alone. For the larger losses
(second threshold, median risk near 1e-3), its prediction lay within a factor of 1.5 at only 42 (one line outage) and 75 (two) of 192
hours with the AC model, against 35 and 68 for net load alone. Nearly all losses of this size in the AC model involve a voltage collapse, and none of
the three variables measures voltage. A further variable that does, the voltage-stability margin M_V, was not part of that study. Does M_V explain the hourly
risk of large losses that net load, reserve margin, and U95 leave unexplained? On the design days, the two collapse rules of ac_cascade_model.py give different losses in
all 5,626 runs above the second threshold after two outages and in 3,792 of 4,065 after one, so a collapse occurred in at least these runs.

Set on December 12, 2026, before any margin of a test hour was computed. What had been read before the design was set:
  - The direct risks of the 192 test hours and the results of every predictor of stress_variables_by_season.py there (log, tables, and section of docs/RESULTS.md). This study
    makes no new cascade runs and compares with the same direct risks. The test is therefore not blind to them. No margin of a test hour and
    no prediction of a model with M_V for a test hour had been computed.
  - The comparison of the six forms on the design days below.

Margin of one outage. The schedule, the forecast load, and the forecast solar output of the hour are used. All loads, active and
reactive, rise together by x percent of their forecast (constant power factor), and the solar output stays. The units in operation take the additional load
and losses in proportion to their capacity, without an active limit, so that the margin measures voltage and not reserve. Units hold the
voltage of their bus within their reactive limits as in ac_cascade_model.py, also without active output, except those on maintenance. No branch trips, and no load is
shed. A level x has a solution if the power flow of ac_cascade_model.py converges from the solution at the last level that had one or from a
flat start. The search goes up from 0 in steps of 32 points to the first level without a solution. Bisection then narrows the interval to 0.25
points, and its upper end is the margin. This is done for each of the 177 single branch outages that do not split the network.
Margin of an hour. The smallest margin over the outages, or the mean of the five smallest.
Margin of a single run with net load L. (1 + M_V) L_h / L - 1, with M_V the margin and L_h the forecast net load of the hour (load with the losses of the base
case minus solar output, as in stress_variables_by_season.py). Within an hour it is a function of net load alone.

Regression. The function fit of stress_variables_by_season.py, unchanged, with other columns. Net load enters as its logarithm without a penalty. All other columns
have the ridge penalty of that script, 0.15 F times the sum of the squared coefficients of the standardized variables, F being the number of failures in the training
runs. The prediction for an hour is the mean over its sampled inputs. Each design day is predicted from the other four, and each season of the
test from the other three.
Cases. ENS above 100 MWh and above the second threshold of that script (median risk of the training hours nearest to 1e-3, chosen anew for each day or season that is
left out, from the training hours only), each after one and after two line outages, with the AC model and the larger loss of its two collapse rules. The
main case is the second threshold after two line outages. Only one of the 192 test hours has no failure there, against 37 after one outage.

Six forms, compared on the design days. Four have net load and M_V only, with M_V as the smallest margin or as the mean of the five smallest, and
with M_V itself or its logarithm. Two have the reserve margin, U95, and its kink next to M_V, again with either margin. In these
two, M_V enters linearly, as the reserve margin and U95 do.
Rule of the choice, written into the script before its first run on the design days. The form with the most design hours within the factor of 1.5
in the main case is chosen. Forms within 2 hours of it there count as equal, and the largest sum over the four cases decides among them.
Design hours within the factor (of 120, with 20,000 runs for each hour and family):
                                   second threshold     100 MWh
                                   two      one         two      one       sum
  former full model                34       29          112      103       278
  net load alone                   39       29          114      100       282
  net load, smallest margin        46       33          119      112       310
  net load, its logarithm          45       32          118      112       307
  net load, mean of five           46       35          117      111       309
  net load, its logarithm          47       37          117      111       312        (chosen)
  all, smallest margin             39       30          112      108       289
  all, mean of five                39       31          112      104       286
The model with M_V is therefore the one with log net load and the logarithm of the mean of the five smallest margins, which is at the same time the model with net
load and M_V alone. The four forms without the reserve margin and U95 differ by at most 2 hours in the main case. With the reserve margin
and U95 next to it, M_V gave fewer hours in every case. In the main case, the gain over the better former model was 8 of 120 hours, which
corresponds to 13 of 192. The rule below asks for 20, so a gain of this size would count as no clear effect.
Tests of the margin on the design days. At every third hour and for the five smallest margins, all levels from 0 to 1.25 times the margin were tried in
steps of 2 points. None of the 13,647 levels contradicted the margin (no level below it without a solution, none above it with one). A
second power flow with dense matrices that does not use ac_cascade_model.py (class Second of n1_dispatch.py) gave the same margin in 118 of 120 cases on days 1 to 3
and differed by 0.25 points in two.

Main comparison and rule, set in advance. In the main case at the 192 test hours, the model with M_V is compared with the better of net load alone and the
former full model. The better one has more hours within the factor there, or the smaller median factor at the same number of hours.
  M_V helps if the model with M_V lies within the factor of 1.5 at 20 or more hours more than the better one and has a smaller median factor.
  M_V harms if it does so at 20 or more hours fewer.
  Otherwise there is no clear effect.
The same statement is made for the other three cases, which are secondary.
Reported for every case, next to the number of hours within the factor: the number expected if the prediction were exact and only the sampling error of the direct
risk remained, the median and the largest factor (infinite at an hour without a failure), and the share of the variance of the log risk explained out of sample
(an hour without a failure counts with half a failure). The same numbers are given for the form with all variables (mean of the five smallest margins) and for clock time.
As information only: the hours within the factor by season, the coefficients, the 95% range of the difference in hours when the failures of every
hour are drawn anew from a Poisson distribution with the observed number as its mean, and the correlation over the 192 hours between log M_V and the
logarithm of the ratio of the direct risk to the prediction of the former full model.

Limits. M_V comes from the same AC model as the risk that it is to explain, so the test says nothing on a real system. It is the margin to the loss of a
power-flow solution at constant-power loads after one outage, without branch trips and load shedding. On the design days, the mean of the five smallest margins
lies between 65% and 159% of the load, far from zero, while the collapses in the runs follow further outages and trips. It can therefore indicate the risk but is
no distance to these collapses. It is computed at the forecast only. The other limits are those of stress_variables_by_season.py. The model is a prototype that has not been
compared with real cascades, inertia and short-circuit ratios are missing, all loads change in proportion, the 192 hours depend on each other within a
day, and the risks are conditional on the family and are no rates of real blackouts.
Seed: 20261263 (redrawn failures only; the margins use no random numbers).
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
import ac_cascade_model as acqss
import stratified_sampling_day as gd
import stress_variables_by_season as P
from n1_dispatch import Second

# ------------------------------------------------------------------ preset values (stated in the docstring)
STEP, WIDTH, SCAN = 32.0, 0.25, 2.0                                                  # first step and width of the search, and step of the test, in percent of the load
FREE, SMALLEST = 1e6, 5                                                              # factor on the capacities that removes the active limits; outages in the mean
MORE, CLOSE = 20, 2                                                                  # hours that count as an effect; hours that count as a tie in the design
# a form has reserve margin and U95 or not, the margin used (3 smallest, 4 mean of the five smallest, None), and whether its logarithm enters
FORMS = {"net load, smallest": (False, 3, False), "net load, log smallest": (False, 3, True), "net load, mean of five": (False, 4, False),
         "net load, log mean of five": (False, 4, True), "all, smallest": (True, 3, False), "all, mean of five": (True, 4, False)}
FORMER, NET = "former full model", "net load alone"
BASE = {FORMER: (True, None, False), NET: (False, None, False)}
CHOSEN, BESIDE = "net load, log mean of five", "all, mean of five"                   # model with M_V; the same with reserve margin and U95
MV, ALL = "net load and M_V", "all variables and M_V"                                # names of these two in the test
SEED, DRAWS = 20261263, 10000
FIRST_COLUMNS = P.columns
CASES = (("two", 2), ("one", 2), ("two", 1), ("one", 1))                             # family and threshold; the first is the main comparison


# ------------------------------------------------------------------ voltage-stability margin of one hour
class Hour:
    """Power flows of one hour with all loads above their forecast."""

    def __init__(self, day, h):
        w = self.w = P.X.of(day)
        self.start, (self.Pl, self.Ql, self.Ps) = w.state(h, 0), w.forecast(h)
        self.ac = copy.copy(w.ac)
        self.ac.Pmax = FREE * w.ac.Pmax                                              # shares in proportion to capacity, without an active limit
        self.lines, self.n = np.flatnonzero(~w.factors[2]), dict.fromkeys(acqss.COUNTS, 0)

    def topology(self, out):
        ins = self.ac.status.copy()
        ins[out] = False
        return self.ac.topology(ins)

    def solution(self, top, st, x):
        """Solution at loads x percent above the forecast, from the state st or from a flat start (None if both fail)."""
        ac, n, live, st = self.ac, self.n, np.ones(1, bool), st.copy()
        st.Pl, st.Ql, st.Ps = (1.0 + x / 100.0) * self.Pl, (1.0 + x / 100.0) * self.Ql, self.Ps.copy()
        n["pf"] += 1
        if ac.newton(top, st, live, n)[0]:
            return st
        ac.flat(st, np.ones(ac.nb, bool))
        n["flat"] += 1
        if ac.newton(top, st, live, n)[0]:
            return st
        n["nonconv"] += 1
        return None


def margin(solve, start):
    """Lowest load level without a solution, in percent above the forecast, to WIDTH points. solve(state, level) returns a state or None."""
    lo, step, st = 0.0, STEP, solve(start, 0.0)
    if st is None:
        return 0.0
    while True:
        s = solve(st, lo + step)
        if s is None:
            break
        lo, st = lo + step, s
    while step > WIDTH:
        step /= 2
        s = solve(st, lo + step)
        if s is not None:
            lo, st = lo + step, s
    return lo + step


def margin_task(a):
    """Margins of one hour for the intact network and after every single branch outage that does not split it, and the forecast net load in
    the unit of stress_variables_by_season.py."""
    day, h = a
    H, t0 = Hour(day, h), time.process_time()
    g = H.w.g
    with np.errstate(all="ignore"):
        tops = [H.topology(k) for k in H.lines]
        m = np.array([margin(lambda st, x: H.solution(top, st, x), H.start) for top in tops])
        none = H.topology(np.zeros(0, int))
        intact = margin(lambda st, x: H.solution(none, st, x), H.start)
    net = ((1.0 + H.w.sched[h, 0]["share"]) * g.Pload[h].sum() - g.Psol[h].sum()) / g.Pd.sum()
    ends = [f"{g.bus_id[g.f[k]]}-{g.bus_id[g.t[k]]}" for k in H.lines]
    return day, h, dict(m=m, ends=ends, intact=intact, net=float(net), counts=H.n, sec=time.process_time() - t0)


def trial_task(a):
    """Two tests of the five smallest margins m of one hour. All load levels from 0 to 1.25 m in steps of SCAN points: levels below m without a
    solution, levels from m on with one, and levels tried. Second power flow (days without maintenance only): differences of the margins."""
    day, h, m = a
    H, bad, diff = Hour(day, h), np.zeros(3, int), []
    S = Second()
    S.gen[:, 8] *= FREE
    pg = H.w.sched[h, 0]["pg"]
    for j in np.argsort(m)[:SMALLEST]:
        top, st = H.topology(H.lines[j]), H.start
        with np.errstate(all="ignore"):
            for x in np.arange(0.0, 1.25 * m[j], SCAN):
                s = H.solution(top, st, x)
                st = st if s is None else s
                bad += (x < m[j] - WIDTH and s is None, x >= m[j] and s is not None, 1)
            if not P.X.days[day]["out"]:
                net = S.network(H.lines[j])

                def solve(V, x):
                    for V0 in ([] if V is None else [V]) + [None]:
                        try:
                            V1 = S.flow(net, pg, None, (1.0 + x / 100.0) * H.Pl, (1.0 + x / 100.0) * H.Ql, H.Ps, V0)[0]
                        except np.linalg.LinAlgError:
                            V1 = None
                        if V1 is not None:
                            return V1
                    return None
                diff.append(margin(solve, None) - m[j])
    return bad, diff


def two_margins(v):
    """Smallest margin over the outages and mean of the five smallest, as fractions of the load."""
    s = np.sort(v["m"])[:SMALLEST] / 100.0
    return np.array([s[0], s.mean()])


def attach(d, v):
    """The stored hour with the two margins of every bin and of every failing run as further variables."""
    m = two_margins(v)
    add = lambda x: np.column_stack([x, (1.0 + m[None, :]) * v["net"] / x[:, :1] - 1.0])
    return dict(d, bins=np.column_stack([d["bins"][:, :1], add(d["bins"][:, 1:])]), fam={f: (add(x), e) for f, (x, e) in d["fam"].items()})


# ------------------------------------------------------------------ predictors
def columns(x, form):
    """Regression columns without the constant. The variables are net load, reserve margin, U95, and the two margins."""
    full, j, log = form
    Z = FIRST_COLUMNS(x, "full" if full else "net")
    return Z if j is None else np.column_stack([Z, np.log(x[:, j]) if log else x[:, j]])


def out_of_sample(R, f, which, models):
    """Failures, runs, and predictions from the other groups for every hour, with the regression and the penalty rule of stress_variables_by_season.py."""
    rows, Q, coef = [], {m: [] for m in [*models, "clock time"]}, {}
    for s in dict.fromkeys(day[0] for day in R):
        train = [(day, h) for day in R for h in range(24) if day[0] != s]
        test = [(day, h) for day in R for h in range(24) if day[0] == s]
        H = [R[day][h] for day, h in train]
        ell = P.ELL1 if which == 1 else P.second_threshold(H, f)
        rows += [(*day, h, ell, *P.risk(R[day][h], f, ell)) for day, h in test]
        for m, form in models.items():
            P.columns = lambda x, kind, form=form: columns(x, form)                  # the regression uses the columns of this form
            predict, b = P.fit(H, f, ell, "full")                                    # the penalty acts on all columns except net load
            Q[m] += [predict(R[day][h])[0] for day, h in test]
            coef[m, s] = b
        p, hour = np.array([np.divide(*P.risk(d, f, ell)) for d in H]), np.array([h for _, h in train])
        Q["clock time"] += [p[hour == h].mean() for _, h in test]
    P.columns = FIRST_COLUMNS
    return rows, Q, coef


def evaluate(rows, Q):
    """Comparison of stress_variables_by_season.evaluate, which takes five predictors at a time. A factor of exactly 1.5 counts as within."""
    names, out = list(Q), {}
    for i in range(0, len(names), 5):
        part = names[i:i + 5]
        E = P.evaluate([(*r, *v) for r, v in zip(rows, zip(*(Q[m] for m in part + part[-1:] * (5 - len(part)))))])
        out.update(zip(part, E["out"]))
    for o in out.values():
        o["within"] = int((o["fac"] <= P.BAND * (1 + 1e-9)).sum())
    return E, out


def collapses(R, f, rows):
    """Failures over all hours, and those in which the two collapse rules give different losses, so that one of them acted."""
    a = b = 0
    for r in rows:
        e = R[r[:2]][r[2]]["fam"][f][1]
        i = e.max(0) > r[3]
        a, b = a + int(i.sum()), b + int((e[0] != e[1])[i].sum())
    return f"failures over all hours {a}, of which the two collapse rules give different losses in {b}"


def line(name, o, N, label):
    return (f"  {name:27s} {o['within']:3d} of {N} hours within a factor of {P.BAND} (expected from sampling error alone {o['expected']:.0f}); median factor "
            f"{o['median']:.3f}, largest {o['largest']:.2f} ({label(o['at'])}); share of the variance of the log risk {o['share']:+.2f}; whole 95% interval "
            f"inside {o['inside']}, outside {o['outside']}")


def title(f, which, rows):
    return (f"AC model, {f} line outage{'s' if f == 'two' else ''}, " + ("threshold 100 MWh" if which == 1 else "second threshold ("
            + ", ".join(f"{l:.0f} MWh for {s}" for s, l in dict.fromkeys((r[0], r[3]) for r in rows)) + ")"))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="design", choices=["design", "test"])
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()
    data, T0 = args.data, time.time()
    old = os.path.join(HERE, "build", "stress_variables" if data == "test" else "stress_variables_design_0.5")
    build = os.path.join(HERE, "build", "voltage_margin" + ("" if data == "test" else "_design"))
    os.makedirs(build, exist_ok=True)
    say = lambda t: print(t, flush=True)
    D, sch, path = P.days(data), gd.load(os.path.join(old, "schedules.pkl")), os.path.join(build, "margins.pkl")
    say("=" * 100)
    say(f"Voltage-stability margin and the hourly risk of large losses, {data} data: {len(D)} days, {24 * len(D)} hours")
    if not os.path.exists(path):
        with get_context("spawn").Pool(args.procs, initializer=P._init, initargs=(data, sch)) as pool:
            V = {(d, h): v for d, h, v in pool.imap_unordered(margin_task, [(d, h) for d in D for h in range(24)], chunksize=1)}
            say(f"margins computed, {time.time() - T0:.0f} s")
            trials = pool.map(trial_task, [(d, h, V[d, h]["m"]) for d in D for h in range(0, 24, 3)], chunksize=1) if data == "design" else None
        gd.store(path, (V, trials))
    V, trials = gd.load(path)
    if trials:
        low, high, tried = sum(b for b, _ in trials)
        diff = np.concatenate([x for _, x in trials])
        say(f"tests at every third hour with the five smallest margins: {tried} load levels in steps of {SCAN:.0f} points, {low} below the margin without a solution and {high} "
            f"above it with one; second power flow for {diff.size} margins, {int((diff == 0).sum())} equal, largest difference {np.abs(diff).max():.2f} points")
    n = {k: sum(v["counts"][k] for v in V.values()) for k in ("pf", "flat", "nonconv")}
    say(f"{n['pf']} load levels with {n['nonconv']} without a solution; solutions found from a flat start only {n['flat'] - n['nonconv']}; "
        f"{sum(v['sec'] for v in V.values()) / len(V):.1f} s of computing for an hour; outages without a solution at forecast load "
        f"{sum(int((v['m'] == 0).sum()) for v in V.values())}")
    for d in D:
        M = np.array([two_margins(V[d, h]) for h in range(24)])
        weak = [V[d, h]["ends"][int(np.argmin(V[d, h]["m"]))] for h in range(24)]
        say(f"  {d[0]} {d[1]}: smallest margin {100 * M[:, 0].min():.2f}% to {100 * M[:, 0].max():.2f}% of the load, mean of the five smallest {100 * M[:, 1].min():.2f}% to "
            f"{100 * M[:, 1].max():.2f}%, intact network {min(V[d, h]['intact'] for h in range(24)):.2f}% to {max(V[d, h]['intact'] for h in range(24)):.2f}%; outage with "
            f"the smallest margin " + ", ".join(f"{b} ({weak.count(b)} h)" for b in dict.fromkeys(weak)))
    net = np.log([V[d, h]["net"] for d in D for h in range(24)])
    M = np.array([two_margins(V[d, h]) for d in D for h in range(24)])
    say("  correlation over the hours of the log margin with the log net load, smallest and mean of five: " + ", ".join(f"{np.corrcoef(net, np.log(M[:, j]))[0, 1]:+.2f}" for j in (0, 1)))
    R = {d: {h: attach(r, V[d, h]) for h, r in gd.load(os.path.join(old, f"ac_{d[0]}_{d[1]}.pkl")).items()} for d in D}
    (design if data == "design" else test)(R, V, say)
    for note in P.NOTES:
        say(note)
    say(f"elapsed {time.time() - T0:.0f} s")


def design(R, V, say):
    """Comparison of the six forms on the design days, each day predicted from the other four."""
    hours = {}
    for f, which in CASES:
        rows, Q, _ = out_of_sample(R, f, which, {**BASE, **FORMS})
        E, out = evaluate(rows, Q)
        say("-" * 100)
        say(title(f, which, rows))
        say(f"  direct risk {E['p'].min():.2e} to {E['p'].max():.2e}, median {np.median(E['p']):.2e}; hours without a failure {int((E['k'] == 0).sum())}; {collapses(R, f, rows)}")
        for m, o in out.items():
            say(line(m, o, len(rows), lambda i: " ".join(map(str, rows[i][:3])) + " h"))
            hours[m] = hours.get(m, []) + [o["within"]]
    best = max(hours[m][0] for m in FORMS)
    near = [m for m in FORMS if hours[m][0] >= best - CLOSE]
    say("-" * 100)
    say("hours within the factor, main case first, then the others in the order above, and their sum")
    for m, v in hours.items():
        say(f"  {m:27s} {v}  {sum(v)}")
    say(f"rule of the design: most hours in the main case {best}; forms within {CLOSE} hours of it: {', '.join(near)}; the one with the largest sum over the four cases: "
        f"{max(near, key=lambda m: sum(hours[m]))}")


def test(R, V, say):
    """The model with M_V against the two former models on the test days, each season predicted from the other three."""
    rng, tab = np.random.default_rng(SEED), []
    for f, which in CASES:
        rows, Q, coef = out_of_sample(R, f, which, {MV: FORMS[CHOSEN], ALL: FORMS[BESIDE], **BASE})
        E, out = evaluate(rows, Q)
        N, seasons = len(rows), list(dict.fromkeys(r[0] for r in rows))
        say("-" * 100)
        say(("main comparison, " if (f, which) == CASES[0] else "secondary, ") + title(f, which, rows))
        say(f"  direct risk {E['p'].min():.2e} to {E['p'].max():.2e}, median {np.median(E['p']):.2e}; hours without a failure {int((E['k'] == 0).sum())}; "
            f"{collapses(R, f, rows)}; share of the variance of the log risk that sampling error makes up {E['noise']:.3f}")
        for m, o in out.items():
            say(line(m, o, N, lambda i: " ".join(map(str, rows[i][:3])) + " h"))
        better = max((FORMER, NET), key=lambda m: (out[m]["within"], -out[m]["median"]))
        a, b = out[MV], out[better]
        more = a["within"] - b["within"]
        say(f"  rule set in advance, against the better of the two former models ({better}, {b['within']} hours, median factor {b['median']:.3f}): the model with M_V has {more:+d} hours "
            f"and the median factor {a['median']:.3f}, so M_V " + ("helps" if more >= MORE and a["median"] < b["median"] else "harms" if more <= -MORE else "has no clear effect"))
        k, n = rng.poisson(E["k"], (DRAWS, N)), np.array([r[5] for r in rows])
        hit = {m: (np.abs(np.log(np.maximum(k, 1e-9) / n / np.array(Q[m]))) <= np.log(P.BAND) + 1e-9).sum(1) for m in (MV, better)}
        say("  as information, difference in hours with redrawn failures, 95% range {:+.0f} to {:+.0f}".format(*np.percentile(hit[MV] - hit[better], [2.5, 97.5])))
        for m in (MV, FORMER, NET):
            say(f"  hours within the factor by season left out, {m}: " + ", ".join(f"{s} {sum(v <= P.BAND * (1 + 1e-9) for r, v in zip(rows, out[m]['fac']) if r[0] == s)}"
                                                                                  for s in seasons))
        x = np.array([two_margins(V[r[:2], r[2]]) for r in rows])
        y = np.log(np.maximum(E["k"], 0.5) / n / np.array(Q[FORMER]))
        say(f"  correlation of log M_V with the log ratio of the direct risk to the prediction of the {FORMER}: {np.corrcoef(np.log(x[:, 1]), y)[0, 1]:+.2f}")
        say("  coefficients without a season: " + "; ".join(f"{s} log net load {coef[MV, s][0]:+.2f}, log M_V {coef[MV, s][1]:+.2f} (net load alone {coef[NET, s][0]:+.2f})"
                                                            for s in seasons))
        for i, r in enumerate(rows):
            v = V[r[:2], r[2]]
            tab.append([f, which, *r[:5], float(E["p"][i]), *map(float, E["ci"][i]), *(float(Q[m][i]) for m in (MV, ALL, FORMER, NET, "clock time")), v["net"],
                        *map(float, x[i]), v["ends"][int(np.argmin(v["m"]))]])
    gd.write_table(folders.table("ac_model_studies", "voltage_margin.dat"), ["family", "case", "season", "day_type", "hour", "threshold", "failures", "risk", "risk_lo", "risk_hi", "net_load_mv",
                   "all_mv", "former_full", "net_load_alone", "clock_time", "forecast_net_load", "mv_smallest", "mv_mean_of_five", "weakest_outage"], tab)


if __name__ == "__main__":
    main()
