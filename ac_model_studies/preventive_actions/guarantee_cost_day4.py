#!/usr/bin/env python3
"""Extra cost of a limit on the cascade risk that is verified on new samples, predicted by a formula with the second derivative of the cost and
tested on a new day (IEEE 118-bus system, AC model, day 4).

Run:   python3 -I ac_model_studies/preventive_actions/guarantee_cost_day4.py --stage STAGE [--procs 20]
  --stage runs [--quick]        dispatches and AC runs of the family of settings
  --stage analysis [--day 3]    comparison of the predicted and the observed extra cost
  --stage direct [--quick]      direct runs for a test of the estimator
  --stage parts                 parts of the deviation (added after the results had been read)
It needs dl/case118.m and trained_score.npz (the classifier of random_accurate_runs.py). The dispatches and the runs of every hour are stored
in build/day_ac_cost_day4/, in the format of guarantee_cost.py, one file for each hour. The stage analysis also reads the stored runs of that
script for day 3, and it writes tables/ac_model_studies/day_ac_cost_day4.dat unless one day is selected with --day. numpy and scipy only. --quick tests the stage runs
on two hours of day 2 with 200,000 inputs and other seeds in build/day_ac_cost_day4_quick/.

Question. guarantee_cost.py compared a first-order formula for the extra cost of a verified limit with simulated repetitions of the
whole procedure on day 3. By its preset rule the formula was too low by a factor of 1.5 to 1.8, mostly since the cost curve is convex. Reading the
margin along the cost curve, which was calculated after the results had been read, came within a factor of 1.5 at 11 of 12 hours. The formula
therefore has a second term now. Does the complete formula predict the extra cost on a new day, from data that are independent of the observed
extra cost?
Formula. Let c*(q) be the least cost of an action that meets the limit q on the risk, and let L be the limit. A choice that a new sample must verify
plans with the margin D = W + n_s s, with W the half-width of the confidence bound of the new sample, s the standard error of the search estimate, and
n_s = 2, as before. Its extra cost is predicted as
    c(chosen action) - c*(L) = lambda D + (1/2) c*''(L) D^2,   lambda = -c*'(L).

Family of settings (the runs also serve a second study). Day 4 is the second test day, with the load profile, the solar output, and the inputs of
random_accurate_runs_day4.py, and with the AC model, the trip thresholds, and the larger loss of the two collapse rules as in verified_actions.py. Hours 0, 2,
..., 22. The reserve is r = 0.10, and the post-outage limit m runs from 1.00 to 0.64, with dispatches and energy costs at steps of 0.01 and AC runs at
the ten settings m = 1.00, 0.96, ..., 0.64, as in guarantee_cost.py.
One change. The units in operation at an hour are preset and are the same for all settings, as in a day-ahead commitment. They are the units that have
an output (above 1e-6 MW) in at least one of the 37 dispatches m = 1.00, 0.99, ..., 0.64 of this hour when each is computed as before. Every one of them
produces at least 1 MW in every setting, which is a lower bound of the linear program, with the upper bound from the reserve as before, and no other
unit runs. In the earlier study a unit could start or stop from one setting to the next, which changed the voltage support and with it the risk.
Runs. As in guarantee_cost.py, 2,000,000 inputs an hour from the model's own distribution, shared by the ten settings. There is no AC run
below the level of the score that 2% of the inputs of a setting exceed, and above it the AC model runs with probability r = min(1, max(0.1, 3 sqrt(p))).
Every sampled input is stored with its number, its family of initial outages, p, r, and both losses.

Comparison. The inputs of an hour are divided into two halves at random. Their numbers follow the families of initial outages, so blocks of consecutive
numbers would hold different families, and a random division is needed for two independent samples of the model's own distribution.
  Half 1 gives the prediction, as a planner would make it. A smooth monotone fit of log q(m), with q the risk Pr(ENS > 500 MWh), and one of the exact cost
  c(m) give c*(q), lambda, and c*''(q) at q = L. D follows from the variances of half 1.
  Half 2 gives the truth of the simulation and the observed extra cost, with the procedure of guarantee_cost.py (search sample, choice with
  margin, verification on an independent sample, up to four attempts, 4,000 repetitions) and its functions.
Form of the comparison, set on the stored runs of day 3 while the runs of day 4 were made, and stored before any result of this script for day 4 was computed.
  Fit of the risk. log q is a quadratic in m, by least squares with the variances of the estimates, over the settings whose risk lies between L/5 and 5 L
  (nearest values that do not rise as m falls). Its slope at one end of these settings is at least half of the slope at the other end. The range was
  chosen among 2.5 to 8 and all settings, with linear and quadratic forms, by the error with which the fit of one half predicts log q of the other
  half at the settings within a factor of 3 of the limit. This error is smallest for the quadratic with the factor of 5. The least ratio of the slopes was
  chosen among 0, 0.1, 0.2, 0.33, and 0.5. Below 0.5, the second derivative is unstable, and the complete formula gave negative extra costs in some
  divisions. The mean squared error of the fit, in units of the variance, is 2.69 with 0.5 and 2.60 with 0.
  Fit of the cost. c is a quadratic in m over the settings from 0.08 below to 0.02 above the one at the limit. Over distances of 0.02 to 0.08 from settings
  of day 3 it gives the increase of the exact cost with a root mean squared error of 4%.
  Truth. The stored sample of a half has a standard error of 10% to 20% at a setting near the limit, and the search sample of the procedure has one of
  5%. Taken as the truth without smoothing, as in the earlier script, the noise between neighbouring settings becomes part of the cost curve. On day 3,
  the extra costs of two halves without smoothing differ by more than a factor of 1.5 at 60% of the hours, although the same model made both, so even
  a correct prediction from other data could hardly pass the preset rule. The truth is therefore the same fit, made on half 2. The weights of the stored failures of a setting are
  multiplied by the ratio of the fit to the estimate, so that the population of the simulation has this curve, and all else is unchanged. The result without
  this step is also given. The same form of the fit on both sides means that the test does not show an error of this form. The deviations of the estimates
  from the fits are stated for this reason.
Main case. L = 1e-4 for Pr(ENS > 500 MWh), half-width W of 20% of L, and the levels of guarantee_cost.py. An hour belongs to the case by the
rule of that script (risk above L at m = 1.00 and below L/2 at m = 0.64), applied to the curves of both halves. The other hours are listed.
Extension. If fewer than six hours belong to the case, and if hours are left out since their risk at m = 0.64 is not below L/2, all hours get the further
settings m = 0.60 and 0.56 with the same units, inputs, and random numbers. Otherwise the number of hours is stated.
Preset rule. The complete formula "holds" on day 4 if the ratio of the observed to the predicted extra cost lies within [1/1.5, 1.5] at 80% of the hours
of the case or more and for the sum over these hours. It holds "partly" if only one of the two is true, and otherwise it "does not hold".
Further values, for description. The first-order term alone, the cost of D read along the fitted curve (with the exact costs) without the expansion, both
sides from the curves of half 2 as in the earlier study, the observed extra cost on half 2 without the fit, and the outcomes for 200 further random
divisions of the same inputs with 200 repetitions each. The same for the stored runs of day 3, which served the development, so they are no test.
What the rule can show. Both halves are noisy, so the outcome of one day is uncertain even for a correct formula. In 100 random divisions of day 3 (100
repetitions each), the complete formula held in 72% and held partly in 28%, and the first-order term alone held in 5%, held partly in 68%, and did not
hold in 27%. With the truth taken from half 2 without the fit, the complete formula held in 1%.
Test of the estimator (stage direct, added before any result of this script for day 4 was computed). The preset units change the schedule without action, so the direct
runs of the earlier studies of day 4 do not apply to this family. 250,000 new direct runs at each hour, at m = 1.00 and at m = 0.84, are compared
with the estimates from the stored runs. This test has no influence on the outcome by the preset rule.
Parts of the deviation (stage parts, added after the results of day 4 had been read, for description only). It uses the stored runs and changes no setting
and no outcome. At every hour, the ratio of the observed to the predicted extra cost is the product of the ratio on the curves of half 2 and of the change
of the prediction from half 1 to half 2. The stage also gives the values without sampling noise on the curves of half 2, the number of fits with a slope
at its lower bound, the cost of the action that meets the limit without a margin, the place of the main division among the 200 further ones, and the
share of the hours at which the extra costs of two halves differ by more than the factor, in 20 divisions.

Known before the script was first stored. All results of the repository for days 1 to 3, among them those of guarantee_cost.py, and those for day 4 of
the schedule without action (its costs, units, and direct risks at thresholds of 750 to 4,000 MWh) and of n1_dispatch_with_risk_limit.py. No dispatch with preset
units and no run of this family had been made for day 4.
Limits. One family of actions with one parameter, one day, one system, and one level of the risk. The energy cost has no start-up and no-load costs, so the
cost of keeping the preset units in operation is not complete. The half-widths rest on a normal approximation. No allowance is made for failures
below the level of the score. The models are prototypes that have not been compared with real cascades, and half of their inputs start with an outage, so
every risk is one within this model.
Seeds: 20261431 (inputs), 20261432 (sampling of the AC runs), 20261433 (simulation), 20261434 (tests, and the division into halves). --quick adds 1,000.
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
from scipy.optimize import linprog, lsq_linear
import verified_actions as A
import stratified_sampling_day as gd
import random_accurate_runs as R
import guarantee_cost as G                                 # also sets the profile of day 4 in every worker

DAY, GROUPS = 4, ((0, 4, 8, 12, 16, 20), (2, 6, 10, 14, 18, 22))      # hours in the order of the computation
N_INPUT, N_PART = 2 * 10 ** 6, 20000                                  # inputs of every setting and hour, inputs of one task
ON, P_LOW = 1e-6, 1.0                                                 # MW, output of a unit in operation in the free dispatch, lowest output of a preset unit
EPS, WIDTH, FACTOR, SHARE = G.EPS, 0.20, 1.5, 0.8                      # limit, half-width, and preset rule
M_ALL = np.array([m for _, m in G.FAMILY])                            # settings with costs
M_RUN = M_ALL[G.NODE]                                                 # settings with runs
REACH, N_FIT, LEAST = 5.0, 4, 0.5                                     # fit of the risk, range of its values, least number of settings, least ratio of the slopes at both ends
BELOW, ABOVE = 0.08, 0.02                                             # fit of the cost, range of m below and above the setting at the limit
N_REP, N_DIV, N_REP_DIV = 4000, 200, 200                              # repetitions of the main comparison, further divisions, and repetitions of each
DIRECT, N_DIRECT = (0, 16), 250000                                    # settings m = 1.00 and 0.84 and runs at each hour of the test of the estimator
SEEDS = dict(inputs=20261431, sampling=20261432, risk=20261433, tests=20261434)
QUICK = dict(DAY=2, GROUPS=((8,), (19,)), N_INPUT=200000, N_PART=10000, N_DIRECT=50000)


# ------------------------------------------------------------------ dispatches with preset units, and runs
def preset(on):
    """linprog for secure_dispatch of verified_actions.py in which the units on produce at least P_LOW and no other unit runs."""
    def solve(*a, bounds, **kw):
        return linprog(*a, bounds=[(P_LOW, b[1]) if u else (0.0, 0.0) for u, b in zip(on, bounds)] + bounds[on.size:], **kw)
    return solve


def dispatch_task(h):
    """Dispatches of one hour at all settings, first as in verified_actions.py and then with the units that run in at least one of them."""
    K = range(len(G.FAMILY))
    free = [A.schedule_task((h, i))[2] for i in K]
    on = np.any([s["pg"] > ON for s in free], 0)
    A.linprog = preset(on)
    try:
        res = [A.schedule_task((h, i))[2] for i in K]
    finally:
        A.linprog = linprog
    for s, f in zip(res, free):
        if s["pg"][on].min() < P_LOW - 1e-6 or np.abs(s["pg"][~on]).max(initial=0.0) > 0:
            raise RuntimeError(f"{h} h, a dispatch does not keep the preset units")
        s["free"] = {k: f[k] for k in ("cost", "units", "over")}
    return h, res


def stage_runs(path, seeds, procs, say):
    T0, ctx, hours = time.time(), get_context("spawn"), GROUPS[0] + GROUPS[1]
    if not os.path.exists(path("schedules")):
        with ctx.Pool(min(procs, len(hours)), G.start, (DAY, {}, None)) as pool:
            gd.store(path("schedules"), {(h, i): s for h, res in pool.imap_unordered(dispatch_task, hours) for i, s in enumerate(res)})
    sch = gd.load(path("schedules"))
    say(f"dispatches of {len(sch)} settings stored, {time.time() - T0:.0f} s")
    with ctx.Pool(procs, G.start, (DAY, {(h, i): sch[h, i] for h in hours for i in G.NODE}, R.load_model(R.MODEL))) as pool:
        for group in GROUPS:
            todo = [h for h in group if not os.path.exists(path(h))]
            if todo:
                G.make_runs(pool, todo, N_INPUT, N_PART, seeds, path, None, say)


# ------------------------------------------------------------------ analysis
def division(n, h, b, seed):
    """Division b of the n inputs of an hour into two halves at random, True for half 1."""
    return np.random.default_rng([seed, h, b]).permutation(n) < n // 2


def half(a, k):
    """Stored runs of the inputs in k (logical, by input number), as a sample of its own."""
    return dict(a, n=int(k.sum()), runs=[{name: v[k[x["id"]]] for name, v in x.items()} for x in a["runs"]])


def estimates(a):
    """Risk and its standard error at the ten settings."""
    T = G.Risk(a, EPS)
    v = T.values(np.ones((1, T.size)), T.n)
    return v["est"][0], v["sd"][0] / np.sqrt(T.n)


class Fit:
    """Monotone quadratic fit of f(m) = log q(m), by least squares with the variances of the estimates, over the settings whose values lie between L/5
    and 5 L (nearest values that do not rise as m falls, and at least the N_FIT settings nearest to the limit). The slope is linear in m and not negative
    at both ends of these settings."""
    def __init__(self, q, se):
        y = G.monotone(np.log(q)[None])[0]
        self.use = np.abs(y - np.log(EPS)) <= np.log(REACH)
        if self.use.sum() < N_FIT:
            self.use[:] = False
            self.use[np.argsort(np.abs(np.arange(y.size) - np.interp(-np.log(EPS), -y, np.arange(y.size))), kind="stable")[:N_FIT]] = True
        m, w = M_RUN[self.use], (q / se)[self.use]
        a, b = m.min(), m.max()
        X = np.stack([np.ones(m.size), (m - a) - (m - a) ** 2 / (2 * (b - a)), (m - a) ** 2 / (2 * (b - a))], 1)      # value at a, slopes at a and b
        X = X @ np.array([[1.0, 0.0, 0.0], [0.0, 1.0, LEAST], [0.0, LEAST, 1.0]])
        x = lsq_linear(X * w[:, None], np.log(q[self.use]) * w, bounds=([-np.inf, 0.0, 0.0], np.inf)).x
        x[1:] = x[1] + LEAST * x[2], LEAST * x[1] + x[2]
        self.mid, d = (a + b) / 2, (b - a) / 2
        self.p = np.array([(x[2] - x[1]) / (4 * d), (x[1] + x[2]) / 2, x[0] + d * (3 * x[1] + x[2]) / 4])             # polynomial in m - mid
        self.off = float(np.sqrt(np.mean(((self(m) - np.log(q[self.use])) * w) ** 2)))

    def __call__(self, m):
        return np.polyval(self.p, m - self.mid)

    def setting(self, q):
        """m with f(m) = log q on the rising branch, nan if the curve does not reach it."""
        c = self.p[2] - np.log(q)
        d = self.p[1] ** 2 - 4 * self.p[0] * c
        return self.mid - 2 * c / (self.p[1] + np.sqrt(d)) if d > 0 else np.nan

    def formula(self, cost, D):
        """Extra cost of the margin D by the first-order term, by the complete formula, and read along the curves, with m, lambda, and c*'' at the limit."""
        m0, m1 = self.setting(EPS), self.setting(EPS - D)
        k = (M_ALL >= m0 - BELOW - 1e-9) & (M_ALL <= m0 + ABOVE + 1e-9)
        if k.sum() < 5:
            return None
        c2, c1, _ = np.polyfit(M_ALL[k] - m0, cost[k], 2) * (2.0, 1.0, 1.0)                                          # c''(m0), c'(m0)
        f1, f2 = 2 * self.p[0] * (m0 - self.mid) + self.p[1], 2 * self.p[0]
        lam = -c1 / (EPS * f1)
        curv = (c2 / f1 ** 2 - c1 * f2 / f1 ** 3 - c1 / f1) / EPS ** 2
        c = lambda m: np.interp(-m, -M_ALL, cost)
        return dict(m0=m0, lam=lam, curv=curv, first=lam * D, full=lam * D + 0.5 * curv * D ** 2, along=c(m1) - c(m0) if m1 >= M_ALL[-1] else np.nan)


def on_curve(a, f, q):
    """The runs a with their weights at the settings of the fit f multiplied by the ratio of the fit to the estimate q, so that their risks lie on the fit."""
    w = np.where(f.use, np.exp(f(M_RUN)) / q, 1.0)
    return dict(a, runs=[dict(x, r=x["r"] / w[c]) for c, x in enumerate(a["runs"])])


def procedure(a, h, cost, n_rep, seed):
    """Procedure of guarantee_cost.py on the runs a."""
    G.resampled = lambda x: x                                         # G.study takes the runs themselves in place of a file
    return G.study((h, (a,), cost, np.inf, ("risk", WIDTH, None), EPS, n_rep, seed))


def compare(a):
    """One hour and one division of its inputs: prediction from half 1, and observed extra cost from half 2."""
    path, h, cost, b, n_rep, seeds = a
    a = gd.load(path)
    k = division(a["n"], h, b, seeds["tests"])
    (one, two), out = (half(a, k), half(a, ~k)), dict(h=h, b=b, base=cost[0])
    (q1, s1), (q2, s2) = estimates(one), estimates(two)
    f1, f2 = Fit(q1, s1), Fit(q2, s2)
    plan, true = procedure(on_curve(one, f1, q1), h, cost, 1, seeds["risk"]), procedure(on_curve(two, f2, q2), h, cost, n_rep, seeds["risk"])
    raw = procedure(two, h, cost, n_rep, seeds["risk"])
    out.update(q=estimates(a), q1=q1, q2=q2, off=(f1.off, f2.off), ends=((plan["first"], plan["last"]), (true["first"], true["last"])), true=true, raw=raw, plan=plan)
    if "predicted" in plan and "predicted" in true:
        out["pre"], out["same"] = f1.formula(cost, plan["D"]), f2.formula(cost, true["D"])
    return out


def ratios(x, side, term, obs="true"):
    """Observed and predicted extra costs of the hours with both values."""
    y = [(a["h"], a[obs]["observed"], a[side][term]) for a in x if a.get(side) and "observed" in a[obs] and np.isfinite(a[side][term] * a[obs]["observed"])]
    return [v[0] for v in y], np.array([v[1] for v in y]), np.array([v[2] for v in y])


def verdict(o, p):
    """Ratios, ratio of the sums, number of hours within the factor, and outcome of the preset rule."""
    inside, total = np.abs(np.log(np.maximum(o / p, 1e-9))) <= np.log(FACTOR), o.sum() / p.sum()
    n = int(inside.mean() >= SHARE) + int(abs(np.log(max(total, 1e-9))) <= np.log(FACTOR))
    return o / p, total, int(inside.sum()), ("does not hold", "partly", "holds")[n]


TERMS = (("full", "complete formula"), ("first", "first-order term alone"), ("along", "D read along the fitted curve"))


def report(day, x, more, sch, say):
    say("=" * 100)
    say(f"Day {day}" + (", test" if day == 4 else ", description only, since this day served the development"))
    for a in x:
        h, (q, se) = a["h"], a["q"]
        if day == 4:
            s = sch[h, 0]
            say(f"  {h:2d} h  {s['units']} preset units ({s['free']['units']} without the preset at m = 1.00, {sch[h, 36]['free']['units']} at 0.64), energy cost at m = 1.00 {s['cost']:.0f} $/h "
                f"({100 * (s['cost'] / s['free']['cost'] - 1):+.3f}% by the preset); largest excess over a post-outage limit {max(sch[h, i]['over'] for i in range(37)):.1f} MW")
        say(f"  {h:2d} h  all inputs, risk in multiples of the limit at m = 1.00, 0.96, ..., 0.64 " + " ".join(f"{v / EPS:.2f}" for v in q) + "; relative standard error " + " ".join(f"{v:.2f}" for v in se / q))
        say(f"        half 1 " + " ".join(f"{v / EPS:.2f}" for v in a["q1"]) + "; half 2 " + " ".join(f"{v / EPS:.2f}" for v in a["q2"]) + f"; deviation from the fits {a['off'][0]:.2f}, {a['off'][1]:.2f} standard errors")
    left = [a for a in x if not a.get("pre")]
    say("  hours left out (fitted risk in multiples of the limit at m = 1.00 and 0.64, half 1; half 2) "
        + (", ".join(f"{a['h']} h " + "; ".join(f"{u / EPS:.2f} {v / EPS:.2f}" for u, v in a["ends"]) for a in left) or "none"))
    use = [a for a in x if a.get("pre")]
    if not use:
        say("  no hour belongs to the case")
        return use, {}
    for a in use:
        p, s, t, r = a["pre"], a["same"], a["true"], a["raw"]
        say(f"  {a['h']:2d} h  m at the limit, half 1 {p['m0']:.3f}, half 2 {t['m0']:.3f}; D/L {a['plan']['D'] / EPS:.3f}; inputs of a sample {a['plan']['N'][0]:.3g}; lambda L {p['lam'] * EPS:.0f} $/h, c*''L^2 {p['curv'] * EPS ** 2:.0f} $/h")
        say(f"        extra cost $/h, predicted {p['full']:.1f} (first-order term {p['first']:.1f}, along the curve {p['along']:.1f}), observed {t['observed']:.1f} (standard error {t['se']:.2f}; "
            f"{100 * t['observed'] / a['base']:.3f}% of the dispatch cost), ratio {t['observed'] / p['full']:.2f}; returned in {100 * t['returned']:.1f}%, above the limit in {100 * t['over']:.2f}%, attempts {t['tries']:.2f}")
        say(f"        curves of half 2 for both sides, predicted {s['full']:.1f} (first-order term {s['first']:.1f}, along the curve {s['along']:.1f}), ratio {t['observed'] / s['full']:.2f}; half 2 without the fit, observed "
            + (f"{r['observed']:.1f}" if "observed" in r else "none"))
    say("-" * 100)
    res = {}
    for title, side, obs in (("prediction from half 1, observed on half 2 (main comparison)", "pre", "true"), ("curves of half 2 for both sides", "same", "true"),
                             ("prediction from half 1, observed on half 2 without the fit", "pre", "raw")):
        say(f"  {title}")
        for term, name in TERMS:
            h, o, p = ratios(use, side, term, obs)
            v = res[side, obs, term] = verdict(o, p)
            say(f"    {name}: ratio of the observed to the predicted extra cost {v[0].min():.2f} to {v[0].max():.2f}, median {np.median(v[0]):.2f}; within [1/{FACTOR}, {FACTOR}] at {v[2]} of {len(h)} hours; for the sum "
                f"{v[1]:.2f} ({o.sum():.0f} and {p.sum():.0f} $/h); {v[3]}")
            say("      by hour " + ", ".join(f"{i} h {r:.2f}" for i, r in zip(h, v[0])))
    y = [dict(a, own=dict(first=a["raw"]["predicted"], along=a["raw"].get("curve", np.nan))) for a in x if "predicted" in a["raw"]]
    for term in ("first", "along"):
        h, o, p = ratios(y, "own", term, "raw")
        v = verdict(o, p)
        say(f"  half 2 without the fit for both sides, as in the earlier script, {dict(TERMS)[term].replace('fitted ', '')}: within the factor at {v[2]} of {len(h)} hours; for the sum {v[1]:.2f}; {v[3]}")
    v = res["pre", "true", "full"]
    say(f"  {'OUTCOME BY THE PRESET RULE' if day == 4 else 'the preset rule would give'}: the complete formula {v[3] if v[3] != 'partly' else 'holds partly'} ({v[2]} of {len(v[0])} hours, sum {v[1]:.2f})")
    say(f"  {N_DIV} further divisions of the inputs, {N_REP_DIV} repetitions each (description)")
    sets = [[a for a in more if a["b"] == b and a.get("pre")] for b in range(1, N_DIV + 1)]
    sets = [y for y in sets if y]
    say(f"    hours that belong to the case {min(len(y) for y in sets)} to {max(len(y) for y in sets)}")
    for title, side, obs in (("half 1 against half 2", "pre", "true"), ("half 2 for both sides", "same", "true"), ("half 1 against half 2 without the fit", "pre", "raw")):
        for term, name in TERMS:
            V = [verdict(*ratios(y, side, term, obs)[1:]) for y in sets]
            t, n = np.array([u[1] for u in V]), np.array([u[2] / len(u[0]) for u in V])
            say(f"    {title}, {name}: " + ", ".join(f"{w} {100 * np.mean([u[3] == w for u in V]):.0f}%" for w in ("holds", "partly", "does not hold")) + f"; ratio for the sum, median {np.median(t):.2f} "
                f"(2.5% to 97.5%, {np.percentile(t, 2.5):.2f} to {np.percentile(t, 97.5):.2f}); share of hours within the factor, median {np.median(n):.2f}")
    return use, res


def stage_analysis(days, path3, path4, seeds, procs, say, table):
    rows = []
    with get_context("spawn").Pool(procs) as pool:
        for day, path in ((d, path3 if d == 3 else path4) for d in days):
            sch = gd.load(path("schedules"))
            hours = sorted({h for h, i in sch})
            cost = {h: np.array([sch[h, i]["cost"] for i in range(len(G.FAMILY))]) for h in hours}
            D = [gd.load(path(h)) for h in hours]
            runs, n, sec = sum(len(y["r"]) for a in D for y in a["runs"]), sum(a["n"] for a in D) * len(G.NODE), np.sum([a["sec"] for a in D], 0) / 3600
            say(f"day {day}, stored runs, {len(hours)} hours, {n:.3g} scored inputs, {runs} AC runs, core-hours {sec[0]:.2f} for the fast runs and {sec[1]:.2f} for the AC runs")
            main_, more = (pool.map(compare, [(path(h), h, cost[h], b, n, seeds) for b in B for h in hours], chunksize=1) for B, n in (((0,), N_REP), (range(1, N_DIV + 1), N_REP_DIV)))
            use, res = report(day, main_, more, sch, say)
            for a in use:
                p, s, t = a["pre"], a["same"], a["true"]
                rows.append([day, a["h"], a["q"][0][0], a["q"][0][-1], p["m0"], t["m0"], a["plan"]["D"] / EPS, p["lam"] * EPS, p["curv"] * EPS ** 2, p["first"], p["full"], p["along"], t["observed"], t["observed"] / p["full"],
                             t["observed"] / p["first"], t["observed"] / p["along"], t["observed"] / s["full"], t["observed"] / s["first"], a["raw"].get("observed", np.nan), 100 * t["observed"] / a["base"], 100 * t["returned"], 100 * t["over"]])
    if table:
        gd.write_table(folders.table("ac_model_studies", "day_ac_cost_day4.dat"), ["day", "h", "risk_first", "risk_last", "m0_half1", "m0_half2", "D_rel", "lambda_limit", "curvature_limit2", "first", "predicted", "along", "observed", "ratio",
                       "ratio_first", "ratio_along", "ratio_same", "ratio_same_first", "observed_raw", "observed_pct", "returned_pct", "over_pct"], rows)


# ------------------------------------------------------------------ test of the estimator
def stage_direct(path, seeds, procs, say):
    """Direct runs at two settings of every hour against the estimates from the stored runs of the family."""
    sch = gd.load(path("schedules"))
    hours = sorted({h for h, _ in sch})
    if not os.path.exists(path("direct")):
        with get_context("spawn").Pool(procs, A._init, (DAY, {(h, i): sch[h, i] for h in hours for i in DIRECT})) as pool:
            gd.store(path("direct"), A.direct(pool, [(h, i) for h in hours for i in DIRECT], N_DIRECT, seeds["tests"]))
    res, est = gd.load(path("direct")), {h: estimates(gd.load(path(h))) for h in hours}
    say(f"direct runs, {N_DIRECT} at each hour and setting, risk in multiples of the limit, and the estimate from the stored runs divided by it")
    for i in DIRECT:
        c, k = list(G.NODE).index(i), np.array([A.count(res[h, i], A.ELL) for h in hours])
        p, (q, se) = k / N_DIRECT, (np.array([est[h][j][c] for h in hours]) for j in (0, 1))
        total = q.sum() / p.sum()
        dev = total * np.sqrt((se ** 2).sum() / q.sum() ** 2 + 1.0 / k.sum())
        z = (q - p) / np.sqrt(se ** 2 + np.maximum(k, 1) / N_DIRECT ** 2)
        say(f"  m = {M_ALL[i]:.2f}: {k.sum()} failures; sum over the hours, ratio {total:.3f} (standard error {dev:.3f}); largest deviation at one hour {np.abs(z).max():.2f} standard errors ({hours[int(np.abs(z).argmax())]} h); by hour "
            + ", ".join(f"{h} h {a / EPS:.2f} {b / max(a, 1e-9):.2f}" for h, a, b in zip(hours, p, q)))


# ------------------------------------------------------------------ parts of the deviation, added after the results had been read
def both_halves(a):
    """Observed extra costs on both halves of one division, without the fit and with it."""
    path, h, cost, b, n_rep, seeds = a
    a, out = gd.load(path), []
    k = division(a["n"], h, b, seeds["tests"])
    for x in (half(a, k), half(a, ~k)):
        q, se = estimates(x)
        out.append([procedure(y, h, cost, n_rep, seeds["risk"]).get("observed", np.nan) for y in (x, on_curve(x, Fit(q, se), q))])
    return out


def end_slopes(f):
    """Ratio of the smaller to the larger slope of a fit at the ends of its settings."""
    v = 2 * f.p[0] * (M_RUN[f.use][[0, -1]] - f.mid) + f.p[1]
    return v.min() / v.max()


def stage_parts(days, folder, seeds, procs, say):
    with get_context("spawn").Pool(procs) as pool:
        for day, name in days:
            path = folder(name)
            sch = gd.load(path("schedules"))
            hours = sorted({h for h, _ in sch})
            cost = {h: np.array([sch[h, i]["cost"] for i in range(len(G.FAMILY))]) for h in hours}
            task = lambda B, n: [(path(h), h, cost[h], b, n, seeds) for b in B for h in hours]
            x = [a for a in pool.map(compare, task((0,), N_REP), chunksize=1) if a.get("pre")]
            say("=" * 100)
            say(f"day {day}, parts of the ratio of the observed to the predicted extra cost, complete formula, main division")
            bound = np.zeros(2, int)
            for a in x:
                o, p, s, t = a["true"]["observed"], a["pre"]["full"], a["same"]["full"], a["true"]
                b = gd.load(path(a["h"]))
                k = division(b["n"], a["h"], 0, seeds["tests"])
                e = [end_slopes(Fit(*estimates(half(b, y)))) for y in (k, ~k)]
                bound += np.array(e) < LEAST + 1e-6
                say(f"  {a['h']:2d} h  ratio {o / p:.2f} = {o / s:.2f} on the curves of half 2 x {s / p:.2f} from half 1 to half 2; ratio of the slopes at the ends of the fits {e[0]:.2f}, {e[1]:.2f}; "
                    f"action at the limit {100 * t['action'] / a['base']:.2f}% of the dispatch cost; largest excess over a post-outage limit at the limit {np.interp(-t['m0'], -M_ALL, [sch[a['h'], i]['over'] for i in range(37)]):.1f} MW")
            S = lambda f: sum(f(a) for a in x)
            full = S(lambda a: a["same"]["full"])
            say(f"  sums over the hours on the curves of half 2, relative to the complete formula: first-order term {S(lambda a: a['same']['first']) / full:.3f}, D along the curve {S(lambda a: a['true']['curve']) / full:.3f}, "
                f"margin of each setting {S(lambda a: a['true']['margins']) / full:.3f}, the same on the grid of 0.01 {S(lambda a: a['true']['grid']) / full:.3f}, observed {S(lambda a: a['true']['observed']) / full:.3f}")
            say(f"  fits with a slope at its lower bound, half 1 {bound[0]} and half 2 {bound[1]} of {len(x)}; cost of the actions at the limit {100 * S(lambda a: a['true']['action']) / S(lambda a: a['base']):.3f}% of the dispatch "
                f"cost of these hours, observed extra cost {100 * S(lambda a: a['true']['observed']) / S(lambda a: a['base']):.3f}%")
            more = pool.map(compare, task(range(1, N_DIV + 1), N_REP_DIV), chunksize=4)
            n0 = verdict(*ratios(x, "pre", "full")[1:])[2]
            V = [verdict(*ratios([a for a in more if a["b"] == b and a.get("pre")], "pre", "full")[1:]) for b in range(1, N_DIV + 1)]
            n = np.array([v[2] for v in V])
            say(f"  hours within the factor, main division {n0}; in {N_DIV} further divisions " + ", ".join(f"{i} in {c}" for i, c in zip(*np.unique(n, return_counts=True))) + f"; at most {n0} in {(n <= n0).sum()}")
            d = np.array(pool.map(both_halves, task(range(1, 21), N_REP_DIV), chunksize=1))
            d = np.abs(np.log(d[:, 0] / d[:, 1]))
            say("  share of the hours of 20 divisions at which the extra costs of the two halves differ by more than the factor, " + ", ".join(f"{t} {100 * np.mean(y[np.isfinite(y)] > np.log(FACTOR)):.1f}% (of {np.isfinite(y).sum()})"
                for t, y in zip(("without the fit", "with the fit"), d.T)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--stage", default="runs", choices=["runs", "analysis", "direct", "parts"])
    ap.add_argument("--day", type=int, default=0, choices=[0, 3, 4], help="stage analysis for one day, without the table")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        globals().update(QUICK)
    T0, say = time.time(), lambda t: print(t, flush=True)
    seeds = {k: v + 1000 * args.quick for k, v in SEEDS.items()}
    folder = lambda name: lambda k: os.path.join(HERE, "build", name, f"runs_{k:02d}.pkl" if isinstance(k, int) else k + ".pkl")
    path = folder("day_ac_cost_day4" + ("_quick" if args.quick else ""))
    os.makedirs(os.path.dirname(path("schedules")), exist_ok=True)
    say("=" * 100)
    say("Extra cost of a verified limit with the second-order term" + (" (QUICK TEST, other seeds)" if args.quick else "") + f"; stage {args.stage}" + time.strftime("; started %Y-%m-%d %H:%M"))
    if args.stage == "runs":
        stage_runs(path, seeds, args.procs, say)
    elif args.stage == "direct":
        stage_direct(path, seeds, args.procs, say)
    elif args.stage == "parts":
        stage_parts(((3, "day_ac_guarantee_cost"), (4, "day_ac_cost_day4")), folder, seeds, args.procs, say)
    else:
        stage_analysis((args.day,) if args.day else (3, 4), folder("day_ac_guarantee_cost"), path, seeds, args.procs, say, not args.day)
    say(time.strftime("ended %H:%M, ") + f"elapsed {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
