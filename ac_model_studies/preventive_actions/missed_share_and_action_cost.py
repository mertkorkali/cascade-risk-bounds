#!/usr/bin/env python3
"""Missed share of the failures, and risk and cost of the verified actions, from stored runs (IEEE 118-bus system, AC cascade model, days 3 to 6).

Run:   python3 -I ac_model_studies/preventive_actions/missed_share_and_action_cost.py [--part 1 2 3 4 5]
It makes no new run of a cascade model and writes no file. It needs dl/case118.m, the stored stages of n1_dispatch.py (build/day_ac_n1/),
n1_dispatch_with_risk_limit.py (build/day_ac_n1_risk/ and build/day_ac_n1_risk_day4/), cvar_limit_day4.py (build/day_ac_cvar_day4/), and
utility_outage_rates.py with its stage added (build/day_ac_utility_rates/). It also reads the stored tables of these scripts and of
random_accurate_runs_level.py, random_accurate_runs_gains.py, random_accurate_runs_small_set.py, and verified_actions_random_accurate_runs.py. It runs in one
process in about two minutes and prints every number. Its only random parts are Monte Carlo tests and simulations of the sampling error.

  Part 1  Does one declared missed share (10%) hold at other hours and for other schedules?
  Part 2  After how many hourly risks or verified actions does the estimator need fewer runs in total, if the direct runs that show its missed
          share count?
  Part 3  How much do the verified actions with N-1 constraints lower the risk?
  Part 4  What does it cost to use the actions only where they are needed, and what does each avoided MWh cost?
  Part 5  Further numbers, added after a second calculation with separate code (see below).

Written on December 13, 2026, after all results of days 1 to 6 had been read. The calculations describe stored runs and test nothing that was set
in advance. Five decisions were taken while the program was written.
  1. The risk of the actions comes from runs that had no part in the decision of the sequential test. On day 3 these are the runs after
     the decision, on day 4 the first 1,000,000 runs an hour of cvar_limit_day4.py. The values of the tables, which contain the runs up
     to the decision, stand beside it, and a simulation gives their bias.
  2. The limits of a ratio follow from the limits of its parts (function combine). Simulations give the coverage.
  3. At noon of day 3, where no action was verified, AC N-1 secure dispatch stays in operation in part 4.
  4. The losses of cascades that start with three branches are not stored. Part 4 therefore states the energy not served without them
     and, apart from that, with an assumed loss.
  5. After the first run of the program, the mean loss of a failure in part 4 was taken by hour where an hour has at least ten stored
     failures, since it differs between the hours.

Two sets of actions. Parts 1 and 2 use the 24 actions of verified_actions.py for day 3, which have no N-1 constraints. Parts 3 and 4 use the
actions with N-1 constraints of n1_dispatch_with_risk_limit.py, which were verified at 47 of the 48 hours of days 3 and 4 (not at noon of day 3).

Definitions. The energy not served (ENS) of a run is the larger loss of the two voltage-collapse rules, held for one hour. A failure is a
run with an ENS above the threshold. The level of an hour is the score that 2% of the inputs exceed. The missed share chi is the number of
failures below the level over the number of all failures. Intervals of shares are exact (Clopper-Pearson), and those of weighted sums of
counts are the ones of Fay and Feuer (1997). All intervals describe the sampling error of the runs and not other days or models.

Part 5 was written after the results of parts 1 to 4 and those of the second calculation had been read. It changes no number above it.
Only the two lower limits at the end of part 3, which had been rounded up, were rounded down after the second calculation.
  1. Limits of the missed share for all hours in one claim. The claim that no share exceeds 10% is false only if some hour lies above 10%, and the
     undivided 95% limit of that hour then fails with a probability of at most 5%. The largest of these limits is thus a 95% upper limit of the largest
     share. The limits at the level 0.05 over the number of hours in part 1 belong to separate statements for every hour. Holm's method gives the
     hours at which 10% is shown together.
  2. Intervals of the pooled share with the hours or the days as units.
  3. Failures that show 10% at all 24 hours in one claim, for equal shares and for shares that differ as on the 92 hours.
  4. The same runs against the direct verification of single actions, and the numbers of part 2 if both sides start with two outages only or if the time
     of the training runs counts.
  5. Bias of the ratio of all failures to all runs of many sequential tests.
  6. Cascades without an initiating outage beside the risks at the rates of the two utilities.
  7. The cost of part 4 with the quadratic costs of the case file instead of one linear cost for each unit, and start-ups of units that then run for one
     hour only. Every hour is dispatched alone, without ramp limits or minimum run times.

Limits. The level was chosen on day 3. Four of the 96 hours have no missed share, since the rules of the earlier scripts left out hours with a risk below
5e-5 at their threshold. The schedules of parts 1 and 2 are the least-cost dispatch without action and the 24 actions, so nothing here shows the missed
share for other schedules. Both schedules of part 4 were run with the same random numbers, but the intervals of the factors treat their counts as
independent, so they are probably a little too wide.
Seeds: 20261601, with the number of the part.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, argparse
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from scipy import stats, optimize, special
import dc_cascade_model as c118
import stratified_sampling_day as gd
import utility_outage_rates as U                                       # groups of branches, rates, and limit (definitions only)
from stratified_sampling_one_hour import family_list

CHI = 0.10                                                             # declared missed share
ELL, EPS, SEED = 500.0, 1e-4, 20261601
TRAIN = {"large": 163_822, "small": 20_935}                            # AC runs of the two training sets
N_CHI = 48_000_000                                                     # direct runs of day 3 under the actions
NO_LOAD, START_UP = 250.0, 1000.0                                      # $ for each added unit-hour and start-up (n1_dispatch.py)
LIMIT, NOON = 1 / 87600, (3, 12)                                       # one event in ten years; hour without a verified action
say = lambda t="": print(t, flush=True)
T0 = time.time()


# ------------------------------------------------------------------ reading
def table(folder, name):
    return np.genfromtxt(folders.table(folder, name), names=True)


def stored(*p):
    return gd.load(os.path.join(HERE, "build", *p))


# ------------------------------------------------------------------ intervals
def low(k, n, a):
    return float(stats.beta.ppf(a, k, n - k + 1)) if k else 0.0


def up(k, n, a):
    return float(stats.beta.ppf(1 - a, k + 1, n - k)) if k < n else 1.0


def exact(k, n, a=0.05):
    """Share and exact two-sided interval (Clopper-Pearson)."""
    return k / n, low(k, n, a / 2), up(k, n, a / 2)


def weighted(k, w, a=0.05):
    """Sum of w k for Poisson counts k with the interval of Fay and Feuer (1997)."""
    k, w = np.asarray(k, float), np.asarray(w, float)
    y, v, m = (w * k).sum(), (w * w * k).sum(), w.max()
    lo = v / (2 * y) * stats.chi2.ppf(a / 2, 2 * y * y / v) if y > 0 else 0.0
    return float(y), float(lo), float((v + m * m) / (2 * (y + m)) * stats.chi2.ppf(1 - a / 2, 2 * (y + m) ** 2 / (v + m * m)))


def combine(f, parts):
    """Value and interval of f > 0 of independent parts (estimate, lower limit, upper limit). The deviations of log f at the limits of
    each part are added in quadrature (method of variance estimates recovery)."""
    x = [p[0] for p in parts]
    v, dn, hi = np.log(f(*x)), 0.0, 0.0
    for i, p in enumerate(parts):
        with np.errstate(divide="ignore"):
            d = [np.log(f(*(x[:i] + [e] + x[i + 1:]))) - v for e in p[1:]]
        hi += max(*d, 0.0) ** 2
        dn += min(*d, 0.0) ** 2
    return float(np.exp(v)), float(np.exp(v - np.sqrt(dn))), float(np.exp(v + np.sqrt(hi)))


over = lambda x, y: x / y
kept = lambda x, y, z: (x + y) / (z + y)                              # y is the part that does not change
pc = lambda x, d=2: f"{100 * x[0]:.{d}f}% [{100 * x[1]:.{d}f}, {100 * x[2]:.{d}f}]"
sc = lambda x, s=1e-5, d=2: f"{x[0] / s:.{d}f} [{x[1] / s:.{d}f}, {x[2] / s:.{d}f}]e{int(round(np.log10(s)))}"
ra = lambda x, d=1: f"{x[0]:.{d}f} [{x[1]:.{d}f}, {x[2]:.{d}f}]"


def title(t):
    say(); say("=" * 130); say(t); say("=" * 130)


# ================================================================== part 1
def equal_shares(b, n, rng, reps=400_000, chunk=50_000):
    """Monte Carlo tests of equal shares at all hours, given the failures n of each hour and the total number below the level. The
    statistics are Pearson's chi-square, the probability of the table (Fisher, Freeman, and Halton), and the largest share."""
    b, n = np.asarray(b, int), np.asarray(n, int)
    if b.sum() == 0:
        return None
    e = b.sum() * n / n.sum()
    T = (lambda a: ((a - e) ** 2 / e).sum(-1) / (1 - b.sum() / n.sum()),
         lambda a: -(special.gammaln(n + 1) - special.gammaln(a + 1) - special.gammaln(n - a + 1)).sum(-1),
         lambda a: (a / n).max(-1))
    hit = np.zeros(3)
    for _ in range(reps // chunk):
        a = rng.multivariate_hypergeometric(n, int(b.sum()), size=chunk, method="marginals")
        hit += [(t(a) >= t(b) - 1e-9).sum() for t in T]
    return (1 + hit) / (1 + reps), float(T[0](b)), b.size - 1


def spread(b, n):
    """Maximum-likelihood fit of a beta distribution of the hourly shares (mean, share of hours above 5% and above 10%, gain in the log-likelihood,
    parameters)."""
    def nll(t):
        m, s = special.expit(t[0]), np.exp(t[1])
        return -(special.betaln(b + m * s, n - b + (1 - m) * s) - special.betaln(m * s, (1 - m) * s)).sum()
    r = min((optimize.minimize(nll, [special.logit(b.sum() / n.sum()), s0], method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
             for s0 in (2.0, 4.0, 6.0)), key=lambda q: q.fun)
    m, s, p = special.expit(r.x[0]), np.exp(r.x[1]), b.sum() / n.sum()
    one = -(b * np.log(p) + (n - b) * np.log1p(-p)).sum()
    return m, stats.beta.sf(0.05, m * s, (1 - m) * s), stats.beta.sf(0.10, m * s, (1 - m) * s), one - r.fun, (m * s, (1 - m) * s)


ROWS = []


def shares(name, b, n, label, rng, short=None):
    b, n = np.asarray(b, int), np.asarray(n, int)
    B, N, m = int(b.sum()), int(n.sum()), b.size
    one, joint = np.array([up(k, q, 0.05) for k, q in zip(b, n)]), np.array([up(k, q, 0.05 / m) for k, q in zip(b, n)])
    i = int(np.argmax(b / n + 1e-9 * one))                            # for equal shares the hour with the larger limit
    say(name)
    say(f"  hours compared {m}; failures of direct runs {N} ({n.min()} to {n.max()} an hour, median {np.median(n):.0f}); below the level {B}; share {pc(exact(B, N))}; one-sided exact 95% upper limit {100 * up(B, N, 0.05):.2f}%")
    say(f"  mean of the hourly shares {100 * (b / n).mean():.2f}%; hours with at least one failure below the level {(b > 0).sum()}; largest share {b[i]} of {n[i]} at {label[i]}, {pc(exact(b[i], n[i]), 1)}"
        + ("" if B else " (share 0 at all hours; this is the hour with the fewest failures)"))
    say(f"  estimate below 10% at {(b / n < CHI).sum()} of {m} hours; one-sided exact 95% upper limit of the hour alone below 10% at {(one < CHI).sum()} (largest {100 * one.max():.1f}% at {label[int(one.argmax())]}"
        + (f"; not below 10% at {', '.join(f'{label[j]} ({b[j]} of {n[j]}, {100 * one[j]:.1f}%)' for j in np.flatnonzero(one >= CHI))}" if (one >= CHI).any() else "") + ")")
    say(f"  separate limits of the {m} hours that hold together (each at the level 0.05/{m}) below 10% at {(joint < CHI).sum()} (largest {100 * joint.max():.1f}%)")
    q = equal_shares(b, n, rng)
    if q is None:
        say("  test of equal shares not possible, since no failure lies below the level")
    else:
        say(f"  test of equal shares at all hours, chi-square {q[1]:.1f} with {q[2]} degrees of freedom, Monte Carlo p = {q[0][0]:.1e}; with the probability of the table p = {q[0][1]:.1e}; with the largest share p = {q[0][2]:.1e} (400,000 tables, smallest possible p 2.5e-06)")
    if short:
        ROWS.append((short, m, N, B, pc(exact(B, N)), f"{b[i]} of {n[i]}, {pc(exact(b[i], n[i]), 1)}", (b / n < CHI).sum(), (one < CHI).sum(), (joint < CHI).sum(), "none" if q is None else f"{q[0][0]:.1e}"))
    return exact(B, N)


def part1():
    title("PART 1. Share of the failures below the level (declared value 10%)")
    rng = np.random.default_rng([SEED, 1])
    A, S, V = table("ac_model_studies", "day_ac_routing_level.dat"), table("ac_model_studies", "day56_ac_routing_small.dat"), table("ac_model_studies", "day_ac_routing_verify.dat")
    lab = lambda T: [f"{int(h)} h of day {int(d)}" for d, h in zip(T["day"], T["h"])]
    pick = lambda T, d, c="below": (T[c][T["day"] == d], T["direct_failures"][T["day"] == d], [x for x, q in zip(lab(T), T["day"]) if q == d])
    new = {3: pick(A, 3), 4: pick(A, 4), 5: pick(S, 5), 6: pick(S, 6)}
    old = {3: new[3], 4: new[4], 5: pick(S, 5, "below_large"), 6: pick(S, 6, "below_large")}
    join = lambda D, P: (np.concatenate([P[d][0] for d in D]), np.concatenate([P[d][1] for d in D]), sum([P[d][2] for d in D], []))
    out = {}
    for d in (3, 4, 5, 6):
        out[d] = shares(f"Day {d}, schedule without action, score with {TRAIN['large' if d < 5 else 'small']:,} training runs" + (" (the level of 2% was chosen on this day)" if d == 3 else ""), *new[d], rng, f"day {d}")
    out["all"] = shares("Days 3 to 6 together (two scores)", *join((3, 4, 5, 6), new), rng, "days 3 to 6")
    out["456"] = shares("Days 4 to 6 together (days without part in the choice of the level)", *join((4, 5, 6), new), rng, "days 4 to 6")
    for d in (5, 6):
        out["old", d] = shares(f"Day {d}, schedule without action, earlier score with {TRAIN['large']:,} training runs", *old[d], rng, f"day {d}, earlier score")
    out["old"] = shares("Days 3 to 6 together, one and the same score (163,822 training runs)", *join((3, 4, 5, 6), old), rng, "days 3 to 6, earlier score")
    b, n, _ = join((3, 4, 5, 6), new)
    m, p5, p10, gain, _ = spread(b, n)
    say(f"Beta distribution fitted to the shares of the {b.size} hours (a description and no test), mean {100 * m:.2f}%, {100 * p5:.1f}% of the hours above 5%, {100 * p10:.2f}% above 10%; its log-likelihood lies {gain:.1f} above that of one common share")
    d4 = [(int(new[d][0].sum()), int(new[d][1].sum())) for d in (3, 4, 5, 6)]
    q = equal_shares([x[0] for x in d4], [x[1] for x in d4], rng)
    say(f"Shares of the four days ({', '.join(f'{x} of {y}' for x, y in d4)}), test of equal daily shares, chi-square {q[1]:.2f} with 3 degrees of freedom, p = {q[0][0]:.2f}")
    out["act"] = shares("The 24 verified actions of day 3 (limit 500 MWh, score of days 1 and 2 without action, 2,000,000 direct runs an hour)", V["missed"], V["direct_failures"], [f"{int(h)} h" for h in V["h"]], rng, "24 actions of day 3")
    say("Shares from further, separate samples of direct runs (docs/RESULTS.md, sections on random_accurate_runs_day4.py and random_accurate_runs_small_set.py)")
    say(f"  day 4, second sample of 24,000,000 runs, 15 of 2,753, {pc(exact(15, 2753))} (interval calculated here); with the first sample {22 + 15} of {2728 + 2753}, {pc(exact(37, 5481))}")
    say("  days 5 and 6, 34.4 million new runs at the 45 hours, 0.99% [0.61, 1.53] and 0.69% [0.37, 1.18]; both samples together 0.75% and 0.55% (the text does not state the counts)")
    say(f"  19 h of day 6, both samples, 12 of 218, {pc(exact(12, 218), 1)} (interval calculated here); one-sided exact 95% upper limit {100 * up(12, 218, 0.05):.1f}%")
    lim = up(int(b.sum()), int(n.sum()), 0.05)
    say("What a pooled limit leaves open at one hour")
    say(f"  With 24 hours and equal numbers of failures, an hour that misses all of its failures adds {100 / 24:.1f} percentage points to the pooled share, so a pooled limit of 10% does not exclude such an hour.")
    say(f"  The pooled one-sided upper limit of days 3 to 6, {100 * lim:.2f}% of {int(n.sum())} failures, is {lim * n.sum():.0f} failures, and a median hour has {np.median(n):.0f} failures in all.")
    say("Summary (hours compared; failures; below the level; share; largest share at one hour; hours with estimate, one-sided 95% limit, and limit at the level 0.05 over the number of hours below 10%; p of equal shares)")
    for r in ROWS:
        say("  " + " | ".join(str(x) for x in r))
    return out


# ================================================================== part 2
def allowed(n, level):
    """Largest number of failures below the level with which the one-sided exact upper limit of n failures is at most CHI (-1 if none)."""
    k = stats.binom.ppf(level, n, CHI).astype(int) + 1
    while True:
        bad = (k >= 0) & (stats.binom.cdf(k, n, CHI) > level)
        if not bad.any():
            return k
        k = np.where(bad, k - 1, k)


def needed(chi, level, power, top=6000):
    """Smallest number of direct failures with which the limit CHI is shown with at least this probability if the share is chi, the number
    of them that may lie below the level, the probability, and the number from which on every larger one suffices."""
    n = np.arange(1, top)
    k = allowed(n, level)
    p = np.where(k >= 0, stats.binom.cdf(k, n, chi), 0.0)
    ok = p >= power
    assert ok.any() and ok[-1]
    i = int(np.argmax(ok))
    return int(n[i]), int(k[i]), float(p[i]), int(n[~ok][-1] + 1)


def part2(pooled):
    title("PART 2. Number of hourly risks after which the estimator needs fewer runs in total (one AC run is one input under both collapse rules)")
    A, S, V, G = (table("ac_model_studies", x) for x in ("day_ac_routing_level.dat", "day56_ac_routing_small.dat", "day_ac_routing_verify.dat", "day_ac_routing_gains.dat"))
    sets = {"large": ("days 3 and 4, 163,822 training runs (runs_B of day_ac_routing_level.dat)", A["runs_direct"], A["runs_B"], "large"),
            "gains": ("the same days, runs_B from the failures of the direct runs (day_ac_routing_gains.dat)", G["runs_direct"], G["runs_B"], "large"),
            "small": ("days 5 and 6, 20,935 training runs (runs_B of day56_ac_routing_small.dat)", S["runs_direct"], S["runs_B"], "small")}
    assert np.allclose(G["runs_direct"], 100 * (1 / G["risk"] - 1), rtol=1e-9)
    save = {k: (d.mean(), b.mean()) for k, (_, d, b, _) in sets.items()}
    for k, (name, d, b, _) in sets.items():
        say(f"  {name}: {d.size} hourly risks, mean direct runs {d.mean():,.0f}, mean runs with one level {b.mean():,.0f} ({b.min():,.0f} to {b.max():,.0f}), runs saved for each hourly risk {d.mean() - b.mean():,.0f}, ratio of the sums {d.sum() / b.sum():.0f}")
    say(f"  direct runs for a coefficient of variation of 10%, {100 * (1 / 1e-4 - 1):,.0f} at a risk of 1e-4 and {100 * (1 / 5e-5 - 1):,.0f} at 5e-5")

    def pays(n_chi, n_train, saved):
        """Runs spent once over the runs saved each time, and the first whole number with a total below direct sampling."""
        q = (n_chi + n_train) / saved
        return q, int(np.floor(q)) + 1

    say("(a) Number H of hourly risks from which on the total (runs for chi, training runs, and runs of the estimator) lies below direct sampling")
    for k, (name, _, _, t) in sets.items():
        sv = save[k][0] - save[k][1]
        x, y = pays(N_CHI, TRAIN[t], sv), pays(0, TRAIN[t], sv)
        say(f"  n_chi = {N_CHI:,}, {name}: H = {x[1]} ({x[0]:.2f}); without the runs for chi H = {y[1]} ({y[0]:.3f})")
        if k != "gains":
            x, y = pays(N_CHI, TRAIN[t], save[k][0] / 2 - save[k][1]), pays(N_CHI / 2, TRAIN[t], save[k][0] / 2 - save[k][1])
            say(f"    against direct sampling of the inputs with an initiating outage only, which needs half as many runs, H = {x[1]} ({x[0]:.2f}); if the runs for chi also omitted the inputs without an outage (24,000,000 runs), H = {y[1]} ({y[0]:.2f})")
    for day, r in ((3, 6.88), (4, 4.02)):
        d = A["runs_direct"][A["day"] == day].mean()
        say(f"  processor time, day {day} (ratio {r} of direct sampling to one level without the training runs, docs/RESULTS.md, section on random_accurate_runs_level.py): 48,000,000 direct runs take the time of {N_CHI / d:.1f} direct estimates, each estimate saves {100 * (1 - 1 / r):.0f}% of the time of one, so H is about {N_CHI / d / (1 - 1 / r):.0f}")
    say("(b) Number of days with 24 verifications each from which on the total lies below direct verification")
    direct, est = V["direct_runs_expected"].sum(), 203_238
    assert abs(direct - 14_663_000) < 500
    day = direct - est
    say(f"  expected direct runs for the 24 actions {direct:,.0f}, with the score {est:,} (docs/RESULTS.md, section on verified_actions_random_accurate_runs.py, 164,707 runs made), saved on each day {day:,.0f}")
    for t in ("large", "small"):
        x = pays(N_CHI, TRAIN[t], day)
        say(f"  n_chi = {N_CHI:,}, n_train = {TRAIN[t]:,}: {x[0]:.2f} days, that is, on day {x[1]}" + (" (the verification was made with the large training set only)" if t == "small" else ""))
    say(f"  against direct runs that start with two outages only, about 6.1 million for the 24 actions (same section): {pays(N_CHI, TRAIN['large'], 6.1e6 - est)[0]:.1f} days")
    say(f"  processor time (ratio 3.5 at the expected numbers without the training runs, same section): {N_CHI / direct / (1 - 1 / 3.5):.1f} days")

    say("(c) Direct failures that are needed to show a missed share of at most 10% (exact one-sided limits)")
    chi0 = pooled["all"][0]
    truth = ((f"{100 * chi0:.2f}% (pooled share of days 3 to 6)", chi0), ("2%", 0.02), ("5.5% (19 h of day 6)", 12 / 218))
    res = {}
    tags = (("pool", "one pooled share, confidence 95%", 1, 0.05, 0.9), ("each", "24 hours separately, jointly 95%, success at each hour with 90%", 24, 0.05 / 24, 0.9),
            ("joint", "24 hours separately, jointly 95%, success at all 24 hours together with 90%", 24, 0.05 / 24, 0.9 ** (1 / 24)))
    for name, c in truth:
        for tag, text, mult, lv, pw in tags:
            a = res[tag, name] = needed(c, lv, pw)
            say(f"  true share {name}; {text}: {a[0]} failures{'' if mult == 1 else ' an hour'}, at most {a[1]} of them below the level, probability of success {100 * a[2]:.1f}%"
                + (f" at one hour and {100 * a[2] ** 24:.1f}% at all 24; {24 * a[0]:,} failures for 24 hours" if mult > 1 else "") + f"; every number from {a[3]} on suffices")
    say(f"  smallest numbers with which the limit can be shown at all (no failure below the level), {int(np.ceil(np.log(0.05) / np.log(0.9)))} for the pooled share and {int(np.ceil(np.log(0.05 / 24) / np.log(0.9)))} an hour for separate limits of 24 hours")
    b, n = V["missed"], V["direct_failures"]
    say(f"  the 48,000,000 direct runs of day 3 met {int(n.sum())} failures ({int(n.min())} to {int(n.max())} an hour), {n.sum() / res['pool', truth[0][0]][0]:.0f} times the pooled need, and show 10% with separate limits at the level 0.05/24 at {int((np.array([up(int(x), int(y), 0.05 / 24) for x, y in zip(b, n)]) <= CHI).sum())} of 24 hours (at all 24 in one claim, see part 5)")
    say("  Direct runs until these numbers of failures are met (expected number, failures / p), and the numbers of (a) and (b) with them")
    ratio = save["large"][0] / save["large"][1]
    for tag, text, mult, _, _ in tags:
        for name, _ in truth[:2]:
            f = res[tag, name][0] * mult
            for p in (1e-4, 5e-5):
                d = 100 * (1 / p - 1)
                sv, runs = d * (1 - 1 / ratio), f / p
                x, y, z, w = pays(runs, TRAIN["large"], sv), pays(runs, TRAIN["small"], sv), pays(runs, TRAIN["large"], day), pays(runs, TRAIN["small"], day)
                say(f"    {text}; true share {name}; p = {p:.0e}: {f:,} failures, {runs:,.0f} direct runs ({runs / mult / d:.2f} times a direct estimate of one hourly risk{'' if mult == 1 else ', for each hour'}); "
                    f"(a) H = {x[1]} ({x[0]:.2f}) with 163,822 and {y[1]} ({y[0]:.2f}) with 20,935 training runs; (b) {z[0]:.2f} and {w[0]:.2f} days")
    say(f"    For (a), the ratio of direct runs to runs with one level ({ratio:.0f} on days 3 and 4) is assumed at both risks. For (b), the mean risk of the 24 actions is {V['risk'].mean():.2e}, so the values at p = 5e-05 apply.")
    a, c, m1, m2 = res["pool", truth[0][0]][0], res["joint", truth[0][0]][0], int(np.ceil(np.log(0.05) / np.log(0.9))), int(np.ceil(np.log(0.05 / 24) / np.log(0.9)))
    say(f"    For one action alone, one statement at 95% needs {a} failures at p = 5e-05, {a / 5e-5:,.0f} direct runs (smallest possible number {m1} failures, {m1 / 5e-5:,.0f} runs), and a separate limit at the level 0.05/24 {c} failures, {c / 5e-5:,.0f} runs (smallest {m2}, {m2 / 5e-5:,.0f}). "
        f"Its direct verification takes {direct / 24:,.0f} expected runs (mean of the 24).")


# ================================================================== stored runs of parts 3 and 4
def merge(rs):
    return dict({k: np.concatenate([r[k] for r in rs]) for k in ("u", "l", "fam")}, n=sum(r["n"] for r in rs))


loss = lambda r: np.maximum(r["u"], r["l"])
fails = lambda r: int((loss(r) > ELL).sum())


def read_runs():
    """Runs by (day, hour) of AC N-1 secure dispatch, all runs of the last attempt of the actions, the decision of its test, and the separate runs."""
    n1, act, dec, sep = {}, {}, {}, {}
    b = [stored("day_ac_n1", f"risk_n1_{j}.pkl") for j in range(4)]
    d4 = stored("day_ac_cvar_day4", "n1.pkl")
    for h in range(24):
        n1[3, h], n1[4, h] = merge([x[h, "n1"] for x in b]), d4[h]
        for d, name in ((3, "day_ac_n1_risk"), (4, "day_ac_n1_risk_day4")):
            v = stored(name, f"hour{h}.pkl")["ver"][-1]
            act[d, h], dec[d, h] = v["runs"], (v["state"], v["n"], v["k"], v["key"])
        sep[3, h] = (fails(act[3, h]) - dec[3, h][2], act[3, h]["n"] - dec[3, h][1])
        sep[4, h] = merge(stored("day_ac_cvar_day4", f"test_{h:02d}.pkl")[:10])
    assert all(np.isfinite(loss(r)).all() for q in (n1, act) for r in q.values())
    assert all(r["n"] == 400_000 for r in n1.values()) and all(sep[4, h]["n"] == 1_000_000 for h in range(24))
    return n1, act, dec, sep


def counts_of(n1, act, dec, sep):
    """Failures and runs by (day, hour) of AC N-1 secure dispatch and of the actions (tables, up to the decision, separate runs)."""
    N1, ALL = ({c: (fails(r), r["n"]) for c, r in q.items()} for q in (n1, act))
    return N1, ALL, {c: (v[2], v[1]) for c, v in dec.items()}, {c: (v if c[0] == 3 else (fails(v), v["n"])) for c, v in sep.items()}


# ================================================================== part 3
def sequential(p, reps, rng, least=500_000):
    """Simulated verifications at the risk p with the test of n1_dispatch_with_risk_limit.py (first attempt). Returns the state
    (1 accepted, 2 above, 3 no decision), runs and failures up to the decision, all runs, and all failures."""
    K, n, k, state, act = np.zeros(reps), np.zeros(reps, int), np.zeros(reps, int), np.zeros(reps, int), np.arange(reps)
    while act.size:
        y = rng.binomial(1000, p, act.size)
        q = (k[act] + 0.5 * EPS * 20000) / (n[act] + 20000)
        b = np.minimum(np.maximum(1 - q / EPS, 0.0), 0.95) / (1 - EPS)
        K[act] += (1000 - y) * np.log1p(b * EPS) + y * np.log1p(b * (EPS - 1))
        n[act] += 1000; k[act] += y
        s = np.where(K[act] >= -np.log(0.025 / 24 / 2), 1, np.where((n[act] >= 100_000) & (k[act] - 4 * np.sqrt(k[act]) > n[act] * EPS), 2, np.where(n[act] >= 1_000_000, 3, 0)))
        state[act] = s
        act = act[s == 0]
    m = np.where(state == 1, np.maximum(least, np.ceil(n / 40000).astype(int) * 40000), np.ceil(n / 40000).astype(int) * 40000)
    return state, n, k, m, k + rng.binomial(m - n, p)


def mean_of(Q, cells):
    """Mean over the cells of the estimated risks with its interval."""
    k, n = np.array([Q[c][0] for c in cells], float), np.array([Q[c][1] for c in cells], float)
    return weighted(k, 1 / n / len(cells))


def part3(n1, act, dec, sep):
    title("PART 3. Risk Pr(ENS > 500 MWh) under AC N-1 secure dispatch and under the verified actions with N-1 constraints")
    rng = np.random.default_rng([SEED, 3])
    N1, ALL, DEC, SEP = counts_of(n1, act, dec, sep)
    AFT = {c: (ALL[c][0] - DEC[c][0], ALL[c][1] - DEC[c][1]) for c in ALL}
    T = {3: table("summary_figure", "day_ac_n1_risk.dat"), 4: table("ac_model_studies", "day4_ac_n1_risk.dat")}
    assert all(abs(T[d]["risk"][h] - ALL[d, h][0] / ALL[d, h][1]) < 1e-12 and T[d]["runs"][h] == ALL[d, h][1] for d, h in ALL)
    assert np.allclose(table("summary_figure", "day_ac_n1.dat")["risk"] if "risk" in table("summary_figure", "day_ac_n1.dat").dtype.names else [N1[3, h][0] / 4e5 for h in range(24)], [N1[3, h][0] / 4e5 for h in range(24)])
    day = lambda d, noon=True: [(d, h) for h in range(24) if noon or (d, h) != NOON]
    total = lambda Q, c: (sum(Q[x][0] for x in c), sum(Q[x][1] for x in c))
    say("The risks of the actions in the tables come from all runs of the last attempt, those up to the decision of the sequential test and further ones up to at least 500,000 in all.")
    for d in (3, 4):
        c = day(d, False)
        say(f"  day {d}, {len(c)} hours with a verified action: up to the decision {total(DEC, c)[0]} failures in {total(DEC, c)[1]:,} runs, afterwards {total(AFT, c)[0]} in {total(AFT, c)[1]:,}, together {total(ALL, c)[0]} in {total(ALL, c)[1]:,}; "
            f"separate runs used here {total(SEP, c)[0]} in {total(SEP, c)[1]:,} ({min(SEP[x][1] for x in c):,} to {max(SEP[x][1] for x in c):,} an hour)")
    say("Bias of the estimates (100,000 simulated verifications for each risk with the rule of the script, no run of a cascade model)")
    seen = {}
    for p in (1e-5, 2e-5, 3e-5, 4e-5, 5e-5, 6e-5, 7e-5, 9.8e-5):
        s, n, k, m, K = sequential(p, 100_000, rng)
        a, z = s == 1, s == 3
        for q in np.unique(k[a])[:60]:
            x, y = n[a][k[a] == q], seen.get(int(q), (10 ** 9, 0))
            seen[int(q)] = (min(x.min(), y[0]), max(x.max(), y[1]))
        if a.mean() > 0.01:
            e = [x / p - 1 for x in ((k / n)[a].mean(), (K / m)[a].mean(), ((K - k)[a & (m > n)] / (m - n)[a & (m > n)]).mean())]
            say(f"  risk {p:.1e}: accepted {100 * a.mean():5.1f}%, mean number of runs to the decision {n.mean():,.0f}; relative bias in the accepted cases {100 * e[0]:+.1f}% for the runs up to the decision, {100 * e[1]:+.1f}% for all runs, {100 * e[2]:+.1f}% for those after it"
                + (f"; no decision in {100 * z.mean():.0f}%, bias there {100 * ((k / n)[z].mean() / p - 1):+.1f}%" if z.mean() > 0.01 else ""))
        else:
            say(f"  risk {p:.1e}: accepted {100 * a.mean():.2f}%; no decision in {100 * z.mean():.1f}%, bias there {100 * ((k / n)[z].mean() / p - 1):+.1f}%")
    bad = [c for c, v in dec.items() if v[0] == "accepted" and not (v[2] in seen and seen[v[2]][0] <= v[1] <= seen[v[2]][1])]
    assert not bad, bad
    say("  The 47 stored decisions lie in the range of the numbers of runs that the simulated test gives for the same numbers of failures.")
    k1, n_1, k2, n_2 = (np.array([q[4, h][j] for h in range(24)], float) for q, j in ((ALL, 0), (ALL, 1), (SEP, 0), (SEP, 1)))
    q = n_1 / (n_1 + n_2); v = (k1 + k2) * q * (1 - q)
    z, x2 = (k1 - (k1 + k2) * q).sum() / np.sqrt(v.sum()), ((k1 - (k1 + k2) * q) ** 2 / np.maximum(v, 1e-9)).sum()
    say(f"The two samples of day 4. The runs of the table have {int(k1.sum())} failures, against {((k1 + k2) * q).sum():.0f} expected from both samples together ({z:+.2f} standard errors, two-sided p = {2 * stats.norm.sf(abs(z)):.3f}). "
        f"By hour, chi-square is {x2:.1f} with 24 degrees of freedom (p = {stats.chi2.sf(x2, 24):.2f}), so no single hour causes the difference. The means are {k1.dot(1 / n_1) / 24:.2e} (table) and {k2.dot(1 / n_2) / 24:.2e} (separate runs).")

    say("Hour by hour, AC N-1 secure dispatch; action from the separate runs; action as in the tables; state of the last attempt")
    for c in sorted(N1):
        say(f"  day {c[0]}, {c[1]:2d} h: {sc(exact(*N1[c]))} ({N1[c][0]}); {sc(exact(*SEP[c])) if SEP[c][1] else 'no separate runs'} ({SEP[c][0]} in {SEP[c][1]:,}); {sc(exact(*ALL[c]))} ({ALL[c][0]} in {ALL[c][1]:,}); {dec[c][0]}")

    say("Mean of the hourly risks, and the factor between the two schedules")
    cases = {}
    for name, cells in (("day 3 without noon", day(3, False)), ("day 4", day(4)), ("both days without noon of day 3", day(3, False) + day(4))):
        a, b, c = mean_of(N1, cells), mean_of(SEP, cells), mean_of(ALL, cells)
        cases[name] = cells
        say(f"  {name} ({len(cells)} hours): AC N-1 secure dispatch {sc(a)}; actions, separate runs {sc(b)}, factor {ra(combine(over, [a, b]))}; actions, runs of the tables {sc(c)}, factor {ra(combine(over, [a, c]))}")
        if name == "day 4":
            t = mean_of({x: (ALL[x][0] + SEP[x][0], ALL[x][1] + SEP[x][1]) for x in cells}, cells)
            say(f"    both samples of day 4 together {sc(t)}, factor {ra(combine(over, [a, t]))}")
    SEPN = {**SEP, NOON: ALL[NOON]}                                   # last attempt at noon, all of its runs (it ended without a decision)
    for name, cells in (("day 3 with noon", day(3)), ("both days with noon of day 3", day(3) + day(4))):
        a, b, c = mean_of(N1, cells), mean_of(SEPN, cells), mean_of(ALL, cells)
        rest, m = [x for x in cells if x != NOON], len(cells)
        scale = lambda t, w: tuple(x * w / m for x in t)
        pa, pn, pb, pc_ = scale(mean_of(N1, rest), len(rest)), scale(exact(*N1[NOON]), 1), scale(mean_of(SEP, rest), len(rest)), scale(mean_of(ALL, rest), len(rest))
        say(f"  {name} ({m} hours), last attempt at noon (not verified, {ALL[NOON][0]} failures in {ALL[NOON][1]:,} runs): AC N-1 secure dispatch {sc(a)}; actions, separate runs at the other hours {sc(b)}, factor {ra(combine(over, [a, b]))}; runs of the tables {sc(c)}, factor {ra(combine(over, [a, c]))}")
        say(f"    AC N-1 secure dispatch kept at noon ({sc(exact(*N1[NOON]))}): mean {(pb[0] + pn[0]) / 1e-5:.2f}e-5, factor {ra(combine(kept, [pa, pn, pb]))}; with the runs of the tables mean {(pc_[0] + pn[0]) / 1e-5:.2f}e-5, factor {ra(combine(kept, [pa, pn, pc_]))}")

    say("Coverage of the 95% intervals of the factor (4,000 simulated pairs of samples, risks of the tables taken as the truth)")
    for name, cells in cases.items():
        pa, pb = np.array([N1[c][0] / N1[c][1] for c in cells]), np.array([ALL[c][0] / ALL[c][1] for c in cells])
        na, nb = np.array([N1[c][1] for c in cells], float), np.array([SEP[c][1] for c in cells], float)
        sim = [sequential(p, 4000, rng) for p in pb]
        kt, nt, kd, nd = (np.array([s[j] for s in sim], float) for j in (4, 3, 2, 1))
        true, hit = pa.mean() / pb.mean(), np.zeros(6)
        for i in range(4000):
            a = weighted(rng.poisson(pa * na), 1 / na / na.size)
            for j, b in enumerate((weighted(rng.poisson(pb * nb), 1 / nb / nb.size), weighted(kt[:, i], 1 / nt[:, i] / na.size))):
                x = combine(over, [a, b])
                hit[3 * j:3 * j + 3] += (x[1] <= true <= x[2], true < x[1], true > x[2])
        hit /= 40
        say(f"  {name}: separate runs {hit[0]:.1f}% (factor below the interval {hit[1]:.1f}%, above {hit[2]:.1f}%); runs of the tables {hit[3]:.1f}% ({hit[4]:.1f}%, {hit[5]:.1f}%); "
            f"bias of the mean risk {100 * ((kt / nt).mean() / pb.mean() - 1):+.1f}% for the runs of the tables and {100 * ((kd / nd).mean() / pb.mean() - 1):+.1f}% for the runs up to the decision")

    say("Largest hourly risk (each of the four limits of an interval at the level 0.0125, the lower limits of a maximum with this level divided by the number of hours, so that the interval has a confidence of at least 95%)")
    top = lambda Q, cells: max(cells, key=lambda c: Q[c][0] / Q[c][1])
    MIX = {**ALL, **{(4, h): SEP[4, h] for h in range(24)}}
    for name, cells, Q, tag in (("day 3 without noon", day(3, False), ALL, "runs of the table"), ("day 4", day(4), SEP, "separate runs"), ("day 4", day(4), ALL, "runs of the table"),
                                ("both days without noon of day 3", day(3, False) + day(4), MIX, "runs of the table on day 3, separate runs on day 4"), ("day 3 with the last attempt at noon", day(3), ALL, "runs of the table")):
        i, j, m = top(N1, cells), top(Q, cells), len(cells)
        a = (max(low(*N1[c], 0.0125 / m) for c in cells), max(up(*N1[c], 0.0125) for c in cells))
        b = (max(low(*Q[c], 0.0125 / m) for c in cells), max(up(*Q[c], 0.0125) for c in cells))
        say(f"  {name}, {tag}: AC N-1 secure dispatch {sc(exact(*N1[i]))} at {i[1]} h of day {i[0]}; actions {sc(exact(*Q[j]))} at {j[1]} h of day {j[0]} ({Q[j][0]} in {Q[j][1]:,}); factor {N1[i][0] / N1[i][1] / (Q[j][0] / Q[j][1]):.1f} [{a[0] / b[1]:.1f}, {a[1] / b[0]:.1f}]")
    for d in (3, 4):
        cells = day(d, False)
        lo = max(low(*N1[c], 0.025 / len(cells)) for c in cells)
        say(f"  day {d}, {len(cells)} hours: one-sided lower 97.5% limit of the largest risk under AC N-1 secure dispatch {lo:.2e}; all actions are verified below 1e-4 jointly with 97.5%, so the largest risk falls at least {np.floor(10 * lo / EPS) / 10:.1f}-fold with a confidence of at least 95%")
    i, j = top(N1, day(3)), top(N1, day(3) + day(4))
    say(f"  AC N-1 secure dispatch kept at noon of day 3 (the largest risk is then {sc(exact(*N1[NOON]))} at noon): factor {ra(combine(over, [exact(*N1[i]), exact(*N1[NOON])]))} on day 3 and {ra(combine(over, [exact(*N1[j]), exact(*N1[NOON])]))} on both days")
    for tag, Q in (("separate runs", SEP), ("runs of the tables", ALL)):
        say(f"  hours with an action whose estimated risk is not lower than under AC N-1 secure dispatch ({tag}): {sum(Q[c][0] / Q[c][1] >= N1[c][0] / N1[c][1] for c in N1 if c != NOON)}")


# ================================================================== part 4
on = lambda s: np.array(s["pg"]) > 1e-6


def read_schedules(dec):
    """Schedules by (day, hour, name), AC N-1 secure dispatch and the action of the last attempt."""
    S = {(3, h, "n1"): s for h, v, _, s in stored("day_ac_n1", "secure.pkl") if v == "n1"}
    S3, S4 = ({(h, k): s for h, k, _, s in stored(x, "schedules.pkl")} for x in ("day_ac_n1_risk", "day_ac_n1_risk_day4"))
    for h in range(24):
        S[4, h, "n1"] = S4[h, (0.10, 1.00)]
        S[3, h, "action"], S[4, h, "action"] = S3[h, dec[3, h][3]], S4[h, dec[4, h][3]]
    assert all(int(on(s).sum()) == s["units"] for s in S.values())
    return S


def part4(n1, act, dec, sep):
    title("PART 4. The actions only where they are needed, cost, risk, and avoided energy not served")
    rng = np.random.default_rng([SEED, 4])
    N1, ALL, DEC, SEP = counts_of(n1, act, dec, sep)
    cells = [(d, h) for d in (3, 4) for h in range(24)]
    S = read_schedules(dec)

    def cost(use):
        """Energy cost, unit-hours, and start-ups within the two days if the action replaces AC N-1 secure dispatch at the hours of use."""
        seq = {d: [S[d, h, "action" if (d, h) in use else "n1"] for h in range(24)] for d in (3, 4)}
        return np.array([sum(s["cost"] for q in seq.values() for s in q), sum(int(on(s).sum()) for q in seq.values() for s in q),
                         sum(int((~on(a) & on(b)).sum()) for q in seq.values() for a, b in zip(q[:-1], q[1:]))], float)

    base = cost(set())
    for d, e, du, ds, both in ((3, 1.032, 151, 30, 3.534), (4, 0.751, 142, 1, 2.052)):
        x, c = cost({(d, h) for h in range(24)}) - base, sum(S[d, h, "n1"]["cost"] for h in range(24))
        g = 100 * x[0] / c, 100 * (x[0] + NO_LOAD * x[1] + START_UP * x[2]) / c
        assert abs(g[0] - e) < 6e-4 and abs(g[1] - both) < 6e-4 and (x[1], x[2]) == (du, ds)
        say(f"Comparison with docs/RESULTS.md, day {d}, action at all 24 hours{' (last attempt at noon)' if d == 3 else ''}: energy cost of AC N-1 secure dispatch {c:,.0f} $, added {g[0]:.3f}%, unit-hours {x[1]:+.0f}, start-ups {x[2]:+.0f}, with both assumed costs {g[1]:.3f}% (same values)")

    R = {(d,) + k: r for d in (3, 4) for k, r in stored("day_ac_utility_rates", f"day{d}.pkl").items()}
    F = {(c, v): (R[c[0], c[1], v]["fail"][:, 0].astype(float), R[c[0], c[1], v]["n"].astype(float)) for c in cells for v in ("n1", "action")}
    tab = table("ac_model_studies", "day_ac_utility_rates.dat")
    risk = {u: {v: np.array([(U.rates(u) * F[c, v][0] / F[c, v][1]).sum() for c in cells]) for v in ("n1", "action")} for u in U.UTILITY}
    hourly = {(u, v): np.array([weighted(F[c, v][0], U.rates(u) / F[c, v][1]) for c in cells]) for u in U.UTILITY for v in ("n1", "action")}
    bound = {(u, v): np.array([U.bound(F[c, v][0], F[c, v][1], U.rates(u), 0.025 / 144) for c in cells]) for u in U.UTILITY for v in ("n1", "action")}
    for u in U.UTILITY:
        for v in ("n1", "action"):
            assert all(np.allclose(hourly[u, v][:, j], tab[f"{v}_{u}{e}"], rtol=1e-6) for j, e in enumerate(("", "_lo", "_hi")))
    need = {u: {c for c, p in zip(cells, risk[u]["n1"]) if p > LIMIT} for u in U.UTILITY}
    all47 = {c for c in cells if c != NOON}
    model = {c for c in all47 if N1[c][0] / N1[c][1] > EPS}
    plans = (("the hours above the limit, BPA", need["BPA"]), ("the hours above the limit, NYISO", need["NYISO"]), ("all 47 hours with a verified action", all47), ("the hours above 1e-4 at the assumed rates (information)", model))
    hours = lambda q: "; ".join(f"day {d}, " + ", ".join(str(h) for a, h in sorted(q) if a == d) + " h" for d in (3, 4) if any(a == d for a, _ in q))
    say(f"Limit of one event in ten years {LIMIT:.3e} an hour; energy cost of both days under AC N-1 secure dispatch {base[0]:,.0f} $, {base[1]:.0f} unit-hours, {base[2]:.0f} start-ups within the days")

    def part_sum(u, v, use):
        """Contribution of the hours of use to the mean risk over the 48 hours, with its interval."""
        q = [c for c in cells if c in use]
        if not q:
            return 0.0, 0.0, 0.0
        if u == "assumed rates":
            Q = N1 if v == "n1" else SEP
            return weighted([Q[c][0] for c in q], [1 / Q[c][1] / 48 for c in q])
        return weighted(np.concatenate([F[c, v][0] for c in q]), np.concatenate([U.rates(u) / F[c, v][1] for c in q]) / 48)

    out, gone = {}, {}
    for name, use in plans:
        x = cost(use) - base
        e, b = x[0], x[0] + NO_LOAD * x[1] + START_UP * x[2]
        out[name] = (use, e, b)
        say(f"Action at {name}, {len(use)} hours ({hours(use)})")
        say(f"  added energy cost {e:,.0f} $, {100 * e / base[0]:.3f}%; unit-hours {x[1]:+.0f}, start-ups {x[2]:+.0f}; with the no-load costs {100 * (e + NO_LOAD * x[1]) / base[0]:.3f}%, with the start-up costs {100 * (e + START_UP * x[2]) / base[0]:.3f}%, with both {b:,.0f} $, {100 * b / base[0]:.3f}%")
        for u in list(U.UTILITY) + ["assumed rates"]:
            A, B, C = part_sum(u, "n1", use), part_sum(u, "n1", set(cells) - use), part_sum(u, "action", use)
            f = combine(kept, [A, B, C])
            gone[name, u] = 48 * (A[0] - C[0])                       # expected number of failures avoided over the 48 hours
            t = f"  {u}: mean risk over the 48 hours from {A[0] + B[0]:.3e} to {C[0] + B[0]:.3e}, factor {ra(f, 2)}"
            if u == "assumed rates":
                t += f"; hours with an estimate above 1e-4 from {sum(N1[c][0] / N1[c][1] > EPS for c in cells)} to {sum((SEP if c in use else N1)[c][0] / (SEP if c in use else N1)[c][1] > EPS for c in cells)}"
            else:
                after = np.array([risk[u]["action" if c in use else "n1"][i] for i, c in enumerate(cells)])
                sure = sum(bound[u, "action" if c in use else "n1"][i] <= LIMIT for i, c in enumerate(cells))
                i = int(after.argmax())
                t += (f"; hours above the limit by the estimate from {(risk[u]['n1'] > LIMIT).sum()} to {(after > LIMIT).sum()}; hours with an upper bound below the limit (each group at 0.025/144, cascades that start with an outage) from "
                      f"{(bound[u, 'n1'] <= LIMIT).sum()} to {sure}; largest risk from {risk[u]['n1'].max():.2e} to {after[i]:.2e} ({cells[i][1]} h of day {cells[i][0]})")
            say(t + f"; added cost for each expected failure avoided {e / gone[name, u]:,.3g} $ (energy cost) and {b / gone[name, u]:,.3g} $ (with both)")
    for name in ("the hours above the limit, BPA", "the hours above the limit, NYISO"):
        a, b = out[name], out["all 47 hours with a verified action"]
        u = name.split()[-1]
        say(f"Action at {name}: {100 * a[1] / b[1]:.0f}% of the added energy cost and {100 * a[2] / b[2]:.0f}% of the cost with both assumed values of the action at all 47 hours, and {100 * gone[name, u] / gone['all 47 hours with a verified action', u]:.0f}% of its reduction of the mean risk at the rates of {u}")
    for u in U.UTILITY:
        x = {c for c, p, q in zip(cells, risk[u]["n1"], risk[u]["action"]) if q >= p and c != NOON}
        say(f"{u}: hours with a higher estimated risk under the action than under AC N-1 secure dispatch {len(x)} ({hours(x)})")

    say("Effect of choosing the hours from the same estimates, and coverage of the intervals of the factor (20,000 and 2,000 simulated repetitions, estimated risks taken as the truth)")
    for u in U.UTILITY:
        q, name = U.rates(u), f"the hours above the limit, {u}"
        k, n, ka, na = (np.array([F[c, v][j] for c in cells]) for v, j in (("n1", 0), ("n1", 1), ("action", 0), ("action", 1)))
        t, ta = risk[u]["n1"], risk[u]["action"]
        p, pa = (rng.poisson(k, (20000,) + k.shape) / n * q).sum(-1), (rng.poisson(ka, (20000,) + ka.shape) / na * q).sum(-1)
        s = p > LIMIT; s[:, cells.index(NOON)] = False
        est, true = p.sum(1) / np.where(s, pa, p).sum(1), t.sum() / np.where(s, ta, t).sum(1)
        say(f"  {u}: hours chosen {s.sum(1).mean():.1f} on average ({np.percentile(s.sum(1), 2.5):.0f} to {np.percentile(s.sum(1), 97.5):.0f} in 95% of the repetitions); the factor from the estimates lies on average {100 * (est / true - 1).mean():+.1f}% off the true factor of the same choice")
        say(f"    hours outside the choice whose 95% interval reaches above the limit {sum(1 for c, x in zip(cells, hourly[u, 'n1']) if c not in need[u] and x[2] > LIMIT)}; chosen hours whose interval reaches below it "
            + (", ".join(f"{c[1]} h of day {c[0]} ({sc(x, 1e-6)})" for c, x in zip(cells, hourly[u, "n1"]) if c in need[u] and x[1] < LIMIT) or "none"))
        for nm in (name, "all 47 hours with a verified action"):
            m = np.array([c in out[nm][0] for c in cells]); w = q / n / 48
            val, hit = t.sum() / np.where(m, ta, t).sum(), 0
            for _ in range(2000):
                a, b = rng.poisson(k), rng.poisson(ka)
                x = combine(kept, [weighted(a[m].ravel(), w[m].ravel()), weighted(a[~m].ravel(), w[~m].ravel()), weighted(b[m].ravel(), w[m].ravel())])
                hit += x[1] <= val <= x[2]
            say(f"    coverage of the interval of the factor, action at {nm}: {hit / 20:.1f}%")

    say("Expected ENS from the stored losses above 100 MWh (smaller losses are not stored, and the outage and the loss last one hour in the model)")
    near = set(U.groups()[1])
    kind = np.array([0 if len(f) == 0 else 1 if len(f) == 1 else 2 if f in near else 3 for f in family_list(186)])
    share = np.array([0.5, 0.25, 0.25 * 585 / 17205, 0.25 * 16620 / 17205])     # none, one branch, two that share a bus, two others
    runs = {**{(c, "n1"): n1[c] for c in cells}, **{(c, "action"): act[c] if c[0] == 3 else sep[c] for c in cells}}
    W = {"assumed rates": np.ones(4), **{u: np.array([1 - U.rates(u).sum(), U.rates(u)[0], U.rates(u)[1], 0.0]) / share for u in U.UTILITY}}
    E = {}
    for (c, v), r in runs.items():
        x, g = loss(r), kind[r["fam"]]
        for w, y in W.items():
            z = y[g] * x / r["n"]
            E[c, v, w] = np.array([z.sum(), (z * z).sum(), z[x > ELL].sum()])
    part = lambda h: 17 <= h <= 22                                    # evening hours
    D = {(c, v, g): loss(runs[c, v])[(kind[runs[c, v]["fam"]] == g) & (loss(runs[c, v]) > ELL)] for c in cells for v in ("n1", "action") for g in (1, 2)}

    def mean_loss(c, v, g):
        """Mean loss of the stored failures of this group at this hour, or of the same part of both days if the hour has fewer than ten."""
        if D[c, v, g].size >= 10:
            return D[c, v, g].mean()
        x = np.concatenate([D[q, v, g] for q in all47 if part(q[1]) == part(c[1])])
        return (x if x.size else np.concatenate([D[q, v, g] for q in all47])).mean()

    for v in ("n1", "action"):
        for g in (1, 2):
            for q in (True, False):
                x = np.concatenate([D[c, v, g] for c in all47 if part(c[1]) == q])
                say(f"  mean loss of the stored failures, {'AC N-1 secure dispatch' if v == 'n1' else 'actions'}, {'one branch' if g == 1 else 'two branches that share a bus'}, {'17 to 22 h' if q else 'other hours'}: " + (f"{x.mean():.0f} MWh ({x.size} failures)" if x.size else "no failure"))
    for w in W:
        a, b = (sum(E[c, v, w] for c in all47) for v in ("n1", "action"))
        say(f"  {w}, sum over the 47 hours: AC N-1 secure dispatch {a[0]:.3f} MWh ({a[2]:.3f} from failures above 500 MWh), actions {b[0]:.3f} MWh ({b[2]:.3f})")
    say("Avoided ENS over both days and added cost for each MWh avoided (95% intervals for the sampling error of the losses; the costs have none). At the rates of the utilities, patterns of three or more branches are left out; the values in brackets at the end add their failures with the mean loss of failures that start with two branches that share a bus")
    for name, (use, e, b) in out.items():
        for w in W:
            x, y = (sum((E[c, v, w] for c in use), np.zeros(3)) for v in ("n1", "action"))
            m, s, whole = x[0] - y[0], np.sqrt(x[1] + y[1]), sum(E[c, "n1", w][0] for c in cells)
            lo, hi = m - 1.96 * s, m + 1.96 * s
            t = (f"  action at {name}, {w}: avoided {m:.3f} MWh [{lo:.3f}, {hi:.3f}], {100 * m / whole:.0f}% of {whole:.3f} MWh, of which {x[2] - y[2]:.3f} from failures above 500 MWh; "
                 f"added cost for each MWh avoided {e / m:,.0f} $ [{e / hi:,.0f}, {e / lo:,.0f}] (energy cost) and {b / m:,.0f} $ [{b / hi:,.0f}, {b / lo:,.0f}] (with both assumed costs)")
            if w != "assumed rates":
                more = sum(U.rates(w)[2] * (F[c, "n1"][0][2] / F[c, "n1"][1][2] * mean_loss(c, "n1", 2) - F[c, "action"][0][2] / F[c, "action"][1][2] * mean_loss(c, "action", 2)) for c in use)
                again = sum(U.rates(w)[g - 1] * (F[c, "n1"][0][g - 1] / F[c, "n1"][1][g - 1] * mean_loss(c, "n1", g) - F[c, "action"][0][g - 1] / F[c, "action"][1][g - 1] * mean_loss(c, "action", g)) for c in use for g in (1, 2))
                t += f" [{m + more:.3f} MWh, {e / (m + more):,.0f} $, {b / (m + more):,.0f} $]; second estimate of the part above 500 MWh {again:.3f} MWh"
            say(t)
    say("  (second estimate: failure probabilities of the separate runs of utility_outage_rates.py times the mean stored loss of the failures of the same schedule and group)")
    k0, m0 = sum(int(((kind[n1[c]["fam"]] == 0) & (loss(n1[c]) > ELL)).sum()) for c in cells), sum(n1[c]["n"] for c in cells) // 2
    none = {d: stored("day_ac_utility_rates", f"none{d}.pkl") for d in (3, 4)}
    x = exact(k0, m0)
    say(f"Cascades without an initiating outage, which the risks at the rates of the utilities leave out: AC N-1 secure dispatch {k0} failure in about {m0:,} stored runs without an outage, {x[0]:.1e} [{x[1]:.1e}, {x[2]:.1e}]; actions at the 47 hours {sum(int(none[d][h][1][0]) for d, h in all47)} in {sum(int(none[d][h][0]) for d, h in all47):,}")


# ================================================================== part 5 (added after the second calculation)
def holm(p, level=0.05):
    """Number of single statements with the p values p that Holm's method shows together."""
    q = np.sort(p)
    ok = q <= level / (q.size - np.arange(q.size))
    return q.size if ok.all() else int(np.argmin(ok))


def part5(n1, act, dec, sep):
    title("PART 5. Further numbers, added after the second calculation")
    rng = np.random.default_rng([SEED, 5])
    A, S, V = (table("ac_model_studies", x) for x in ("day_ac_routing_level.dat", "day56_ac_routing_small.dat", "day_ac_routing_verify.dat"))
    day, b, n = (np.concatenate([A[c], S[c]]).astype(int) for c in ("day", "below", "direct_failures"))
    old, B, N = np.concatenate([A["below"], S["below_large"]]).astype(int), int(b.sum()), int(n.sum())

    say("1. All hours in one claim. With 95% confidence, no share exceeds the largest of the undivided one-sided 95% limits. Hours at which 10% is shown together with Holm's method")
    for name, x, y in [(f"day {d}", b[day == d], n[day == d]) for d in (3, 4, 5, 6)] + [("days 3 to 6", b, n), ("days 4 to 6", b[day > 3], n[day > 3]), ("days 3 to 6, earlier score", old, n),
                                                                                  ("24 actions of day 3", V["missed"].astype(int), V["direct_failures"].astype(int))]:
        p, u = stats.binom.cdf(x, y, CHI), max(up(int(i), int(j), 0.05) for i, j in zip(x, y))
        say(f"  {name}: largest share at most {100 * u:.3f}%; 10% shown together at {holm(p)} of {p.size} hours; largest p value of an hour {p.max():.4f}")
    say(f"  18 h of day 4, largest share of the 92 hours, interval with allowance for its choice (each end at the level 0.025/92) {pc(exact(5, 79, 0.05 / 92))}")

    say("2. Pooled share of days 3 to 6 with other units")
    i = rng.integers(b.size, size=(200_000, b.size))
    q = np.percentile(b[i].sum(1) / n[i].sum(1), [2.5, 97.5])
    x = np.array([b[day == d].sum() / n[day == d].sum() for d in (3, 4, 5, 6)])
    t = stats.t.ppf(0.975, 3) * x.std(ddof=1) / 2
    e = n * B / N
    say(f"  the 92 hours drawn again as units (200,000 resamples) {pc((B / N, *q))}; t interval of the four daily shares {pc((x.mean(), x.mean() - t, x.mean() + t))}; "
        f"the shares of the hours vary {((b - e) ** 2 / e).sum() / (1 - B / N) / (b.size - 1):.1f} times as much as binomial counts")

    say("3. Direct failures that show 10% at all 24 hours in one claim (undivided limits at 95%, success at all 24 hours together with 90%), and expected direct runs")
    one = 24 * 100 * (1 / 1e-4 - 1)                                   # 24 risks of 1e-4 by direct sampling to a coefficient of variation of 10%
    runs = lambda f: f"{24 * f:,} in all, {24 * f / 1e-4:,.0f} runs at 1e-4 and {24 * f / 5e-5:,.0f} at 5e-5, {24 * f / 1e-4 / one:.2f} times direct sampling of the 24 risks to a coefficient of variation of 10% ({one:,.0f} runs at 1e-4)"
    for name, c in ((f"{100 * B / N:.2f}%", B / N), ("2%", 0.02)):
        a = needed(c, 0.05, 0.9 ** (1 / 24))
        say(f"  true share {name} at every hour: {a[0]} failures an hour, at most {a[1]} of them below the level, probability of success {100 * a[2] ** 24:.1f}%, {runs(a[0])}")
    ab = spread(b, n)[4]
    m = np.arange(29, 6001)
    p = stats.betabinom.cdf(allowed(m, 0.05), m, *ab) ** 24
    j = int(np.argmax(p >= 0.9))
    say(f"  shares that differ like the beta distribution of the 92 hours: {m[j]} failures an hour, at most {allowed(m[j:j + 1], 0.05)[0]} below the level, probability {100 * p[j]:.1f}%, {runs(int(m[j]))}")
    z = stats.betabinom.cdf(allowed(np.array([134]), 0.05 / 24)[0], 134, *ab)
    say(f"  the 134 failures an hour of part 2 (separate limits at the level 0.05/24) succeed at all 24 hours with {100 * z ** 24:.1f}% if the shares differ in this way; smallest number for one claim {int(np.ceil(np.log(0.05) / np.log(0.9)))} an hour")

    say("4. Single actions, two outages only, and processor time")
    p, E = V["risk"], V["direct_runs_expected"]
    f = 46 / p
    say(f"  46 failures (one statement at 95%) at each of the 24 actions take {f.sum():,.0f} direct runs, against {E.sum():,.0f} of direct verification; fewer than its direct verification at {', '.join(f'{int(h)} h' for h in V['h'][f < E])} "
        f"(at 14 h {f[14]:,.0f} against {E[14]:,.0f}); direct verification of one action, mean {E.mean():,.0f}, median {np.median(E):,.0f}")
    say(f"  if the runs for chi and the direct runs both start with two outages only (a quarter of the 48,000,000 runs, 6.1 million for the 24 actions), the estimator needs fewer runs after {(N_CHI / 4 + TRAIN['large']) / (6.1e6 - 203_238):.1f} days")
    for d, r, w0, w1 in ((3, 6.88, 4.58, 3.26), (4, 4.02, 2.33, 1.81)):  # ratios of processor times with one level, and without a level without and with the training runs (docs/RESULTS.md)
        D, h = A["runs_direct"][A["day"] == d].mean(), int((A["day"] == d).sum())
        say(f"  processor time with the training runs, day {d}: they take the time of {(1 / w1 - 1 / w0) * h:.1f} direct estimates, so H is about {(N_CHI / D + (1 / w1 - 1 / w0) * h) / (1 - 1 / r):.0f}")

    say("5. Ratio of all failures to all runs of the accepted tests (1,000,000 simulated tests for each risk), relative bias")
    for p in (1e-5, 2e-5, 3e-5, 4e-5, 5e-5):
        t = np.zeros(4)
        for _ in range(10):
            s, n_, k, m, K = sequential(p, 100_000, rng)
            t += [x[s == 1].sum() for x in (k, n_, K, m)]
        say(f"  risk {p:.0e}: runs up to the decision {100 * (t[0] / t[1] / p - 1):+.1f}%, all runs {100 * (t[2] / t[3] / p - 1):+.1f}%")

    say("6. Risks at the rates of the two utilities")
    cells = [(d, h) for d in (3, 4) for h in range(24)]
    R = {d: stored("day_ac_utility_rates", f"day{d}.pkl") for d in (3, 4)}
    risk = lambda u, c: float((U.rates(u) * R[c[0]][c[1], "n1"]["fail"][:, 0] / R[c[0]][c[1], "n1"]["n"]).sum())
    none = {c: (int((loss(n1[c])[n1[c]["fam"] == 0] > ELL).sum()), n1[c]["n"] // 2) for c in cells}
    for u in U.UTILITY:
        x = np.array([risk(u, c) for c in cells])
        say(f"  {u}: mean risk of AC N-1 secure dispatch {x.mean():.3e}, {x.mean() / LIMIT:.2f} events in ten years if all hours were like these 48, against the limit of {LIMIT:.3e}")
        for c in cells:
            if none[c][0]:
                say(f"    {c[1]} h of day {c[0]}: {risk(u, c):.3e} from cascades that start with an outage, {risk(u, c) + (1 - U.rates(u).sum()) * none[c][0] / none[c][1]:.3e} with the {none[c][0]} failure in about {none[c][1]:,} stored runs without an outage "
                    f"(loss {loss(n1[c])[n1[c]['fam'] == 0].max():.0f} MWh)")
        say(f"    an hour without such a failure in {none[3, 0][1]:,} runs has a one-sided 95% upper limit of {(1 - U.rates(u).sum()) * up(0, none[3, 0][1], 0.05):.2e} for this part alone")

    say("7. Other costs, start-ups, and the AC N-1 criterion")
    S = read_schedules(dec)
    gc = c118.parse_matpower(os.path.join(HERE, "dl", "case118.m"))["gencost"]
    quad = lambda s: float((gc[:, 4] * s["pg"] ** 2 + gc[:, 5] * s["pg"]).sum())
    all47 = [c for c in cells if c != NOON]

    def day_of(use):
        s = {c: S[(*c, "action" if c in use else "n1")] for c in cells}
        run = [np.array([on(s[d, h]) for h in range(24)]) for d in (3, 4)]
        return sum(quad(x) for x in s.values()), sum(int((~x[:-1] & x[1:]).sum()) for x in run), sum(int((~x[:-2] & x[1:-1] & ~x[2:]).sum()) for x in run)

    base = day_of([])
    say(f"  AC N-1 secure dispatch at all hours: {base[0]:,.0f} $ with the quadratic costs of the case file; {base[1]} start-ups within the days, {base[2]} of them of units that then run for one hour only")
    for name, use in (("the 14 hours above the limit, BPA", [c for c in cells if risk("BPA", c) > LIMIT]), ("the 2 hours above the limit, NYISO", [c for c in cells if risk("NYISO", c) > LIMIT]), ("all 47 hours with a verified action", all47)):
        x = day_of(use)
        say(f"  action at {name} ({len(use)}): {x[0] - base[0]:+,.0f} $, {100 * (x[0] / base[0] - 1):+.2f}% with the quadratic costs; {x[1]} start-ups, {x[2]} of them for one hour only")
    for v, c in (("AC N-1 secure dispatch", cells), ("actions", all47)):
        bad = [[y[:2] for y in S[(*x, "n1" if v[0] == "A" else "action")]["failed"]] for x in c]
        say(f"  {v}: the AC N-1 criterion is met in full at the forecast at {sum(not y for y in bad)} of {len(c)} hours and except for the outage of branch 79-80 at {sum(y == [('branch', 124)] for y in bad)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    a = ap.parse_args()
    say(f"Missed share of the failures, and risk and cost of the verified actions, from stored runs; parts {a.part}; numpy {np.__version__}; seed {SEED}")
    p = part1() if 1 in a.part else {"all": exact(70, 10780)}
    if 2 in a.part:
        part2(p)
    if {3, 4, 5} & set(a.part):
        data = read_runs()
        if 3 in a.part:
            part3(*data)
        if 4 in a.part:
            part4(*data)
        if 5 in a.part:
            part5(*data)
    say(); say(f"elapsed {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
