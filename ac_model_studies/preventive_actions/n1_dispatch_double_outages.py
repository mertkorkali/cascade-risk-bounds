#!/usr/bin/env python3
"""AC N-1 secure dispatch that is also secured against the double outages that an AC screening finds harmful (IEEE 118-bus system, AC
cascade model, days 3 and 4).

Run:   python3 -I ac_model_studies/preventive_actions/n1_dispatch_double_outages.py [--procs 24] [--day 3|4|1|2] [--hours 3,7]
       [--stage all|dispatch|verification|tables|tests]
It needs dl/case118.m and the stored stages of verified_actions.py, n1_dispatch.py, and n1_dispatch_with_risk_limit.py in build/, and for
day 4 also those of random_accurate_runs_day4.py and cvar_limit_day4.py. The stage all runs dispatch, verification, and tables for one day.
The two test days are separate runs, and the rules for the outcome are applied when the runs of both
are stored. Every number is
printed. The tables are tables/ac_model_studies/day_ac_n1_double.dat for day 3 and day4_ac_n1_double.dat for day 4. numpy and scipy only.
Stage results are stored in build/day_ac_n1_double/ and build/day_ac_n1_double_day4/. With --day 1 and --day 2 the script runs the design
days, or the hours of them given with --hours, in folders of their own, with at least 100,000 runs an hour, and writes no table. The stage
tests is meant for these days.

Question. Planning and operating practice adds selected double outages to the N-1 criterion, both two outages at the same time, mostly with
a common cause (N-2), and two outages in sequence with a redispatch between them (N-1-1). This script takes the first kind, with all pairs
of branches (variants F and S) and with a selection (variant B). Would AC N-1 secure dispatch that is also secured against the double
outages that a deterministic AC screening finds harmful already bring the cascade risk Pr(ENS > 500 MWh), larger loss of the two collapse
rules, below 1e-4? What does it cost, compared with AC N-1 secure dispatch and with the verified actions of n1_dispatch_with_risk_limit.py?
Either answer is stated as it is.

Set on December 13, 2026, before any schedule, screening, or run of this dispatch on day 3 or day 4. All results of the earlier scripts for
these days had been read. The AC N-1 secure schedule has an estimated risk above 1e-4 at 16 hours of day 3 and at 21 of day 4, and 88.5% and
82.9% of its failures start with two outages. They come from 4 to 120 different pairs an hour on day 3 and from 10 to 272 on day 4. The
energy cost of the verified actions is 1.03% and 0.75% above that of this schedule. These are the schedules that docs/RESULTS.md calls both
requirements, and they meet the AC N-1 criterion like those of this script. Their settings for day 3 come from a search of
verified_actions.py with 38.8 million random runs of this day, and their setting for day 4 was set after the results of day 3 had been read.
The variants of this script use no random run and no result of a test day. The test accepted the verified actions at 23 hours of day 3 (not
at 12 h) and at all 24 hours of day 4. The actions of verified_actions.py, which do not meet the criterion, hold the limit on day 3 at 1.61%
more energy cost than no action, against 5.15% with the criterion. They are no part of this comparison. The dispatch below comes from days 1
and 2 only. Nothing is changed after the first run on day 3, and day 4 is run whatever the result of day 3. No run is repeated with other
seeds. If an error in the code has to be corrected after the first run, the correction is stated with the results before and after it. All
variants are stated side by side, and none is chosen as the answer afterwards. The main figure for the cost is the energy cost over the day
against the AC N-1 secure schedule, and the cost with both assumed values is stated beside it. A review of the script, which led to variant
B, and a second calculation with separate code, both on days 1 and 2, preceded the first run on day 3.

Dispatch, for each hour and each variant alone.
  Start. The AC N-1 secure schedule of n1_dispatch.py (reserve 0.10, limits after the outage of one branch or one unit that start at the
  trip thresholds), with the limits, the losses, and the shares of the units of its round.
  Screening. Each of the 17,205 pairs of branches and each of the 186 branches alone goes out once at every point of the variant, in the
  cascade model with both collapse rules and from the base case of the schedule. An outage at a point is a case. A case is harmful if its
  larger loss is above 500 MWh. The points are
    F  the forecast of load and solar output, as in day-ahead security analysis,
    S  the forecast, the most likely forecast errors that bring the net load to its 99% quantile (high_point of stratified_sampling_day.py),
       and the same errors with the opposite sign, which bring it to its 1% quantile, and
    B  the forecast, for a selected list of outages in place of all, that is, the 186 branches and the 585 pairs of branches that share a
       bus.
  Single branches are included because the criterion covers 177 of them, at the forecast alone, and leaves out the nine whose outage splits
  the network. One of them is out 92.5 times as often as a given pair.
  Limits. After the outage of a harmful case, no branch may exceed its trip threshold at this point, so that none trips. The DC flows after
  the outage are linear in the outputs of the units, for the network without these branches. Where the outage splits the network, every
  island has its own balance. As in the AC model, the units in operation in an island take over its deviation in proportion to their
  headroom (up) or output (down), at a stressed point also the deviation of the net load. These shares are averaged with those of the rounds
  before, as in n1_dispatch.py. Where the AC solution right after the outage shows a branch at x > 1 times its threshold, the limit of this
  branch becomes AIM = 0.99 times its DC loading over x if that is lower than before, and at least LIMIT_MIN = 0.2. A limit that is kept is
  never raised. The limits after the outage of one branch or unit follow the criterion and the rule of n1_dispatch.py.
  Cases that limits cannot correct. (a) A case with a loss above 500 MWh even if no branch ever trips gets no limits. (b) A limit can be
  exceeded at 10,000 $/MWh. If the dispatch still exceeds it by more than 0.01 MW, the limit is left out and the dispatch is solved again.
  The other limits of the case stay. Both rules are applied anew in every round, so no case is given up for good. An excess over a limit
  after the outage of one branch or unit costs ten times as much, so that these limits come first.
  Rounds. Twelve times, limits are set and the dispatch is solved. Each schedule, the start included, goes through the criterion of
  n1_dispatch.py and the screening of all outages of its list, 17,391 for F and S and 771 for B. At some hours one case of the criterion
  fails for every dispatch. After the outage of branch 79-80, branch 77-78 feeds the loads of buses 78 and 79 alone. The hours that meet the
  criterion in full, those that meet it except for this one case, and those with any other failed case are counted apart, as in
  n1_dispatch_with_risk_limit.py. The schedule with the fewest failed cases of the criterion is taken. Among equal ones, the probability of
  the outages that are still harmful decides, summed over the points, and then the cost. The AC N-1 secure schedule itself stays, which the
  tables show as round 0, if no further round is better by these rules, for example where no outage of the list is harmful and no round has
  a lower cost. This did not occur for F and S on days 1 and 2. No random run enters the choice. Cases that are still harmful in the chosen
  schedule are listed with their reason. They stay in the risk, and the share of the failures that start with them is printed.

Tried on days 1 and 2, before the design was set.
  Points of S. A first version of the dispatch ran at six hours of each day with several sets of points. In it, DC flows choose the pairs
  that run in AC. At the five hours of day 2 where this was compared, the screening of all pairs found the same harmful cases in each round.
  The risk came from AC runs of each outage of one branch with 200 random error vectors and of each pair with 6, the same for all schedules.
  Mean risk over the six hours and largest risk (both in 1e-5), and added energy cost against AC N-1 secure dispatch:
    points of the screening                                 day 2 (3, 7, 10, 14, 18, 21 h)   day 1 (4, 9, 12, 16, 19, 22 h)
    none, AC N-1 secure dispatch                            67.8, 280.5                      64.0, 299.3
    forecast (F)                                             1.5,   2.4, +0.92%               2.2,   4.4, +0.86%
    forecast, net load at its 99% and 1% quantiles (S)       1.0,   2.7, +1.19%               1.2,   1.9, +1.14%
    forecast, net load at its 95% and 5% quantiles           not run                          1.1,   1.7, +1.11%
    forecast, loads of all zones 1.28 standard deviations
      up with solar output as much down, and the reverse     0.8,   1.2, +1.27%               1.2,   3.4, +1.27%
    the same with 1.645 standard deviations                  0.9,   1.2, +1.38%               not run
    The sets of three points differ in risk by a few failed runs only. S was taken because its points have a stated probability. The points
    with all zones together lie above the 99.98% quantile of the net load at some hours, and they cost more.
  Rounds. In these trials and with the final script on both days, the fewest failed and harmful cases were first reached in round 7 or
  earlier. The later rounds lower the energy cost of day 2 by 0.06% (F) and 0.04% (S), which is the gain from the choice by cost.
  Prices. An excess priced at 1,000 $/MWh (F at three and S at five hours of day 2) or 300 $/MWh (F), or one excess for all limits of a case
  (F), gave the same costs and harmful cases. The price has no effect there, since all limits can be met except those on branch 77-78 after
  double outages with branch 79-80.
  List of B. In a trial of the review at all hours of day 2 with 60,000 runs an hour, limits for this list had a mean risk of 2.5e-4 and 19
  hours above 1e-4 at the forecast, and of 1.4e-4 and 13 hours at the three points of S, for 0.24% and 0.52% more energy cost than AC N-1
  secure dispatch. These pairs start only 7.5% of the failures with two outages of the AC N-1 secure schedule on days 1 and 2. B takes the
  forecast, like day-ahead security analysis.
  Relaxed limits. A rule that also raises the limits of cases by the AC solution lowered the added cost from 1.36% to 1.33% (S, five hours
  of day 2). It was not taken, since n1_dispatch.py relaxes no limit.
Results on these days (design data, at least 100,000 runs an hour).
  Day 2, all hours. In the AC N-1 secure schedule, 6 to 55 pairs an hour are harmful at the forecast and 8 to 375 at one or more points of S
  (at 17 to 19 h, 757 of the 946 pairs contain branch 34-37 or 47-69, whose outage alone is harmful at the high point, and at the other
  hours the largest number is 68). After the dispatch only the outage of branches 45-46 and 45-49 stays harmful, at 18 h for F and at 17 to
  19 h for S. Its loss comes from a voltage collapse without any trip, and only the uniform rule brings it above 500 MWh. Pr(ENS > 500 MWh)
  has a mean of 4.7e-4 in the AC N-1 secure schedule, with 18 hours above 1e-4, and of 1.2e-5 for F and 0.6e-5 for S. The test accepted both
  variants at all 24 hours. With F the risk falls to 3% of its value, although only 39% of the failures of the AC N-1 secure schedule start
  with an outage that is harmful at the forecast (72% with one that is harmful at a point of S). The limits thus also correct outages that
  the screening does not list. The added energy cost against AC N-1 secure dispatch is 0.95% (F) and 1.38% (S), and the added cost with the
  assumed no-load and start-up costs 2.53% and 3.18%.
  Day 1, at 1, 3, 4, 7, 9, 10, 12 to 14, and 16 to 21 h. The mean risk is 6.2e-4 in the AC N-1 secure schedule, with 11 of these 15 hours
  above 1e-4, 2.1e-5 for F, and 1.1e-5 for S. The test accepted both variants at all of them. The largest estimate is 4.8e-5 (F at 9 h). The
  added energy cost is 1.02% (F) and 1.47% (S). The same two branches stay harmful, at 18 and 19 h for F and at 18 to 20 h for S.
  On both days, the limits left out of the chosen schedules are all on branch 77-78 after double outages with branch 79-80, as in the one
  known case of the criterion.
Tests of the code on these days.
  - The start equals the stored schedule of n1_dispatch.py at all 24 hours of day 2 and the 15 hours of day 1, and the dispatch without
    limits of cases equals that of n1_dispatch.py (0 MW).
  - The DC flows after 9,360 random outages, half of which split the network, agree with a direct DC solution to 3e-11 MW.
  - A second calculation with separate code (class Second of n1_dispatch.py for two outages) gives the same AC loading right after the
    outage in 1,822 cases with limits, in the AC N-1 secure and in the chosen schedules, to 2e-4 of the trip threshold. A branch is above
    its threshold in 810 of 910 cases in the former and in 43 of 912 in the latter, there by at most 16% and without a loss above 500 MWh.
  - Where the AC loading before any trip is above 0.80 of the trip threshold, it exceeds the DC loading by 0.10 of the threshold on average
    (random outages of day 2, standard deviation 0.15, largest 0.74), so limits from DC flows alone would not be enough.
  - The second calculation solved all 936 linear programs of these days again from its own data, with the same outputs (2e-9 MW), and
    compared the DC flows after 603,612 outages with limits (2e-10 MW). Its own dispatch, with its own limits and screening, left as few
    harmful cases at the hours compared.
  - After the changes that followed the review, the complete script ran again at 3 and 18 h of day 2 and gave the same schedules, harmful cases,
    and decisions of the test for F and S.
  - The stage tables ran for days 3 and 4 with stored schedules and runs of the earlier scripts in place of new ones. Nothing of the new
    dispatch was computed for these days.

Risk. New direct AC runs at each hour and for each variant, and the sequential test of n1_dispatch_with_risk_limit.py (verify_chain) with
the limit 1e-4, the same stopping numbers, and one attempt at the level 0.025/24/2, which is the level of a first attempt there. The
schedules are fixed before these runs, so all accepted schedules of one variant and one day have a risk below 1e-4 jointly with a confidence
of at least 98.75%. For one variant on both days it is at least 97.5%, for all three variants on one day 96.25%, and for all of them on both
days 92.5%. Further runs bring every hour to at least 500,000, also after an attempt that was not accepted. The estimate and its exact 95%
interval use all of them. As there, the interval is exact only for a fixed number of runs, and each interval holds for its hour alone and
not for all hours together. The risk of the other schedules comes from their stored runs: without action (1,000,000 an hour), AC N-1 secure
(400,000), and verified actions (at least 500,000).
Rules for the outcome of each variant, set in advance and applied in this order. "enough" if the test accepts at 23 or more of 24 hours on
both days. "not enough" if the estimate lies above 1e-4 at 4 or more hours of either day. "nearly enough" otherwise. The words are names for
these counts. The test accepts a schedule with a risk of 4e-5, 5e-5, 6e-5, or 7e-5 with a probability of 99.9%, 93%, 57%, or 16%
(simulated), so "enough" needs a risk of about 4.5e-5 or less at nearly every hour, and "nearly enough" can arise although the risk is below
1e-4 at all hours. The largest and the mean estimate and the hours with the whole interval above and below 1e-4 are stated beside the word.
The number 23 is the smaller count of the verified actions on the two test days, which are "enough" by the same rules. The cost is stated
beside it.
Cost. Energy cost, unit-hours, and start-ups against the schedule without action, the AC N-1 secure schedule, and the verified actions that
also meet the criterion, and the cost with the assumed no-load and start-up costs of n1_dispatch.py. All hours count, whether accepted or
not.

Limits of the study. The cascade model starts with at most two outages of branches, both at the same time, and all pairs are equally likely.
The screening of F and S thus covers every set of outages with which a run can start, and only the forecast errors separate its points from
the runs. It also uses the cascade model, the loss of 500 MWh, and the collapse rules by which the risk is then judged. "enough" for F or S
therefore means that limits for a complete list of pairs are enough in this model. Outages of three branches and pairs of a branch and a
unit do not occur in it. Practice rarely has a complete list, since a power grid with 10,000 branches has 50 million pairs. It selects pairs
that are expected to be severe or that have a common cause, such as two circuits on one tower or at one bus, and it studies two outages in
sequence with a redispatch between them. The list of B is the nearest stand-in for such a selection that the data of the test system allow,
and other selections can do better or worse. The schedules are also not secure against all pairs in the usual sense, since a pair after
which branches trip gets no limits if the loss stays at or below 500 MWh. The dispatch has no redispatch between the outages or after them,
which raises its cost. It finds one schedule that meets the limits and not the least costly one. The same holds for the AC N-1 secure
schedule and for the verified actions, so a difference in cost between them can lie above or below the price of the further limits (at 3 and
4 h of day 2, F costs 0.03% less than the AC N-1 secure schedule). The choice of the least costly one among equal rounds, which
n1_dispatch.py does not make when its criterion is met, lowers the cost of F and S by 0.02% to 0.06% on days 1 and 2. All energy costs use
one linear cost for each unit, its average cost at full output, and the comparison depends on this choice. At the quadratic costs of the
case file, F and S of day 2 would cost 0.35% and 0.48% less than the AC N-1 secure schedule. The trip thresholds are 2.5 times the largest
base-case flow of day 1 and no equipment ratings, and no margin below them is asked for, which lowers the cost. Every hour is dispatched
alone, without ramp limits or minimum run times. The probabilities of outages are far above real ones. One test system is used, and the AC
model is a prototype that has not been compared with real cascades.
Seeds: 20261503 (day 3), 20261504 (day 4), 20261501 and 20261502 (days 1 and 2), 20261511 and 20261512 (stage tests).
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
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import verified_actions as A
import n1_dispatch as N1
import stratified_sampling_day as gd
import n1_dispatch_with_risk_limit as RL                                       # sets the profile of day 4, here and in every worker
from stratified_sampling_one_hour import family_list

POINTS = dict(F=(0,), S=(0, 1, -1), B=(0,))                          # multiples of the high point of stratified_sampling_day.py
ROUNDS, EXCESS, PRICE, PRICE_N1 = 12, 0.01, 1e4, 1e5                   # largest excess of a limit in force (MW); $/MWh above a limit
FAM = [np.array(f, int) for f in family_list(186)]                    # no outage, 186 outages of one branch, 17,205 of two
SIZE = np.array([f.size for f in FAM])
ENDS = [{int(a), int(b)} for a, b in N1.c118.parse_matpower(os.path.join(HERE, "dl", "case118.m"))["branch"][:, :2]]
LIST = dict(F=range(1, len(FAM)), S=range(1, len(FAM)),                # outages that are screened; B: one branch, or two that share a bus
            B=[i for i, f in enumerate(FAM) if f.size == 1 or f.size == 2 and ENDS[f[0]] & ENDS[f[1]]])
N_LEAST, SEED, NAME = {1: 10 ** 5, 2: 10 ** 5, 3: 5 * 10 ** 5, 4: 5 * 10 ** 5}, {1: 20261501, 2: 20261502, 3: 20261503, 4: 20261504}, {1: "_day1", 2: "_day2", 3: "", 4: "_day4"}
RL.TITLE.update(act="verified actions with AC N-1 security", F="double outages at the forecast (F)", S="double outages at three points (S)",
                B="selected double outages at the forecast (B)")
P = N1.P


# ------------------------------------------------------------------ screening
def points(h, v):
    """Loads and solar output (p.u.) by bus at the points of a variant."""
    W, X = A.W, []
    for z in POINTS[v]:
        U = np.zeros((1, W.g.udim)); U[0, 3:] = z * W.g.high_point(h)
        X.append([x[0] for x in W.inputs(h, U)] if z else W.forecast(h))
    return X


def screen(h, X, v):
    """Larger loss (MWh) of the two collapse rules after every outage of the list of a variant (rows) at every point, and the number of AC runs."""
    W, st, runs = A.W, A.W.state(h, "try"), 0
    loss = np.zeros((len(FAM), len(X)))
    for f in LIST[v]:
        for p, x in enumerate(X):
            u, l, two = W.cascade(st, *x, FAM[f])
            loss[f, p] = max(u, l) if np.isfinite(u + l) else np.inf
            runs += 1 + two
    return loss, runs


def untripped(st, x, out):
    """Loading of every branch after the outage of the branches out before any trip, and the larger loss if no branch ever tripped."""
    ac = A.W.ac
    r = ac.run(st, *x, out, factor=np.inf, keep_state=True)
    load = np.maximum(*(np.abs(s) for s in ac.flows(r["state"], r["ins"], r["on"]))) / ac.rate
    return load, max(r["ens"], ac.run(st, *x, out, factor=np.inf, local=True)["ens"] if r["collapse"] else 0.0)


# ------------------------------------------------------------------ dispatch
def linear(out, load, sol, pg, up, down):
    """DC flows (MW) after the outage of the branches out as M Pg + c, for loads and solar output by bus (MW). Every island that is left has
    its own balance: its units in operation (pg) cover the deviation in the shares up (more output) or down (less output). Without units in
    operation its load is lost. With too little capacity or too much solar output, its load or solar output is reduced in proportion."""
    g, ins = A.W.g, np.ones(A.W.g.nl, bool)
    ins[out] = False
    n, isle = connected_components(csr_matrix((np.ones(ins.sum()), (g.f[ins], g.t[ins])), shape=(g.nb, g.nb)), directed=False)
    keep = np.setdiff1d(np.arange(g.nb), np.unique(isle, return_index=True)[1])
    B, X = g.Bfull - (g.b[out, None] * g.A[out]).T @ g.A[out], np.zeros((g.nb, g.nb))
    X[np.ix_(keep, keep)] = np.linalg.inv(B[np.ix_(keep, keep)])
    T = (ins * g.b)[:, None] * (g.A @ X)                              # flows for 1 MW at every bus
    S, M, c = T[:, g.gbus], np.zeros((g.nl, g.ng)), np.zeros(g.nl)
    for i in range(n):
        u, b = isle[g.gbus] == i, isle == i
        m = u & (pg > 1e-6)
        if not m.any():
            continue
        L, s, G, H = load[b], sol[b], pg[m].sum(), (g.Pmax[m] - pg[m]).sum()
        need = L.sum() - s.sum() - G
        if need > H:
            c += S[:, m] @ g.Pmax[m] - T[:, b] @ (L * (G + H + s.sum()) / L.sum() - s)
        elif need < -G:
            c -= T[:, b] @ (L - s * L.sum() / s.sum())
        else:
            x = (up if need >= 0 else down)[m]
            a = S[:, m] @ (x / x.sum())
            M[:, u] = S[:, u] - a[:, None]
            c += a * (L - s).sum() - T[:, b] @ (L - s)
    return M, c


def solve(h, limit, share, w, case):
    """dispatch of n1_dispatch.py with further limits. case maps (family, point) to [M, c, cap]: the flows M Pg + c after this outage may not
    exceed cap (MW). Every limit can be exceeded at a price. Returns the output by unit and the excess above EXCESS (MW) over the limits of
    n1_dispatch.py, by branch and outage, and over those of case, by family, point, and branch."""
    g, (ptdf, lodf, splits) = A.W.g, A.W.factors
    net, nl, ng = (1.0 + share) * g.Pload[h] - g.Psol[h], g.nl, g.ng
    S, D = ptdf @ g.Cg.T, -ptdf @ net                                 # base-case flow = S Pg + D
    M1, cap1 = S @ w - S, limit * g.rating[:, None]
    rows, rhs, price, known = [S, -S], [g.rating - D, g.rating + D], [], {}
    while True:
        B, n = np.vstack(rows), len(known)
        E = np.zeros((B.shape[0], n)); E[2 * nl:, :] = -np.eye(n)
        res = linprog(np.concatenate([g.cost, price]), A_ub=np.hstack([B, E]), b_ub=np.concatenate(rhs), A_eq=np.concatenate([np.ones(ng), np.zeros(n)])[None, :],
                      b_eq=[net.sum()], bounds=[(0.0, (1 - N1.RESERVE) * p) for p in g.Pmax] + [(0.0, None)] * n, method="highs")
        if res.status != 0:
            return None, {}, {}
        pg, over = res.x[:ng], {v[:-1]: x for v, x in zip(known, res.x[ng:]) if x > EXCESS}
        F = S @ pg + D
        post = F[:, None] + lodf * F[None, :]
        post[:, splits] = 0.0
        np.fill_diagonal(post, 0.0)
        post = np.hstack([post, F[:, None] + M1 * pg])
        new = [(abs(post[l, k]) - cap1[l, k], (int(l), int(k), post[l, k] > 0)) for l, k in np.argwhere(np.abs(post) - cap1 > 1e-5)]
        for (f, p), (M, c, cap) in case.items():
            x = M @ pg + c
            new += [(abs(x[l]) - cap[l], (f, p, int(l), x[l] > 0)) for l in np.flatnonzero(np.abs(x) - cap > 1e-5)]
        new = sorted((v for v in new if v[1] not in known), key=lambda v: -v[0])[:300]
        if not new:
            return pg, {v: x for v, x in over.items() if len(v) == 2}, {v: x for v, x in over.items() if len(v) == 3}
        for _, v in new:
            known[v] = len(known)
            if len(v) == 4:
                M, c, cap = case[v[:2]]
                a, d, top = M[v[2]], c[v[2]], cap[v[2]]
            else:
                l, k, top = v[0], v[1], cap1[v[0], v[1]]
                a, d = (S[l] + lodf[l, k] * S[k], D[l] + lodf[l, k] * D[k]) if k < nl else (S[l] + M1[l, k - nl] * (np.arange(ng) == k - nl), D[l])
            sg = 1.0 if v[-1] else -1.0
            rows.append(sg * a[None, :]); rhs.append([top - sg * d]); price.append(PRICE if len(v) == 4 else PRICE_N1)


def start(h):
    """AC N-1 secure schedule of n1_dispatch.py with the limits, the share of losses, and the shares of the units of its round."""
    calls, old = [], N1.dispatch

    def record(h, r, limit, share, w):
        calls.append((limit.copy(), share, w.copy()))
        return old(h, r, limit, share, w)

    N1.dispatch = record
    try:
        _, _, s0, s = N1.secure_task((h, "n1"))
    finally:
        N1.dispatch = old
    return s0, s, calls[s["round"] - 1]


def chain(a):
    """Schedule of one hour for a variant: in every round the criterion of n1_dispatch.py, the screening, tighter limits, and the dispatch.
    Returns the AC N-1 secure schedule and all rounds. harm holds the loss of every harmful case, its loss without trips, and the branches that
    trip first. left holds the limits that the dispatch could not meet."""
    h, v = a
    W, X, t0 = A.W, points(h, v), time.process_time()
    g, (s0, s, (limit, share, w)) = W.g, start(h)
    pg, up, down, lim, case, over, left, log = s["pg"], None, None, {}, {}, {}, {}, []
    for j in range(ROUNDS + 1):
        W.sched[h, "try"] = dict(pg=pg); W.start.pop((h, "try"), None)
        c, r, bad = N1.criterion(h, "try")
        loss, runs = screen(h, X, v)
        harm = {}
        for f, p in np.argwhere(loss > A.ELL):
            x, alone = untripped(W.state(h, "try"), X[p], FAM[f])
            harm[int(f), int(p)] = (float(loss[f, p]), float(alone), [(int(l), float(x[l])) for l in np.flatnonzero(x > 1.0)])
        log.append(dict(pg=pg, cost=float(pg @ g.cost), units=int((pg > 1e-6).sum()), round=j, runs=runs, harm=harm, weight=float(sum(W.mu[f] for f, _ in harm) / W.mu[-1]),
                        limited=sorted(case), left=left, over=over, share=share,
                        failed=[(*c[i], [(int(l), float(r[i][0][3][l])) for l in np.flatnonzero(r[i][0][3] > 1 + N1.LOAD_TOL)], bad[i].tolist())
                                for i in np.flatnonzero(bad.any(1))]))
        if j == ROUNDS:
            break
        st = W.base_case(h, pg)[1]["state"]
        share, w = float((st.Pg.sum() + st.Ps.sum() - st.Pl.sum()) / st.Pl.sum()), (1 - N1.DAMP) * w + N1.DAMP * N1.shares(pg, g.Pmax)
        for (kind, i), x in zip(c, r):                                # limits after one outage, as in n1_dispatch.py
            if kind != "base":
                l, k = np.flatnonzero(x[0][3] > 1 + N1.LOAD_TOL), i if kind == "branch" else g.nl + i
                limit[l, k] = np.maximum(limit[l, k] * N1.AIM / x[0][3][l], N1.LIMIT_MIN)
        now = np.where(pg > 1e-6, g.Pmax - pg, 0.0), np.where(pg > 1e-6, pg, 0.0)
        up, down = now if up is None else ((1 - N1.DAMP) * y + N1.DAMP * x for x, y in zip(now, (up, down)))
        for k, (_, alone, trips) in harm.items():                     # limits only where trips make the loss harmful
            if alone > A.ELL:
                lim.pop(k, None)
            else:
                lim.setdefault(k, np.ones(g.nl))
        case = {}
        for k, L in lim.items():
            M, b = linear(FAM[k[0]], (1 + share) * X[k[1]][0] * W.mva, X[k[1]][2] * W.mva, pg, up, down)
            for l, x in harm[k][2] if k in harm else ():
                if (*k, l) not in left:
                    L[l] = max(min(L[l], N1.AIM * abs(M[l] @ pg + b[l]) / (g.rating[l] * x)), N1.LIMIT_MIN)
            case[k] = [M, b, L * g.rating]
        left = {}
        while True:                                                  # limits that cannot be met are left out of this round
            pg, over, more = solve(h, limit, share, w, case)
            for k, x in more.items():
                case[k[:2]][2][k[2]] = np.inf
            left.update(more)
            if not more:
                break
        if pg is None:
            break
    return h, v, s0, s, log, time.process_time() - t0


def chosen(log):
    """Round with the fewest failed cases of the AC N-1 criterion, then the smallest probability of the harmful cases, then the least cost."""
    return min(log, key=lambda s: (len(s["failed"]), s["weight"], s["cost"]))


# ------------------------------------------------------------------ direct runs
def verify(h, v, sq, path, least):
    """One attempt of verify_chain of n1_dispatch_with_risk_limit.py. An attempt that is not accepted also gets further runs up to the number least."""
    a, b = sq.spawn(2)
    ver = (yield from RL.verify_chain(h, [v], a, path, least))["ver"]
    more = max(least - ver[0]["runs"]["n"], 0) // A.TASK
    if more:
        R = yield [(h, v, s, A.TASK, 1.0) for s in b.spawn(more)]
        ver[0]["runs"] = N1.merge([{(h, v): r} for r in [ver[0]["runs"]] + R])[h]
    gd.store(path, dict(ver=ver, done=True))
    return dict(h=h, est=[], ver=ver)


def plain(h, v, sq, path, n):
    """n direct runs of one schedule without a test."""
    R = yield [(h, v, s, A.TASK, 1.0) for s in sq.spawn(n // A.TASK)]
    ver = [dict(key=v, runs=N1.merge([{(h, v): r} for r in R])[h])]
    gd.store(path, dict(ver=ver, done=True))
    return dict(h=h, est=[], ver=ver)


def stored(day):
    """Schedules and direct runs of the earlier scripts, by schedule: without action (base), AC N-1 secure (n1), and on days 3 and 4 the verified
    actions with AC N-1 security (act, at an hour without one the last attempt)."""
    f = lambda *n: gd.load(os.path.join(HERE, "build", *n))
    sch, runs = {}, {}
    for h, k, s0, s in f("day_ac_n1_risk_day4", "schedules.pkl") if day == 4 else f("day_ac_n1" + NAME[day], "secure.pkl"):
        if k in ("n1", RL.N1_SETTING):
            sch[h, 0], sch[h, "n1"] = s0, s
    if day > 2:
        old = {(h, k): s for h, k, _, s in f("day_ac_n1_risk" + NAME[day], "schedules.pkl")}
        ver = {h: f("day_ac_n1_risk" + NAME[day], f"hour{h}.pkl")["ver"][-1] for h in range(24)}
        sch.update({(h, "act"): old[h, x["key"]] for h, x in ver.items()})
        runs["act"] = {h: x["runs"] for h, x in ver.items()}
        runs["base"] = {h: r for (h, _), r in (f("day_ac", "base.pkl") if day == 3 else f("day_ac_routing_day4", "direct.pkl")).items()}
        n = [b for b in range(N1.BATCHES["n1"]) if os.path.exists(os.path.join(HERE, "build", "day_ac_n1", f"risk_n1_{b}.pkl"))]
        runs["n1"] = N1.merge([f("day_ac_n1", f"risk_n1_{b}.pkl") for b in n]) if day == 3 else f("day_ac_cvar_day4", "n1.pkl")
    return sch, runs


# ------------------------------------------------------------------ tables
def count(harm, v):
    """Harmful pairs at each point, harmful outages of one branch at each point, and different pairs."""
    n = lambda p, k: sum(1 for f, q in harm if q == p and SIZE[f] == k)
    return [n(p, 2) for p in range(len(POINTS[v]))], [n(p, 1) for p in range(len(POINTS[v]))], len({f for f, _ in harm if SIZE[f] == 2})


def label(out):
    """Branches by their buses and by their number from 0."""
    br = N1.c118.parse_matpower(os.path.join(HERE, "dl", "case118.m"))["branch"]
    return " and ".join(f"{br[l, 0]:.0f}-{br[l, 1]:.0f} ({l})" for l in out)


def reason(k, s):
    """Why a case is still harmful in the schedule s."""
    _, alone, _ = s["harm"][k]
    out = {l: x for (f, p, l), x in s["left"].items() if (f, p) == k}
    return (f"{alone:.0f} MWh without any trip" if alone > A.ELL else "limits that cannot be met: " + ", ".join(f"{label([l])} by {x:.1f} MW" for l, x in out.items()) if out
            else "not corrected within the rounds")


def risk_lines(name, R, H, mark):
    """Risk of one schedule over the hours H from its runs R, and shares of the failures that start with the outages of mark (sets by hour)."""
    P(f"{name} ({min(R[h]['n'] for h in H)} to {max(R[h]['n'] for h in H)} runs an hour)")
    for title, x in (("larger loss", "max"), ("uniform rule", "u"), ("local rule", "l")):
        k = [A.count(R[h], A.ELL, x) for h in H]
        e, ci = np.array([i / R[h]["n"] for i, h in zip(k, H)]), np.array([A.interval(i, R[h]["n"]) for i, h in zip(k, H)])
        a = int(e.argmax())
        P(f"  {title}: estimate above {A.EPS:g} at {(e > A.EPS).sum()} of {len(H)} hours {[h for h, y in zip(H, e) if y > A.EPS]}, whole 95% interval above it at "
          f"{(ci[:, 0] > A.EPS).sum()}, below it at {(ci[:, 1] < A.EPS).sum()}; largest {e[a]:.2e} [{ci[a, 0]:.2e}, {ci[a, 1]:.2e}] at {H[a]} h, "
          f"smallest {e.min():.2e} at {H[int(e.argmin())]} h; mean {e.mean():.2e} (standard error {np.sqrt(sum(i / R[h]['n'] ** 2 for i, h in zip(k, H))) / len(H):.1e})")
    fam = {h: R[h]["fam"][np.maximum(R[h]["u"], R[h]["l"]) > A.ELL] for h in H}
    n, m = sum(f.size for f in fam.values()), np.concatenate([SIZE[fam[h]] for h in H])
    P("  failures by initiating outages: " + ", ".join(f"{j}: {N1.pct(int((m == j).sum()), n)}" for j in (2, 1, 0))
      + "".join(f"; from {t} {N1.pct(sum(int(np.isin(fam[h], list(q[h])).sum()) for h in H), n)}" for t, q in mark.items()))


def tables(day, H, sch, D, ver, runs):
    """D holds the rounds, ver the verifications, and runs the direct runs of the other schedules."""
    S = {v: {h: sch[h, k] for h in H} for v, k in (("base", 0), ("n1", "n1"), ("act", "act"), *((v, v) for v in POINTS)) if (H[0], k) in sch}
    R = dict(runs, **{v: {h: ver[h, v]["runs"] for h in H} for v in POINTS})
    pairs, old = lambda s: len({f for f, _ in s["limited"] if SIZE[f] == 2}), dict(n1="N-1", act="verified actions", base="no action")
    P("=" * 100); P(f"Screening and dispatch, day {day}. Points of F: forecast; of S: forecast, net load at its 99% quantile, net load at its 1% quantile; "
                  f"of B: forecast, for outages of one branch and the {len(LIST['B']) - 186} pairs of branches that share a bus")
    table = {v: [] for v in POINTS}
    for v in POINTS:
        before, after = {h: count(D[h, v][0]["harm"], v) for h in H}, {h: count(S[v][h]["harm"], v) for h in H}
        P("-" * 100)
        P(f"{RL.TITLE[v]}: hour; round chosen (0 is the AC N-1 secure schedule); harmful pairs by point in the AC N-1 secure schedule and here (different pairs), then harmful "
          f"outages of one branch by point; pairs with limits, limits left out; failed cases of the criterion (one case is branch 77-78 after the outage of branch 79-80); decision of "
          f"the test; Pr(ENS > {A.ELL:.0f} MWh) for the larger loss with its 95% interval (uniform rule, local rule) from all runs; energy cost; units in operation")
        kinds = {h: RL.kinds_of(S[v][h]) for h in H}
        for h in H:
            s, (one, other), x, a, b = S[v][h], kinds[h], ver[h, v], before[h], after[h]
            P(f"  {h:2d} h  {s['round']}; {a[0]} ({a[2]}) to {b[0]} ({b[2]}), {a[1]} to {b[1]}; {pairs(s)}, {len(s['left'])}; one case {len(one)}, others "
              f"{[y[:2] for y in other]}; {x['state']} after {x['n']} runs with {x['k']} failures, {A.show(x['runs'])} from {x['runs']['n']} runs; "
              + ", ".join(f"{100 * (s['cost'] / S[r][h]['cost'] - 1):+.2f}% against {t}" for r, t in old.items() if r in S) + f"; units {s['units']}")
            r, c = x["runs"], lambda y: 100 * (s["cost"] / S[y][h]["cost"] - 1)
            table[v].append([int(x["state"] == "accepted"), r["n"], A.count(r, A.ELL) / r["n"], *A.interval(A.count(r, A.ELL), r["n"]), A.count(r, A.ELL, "u") / r["n"],
                             A.count(r, A.ELL, "l") / r["n"], a[2], b[2], pairs(s), len(one), len(other), c("n1"), c("base"), s["units"]])
        no = [h for h in H if ver[h, v]["state"] != "accepted"]
        P(f"  accepted by the test at {len(H) - len(no)} of {len(H)} hours{f', not at {no}' if no else ''}; runs up to the decisions "
          f"{sum(ver[h, v]['n'] for h in H)}, all runs {sum(R[v][h]['n'] for h in H)}, {sum(R[v][h]['sec'] for h in H) / 3600:.1f} core-hours")
        P(f"  AC N-1 criterion: met in full at {sum(not any(x) for x in kinds.values())} hours, except for the one case at "
          f"{sum(bool(a) and not b for a, b in kinds.values())}, other failed cases at {sum(bool(b) for _, b in kinds.values())} {[(h, *y[:2]) for h in H for y in kinds[h][1]]}")
        by, tot = lambda x: np.sum([x[h][0] for h in H], 0).tolist(), lambda x, i: int(np.sum([x[h][i] for h in H]))
        span = lambda x: f"{min(x[h][2] for h in H)} to {max(x[h][2] for h in H)} (sum {tot(x, 2)})"
        P(f"  harmful pairs over all hours, by point: {by(before)} in the AC N-1 secure schedule, {by(after)} here; different pairs an hour {span(before)} and {span(after)}; "
          f"harmful outages of one branch {tot(before, 1)} and {tot(after, 1)}")
        lim, rounds = [pairs(S[v][h]) for h in H], [S[v][h]["round"] for h in H]
        P(f"  pairs with limits: {min(lim)} to {max(lim)} an hour, sum {sum(lim)}; AC runs for the screening {sum(q['runs'] for h in H for q in D[h, v])}, "
          f"{sum(len(D[h, v]) for h in H)} schedules screened; rounds chosen {min(rounds)} to {max(rounds)}; largest excess over a limit after one outage, apart from the one "
          f"case, {max([x for h in H for k, x in S[v][h]['over'].items() if k != (RL.ONE[2], RL.ONE[1])], default=0.0):.2f} MW")
        P(f"  cases that are still harmful: {sum(len(S[v][h]['harm']) for h in H)}")
        for h in H:
            for (f, p), x in S[v][h]["harm"].items():
                P(f"    {h:2d} h, point {POINTS[v][p]}, outage of {label(FAM[f])}: {x[0]:.0f} MWh; {reason((f, p), S[v][h])}")
        out = {}
        for h in H:
            for f, _, l in S[v][h]["left"]:
                out.setdefault((l, f), set()).add(h)
        P("  limits left out, by branch, outage, and hours: "
          + ("; ".join(f"{label([l])} after {label(FAM[f])} at {sorted(q)}" for (l, f), q in sorted(out.items())) or "none"))
    P("=" * 100); P(f"Risk Pr(ENS > {A.ELL:.0f} MWh)")
    sets = lambda f: {h: {k[0] for k in f(h)} for h in H}
    mark = {v: {"outages still harmful in the screening": sets(lambda h: S[v][h]["harm"]), "pairs with limits": sets(lambda h: S[v][h]["limited"])} for v in POINTS}
    mark["n1"] = {"outages harmful at the forecast": sets(lambda h: D[h, "F"][0]["harm"]), "outages harmful at a point of S": sets(lambda h: D[h, "S"][0]["harm"])}
    for v in ("base", "n1", "act", *POINTS):
        if v in R:
            risk_lines(RL.TITLE[v], R[v], H, mark.get(v, {}))
            if v == "act":
                act = {h: gd.load(os.path.join(HERE, "build", "day_ac_n1_risk" + NAME[day], f"hour{h}.pkl"))["ver"] for h in H}
                no = [h for h in H if act[h][-1]["state"] != "accepted"]
                P(f"  accepted by the test of n1_dispatch_with_risk_limit.py at {len(H) - len(no)} of {len(H)} hours{f', not at {no}' if no else ''}; "
                  f"{min(len(x) for x in act.values())} to {max(len(x) for x in act.values())} attempts at one hour, runs up to the decisions {sum(y['n'] for x in act.values() for y in x)}")
    P("=" * 100); P("Cost over the day")
    RL.cost_lines(S, list(H))
    gc = N1.c118.parse_matpower(os.path.join(HERE, "dl", "case118.m"))["gencost"]
    q = {v: sum(float((gc[:, 4] * x["pg"] ** 2 + gc[:, 5] * x["pg"]).sum()) for x in S[v].values()) for v in S}
    P("the same schedules at the quadratic costs of the case file, against AC N-1 secure: " + ", ".join(f"{RL.TITLE[v]} {100 * (q[v] / q['n1'] - 1):+.2f}%" for v in S if v != "n1"))
    if "act" in S:
        total = {v: (sum(x["cost"] for x in S[v].values()), sum(x["units"] for x in S[v].values()), N1.starts([S[v][h]["pg"] for h in H])) for v in S}
        P(f"against {RL.TITLE['act']}")
        for v in POINTS:
            (c, u, st), (e, u0, st0) = total[v], total["act"]
            P(f"  {RL.TITLE[v]}: energy cost {100 * (c / e - 1):+.3f}%; unit-hours added {u - u0}; start-ups added {st - st0}; with the assumed no-load and start-up costs "
              f"{100 * ((c + N1.NO_LOAD * (u - u0) + N1.START_UP * (st - st0)) / e - 1):+.3f}%")
    if day > 2:
        col = ("verified", "runs", "risk", "risk_lo", "risk_hi", "risk_uniform", "risk_local", "harmful_before", "harmful_after", "pairs_limited", "one_case_failed",
               "other_cases_failed", "cost_over_n1_pct", "added_cost_pct", "units")
        rows = [[h] + [A.count(R[x][h], A.ELL) / R[x][h]["n"] for x in ("n1", "act")] + sum((table[v][i] for v in POINTS), []) for i, h in enumerate(H)]
        gd.write_table(folders.table("ac_model_studies", ("day" if day == 3 else "day4") + "_ac_n1_double.dat"),
                       ["h", "n1_risk", "action_risk"] + [f"{x}_{v}" for v in POINTS for x in col], rows)


def outcome(path):
    """The rules for the outcome, from the stored runs of both test days, and the energy cost against the stored schedules."""
    P("=" * 100); P("Outcome by the rules set in advance")
    old = {d: stored(d)[0] for d in (3, 4)}
    for v in POINTS:
        x = {d: [gd.load(path("runs", h, v, d)) for h in range(24) if os.path.exists(path("runs", h, v, d))] for d in old}
        if min(sum("done" in y for y in x[d]) for d in old) < 24:
            P(f"  {RL.TITLE[v]}: the runs of both days are not complete")
            continue
        x = {d: [y["ver"][0] for y in x[d]] for d in old}
        ok = [sum(y["state"] == "accepted" for y in x[d]) for d in old]
        up = [sum(A.count(y["runs"], A.ELL) > A.EPS * y["runs"]["n"] for y in x[d]) for d in old]
        cost = {d: sum(chosen(gd.load(path("rounds", h, v, d))[4])["cost"] for h in range(24)) for d in old}
        P(f"  {RL.TITLE[v]}: {'enough' if min(ok) >= 23 else 'not enough' if max(up) >= 4 else 'nearly enough'}; accepted by the test at {ok[0]} hours of day 3 and "
          f"{ok[1]} of day 4, estimate above {A.EPS:g} at {up[0]} and {up[1]}; energy cost "
          + ", ".join(" and ".join(f"{100 * (cost[d] / sum(old[d][h, k]['cost'] for h in range(24)) - 1):+.3f}%" for d in old) + f" against {RL.TITLE[k]}" for k in ("n1", "act")))
        for d in old:
            e = [(A.count(y["runs"], A.ELL) / y["runs"]["n"], *A.interval(A.count(y["runs"], A.ELL), y["runs"]["n"])) for y in x[d]]
            P(f"    day {d}: largest estimate {max(a for a, _, _ in e):.2e}, mean {np.mean([a for a, _, _ in e]):.2e}, whole 95% interval above {A.EPS:g} at {sum(a > A.EPS for _, a, _ in e)} hours and "
              f"below it at {sum(a < A.EPS for _, _, a in e)}")


# ------------------------------------------------------------------ tests (design days)
def flow_task(a):
    """Random outages of one hour: DC flows of linear against a direct DC solution with the functions of dc_cascade_model.py, and against the AC loading
    before any trip where no load is lost. Returns the cases by number of islands and loss of load, with the largest difference (MW), and the AC differences."""
    h, key, n, ss = a
    W, rng, first, second = A.W, np.random.default_rng(ss), [], []
    g, s, X = W.g, W.sched[h, key], points(h, "S")
    pg = s["pg"]
    comm = pg > 1e-6
    for t in range(n):
        while True:                                                  # a quarter with one branch, and half of all cases split the network
            o = np.sort(rng.choice(g.nl, 1 if t % 4 == 0 else 2, replace=False))
            ins, labels, isles, keep, Binv = g.topology(np.isin(np.arange(g.nl), o))
            if (isles > 1) == bool(t // 4 % 2):
                break
        p = int(rng.integers(len(X)))
        load, sol = (1 + s["share"]) * X[p][0] * W.mva, X[p][2] * W.mva
        M, c = linear(o, load, sol, pg, np.where(comm, g.Pmax - pg, 0.0), np.where(comm, pg, 0.0))
        x, y, z = pg[None].copy(), load[None].copy(), sol[None].copy()
        lost = g.balance(labels, isles, x, y, z, comm)[0]
        first.append((isles, lost > 1e-6, float(np.abs(g.flows(ins, keep, Binv, x @ g.Cg - y + z)[0] - M @ pg - c).max())))
        ac, alone = untripped(W.state(h, key), X[p], o)
        if alone < 1e-6:
            second.append(np.stack([ac, np.abs(M @ pg + c) / g.rating]))
    return h, key, first, second


def same_task(h):
    """Output by unit of solve without any further limit against dispatch of n1_dispatch.py, with the limits of the round that n1_dispatch.py chose (MW)."""
    _, s, (limit, share, w) = start(h)
    return h, float(np.abs(solve(h, limit, share, w, {})[0] - N1.dispatch(h, N1.RESERVE, limit, share, w)[0]).max()), s["pg"]


def tests(day, pool, H, sch, seed):
    P("=" * 100); P(f"Tests of the code, day {day}")
    x = pool.map(same_task, H, chunksize=1)
    P(f"  AC N-1 secure schedule against the stored one of n1_dispatch.py: largest difference in the output of a unit "
      f"{max(np.abs(pg - sch[h, 'n1']['pg']).max() for h, _, pg in x):.1e} MW; dispatch without further limits against that of n1_dispatch.py: "
      f"{max(d for _, d, _ in x):.1e} MW ({len(H)} hours)")
    keys = [k for k in ("n1", *POINTS) if (H[0], k) in sch]
    T = [(h, k) for h in H for k in keys]
    y = pool.map(flow_task, [(h, k, 80, s) for (h, k), s in zip(T, np.random.SeedSequence(seed).spawn(len(T)))], chunksize=1)
    z = [a for r in y for a in r[2]]
    kinds = {k: [a[2] for a in z if a[:2] == k] for k in sorted({a[:2] for a in z})}
    P(f"  DC flows after {len(z)} random outages (schedules {keys}, points of S) against a direct DC solution, largest difference in MW by islands and loss of load: "
      + "; ".join(f"{n} {'with' if b else 'without'} loss ({len(a)} cases) {max(a):.1e}" for (n, b), a in kinds.items()))
    w = np.concatenate([a for r in y for a in r[3]], 1)
    d, hi = w[0] - w[1], w[0] > 0.8
    P(f"  AC loading before any trip minus DC loading ({sum(len(r[3]) for r in y)} outages without loss of load): all branches mean {d.mean():+.4f}, standard deviation "
      f"{d.std():.4f}; branches above 80% of the trip threshold ({hi.sum()}): mean {d[hi].mean():+.4f}, standard deviation {d[hi].std():.4f}, "
      f"{d[hi].min():+.3f} to {d[hi].max():+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--day", type=int, default=3, choices=(1, 2, 3, 4))
    ap.add_argument("--stage", default="all", choices=("all", "dispatch", "verification", "tables", "tests"))
    ap.add_argument("--hours", default="", help="hours of a design day, separated by commas")
    args = ap.parse_args()
    day, stage, t0, ctx = args.day, args.stage, time.time(), get_context("spawn")
    H = [int(h) for h in args.hours.split(",")] if args.hours and day < 3 else list(range(24))
    build = os.path.join(HERE, "build", "day_ac_n1_double" + NAME[day])
    os.makedirs(build, exist_ok=True)
    path = lambda kind, h, v, d=day: os.path.join(HERE, "build", "day_ac_n1_double" + NAME[d], f"{kind}_{v}_{h}.pkl")
    sch, runs = stored(day)
    P("=" * 100)
    P(f"AC N-1 secure dispatch with limits after double outages, day {day}{' (DESIGN DATA, no result)' if day < 3 else ''}; stage {stage}; "
      f"limit Pr(ENS > {A.ELL:.0f} MWh) <= {A.EPS:g}")
    todo = [(h, v) for v in ("S", "F", "B") for h in sorted(H, key=lambda h: -sch[h, "n1"]["cost"]) if not os.path.exists(path("rounds", h, v))]
    if stage in ("all", "dispatch") and todo:
        with ctx.Pool(args.procs, A._init, (day, {k: s for k, s in sch.items() if k[1] == 0})) as pool:
            for x in pool.imap_unordered(chain, todo, chunksize=1):
                gd.store(path("rounds", *x[:2]), x)
                P(f"  {x[0]:2d} h {x[1]} stored, {time.time() - t0:.0f} s")
        P(f"schedules stored, {time.time() - t0:.0f} s")
    D, first, cpu = {}, {}, {}
    for h, v in ((h, v) for v in POINTS for h in H if os.path.exists(path("rounds", h, v))):
        _, _, _, s, log, sec = gd.load(path("rounds", h, v))
        D[h, v], sch[h, v] = log, chosen(log)
        assert np.abs(s["pg"] - sch[h, "n1"]["pg"]).max() < 1e-6, f"{h} h: the start differs from the stored AC N-1 secure schedule"
        if stage in ("all", "dispatch"):
            best, q = sch[h, v], lambda f: " ".join(f(x) for x in log)
            P(f"  {h:2d} h {v}: round {best['round']} chosen; difference from the stored AC N-1 secure schedule {np.abs(s['pg'] - sch[h, 'n1']['pg']).max():.1e} MW; "
              f"by round, harmful cases {q(lambda x: str(len(x['harm'])))}; failed cases {q(lambda x: str(len(x['failed'])))}; cost against N-1 in % "
              f"{q(lambda x: format(100 * (x['cost'] / s['cost'] - 1), '+.2f'))}; {sec:.0f} s")
            first[h, v] = next(x for x in log if (len(x["failed"]), x["weight"]) == (len(best["failed"]), best["weight"]))
            cpu[v] = cpu.get(v, 0.0) + sec
    for v in cpu:
        hours = [h for h in H if (h, v) in D]
        c0, c, c1 = (sum(x["cost"] for x in y) for y in ([sch[h, "n1"] for h in hours], [sch[h, v] for h in hours], [first[h, v] for h in hours]))
        rounds = [first[h, v]["round"] for h in hours]
        P(f"{RL.TITLE[v]}, {len(hours)} hours: energy cost {100 * (c / c0 - 1):+.3f}% against AC N-1 secure dispatch; the first rounds with as few failed and harmful cases "
          f"as the chosen ones are {min(rounds)} to {max(rounds)} and cost {100 * (c1 / c - 1):.3f}% more; "
          f"{sum(x['runs'] for h in hours for x in D[h, v])} AC runs for the screening, {cpu[v] / 3600:.2f} core-hours")
    if stage in ("all", "verification"):
        seeds = np.random.SeedSequence(SEED[day]).spawn(4)
        keys = [*POINTS] + ["n1"] * (day < 3)                         # on design days also the AC N-1 secure schedule
        tasks = {(h, v): s for v, q in zip(("F", "S", "n1", "B"), seeds) if v in keys for h, s in enumerate(q.spawn(24)) if h in H}
        done = lambda k: os.path.exists(path("runs", *k)) and "done" in gd.load(path("runs", *k))
        with ctx.Pool(args.procs, A._init, (day, sch)) as pool:
            A.drive(pool, {k: (plain if k[1] == "n1" else verify)(*k, s, path("runs", *k), N_LEAST[day]) for k, s in tasks.items() if not done(k)})
        P(f"verification stored, {time.time() - t0:.0f} s")
    if stage in ("all", "tables"):
        if day < 3:
            runs["n1"] = {h: gd.load(path("runs", h, "n1"))["ver"][0]["runs"] for h in H}
        tables(day, H, sch, D, {k: gd.load(path("runs", *k))["ver"][0] for k in D}, runs)
        if day > 2:
            outcome(path)
    if stage == "tests":
        with ctx.Pool(args.procs, A._init, (day, sch)) as pool:
            tests(day, pool, H, sch, SEED[day] + 10)
    P(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
