#!/usr/bin/env python3
"""AC cascade model with further outages of branches next to a lost one, set by one number so that the first step agrees with the outage records of one utility:
later steps, risk of the preventive actions, and what a further attempt costs (IEEE 118-bus system, days 3 and 4)

Run:   python3 -I ac_model_studies/preventive_actions/further_outages_as_in_records.py --out build/further_outages_as_in_records [--procs 18]
       [--stage all|propagation|risk|attempts|tables]
It needs dl/case118.m and the stored schedules and runs in build/ that propagation_of_outages.py, utility_outage_rates.py, and n1_dispatch_double_outages.py read. numpy and scipy only.
The stage all runs propagation, risk, and attempts in this order. Each of them prints its tables and its outcome as soon as its runs are stored. Only the stage attempts needs the runs of another
one, those of the stage risk. The stage tables prints everything again from the stored files and says what is missing. Every part of a run (one hour, schedule, and number of branches out, or
one hour and schedule) is stored when it is ready, and an interrupted run goes on from there with the same random numbers. --days 1,2 runs the design days with other seeds. The stages fit
and tests belong to these days only.

Question. propagation_of_outages.py compared the AC cascade model with the outage records of Bonneville (BPA) [1]. Under AC N-1 secure dispatch, each outage is followed on average by 0.032
outages in generation 1, against 0.170 in the records, and each of those by 0.89 outages in generation 2, against 0.369. In the model, branches trip by overload or open by the local collapse
rule, and nothing else puts a further branch out of service. Utilities also record further outages that have other causes, for example errors of the protection, weather, or the same fault.
This program adds such outages with one number p. It was chosen on days 1 and 2 so that generation 1 equals the recorded value.
  A. Do the later generations, which were not used for this choice, then agree with the records on days 3 and 4?
  B. With the outage rates and the generation 1 of the same utility, at how many hours does the risk of losses above 500 MWh exceed one event in ten years under AC N-1 secure dispatch, and
     do the preventive actions still meet this limit?
  C. If an action does not meet it, does a tighter dispatch that is verified again meet it, and at what cost?
Each answer is stated as it is.

Mechanism. Hidden-failure models [5] let branches at the buses of a lost branch go out as well, with a small probability and at their first exposure. This is done here for all causes other than
overload together. Every input has, besides its forecast errors and its outage at the start, one uniform number x for each of the 186 branches, independent of everything else. After each
generation, every branch in service whose from-bus is energized and that shares a bus with a branch lost in the generation just before goes out if x < p. Since x stays the same, only the
first exposure of a branch counts. Branches lost in a generation are those out at the start (generation 0), those that trip by overload, those that the local collapse rule opens, and the
further outages themselves. Overload trips and further outages at the same comparison with the trip thresholds form one generation. A branch above its threshold trips by overload and does not
count as a further outage. Everything else is cascade_models/ac_cascade_model.py as it is: the trip thresholds, both collapse rules, at most 20 comparisons with the thresholds, and no
return to service. The added outages are called further outages of branches next to a lost one. Nothing in this study shows which cause they have.

Records. Lines of one utility, BPA: 614 lines over 14 years from 1999 [1, 2, 3], and 608 lines over 19 years for the rates [4]. propagation_of_outages.py describes [1] to [3] in full.
  [1] I. Dobson, B. A. Carreras, D. E. Newman, and J. M. Reynolds-Barredo, "Obtaining statistics of cascading line outages spreading in an electric transmission network from standard utility
      data," IEEE Transactions on Power Systems, vol. 31, no. 6, 2016 (arXiv 1507.04277). Table II: each outage is followed on average by 0.170, 0.369, 0.547, 0.625, and 0.671 outages in
      generations 1 to 5. The average over all generations is 0.28. Section V and Table I: among the 2,426 pairs of successive generations, the next outage is at the same line in 23%, at a
      line that shares a bus in 17%, and farther away in 60%.
  [2] I. Dobson, N. K. Carrington, K. Zhou, Z. Wang, B. A. Carreras, and J. M. Reynolds-Barredo, "Exploring cascading outages and weather via processing historic data," Hawaii International
      Conference on System Sciences, 2018 (arXiv 1709.09079). 2.7% and 0.7% of the cascades have more than 5 and 10 outages.
  [3] K. Zhou, I. Dobson, Z. Wang, A. Roitershtein, and A. P. Ghosh, "A Markovian influence graph formed from utility line outage data to mitigate large cascades," IEEE Transactions on Power
      Systems, 2020 (arXiv 1902.00686). Without repeated outages of a line, 13% of the cascades have a generation 1, and 31% of these have a generation 2.
  [4] I. Dobson, D. A. Maldonado, and M. Anitescu, "The statistical spread of transmission outages on a fast protection time scale based on utility data," IEEE Transactions on Power Systems,
      vol. 41, no. 1, pp. 296-306, Jan. 2026 (arXiv 2407.15059). Rates of outages with one, two, and three or more lines at the start for BPA and New York (NYISO), scaled to 186 branches
      in utility_outage_rates.py: 0.0202, 0.0011, and 0.0004 an hour for BPA, and 0.0098, 0.0006, and 0.0001 for New York.
  [5] J. Chen, J. S. Thorp, and I. Dobson, "Cascading dynamics and mitigation assessment in power system disturbances via a hidden failure model," International Journal of Electrical Power and
      Energy Systems, vol. 27, no. 4, pp. 318-326, 2005.

Schedules, at each of the 48 hours. Least-cost dispatch (base); AC N-1 secure dispatch (n1); the verified actions of n1_dispatch_with_risk_limit.py (act), at noon of day 3, where none was
verified, the last attempt; and the limits after all harmful double outages at three levels of the net load of n1_dispatch_double_outages.py (S). All of them were made without further
outages. base is followed in the stage propagation only.

Stages.
  fit (days 1 and 2). p such that generation 1 under AC N-1 secure dispatch equals the record, 1347/7911 = 0.1703. Both days and all hours have the same weight, one, two, and three branches go
    out at the start in 93%, 5%, and 2% of the cascades, and all sets of a kind have the same probability (uniform collapse rule, 320,400 inputs). The expected number of further outages in
    generation 1 takes the place of the counted number, which lowers the sampling error. p is rounded to four decimals. The two other ways of counting of propagation_of_outages.py get a p of
    their own by the same rule: lines alone (transformers are left out everywhere, as in the records) and frequencies by length (a set of branches goes out in proportion to its length).
  propagation (days 3 and 4). Quantities, intervals, and numbers of inputs (3,720, 1,755, and 1,200 for each hour and schedule with one, two, and three branches out) are those of
    propagation_of_outages.py, for the four schedules, both collapse rules, all three ways of counting with their p, and p = 0 for comparison.
  risk (days 3 and 4). As in utility_outage_rates.py, at each hour and for n1, act, and S with the same random numbers: 200,000 inputs with one branch out, 40,000 with two that share a bus,
    40,000 with three connected ones, and 100,000 with any two of the 17,205 pairs, with p of the first way of counting. The loss is the larger one of the two collapse rules (stricter rule). Each
    rule alone is counted too. The risk at the rates of BPA and of New York is the sum of rate times share of failures over the first three groups. The risk at the probabilities of the earlier
    studies is 0.25 times the share for one branch plus 0.25 times the share for any two. An hour is verified if the sum of rate times exact upper limit (Clopper-Pearson) of the groups lies
    below the limit: 1/87,600 an hour (one event in ten years) with each limit at the level 0.025/(48 x 3), or 1e-4 with the level 0.025/(48 x 2). For cascades that start with an outage, all
    verified hours of one schedule hold jointly with a confidence of at least 97.5%, at the rates of BPA and of New York together, since the limits of the failure probabilities do not depend on
    the rates. Statements on several schedules, on the probabilities of the earlier studies in addition, or on outcomes B and C together have a lower confidence.
  attempts (days 3 and 4). What the method of n1_dispatch_with_risk_limit.py does if an action is not verified: a tighter dispatch and new runs. At every hour at which act is not verified at
    the rates of BPA with the level 0.0125/(48 x 3), up to two further attempts follow, with the dispatch of that program for a reserve r and limits after branch outages at m times the trip
    thresholds, (r, m) = (0.10, 0.60) and then (0.15, 0.50). Each has new runs (200,000, 40,000, and 40,000) and the level 0.00625/(48 x 3). A setting without a dispatch
    counts as not verified. The levels of all attempts at all hours add up to 0.025. The cost is that of the last attempt with a dispatch at each hour against n1, as energy cost and with the
    assumed no-load and start-up costs of n1_dispatch.py.

What was known before. Days 3 and 4 had been used in many studies, always without further outages. Known for these days, with p = 0: propagation 0.032, 0.89, 0.55, and 0.45 in generations 1 to
4 and 0.080 on average (n1); at the rates of BPA, risk above one event in ten years at 14 hours for n1 and at none for act, with act verified at all 48 hours (New York: 2 and none); at the
probabilities of the earlier studies, risk above 1e-4 at 37 hours for n1, at none for act, and at one for S; energy cost of act 0.89% and of S 1.22% above n1 over both days. No cascade with
further outages had been run on days 3 and 4 when the rules below were set.

Design results (days 1 and 2 only, no result of this study).
  p, from 320,400 inputs and 504,198 cascades. The standard errors cover the random inputs only.
                                 p       standard error   generation 1 with p = 0
    all branches               0.0230       0.00005               0.032
    lines alone                0.0247       0.00005               0.027
    frequencies by length      0.0207       0.00008               0.039
  Generations with these p, from 320,400 other inputs, uniform rule. With the local rule, every value differs by less than 5%. gen. 0 and gen. 1 goes on: share of the cascades with a
  generation 1, and share of these with a generation 2. more than 5 and 10: share of the cascades with more branches out.
                               generation 1   generation 2   generation 3   generation 4   average   gen. 0 goes on   gen. 1 goes on   more than 5   more than 10
    records [1, 2, 3]              0.170          0.369          0.547          0.625        0.28         0.13             0.31           0.027          0.007
    all branches                   0.171          0.317          0.638          0.543        0.227        0.164            0.220          0.016          0.0037
      the same with p = 0          0.032          0.867          0.599          0.392        0.080        0.029            0.525          0.008          0.0014
    lines alone                    0.171          0.271          0.565          0.627        0.212        0.165            0.199          0.013          0.0026
    frequencies by length          0.171          0.446          0.649          0.719        0.263        0.162            0.276          0.022          0.0071
  Further outages make up 81% of generation 1 and 20% of generation 2 (all branches). Generation 2 is an average over two kinds of cascades: 0.17 for each outage of generation 1 if this one
  holds further outages only (82% of the cascades with a generation 1), and 0.95 if it holds none (15%).
  Second reader. An own loop, written from the paragraph Mechanism, gave the same generations as this program in 3,600 cascades with p > 0 (872 with a collapse, 2,176 with further outages). With
  158,400 other random inputs for each way of counting, it gave p = 0.0229, 0.0245, and 0.0206 (standard errors 0.0001) instead of 0.0230, 0.0247, and 0.0207. These differences are 1.2, 2.0, and
  0.8 standard errors, less than 1% of p, and the constants were kept. With them, generations 1 to 4 were 0.171, 0.321, 0.633, and 0.547 (all branches), 0.170, 0.279, 0.554, and 0.621 (lines
  alone), and 0.169, 0.459, 0.617, and 0.695 (frequencies by length).
  By rule A below, the later generations would agree with the records on these days. Whether this would hold without a condition is open, since generation 2 of both other ways of counting lies
  close to a limit of the rule. For lines alone it was 0.271 (standard error 0.003) in the run of the table and 0.279 (0.005) in that of the second reader, with the lower limit at 0.277. For
  frequencies by length it was 0.446 (0.006) and 0.459 (0.006), with the upper limit at 0.461. The same was expected for days 3 and 4.
  Risk, few runs. In a first design run (p = 0.022), the risk at the rates of BPA was above one event in ten years, by estimate, at 16 and 17 of the 24 hours of days 1 and 2 for n1, at 4 and 1 for S,
  and at 3 and 3 for a stand-in for the actions, which do not exist for these days: the dispatch of n1_dispatch_with_risk_limit.py with a reserve of 10% and limits after branch outages at 75%
  of the trip thresholds. A second design run with this stand-in (p = 0.0230, 9,000 runs at each of the 48 hours) gave a mean of 5.2e-6 an hour and 3 hours above the limit. 45% of this risk
  began with one branch out, 24% with two, and 31% with three, and 74% of it came with at least one further outage in generation 1. In 38% of it, exactly two branches that share a bus were out after
  the first step, most often 77-80 and 81-80, 23-25 and 25-27, or 45-46 and 45-49.
  Attempts. Settings (reserve, limits after branch outages over the trip thresholds) at 15 hours with a high risk of the stand-in or a high load, with the same 9,000 random inputs an hour:
                                       0.10, 0.75 (stand-in)   0.10, 0.60   0.20, 0.60   0.10, 0.50   0.15, 0.50   0.20, 0.50
    mean risk, 1e-6 an hour                    9.8                6.2          5.4          3.4          3.3          3.6
    hours with a risk above 5.5e-6             14                  8            7            5            4            4
    energy cost above n1                      0.96%              2.97%        3.03%        6.29%        6.40%        6.96%
  (0.10, 0.60) and (0.15, 0.50) were taken. With the latter, the four hours left are 18 to 20 h of day 1 and 18 h of day 2. There, branches 45-46 and 45-49 out together lead to a voltage
  collapse without any trip, so tighter limits on flows do not help. Such hours, if they occur on days 3 and 4, will hardly be verified by any attempt. If the failure probabilities estimated in
  these design runs were true, the runs of stage risk would verify the stand-in at about 38 of the 48 hours, and about 45 would be verified after three attempts, close to the limit of rule C below.
  Outcomes B and C are therefore open.

Outcome rules, set on December 14, 2026, before any cascade with further outages on days 3 and 4.
  A. AC N-1 secure dispatch, all branches. Generation k (k = 2, 3, 4) agrees if the estimate lies within 25% of the record (0.369, 0.547, 0.625) under both collapse rules. The later
     generations agree with the records if all three agree, they agree in part if at least generation 2 agrees, and otherwise they do not agree. This holds without a condition only if both
     other ways of counting, each with its own p, give the same word for generation 2. The average and the shares of the cascades are printed beside the records and decide nothing. The
     limit of 25% is a convention, close to the sampling error of the records in generation 4.
  B. Rates of BPA, stricter rule. The actions hold if they are verified at 44 or more of the 48 hours, hold in part at 24 to 43, and do not hold below 24. The same words are used for S. For
     n1 only the numbers are stated.
  C. Number of hours at which an action is verified after at most three attempts, jointly with a confidence of at least 97.5%, and the mean energy cost above n1. The method holds for the variant
     if 44 or more of the 48 hours are verified.

Limits.
  (a) Place. Every further outage of the variant lies next to a lost branch. In the records, this is so in 17% of the pairs of successive generations, and in 60% the next outage is farther away
      [1]. The variant can agree with the records in the number of outages but not in their place. In the stored runs of days 3 and 4 without further outages, two branches at the same bus led
      to losses above 500 MWh 2.3 (n1) and 4.4 (act) times as often as any two branches. The risk of the variant is therefore probably higher than with the same number of further outages
      spread over the network.
  (b) Time. Generation 1 of the records starts more than a minute after the first outages. Protection errors mostly act within the same minute, and the records then count them as outages at the
      start, which the rates [4] for two and three branches hold already. The model has no clock, so the variant may count a part of them twice.
  (c) p is one number for all branches, hours, and states. The records are averages over 14 years, all hours, and all seasons of a network with 614 lines. They hold repeated outages of a line,
      which the model does not have.
  (d) A further outage lasts for the rest of the hour. This is an assumption, and recorded lines often return sooner.
  (e) The variant agrees by construction with one number of one utility, and at best with three more that were not used. It is no calibrated model of a real grid.
  (f) The later generations rest on few branches of the test system, as limit (g) of propagation_of_outages.py explains, and their values belong to this system and the assumed frequencies.
  (g) Nearly all losses above 500 MWh come from the uniform collapse rule. With the local rule alone (milder rule), they are far rarer. Both are printed.
  (h) The actions had been chosen without further outages and for the probabilities of the earlier studies. Stage B therefore asks whether they still suffice and is no test of the method.
  (i) An hour can have a risk below the limit and still not be verified. With the numbers of runs of stage risk and the mix of failures of the design days, an hour with a risk of 5.5e-6 is
      practically always verified, one with 7e-6 in about two of three cases, and one with 9e-6 hardly ever.
  (j) The intervals and confidence levels cover the random inputs and not p, the rates, the thresholds, the choice of the days, or the model. Failures without an outage at the start are not
      included.

Seeds: 20261901 (propagation), 20261902 (risk), 20261903 (attempts), each with the day, the hour, and the group; design days 29261911 to 29261915, other design runs 29261920 and above.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, argparse, hashlib
FILE = os.path.abspath(__file__)


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(FILE))))   # root of the repository
import folders                                                         # puts the folders with code on sys.path
import propagation_of_outages as PO                                    # quantities, records, and intervals
import numpy as np
from multiprocessing import get_context
from scipy import stats
A, UR, ND, RL, N1, acqss, c118, HERE = PO.A, PO.UR, PO.ND, PO.ND.RL, PO.ND.N1, PO.acqss, PO.c118, PO.HERE

# p of the three ways of counting, from the stage fit on days 1 and 2 (uniform rule, AC N-1 secure dispatch, generation 1 as in the records)
P_FIT = dict(start=0.0230, lines=0.0247, length=0.0207)
WAYS = (("start", "all branches"), ("lines", "lines alone"), ("length", "frequencies by length"))
PS = (0.0, *sorted(set(P_FIT.values())))                              # values of p that the stage propagation follows, in rising order
KEYS = (0, "n1", "act", "S")
TITLE = {0: "least-cost dispatch", "n1": "AC N-1 secure dispatch", "act": "verified actions", "S": "limits after all double outages (S)"}
SHORT = {0: "base", "n1": "n1", "act": "act", "S": "S"}
RULE = PO.RULE                                                         # uniform and local collapse rule
MAX_GEN, NGEN = acqss.MAX_GEN, PO.NGEN                                  # comparisons with the trip thresholds, and columns for generations
N_PROP, N_FIT = (3720, 1755, 1200), (3720, 1755, 1200)                 # inputs an hour and schedule by number of branches out
N_RISK, TASK = (200000, 40000, 40000, 100000), 1000                    # runs an hour and schedule: one branch, two at a bus, three connected ones, any two
SEED = {"propagation": 20261901, "risk": 20261902, "attempts": 20261903}              # days 3 and 4
SEED_DESIGN = {"fit": 29261911, "propagation": 29261912, "risk": 29261913, "attempts": 29261914, "tests": 29261915}
LIMIT, HIGH, DELTA = UR.LIMIT, 1e-4, 0.025                             # one event in ten years, the limit of the earlier studies, joint error probability
MODEL = np.array([0.25, 0.25])                                         # probabilities of the earlier studies: one random branch, any two
SETTINGS = ((0.10, 0.60), (0.15, 0.50))                                # reserve and limits after branch outages of the second and the third attempt
SPEND = (0.5, 0.25, 0.25)                                              # parts of the error probability for the three attempts
NEAR_RECORD, HOLD, PART, HOURS = 0.25, 44, 24, 48                      # limits of the words of the outcome rules, and the hours that they belong to
PLACE = (17, 21, 60, 79)                                               # records [1]: percent of the successive generations next to the former one and farther away, with and without repeats
ROWS = ("lost", "opened", "further", "transformers", "further transformers")      # counts by generation that are stored
WORK, NEAR, TRAFO, SETS, ENDS = {}, None, None, None, []               # models of a worker, branches at a common bus, transformers, sets of branches, buses of the branches
store, load = PO.gd.store, PO.gd.load


def say(t=""):
    print(t, flush=True)


# ------------------------------------------------------------------ one cascade
def neighbors(ac):
    """For every branch (rows) the branches that share a bus with it, without the branch itself."""
    N = (ac.f[:, None] == ac.f) | (ac.f[:, None] == ac.t) | (ac.t[:, None] == ac.f) | (ac.t[:, None] == ac.t)
    np.fill_diagonal(N, False)
    return N


def settle(ac, st, ins, local, n, shed):
    """Rules 3 to 5 of ac_cascade_model.py for the branches ins in service, until the local rule opens no further branch. Changes st and ins. Returns the
    loading of every branch in multiples of its trip threshold, whether it is in service and energized, and the branches that the local rule opened."""
    opened = []
    while True:
        top, new = ac.topology(ins), [] if local else None
        live = ac.settle(top, st, n, shed, new)
        if new:
            ins[new] = False
            opened += new
            continue
        on = live[top[1]]
        a, b = ac.flows(st, ins, on)
        return np.maximum(np.abs(a), np.abs(b)) / ac.rate, ins & on[ac.f], opened


def begin(ac, start, Pl, Ql, Ps, out, local):
    """State after the outage of the branches out, before any further branch goes out."""
    st = start.copy()
    st.Pl, st.Ql, st.Ps = Pl.copy(), Ql.copy(), Ps.copy()
    ins, n, shed = ac.status.copy(), dict.fromkeys(acqss.COUNTS, 0), np.zeros(len(acqss.RULES))
    ins[out] = False
    return st, ins, n, shed, settle(ac, st, ins, local, n, shed)


def follow(ac, first, out, x, p, local):
    """The cascade after the state first of begin. A branch with x < p goes out at the first comparison after a branch at one of its buses was lost.
    Returns the counts of ROWS by generation, the energy not served (MWh), the number of branches out at the end, the number of comparisons at which a
    branch tripped or went out, whether a collapse rule acted, and the smallest x of an exposed branch that stayed in service. For every p up to this
    number, the cascade is the same."""
    st, ins, n, shed, (load_, on, opened) = first
    st, ins, n, shed = st.copy(), ins.copy(), dict(n), shed.copy()
    weak, fresh, Z, k, ngen, stay = x < p, np.zeros(ac.nl, bool), [], 0, 0, np.inf
    fresh[out] = True
    while True:
        trip = load_ > 1.0 if k < MAX_GEN else np.zeros(ac.nl, bool)
        exposed = on & ~trip & NEAR[fresh].any(0) if k < MAX_GEN else trip
        more = exposed & weak
        if exposed.any():
            stay = min(stay, np.where(exposed & ~weak, x, np.inf).min())
        Z.append((len(opened) + int(trip.sum()) + int(more.sum()), len(opened), int(more.sum()), int(TRAFO[opened].sum() + TRAFO[trip].sum() + TRAFO[more].sum()),
                  int(TRAFO[more].sum())))
        lost = trip | more
        fresh = lost.copy()
        fresh[opened] = True
        k += 1
        if k > MAX_GEN or not fresh.any():
            break
        if lost.any():
            ins &= ~lost
            ngen += 1
            load_, on, opened = settle(ac, st, ins, local, n, shed)
        else:                                                          # only the local rule opened branches, and the solution already holds them
            opened = []
    return np.array(Z).T, shed.sum() * ac.base, int((ac.status & ~ins).sum()), ngen, n["collapse"] > 0, stay


def both(ac, start, Pl, Ql, Ps, out, x, p):
    """The cascade with the uniform rule and, if a collapse rule acted, also with the local one (otherwise the same)."""
    r = follow(ac, begin(ac, start, Pl, Ql, Ps, out, False), out, x, p, False)
    return r, follow(ac, begin(ac, start, Pl, Ql, Ps, out, True), out, x, p, True) if r[4] else r


def _init(schedules):
    """Models of all days in a worker. schedules holds the dispatch by (day, hour, key)."""
    global NEAR, TRAFO, SETS
    for day in sorted({k[0] for k in schedules}):
        WORK[day] = A.Worker(day, {k[1:]: s for k, s in schedules.items() if k[0] == day})
    ac = next(iter(WORK.values())).ac
    NEAR, TRAFO, SETS = neighbors(ac), PO.branches()[2], sets()


def sets():
    """Sets of branches: one, two that share a bus, three connected ones, and any two."""
    return [*UR.groups(), [(i, j) for i in range(186) for j in range(i + 1, 186)]]


def called(q):
    """Name of a set of branches by the numbers of their buses, for example 45-46 + 45-49."""
    if not ENDS:
        ENDS.extend((int(b[0]), int(b[1])) for b in c118.parse_matpower(os.path.join(HERE, "dl", "case118.m"))["branch"])
    return " + ".join(f"{ENDS[i][0]}-{ENDS[i][1]}" for i in q)


def families(g, n, rng):
    """As in propagation_of_outages.py: all sets in a random order, then again in a new order, up to n inputs."""
    s = len(SETS[g])
    return np.concatenate([rng.permutation(s) for _ in range(-(-n // s))])[:n]


# ------------------------------------------------------------------ stage fit (days 1 and 2)
P_MAX = 0.06                                                           # largest p that the fit follows


def fit_task(a):
    """All inputs of one hour and number of branches out, AC N-1 secure dispatch, uniform rule. For every input: generation 1 by overload, the number of
    exposed branches, both for all branches and for lines, and the cascade at every p between 0 and P_MAX, which changes only where p passes the number
    x of an exposed branch."""
    day, h, g, n, seed = a
    W = A.W = WORK[day]
    ac, start, rng = W.ac, W.state(h, "n1"), np.random.default_rng(np.random.SeedSequence([seed, day, h, g]))
    fam = families(g, n, rng)
    Pl, Ql, Ps = W.inputs(h, rng.standard_normal((n, W.g.udim)))
    x, t0 = rng.random((n, ac.nl)), time.process_time()
    ok, first_, seg = np.zeros(n, bool), np.zeros((n, 4)), []
    with np.errstate(all="ignore"):
        for i in range(n):
            b = begin(ac, start, Pl[i], Ql[i], Ps[i], np.zeros(0, int), False)
            ok[i] = b[4][0].max() <= 1.0 and b[3].sum() == 0
            out = np.array(SETS[g][fam[i]])
            first = begin(ac, start, Pl[i], Ql[i], Ps[i], out, False)
            trip = first[4][0] > 1.0
            near = first[4][1] & ~trip & NEAR[out].any(0)
            first_[i] = trip.sum(), near.sum(), (trip & ~TRAFO).sum(), (near & ~TRAFO).sum()
            p = 0.0
            while p <= P_MAX:
                Z, *_, stay = follow(ac, first, out, x[i], p, False)
                line = Z[0] - Z[3]
                k = np.flatnonzero(line)
                seg.append((i, p, Z[0, 0], line[0], line[k[0]] if k.size else 0))      # generation 1 of all branches, of lines, and first generation with a line
                p = np.nextafter(stay, 1.0)
    return dict(day=day, h=h, g=g, n=n, fam=fam, ok=ok, first=first_, seg=np.array(seg, np.float64), sec=time.process_time() - t0)


def at(r, p, column):
    """A column of the stored cascades of fit_task at the value p, by input."""
    s = r["seg"]
    s = s[s[:, 1] <= p]
    y = np.zeros(r["n"])
    y[s[:, 0].astype(int)] = s[:, column]                              # the last row of an input counts
    return y


def fit_moments(R, p, way, G, trafo):
    """Means and covariance matrix, pooled over the hours and the numbers of branches out, of the branches out at the start, of generation 1 by its expectation over
    the numbers x of the branches next to the outage (for lines, with the first later generation that holds a line), and of generation 1 as counted."""
    E, C, w = 0.0, 0.0, np.array(PO.SHARE["BPA"])
    cells = len({(r["day"], r["h"]) for r in R})
    for r in R:
        g, fam, a = r["g"], r["fam"], r["first"]
        if way == "lines":
            mean, count = a[:, 2] + p * a[:, 3] + np.where(at(r, p, 3) > 0, 0.0, at(r, p, 4)), at(r, p, 4)
        else:
            mean, count = a[:, 0] + p * a[:, 1], at(r, p, 2)
        Y = np.column_stack([np.full(r["n"], g + 1.0), mean, count]) * r["ok"][:, None]
        if way == "lines":
            use = np.array([not trafo[list(q)].any() for q in G[g]])[fam]
            Y, fam = Y[use], fam[use]
        if way == "length":
            Y = Y * PO.by_length(G, *PO.branches()[:2], trafo, PO.branches()[3])[g][fam][:, None]
        m, v = PO.moments(Y, fam)
        E, C = E + w[g] / cells * m, C + (w[g] / cells) ** 2 * v
    return E, C


def quotient(E, C, a, b):
    """Ratio of two means and its standard error."""
    q = E[a] / E[b]
    return q, np.sqrt(max(C[a, a] - 2 * q * C[a, b] + q * q * C[b, b], 0.0)) / E[b]


def fit(procs, hours, n, folder, S):
    """Stage fit: p of the three ways of counting."""
    path = lambda d, h, g: os.path.join(folder, f"fit_day{d}_h{h:02d}_{g + 1}.pkl")
    todo = [(d, h, g, n[g], SEED_DESIGN["fit"]) for d in (1, 2) for h in hours for g in (2, 1, 0) if not os.path.exists(path(d, h, g))]
    if todo:
        with get_context("spawn").Pool(min(procs, len(todo)), _init, (S,)) as pool:
            for r in pool.imap_unordered(fit_task, todo, chunksize=1):
                store(path(r["day"], r["h"], r["g"]), r)
    R, G, trafo = [load(path(d, h, g)) for d in (1, 2) for h in hours for g in range(3)], UR.groups(), PO.branches()[2]
    say("=" * 150)
    say(f"FIT of p on days 1 and 2 (design), AC N-1 secure dispatch, uniform collapse rule, {sum(r['n'] for r in R)} inputs, {sum(len(r['seg']) for r in R)} cascades, "
        f"{sum(r['sec'] for r in R) / 3600:.2f} core-hours; inputs without a branch above its threshold before the outage {100 * np.mean([r['ok'].mean() for r in R]):.2f}%")
    for way, title in WAYS:
        f = lambda p: quotient(*fit_moments(R, p, way, G, trafo), 1, 0)
        lo, hi = 0.0, P_MAX
        for _ in range(40):                                            # the mean rises with p
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid)[0] < PO.REC["Z1"] else (lo, mid)
        slope = (f(hi + 0.002)[0] - f(hi - 0.002)[0]) / 0.004
        e0, (e1, s1) = f(0.0), f(hi)
        d = quotient(*fit_moments(R, hi, way, G, trafo), 2, 0)
        other = [hi + (v - e1) / slope for v in (0.170,)]
        say(f"  {title}: p = {hi:.5f}, standard error {s1 / slope:.5f} ({100 * s1 / slope / hi:.2f}%), rounded {round(hi, 4):.4f} (constant of the program {P_FIT[way]:.4f}); generation 1 with p = 0 "
            f"{e0[0]:.4f}, with this p {e1:.4f} (standard error {s1:.4f}), as counted in the same runs {d[0]:.4f} ({d[1]:.4f}); record {PO.REC['Z1']:.4f}; for 0.1700 p would be {other[0]:.5f}")
    return R


# ------------------------------------------------------------------ stage propagation
def propagation_task(a):
    """All inputs of one hour, schedule, and number of branches out, followed with every p of PS and with both collapse rules. The random numbers do not depend
    on the schedule, and their order is that of propagation_of_outages.py, with the numbers x after them."""
    day, h, key, g, n, seed = a
    W = A.W = WORK[day]
    ac, start, rng = W.ac, W.state(h, key), np.random.default_rng(np.random.SeedSequence([seed, day, h, g]))
    fam = families(g, n, rng)
    Pl, Ql, Ps = W.inputs(h, rng.standard_normal((n, W.g.udim)))
    x, t0 = rng.random((n, ac.nl)), time.process_time()
    ok, ens0, runs, made = np.zeros(n, bool), np.zeros(n), {(j, r): [] for j in range(len(PS)) for r in (0, 1)}, 0
    with np.errstate(all="ignore"):                                    # diverging iterations may overflow
        for i in range(n):
            b = begin(ac, start, Pl[i], Ql[i], Ps[i], np.zeros(0, int), False)
            ok[i] = b[4][0].max() <= 1.0 and b[3].sum() == 0           # no branch above its threshold and no load lost before the outage
            out = np.array(SETS[g][fam[i]])
            first, last = [begin(ac, start, Pl[i], Ql[i], Ps[i], out, False), None], [None, None]
            ens0[i] = first[0][3].sum() * ac.base
            for j, p in enumerate(PS):
                for r in (0, 1):
                    if r and not last[0][4]:                           # no collapse: both rules give the same cascade
                        continue
                    if first[r] is None:
                        first[r] = begin(ac, start, Pl[i], Ql[i], Ps[i], out, True)
                    if last[r] is None or p > last[r][5]:              # otherwise the cascade is that of the smaller p
                        last[r] = follow(ac, first[r], out, x[i], p, bool(r))
                        made += 1
                    Z, ens, lost, _, col, _ = last[r]
                    if Z[0].any() or col or r:
                        z = np.zeros((len(ROWS), NGEN), np.uint8)
                        z[:, :Z.shape[1]] = Z
                        runs[j, r].append((i, z, ens, lost, col))
    pack = lambda R: dict(i=np.array([y[0] for y in R], np.int32), z=np.array([y[1] for y in R], np.uint8).reshape(len(R), len(ROWS), NGEN),
                          ens=np.array([y[2] for y in R], float), lost=np.array([y[3] for y in R], np.int16), col=np.array([y[4] for y in R], bool))
    return dict(day=day, h=h, key=key, g=g, n=n, fam=fam.astype(np.int16), ok=ok, ens0=ens0, runs={k: pack(v) for k, v in runs.items()}, made=made,
                sec=time.process_time() - t0)


COL = dict(PO.COL, F1=len(PO.NAMES), F2=len(PO.NAMES) + 1)              # further outages in generations 1 and 2, after the quantities of P


def ratio(E, C, a, b="one"):
    """E[a]/E[b] with its 95% interval on a logarithmic scale, as in propagation_of_outages.py."""
    most = 1.0 if ">" in a or a == "ENS" else np.inf
    a, b = COL[a], COL[b]
    if E[b] <= 0:
        return np.nan, np.nan, np.nan
    R = E[a] / E[b]
    if R <= 0:
        return 0.0, 0.0, np.nan
    e = np.sqrt(max(C[a, a] - 2 * R * C[a, b] + R * R * C[b, b], 0.0)) / E[b] / R
    return R, R * np.exp(-1.96 * e), min(R * np.exp(1.96 * e), most)


class Propagation:
    """Stored inputs of the stage propagation, and the means of the quantities with their covariance matrices."""

    def __init__(self, path, cells):
        self.cells, self.sets, trafo, self.mean = cells, UR.groups(), PO.branches()[2], {}
        self.mixed = [np.array([trafo[list(q)].any() for q in s]) for s in self.sets]               # sets with a transformer
        self.weight = PO.by_length(self.sets, *PO.branches()[:2], trafo, PO.branches()[3])
        self.rec = {(*c, key, g): load(path(*c, key, g)) for c in cells for key in KEYS for g in range(3) if os.path.exists(path(*c, key, g))}
        self.keys = [key for key in KEYS if all((*c, key, g) in self.rec for c in cells for g in range(3))]

    def counts(self, r, j, rule):
        """Counts of ROWS by input and generation and the energy not served, for p number j and a collapse rule."""
        z, ens = np.zeros((r["n"], len(ROWS), NGEN)), r["ens0"].copy()
        for q in range(rule + 1):                                      # the local rule replaces the cascades in which a rule acted
            y = r["runs"][j, q]
            z[y["i"]], ens[y["i"]] = y["z"], y["ens"]
        return z, ens

    def cell(self, c, key, g, j, rule, way):
        k = (*c, key, g, j, rule, way)
        if k not in self.mean:
            r = self.rec[(*c, key, g)]
            z, ens = self.counts(r, j, rule)
            fam, lost = r["fam"], PO.alone(z[:, 0] - z[:, 3]) if way == "lines" else z[:, 0]
            Y = np.column_stack([PO.columns(g, lost, ens), z[:, 2, 0], z[:, 2, 1]]) * r["ok"][:, None]
            if way == "lines":
                use = ~self.mixed[g][fam]
                Y, fam = Y[use], fam[use]
            if way == "length":
                Y = Y * self.weight[g][fam][:, None]
            self.mean[k] = PO.moments(Y, fam)
        return self.mean[k]

    def pooled(self, key, j, rule, way, cells=None):
        """Means over the hours and over the numbers of branches out with the shares of BPA, and their covariance matrix."""
        w, E, C, cells = PO.SHARE["BPA"], 0.0, 0.0, cells or self.cells
        for c in cells:
            for g in range(3):
                m, v = self.cell(c, key, g, j, rule, way)
                E, C = E + w[g] / len(cells) * m, C + (w[g] / len(cells)) ** 2 * v
        return E, C

    def after(self, key, j, rule):
        """For the cascades whose generation 1 holds further outages only, and for those in which it holds none: their share of all cascades with a generation 1, and
        the outages in generation 2 for each outage in generation 1. All branches, weights as in pooled."""
        T, every = np.zeros((2, 3)), 0.0
        for c in self.cells:
            for g in range(3):
                r = self.rec[(*c, key, g)]
                z, u = self.counts(r, j, rule)[0], PO.SHARE["BPA"][g] / r["n"] * r["ok"]
                first, more = z[:, 0, 0], z[:, 2, 0]
                every += u @ (first > 0)
                for q, m in enumerate(((more > 0) & (more == first), (more == 0) & (first > 0))):
                    T[q] += u @ m, u @ (m * first), u @ (m * z[:, 0, 1])
        return [(t[0] / every if every else np.nan, t[2] / t[1] if t[1] else np.nan) for t in T]


ITEMS = [*PO.GEN, ("G>1", "one", "gen. 0 goes on", PO.ON[0]), ("G>2", "G>1", "gen. 1 goes on", PO.ON[1]), ("N>5", "one", "more than 5", PO.REC["N>5"]), ("N>10", "one", "more than 10", PO.REC["N>10"])]


def propagation_tables(path, cells):
    """Prints all quantities and the outcome of the first rule. Returns the numbers of the last line."""
    R = Propagation(path, cells)
    say("=" * 190)
    if "n1" not in R.keys:
        return say(f"PROPAGATION: not complete, {len(R.rec)} parts are stored")
    say(f"PROPAGATION, {len(cells)} hours, {sum(r['n'] for r in R.rec.values())} inputs, {sum(r['made'] for r in R.rec.values())} cascades followed, {sum(r['sec'] for r in R.rec.values()) / 3600:.2f} "
        "core-hours. One, two, and three branches out at the start in 93%, 5%, and 2% of the cascades. 95% intervals as in propagation_of_outages.py")
    say("gen. 0 goes on: share of the cascades with a generation 1. gen. 1 goes on: share of these with a generation 2 (records of both without repeated outages). more than 5 or 10: share of "
        "the cascades with more branches out, the initial ones included (records with repeated outages)")
    show = lambda q: f"{q[0]:.3f} ({q[1]:.3f}, {q[2]:.3f})" if q[0] >= 0.02 else f"{q[0]:.4f} ({q[1]:.4f}, {q[2]:.4f})"
    for key in R.keys:
        say("-" * 190)
        say(f"{TITLE[key]}; inputs without a branch above its threshold before the outage {100 * R.pooled(key, 0, 0, 'start')[0][COL['one']]:.2f}%")
        say(f"    {'counting':<23s}{'p':<8s}{'rule':<9s}" + "".join(f"{t:<24s}" for _, _, t, _ in ITEMS))
        say(f"    {'records':<40s}" + "".join(f"{v:<24.4g}" for *_, v in ITEMS))
        for way, title in WAYS:
            for p in (0.0, P_FIT[way]):
                for rule in (0, 1):
                    X = R.pooled(key, PS.index(p), rule, way)
                    say(f"    {title:<23s}{p:<8.4f}{RULE[rule]:<9s}" + "".join(f"{show(ratio(*X, a, b)):<24s}" for a, b, _, _ in ITEMS))
        for rule in (0, 1):
            E, _ = R.pooled(key, PS.index(P_FIT["start"]), rule, "start")
            say(f"    all branches, p = {P_FIT['start']:.4f}, {RULE[rule]} rule, parts by kind: " + "; ".join(
                f"generation {k}: overload and branches opened by the local rule {1 - E[COL[f'F{k}']] / E[COL[f'Z{k}']]:.3f}, further outages of branches next to a lost one {E[COL[f'F{k}']] / E[COL[f'Z{k}']]:.3f}"
                for k in (1, 2)) + ". Outages in generation 2 for each outage in generation 1 (decides nothing): {1:.3f} after a generation 1 with further outages only ({0:.0%} of the cascades with a "
                "generation 1), {3:.3f} after one without further outages ({2:.0%})".format(*(v for q in R.after(key, PS.index(P_FIT["start"]), rule) for v in q)))
    say("-" * 190)
    say("Place of the outages (decides nothing): every further outage of this variant shares a bus with a lost branch. In the records [1], a generation lies next to the former one in {}% of the pairs of successive "
        "generations ({}% without repeated outages of a line) and farther away in {}% ({}%). The variant can thus agree with the records in the number of outages and not in their place".format(*PLACE))
    say("-" * 190)
    say(f"OUTCOME A by the rules set in advance, AC N-1 secure dispatch. A generation agrees if its estimate lies within {100 * NEAR_RECORD:.0f}% of the record under both collapse rules")
    word = {}
    for way, title in WAYS:
        for k in (2, 3, 4):
            v, ref = [ratio(*R.pooled("n1", PS.index(P_FIT[way]), rule, way), f"Z{k}", f"Z{k - 1}")[0] for rule in (0, 1)], PO.REC[f"Z{k}"]
            word[way, k] = all(abs(q / ref - 1) <= NEAR_RECORD for q in v)
            say(f"    {title}, generation {k}: {v[0]:.3f} (uniform rule), {v[1]:.3f} (local rule), record {ref:.3f} (within {ref * (1 - NEAR_RECORD):.3f} to {ref * (1 + NEAR_RECORD):.3f}): "
                + ("agrees" if word[way, k] else "does not agree"))
    name = lambda w: "agree" if all(word[w, k] for k in (2, 3, 4)) else "agree in part" if word[w, 2] else "do not agree"
    free = word["lines", 2] == word["start", 2] == word["length", 2]
    say(f"  THE LATER GENERATIONS {name('start').upper()} WITH THE RECORDS" + (", without a condition (both other ways of counting give the same word for generation 2)" if free else
        ", ONLY WITH ALL BRANCHES COUNTED ALIKE (another way of counting gives the other word for generation 2)"))
    X = R.pooled("n1", PS.index(P_FIT["start"]), 0, "start")
    return dict(word=name("start") + ("" if free else " (only with all branches counted alike)"), gen=[ratio(*X, a, b)[0] for a, b, *_ in PO.GEN[:4]] + [ratio(*X, "S", "N")[0]])


# ------------------------------------------------------------------ stages risk and attempts
def runs_task(a):
    """Runs of one schedule with random sets of one group and further outages: failures by rule (larger loss of the two rules, uniform rule, local rule), and for
    every failure by the larger loss the set and the number of further outages under the uniform rule."""
    day, h, key, g, part, n, seed = a
    W = A.W = WORK[day]
    ac, st, t0 = W.ac, W.state(h, key), time.process_time()
    rng = np.random.default_rng(np.random.SeedSequence([*seed, day, h, g], spawn_key=(part,)))
    s = rng.integers(len(SETS[g]), size=n)
    Pl, Ql, Ps = W.inputs(h, rng.standard_normal((n, W.g.udim)))
    x, e, m = rng.random((n, ac.nl)), np.zeros((2, n)), np.zeros(n, np.int16)
    with np.errstate(all="ignore"):
        for i in range(n):
            u, l = both(ac, st, Pl[i], Ql[i], Ps[i], np.array(SETS[g][s[i]]), x[i], P_FIT["start"])
            e[0, i], e[1, i], m[i] = u[1], l[1], u[0][2].sum()
    e[~np.isfinite(e)] = np.inf                                        # a run without a finite loss counts as a failure
    f = np.stack([e.max(0), e[0], e[1]]) > A.ELL
    return (day, h, key), g, part, f.sum(1), s[f[0]], m[f[0]], time.process_time() - t0


def simulate(procs, S, cases, numbers, seed, path):
    """Runs of all cases (day, hour, key) that are not stored yet. A case is stored as soon as its last part is ready. The random numbers depend on the day, the
    hour, the group, and the part only, so all schedules get the same inputs and an interrupted run goes on with the same numbers."""
    todo, t0 = [c for c in cases if not os.path.exists(path(*c))], time.time()
    if not todo:
        return
    tasks = [(*c, g, q, TASK, seed) for c in todo for g, n in enumerate(numbers) for q in range(n // TASK)]
    new = lambda: dict(n=np.array([n // TASK * TASK for n in numbers]), part=[np.zeros((n // TASK, 3), np.int16) for n in numbers], sets=[{} for _ in numbers], sec=0.0)
    res, left, done = {}, {c: len(tasks) // len(todo) for c in todo}, 0
    with get_context("spawn").Pool(min(procs, len(tasks)), _init, ({k: s for k, s in S.items() if k[0] in {c[0] for c in todo} and (k in todo or k[2] == 0)},)) as pool:
        for c, g, q, f, s, m, sec in pool.imap_unordered(runs_task, tasks, chunksize=1):
            r = res.setdefault(c, new())
            r["part"][g][q], r["sets"][g][q], r["sec"] = f, (s, m), r["sec"] + sec
            left[c] -= 1
            if not left[c]:
                r["fail"] = np.array([y.sum(0) for y in r["part"]])
                r["sets"] = [np.concatenate([np.stack(y[q]) for q in range(len(y))], 1) if y else np.zeros((2, 0), int) for y in r["sets"]]      # sets and further outages
                store(path(*c), res.pop(c))
                done += 1
                if done % max(len(todo) // 12, 1) == 0 or done == len(todo):
                    say(f"  {done} of {len(todo)} cases stored, {time.time() - t0:.0f} s")


def limits(r, u, rule, level):
    """Sum over the groups of the rate times the exact upper limit (Clopper-Pearson) of the failure probability, each at the given level."""
    g, rate = ([0, 1, 2], UR.rates(u)) if u != "model" else ([0, 3], MODEL)
    return UR.bound(r["fail"][g, rule], r["n"][g], rate, level)


def estimate(r, u, rule):
    """Risk in an hour with its 95% interval (Fay and Feuer)."""
    g, rate = ([0, 1, 2], UR.rates(u)) if u != "model" else ([0, 3], MODEL)
    return UR.weighted(r["fail"][g, rule], r["n"][g], rate)


def above(v, lim):
    return f"{sum(q[0] > lim for q in v)} (whole 95% interval above at {sum(q[1] > lim for q in v)}, below at {sum(q[2] < lim for q in v)})"


def earlier(days, double):
    """Stored runs without further outages of the earlier studies: by group at the rates of utilities (utility_outage_rates.py), and direct runs at the rates of the model."""
    X, Y = {}, {}
    for d in days:
        R = load(os.path.join(HERE, "build", "day_ac_utility_rates", f"day{d}.pkl"))
        X.update({(d, h, {"n1": "n1", "action": "act"}[k]): r for (h, k), r in R.items()})
        direct = ND.stored(d)[1]
        Y.update({(d, h, key): (A.count(direct[key][h], A.ELL), direct[key][h]["n"]) for key in ("n1", "act") for h in range(24)})
        for h in range(24):
            p = os.path.join(double, "build", "day_ac_n1_double" + ND.NAME[d], f"runs_S_{h}.pkl")
            if os.path.exists(p):
                r = load(p)["ver"][0]["runs"]
                Y[d, h, "S"] = A.count(r, A.ELL), r["n"]
    return X, Y


def word_b(k, m):
    """Word of the second outcome rule for k verified hours of m. The rules belong to 48 hours."""
    return "NO WORD, THE RULE IS FOR 48 HOURS" if m != HOURS else "HOLD" if k >= HOLD else "HOLD IN PART" if k >= PART else "DO NOT HOLD"


STRICT = (("stricter rule, larger loss of the two collapse rules", 0), ("uniform rule alone", 1), ("milder rule, local collapse rule alone", 2))


def risk_tables(path, cells, limit, double):
    """Prints the risks and the outcome of the second rule. Returns the numbers of the last line. The levels of the limits always belong to all hours. If some hours
    are not stored yet, the tables hold the others, and no word is given."""
    R = {(*c, key): load(path(*c, key)) for c in cells for key in KEYS[1:] if os.path.exists(path(*c, key))}
    keys, every, G = [k for k in KEYS[1:] if any(c[2] == k for c in R)], len(cells), sets()
    cells = [c for c in cells if keys and all((*c, k) in R for k in keys)]
    R, m = {k: r for k, r in R.items() if k[:2] in cells}, len(cells)
    if not m:
        return say("=" * 190 + "\nRISK: no hour is stored for all schedules")
    old, direct = earlier(sorted({c[0] for c in cells}), double) if min(c[0] for c in cells) > 2 else ({}, {})
    say("=" * 190)
    say(f"RISK Pr(ENS > {A.ELL:.0f} MWh) with further outages of branches next to a lost one, p = {P_FIT['start']:.4f}; {m} hours{'' if m == every else f' OF {every}, THE STAGE IS NOT COMPLETE'}; {sum(r['n'].sum() for r in R.values()):.4g} runs, "
        f"{sum(r['sec'] for r in R.values()) / 3600:.1f} core-hours; limit {limit:.3e} an hour" + (" (one event in ten years)" if limit == LIMIT else " (FUNCTIONAL TEST, NOT ONE EVENT IN TEN YEARS)"))
    say("outages an hour with one, two, and three branches at the start: " + "; ".join(f"{u} " + ", ".join(f"{q:.3e}" for q in UR.rates(u)) for u in UR.UTILITY)
        + "; rates of the earlier studies: 0.25 for one random branch, 0.25 for any two")
    out = {}
    for key in keys:
        say("-" * 190)
        fail, n = sum(R[(*c, key)]["fail"] for c in cells), sum(R[(*c, key)]["n"] for c in cells)
        more = [sum(int((R[(*c, key)]["sets"][g][1] > 0).sum()) for c in cells) for g in range(4)]
        say(f"{TITLE[key]}: failures with one branch out, two that share a bus, three connected ones, any two: " + "; ".join(f"{t} " + ", ".join(f"{fail[g, j]} ({fail[g, j] / n[g]:.2e})" for g in range(4)) for t, j in STRICT)
            + f"; runs {n.tolist()}; failures (stricter rule) after at least one further outage {', '.join(f'{100 * a / max(b, 1):.0f}%' for a, b in zip(more, fail[:, 0]))}")
        for u in (*UR.UTILITY, "model"):
            lim, groups, name = (HIGH, 2, "rates of the earlier studies") if u == "model" else (limit, 3, u)
            for title, j in STRICT:
                v = [estimate(R[(*c, key)], u, j) for c in cells]
                ok = sum(limits(R[(*c, key)], u, j, DELTA / (every * groups)) < lim for c in cells)
                top = int(np.argmax([q[0] for q in v]))
                mean = estimate(dict(fail=fail, n=n), u, j)
                out[key, u, j] = sum(q[0] > lim for q in v), ok, mean[0]
                say(f"  {name}, {title}: hours above {lim:.3g} by estimate {above(v, lim)} of {m}; largest {v[top][0]:.2e} [{v[top][1]:.2e}, {v[top][2]:.2e}] at {cells[top][1]} h of day {cells[top][0]}; "
                    f"mean {mean[0]:.2e} [{mean[1]:.2e}, {mean[2]:.2e}]" + (f", {8760 * mean[0]:.3f} events a year" if u != "model" else "") + f"; exact upper limit below {lim:.3g} (verified) at {ok} hours, "
                    f"jointly with a confidence of at least {100 * (1 - DELTA):.1f}%")
            if u != "model" and all((*c, key) in old for c in cells):
                v = [estimate(old[(*c, key)], u, 0) for c in cells]
                say(f"    without further outages (stored runs of utility_outage_rates.py), {name}, stricter rule: hours above by estimate {sum(q[0] > lim for q in v)}, mean {np.mean([q[0] for q in v]):.2e}, "
                    f"verified at {sum(limits(old[(*c, key)], u, 0, DELTA / (every * groups)) < lim for c in cells)}")
            if u == "model" and all((*c, key) in direct for c in cells):
                q = np.array([a / b for a, b in (direct[(*c, key)] for c in cells)])
                say(f"    without further outages (stored direct runs, runs without an outage included), {name}, stricter rule: hours above by estimate {(q > lim).sum()}, mean {q.mean():.2e}")
        for g in range(3):
            y = np.bincount(np.concatenate([R[(*c, key)]["sets"][g][0] for c in cells]).astype(int), minlength=len(G[g]))
            say(f"  {g + 1} out: {np.count_nonzero(y)} of {len(G[g])} sets failed at least once; most failures after " + ", ".join(f"{called(G[g][q])} ({y[q]})" for q in np.argsort(-y, kind="stable")[:6] if y[q]))
    say("-" * 190)
    for u, place in (("BPA", "BPA"), ("NYISO", "New York")):
        say(f"by hour, rates of {place} and stricter rule, in 1e-6 an hour: estimate [95% interval], exact upper limit" + ("; in parentheses the estimate without further outages" if old else ""))
        for c in cells:
            say(f"  day {c[0]}, {c[1]:2d} h: " + "; ".join("{} {:.2f} [{:.2f}, {:.2f}], {:.2f}".format(SHORT[key], *(1e6 * q for q in estimate(R[(*c, key)], u, 0)), 1e6 * limits(R[(*c, key)], u, 0, DELTA / (3 * every)))
                + (f" ({1e6 * estimate(old[(*c, key)], u, 0)[0]:.2f})" if (*c, key) in old else "") for key in keys))
        say("-" * 190)
    say(f"OUTCOME B by the rules set in advance, rates of BPA, stricter rule: verified at {HOLD} or more of {HOURS} hours: hold; at {PART} to {HOLD - 1}: in part; below {PART}: do not hold")
    for key in ("act", "S"):
        if key in keys:
            k = out[key, "BPA", 0][1]
            say(f"  {TITLE[key].upper()}: " + (f"{word_b(k, m)} ({k} of {m} hours verified" if m == every else f"no word yet ({k} of the {m} stored hours verified") + f"; above the limit by estimate at {out[key, 'BPA', 0][0]})")
    if "n1" in keys:
        say(f"  {TITLE['n1']} (no word is given): above the limit at {out['n1', 'BPA', 0][0]} hours by estimate, verified at {out['n1', 'BPA', 0][1]}")
    out["hours"] = m
    return out


def plan_task(a):
    """Dispatch of n1_dispatch_with_risk_limit.py for a setting (r, m) at one hour. None if no dispatch meets the limits of the base case with this reserve."""
    day, h, setting = a
    A.W = WORK[day]
    try:
        return a, RL.plan_task((h, setting))[3]
    except TypeError as e:                                             # secure_task found no dispatch in its first round and has nothing to return
        if "NoneType" not in str(e):
            raise
        return a, None


def attempts(procs, S, cells, numbers, seed, limit, risk, folder):
    """Second and third attempts at the hours at which the verified action is not verified at the level of the first one. Returns nothing: everything is stored."""
    assert all(os.path.exists(risk(*c, "act")) for c in cells), "the stage attempts needs the runs of the stage risk at all hours"
    plan, runs = (lambda j: (lambda d, h: os.path.join(folder, f"plan{j}_day{d}_h{h:02d}.pkl"))), (lambda j: (lambda d, h, key: os.path.join(folder, f"runs{j}_day{d}_h{h:02d}.pkl")))
    todo, m = [c for c in cells if limits(load(risk(*c, "act")), "BPA", 0, SPEND[0] * DELTA / (3 * len(cells))) >= limit], len(cells)
    say(f"  first attempt not verified at {len(todo)} of {m} hours at the level {SPEND[0] * DELTA / (3 * m):.2e}: " + (", ".join(f"{h} h of day {d}" for d, h in todo) or "none"))
    for j, setting in enumerate(SETTINGS, 2):
        new = [(d, h, setting) for d, h in todo if not os.path.exists(plan(j)(d, h))]
        if new:
            with get_context("spawn").Pool(min(procs, len(new)), _init, ({k: s for k, s in S.items() if k[2] == 0},)) as pool:
                for (d, h, _), s in pool.imap_unordered(plan_task, new, chunksize=1):
                    store(plan(j)(d, h), s)
        T = {(d, h, f"try{j}"): load(plan(j)(d, h)) for d, h in todo}
        feasible = {k: s for k, s in T.items() if s is not None}
        simulate(procs, {**{k: s for k, s in S.items() if k[2] == 0}, **feasible}, list(feasible), numbers, [*seed, j], runs(j))
        todo = [(d, h) for d, h in todo if (d, h, f"try{j}") not in feasible or limits(load(runs(j)(d, h, None)), "BPA", 0, SPEND[j - 1] * DELTA / (3 * m)) >= limit]
        say(f"  attempt {j}, reserve {setting[0]:.2f}, limits after branch outages at {setting[1]:.2f} of the thresholds: {len(T) - len(feasible)} hours without a dispatch, "
            f"not verified at {len(todo)} hours: " + (", ".join(f"{h} h of day {d}" for d, h in todo) or "none"))
    store(os.path.join(folder, "complete.pkl"), True)


def costs(S, final, cells):
    """Energy cost, unit-hours in operation, and start-ups between consecutive hours of a day, against the AC N-1 secure dispatch, by day and for all days, and the
    added cost with the assumed no-load and start-up costs of n1_dispatch.py."""
    rows, days = {}, sorted({c[0] for c in cells})
    for d in days:
        H = [h for e, h in cells if e == d]
        x, y = [S[d, h, "n1"] for h in H], [final[d, h] for h in H]
        rows[d] = np.array([sum(s["cost"] for s in x), sum(s["cost"] for s in y), sum((s["pg"] > 1e-6).sum() for s in y) - sum((s["pg"] > 1e-6).sum() for s in x),
                            N1.starts([s["pg"] for s in y]) - N1.starts([s["pg"] for s in x])], float)
    rows["all"] = sum(rows[d] for d in days)
    add = lambda v, more: 100 * ((v[1] + more) / v[0] - 1)
    return {d: (add(v, 0.0), add(v, N1.NO_LOAD * v[2]), add(v, N1.START_UP * v[3]), add(v, N1.NO_LOAD * v[2] + N1.START_UP * v[3]), *v) for d, v in rows.items()}


def attempts_tables(S, cells, limit, risk, folder):
    """Prints the attempts, the costs, and the outcome of the third rule. Returns the numbers of the last line."""
    m, final, when, sec, n = len(cells), {}, {}, 0.0, 0
    say("=" * 190)
    if not os.path.exists(os.path.join(folder, "complete.pkl")):
        return say("ATTEMPTS: this stage was not run or is not complete, so no word is given. The outcomes of the other stages do not depend on it")
    say(f"ATTEMPTS at the rates of BPA, stricter rule. Levels {', '.join(f'{q * DELTA:g}/({m} x 3)' for q in SPEND)} for the three attempts, together {DELTA:g}. Settings (reserve, limits after branch outages "
        f"over the trip thresholds) of the second and third attempt: {SETTINGS}")
    for d, h in cells:
        tried = [(1, S[d, h, "act"], load(risk(d, h, "act")))]
        for j in range(2, len(SPEND) + 1):
            p, q = os.path.join(folder, f"plan{j}_day{d}_h{h:02d}.pkl"), os.path.join(folder, f"runs{j}_day{d}_h{h:02d}.pkl")
            if os.path.exists(p):
                tried.append((j, load(p), load(q) if os.path.exists(q) else None))
        text = []
        for j, s, r in tried:
            if s is None:
                text.append(f"{j}: no dispatch")
                continue
            final[d, h] = s                                            # the last attempt with a dispatch stays if none is verified
            b = limits(r, "BPA", 0, SPEND[j - 1] * DELTA / (3 * m))
            text.append(f"{j}: {'verified' if b < limit else 'not verified'}, failures {', '.join(map(str, r['fail'][:3, 0]))}, estimate {1e6 * estimate(r, 'BPA', 0)[0]:.2f}, upper limit {1e6 * b:.2f}")
            if j > 1:
                sec, n = sec + r["sec"], n + r["n"][:3].sum()
            if b < limit:
                when[d, h] = j
        c = 100 * (final[d, h]["cost"] / S[d, h, "n1"]["cost"] - 1)
        other = RL.kinds_of(final[d, h])[1] if "failed" in final[d, h] and not isinstance(final[d, h]["failed"], int) else []
        say(f"  day {d}, {h:2d} h: " + "; ".join(text) + f"; energy cost {c:+.2f}% against AC N-1 secure dispatch; cases of the AC N-1 criterion that fail, apart from the one that no dispatch changes, {len(other)}")
    say(f"  (estimates and limits in 1e-6 an hour; {n:.4g} runs of the second and third attempts, {sec / 3600:.1f} core-hours)")
    C = costs(S, final, cells)
    for d, v in C.items():
        say(f"  cost against AC N-1 secure dispatch, {'all hours' if d == 'all' else f'day {d}'}: energy cost {v[0]:+.3f}% ({v[4]:,.0f} $ to {v[5]:,.0f} $); added unit-hours {v[6]:.0f}, added start-ups {v[7]:.0f}; "
            f"with {N1.NO_LOAD:.0f} $ for each added unit-hour {v[1]:+.3f}%, with {N1.START_UP:,.0f} $ for each added start-up {v[2]:+.3f}%, with both {v[3]:+.3f}%")
    first = costs(S, {(d, h): S[d, h, "act"] for d, h in cells}, cells)["all"]
    say(f"  for comparison the first attempts alone, all hours: energy cost {first[0]:+.3f}%, with both assumed costs {first[3]:+.3f}%")
    k = len(when)
    say("-" * 190)
    say(f"OUTCOME C by the rule set in advance: an action verified at {k} of {m} hours after at most three attempts ({', '.join(f'{sum(v == j for v in when.values())} by attempt {j}' for j in (1, 2, 3))}), jointly with a "
        f"confidence of at least {100 * (1 - DELTA):.1f}%; mean energy cost {C['all'][0]:+.2f}% above AC N-1 secure dispatch" + ("" if k == m else ", hours without a verified action with their last attempt") + ". "
        + (f"THE METHOD {'HOLDS' if k >= HOLD else 'DOES NOT HOLD'} FOR THE VARIANT ({HOLD} or more of {HOURS} hours are needed)" if m == HOURS else f"NO WORD, THE RULE IS FOR {HOURS} HOURS"))
    return dict(hours=k, cost=C["all"][0], both=C["all"][3])


# ------------------------------------------------------------------ tests (design days)
def slow(ac, start, Pl, Ql, Ps, out, x, p, local, near):
    """The cascade written once more from the definition, with sets of branches and own lists of neighbors: counts of the branches opened, tripped, and gone out
    further by generation, loss, and number of branches out."""
    st, n, shed, last, k, gens = start.copy(), dict.fromkeys(acqss.COUNTS, 0), np.zeros(4), set(map(int, out)), 0, []
    st.Pl, st.Ql, st.Ps = Pl.copy(), Ql.copy(), Ps.copy()
    service = set(range(ac.nl)) - last
    while True:
        opened = []
        while True:
            ins = np.zeros(ac.nl, bool); ins[list(service)] = True
            top, new = ac.topology(ins), [] if local else None
            live = ac.settle(top, st, n, shed, new)
            if not new:
                break
            opened += new; service -= set(new)
        a, b = ac.flows(st, ins, live[top[1]])
        trips = {i for i in service if max(abs(a[i]), abs(b[i])) > ac.rate[i]} if k < MAX_GEN else set()
        more = {i for i in service - trips if x[i] < p and live[top[1][ac.f[i]]] and near[i] & last} if k < MAX_GEN else set()
        gens.append((len(opened), len(trips), len(more))); k += 1
        last = set(opened) | trips | more
        service -= trips | more
        if not last or k > MAX_GEN:
            return np.array(gens).T, shed.sum() * ac.base, ac.nl - len(service)


def test_task(a):
    """Random inputs of one hour and schedule. With p = 0 against ACGrid.run and follow of propagation_of_outages.py, with p > 0 against slow, and with x = 0."""
    day, h, key, n, seed = a
    W = A.W = WORK[day]
    ac, st, rng, PO.TRAFO = W.ac, W.state(h, key), np.random.default_rng(np.random.SeedSequence([seed, day, h, KEYS.index(key)])), TRAFO
    br = c118.parse_matpower(os.path.join(HERE, "dl", "case118.m"))["branch"]
    ends = [set(map(int, b[:2])) for b in br]
    near = [{j for j in range(ac.nl) if j != i and ends[i] & ends[j]} for i in range(ac.nl)]
    Pl, Ql, Ps = W.inputs(h, rng.standard_normal((n, W.g.udim)))
    X, count, worst = rng.random((n, ac.nl)), np.zeros(5, int), 0.0
    with np.errstate(all="ignore"):
        for i in range(n):
            out = np.array(SETS[i % 4][rng.integers(len(SETS[i % 4]))])
            for local in (False, True):
                first = begin(ac, st, Pl[i], Ql[i], Ps[i], out, local)
                Z, ens, lost, ngen, col, stay = follow(ac, first, out, X[i], 0.0, local)
                r = ac.run(st, Pl[i], Ql[i], Ps[i], out, factor=1.0, local=local)
                z, o, t, e, l, c = PO.follow(ac, PO.begin(ac, st, Pl[i], Ql[i], Ps[i], out, local), 1.0, local)
                y = np.zeros((3, NGEN + 1), int); y[:, :len(z)] = z, o, t
                assert (r["nlost"], r["ngen"], r["open"], r["collapse"] > 0) == (lost, ngen, Z[1].sum(), col), ("ACGrid.run", a, i)
                assert l == lost and (y[:, :Z.shape[1]] == Z[[0, 1, 3]]).all() and y.sum() == Z[[0, 1, 3]].sum() and c == col, ("follow", a, i)
                count[0] += 1; worst = max(worst, abs(r["ens"] - ens), abs(e - ens))
                for x, p in [(X[i], P_FIT["start"]), (X[i], 0.2)] + [(np.zeros(ac.nl), 1e-9)] * (i < 4):
                    Z, ens, lost, _, col, stay = follow(ac, first, out, x, p, local)
                    z, e, l = slow(ac, st, Pl[i], Ql[i], Ps[i], out, x, p, local, near)
                    assert l == lost and z.shape[1] == Z.shape[1] and (z.sum(0) == Z[0]).all() and (z[[0, 2]] == Z[[1, 2]]).all(), ("slow", a, i, p)
                    worst = max(worst, abs(e - ens))
                    count[1:] += 1, col, Z[2].sum() > 0, not x.any()
                    if np.isfinite(stay):                              # the cascade stays the same up to p = stay
                        y = follow(ac, first, out, x, stay, local)
                        assert y[0].shape == Z.shape and (y[0] == Z).all() and y[1] == ens
    return count, worst


def tests(procs, S, cells, n, stored_p):
    """Tests on the design days. With the folder of the results of propagation_of_outages.py for these days, its cascades are also followed again from its seeds."""
    t0 = time.time()
    jobs = [(d, h, key, n, SEED_DESIGN["tests"]) for d, h in cells for key in KEYS if (d, h, key) in S]
    with get_context("spawn").Pool(min(procs, len(jobs)), _init, (S,)) as pool:
        c, w = zip(*pool.imap_unordered(test_task, jobs, chunksize=1))
        c = sum(c)
        say(f"test of the cascade: {c[0]} cascades with p = 0 have the same generations, branches lost, branches opened, and collapses as with ACGrid.run and as with propagation_of_outages.py; {c[1]} cascades "
            f"with p > 0 ({c[2]} with a collapse, {c[3]} with further outages, {c[4]} with x = 0 for all branches) have the same generations as a second loop with own lists of neighbors; largest difference of the "
            f"loss {max(w):.1e} MWh; {time.time() - t0:.0f} s")
        if stored_p:
            k = bad = 0
            worst = 0.0
            for r in pool.imap_unordered(propagation_task, [(d, h, key, g, PO.N_RUN[g][0], PO.SEED[d]) for d, h in cells for key in KEYS[:3] for g in range(3)], chunksize=1):
                q = load(PO.name(stored_p, r["day"], r["h"], r["key"], r["g"]))
                assert (q["fam"] == r["fam"]).all() and ((q["pmax"] <= 1.0) == r["ok"]).all()
                for rule in (0, 1):
                    a, b = r["runs"][0, rule], q["runs"][0, rule]
                    bad += not np.array_equal(a["i"], b["i"]) or not np.array_equal(a["z"][:, [0, 1, 3]], b["z"]) or not np.array_equal(a["col"], b["col"])
                    worst = max(worst, np.abs(a["ens"] - b["ens"]).max(initial=0.0))
                k += r["n"]
            say(f"test against the stored cascades of propagation_of_outages.py with its own seeds: {k} inputs with p = 0, {bad} groups of inputs with a difference in any generation (none is expected); largest "
                f"difference of the loss {worst:.1e} MWh; {time.time() - t0:.0f} s")


# ------------------------------------------------------------------ schedules and main
def schedules(days, double, design):
    """Dispatch by (day, hour, key): least-cost, AC N-1 secure, verified actions (at noon of day 3, where none was verified, the last attempt), and S. On the
    design days, a dispatch with 10% reserve and limits after branch outages at 75% of the thresholds stands in for the actions."""
    S = {}
    for d in days:
        S.update({(d, *k): s for k, s in ND.stored(d)[0].items() if k[1] in KEYS})
        if d < 3 and design:
            S.update({(d, h, "act"): s for h, s in load(os.path.join(design, f"act_day{d}.pkl")).items()})
        for h in range(24):
            p = os.path.join(double, "build", "day_ac_n1_double" + ND.NAME[d], f"rounds_S_{h}.pkl")
            if os.path.exists(p):
                S[d, h, "S"] = ND.chosen(load(p)[4])
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--double", default=HERE, help="root of the repository with the stored schedules S (build/day_ac_n1_double*)")
    ap.add_argument("--design", default="", help="folder with act_day1.pkl and act_day2.pkl, the stand-ins for the actions on the design days")
    ap.add_argument("--stored", default="", help="folder with the results of propagation_of_outages.py on the design days, for the stage tests")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--stage", default="all", choices=("all", "tests", "fit", "propagation", "risk", "attempts", "tables"))
    ap.add_argument("--days", default="3,4", help="3,4 for the test; 1, 2, or 1,2 are design days")
    ap.add_argument("--hours", default="", help="hours of the design days, separated by commas")
    ap.add_argument("--scale", type=float, default=1.0, help="share of the numbers of runs, design days only")
    ap.add_argument("--limit", type=float, default=LIMIT, help="limit of the risk, for functional tests on design days only")
    ap.add_argument("--keys", default="", help="schedules, separated by commas, for design runs only")
    ap.add_argument("--out", required=True, help="folder for the results")
    args = ap.parse_args()
    days, t0 = [int(d) for d in args.days.split(",")], time.time()
    hours = [int(h) for h in args.hours.split(",")] if args.hours else list(range(24))
    test, out = max(days) > 2, os.path.abspath(args.out)
    assert (days == [3, 4] and len(hours) == 24 and args.scale == 1.0 and args.limit == LIMIT and not args.keys) if test else True, "the test has both days, all hours, and all runs"
    assert not (test and args.stage in ("fit", "tests")), "the stages fit and tests belong to the design days"
    cells = [(d, h) for d in days for h in hours]
    size = lambda numbers, step: tuple(max(int(round(n * args.scale / step)), 1) * step for n in numbers)
    n_prop, n_risk, seed = size(N_PROP, 1), size(N_RISK, TASK), SEED if test else SEED_DESIGN
    sha, me = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(), None
    me = sha(FILE)
    folder = {s: os.path.join(out, s) for s in ("fit", "propagation", "risk", "attempts")}
    for p in folder.values():
        os.makedirs(p, exist_ok=True)
    say("=" * 190)
    say(f"further_outages_as_in_records.py, sha256 {me}; stage {args.stage}; days {args.days}{'' if test else ' (DESIGN DAYS, no result)'}, {len(hours)} hours; {args.procs} processes; started {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    say(f"p = {P_FIT['start']:.4f} (all branches), {P_FIT['lines']:.4f} (lines alone), {P_FIT['length']:.4f} (frequencies by length); propagation_of_outages.py sha256 {sha(PO.__file__)[:16]}, ac_cascade_model.py "
        f"{sha(acqss.__file__)[:16]}; NumPy {np.__version__}; results in {out}")
    S = schedules(days, args.double, args.design)
    assert not test or all((*c, key) in S for c in cells for key in KEYS), "a schedule of the test days is missing"
    wanted = [k for k in KEYS if not args.keys or SHORT[k] in args.keys.split(",")]
    S = {k: s for k, s in S.items() if k[2] == 0 or k[2] in wanted}                 # the least-cost dispatch is where a new dispatch starts
    path, settings = os.path.join(out, "settings.pkl"), dict(program=me, days=days, hours=hours, n_prop=n_prop, n_risk=n_risk, seed=seed, p=P_FIT, limit=args.limit, settings=SETTINGS)
    if not os.path.exists(path):
        store(path, settings)
    old = load(path)
    if old != settings:
        assert args.stage == "tables" and {k: v for k, v in old.items() if k != "program"} == {k: v for k, v in settings.items() if k != "program"}, "the stored runs belong to another program or to other settings; use another folder"
        say(f"note: the runs were made with another version of the program, sha256 {old['program']}")
    prop = lambda d, h, key, g: os.path.join(folder["propagation"], f"day{d}_h{h:02d}_{SHORT[key]}_{g + 1}.pkl")
    risk = lambda d, h, key: os.path.join(folder["risk"], f"day{d}_h{h:02d}_{SHORT[key]}.pkl")
    if args.stage == "tests":
        tests(args.procs, S, cells, max(int(40 * args.scale), 4), args.stored)
    if args.stage == "fit":
        assert days == [1, 2]
        fit(args.procs, hours, size(N_FIT, 1), folder["fit"], {k: s for k, s in S.items() if k[2] == "n1"})
    runs, tables = lambda x: args.stage in ("all", x), lambda x: args.stage in ("all", "tables", x)
    a = b = c = None
    if runs("propagation"):
        todo = [(d, h, key, g, n_prop[g], seed["propagation"]) for d, h in cells for g in (2, 1, 0) for key in wanted if (d, h, key) in S and not os.path.exists(prop(d, h, key, g))]
        if todo:
            with get_context("spawn").Pool(min(args.procs, len(todo)), _init, (S,)) as pool:
                for k, r in enumerate(pool.imap_unordered(propagation_task, todo, chunksize=1), 1):
                    store(prop(r["day"], r["h"], r["key"], r["g"]), r)
                    if k % max(len(todo) // 8, 1) == 0 or k == len(todo):
                        say(f"  propagation: {k} of {len(todo)} parts stored, {time.time() - t0:.0f} s")
    if tables("propagation"):
        a = propagation_tables(prop, cells)
    if runs("risk"):
        simulate(args.procs, S, [(*c, key) for c in cells for key in KEYS[1:] if (*c, key) in S], n_risk, [seed["risk"]], risk)
    if tables("risk"):
        b = risk_tables(risk, cells, args.limit, args.double)
    if runs("attempts"):
        attempts(args.procs, S, cells, n_risk[:3], [seed["attempts"]], args.limit, risk, folder["attempts"])
    if tables("attempts"):
        c = attempts_tables(S, cells, args.limit, risk, folder["attempts"])
    assert sha(FILE) == me, "the program changed while it ran"
    say(f"elapsed {time.time() - t0:.0f} s")
    if args.stage not in ("tests", "fit"):
        say(summary(a, b, c, test, len(cells), args.limit))


def summary(a, b, c, test, m, limit):
    """The last line. Stages that are not complete or were not asked for are named."""
    hour = lambda u: ", ".join(f"{key} {b[key, u, 0][0]} and {b[key, u, 0][1]}" for key in ("n1", "act", "S") if (key, u, 0) in b)
    return (f"SUMMARY{'' if test else ' (DESIGN DAYS, no result)'}: p = {P_FIT['start']:.4f}; "
            + ("AC N-1 secure dispatch, all branches, uniform rule, generations 1 to 4 and average " + ", ".join(f"{q:.3f}" for q in a["gen"]) + " (records "
               + ", ".join(f"{PO.REC[k]:.3f}" for k in ("Z1", "Z2", "Z3", "Z4", "S")) + f"), later generations {a['word']}; " if a else "propagation not included; ")
            + (f"hours of {b['hours']}{'' if b['hours'] == m else f' STORED SO FAR OF {m}'} above {'one event in ten years' if limit == LIMIT else f'{limit:.2e} an hour'} by estimate and hours verified below it, stricter rule: BPA {hour('BPA')}; New York {hour('NYISO')}"
               + (", with the outcome at the rates of BPA " + ", ".join(f"{key} {word_b(b[key, 'BPA', 0][1], m).lower()}" for key in ("act", "S") if (key, "BPA", 0) in b) if b["hours"] == m else "") + "; " if b else "risk not included; ")
            + (f"after at most three attempts verified at {c['hours']} of {m} hours, energy cost {c['cost']:+.2f}% ({c['both']:+.2f}% with the assumed no-load and start-up costs) against AC N-1 secure dispatch"
               if c else "attempts not included"))


if __name__ == "__main__":
    main()
