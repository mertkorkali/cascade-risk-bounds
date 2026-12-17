#!/usr/bin/env python3
"""Do outages propagate in the AC cascade model as in the outage records of a utility? (IEEE 118-bus system, days 3 and 4)

Run:   python3 -I ac_model_studies/model_tests/propagation_of_outages.py [--procs 3] [--stage all|tests|runs|tables] [--design] [--quick]
It needs dl/case118.m, the stored schedules that n1_dispatch_double_outages.py reads, and, for a test, the counts of utility_outage_rates.py in
build/day_ac_utility_rates/. It prints every number and writes four tables into tables/ac_model_studies/: all estimates
(propagation_of_outages.dat), values by hour (propagation_by_hour.dat), generation 1 at 61 factors (first_generation_by_factor.dat), and the
distributions of the numbers of outages and generations (distribution_of_outages.dat). numpy and scipy only. Every part (hour, schedule, number of
branches out) is stored in build/propagation_of_outages/ when it is finished, and an interrupted run goes on with the same random numbers. --design
runs the design days 1 and 2 with other seeds, after n1_dispatch.py --day 1 and --day 2, and --quick does the same with fewer runs. Both write their
results into folders of their own in build/.

Question. In the AC cascade model, an outage can overload other branches. They trip and overload further ones, generation by generation. How many
outages follow each outage in the next generation, and how does this compare with the automatic line outages that a utility recorded? Is there a
factor on all trip thresholds at which the first generation propagates as in the records? The answer is stated as it is, also if the model fits badly.

Records. All but [4] hold the lines of one utility, Bonneville (BPA), over 14 years from 1999: 614 lines, 10,942 automatic outages, 6,687 cascades. A
gap of one hour ends a cascade. Within a cascade, a gap of more than one minute starts a new generation. The place in the network and the cause of an
outage are not used. Generation 0 holds the initial outages.
  [1] I. Dobson, B. A. Carreras, D. E. Newman, and J. M. Reynolds-Barredo, "Obtaining statistics of cascading line outages spreading in an electric
      transmission network from standard utility data," IEEE Transactions on Power Systems, vol. 31, no. 6, 2016 (arXiv 1507.04277), Table II.
      Generations 0 to 5 have 7911, 1347, 497, 272, 170, and 114 outages, so that each outage is followed on average by 0.170, 0.369, 0.547, 0.625,
      and 0.671 outages in generations 1 to 5. The average over all generations is 0.28. 84% of the cascades have no further outage. In 23% of the
      pairs of successive generations, a line goes out again. The authors estimate that 6% of the outages after the first one of a cascade are
      independent of it.
  [2] I. Dobson, N. K. Carrington, K. Zhou, Z. Wang, B. A. Carreras, and J. M. Reynolds-Barredo, "Exploring cascading outages and weather via
      processing historic data," Hawaii International Conference on System Sciences, 2018 (arXiv 1709.09079), Table 2. 26%, 2.7%, and 0.7% of the
      cascades have more than 1, 5, and 10 outages. Among the cascades without an outage attributed to weather, these are 19%, 0.9%, and 0.2%, and
      the average propagation is 0.13. A cascade is attributed to weather if one of its outages is, so large cascades are rarer in the group without
      weather for this reason alone. From 3 to 8 PM the average is 0.36 and at other hours 0.25 (all cascades). 88% of the cascades start with one
      outage, 8.4% with two, and the others with more. A line has between 0 and 23 initial outages a year, and the correlation of this number with
      its length is about 0.3 (lines of 1 to 50 miles).
  [3] K. Zhou, I. Dobson, Z. Wang, A. Roitershtein, and A. P. Ghosh, "A Markovian influence graph formed from utility line outage data to mitigate
      large cascades," IEEE Transactions on Power Systems, 2020 (arXiv 1902.00686), text, Tables I and II. Without repeated outages of a line in a
      cascade, 9,741 outages remain. The shares of the cascades with a generation k that go on to generation k + 1 are then 0.13, 0.31, 0.44, 0.61,
      and 0.73 for k = 0 to 4. A Markov chain that the authors fitted to these records gives the probabilities 3.94% for three or more generations
      (generation 0 included) and 0.22% for ten or more. They are no counts, but the products of the shares in Table II give nearly the same.
  [4] H. Ren and I. Dobson, "Using transmission line outage data to estimate cascading failure propagation in an electric power system," IEEE
      Transactions on Circuits and Systems II, vol. 55, no. 9, pp. 927-931, 2008. A second system with about 200 lines at 220 and 500 kV, about nine
      years: 296 outages in generation 0 and 45 in generation 1, thus 0.152.
In the model, no branch returns to service, so there are no repeated outages. By [1] and [3], 13% of the 6,687 cascades go on without them, so that each
of the 7,911 initial outages is followed on average by at least 0.11 outages in generation 1. This bound is derived here and not stated in the papers.

Model. cascade_models/ac_cascade_model.py with the trip thresholds of the other studies, 2.5 times the largest base-case flow of day 1 and at least
50 MW. They are assumptions and no equipment ratings. After an outage, all branches above their thresholds trip at once, the power flow is solved again,
and so on, up to 20 times. Generation k holds the branches that trip at the k-th comparison with the thresholds and those that the local collapse rule
opens right before it. Every cascade is followed with the uniform and with the local collapse rule. The loop of ACGrid.run is written here again with
counts by generation, and the stage tests compares the two.
  Outages at the start: one branch, two branches that share a bus, or three connected ones in 93%, 5%, and 2% of the cases, as in
    utility_outage_rates.py for BPA, all sets of a kind with equal probability. Only these shares matter and not the rates, since all results hold for
    cascades that start with an outage. Equal probability is an assumption, and the records contradict it [2]. The second variant below shows how much
    depends on it.
  Schedules: least-cost dispatch, AC N-1 secure dispatch, and the verified actions, at each hour (at noon of day 3, where no action was verified, the
    last attempt). They stay the same when the thresholds are lowered, and the AC N-1 secure dispatch then no longer meets its criterion. The number of
    single outages that trip a further branch at the forecast is therefore printed.
  Factors on all thresholds: 1.0, 0.9, 0.8, 0.7, and 0.6. For generation 1, every 0.01 from 0.60 to 1.20 follows from the stored loadings right after
    the outage.
  Start: a cascade starts with the outage only if, with the same forecast errors, no branch exceeds its threshold and no load is lost before the
    outage. Other inputs are left out of the main results and included in a separate row. A factor is called usable if they are at most 5% of the inputs.
Quantities. Propagation of generation k: sum of the branches lost in generation k over the sum of those lost in generation k - 1. Average propagation:
sum of all branches lost after generation 0 over the sum of all branches lost. Both are defined as in the papers. Then the branches lost in each
generation for each branch out at the start (records [1]: 0.170, 0.063, 0.034, 0.021, and 0.014 in generations 1 to 5, 0.383 in all), the shares of the
cascades with a generation that go on to the next one, as in [3], and the shares of the cascades by the numbers of generations and of branches out.
Two variants of the main comparison. Lines alone: the records hold no transformers. Only cascades that start without a transformer are used, only lines
are counted, and a generation without a line does not count, so that the later ones move forward. Frequencies by length: a set of branches goes out in
proportion to the total length of its branches and not with equal probability. The case file has no lengths. They are estimated from the series
reactance with typical values of 0.6 ohm per mile at 345 kV and 0.8 ohm per mile at 138 kV, and a transformer counts as a line of mean length. Strict
proportion to the length is an assumption as well.

Runs. At each of the 48 hours and for each schedule, 3,720 inputs with one branch out (every branch 20 times), 1,755 with two (every pair 3 times), and
1,200 with three (different sets drawn at random) at factor 1.0, and fewer at lower factors (N_RUN), in total 961,200 inputs. Every input has its own
forecast errors. All schedules, factors, and collapse rules get the same inputs. The numbers were chosen on the design days for a standard error of
about 1% of the main values.
Intervals. 95%, for the ratio of two weighted means, on a logarithmic scale, with the variance within the sets of branches. The hours have equal weights.
The intervals cover the random forecast errors and, for three branches out (and for two at factor 0.6), the random choice of the sets. They cover
nothing else, in particular not the choice of the days, the thresholds, the probabilities of the sets, the sampling errors of the records, or the model.
With twelve repeats of a small run at four hours of design day 2, the intervals contained the mean of the repeats in 94% to 99% of the cases, by
quantity. The lowest number for one schedule and factor was 9 of 12 (average propagation), so the intervals can be too narrow where an estimate rests
on few large cascades.
Tests on the design days. Plain random sampling with ACGrid.run alone, without any function of this file, gave the same values within the sampling
errors, also in a review with other code, other random numbers, and sets of branches found in another way. One value of the review, generation 2 of the
stand-in for the actions (see below), differed by 3.3 standard errors, and no error was found behind it. 184,452 cascades of the design run were followed
again from their seeds with ACGrid.run alone, and all had the same counts by generation.

What was known before. Days 3 and 4 had been used in many studies of this repository with other random numbers. Known for these days were the shares of
cascades with a loss above 500 MWh at the outage rates of utilities (two of the three schedules) and the number of generations of such failures (median
3), but not the branches lost by generation. The design days 1 and 2 had been run with this program and 152,208 inputs. They have no verified actions,
and a dispatch with 10% reserve and limits after an outage at 75% of the thresholds stood in for them (its schedules are not part of the repository;
--quick repeats the runs of the other two). The results of these two days were:
                             generation 1   generation 2   average   further   go on after    more than   factor for 0.170   factor for 0.13 of the
                                                                     outages   generation 1   10 out      in generation 1    cascades with further outages
    least-cost dispatch         0.055          0.74          0.158    0.052       0.42         0.0069        0.864              0.859
    AC N-1 secure dispatch      0.032          0.88          0.082    0.029       0.54         0.0017        0.844              0.846
    stand-in for the actions    0.006          0.55          0.014    0.006       0.33         0.0003        0.768              0.782   (both not usable)
The outcome at the thresholds of the model (generation 1 far below the records and generation 2 above them) and a factor near 0.85 were therefore
expected when the following rules were set. Then the design days were run with all 961,200 inputs (--design repeats this for the first two schedules),
and a review of the program added the two variants.
Main comparison on the design days (uniform rule):
                              generation 1   further outages   generation 2   goes on after generation 1   average   more than 10 out
    all branches                 0.033            0.030            0.88                 0.53                0.081        0.0015
    lines alone                  0.027            0.026            0.67                 0.43                0.059        0.0008
    frequencies by length        0.040            0.036            1.28                 0.73                0.126        0.0040
Three of the six words of rule 2 differ between the variants (generation 2, goes on after generation 1, more than 10). The review therefore added the
last sentences of rules 1 and 2 and the limits (g) to (j), changed rule 5, and corrected the numbering of the generations for lines alone and some
descriptions. All this was done on December 14, 2026, before any run on days 3 and 4. The runs and all other estimates did not change.

Outcome rules, set on December 14, 2026, before any run of this program on days 3 and 4.
  1. Main comparison: AC N-1 secure dispatch, thresholds of the model, shares of BPA. The other schedules and factors are compared in the same way. The
     main comparison is repeated for the two variants.
  2. Six quantities are compared: the propagation of generations 1 and 2 and the average [1], the share of the cascades with further outages and the
     share of these that go on after generation 1 (0.13 and 0.31 without repeated outages [3]), and the share with more than ten outages (0.007 with
     repeated ones [2]). A value is "lower" if its interval lies below half of the recorded value, "higher" if it lies above twice the recorded value,
     "comparable" if it lies between these two limits, and otherwise "not decided". The word must be the same for both collapse rules. The factor of two
     is a convention. The records themselves differ by about as much: the average is 0.28 for all cascades and 0.13 without weather. A word of the main
     comparison is stated without a condition only if both variants lead to the same word.
  3. Only if all six are comparable, the outcome is "like the records". This would mean that six numbers agree within a factor of two, and no more. The
     comparison with the cascades without weather is printed beside it and decides nothing.
  4. The factor for the first generation is the largest one at which it reaches 0.170. It is stated with its interval and the word usable or not usable,
     and so is the factor at which the share of the cascades with further outages reaches 0.13. Neither of them changes a threshold of any study.
  5. The propagation of generations 1 and 2 and the average are stated as ranges over the two collapse rules, the main comparison, and its two variants.
     These ranges are no confidence intervals.
  6. The records hold outages of all causes. A model with overloads only should therefore not have more outages in a generation for each initial outage
     than the records. The generations (1 to 5) in which it has more, with the whole interval and under both collapse rules, are named.
  7. If the share of losses above 500 MWh differs from that of the stored runs by more than four standard errors in one of six cases, the program has an
     error and no result is used.

Limits.
  (a) The records hold outages of all causes: weather, faults, protection, repeated outages of a line, coincidences, and overloads. In the model,
      branches trip by overload and open by the local collapse rule, and nothing else. The records are therefore no target that the model should reach.
  (b) The records are grouped by time, and the model has no clock. A generation of the model does not stand for a minute or any other time. Several of
      them may fall into one minute of the records, even into that of the initial outage. One row of the output shows the results if this holds for
      generation 1. The numbers of outages in a cascade depend least on the grouping.
  (c) The records are averages over 14 years, all hours, and all seasons of a network with 614 lines. The model has two weekdays with the nominal peak
      load and a test system with 186 branches. 11 of them are transformers and count as lines, except in the variant with lines alone.
  (d) Recorded lines return to service, sometimes within the cascade. In the model, they stay out for the hour.
  (e) The shares of one, two, and three lines at the start come from groups of outages within one minute that share substations. Some of these groups may
      have been later generations of a cascade. Groups of more than three lines are treated as three.
  (f) If a lower factor gives the recorded value of one generation, this does not show that the thresholds, the later generations, or the losses of the
      model are right. The factor also depends on the variant. On the design days it was 0.84 for the AC N-1 secure dispatch, about 0.81 with lines
      alone, and about 0.87 with frequencies by length (interpolated between 0.9 and 0.8). Its interval is far narrower than this range.
  (g) Few branches decide the later generations. On the design days, five of the 186 single outages gave 82% of generation 2 that followed single
      outages (AC N-1 secure dispatch). The values of the later generations and the share of large cascades are therefore properties of this test system
      and of the assumed frequencies, and not of the model in general.
  (h) With the AC N-1 secure dispatch, hardly any single outage trips a further branch at the forecast, and 93% of the cascades start with a single
      outage. The low value of generation 1 follows mainly from this dispatch. It is no finding about the way in which outages spread.
  (i) The recorded values are treated as exact. In the later generations and for large cascades they rest on few events: 114 outages in generation 5,
      about 47 cascades with more than ten outages, and about 15 with ten or more generations (without repeated outages).
  (j) Branches that stay connected in an area without supply do not count as lost. With them, generation 1 and the average were about 14% higher and
      generation 2 about 8% lower on the design days (AC N-1 secure dispatch, 96,000 random cascades).
Seeds: 20261531 (days 3 and 4) and 20269531 (design days), each with the day, the hour, and the number of branches out.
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
import ac_cascade_model as acqss
import dc_cascade_model as c118
import stratified_sampling_day as gd
import verified_actions as A
import utility_outage_rates as UR
import n1_dispatch_double_outages as ND                                # imports the module that sets the profile of day 4

FACTORS, LOW = (1.0, 0.9, 0.8, 0.7, 0.6), 0.6                         # trip thresholds over those of the model; loadings above LOW are stored
FINE = np.round(np.arange(0.60, 1.2001, 0.01), 2)                      # factors at which the first generation is evaluated
# inputs an hour and schedule, by number of branches out (rows) and factor (columns); the inputs of a factor are the first ones of those at 1.0
N_RUN = ((3720, 1860, 1860, 372, 186), (1755, 1170, 1170, 585, 100), (1200, 600, 600, 300, 50))
N_QUICK = ((372, 372, 186, 186, 186), (585, 585, 100, 100, 100), (100, 100, 50, 50, 50))
NGEN = acqss.MAX_GEN + 1
SEED = {3: 20261531, 4: 20261531, 1: 20269531, 2: 20269531}            # days 3 and 4: test; days 1 and 2: design
# Records (see the docstring): outages in generations 0 to 10, and the quantities derived from them or stated in the papers
OUT = (7911, 1347, 497, 272, 170, 114, 90, 63, 54, 40, 40)
REC = {f"Z{k}": OUT[k] / OUT[k - 1] for k in range(1, 11)}
REC.update({"S": 1 - OUT[0] / 10942, "N": 9741 / 6687, "G>1": 0.13, "G>2": 0.0394, "G>9": 0.0022, "N>1": 0.26, "N>5": 0.027, "N>10": 0.007})
ON = (0.13, 0.31, 0.44, 0.61, 0.73)                                    # share of the cascades with a generation k = 0 to 4 that go on, without repeated outages
DRY = {"S": 0.13, "N>1": 0.19, "N>5": 0.009, "N>10": 0.002}             # cascades without an outage that was attributed to weather
LEVELS = ((REC["Z1"], "the records"), (0.11, "the records without repeated outages, lower bound"), (45 / 296, "the second utility"))
SIX = (("Z1", "Z0", "generation 1", REC["Z1"]), ("G>1", "one", "further outages", ON[0]), ("Z2", "Z1", "generation 2", REC["Z2"]), ("G>2", "G>1", "gen. 1 goes on", ON[1]),
       ("S", "N", "average", REC["S"]), ("N>10", "one", "more than 10", REC["N>10"]))
SHARE = {"BPA": UR.UTILITY["BPA"][3], "NYISO": UR.UTILITY["NYISO"][3], "BPA_by_time": (0.88, 0.084, 0.036)}     # one, two, three or more branches out
VARIANTS = (("all branches", "start"), ("lines alone", "lines"), ("frequencies by length", "length"))     # main comparison and its two variants (rule 2)
TWO, USABLE, FEW, PEAK = 2.0, 0.95, 0.05, range(15, 20)                # limits of the words for the outcome; smallest share that is printed; 3 to 8 PM
KEYS, TITLE = (0, "n1", "act"), {0: "least-cost dispatch", "n1": "AC N-1 secure dispatch", "act": "verified actions"}
RULE, SHORT = ("uniform", "local"), {0: "base", "n1": "n1", "act": "act"}
SETS = TRAFO = None                                                   # sets of branches and transformers in a worker
say = lambda t="": print(t, flush=True)


# ------------------------------------------------------------------ one cascade with counts by generation
def settle(ac, st, ins, local, n, shed):
    """Rules 3 to 5 of ac_cascade_model.py for the branches ins in service, until the local rule opens no further branch. Changes st and ins.
    Returns the loading of every branch as a multiple of its trip threshold and the branches that the local rule opened."""
    opened = []
    while True:
        top, new = ac.topology(ins), [] if local else None
        live = ac.settle(top, st, n, shed, new)
        if not new:
            a, b = ac.flows(st, ins, live[top[1]])
            return np.maximum(np.abs(a), np.abs(b)) / ac.rate, opened
        ins[new] = False
        opened += new


def begin(ac, start, Pl, Ql, Ps, out, local):
    """State after the outage of the branches out and before any trip, with the loadings and the branches that the local rule opened."""
    st = start.copy()
    st.Pl, st.Ql, st.Ps = Pl.copy(), Ql.copy(), Ps.copy()
    ins, n, shed = ac.status.copy(), dict.fromkeys(acqss.COUNTS, 0), np.zeros(len(acqss.RULES))
    ins[out] = False
    load, opened = settle(ac, st, ins, local, n, shed)
    return st, ins, n, shed, load, opened


def follow(ac, first, f, local):
    """The cascade after the state first with all trip thresholds multiplied by f, as in ACGrid.run. Returns the branches lost in generations
    1, 2, ... (in each, the branches that the local rule opens and those that trip after it), how many of them the local rule opened and how many
    are transformers, the energy not served (MWh), the number of branches out at the end, and whether a collapse rule acted."""
    st, ins, n, shed, load, opened = first
    trip, z, o, t, trips = load > f, [], [], [], 0
    if trip.any():
        st, ins, n, shed = st.copy(), ins.copy(), dict(n), shed.copy()
    while True:
        z.append(len(opened) + int(trip.sum())); o.append(len(opened)); t.append(int(TRAFO[opened].sum() + TRAFO[trip].sum()))
        if not trip.any():
            break
        ins &= ~trip
        trips += 1
        load, opened = settle(ac, st, ins, local, n, shed)
        trip = load > f if trips < acqss.MAX_GEN else np.zeros(ac.nl, bool)
    return z, o, t, shed.sum() * ac.base, int((ac.status & ~ins).sum()), n["collapse"] > 0


def branches():
    """Branches of the case file, voltage (kV) at their first bus, branches between two voltage levels (transformers), and the base power (MVA)."""
    mpc = c118.parse_matpower(os.path.join(HERE, "dl", "case118.m"))
    kv, br = {int(b[0]): b[9] for b in mpc["bus"]}, mpc["branch"]
    a, b = (np.array([kv[int(x)] for x in br[:, i]]) for i in (0, 1))
    return br, a, a != b, mpc["baseMVA"]


def _init(day, schedules):
    global SETS, TRAFO
    A._init(day, schedules)
    SETS, TRAFO = UR.groups(), branches()[2]


def families(g, n, rng):
    """Branch sets of the n inputs of a group: all sets in a random order, then all sets again in a new order, and so on, up to n inputs."""
    s = len(SETS[g])
    return np.concatenate([rng.permutation(s) for _ in range(-(-n // s))])[:n]


def task(a):
    """All inputs of one hour, schedule, and number of branches out (g + 1). The random numbers do not depend on the schedule."""
    day, h, key, g, numbers, seed = a
    W, ac = A.W, A.W.ac
    start, rng, n = W.state(h, key), np.random.default_rng(np.random.SeedSequence([seed, day, h, g])), numbers[0]
    fam = families(g, n, rng)
    Pl, Ql, Ps = W.inputs(h, rng.standard_normal((n, W.g.udim)))
    pmax, ens0, sec, count = np.zeros(n, np.float32), np.zeros((2, n), np.float32), np.zeros((len(FACTORS) + 3, 2)), np.zeros(5, int)
    load1, runs, secure = {0: [], 1: []}, {(i, r): [] for i in range(len(FACTORS)) for r in (0, 1)}, None
    clock = time.process_time
    with np.errstate(all="ignore"):                                    # diverging iterations may overflow
        for i in range(n):
            t = clock()                                                # largest loading before the outage, with the same errors
            x = begin(ac, start, Pl[i], Ql[i], Ps[i], np.zeros(0, int), False)
            pmax[i] = x[4].max() if x[3].sum() == 0 else np.inf
            sec[-3, 0] += clock() - t; count[0] += 1
            out, first, acted = np.array(SETS[g][fam[i]]), None, None
            for r in (0, 1):
                if r == 0 or first[2]["collapse"]:
                    t = clock()
                    first = begin(ac, start, Pl[i], Ql[i], Ps[i], out, bool(r))
                    sec[-2, r] += clock() - t; count[1] += 1
                    load1[r].append((i, len(first[5]), first[4][first[4] > LOW].astype(np.float32)))      # what generation 1 needs at any factor
                ens0[r, i] = first[3].sum() * ac.base
                seen = []
                for j, f in enumerate(FACTORS):
                    if i >= numbers[j]:
                        break
                    if r and not acted[j]:                             # no collapse: both rules give the same cascade
                        continue
                    t = clock()
                    z, o, tr, ens, lost, col = follow(ac, first, f, bool(r))
                    sec[j, r] += clock() - t; count[2 + r] += 1
                    seen.append(col)
                    if z[0] or col or r:
                        x = np.zeros((3, NGEN), np.uint8)
                        x[:, :len(z)] = z, o, tr
                        runs[j, r].append((i, x, ens, lost, col))
                if r == 0:
                    acted = seen
                    if not any(acted):
                        ens0[1, i] = ens0[0, i]
                        break
        if g == 0:                                                     # largest loading after every single outage at the forecast
            t, w = clock(), W.forecast(h)
            x = [begin(ac, start, *w, np.array(q), False) for q in SETS[0]]
            secure = np.array([y[4].max() if not y[2]["collapse"] else np.inf for y in x], np.float32)
            sec[-1, 0] += clock() - t; count[4] += len(x)
    pack = lambda R: dict(i=np.array([x[0] for x in R], np.int32), z=np.array([x[1] for x in R], np.uint8).reshape(len(R), 3, NGEN),
                          ens=np.array([x[2] for x in R], np.float32), lost=np.array([x[3] for x in R], np.int16), col=np.array([x[4] for x in R], bool))
    first = {r: dict(i=np.array([x[0] for x in L], np.int32), opened=np.array([x[1] for x in L], np.int16), n=np.array([x[2].size for x in L], np.int16),
                     load=np.concatenate([x[2] for x in L]) if L else np.zeros(0, np.float32)) for r, L in load1.items()}
    return dict(day=day, h=h, key=key, g=g, numbers=numbers, fam=fam.astype(np.int16), pmax=pmax, ens0=ens0, first=first, secure=secure,
                runs={k: pack(v) for k, v in runs.items()}, sec=sec, count=count)


# ------------------------------------------------------------------ runs
def schedules(day):
    """Schedules by (hour, key). The design days have no verified actions."""
    return {k: dict(pg=v["pg"]) for k, v in ND.stored(day)[0].items() if k[1] in KEYS}


def name(out, day, h, key, g):
    return os.path.join(out, f"day{day}_h{h:02d}_{SHORT[key]}_{g + 1}.pkl")


def runs(procs, days, numbers, out):
    """All inputs, one file for each hour, schedule, and number of branches out. Files that exist are kept, so an interrupted run can go on."""
    t0 = time.time()
    for day in days:
        S = schedules(day)
        todo = [(day, h, key, g, numbers[g], SEED[day]) for h in range(24) for g in (2, 1, 0) for key in KEYS if (h, key) in S and not os.path.exists(name(out, day, h, key, g))]
        if not todo:
            say(f"  day {day}: all parts are stored")
            continue
        with get_context("spawn").Pool(min(procs, len(todo)), _init, (day, S)) as pool:
            for k, r in enumerate(pool.imap_unordered(task, todo, chunksize=1)):
                gd.store(name(out, day, r["h"], r["key"], r["g"]), r)
                if (k + 1) % max(len(todo) // 8, 1) == 0 or k + 1 == len(todo):
                    say(f"  day {day}: {k + 1} of {len(todo)} parts stored, {time.time() - t0:.0f} s")


def test_task(a):
    """Random inputs of one hour and schedule: the counts of follow against ACGrid.run for all factors and both rules."""
    h, key, n, ss = a
    W, ac, rng, k, worst = A.W, A.W.ac, np.random.default_rng(ss), 0, 0.0
    start = W.state(h, key)
    Pl, Ql, Ps = W.inputs(h, rng.standard_normal((n, W.g.udim)))
    for i in range(n):
        out = np.array(SETS[i % 3][rng.integers(len(SETS[i % 3]))])
        for local in (False, True):
            with np.errstate(all="ignore"):
                first = begin(ac, start, Pl[i], Ql[i], Ps[i], out, local)
                for f in FACTORS:
                    z, o, t, ens, lost, col = follow(ac, first, f, local)
                    r = ac.run(start, Pl[i], Ql[i], Ps[i], out, factor=f, local=local)
                    assert (r["nlost"], r["open"], r["ngen"], r["collapse"] > 0) == (lost, sum(o), len(z) - 1, col) and lost == out.size + sum(z), (h, key, out, f, local)
                    worst, k = max(worst, abs(r["ens"] - ens)), k + 1
    return k, worst


def tests(procs, day):
    """Test of the counts with own random numbers, four hours and all schedules."""
    S, t0 = schedules(day), time.time()
    cases = [(h, k) for h in range(0, 24, 6) for k in KEYS if (h, k) in S]
    jobs = [(h, k, 24, s) for (h, k), s in zip(cases, np.random.SeedSequence([SEED[day], 77]).spawn(len(cases)))]
    with get_context("spawn").Pool(min(procs, len(jobs)), _init, (day, S)) as pool:
        k, worst = zip(*pool.map(test_task, jobs, chunksize=1))
    say(f"test of the counts: {sum(k)} cascades have the same generations, branches lost, branches opened, and collapses as with ACGrid.run; "
        f"largest difference of the energy not served {max(worst):.1e} MWh; {time.time() - t0:.0f} s")


# ------------------------------------------------------------------ estimates
NAMES = [f"Z{k}" for k in range(11)] + ["Z0+Z1", "S-Z1", "S", "N", "N>1", "N>3", "N>5", "N>10", "N>20", "N>50", "G>1", "G>2", "G>3", "G>4", "G>5", "G>9", "ENS", "one"]
COL = {x: i for i, x in enumerate(NAMES)}


def counts(r, j, rule):
    """Branches lost by generation (inputs by generations), transformers among them, and the energy not served, for factor j and a collapse rule."""
    n = r["numbers"][j]
    z, t, ens = np.zeros((n, NGEN)), np.zeros((n, NGEN)), r["ens0"][0, :n].astype(float)
    for q in range(rule + 1):                                         # the local rule replaces the cascades in which a rule acted
        x = r["runs"][j, q]
        z[x["i"]], t[x["i"]], ens[x["i"]] = x["z"][:, 0], x["z"][:, 2], x["ens"]
    return z, t, ens


def columns(g, z, ens):
    """The quantities of NAMES for every input. Z0 are the branches out at the start, S the further ones, N all, and G the number of generations."""
    k0, s, m = np.full(len(z), g + 1.0), z.sum(1), 1 + (z > 0).sum(1)
    n = k0 + s
    return np.column_stack([k0] + [z[:, k] for k in range(10)] + [k0 + z[:, 0], s - z[:, 0], s, n] + [n > x for x in (1, 3, 5, 10, 20, 50)] + [m > x for x in (1, 2, 3, 4, 5, 9)]
                           + [~(ens <= A.ELL), np.ones(len(s))]).astype(float)


def alone(z):
    """Counts of the lines alone by generation, as in records without transformers: a generation without a line does not exist, so the later ones move forward."""
    return np.take_along_axis(z, np.argsort(z <= 0, axis=1, kind="stable"), 1)


def by_length(sets, br, volt, trafo, base):
    """Frequency of every set of branches in proportion to the total length of its branches (see the docstring), over the mean of all sets of the same size."""
    miles = br[:, 3] * volt ** 2 / base / np.where(volt > 200, 0.6, 0.8)
    miles[trafo] = miles[~trafo].mean()
    return [(lambda s: s / s.mean())(miles[np.array(q)].sum(1)) for q in sets]


def spread(fam):
    """Order of the inputs by branch set, and the number of inputs of each set if it is the same for all and at least two, otherwise one."""
    k = np.unique(fam, return_counts=True)[1]
    return np.argsort(fam, kind="stable"), int(k[0]) if k.size and k.min() == k.max() and k[0] > 1 else 1


def moments(Y, fam):
    """Mean of the columns of Y over all inputs and its covariance matrix: within the branch sets if each has two or more inputs, otherwise as for
    inputs drawn independently, which is too large rather than too small for different sets drawn at random."""
    o, m = spread(fam)
    D, n = Y[o], len(Y)
    D = (D.reshape(-1, m, Y.shape[1]) - D.reshape(-1, m, Y.shape[1]).mean(1, keepdims=True)).reshape(D.shape) if m > 1 else D - D.mean(0)
    return Y.mean(0), D.T @ D / (n * n) * (m / (m - 1) if m > 1 else n / max(n - 1, 1))


def ratio(E, C, a, b="one"):
    """E[a]/E[b] with its 95% interval on a logarithmic scale. The interval of a share of the cascades ends at 1."""
    most = 1.0 if ">" in a or a == "ENS" else np.inf
    a, b = COL[a], COL[b]
    if E[b] <= 0:
        return np.nan, np.nan, np.nan
    R = E[a] / E[b]
    if R <= 0:
        return 0.0, 0.0, np.nan
    e = np.sqrt(max(C[a, a] - 2 * R * C[a, b] + R * R * C[b, b], 0.0)) / E[b] / R
    return R, R * np.exp(-1.96 * e), min(R * np.exp(1.96 * e), most)


class Results:
    """Stored inputs of the days, and the means of NAMES with their covariance matrices by day, hour, schedule, and number of branches out."""

    def __init__(self, out, days, numbers):
        self.cells, self.keys, self.sets = [(d, h) for d in days for h in range(24)], [], UR.groups()
        self.rec, self.mean, self.first = {}, {}, {}
        self.br, volt, trafo, base = branches()
        self.mixed = [np.array([trafo[list(x)].any() for x in q]) for q in self.sets]           # sets with a transformer
        self.weight = by_length(self.sets, self.br, volt, trafo, base)
        for key in KEYS:
            if all(os.path.exists(name(out, d, h, key, g)) for d, h in self.cells for g in range(3)):
                self.keys.append(key)
                self.rec.update({(d, h, key, g): gd.load(name(out, d, h, key, g)) for d, h in self.cells for g in range(3)})
        assert self.keys and all(r["numbers"] == numbers[k[3]] for k, r in self.rec.items()), "the stored runs are not complete or belong to other numbers of runs"

    def cell(self, c, key, g, j, rule, kind):
        """kind "start": cascades that start with the outage, that is, only inputs without a branch above its threshold before the outage;
        "all": all inputs; "lines": as start, for sets without a transformer, and with the lines alone in all counts; "length": as start, with frequencies
        of the sets in proportion to the length of their branches."""
        k = (*c, key, g, j, rule, kind)
        if k not in self.mean:
            r = self.rec[(*c, key, g)]
            z, t, ens = counts(r, j, rule)
            Y, fam, ok = columns(g, alone(z - t) if kind == "lines" else z, ens), r["fam"][:len(z)], r["pmax"][:len(z)] <= FACTORS[j]
            if kind != "all":
                Y = Y * ok[:, None]
            if kind == "lines":
                use = ~self.mixed[g][fam]
                Y, fam = Y[use], fam[use]
            if kind == "length":
                Y = Y * self.weight[g][fam][:, None]
            self.mean[k] = moments(Y, fam)
        return self.mean[k]

    def pooled(self, cells, key, j, rule, u="BPA", kind="start", groups=(0, 1, 2)):
        """Means over the hours in cells and over the numbers of branches out with the shares of utility u, and their covariance matrix."""
        w, E, C = np.array(SHARE[u]), 0.0, 0.0
        w = w / w[list(groups)].sum()
        for c in cells:
            for g in groups:
                m, v = self.cell(c, key, g, j, rule, kind)
                E, C = E + w[g] / len(cells) * m, C + (w[g] / len(cells)) ** 2 * v
        return E, C

    def survival(self, key, j, rule):
        """Shares of the cascades that start with the outage and have k or more branches out, or k or more generations, k = 0, 1, ..., shares of BPA."""
        w, H = np.array(SHARE["BPA"]) / len(self.cells), np.zeros((2, 200))
        for c in self.cells:
            for g in range(3):
                r = self.rec[(*c, key, g)]
                z = counts(r, j, rule)[0]
                ok = r["pmax"][:len(z)] <= FACTORS[j]
                for q, x in enumerate((g + 1 + z.sum(1), 1 + (z > 0).sum(1))):
                    H[q] += w[g] * np.bincount(x[ok].astype(int), minlength=200) / len(z)
        return H[:, ::-1].cumsum(1)[:, ::-1] / max(H[0].sum(), 1e-300)

    def generation1(self, c, key, g, rule):
        """For every factor of FINE: means, variances, and covariance of the branches lost in generation 1 and of the branches out at the start, then of
        the cascades with a generation 1 and of all cascades. All count only the inputs without a branch above its threshold before the outage. The last
        row is the mean number of branches lost in generation 1 over all inputs."""
        k = (*c, key, g, rule)
        if k not in self.first:
            r = self.rec[(*c, key, g)]
            n, x = r["numbers"][0], r["first"]
            N = np.zeros((n, FINE.size))
            for q in range(rule + 1):
                i, H = np.repeat(x[q]["i"], x[q]["n"]), np.zeros((n, FINE.size + 1))
                np.add.at(H, (i, np.searchsorted(FINE, x[q]["load"], side="left")), 1.0)         # number of factors below the loading
                N[x[q]["i"]] = H[:, ::-1].cumsum(1)[:, ::-1][x[q]["i"], 1:] + x[q]["opened"][:, None]
            ok = (r["pmax"][:, None] <= FINE).astype(float)
            o, m = spread(r["fam"])
            f = lambda y: (lambda v: (v - v.mean(1, keepdims=True)).reshape(n, -1) if m > 1 else y[o] - y.mean(0))(y[o].reshape(-1, m, FINE.size))
            q, rows = (m / (m - 1) if m > 1 else n / (n - 1)) / n ** 2, []
            for a, b in ((N * ok, (g + 1.0) * ok), ((N > 0) * ok, ok)):
                da, db = f(a), f(b)
                rows += [a.mean(0), b.mean(0), (da * da).sum(0) * q, (db * db).sum(0) * q, (da * db).sum(0) * q]
            self.first[k] = np.stack(rows + [N.mean(0)])
        return self.first[k]

    def curve(self, key, rule):
        """At every factor of FINE, shares of BPA: propagation of the first generation with its 95% interval, share of the cascades with further outages
        with its 95% interval, share of the inputs without a branch above its threshold before the outage, propagation over all inputs, and single
        outages that trip a further branch at the forecast (mean number)."""
        w, X, out = np.array(SHARE["BPA"]) / len(self.cells), 0.0, []
        for c in self.cells:
            for g in range(3):
                X = X + self.generation1(c, key, g, rule) * np.array([w[g] ** x for x in (1, 1, 2, 2, 2, 1, 1, 2, 2, 2, 1)])[:, None]
        with np.errstate(all="ignore"):
            for a, b, va, vb, ab in (X[:5], X[5:10]):
                R = a / b
                e = np.sqrt(np.maximum(va - 2 * R * ab + R * R * vb, 0.0)) / b / R
                out += [R, R * np.exp(-1.96 * e), R * np.exp(1.96 * e)]
        n1 = np.mean([(self.rec[(*c, key, 0)]["secure"][:, None] > FINE).sum(0) for c in self.cells], axis=0)
        return (*out, X[6], X[10] / (w @ np.arange(1, 4) * len(self.cells)), n1)


def crossing(y, level):
    """Largest factor of FINE, by linear interpolation, at which the curve y lies at the level or above it; nan if it lies below everywhere."""
    i = np.flatnonzero(y >= level)
    if i.size == 0:
        return np.nan
    i = i[-1]
    return float(FINE[i]) if i + 1 == FINE.size else float(FINE[i] + (FINE[i + 1] - FINE[i]) * (y[i] - level) / (y[i] - y[i + 1]))


def word(x, ref):
    """lower, comparable, or higher if the whole interval lies below half of the recorded value, within a factor of two of it, or above twice of it."""
    if not np.isfinite(x[2]):
        return "lower" if x[0] == 0 else "not decided"
    return "lower" if x[2] < ref / TWO else "higher" if x[1] > ref * TWO else "comparable" if x[1] >= ref / TWO and x[2] <= ref * TWO else "not decided"


# ------------------------------------------------------------------ tables
def show(x, d=3):
    return "none" if not np.isfinite(x[0]) else f"{x[0]:.{d}f} ({x[1]:.{d}f}, {x[2]:.{d}f})" if np.isfinite(x[2]) else f"{x[0]:.{d}f}"


GEN = [(f"Z{k}", f"Z{k - 1}", f"generation {k}", REC[f"Z{k}"]) for k in range(1, 6)] + [("S", "N", "average", REC["S"])]
NEXT = [(f"G>{k + 1}", f"G>{k}" if k else "one", f"gen. {k} goes on", v) for k, v in enumerate(ON)]
EACH = [(f"Z{k}", "Z0", f"generation {k}", OUT[k] / OUT[0]) for k in range(1, 6)] + [("S", "Z0", "all generations", 10942 / OUT[0] - 1)]
SIZE = [(a, "one", t, REC[a]) for a, t in (("G>1", "further outages"), ("G>2", "3 or more gen."), ("G>9", "10 or more gen."), ("N", "mean number"), ("N>5", "more than 5"), ("N>10", "more than 10"))]
FOUR = (("Z1", "Z0"), ("Z2", "Z1"), ("S", "N"), ("G>1", "one"))
OTHER = (("shares of NYISO", "NYISO", "start", FOUR), ("initial outages of BPA by time alone (88%, 8.4%, 3.6%)", "BPA_by_time", "start", FOUR),
         ("all inputs, also with a branch above its threshold before", "BPA", "all", FOUR), ("lines alone, without transformers", "BPA", "lines", FOUR),
         ("frequencies in proportion to the length", "BPA", "length", FOUR),
         ("trips of generation 1 counted as initial outages", "BPA", "start", (("Z2", "Z0+Z1"), ("Z3", "Z2"), ("S-Z1", "N"), ("G>2", "one"))))


def block(R, key, items, d):
    """One printed table: a row for each factor and rule, a column for each quantity with its 95% interval."""
    w = 9 + 3 * (d + 2)
    say("    factor  rule     inputs  " + "".join(f"{t:<{w}s}" for _, _, t, _ in items))
    say("    records                  " + "".join(f"{v:<{w}.{d}f}" for _, _, _, v in items))
    for j, rule in ((j, rule) for j in range(len(FACTORS)) for rule in (0, 1)):
        E, C = R.pooled(R.cells, key, j, rule)
        ok = E[COL["one"]]
        say(f"    {FACTORS[j]:<7} {RULE[rule]:<8s} {100 * ok:5.1f}%  " + ("too few inputs without a branch above its threshold before the outage" if ok < FEW else
            "".join(f"{show(ratio(E, C, a, b), d):<{w}s}" for a, b, _, _ in items)))


def consistent(R):
    """The branches lost in generation 1 from the stored loadings against those of the cascades that were followed, for all inputs and factors."""
    k = 0
    for r in R.rec.values():
        for rule in (0, 1):
            for j, f in enumerate(FACTORS):
                n, N = r["numbers"][j], np.zeros(r["numbers"][0])
                for q in range(rule + 1):
                    x = r["first"][q]
                    N[x["i"]] = np.bincount(np.repeat(x["i"], x["n"])[x["load"] > np.float32(f)], minlength=N.size)[x["i"]] + x["opened"]
                d = np.flatnonzero(N[:n] != counts(r, j, rule)[0][:, 0])
                assert d.size <= 1 + n // 1000, (r["day"], r["h"], r["key"], r["g"], f, rule, d.size)      # rounding of loadings at the threshold
                k += n
    return k


def against_stored(R):
    """Share of cascades with a loss above 500 MWh (larger loss of the two rules) at the thresholds of the model, against the stored runs of
    utility_outage_rates.py, which have other random numbers, by schedule and number of branches out (rule 7)."""
    worst, old = 0.0, {d: gd.load(os.path.join(HERE, "build", "day_ac_utility_rates", f"day{d}.pkl")) for d, h in R.cells if h == 0}
    for key, other in (("n1", "n1"), ("act", "action")):
        text = []
        for g in range(3):
            new, var, runs_new, k, n = 0.0, 0.0, 0, 0, 0
            for d, h in R.cells:
                r = R.rec[d, h, key, g]
                runs_new += r["numbers"][0]
                m, v = moments((~(np.maximum(counts(r, 0, 0)[2], counts(r, 0, 1)[2]) <= A.ELL)).astype(float)[:, None], r["fam"])
                new, var = new + m[0] / len(R.cells), var + v[0, 0] / len(R.cells) ** 2
                k, n = k + old[d][h, other]["fail"][g, 0], n + old[d][h, other]["n"][g]
            x = (new - k / n) / np.sqrt(max(var, max(k, 1) / n / runs_new) + max(k, 1) / n ** 2)      # few events: variance of a Poisson count
            worst = max(worst, abs(x))
            text.append(f"{g + 1} out {new:.2e} against {k / n:.2e} ({x:+.1f} standard errors)")
        say(f"  {TITLE[key]}: " + ", ".join(text))
    say(f"  largest difference {worst:.1f} standard errors" + ("" if worst <= 4 else ". THIS IS MORE THAN FOUR, SO THE PROGRAM HAS AN ERROR AND NO RESULT BELOW IS USED"))


def tables(R, table, design):
    cells, days = R.cells, sorted({d for d, _ in R.cells})
    say("=" * 170)
    say(f"Propagation of outages in the AC cascade model, {len(cells)} hours of days {' and '.join(map(str, days))}" + (" (DESIGN DAYS, no result)" if design else ""))
    say(f"Test: generation 1 from the stored loadings equals that of the cascades that were followed in {consistent(R)} cases, apart from rounding")
    if not design:
        say("Test: share of cascades with a loss above 500 MWh against the stored runs of utility_outage_rates.py")
        against_stored(R)
    for key in R.keys:
        say("-" * 170)
        say(f"{TITLE[key].upper()}. Cascades that start with the outage, outages as often with one, two, and three branches as in the records of BPA (inputs: share of the inputs "
            "without a branch above its threshold before the outage)")
        say("  Branches lost in a generation for each branch lost in the generation before, and further branches for each branch lost in the whole cascade (average)")
        block(R, key, GEN, 3)
        say("  Branches lost in a generation, and in all generations after the start, for each branch out at the start")
        block(R, key, EACH, 4)
        say("  Share of the cascades with a generation k that go on to generation k + 1 (records without repeated outages)")
        block(R, key, NEXT, 3)
        say("  Shares of the cascades with further outages, with 3 or 10 or more generations (the initial one included), and with more than 5 or 10 branches out; mean number of branches out "
            "(records: the last two values with repeated outages, the others without them)")
        block(R, key, SIZE, 4)
        say("  Thresholds of the model, by number of branches out at the start")
        for g in range(3):
            X = [R.pooled(cells, key, 0, rule, groups=(g,)) for rule in (0, 1)]
            say(f"    {g + 1} out: " + "; ".join(f"{RULE[k]} rule: generation 1 {show(ratio(*x, 'Z1', 'Z0'))}, average {show(ratio(*x, 'S', 'N'))}, further outages {show(ratio(*x, 'G>1'))}" for k, x in enumerate(X)))
        say("  Other choices, uniform rule: generation 1, generation 2, average, share with further outages")
        line = lambda title, f, X, pairs: say(f"    {title:<58s} {f}  " + "".join(f"{show(ratio(*X, a, b)):<24s}" for a, b in pairs))
        for title, u, kind, pairs in OTHER:
            for j in range(len(FACTORS) if kind == "all" else 3):
                line(title if j == 0 else "", FACTORS[j], R.pooled(cells, key, j, 0, u, kind), pairs)
        for title, some in [("hours from 3 to 8 PM (records: average 0.36)", [c for c in cells if c[1] in PEAK]), ("other hours (records: average 0.25)", [c for c in cells if c[1] not in PEAK])] \
                + [(f"day {d} alone", [c for c in cells if c[0] == d]) for d in days]:
            line(title, 1.0, R.pooled(some, key, 0, 0), FOUR)
        n = len(R.sets[0])
        z = sum(np.bincount(r["fam"], counts(r, 0, 0)[0][:, 0] * (r["pmax"] <= 1.0), n) / (r["numbers"][0] / n) for r in (R.rec[(*c, key, 0)] for c in cells)) / len(cells)
        say(f"  One branch out, thresholds of the model: {np.count_nonzero(z > 0.01)} of {n} branches are followed by more than 0.01 branches in generation 1; transformers start "
            f"{100 * z[R.mixed[0]].sum() / max(z.sum(), 1e-300):.0f}% of these; largest " + ", ".join(f"{R.br[k, 0]:.0f}-{R.br[k, 1]:.0f} {z[k]:.2f}" for k in np.argsort(-z)[:8]))
        z = sum(np.bincount(r["fam"], counts(r, 0, 0)[0][:, 1] * (r["pmax"] <= 1.0), n) for r in (R.rec[(*c, key, 0)] for c in cells))
        five = np.argsort(-z)[:5]
        say(f"  Outages in generation 2 after one branch out (added after the results were read): {100 * z[five].sum() / max(z.sum(), 1e-300):.0f}% of them follow the outage of one of the five branches "
            + ", ".join(f"{R.br[k, 0]:.0f}-{R.br[k, 1]:.0f}" for k in five))
    matching(R, table)
    outcome(R)
    write(R, table)


def matching(R, table):
    """Factor at which the propagation of the first generation equals the recorded value, from the loadings right after the outages."""
    say("-" * 170)
    say("FACTOR ON ALL TRIP THRESHOLDS at which the first generation propagates as in the records. Usable: at most 5% of the inputs have a branch above its threshold before the outage")
    rows = []
    for key in R.keys:
        for rule in (0, 1):
            y, lo, hi, s, slo, shi, ok, every, n1 = R.curve(key, rule)
            rows += [[SHORT[key], RULE[rule], *v] for v in zip(FINE, y, lo, hi, ok, every, n1, s, slo, shi)]
            f, a, b = (crossing(v, REC["Z1"]) for v in (y, lo, hi))
            if not np.isfinite(f):
                say(f"  {TITLE[key]}, {RULE[rule]} rule: none between {FINE[0]} and {FINE[-1]}, largest propagation {np.nanmax(y):.3f}")
                continue
            usable = lambda x: "usable" if np.interp(x, FINE, ok) >= USABLE else "not usable"
            say(f"  {TITLE[key]}, {RULE[rule]} rule: {f:.3f} ({a:.3f}, {b:.3f}) for {REC['Z1']:.3f} in the records, {usable(f)} "
                f"({100 * np.interp(f, FINE, ok):.1f}% of the inputs); " + ", ".join(f"{crossing(y, v):.3f} for {v:.3f} ({t})" for v, t in LEVELS[1:])
                + f"; there {np.interp(f, FINE, n1):.1f} of 186 single outages trip a further branch at the forecast (at 1.0: {np.interp(1.0, FINE, n1):.1f}); "
                + "by the share of the cascades with further outages, {:.3f} ({:.3f}, {:.3f})".format(*(crossing(v, ON[0]) for v in (s, slo, shi))) + f" for {ON[0]:.2f} in the records without "
                f"repeated outages, {usable(crossing(s, ON[0]))}")
    y = [[ratio(*R.pooled(R.cells, "n1", j, 0, "BPA", kind), "Z1", "Z0")[0] for j in range(3)] for _, kind in VARIANTS]
    say(f"  AC N-1 secure dispatch, uniform rule, interpolated between the factors 1.0, 0.9, and 0.8 with the logarithm of generation 1 (added after the results were read): "
        + ", ".join(f"{np.interp(np.log(REC['Z1']), np.log(v), FACTORS[:3]):.2f} with {n}" for v, (n, _) in zip(y, VARIANTS)))
    with open(table("first_generation_by_factor.dat"), "w") as f:
        f.write("schedule rule factor gen1 gen1_lo gen1_hi share_without_overload gen1_all_inputs single_outages_with_trips_at_forecast further_outages further_outages_lo further_outages_hi\n")
        f.writelines(" ".join(str(v) if isinstance(v, str) else f"{v:.6g}" for v in r) + "\n" for r in rows)


def outcome(R):
    """The rules of the docstring for the words, for every schedule and factor. A word is given if both collapse rules lead to it."""
    say("-" * 170)
    say("OUTCOME by the rules set in advance: lower, comparable, or higher than the records, with a factor of two as the limit. Then the generations (1 to 5) with more branches lost "
        "for each branch out at the start than in the records")
    say(f"    {'schedule':<24s}{'factor':<8s}" + "".join(f"{t:<18s}" for _, _, t, _ in SIX) + f"{'above the records':<19s}| cascades without weather: average, more than 5, more than 10")
    both = lambda X, a, b, ref: (lambda w: w[0] if w[0] == w[1] else "depends on rule")([word(ratio(*x, a, b), ref) for x in X])
    for key in R.keys:
        for j, f in enumerate(FACTORS):
            X = [R.pooled(R.cells, key, j, rule) for rule in (0, 1)]
            ok = X[0][0][COL["one"]]
            if ok < USABLE:
                say(f"    {TITLE[key]:<24s}{f:<8}not usable, {100 * (1 - ok):.1f}% of the inputs have a branch above its threshold before the outage")
                continue
            w = [both(X, a, b, v) for a, b, _, v in SIX]
            above = [k for k, (a, b, _, v) in enumerate(EACH[:5], 1) if all(ratio(*x, a, b)[1] > v for x in X)]
            say(f"    {TITLE[key]:<24s}{f:<8}" + "".join(f"{v:<18s}" for v in w) + f"{', '.join(map(str, above)) or 'none':<19s}| " + ", ".join(both(X, a, b, DRY[a]) for a, b in (("S", "N"), ("N>5", "one"), ("N>10", "one")))
                + f" -> {'like the records' if set(w) == {'comparable'} else 'not like the records'} ({w.count('comparable')} of {len(SIX)} comparable)")
    say("MAIN COMPARISON: AC N-1 secure dispatch, thresholds of the model, outages as often with one, two, and three branches as in the records of BPA")
    V, same = [[R.pooled(R.cells, "n1", 0, rule, "BPA", kind) for rule in (0, 1)] for _, kind in VARIANTS], []
    for a, b, t, v in SIX:
        w = [both(X, a, b, v) for X in V]
        same += [f"{t} {w[0]}"] * (len(set(w)) == 1 and w[0] in ("lower", "comparable", "higher"))
        say(f"    {t}, {v:.4f} in the records: {w[0]}" + ("" if len(set(w)) == 1 else ", BUT NOT IN EVERY VARIANT"))
        for (n, _), X, y in zip(VARIANTS, V, w):
            say(f"        {n:<24s}" + ", ".join(f"{show(ratio(*x, a, b), 4)} {RULE[k]} rule" for k, x in enumerate(X)) + f": {y}")
    say(f"    Words that hold in every variant: {', '.join(same) or 'none'}. The others are stated only together with the variants")
    span = lambda a, b, d: " to ".join(f"{f(ratio(*x, a, b)[0] for X in V for x in X):.{d}f}" for f in (min, max))
    say(f"    Ranges over the two collapse rules, the main comparison, and its two variants (rule 5): generation 1 {span('Z1', 'Z0', 2)}, generation 2 {span('Z2', 'Z1', 1)}, "
        f"average {span('S', 'N', 2)}; in the records {REC['Z1']:.2f}, {REC['Z2']:.2f}, and {REC['S']:.2f}")


def write(R, table):
    """The table of all estimates, the values by hour at the thresholds of the model, and the distributions of branches out and generations."""
    items = [(f"Z{k}", f"Z{k - 1}", f"gen{k}") for k in range(1, 11)] + [("S", "N", "average")] \
        + [(f"Z{k}", "Z0", f"gen{k}_each_start") for k in range(2, 6)] + [("S", "Z0", "all_each_start"), ("N", "one", "branches")] \
        + [(f"G>{k}", "one", f"generations_gt{k}") for k in (1, 2, 3, 4, 5, 9)] + [(f"G>{k + 1}", f"G>{k}", f"gen{k}_goes_on") for k in range(1, 5)] \
        + [(f"N>{k}", "one", f"branches_gt{k}") for k in (1, 3, 5, 10, 20, 50)] + [("ENS", "one", "loss_gt500MWh")]
    text = lambda v: "nan" if not np.isfinite(v) else f"{v:.5g}"
    with open(table("propagation_of_outages.dat"), "w") as f:
        f.write(" ".join(["schedule", "factor", "rule", "shares", "inputs", "share_without_overload"] + [t + e for _, _, t in items for e in ("", "_lo", "_hi")]) + "\n")
        for key in R.keys:
            for j, rule, u, kind in ((j, r, u, k) for j in range(len(FACTORS)) for r in (0, 1) for u in SHARE for k in ("start", "all", "lines", "length")):
                E, C = R.pooled(R.cells, key, j, rule, u, kind)
                f.write(" ".join([SHORT[key], str(FACTORS[j]), RULE[rule], u, kind, text(E[COL["one"]])] + [text(v) for a, b, _ in items for v in ratio(E, C, a, b)]) + "\n")
    with open(table("propagation_by_hour.dat"), "w") as f:
        f.write("day h schedule rule " + " ".join(t + e for t in ("gen1", "gen2", "average", "further_outages") for e in ("", "_lo", "_hi")) + "\n")
        for key in R.keys:
            for c in R.cells:
                for rule in (0, 1):
                    X = R.pooled([c], key, 0, rule)
                    f.write(" ".join([str(c[0]), str(c[1]), SHORT[key], RULE[rule]] + [text(v) for a, b in FOUR for v in ratio(*X, a, b)]) + "\n")
    with open(table("distribution_of_outages.dat"), "w") as f:
        f.write("schedule factor rule k share_with_k_or_more_branches_out share_with_k_or_more_generations\n")
        for key in R.keys:
            for j in range(len(FACTORS)):
                for rule in (0, 1):
                    P = R.survival(key, j, rule)
                    f.writelines(f"{SHORT[key]} {FACTORS[j]} {RULE[rule]} {k} {P[0, k]:.5g} {P[1, k]:.5g}\n" for k in range(1, 200) if P[0, k] > 0)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--stage", default="all", choices=("all", "tests", "runs", "tables"))
    ap.add_argument("--design", action="store_true", help="design days 1 and 2 with other seeds, no result")
    ap.add_argument("--quick", action="store_true", help="design days with fewer runs, a test of the code")
    args, t0 = ap.parse_args(), time.time()
    design = args.design or args.quick
    days, numbers = (1, 2) if design else (3, 4), N_QUICK if args.quick else N_RUN
    out = os.path.join(HERE, "build", "propagation_of_outages" + ("_quick" if args.quick else "_design" if design else ""))
    os.makedirs(out, exist_ok=True)
    say("=" * 170)
    say(f"Propagation of outages in the AC cascade model; stage {args.stage}; days {days[0]} and {days[1]}{' (DESIGN DAYS, no result)' if design else ''}; {args.procs} processes; started {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    say(f"inputs an hour and schedule by number of branches out (rows) and factor: {numbers}")
    if args.stage in ("all", "tests"):
        tests(args.procs, days[0])
    if args.stage in ("all", "runs"):
        runs(args.procs, days, numbers, out)
    if args.stage in ("all", "tables"):
        R = Results(out, days, numbers)
        tables(R, lambda n: os.path.join(out, n) if design else folders.table("ac_model_studies", n), design)
        sec, count = sum(r["sec"] for r in R.rec.values()), sum(r["count"] for r in R.rec.values())
        say("-" * 170)
        say(f"AC runs for {sum(r['numbers'][0] for r in R.rec.values())} inputs: {count[0]} before the outage, {count[1]} first solutions after it, {count[2]} cascades followed with the uniform rule and "
            f"{count[3]} with the local rule; {count[4]} single outages at the forecast")
        say(f"processor time {sec.sum() / 3600:.3f} h: before the outage {sec[-3].sum() / 3600:.3f}, first solutions {sec[-2].sum() / 3600:.3f}, single outages at the forecast {sec[-1].sum() / 3600:.3f}, "
            + "cascades by factor " + ", ".join(f"{f}: {sec[j].sum() / 3600:.3f}" for j, f in enumerate(FACTORS)))
    say(f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
