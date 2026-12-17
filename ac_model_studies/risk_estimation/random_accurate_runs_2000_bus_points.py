#!/usr/bin/env python3
"""Random accurate runs on the network with 2,000 buses (synthetic Texas system ACTIVSg2000, AC model), version 2, at operating points for which no setting was chosen,
compared once with direct sampling.

Run:   CASCADE_REPO=REPOSITORY [FIRST_DIR=FOLDER] python3 random_accurate_runs_2000_bus_points.py --stage STAGE --points FILE [--procs 28] [--out FOLDER]
  --stage practice   a small pass with design seeds, as a test of the code, for the design points (design_points.json)
  --stage test       the test
  --points FILE      the operating points, a JSON list of {"name", "load", "wind", "solar"} with values relative to the case file
  --procs P          number of processes, 28 if not given
  --out FOLDER       folder for the results. If it is not given, they go to build/random_accurate_runs_2000_bus_points/STAGE in the repository.
CASCADE_REPO is the root of the repository, and FIRST_DIR the folder of version 1 (random_accurate_runs_2000_bus.py), if it is not the folder of this file. The script
imports version 1, compares its sha256, and replaces or adds only the functions below. It also needs the file random_accurate_runs_2000_bus_points_score.json with the
trees of the score, next to this file. All results are stored in parts. The same command, given again, goes on after the last stored part with the same random numbers,
and it refuses a folder that holds results of another stage, of other operating points, or of another version of this script. The results are in results.txt of the folder
of each operating point and in summary.txt. numpy and scipy only.

Question. Version 1 needed 207 times fewer AC runs (95% interval 183 to 230) and 29.5 times less processor time (26 to 33) than direct sampling at the same error. This
was one operating point, and all settings had been chosen there on about 643,000 AC runs that these numbers do not count. With unchanged settings, a small pass at four
other operating points (the points A to D below, 20,000 direct runs each) gave ratios of the AC runs near 131 and 168 at B and D, but only 2 and 3 at A and C. There, 3 of
31 and 1 of 12 direct failures had no sign of stress in the fast model, and each of them counts 1,000. Version 2 changes the fast model and the choice of the AC runs. All
its settings and its score come from design runs at five operating points. Does it save as many AC runs and as much processor time at other operating points, at which no
setting was chosen? The design runs are then a cost that occurs once.

Operating points. The network, the event (a loss above 1,000 MWh), the distribution of the outages and errors, and the rule that an island without a solution loses its
load are those of version 1. The loads are multiplied by "load", and the output of the wind and of the solar units by "wind" and "solar". The gas and coal units in
service cover the change, in proportion to their output if it is negative and to their headroom otherwise. The units in service, the shunts, and the voltage set points do
not change. A base case with a voltage outside 0.95 to 1.08 p.u. is refused. The method is made for loads between 0.90 and 1.05, wind output between 0.8 and 1, and solar
output between 0 and 1 of the case file.
  Design points (load, wind, solar): the case file (1, 1, 1), A (1.05, 1, 1), B (0.95, 1, 1), C (0.90, 1, 1), and D (0.95, 0.8, 0).

Failures that version 1 does not see. Its fast model solves the AC equations in a region around the center line only. In the direct design runs at A, 18 of 231 failures
had no sign or a weak one in this region, and at C, 3 of 85. They are of the first three kinds below. The fourth was seen once, in a stage practice at C.
  - Loss of the solution elsewhere (about half of them at A). With the same errors, the AC model finds no solution for the network without any outage either. The load of
    area 4 is 5% to 9% above its forecast, and the voltages there fall until no solution is left. This place can be far from the outages.
  - Outage of a strong line far from the center line (the other half at A). A line of 500 or 230 kV that feeds the same area is out, mostly 5 to 10 branches away from the
    center line, and a load 3% to 5% above the forecast is then often enough.
  - High voltages (C). Load and renewable output are low in all areas together (renewable output 0.6 to 0.8 of the forecast). Between 70 and 90 more buses than in the
    base case are at their lower reactive limit, and the voltages rise in large parts of the network. In 10 of 14 such failures, the network without any outage fails too.
    A continuation from the base case, which raises the errors in small steps, reached a solution at the full errors in 5 of the 14, with highest voltages of 1.08 to 1.34
    p.u. Newton's method of the AC model misses these solutions. In the other 9, the path ended between 0.87 and 0.99 of the errors, which does not prove that there is no
    solution.
  - One unit at the end of a weak path (once, at C). The outage of a 115 kV line leaves a unit at the end of a chain of five 115 kV lines. At a low load and renewable
    output in all areas, the unit reaches its lower reactive limit. Near its set point, the reactive output that it has to give hardly depends on its voltage, so Newton's
    method of the AC model takes a far too large step when the unit goes to its limit, and finds no solution. There is one that satisfies all limits, with 1.16 p.u. at
    the unit and up to 1.19 p.u. in the chain. The region around a center line farther away does not show this, but the solution on the whole network does.
In version 2, the fast model itself shows signs of stress for all of these kinds, and no AC runs are needed for this.

Fast model, additions to version 1. All inputs are first solved in the region around their center line, as in version 1.
  1. Linear estimate of all voltages. The first step of the fast model, which is linear, is evaluated for all 2,000 buses and every input (about 28 microseconds). At the
     buses outside the region, the voltage drops beyond 0.025 p.u. against the base case are added up, and so are the rises beyond 0.025 p.u. An input has a system-wide
     sign if the sum of the drops is above 0.01 p.u. or that of the rises is above 0.05 p.u. (DROP and RISE). This concerns 8% to 21% of the inputs at the design points.
  2. Second solution. Inputs with a system-wide sign, and inputs with any sign of stress in the region (classes 1 to 3), are solved again by the equations of version 1 on
     the whole network (2 to 3 ms). Their measures then come from this second solution. This concerns 10% to 26% of the inputs at the design points.
Classes. An input has the higher one of its two classes, by the solution in the region and by the one on the whole network. The signs of stress are those of version 1
with six changes.
  - The limits of the highest voltage, 0.06 and 0.08 p.u., are counted from the highest voltage of the base case. At the case file, where this is 1.04 p.u., they are the
    limits of version 1.
  - An input has at least class 1 if it took all seven corrections of the fast model and the last one is still above the values at which the model stops after the first one
    (0.002 in the logarithm of the voltage or 0.003 rad). The fast model has then found no solution. The review of the program added this rule (see the design results).
  - A last correction above 0.01 leads to class 3 only together with a voltage below 0.92 p.u., a highest voltage 0.08 p.u. above that of the base case, a second
    correction above 0.055, or a last correction above 0.05, and to class 2 otherwise, since the many units that reach a reactive limit at high voltages also slow down
    the corrections.
  - A voltage below 0.90 p.u. together with a second correction above 0.04 leads to class 3.
  - A largest loading between 98% and 100% of the trip limit leads to class 3, since the AC model may then trip a branch that the fast model keeps in service.
  - The load of the system is no sign any more. In its place, an input has at least class 1 if the sum of the drops in the linear estimate is above 0.5 p.u. or that of
    the rises is above 2 p.u.

Estimator. A repetition draws N = 2,000,000 inputs, and the fast model runs on all of them. Every input then gets its probability r of an AC run.
  - Classes 0 and 1: r = 0.001 and 0.01, as in version 1.
  - Classes 2 and 3: r = min(1, max(r_0, 2 sqrt(p))) with r_0 = 0.05 in class 2 and 0.2 in class 3, where p is the predicted probability of a failure. The score that
    gives p has the form of version 1 (300 boosted trees of depth 3) and was fitted once, to the AC runs of the design at the five design points together. It is stored in
    the file random_accurate_runs_2000_bus_points_score.json and never changes. No first round trains a score, and there is no fit at the operating point.
The AC model runs on each input with its probability r, independently, and a failure that it finds counts 1/r. The estimate is the sum of these weights divided by N. It
has no bias, since the rules for r were set before the inputs were drawn, r is calculated from the input itself (its outages and errors) before the random number that
decides on its AC run is drawn, and r is never zero. This holds whatever the score and the classes are, and errors of both add variance only. (The fast model solves the
inputs in groups and in single precision, so the same input can get a slightly different r in another group. The weight uses the r with which the input was chosen.)
The mean squared error is V = (q E[1/r] - q^2) / N, with the risk q and the mean over the failures. All
AC runs of a repetition are counted. None is made for a system-wide measure.

Stage test, at every operating point of the file
  - Four independent repetitions with 2,000,000 inputs each. They are computed first, with 24,000 timed direct runs among their tasks.
  - Direct sampling with 1,500,000 AC runs.
  - The results 1 to 7 and their intervals, calculated by the function of version 1 (items 3 to 7 of its docstring). In its printed lines, round 1 stands for the AC runs
    of the classes 0 and 1, and round 2 for those of the classes 2 and 3.
The stage practice has the same parts with two repetitions of 200,000 inputs, 2,400 timed runs, and 20,000 direct runs.

Rules for the outcome, set in advance
  1. At each operating point by the rules of version 1. AC runs "above a hundredfold" and processor time "above a tenfold" are answered "yes" if the lower end of the 95%
     interval is above the number, "in part" if only the ratio itself is above it, and "no" otherwise.
  2. "The saving carries over" is answered "yes" if both answers are "yes" at all operating points, "in part" if none of them is "no", and "no" otherwise.
  3. Bias. The sum of the squared differences between the mean of the repetitions and direct sampling, in units of their standard errors, is compared with the chi-square
     distribution at the 1% level, with one degree of freedom for each operating point. The estimator has no bias by its construction, so this test examines the code.
  4. Design runs. The direct runs with the same error as one repetition at each of the operating points and at that of version 1, divided by the AC runs of these
     repetitions and the design runs of both versions, which are counted once. This is a calculation without a rule. The same ratio is also given with the 3,240,000 direct
     runs of the test of version 1 and of its second calculation counted as design runs. They were made for another purpose, but their failures were used for the limits of
     the classes.
Unfavorable results would be a ratio below 100 or an interval that reaches below 100 at any of the points, direct failures in class 0 (one among 900 adds 1.1 to the mean
weight of a failure, which is 1.0 to 1.2 at the design points, and so halves the ratio), a difference from direct sampling in the test for a bias, and a ratio with the
design runs that stays near one or below it. At a risk q, the ratio of the AC runs of any such choice of the runs is at most 1/q, since every failure that is found takes
an AC run (433 at the design point A). So it can fall below 100 where the risk is high. Every operating point of the file is reported, and one that is refused by the rule
on the voltages is named. The results are stated whatever they are. Nothing is changed after the first run of the stage test, and no run is repeated with other seeds. If
an error in the code has to be corrected after it, the correction is stated with the results before and after it.

Settings and design results. All settings and the score were chosen on runs with other seeds at the five design points, about 1,034,000 AC runs in all. These are 300,000
direct runs (100,000 at A, 30,000 at B, 130,000 at C, 40,000 at D) and about 30,000 that were lost at interruptions, 48,000 direct runs with inflated errors, about 43,000
runs for the limits of the classes, for trials that were dropped, and for tests of the code, about 85,000 runs in repetitions and rehearsals with their timed runs, about
121,000 of the stage practice of this program, about 5,000 in its review, about 121,000 of the stage practice of the program before the review, about 121,000 of the stage
practice of the draft before that one and about 13,000 for the failure without a sign that it showed, about 50,000 of an earlier stage practice, which was stopped, and
about 96,000 of the small pass of version 1 at the points A to D. The design of version 1 had taken about 643,000 AC runs. None of these runs is counted in the results of an
operating point, and rule 4 counts all of them.
  - Failures. The direct runs at A, B, C, and D had 231, 21, 85, and 29 failures (risk 2.3e-3, 7.0e-4, 6.5e-4, and 7.3e-4). In version 1, 18, 0, 3, and 1 of them are in
    the classes 0 and 1. Here, all of them are in the classes 2 and 3, and so are all 2,614 direct failures of the test of version 1 at the case file. Some limits were
    set because of single failures among them, so this is no independent result.
  - Inflated errors. Direct runs with 1.5 times the normal numbers of the errors at A (8,000 runs), at the case file, B, C, and D (10,000 runs each) gave 108, 8, 5, 36,
    and 3 failures, as a test for kinds of failures that had not been seen. In the region alone, 73, 1, 1, 25, and 0 of them have no sign or a weak one. All are in class
    3 here.
  - Limits of the system-wide sign. Among 300,000 inputs at A and 400,000 at C, the AC model ran on all inputs that reached class 2 or 3 on the whole network with much
    lower limits (25% and 11% of the inputs were solved there). It found 61 and 14 failures without a clear sign in the region. Their sums of the drops (A) and of the
    rises (C) were at least 0.028 and 4.1 p.u., so the limits were first set to 0.01 and 1 p.u.
  - The limit of the rises after a stage practice. The draft before this program had a limit of 1 p.u. for the rises. Its stage practice (100,000 direct runs) had 108
    direct failures, 107 of them in class 3. One at C (center line 502, lines 502 and 710 out, the fourth kind above) had class 0, since the sum of its rises was 0.145
    p.u. and it was therefore not solved on the whole network, where it has class 3. It counted 1,000, and the ratio of the AC runs at C was 2 (0.5 to 191) with it and
    175 (166 to 185) by the repetitions, which had no such failure. The limit is 0.05 p.u. since then. This is the only difference between the two programs, apart from
    the seeds of the practice. In a sample at C, the lower limit moves 94% of the inputs of class 0 that have class 2 or 3 on the whole network to these classes. The AC
    model ran on 2,480 further inputs at C that the limit moves to class 2 or 3 (of 1,080,000 inputs), and none failed, so the kind is rare. But one such failure among
    the direct failures of a test point halves the ratio. The lower limit costs 0.1% to 6% more AC runs and 0.14 to 0.32 ms more for an input. With it, all 3,088 direct
    failures of the design points are in the classes 2 and 3, which is again no independent result.
  - The review of the program. Before the test, the rules were applied to failures at the case file that the design had not used: 212 of 240,000 new direct runs (second
    calculation of version 1) and 2,504 of the first two design populations of version 1 (AC runs on the inputs with a sign of stress and on a part of the others). The 212
    had the classes 1, 2, 1, and 208 (0 to 3) and the 2,504 the classes 0, 1, 5, and 2,498. The one in class 0 (center line 67, lines 18 and 67 out) counted 1,000, and the
    ratio of the AC runs from the 212 failures alone was 36. For all four failures of the classes 0 and 1, the fast model had taken all seven corrections, and for three of
    them, with the one in class 0, the last correction was still above the values at which it stops. This holds for all but 21 of the 6,876 failures that the three design
    populations and the test of version 1 found, and these 21 have class 2 or 3 by other signs. The rule on the seventh correction was added for this reason. It takes the
    stopping values of version 1, so no number was tuned, but it was chosen with these failures. With it, the 7,088 failures of the case file have the classes 0, 4, 9, and
    7,075 and the mean weight 1.10 (1.23 before), and the 212 alone give the ratio 96. Three of the 212, but only one of the 6,876, have class 1 and count 100. The rule
    costs 0.2% to 2.3% more AC runs (40,000 new inputs at each design point), and 0.01% to 0.04% more of the inputs are solved on the whole network. No other rule of the
    choice and no tree of the score changed.
  - Score. It was fitted to 69,643 AC runs on inputs of the classes 2 and 3, with 10,912 failures. They come from one repetition at the case file and two at each other
    point with 1,000,000 inputs each, from the limits tests at A, C, and D, and from the third design population of version 1 at the case file. Each run had the inverse
    of its probability as its weight, but at most 20.
  - Expected ratios. One repetition with 1,000,000 new inputs was made at each design point, with a draft that differs from this program in one rule for class 3, the one
    with the limits 0.90 and 0.04, and in the limit of the rises. Its failures and the direct failures of the design, to which the score was not fitted, give with the
    rules before the review the ratios of the AC runs 238 (95% interval 231 to 245) at the case file, 151 (147 to 155) at A, 227 (202 to 247) at B, 168 (161 to 175) at C,
    and 303 (285 to 318) at D, and the ratios of the processor times 20, 14, 20, 18, and 27. A repetition with a million inputs has about 4,090, 6,440, 4,060, 5,420, and
    3,170 AC runs, and the fast model needs 0.6 to 1.0 ms for an input on a busy machine. (The numbers of AC runs and the times hold the cost of the lower limit of the
    rises, measured on 60,000 inputs at each point.) The rule with the limits 0.90 and 0.04 was made because of three failures of class 2 that this repetition found at B,
    with the weights 20, 6.6, and 5.5. Without it, the ratio at B is about 152 (92 to 247), so the value above for B is no independent result.
  - A point that the score has not seen. With a score fitted to the other four points only, the failures of the design give the ratios of the AC runs 235 (206 to 255),
    129 (113 to 141), 225 (202 to 242), 113 (83 to 142), and 303 (299 to 307) in the same order. These numbers show what may be lost at a new point. The limits of the
    classes were chosen with all five points in both cases.
  - Probabilities. Smallest probabilities of 0.03 and 0.05 in class 2 and 0.05 to 0.3 in class 3, with factors of the square root from 1 to 2.5, changed the geometric
    mean of the five ratios with a point left out by less than 10%. The values above were chosen because a failure with a strong sign then counts at most 5, also where
    the score does not fit. With 0.002 for class 0, a repetition would have about 20% more AC runs.
  - Dropped. AC power flows of the network without outages at inflated errors, as a source of a system-wide measure, see only a part of the failures at A and cost AC runs
    at every point. A first round of AC runs at the operating point with a fit of further trees did not raise the ratio at A and lowered it at B and C, since it finds too
    few failures. 150 or 600 trees, a ridge of 30, and a score without the place of the center line changed the ratios with a point left out by about 10% at most.

What was known before. No run of the stage test had been made when this script was stored, and neither the design nor the review knew the operating points of the test. They
were chosen and stored before the design began, and it was known only that they lie inside the range above and differ from the design points. The results of version 1 were
known.

Limits. As for version 1: the failures are in effect power flows for which the AC model finds no solution, a collapse is assumed to take all load of the island, the
outage probabilities do not come from data, the network is synthetic, and the processor times belong to two prototypes in Python. The operating points are changes of one
case file and no hours of a day with their own unit commitment. The settings and the score belong to this network, to this distribution of the inputs, and to the range
above. On another network or outside the range they would have to be chosen again. At a low load, a part of the failures are solutions with high voltages that Newton's
method of the AC model misses (see above). The risk there belongs to this AC model, with shunts that stay as they are, and not to a real system, whose operators would
switch shunts. A kind of failure that occurs at a test point but at no design point can get a weight of up to 1,000, as happened to version 1, once to a draft of this
program, and once in its review. The direct failures of the test show such a kind only if it holds more than about 0.1% to 0.3% of the risk (item 6 of version 1).

Seeds (numpy SeedSequence entropies), for the operating points j = 1, 2, ... in the order of the file. Stage test: 20271900 + 10 j + 1 direct runs, + 2 repetitions and
timed runs, + 3 resamples. Stage practice: 29274900 + 10 j + 1 to 3 (29272900 + 10 j and 29271900 + 10 j, + 1 to 3, for the programs before). The design runs used 29273001
to 29273199 and seeds below 10,000, the review seeds below 10,000 and above 777,000, and the second calculation of version 1 the seed 20277777.
"""
import os, sys, json, time, hashlib, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("FIRST_DIR") or HERE)
import numpy as np
from multiprocessing import get_context
from scipy import stats
import random_accurate_runs_2000_bus as X                              # version 1
from random_accurate_runs_2000_bus import F4, FAR, GENERAL, MEASURES, N_GEN, RADIUS, SIGN, SIZES, W

# ------------------------------------------------------------------ preset values (stated in the docstring)
FIRST_SHA = "930ecaa3e50a2317c36578c2c1acaeed82901868c6f43b5c26e09ba429030314"
SCORE_NAME, SCORE_SHA = "random_accurate_runs_2000_bus_points_score.json", "92ae61a1c9b30972d4bfaede642aaccf7b1df554d5794b1f9ea990f7ddc1764a"
V_RANGE = (0.95, 1.08)                                                 # allowed voltages of a base case (p.u.)
# fast model: an input is solved on the whole network if the linear estimate shows a sum of the voltage drops above DROP or of the rises above RISE (p.u.) outside the region, counted from RESERVE at each bus
RESERVE, DROP, RISE, N_WHOLE = 0.025, 0.01, 0.05, 128
# classes: as in version 1, with v_rise (highest voltage above the highest one of the base case) in place of v_max, and with large sums of the linear estimate (drop and rise) in place of the system load
LIMITS = {1: dict(early=0.02, v_min=0.92, v_rise=0.06, loading=0.85, drop=0.5, rise=2.0),
          2: dict(last=0.008, early=0.04, v_min=0.88, v_rise=0.08, loading=0.95),
          3: dict(v_min=0.80)}
LAST = dict(last=0.01, v_min=0.92, v_rise=0.08, early=0.055, high=0.05)      # class 3 by the last correction: above 0.01, and a low voltage, a high one, a second correction above 0.055, or the last one above 0.05
BOTH = dict(v_min=0.90, early=0.04)                                    # class 3 by two clear signs together: a low voltage and a second correction
NEAR = (0.98, 1.0)                                                     # class 3 by the largest loading: the AC model can trip a branch that the fast model keeps in service
R_LOW = np.array([0.001, 0.01])                                        # classes 0 and 1: probability of an AC run
R_NET, C_RATE = np.array([0.05, 0.2]), 2.0                             # classes 2 and 3: smallest probability in each, and factor of the square root of the predicted probability of a failure
FEATURES = X.FEATURES + ("drop", "rise", "v_rise", "whole", "region")  # sums of the drops and rises, highest voltage above that of the base case, solved on the whole network (1 or 0), class by the solution in the region
COL = {x: j for j, x in enumerate(FEATURES)}
N_DIRECT, N_INPUTS = 1500000, 2000000
SIZE = dict(practice=dict(direct=20000, repetitions=2, inputs=200000, timed=(6, 6), seed=29274900),                      # timed: tasks of timed direct runs among the draws and among the AC runs of the repetitions
            test=dict(direct=N_DIRECT, repetitions=4, inputs=N_INPUTS, timed=(60, 60), seed=20271900))
FIRST = dict(same=1573595, runs=7587)                                  # version 1: direct runs with the error of a repetition, and AC runs of a repetition
DESIGN = dict(first=643000, second=1034000)                             # AC runs of the two designs
OTHER = 3240000                                                        # direct runs of the test of version 1 (3,000,000) and of its second calculation (240,000), whose failures were used for the limits of the classes


# ------------------------------------------------------------------ operating point
case_of_file = X.load_case


def load_case():
    """The network of version 1 at the operating point in the environment variable OPERATING_POINT (set by the main program for the processes of a point)."""
    g, p = case_of_file(), json.loads(os.environ["OPERATING_POINT"])
    ren, moves = np.isin(g.fuel, ("wind", "solar")), np.isin(g.fuel, ("ng", "coal")) & g.unit_on & (g.Pg_case > 0)
    demand = g.Pd.sum() - g.Pg_case[ren].sum()
    g.Pd, g.Qd = p["load"] * g.Pd, p["load"] * g.Qd
    g.Pg_case = g.Pg_case * np.where(g.fuel == "wind", p["wind"], np.where(g.fuel == "solar", p["solar"], 1.0))
    change = g.Pd.sum() - g.Pg_case[ren].sum() - demand                # gas and coal units cover it: in proportion to their output if it is negative, to their headroom otherwise
    part = np.where(moves, g.Pg_case if change < 0 else g.Pmax - g.Pg_case, 0.0)
    if abs(change) >= part.sum():
        raise SystemExit(f"operating point {p['name']}: the units in service cannot cover the change")
    g.Pg_case = g.Pg_case + change * part / part.sum()
    return g


# ------------------------------------------------------------------ fast model
class FastModel(X.FastModel):
    """Fast model of version 1. Addition: inputs with any sign of stress in the region, or with changes of the voltages outside it, are solved again on the whole network."""
    network = None

    def outside(self, c, O, far, mL, mS):
        """Linear estimate of all voltages, the first step of the fast model. Returns the sums of the drops and of the rises beyond RESERVE at the buses outside the region that version 1 solves."""
        g, nb, D = self.g, self.g.nb, self.I.D
        size, short = np.array([len(o) for o in O]), (mL - 1) @ self.La - (mS - 1) @ self.Wa
        change = np.concatenate([mL - 1, mS - 1, np.maximum(short, 0)[:, None], np.minimum(short, 0)[:, None]], 1).astype(F4)
        drop, rise = np.full(len(O), 1e3), np.full(len(O), 1e3)
        for m in np.unique(size):
            i_m = np.flatnonzero(size == m)
            for i in np.array_split(i_m, -(-i_m.size // 250)):
                k, L, eye = i.size, np.array([O[j] for j in i]).reshape(i.size, m), np.eye(4 * m)
                f, t = self.f1[L], self.t1[L]
                R, C = (np.stack(a, 2).reshape(k, 4 * m) for a in ((f, t, f + nb, t + nb), (f, f + nb, t, t + nb)))
                A = eye - (self.Db[L] @ self.Z[C[:, :, None], R[:, None, :]].transpose(0, 2, 1).reshape(k, m, 4, 4 * m)).reshape(k, 4 * m, 4 * m)
                A[np.abs(np.linalg.det(A)) < 1e-9] += 1e-4 * eye
                x = (change[i, None] @ self.X0[:, R].transpose(1, 0, 2)).reshape(k, m, 4, 1)
                try:
                    flow = np.linalg.solve(A, (self.S0[L] + (self.Db[L] @ x)[..., 0]).reshape(k, 4 * m, 1))[..., 0]
                except np.linalg.LinAlgError:                              # these inputs are solved on the whole network
                    continue
                y = change[i] @ self.X0[:, nb:2 * nb] + (np.clip(flow, -1e3, 1e3).astype(F4)[:, None] @ self.Z[C, nb:2 * nb])[:, 0]
                y = self.V0 * np.expm1(np.clip(y, -1.2, 1.2)) * (np.minimum(D[g.f[c[i]]], D[g.t[c[i]]]) > RADIUS[far[i], None])
                drop[i], rise[i] = np.maximum(-y - RESERVE, 0).sum(1), np.maximum(y - RESERVE, 0).sum(1)
        bad = ~np.isfinite(drop + rise)
        drop[bad] = rise[bad] = 1e3
        return drop, rise

    def run(self, c, O, z):
        """FEATURES of the inputs. Version 1 solves all inputs in their regions. Those with a sign of stress there, or with a system-wide sign, are then solved on the whole network, and an input has the higher one of its two classes."""
        O, (mL, mS), nf = [np.asarray(o, int) for o in O], self.I.factors(z), len(X.FEATURES)
        size = np.array([len(o) for o in O])
        far = np.searchsorted(FAR, np.maximum.reduceat(self.I.far[np.repeat(c, size), np.concatenate(O)], np.r_[0, np.cumsum(size)[:-1]]))
        Y = np.zeros((len(O), len(FEATURES)), F4)
        Y[:, :nf] = super().run(c, O, z)
        Y[:, COL["v_rise"]] = Y[:, COL["v_max"]] - self.V0.max()
        Y[:, COL["region"]] = classes(Y)
        Y[:, COL["drop"]], Y[:, COL["rise"]] = self.outside(c, O, far, mL, mS)
        i = np.flatnonzero((size <= SIZES[-1][1]) & ((Y[:, COL["region"]] > 0) | (Y[:, COL["drop"]] > DROP) | (Y[:, COL["rise"]] > RISE)))      # more branches out than the fast model can represent: class 3, as in version 1
        if i.size:
            Y[i, :nf] = self.run_whole(c[i], [O[j] for j in i], mL[i], mS[i])
            Y[i, COL["v_rise"]], Y[i, COL["whole"]] = Y[i, COL["v_max"]] - self.V0.max(), 1
        return Y

    def run_whole(self, c, O, mL, mS):
        """Features of version 1 from the whole network, one region for all center lines (compare run of version 1)."""
        if self.network is None:
            self.network = self.region(int(c[0]), int(self.I.D.max()))
        g, n, ng, jv, jt, bus, i = self.g, len(O), len(GENERAL), MEASURES.index("dv"), MEASURES.index("dt"), self.g.f[c], np.arange(len(O))
        Y = np.zeros((n, len(X.FEATURES)), F4)
        for j, o in enumerate(O):
            p, q = np.abs(self.S0[o, 0]), np.abs(self.S0[o, 1])
            Y[j, :4] = len(o), p.sum(), q.sum(), p.max()
        Y[:, 4:ng - 2] = np.stack([mL @ self.La / self.La.sum(), mL[i, g.area[bus]], mS[i, g.area[bus]], self.V0[bus], g.kv[bus], g.area[bus]], 1)
        todo = np.argsort([len(o) for o in O], kind="stable")
        for gen in range(N_GEN):
            again = []
            for a in range(0, todo.size, N_WHOLE):
                j = todo[a:a + N_WHOLE]
                load, y = self.safe(self.network, [O[k] for k in j], mL[j], mS[j])
                Y[j, ng:] = y if gen == 0 else SIGN * np.maximum(SIGN * Y[j, ng:], SIGN * y)
                trip = load > 1
                for k in np.flatnonzero(trip.any(1) & (y[:, jv] < 0.02) & (y[:, jt] < 0.05)):
                    O[j[k]] = np.union1d(O[j[k]], self.network["br"][trip[k]])
                    Y[j[k], ng - 2] += 1; Y[j[k], ng - 1] += trip[k].sum()
                    if len(O[j[k]]) <= SIZES[-1][1]:
                        again.append(j[k])
            if not again:
                break
            todo = np.array(sorted(again))
        return Y


# ------------------------------------------------------------------ classes, score, and probability of an AC run
def classes(Y):
    """Class of every input: the higher one by the last solution and by the solution in the region."""
    x = {name: Y[:, COL[name]] for name in ("v_min", "v_rise", "loading", "drop", "rise")}
    x.update(last=np.maximum(Y[:, COL["dv"]], Y[:, COL["dt"]]), early=np.maximum(Y[:, COL["dv3"]], Y[:, COL["dt3"]]))
    s = np.zeros(len(Y), np.int8)
    s[(Y[:, COL["n_corr"]] >= X.N_CORR) & ((Y[:, COL["dv"]] > X.STOP_1[0]) | (Y[:, COL["dt"]] > X.STOP_1[1]))] = 1      # no convergence: all corrections used, and the last one above the values at which the fast model stops after the first one
    for k in sorted(LIMITS):
        for name, limit in LIMITS[k].items():
            s[x[name] < limit if name == "v_min" else x[name] > limit] = k
    s[(x["last"] > LAST["last"]) & ((x["v_min"] < LAST["v_min"]) | (x["v_rise"] > LAST["v_rise"]) | (x["early"] > LAST["early"]) | (x["last"] > LAST["high"]))] = 3
    s[(x["v_min"] < BOTH["v_min"]) & (x["early"] > BOTH["early"])] = 3
    s[(x["loading"] > NEAR[0]) & (x["loading"] <= NEAR[1])] = 3
    return np.maximum(s, Y[:, COL["region"]].astype(np.int8))


def read_score(path):
    """Trees of the score in the form of version 1, with the probabilities from which they start."""
    a = json.load(open(path))
    return dict(edges=[np.array(e, F4) for e in a["edges"]], trees=[([tuple(x) for x in t["cuts"]], np.array(t["values"])) for t in a["trees"]], start=np.array(a["start"]))


SCORE = None                                                           # set by start_worker


def probability(Y, s):
    """Probability of an AC run for inputs with the features Y and the classes s."""
    r, i = R_LOW[np.minimum(s, 1)], np.flatnonzero(s > 1)
    if i.size:
        f = np.log(SCORE["start"] / (1 - SCORE["start"]))[s[i]]
        r[i] = np.minimum(1.0, np.maximum(R_NET[s[i] - 2], C_RATE * np.sqrt(X.predict(SCORE, Y[i], f))))
    return r


# ------------------------------------------------------------------ repetitions
def start_worker():
    global SCORE
    first_start()
    t0 = time.process_time()
    SCORE = read_score(os.environ["SCORE_FILE"])
    W.setup["ac"] += time.process_time() - t0


def draw_task(a):
    """Inputs of one block of center lines of repetition k: fast model, classes, probabilities, and the random choice of the AC runs. Returns the inputs that were chosen."""
    seed, k, b, lines, count = a
    F, t0 = X.fast(), time.process_time()
    rng, O, z = np.random.default_rng([*seed, k, 1, b]), [], []
    for c, m in zip(lines, count):
        o, x = W.I.draw_center(rng, c, m)
        O += o; z.append(x)
    c, z = np.repeat(lines, count), np.concatenate(z)
    t1 = time.process_time()
    Y = F.run(c, O, z)
    t2 = time.process_time()
    s = classes(Y)
    r = probability(Y, s)
    i = np.flatnonzero(np.random.default_rng([*seed, k, 2, b]).random(s.size) < r)
    return (k, b), dict(n=s.size, count=np.bincount(s, minlength=4), whole=int(Y[:, COL["whole"]].sum()), expected=r.sum(), c=c[i], O=[O[j] for j in i], z=z[i], X=Y[i], s=s[i], r=r[i]), (t1 - t0, t2 - t1, time.process_time() - t2)


def repetitions(pool, out, K, N, n_timed, seed, say):
    """K independent repetitions with N inputs each, as in version 1, but with one round of AC runs and without a fit."""
    t0, path, lines = time.time(), lambda what, k: os.path.join(out, f"{what}_{k:02d}.pkl"), W.I.lines
    block, timer = np.array_split(np.arange(lines.size), X.N_DRAW), []

    def go(tasks, part, each):
        """Runs the tasks with timed direct runs among them and stores the times of the latter."""
        sec = []
        for what, r, setup in pool.imap_unordered(X.do, X.mixed(tasks, [("direct", ([*seed, 10 ** 6, part], i, X.N_TASK)) for i in range(n_timed[part])]) if tasks else []):
            timer.append(setup)
            if what == "direct":
                sec.append((r[0], r[1]["n"], r[1]["sec"]))
            else:
                each(*r)
        if tasks:
            X.store(path("timed", part), (X.stored(path("timed", part)) if os.path.exists(path("timed", part)) else []) + sec)

    # inputs, fast model, and choice of the AC runs
    parts = {k: {} for k in range(K) if not os.path.exists(path("inputs", k))}
    count = {k: np.random.default_rng([*seed, k, 0]).multinomial(N, np.full(lines.size, 1 / lines.size)) for k in parts}

    def drawn(key, r, sec):
        k, b = key
        parts[k][b] = (r, sec)
        if len(parts[k]) == len(block):
            a = [parts[k][j][0] for j in range(len(block))]
            x = dict(O=[o for y in a for o in y["O"]], **{j: sum(y[j] for y in a) for j in ("n", "count", "whole", "expected")}, **{j: np.concatenate([y[j] for y in a]) for j in ("c", "z", "X", "s", "r")})
            x["sec"] = dict(zip(("draw", "fast", "class"), np.sum([parts[k][j][1] for j in range(len(block))], 0)))
            X.store(path("inputs", k), x)
            parts[k] = None
            say(f"  repetition {k + 1}: {x['n']} inputs, by class {x['count'].tolist()}, {x['whole']} solved on the whole network; {len(x['r'])} AC runs chosen; fast model {1e6 * x['sec']['fast'] / x['n']:.0f} microseconds for an input; {time.time() - t0:.0f} s")

    go([("draw", (seed, k, b, lines[block[b]], count[k][block[b]])) for k in parts for b in range(len(block))], 0, drawn)
    if not os.path.exists(path("setup", 0)):                               # processor time of the set-up of the workers
        setups = {s["pid"]: s for s in timer if "fast" in s}
        if not setups:
            X.fast(); setups[0] = W.setup
        X.store(path("setup", 0), list(setups.values()))

    # AC runs
    chosen = {k: X.stored(path("inputs", k)) for k in range(K) if not os.path.exists(path("runs", k))}
    result = {k: {x: np.zeros(len(a["r"]), t) for x, t in (("y", bool), ("how", np.int8), ("gen", np.int8), ("sec", float))} for k, a in chosen.items()}

    def ran(key, *values):
        k, j = key
        for x, v in zip(("y", "how", "gen", "sec"), values):
            result[k][x][j] = v

    go([("ac", ((k, j), [a["O"][q] for q in j], a["z"][j])) for k, a in chosen.items() for j in np.array_split(np.random.default_rng([*seed, k, 3]).permutation(len(a["r"])), X.N_AC) if j.size], 1, ran)
    for k, x in result.items():
        X.store(path("runs", k), x)
        say(f"  repetition {k + 1}: {x['y'].size} AC runs, {int(x['y'].sum())} failures; {time.time() - t0:.0f} s")
    timed_runs = [x for part in range(2) if os.path.exists(path("timed", part)) for x in X.stored(path("timed", part))]
    return [dict(inputs=X.stored(path("inputs", k)), runs=X.stored(path("runs", k))) for k in range(K)], timed_runs, X.stored(path("setup", 0))


# ------------------------------------------------------------------ analysis: analysis() of version 1 with these two functions
def failure_weights(rep, s, Y):
    """Weight of a failure with the class s and the features Y in the estimate, the same in every repetition."""
    return 1 / probability(Y, s)


def summary(rep, setup):
    """Estimate of a repetition, its own estimate of the squared error, AC runs, failures found, and processor times. The classes 0 and 1 stand in the place of round 1 of version 1, and the classes 2 and 3 in that of round 2."""
    a, b = rep["inputs"], rep["runs"]
    w, n, low, sec = 1 / a["r"][b["y"]], a["n"], a["s"] < 2, a["sec"]
    q = w.sum() / n
    sec = dict(setup=setup, draw=sec["draw"], fast=sec["fast"], choice=sec["class"], ac=b["sec"].sum())
    number = lambda i: np.array([np.bincount(a["s"][i & j], minlength=4) for j in (low, ~low)])
    return dict(q=q, v=((w ** 2).sum() / n - q * q) / n, runs=len(a["r"]) + 1, found=number(b["y"]), made=number(np.ones(len(low), bool)), sec=sec, time=sum(sec.values()), count=a["count"])


first_start = X.start_worker
X.load_case, X.FastModel, X.classes, X.start_worker, X.failure_weights, X.summary = load_case, FastModel, classes, start_worker, failure_weights, summary      # in every process, since the processes import this file
X.TASKS["draw"] = draw_task


# ------------------------------------------------------------------ main program
def point(p, j, P, procs, out, say):
    """All results of one operating point, as in the main program of version 1."""
    os.environ["OPERATING_POINT"] = json.dumps(p)
    os.makedirs(out, exist_ok=True)
    W.F, t0, seed = None, time.time(), P["seed"] + 10 * j
    X.start_worker()
    g, s = W.g, W.state
    say(f"== operating point {p['name']}: load {p['load']}, wind {p['wind']}, solar {p['solar']} of the case file; load {g.base * g.Pd.sum():.0f} MW, gas and coal units {g.base * W.start.Pg[np.isin(g.fuel, ('ng', 'coal'))].sum():.0f} MW, "
        f"wind and solar units {g.base * W.I.Ps.sum():.0f} MW")
    say(f"base case: largest loading {X.largest_loading(g, s):.3f} of the trip limit, voltages {s.V.min():.3f} to {s.V.max():.3f} p.u., {int((s.q != 0).sum())} of {int(g.isreg.sum())} regulated buses at a reactive limit")
    if s.V.min() < V_RANGE[0] or s.V.max() > V_RANGE[1]:
        say(f"operating point {p['name']} is refused: voltages outside {V_RANGE[0]} to {V_RANGE[1]} p.u.")
        return None
    with get_context("spawn").Pool(procs, initializer=start_worker) as pool:
        reps, timed, setups = repetitions(pool, out, P["repetitions"], P["inputs"], P["timed"], [seed + 2], say)
        D = X.direct_stage(pool, out, P["direct"], [seed + 1], say)
        order = np.argsort(D["c"], kind="stable")
        F = np.zeros((len(order), len(FEATURES)), F4)
        for _, (k, x), _ in pool.imap_unordered(X.do, [("features", (k, D["c"][k], [D["O"][i] for i in k], D["z"][k])) for k in np.array_split(order, max(1, len(order) // 20)) if k.size]):
            F[k] = x
    lines = [f"operating point {json.dumps(p)}"]

    def both(text):
        say(text); lines.append(text)

    r = X.analysis(D, reps, timed, setups, F, seed + 3, X.N_BOOT, both)
    r["whole"] = np.mean([x["inputs"]["whole"] for x in reps]) / P["inputs"]
    both(f"Inputs solved on the whole network: {100 * r['whole']:.1f}%. AC runs for the system-wide measure: none")
    X.store(os.path.join(out, "results.pkl"), dict(r, X=F))
    open(os.path.join(out, "results.txt"), "w").write("\n".join(lines) + "\n")
    say(f"operating point {p['name']}: {time.time() - t0:.0f} s")
    return r


def answer(r, limit):
    return "yes" if r[1] > limit else "in part" if r[0] > limit else "no"


def conclude(points, R, refused=0):
    """Lines of the summary over all points that were not refused."""
    lines = ["Operating point (load, wind, solar): risk, direct failures (by class); AC runs of a repetition, AC runs for the system-wide measure, inputs solved on the whole network; ratio of the AC runs (95% interval); ratio of the processor times "
             "(95% interval); coefficient of variation; difference from direct sampling (z); above a hundredfold, above a tenfold"]
    for p, r in zip(points, R):
        lines.append(f"  {p['name']} ({p['load']}, {p['wind']}, {p['solar']}): {r['q']:.2e}, {r['kD']} {r['classes'].tolist()}; {r['runs'].mean():.0f}, 0, {100 * r['whole']:.1f}%; {r['ratio'][0]:.0f} ({r['ratio'][1]:.0f} to {r['ratio'][2]:.0f}); "
                     f"{r['ratio_t'][0]:.1f} ({r['ratio_t'][1]:.1f} to {r['ratio_t'][2]:.1f}); {100 * np.sqrt(r['V'].mean()) / r['q']:.1f}%; {100 * (r['est'].mean() / r['q'] - 1):+.1f}% ({r['z']:+.2f}); {answer(r['ratio'], 100)}, {answer(r['ratio_t'], 10)}")
    a, t, n = [r["ratio"][0] for r in R], [r["ratio_t"][0] for r in R], len(R)
    lines.append(f"Ratio of the AC runs: smallest {min(a):.0f}, largest {max(a):.0f}. Ratio of the processor times: smallest {min(t):.1f}, largest {max(t):.1f}")
    A = [answer(r[k], limit) for r in R for k, limit in (("ratio", 100), ("ratio_t", 10))]
    lines.append(f"The saving carries over to all {n} operating points{' that were not refused' if refused else ''}: {'yes' if set(A) == {'yes'} else 'in part' if 'no' not in A else 'no'}")
    chi = sum(r["z"] ** 2 for r in R)
    lines.append(f"Bias, all operating points together: chi-square {chi:.2f} with {n} degrees of freedom, p = {stats.chi2.sf(chi, n):.3f}; a difference at the 1% level: {'yes' if stats.chi2.sf(chi, n) < 0.01 else 'no'}")
    same, runs = sum(r["same"] for r in R) + FIRST["same"], sum(r["runs"].mean() for r in R) + FIRST["runs"]
    lines.append(f"With the design runs counted once ({DESIGN['first']} of version 1 and {DESIGN['second']} of version 2), one repetition at each of the {n} operating points and at that of version 1: {same:.0f} direct runs against "
                 f"{runs + sum(DESIGN.values()):.0f} AC runs, {same / (runs + sum(DESIGN.values())):.1f} times fewer (without the design runs {same / runs:.0f} times fewer)")
    lines.append(f"With the {OTHER} direct runs of the test of version 1 and of its second calculation counted as design runs as well, since their failures were used for the limits of the classes: {same / (runs + sum(DESIGN.values()) + OTHER):.1f} times fewer")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=SIZE, required=True)
    ap.add_argument("--points", required=True)
    ap.add_argument("--procs", type=int, default=28)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sha = lambda path: hashlib.sha256(open(path, "rb").read()).hexdigest()
    if sha(X.__file__) != FIRST_SHA:
        raise SystemExit("random_accurate_runs_2000_bus.py is not version 1")
    os.environ["SCORE_FILE"] = os.path.join(HERE, SCORE_NAME)
    if sha(os.environ["SCORE_FILE"]) != SCORE_SHA:
        raise SystemExit(f"{SCORE_NAME} is not the score of this program")
    points = json.load(open(a.points))
    out = os.path.abspath(a.out or os.path.join(X.HERE, "build", "random_accurate_runs_2000_bus_points", a.stage))
    os.makedirs(out, exist_ok=True)
    mark, program = os.path.join(out, "program.txt"), [sha(os.path.abspath(__file__)), a.stage, sha(a.points)]
    if os.path.exists(mark) and open(mark).read().split() != program:
        raise SystemExit(f"{out} holds results of another stage, of other operating points, or of another version of this program")
    open(mark, "w").write(" ".join(program) + "\n")
    log = open(os.path.join(out, "progress.txt"), "a")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n"); log.flush()

    say(f"{time.strftime('%Y-%m-%d %H:%M')}, stage {a.stage}, {a.procs} processes, program {program[0]}, operating points {program[2]}")
    R = [point(p, j, SIZE[a.stage], a.procs, os.path.join(out, f"point_{j}"), say) for j, p in enumerate(points, 1)]
    refused = [p["name"] for p, r in zip(points, R) if r is None]
    lines = [f"stage {a.stage}, program {program[0]}, operating points {program[2]}"] + (conclude([p for p, r in zip(points, R) if r is not None], [r for r in R if r is not None], len(refused)) if len(refused) < len(points) else [])
    if refused:
        lines.append(f"Operating points refused by the rule on the voltages: {', '.join(refused)}")
    for t in lines:
        say(t)
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
