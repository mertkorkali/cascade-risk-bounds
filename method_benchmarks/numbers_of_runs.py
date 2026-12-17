#!/usr/bin/env python3
"""Projected numbers of accurate runs and core-hours for checking one action with the anytime-valid sequence and its
variance safeguard, whose number of runs grows with log(4/delta). Arithmetic only; no simulation.
Run: python3 -I method_benchmarks/numbers_of_runs.py

Inputs (assumptions and projections, not measurements):
  - a 10% CoV at p_F = 1e-4 by multifidelity SuS takes about 3.3e4 model evaluations, 5% of them sent to an accurate
    model, at an assumed 11 s per accurate run (about 5 single-core hours; see surrogate_bias_and_cost.py);
  - the relative half-width of the sequence is w_n = sqrt(2 v log(4/delta) / n) (the log log n term omitted), so for a
    fixed v the runs for half-width w are n_w = 2 v log(4/delta) / w^2, while a CoV c needs n_c = v / c^2;
  - the check covers one action at confidence 0.95 (delta = 0.05) with a 20% relative half-width;
  - without structure, an upper bound U needs n >= log(1/delta)/U runs when no failure is observed;
  - the last line of the first part takes 512 core-hours as the total computing time, an arbitrary example.
This last line gives the longest accurate run, in seconds, at which this time covers the risk curves of 24
hours and the verification of two actions (search runs not counted). Each second of this run time costs about 11 core-hours for the
24 curves at a 10% CoV (24 x acc_cov / 3,600) and per_action core-hours for each action; the sum is multiplied by 4.1,
a preset factor for a joint 24-hour half-width of 20%. This part assumes that the fast model misses no failure.

The second part (December 12, 2026) adds the failures that the fast model misses.
  - A share chi of the risk p lies where the fast model shows no sign of a failure. Only random checks by the accurate model
    find these failures. With n_o such checks their relative variance is chi / (n_o p), as for direct sampling of this part.
  - The other samples give the relative variance A / n for n accurate runs, with A = acc_cov x 0.01 from the first part.
  - For a relative variance v in all, the split with the fewest accurate runs needs (sqrt(f A) + sqrt(chi / p))^2 / v of them.
    Here f is the factor by which the variance of 20 pilot repetitions is raised when it is declared (1.878, as in
    stratified_sampling_day.py), or 1 if the variance is known.
  - Since the term of the missed failures alone needs chi / (p v) runs and direct sampling needs 1 / (p v), the gain over
    direct sampling in accurate runs is below 1 / chi.
  - A bound with relative half-width w at a given level needs v = w^2 / (2 log(4 / level)), log log n term omitted.
  - A day has 24 bounds at level 0.025 / 24 each and, at every hour, up to two checks of an action with 8 rungs each, the first
    at 0.025 / 48 and the second at 0.025 / 96 for all rungs together.
  - Direct sampling with an exact binomial bound is compared at the same half-width and level. Its count assumes that the
    number of failures equals its mean.

The third part (December 12, 2026, written after the results of random_accurate_runs.py were read) repeats the counts for one action and for a
day with the gain that random routing had in the AC model.
  - On the test day the routed estimator needs 3.353e5 AC runs for a 10% CoV at each of 23 hours, 14,580 an hour. Failures with a low score
    are part of this number, so no separate share of missed failures is added.
  - The counts hold if the same gain is reached in a more detailed accurate model, which has not been tested.
"""
import math
from scipy import stats                    # exact binomial bound, for the comparison with direct sampling only

DELTA = 0.05
P = 1e-4
EVALS, SHARE, T_ACC = 3.3e4, 0.05, 11.0
COV, HW = 0.10, 0.20

acc_cov = EVALS * SHARE                                   # accurate runs for a 10% CoV
factor = 2 * math.log(4 / DELTA) / HW**2 * COV**2         # n_w / n_c at the same v
factor_plain = 2 * math.log(2 / DELTA) / HW**2 * COV**2     # the same without the safeguard, at log(2/delta)
acc_check = acc_cov * factor
floor = math.log(1 / DELTA) / P

print(f"accurate runs for a 10% CoV: {acc_cov:,.0f} ({acc_cov * T_ACC / 3600:.2f} core-hours at {T_ACC:.0f} s)")
print(f"factor for a 20% anytime-valid half-width: log(4/delta)/2 = {factor:.3f} (without the safeguard, "
      f"log(2/delta)/2 = {factor_plain:.3f})")
print(f"accurate runs for the check: {acc_check:,.0f} (without the safeguard: {acc_cov * factor_plain:,.0f}); "
      f"{acc_check * T_ACC / 3600:.1f} core-hours at {T_ACC:.0f} s; {acc_check / 3600:.2f} core-hours per second of an accurate run")
print(f"floor without structure: log(1/delta)/p = {floor:,.0f} runs; ratio to the check {floor / acc_check:.1f}")
for J in (4, 8, 16):
    print(f"CVaR ladder of J = {J} rungs at delta/J each, similar relative variances: "
          f"x{math.log(4 * J / DELTA) / math.log(4 / DELTA):.2f}")
per_action = acc_check / 3600
print(f"longest accurate run for 512 core-hours (an arbitrary example): 512 / (4.1 x (11 + 2 x {per_action:.2f})) = "
      f"{512 / (4.1 * (11 + 2 * per_action)):.1f} s (without the safeguard: 512 / (4 x (11 + 2 x 0.8)) = "
      f"{512 / (4 * (11 + 2 * 0.8)):.1f} s)")

# ---- second part: failures that the fast model misses
CHI, F_PILOT, J, LEVEL = 1e-3, 1.878, 8, 0.025
A = acc_cov * COV**2


def runs(v, chi, f=1.0):
    return (math.sqrt(f * A) + math.sqrt(chi / P))**2 / v


def var_for(level, w=HW):
    return w**2 / (2 * math.log(4 / level))


print("-" * 60)
print(f"accurate runs for a 10% CoV by the miss share chi (direct sampling: {1 / (P * COV**2):,.0f}):")
for chi in (0.0, 1e-4, 4e-4, 1e-3, 3.5e-3, 1.1e-2):
    n = runs(COV**2, chi)
    print(f"  chi {chi:7.1e}: {n:7,.0f} ({n / acc_cov:5.2f} times as many as without missed failures), gain over direct sampling "
          f"{1 / (P * COV**2) / n:4.0f}" + (f", limit 1/chi {1 / chi:,.0f}" if chi else ""))
check = runs(var_for(DELTA / J), CHI)
print(f"CVaR check of one action, {J} rungs at {DELTA}/{J}, known variance: {runs(var_for(DELTA / J), 0.0):,.0f} runs without missed failures, "
      f"{check:,.0f} at chi = {CHI:g} ({check * T_ACC / 3600:.0f} core-hours at {T_ACC:.0f} s)")


def direct(level, w=HW):
    n = 1e4
    while stats.beta.ppf(1 - level, n * P + 1, n * (1 - P)) / P > 1 + w:
        n *= 1.005
    return n


print(f"  direct sampling with an exact bound {100 * HW:.0f}% above a risk of {P:g}: {direct(DELTA):.2e} runs at level {DELTA}, "
      f"{direct(DELTA / J):.2e} at {DELTA}/{J}")
bounds = 24 * runs(var_for(LEVEL / 24), CHI, F_PILOT)
checks = 24 * (runs(var_for(LEVEL / 48 / J), CHI, F_PILOT) + runs(var_for(LEVEL / 96 / J), CHI, F_PILOT))
print(f"one day at chi = {CHI:g} with declared variances (factor {F_PILOT}): 24 joint bounds {bounds:.2e} runs, two checks at every hour "
      f"{checks:.2e}, together {bounds + checks:.2e}")
same = 24 * (direct(LEVEL / 24) + direct(LEVEL / 48 / J) + direct(LEVEL / 96 / J))
print(f"  direct sampling with exact bounds of the same width and levels: {same:.2e} runs, {same / (bounds + checks):.0f} times as many")
for t in (4.0, T_ACC):
    ch = (bounds + checks) * t / 3600
    print(f"  at {t:.0f} s a run: {ch:,.0f} core-hours (bounds alone {bounds * t / 3600:,.0f} core-hours)")

# ---- third part: the gain of random routing in the AC model
A = 3.353e5 / 23 * COV**2
print("-" * 60)
print(f"accurate runs for a 10% CoV at one hour with the gain of random_accurate_runs.py: {A / COV**2:,.0f}")
one = runs(var_for(DELTA / J), 0.0, F_PILOT)
print(f"CVaR check of one action, {J} rungs at {DELTA}/{J}: {runs(var_for(DELTA / J), 0.0):,.0f} runs at a known variance, {one:,.0f} with a declared one "
      f"(factor {F_PILOT}); direct sampling {direct(DELTA / J):.2e}, {direct(DELTA / J) / one:.0f} times as many")
bounds = 24 * runs(var_for(LEVEL / 24), 0.0, F_PILOT)
checks = 24 * (runs(var_for(LEVEL / 48 / J), 0.0, F_PILOT) + runs(var_for(LEVEL / 96 / J), 0.0, F_PILOT))
ch = (bounds + checks) * T_ACC / 3600
print(f"one day with declared variances: 24 joint bounds {bounds:.2e} runs, two checks at every hour {checks:.2e}, together {bounds + checks:.2e}; "
      f"{ch:,.0f} core-hours at {T_ACC:.0f} s a run; direct sampling {same:.2e} runs")
