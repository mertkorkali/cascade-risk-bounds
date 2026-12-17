#!/usr/bin/env python3
"""Coverage of the anytime-valid sequence when its repetitions rarely reach one failure mode, so that a pilot often
declares too small a variance for the same reason that the estimate is too low (numerical illustration on synthetic
repetitions with a known answer; not a power-grid result).

Run from the repository folder:
  python3 -I method_benchmarks/rare_failure_mode.py [--procs 29]
      the archived run (about one minute with 29 processes, about six with one)
  python3 -I method_benchmarks/rare_failure_mode.py --fresh
      the same, ignoring the stored cases of an earlier run
  python3 -I method_benchmarks/rare_failure_mode.py --quick --procs 6
      a test of the code with other seeds and 200 sequences for each case; it writes only to
      build/rare_failure_mode_quick/, and its numbers are not results
numpy and scipy only. The archived run writes tables/method_benchmarks/e_missed_*.dat and the raw arrays in
build/rare_failure_mode/, and prints every number. A rerun reads the finished cases from that folder.

Preset on December 12, 2026, before any archived run of this script. The benchmark, the sequence, the safeguard, the
pilot of 20 repetitions, the inflation factor 1.878, the stopping rule, and the seeds 20261018, 45001, and 45002 are
those of variance_safeguard.py, whose results were known. The shares b, the probabilities rho, the numbers of sequences
and repetitions, and the main outputs were set before any test of this script. Nothing was tuned: after the quick test
no value was changed, and only the descriptive outputs for the sequences whose pilot missed the mode (their median
stopping time and the reference that counts the pilot) were added, since the quick test showed that the median over all
sequences mixes early and late stops. A review of the code, and the check of its findings, then simulated
the eight cases with other seeds, so approximate results were known before the archived run. This changed no preset, no
seed, and no earlier estimate. It added outputs, namely the Student-t interval after the same repetitions, the false
acceptances among the sequences that stop, and their split by whether mode B had been reached, and it replaced a
printed threshold of rho, which described the reference probability and not the method, with that of the pilot alone.

Purpose and expectation. The benchmark of variance_safeguard.py includes a sequence whose variance is under-declared by a
uniform factor. Here the variance is under-declared since the sampler rarely reaches one failure
mode. The sequence with a pilot's variance is expected to fail when rho is small, with or without its safeguard: if
neither the pilot nor the sequence has reached the mode, every repetition follows the law of an estimator of the other
mode alone, and nothing in the data shows that a mode is missing. After a pilot that missed the mode, the declared
variance is too small, so a false acceptance is also possible once the sequence has reached the mode. The purpose of
this script is to show where the sequence fails, not to show that the method avoids it.

Repetitions. Z_i = A_i + B_i, independent over i, with E[Z_i] = p_F = 1e-4 and A_i independent of B_i.
  Mode A holds the share 1 - b of p_F, and every repetition estimates it: A_i = (1 - b) Y_i, where Y_i is a repetition
  of variance_safeguard.py, the mean of N = 50 weighted failure indicators under a defensive mixture (c0 = 0.1), with
  E[Y_i] = p_F and relative variance v_A = 0.0953.
  Mode B holds the share b of p_F, and a repetition reaches it with probability rho: B_i = b p_F / rho if it does, and
  B_i = 0 otherwise, so Z_i stays unbiased.
  The true relative variance is v = Var(Z_i)/p_F^2 = (1 - b)^2 v_A + b^2 (1 - rho)/rho.
Cases: b = 0.25 (the main case) and 0.1, each with rho = 0.3, 0.1, 0.03, and 0.01, so eight cases, numbered c = 0 to 7
in this order. Each case has R = 2,000 sequences of 400 repetitions.

Declared variance v_d of each sequence.
  pilot  v_d = k v_hat, where v_hat is the squared sample coefficient of variation (ddof = 1) of a pilot of 20
         repetitions drawn from the law of the case, so a pilot misses mode B with probability (1 - rho)^20, and
         k = 1.878 is the inflation factor of panel (e) of the summary figure (README.md), the 95th percentile of
         v_A/v_hat over 100,000 pilots of the benchmark without mode B, recomputed here from its seed. The pilot is not
         counted in n.
  true   v_d = v, which allows for mode B, as a comparison. It would not be known in practice.

Sequence and safeguard, those of variance_safeguard.py, unchanged (delta = 0.05). After repetition n a candidate p is
retained if |S_n(p)| < n c_b^2/2 + log(4/delta), with S_n(p) the sum over i <= n of psi(c_b (Z_i/p - 1)/sqrt(v_d)),
psi(x) = sign(x) log(1 + |x| + x^2/2), and c_b = sqrt(2 log(4/delta)/100). The candidates are 1,600 values, log-spaced
from 0.02 p_F to 50 p_F. The safeguard is the e-process K_j(p) = prod_{i<=j} (1 + lam_i(p) (x_i(p) - 1)) on
x_j(p) = (Z_2j - Z_2j-1)^2/(2 v_d p^2), with the bet lam_i(p) = clip((m - 1)/(s2 + (m - 1)^2), 0, 0.8) from the mean m
and variance s2 of one prior pseudo-observation (value 1, second moment 2) and the past pairs, and it removes a
candidate for good once K(p) reaches 2/delta. Without the safeguard, the Catoni tests run at the same level.
Since the bets are tuned to 100 repetitions, the relative half-width tends to c_b sqrt(v_d)/2 to first order as n grows,
and to somewhat more when rho is small. A sequence with v_d above about 1.8 therefore almost never reaches the 20% of
the stopping rule and counts as not stopped; with the safeguard, a few such sequences stop once it has removed their
smaller candidates.
Comparison: the two-sided 95% Student-t interval, which is not valid at a data-dependent stop and needs no declared
variance. It reaches its own 20% stop after far fewer repetitions than the anytime-valid sequence, so a difference
between the two at their own stops may come from the number of repetitions alone. It is therefore also evaluated on the
same sequences after the n repetitions at which the anytime-valid sequence stops, without and with the 20 repetitions
of the pilot. The widths then differ. While mode B is unseen, the Student-t interval after 50 repetitions has a relative
half-width of about 9%, so it usually excludes p_F for both values of b, whereas a set of 20% excludes p_F for b = 0.25
only. Both comparisons are therefore needed.

Outputs for each case and each declared variance, without and with the safeguard. The definitions are those of
variance_safeguard.py, and every share is a share of the 2,000 sequences unless stated otherwise.
  False acceptance by n = 40, 100, and 400: the set has been nonempty with its largest candidate below p_F after some
  n' <= n (n' >= 2). The two candidates next to p_F are 0.9976 p_F and 1.0024 p_F, so a false acceptance is counted
  once the upper end falls below 1.0024 p_F, slightly early.
  At the stop, the first n >= 2 at which the set is nonempty and (largest - smallest)/(largest + smallest) <= 0.2: the
  shares of sequences that stop with p_F above the set (a false acceptance), inside it, or below it, that empty before
  they stop, or that have not stopped by n = 400; and the median stopping time of the sequences that stop.
  Emptied by n = 400: the set has been empty after some n' <= 400; and the median n at which it empties, among the
  sequences whose set empties.
  The share of pilots that missed mode B.
  The same for the Student-t interval (false acceptance: its upper end is below p_F), which stops at the first n >= 2 at
  which its half-width is at most 0.2 times the sample mean; it has no emptied set.
  Reference: (1 - rho)^n at the median stopping time n, the probability that none of n repetitions has reached mode B.
  No method that uses the same n repetitions can avoid that event, and when it occurs they cannot show that mode B
  exists, so a valid bound then needs a further assumption, such as a declared variance that allows for the mode or a
  lower limit on rho. The reference is neither a lower nor an upper limit on the false acceptances. A set of 20%
  half-width about (1 - b) p_F excludes p_F for b = 0.25 but not for b = 0.1, so few false acceptances at the stop for
  b = 0.1 do not show that mode B was found. A false acceptance after mode B has been reached is not covered by the
  reference: the repetitions then show the mode, and the failure belongs to the method.
Additional outputs, for reading the above.
  The share of sequences that stop before any repetition has reached mode B. It differs from (1 - rho)^n at the median
  n, since the stopping times vary, a repetition that reaches mode B delays the stop, and some sequences do not stop.
  The false acceptances at the stop as a share of the sequences that stop; the share of sequences that stop although
  neither the pilot (if one is used) nor the sequence has reached mode B; and the share of sequences with a false
  acceptance at the stop although one of the two has reached it.
  The share of sequences that stop and whose Student-t interval then lies below p_F, after the same n repetitions and
  after the 20 of the pilot and these n, the number that the sequence with a pilot has used; and the number of
  sequences in which only one of the two bounds is false.
  The shares above split by whether the pilot missed mode B, with the median stopping time n_m of the sequences whose
  pilot missed it and (1 - rho)^(20 + n_m), the probability that a pilot and n_m repetitions all miss mode B. This
  reference tends to be low, since a sequence that has not reached mode B stops earlier than one that has.
  The number of repetitions that had reached mode B when the set emptied; the state of the set at n = 400; the share of
  sequences whose set has excluded p_F on either side, or has been empty, after some n' <= 400, which theory bounds by
  delta = 5% for the true v; and the ratio of the pilot's v_d to v.

Uncertainty. Shares have 95% Clopper-Pearson intervals. Medians have distribution-free 95% intervals from order
statistics, given the number of sequences that stop (or empty). The interval of a reference follows from that of its
median n.

Checks, which stop the script if they fail.
  With b = 0, the sequences (seed 20261018), and the pilots (seed 45001) of variance_safeguard.py, this implementation must
  reproduce its seven tables e_g4_*.dat and the Student-t table e_estimated_variance.dat byte for byte, and the counts
  at the 20% stop that its log lists.
  In each case, the mean of Z_i/p_F over all repetitions must lie within five standard errors of 1.

Tables. For each case, e_missed_b<100 b>_rho<100 rho>_<curve>.dat gives, in the format of e_g4_*.dat, the percentage of
sequences with a false acceptance by n = 2 to 400 for the curves true, true_guard, pilot, pilot_guard, and student_t,
and the percentage of emptied sets for pilot_empty (with the safeguard). e_missed_summary.dat has one row for each case
and method with every share, interval, and median. e_missed_stop_b25.dat and e_missed_stop_b10.dat give, by rho and in
percent, the false acceptances at the stop, the references (1 - rho)^n (ref_) and (1 - rho)^(20 + n_m) (ref_m_), the
sequences that have not stopped (no_stop_), and the false acceptances among those that stop (if_stopped_); and, for the
pilot's v_d with the safeguard, the sequences that stop although neither the pilot nor the sequence has reached mode B
(unseen_), the false acceptances although one of the two has (fa_reached_), and those of the Student-t interval after
the same n repetitions (t_same_n_) and after the pilot and these n (t_with_pilot_). With the true v, b = 0.25, and
rho <= 0.03, v is above 1.8 and hardly any sequence stops, so a zero in the columns true and true_guard says nothing
about coverage there.

Seeds (numpy SeedSequence and default_rng).
  49401   mode A of the sequences: case c, block k of 250 sequences, from child k of child c;
  49402   mode B of the sequences: the same layout;
  49403   mode B of the pilots: case c from child c;
  45001   mode A of the pilots, the pilots of variance_safeguard.py scaled by 1 - b, so it is common to the eight cases;
  45002   the 100,000 pilots that set k;
  20261018  the sequences of variance_safeguard.py, used only in the check.
  The quick test uses 49491, 49492, 49493, and 49494 in place of 49401, 49402, 49403, and 45001.
The results do not depend on the number of processes.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import sys
import time
from multiprocessing import get_context

import numpy as np
from scipy import integrate, stats

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
DATA = os.path.join(HERE, "tables", "method_benchmarks")
BUILD = os.path.join(HERE, "build")

# ------------------------------------------------------------ settings of variance_safeguard.py (unchanged)
P = 1e-4
BETA = stats.norm.isf(P)
C0, N, DELTA, TMAX, TSTAR = 0.1, 50, 0.05, 400, 100
PILOT, N_CAL, CAL_DRAW, Q_CAL = 20, 100_000, 5000, 0.95
HW_STOP, LAM_MAX = 0.2, 0.8
SEED_GUARD, SEED_PILOT_A, SEED_CAL, R_GUARD = 20261018, 45001, 45002, 2000
LOG_C = np.log(4 / DELTA)
PGRID = P * np.logspace(np.log10(0.02), np.log10(50.0), 1600)
IP = int(np.searchsorted(PGRID, P))          # first grid index at or above p_F
t = np.arange(1, TMAX + 1)

# ------------------------------------------------------------ settings of this script
B_SHARES = (0.25, 0.1)
RHOS = (0.3, 0.1, 0.03, 0.01)
CASES = [(b, rho) for b in B_SHARES for rho in RHOS]
R, BLOCK = 2000, 250
SEED_A, SEED_B, SEED_PILOT_B = 49401, 49402, 49403
QUICK = dict(R=200, BLOCK=50, SEED_A=49491, SEED_B=49492, SEED_PILOT_B=49493, SEED_PILOT_A=49494)
BY_N = (40, 100, 400)
INSIDE, FALSE_ACC, BELOW, EMPTIED, NO_STOP = range(5)      # states at the stop, as in variance_safeguard.py
VARIANTS = ("pilot", "pilot_guard", "true", "true_guard", "student_t")
LABEL = {"pilot": "pilot's v_d, without the safeguard", "pilot_guard": "pilot's v_d, with the safeguard",
         "true": "true v, without the safeguard", "true_guard": "true v, with the safeguard",
         "student_t": "Student-t interval"}
# counts at the 20% stop that the log of variance_safeguard.py lists, among 2,000 sequences
GUARD_STOP = {"true": (1999, 1, 0, 0, 0), "true_guard": (1998, 0, 2, 0, 0), "pilot": (2000, 0, 0, 0, 0),
              "pilot_guard": (2000, 0, 0, 0, 0), "under2": (1997, 1, 2, 0, 0), "under2_guard": (1985, 1, 14, 0, 0)}
GUARD_STOP_T_FALSE = 153
MAIN = " (main case)"


def weight(u):
    return stats.norm.pdf(u) / (C0 * stats.norm.pdf(u) + (1 - C0) * stats.norm.pdf(u - BETA))


m2 = integrate.quad(lambda u: weight(u) ** 2 * (C0 * stats.norm.pdf(u) + (1 - C0) * stats.norm.pdf(u - BETA)),
                    BETA, BETA + 12)[0]
V_A = (m2 - P**2) / N / P**2                 # relative variance of one repetition of variance_safeguard.py


def draw(shape, gen):
    """One repetition for each entry of shape[:-1], the function of variance_safeguard.py."""
    comp = gen.random(shape) < C0
    u = np.where(comp, gen.standard_normal(shape), BETA + gen.standard_normal(shape))
    return np.where(u > BETA, weight(u), 0.0).mean(axis=-1)


def psi(x):
    return np.sign(x) * np.log1p(np.abs(x) + 0.5 * x * x)


def v_true(b, rho):
    return (1 - b) ** 2 * V_A + b * b * (1 - rho) / rho


def tag(b, rho):
    return f"b{100 * b:02.0f}_rho{100 * rho:02.0f}"


# ------------------------------------------------------------ one block of sequences (runs in the worker processes)
def mark_first(first, event, n):
    first[(first > TMAX) & event] = n


def sequence_pass(Z, vd):
    """The anytime-valid sequence of variance_safeguard.py without and with the safeguard, in one pass over n, vectorized
    over sequences and candidates. Returns one record for each of the two; times are TMAX + 1 if the event does not
    occur by n = TMAX."""
    m, M = Z.shape[0], PGRID.size
    cb = np.sqrt(2 * LOG_C / TSTAR)
    sv = np.sqrt(vd)[:, None]
    inv = 1.0 / (vd[:, None] * PGRID[None, :] ** 2)
    S = np.zeros((m, M))
    logK = np.zeros((m, M))
    removed = np.zeros((m, M), dtype=bool)
    s1 = np.ones((m, M))                     # prior pseudo-observation x = 1 with second moment 2
    s2 = np.full((m, M), 2.0)
    cnt = 1
    log_thr = np.log(2 / DELTA)
    recs = [dict(first_fa=np.full(m, TMAX + 1), first_empty=np.full(m, TMAX + 1), first_out=np.full(m, TMAX + 1),
                 stop_n=np.full(m, TMAX + 1), stop_state=np.full(m, NO_STOP), stop_lo=np.full(m, np.nan),
                 stop_up=np.full(m, np.nan), end_state=np.full(m, EMPTIED)) for _ in range(2)]
    for n in range(1, TMAX + 1):
        z = Z[:, n - 1][:, None]
        S += psi(cb * (z / PGRID[None, :] - 1.0) / sv)
        if n % 2 == 0:
            x = 0.5 * (z - Z[:, n - 2][:, None]) ** 2 * inv
            mean = s1 / cnt
            var = np.maximum(s2 / cnt - mean * mean, 1e-12)
            lam = np.clip((mean - 1.0) / (var + (mean - 1.0) ** 2), 0.0, LAM_MAX)
            logK += np.log1p(lam * (x - 1.0))
            s1 += x
            s2 += x * x
            cnt += 1
            removed |= logK >= log_thr
        if n < 2:
            continue
        catoni = np.abs(S) < n * cb**2 / 2 + LOG_C
        for rec, keep in zip(recs, (catoni, catoni & ~removed)):
            nonempty = keep.any(1)
            up = np.where(nonempty, M - 1 - np.argmax(keep[:, ::-1], 1), 0)
            lo = np.where(nonempty, np.argmax(keep, 1), 0)
            p_up, p_lo = PGRID[up], PGRID[lo]
            state = np.where(~nonempty, EMPTIED, np.where(up < IP, FALSE_ACC, np.where(p_lo > P, BELOW, INSIDE)))
            mark_first(rec["first_fa"], state == FALSE_ACC, n)
            mark_first(rec["first_empty"], ~nonempty, n)
            mark_first(rec["first_out"], state != INSIDE, n)
            hw = np.where(nonempty, (p_up - p_lo) / (p_up + p_lo), 1.0)
            running = (rec["stop_n"] > TMAX) & (rec["stop_state"] == NO_STOP)
            new = running & (rec["first_empty"] > TMAX) & (hw <= HW_STOP)
            rec["stop_state"][new] = state[new]
            rec["stop_n"][new] = n
            rec["stop_lo"][new] = p_lo[new]
            rec["stop_up"][new] = p_up[new]
            rec["stop_state"][running & (rec["first_empty"] == n)] = EMPTIED
            rec["end_state"] = state
    return recs


def student_t_interval(Z, lead=(0, 0.0, 0.0)):
    """Mean and half-width of the two-sided 95% Student-t interval after each repetition of each sequence. If lead is
    given, it holds the number, the sums, and the sums of squares of the repetitions that come first (the pilot's)."""
    n = lead[0] + t
    zbar = (lead[1] + np.cumsum(Z, 1)) / n
    s = np.sqrt(np.maximum((lead[2] + np.cumsum(Z * Z, 1)) / n - zbar**2, 0) * n / np.maximum(n - 1, 1))
    return zbar, stats.t.ppf(0.975, np.maximum(n - 1, 1)) * s / np.sqrt(n)


def student_t_pass(Z):
    """The Student-t interval of variance_safeguard.py: false acceptances by n and at its own 20% stop."""
    m = Z.shape[0]
    zbar, half = student_t_interval(Z)
    below = (zbar + half < P) & (t >= 2)
    above = (zbar - half > P) & (t >= 2)
    ok = (half <= HW_STOP * zbar) & (t >= 2) & (zbar > 0)
    stopped, i = ok.any(1), np.argmax(ok, 1)
    rows = np.arange(m)
    state = np.where(below[rows, i], FALSE_ACC, np.where(above[rows, i], BELOW, INSIDE))
    out = below | above
    return dict(first_fa=np.where(below.any(1), np.argmax(below, 1) + 1, TMAX + 1),
                first_empty=np.full(m, TMAX + 1),
                first_out=np.where(out.any(1), np.argmax(out, 1) + 1, TMAX + 1),
                stop_n=np.where(stopped, i + 1, TMAX + 1), stop_state=np.where(stopped, state, NO_STOP),
                stop_lo=np.where(stopped, (zbar - half)[rows, i], np.nan),
                stop_up=np.where(stopped, (zbar + half)[rows, i], np.nan),
                end_state=np.where(below[:, -1], FALSE_ACC, np.where(above[:, -1], BELOW, INSIDE)))


def student_t_at(Z, n_stop, lead=(0, 0.0, 0.0)):
    """State of the Student-t interval after repetition n_stop of each sequence (and those of lead, if given); NO_STOP
    where the sequence does not stop."""
    at = np.arange(Z.shape[0]), np.minimum(n_stop, TMAX) - 1
    zbar, half = (x[at] for x in student_t_interval(Z, lead))
    state = np.where(zbar + half < P, FALSE_ACC, np.where(zbar - half > P, BELOW, INSIDE))
    return np.where(n_stop <= TMAX, state, NO_STOP)


def run_block(task):
    """All methods on one block of sequences. A task of the check brings its sequences; a task of a case draws them."""
    kind, c, k, Z, seeds, vds, lead = task
    out = {}
    if kind == "case":
        b, rho = CASES[c]
        m = next(iter(vds.values())).size
        A = (1 - b) * draw((m, TMAX, N), np.random.default_rng(seeds[0]))
        hit = np.random.default_rng(seeds[1]).random((m, TMAX)) < rho
        Z = A + np.where(hit, b * P / rho, 0.0)
        y = Z / P
        out["z_sum"], out["z2_sum"] = y.sum(1), (y * y).sum(1)
        out["first_hit"] = np.where(hit.any(1), np.argmax(hit, 1) + 1, TMAX + 1)
        n_hit = np.cumsum(hit, 1)
    recs = {}
    for name, vd in vds.items():
        recs[name], recs[name + "_guard"] = sequence_pass(Z, vd)
        if kind == "case":                   # the Student-t interval after the repetitions at which the sequence stops
            for rec in (recs[name], recs[name + "_guard"]):
                rec["t_same_n"] = student_t_at(Z, rec["stop_n"])
                if name == "pilot":
                    rec["t_with_pilot"] = student_t_at(Z, rec["stop_n"], lead)
    recs["student_t"] = student_t_pass(Z)
    for name, rec in recs.items():
        if kind == "case":                   # repetitions that had reached mode B at the stop and when the set emptied
            rows = np.arange(Z.shape[0])
            for event in ("stop_n", "first_empty"):
                rec["hits_" + event] = n_hit[rows, np.minimum(rec[event], TMAX) - 1]
        for key, val in rec.items():
            out[f"{name}__{key}"] = val
    return kind, c, k, out


def join(blocks):
    """Concatenate the records of the blocks 0, 1, ... in order."""
    return {key: np.concatenate([blocks[k][key] for k in sorted(blocks)]) for key in blocks[0]}


# ------------------------------------------------------------ estimates and their intervals
def share(k, n):
    """Percentage with its 95% Clopper-Pearson interval."""
    if n == 0:
        return np.nan, np.nan, np.nan
    lo, hi = stats.binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")
    return 100 * k / n, 100 * lo, 100 * hi


def median(x):
    """Sample median with its distribution-free 95% interval [x_(j), x_(n+1-j)], j the largest with
    P(Bin(n, 1/2) <= j - 1) <= 0.025; no interval for fewer than six values."""
    x = np.sort(np.asarray(x, float))
    if x.size == 0:
        return np.nan, np.nan, np.nan
    j = int(stats.binom.ppf(0.025, x.size, 0.5))
    lo, hi = (x[j - 1], x[x.size - j]) if j >= 1 else (np.nan, np.nan)
    return float(np.median(x)), float(lo), float(hi)


def pct(e):
    return f"{e[0]:.2f}% [{e[1]:.2f}, {e[2]:.2f}]" if np.isfinite(e[0]) else "not defined"


def ref_text(e):
    """A reference probability in percent, three significant digits."""
    if not np.isfinite(e[0]):
        return "not defined"
    return f"{e[0]:.3g}%" + (f" [{e[1]:.3g}, {e[2]:.3g}]" if np.isfinite(e[1]) else "")


def med_text(e):
    """A median with its interval, four significant digits."""
    if not np.isfinite(e[0]):
        return "not defined"
    return f"{e[0]:.4g} [{e[1]:.4g}, {e[2]:.4g}]" if np.isfinite(e[1]) else f"{e[0]:.4g} (no interval)"


def curve(first):
    return np.array([(first <= n).mean() for n in t])


def table_text(c):
    """Table in the format of e_g4_*.dat."""
    x = np.asarray(t[1:]).tolist()
    y = np.asarray(100 * c[1:]).tolist()
    return "n pct\n" + "".join(f"{a} {b!r}\n" for a, b in zip(x, y))


def reference(rho, n, extra=0):
    """(1 - rho)^(extra + n) in percent for a median n with its interval."""
    return tuple(100 * (1 - rho) ** (extra + x) for x in (n[0], n[2], n[1]))


def summarize(rec, name, rho, missed):
    """Every estimate of one method in one case. Shares in percent; each estimate is (value, lower, upper)."""
    g = {key.split("__")[1]: val for key, val in rec.items() if key.startswith(name + "__")}
    r = g["stop_n"].size
    stopped = g["stop_n"] <= TMAX
    emptied = g["first_empty"] <= TMAX
    false_stop = g["stop_state"] == FALSE_ACC
    unseen = stopped & (rec["first_hit"] > g["stop_n"])
    s = {f"fa{n}": share((g["first_fa"] <= n).sum(), r) for n in BY_N}
    for key, state in (("stop_fa", FALSE_ACC), ("stop_inside", INSIDE), ("stop_below", BELOW),
                       ("stop_emptied", EMPTIED), ("stop_none", NO_STOP)):
        s[key] = share((g["stop_state"] == state).sum(), r)
    s["stop_median"] = median(g["stop_n"][stopped])
    s["emptied400"] = share(emptied.sum(), r) if name != "student_t" else (np.nan,) * 3
    s["emptied_median"] = median(g["first_empty"][emptied])
    s["ref"] = reference(rho, s["stop_median"])
    s["stop_median_missed"] = median(g["stop_n"][stopped & missed])
    s["ref_pilot"] = reference(rho, s["stop_median_missed"], PILOT)
    s["stop_unseen"] = share(unseen.sum(), r)
    s["out400"] = share((g["first_out"] <= TMAX).sum(), r)
    s["n_stopped"], s["n_false"], s["n_false_unseen"] = int(stopped.sum()), int(false_stop.sum()), \
        int((false_stop & unseen).sum())
    unseen_both = unseen & missed if name.startswith("pilot") else unseen     # by the pilot (if any) and the sequence
    s["stop_fa_given_stop"] = share(false_stop.sum(), stopped.sum())
    s["stop_unseen_both"] = share(unseen_both.sum(), r)
    s["stop_fa_reached"] = share((false_stop & ~unseen_both).sum(), r)
    s["only"] = {}                           # sequences in which only the set, or only the Student-t interval, is false
    for key in ("t_same_n", "t_with_pilot"):
        s[key] = (np.nan,) * 3
        if key in g:
            false_t = g[key] == FALSE_ACC
            s[key] = share(false_t.sum(), r)
            s["only"][key] = int((false_stop & ~false_t).sum()), int((false_t & ~false_stop).sum())
    s["emptied_hits"] = median(g["hits_first_empty"][emptied])
    s["end"] = [share((g["end_state"] == i).sum(), r) for i in range(4)]
    s["split"] = {}
    for label, sub in (("missed", missed), ("reached", ~missed)):
        s["split"][label] = dict(n=int(sub.sum()), stop_fa=share((false_stop & sub).sum(), sub.sum()),
                                 fa400=share(((g["first_fa"] <= TMAX) & sub).sum(), sub.sum()),
                                 stop_none=share(((g["stop_state"] == NO_STOP) & sub).sum(), sub.sum()),
                                 emptied400=share((emptied & sub).sum(), sub.sum()))
    return s


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Coverage when a failure mode is rarely reached (synthetic).")
    ap.add_argument("--procs", type=int, default=29)
    ap.add_argument("--quick", action="store_true", help="test with other seeds and 200 sequences for each case")
    ap.add_argument("--fresh", action="store_true", help="ignore the stored cases of an earlier run")
    args = ap.parse_args()
    t0 = time.time()

    def clock():
        return f"[{time.time() - t0:5.0f} s]"

    cfg = QUICK if args.quick else dict(R=R, BLOCK=BLOCK, SEED_A=SEED_A, SEED_B=SEED_B, SEED_PILOT_B=SEED_PILOT_B,
                                        SEED_PILOT_A=SEED_PILOT_A)
    r_seq, block = cfg["R"], cfg["BLOCK"]
    n_block = r_seq // block
    name = "rare_failure_mode" + ("_quick" if args.quick else "")
    work = os.path.join(BUILD, name)
    tables = work if args.quick else DATA
    os.makedirs(work, exist_ok=True)
    os.makedirs(tables, exist_ok=True)
    print("Coverage when a failure mode is rarely reached (synthetic repetitions, not a power-grid result)"
          + (": QUICK TEST, not results" if args.quick else ""))
    print(f"p_F = {P:g}; v_A = {V_A:.4f}; delta = {DELTA}; {r_seq:,} sequences of {TMAX} repetitions for each of "
          f"{len(CASES)} cases; pilots of {PILOT} repetitions; stop at a {100 * HW_STOP:.0f}% relative half-width")

    # inflation factor of panel (e) of the summary figure, the same draws as in variance_safeguard.py
    gen = np.random.default_rng(SEED_CAL)
    ratio = []
    for _ in range(N_CAL // CAL_DRAW):
        zp = draw((CAL_DRAW, PILOT, N), gen)
        ratio.append(V_A / (zp.var(axis=1, ddof=1) / zp.mean(axis=1) ** 2))
    k_inf = float(np.quantile(np.concatenate(ratio), Q_CAL))
    print(f"{clock()} inflation factor k = {k_inf:.4f} from {N_CAL:,} pilots of the benchmark without mode B")
    if f"{k_inf:.3f}" != "1.878":
        sys.exit("the inflation factor differs from that of variance_safeguard.py")

    # pilots and declared variances of every case
    y_pilot = draw((r_seq, PILOT, N), np.random.default_rng(cfg["SEED_PILOT_A"]))
    pilots = {}
    for c, ss in enumerate(np.random.SeedSequence(cfg["SEED_PILOT_B"]).spawn(len(CASES))):
        b, rho = CASES[c]
        hit = np.random.default_rng(ss).random((r_seq, PILOT)) < rho
        zp = (1 - b) * y_pilot + np.where(hit, b * P / rho, 0.0)
        pilots[c] = dict(pilot_hits=hit.sum(1), v_hat=zp.var(axis=1, ddof=1) / zp.mean(axis=1) ** 2,
                         pilot_sum=zp.sum(1), pilot_sum2=(zp * zp).sum(1))

    # stored cases of an earlier run with the same settings
    settings = json.dumps(dict(cfg, TMAX=TMAX, N=N, C0=C0, P=P, DELTA=DELTA, TSTAR=TSTAR, PILOT=PILOT,
                               HW_STOP=HW_STOP, LAM_MAX=LAM_MAX, SEED_CAL=SEED_CAL, cases=CASES, k=repr(k_inf),
                               version=2), sort_keys=True)
    done = {}
    for c, case in enumerate(CASES):
        path = os.path.join(work, f"case_{tag(*case)}.npz")
        if os.path.isfile(path) and not args.fresh:
            with np.load(path) as f:
                if str(f["settings"]) == settings:
                    done[c] = {key: f[key] for key in f.files if key != "settings"}
    if done:
        print(f"{clock()} {len(done)} of {len(CASES)} cases read from build/{name}/")

    # tasks: the check with b = 0, then the cases
    z_guard = draw((R_GUARD, TMAX, N), np.random.default_rng(SEED_GUARD))
    zp = draw((R_GUARD, PILOT, N), np.random.default_rng(SEED_PILOT_A))
    v_hat = zp.var(axis=1, ddof=1) / zp.mean(axis=1) ** 2
    vd_guard = {"true": np.full(R_GUARD, V_A), "pilot": k_inf * v_hat, "under2": np.full(R_GUARD, V_A / 2)}
    tasks = [("check", -1, k, z_guard[i:i + 250], None, {key: vd[i:i + 250] for key, vd in vd_guard.items()}, None)
             for k, i in enumerate(range(0, R_GUARD, 250))]
    ss_a = np.random.SeedSequence(cfg["SEED_A"]).spawn(len(CASES))
    ss_b = np.random.SeedSequence(cfg["SEED_B"]).spawn(len(CASES))
    for c, (b, rho) in enumerate(CASES):
        if c in done:
            continue
        for k, seeds in enumerate(zip(ss_a[c].spawn(n_block), ss_b[c].spawn(n_block))):
            part = slice(k * block, (k + 1) * block)
            lead = (PILOT, pilots[c]["pilot_sum"][part, None], pilots[c]["pilot_sum2"][part, None])
            tasks.append(("case", c, k, None, seeds, {"pilot": k_inf * pilots[c]["v_hat"][part],
                                                      "true": np.full(block, v_true(b, rho))}, lead))
    blocks = {c: {} for c in range(-1, len(CASES))}
    check = None
    print(f"{clock()} {len(tasks)} blocks of sequences to run on {min(args.procs, len(tasks))} processes", flush=True)
    with get_context("spawn").Pool(min(args.procs, len(tasks))) as pool:
        for kind, c, k, out in pool.imap_unordered(run_block, tasks, chunksize=1):
            blocks[c][k] = out
            if kind == "check" and len(blocks[c]) == R_GUARD // 250:
                check = join(blocks[c])
                print(f"{clock()} check with b = 0 finished", flush=True)
            if kind == "case" and len(blocks[c]) == n_block:
                done[c] = dict(join(blocks[c]), **pilots[c])
                tmp = os.path.join(work, "partial.npz")
                np.savez_compressed(tmp, settings=settings, **done[c])
                os.replace(tmp, os.path.join(work, f"case_{tag(*CASES[c])}.npz"))
                b, rho = CASES[c]
                print(f"{clock()} case b = {b:g}, rho = {rho:g} finished and stored", flush=True)

    # ------------------------------------------------------------ check with b = 0
    print("\nCheck with b = 0, the sequences and pilots of variance_safeguard.py")
    ok = True
    stored = {f"e_g4_{key}.dat": curve(check[f"{key}__first_fa"]) for key in GUARD_STOP}
    stored["e_g4_under2_empty.dat"] = curve(check["under2_guard__first_empty"])
    stored["e_estimated_variance.dat"] = curve(check["student_t__first_fa"])
    for fname, c_ in stored.items():
        path = folders.table("method_benchmarks", fname)
        if not os.path.isfile(path):
            print(f"  {fname} not found; comparison skipped")
            continue
        with open(path) as f:
            same = f.read() == table_text(c_)
        ok &= same
        print(f"  {fname}: {'reproduced byte for byte' if same else 'NOT REPRODUCED'}")
    for key, counts in GUARD_STOP.items():
        same = tuple(np.bincount(check[f"{key}__stop_state"], minlength=5)) == counts
        ok &= same
        print(f"  counts at the 20% stop, {key}: {'those of its log' if same else 'DIFFERENT from its log'}")
    same = int((check["student_t__stop_state"] == FALSE_ACC).sum()) == GUARD_STOP_T_FALSE
    ok &= same
    print("  false acceptances at the 20% stop, Student-t: "
          + ("those of its log" if same else "DIFFERENT from its log"))
    if not ok:
        sys.exit("the check with b = 0 failed, so no result is reported")

    # ------------------------------------------------------------ summary of every case
    res = {}
    for c, (b, rho) in enumerate(CASES):
        rec, v = done[c], v_true(b, rho)
        missed = rec["pilot_hits"] == 0
        n_rep = r_seq * TMAX
        mean, second = rec["z_sum"].sum() / n_rep, rec["z2_sum"].sum() / n_rep
        z_score = (mean - 1) / np.sqrt(v / n_rep)
        vr = k_inf * rec["v_hat"] / v
        pm = share(missed.sum(), r_seq)
        res[c] = dict(v=v, missed=pm, methods={key: summarize(rec, key, rho, missed) for key in VARIANTS})
        print(f"\nCase b = {b:g}, rho = {rho:g}{MAIN if b == B_SHARES[0] else ''}: a repetition that reaches mode B "
              f"adds {b / rho:.3g} p_F; true v = {v:.4f}, {v / V_A:.3g} times v_A")
        print(f"  check: mean of Z/p_F {mean:.4f} (z = {z_score:+.2f}), sample relative variance over v "
              f"{(second - mean**2) / v:.4f}")
        if abs(z_score) > 5:
            sys.exit("the mean of the repetitions differs from p_F")
        print(f"  pilots that missed mode B: {pct(pm)} (exact {100 * (1 - rho) ** PILOT:.2f}%)")
        q, mv, mm = np.quantile(vr, [0.05, 0.95]), median(vr), median(vr[missed])
        print(f"  pilot's v_d over the true v: median {med_text(mv)}, 5th to 95th percentile {q[0]:.3f} to {q[1]:.3f}, "
              f"below 1 in {pct(share((vr < 1).sum(), r_seq))}; median among pilots that missed mode B {med_text(mm)}")
        n95 = int(np.ceil(np.log(0.05) / np.log(1 - rho)))
        print(f"  arithmetic: mode B is reached within {n95} repetitions with probability at least 0.95; the "
              "first-order limit of the relative half-width with the true v is "
              f"{100 * np.sqrt(2 * LOG_C / TSTAR * v) / 2:.0f}%")
        for key in VARIANTS:
            s = res[c]["methods"][key]
            print(f"  {LABEL[key]}")
            print("    false acceptance " + ", ".join(f"by n = {n} {pct(s[f'fa{n}'])}" for n in BY_N))
            print(f"    at the 20% stop: false acceptance {pct(s['stop_fa'])}, p_F inside the set "
                  f"{pct(s['stop_inside'])}, below it {pct(s['stop_below'])}, emptied first {pct(s['stop_emptied'])}, "
                  f"no stop by n = {TMAX} {pct(s['stop_none'])}")
            print(f"    median stopping time of the {s['n_stopped']} sequences that stop: "
                  f"{med_text(s['stop_median'])}; false acceptance among them {pct(s['stop_fa_given_stop'])}")
            if s["n_stopped"]:
                print(f"    reference (1 - rho)^n at that n: {ref_text(s['ref'])}; stopped before any repetition "
                      f"reached mode B: {pct(s['stop_unseen'])}, among them {s['n_false_unseen']} of the "
                      f"{s['n_false']} false acceptances at the stop")
                for x, (only_set, only_t) in s["only"].items():
                    print("    Student-t interval after "
                          + (f"the {PILOT} repetitions of the pilot and " if x == "t_with_pilot" else "")
                          + f"the same n repetitions: false acceptance {pct(s[x])}; in {only_set} sequences only the "
                          f"set gives one, in {only_t} only this interval")
            if key.endswith("guard"):
                print(f"    sets emptied by n = {TMAX}: {pct(s['emptied400'])}; median n at which the set empties "
                      f"{med_text(s['emptied_median'])}; median number of repetitions that had reached mode B by then "
                      f"{med_text(s['emptied_hits'])}")
            e = s["end"]
            print(f"    at n = {TMAX}: p_F inside the set {pct(e[INSIDE])}, above it {pct(e[FALSE_ACC])}, below it "
                  f"{pct(e[BELOW])}" + (f", set empty {pct(e[EMPTIED])}" if key != "student_t" else "")
                  + f"; p_F outside the set or the set empty after some n <= {TMAX}: {pct(s['out400'])}")
            if "pilot" in key:
                for label, d in s["split"].items():
                    if d["n"]:
                        print(f"    sequences whose pilot {label} mode B ({d['n']}): false acceptance at the stop "
                              f"{pct(d['stop_fa'])}, by n = {TMAX} {pct(d['fa400'])}, no stop {pct(d['stop_none'])}"
                              + (f", emptied {pct(d['emptied400'])}" if key.endswith("guard") else ""))
                if np.isfinite(s["stop_median_missed"][0]):
                    print(f"    median stopping time n_m of the sequences whose pilot missed mode B: "
                          f"{med_text(s['stop_median_missed'])}; reference (1 - rho)^({PILOT} + n_m): "
                          f"{ref_text(s['ref_pilot'])}")
                    print(f"    stopped although neither the pilot nor the sequence had reached mode B: "
                          f"{pct(s['stop_unseen_both'])}; false acceptance at the stop although one of them had: "
                          f"{pct(s['stop_fa_reached'])}")

    # ------------------------------------------------------------ compact tables
    print("\nSummary. FA is the percentage of sequences with a false acceptance; n_stop and n_empty are medians among "
          "the\nsequences that stop and whose set empties; unseen is the percentage that stop before any repetition "
          "has reached\nmode B; n_m is the median stop after a pilot that missed mode B, ref_m = "
          f"(1 - rho)^({PILOT} + n_m) in percent, and both is\nthe percentage that stop although neither the pilot "
          "nor the sequence has reached mode B. The intervals are given\nabove and in e_missed_summary.dat.")
    for b in B_SHARES:
        print(f"b = {b:g}{MAIN if b == B_SHARES[0] else ''}, {r_seq:,} sequences for each rho")
        print(f"  {'rho':>5s} {'method':12s} {'FA 40':>7s} {'FA 100':>7s} {'FA 400':>7s} {'FA stop':>7s} "
              f"{'n_stop':>7s} {'no stop':>7s} {'(1-rho)^n':>9s} {'unseen':>7s} {'emptied':>7s} {'n_empty':>7s} "
              f"{'n_m':>6s} {'ref_m':>8s} {'both':>7s}")
        for c, (b_, rho) in enumerate(CASES):
            if b_ != b:
                continue
            for key in VARIANTS:
                s = res[c]["methods"][key]
                row = [f"{s[x][0]:7.2f}" for x in ("fa40", "fa100", "fa400", "stop_fa")]
                row += [f"{s['stop_median'][0]:7g}", f"{s['stop_none'][0]:7.2f}", f"{s['ref'][0]:9.3g}",
                        f"{s['stop_unseen'][0]:7.2f}"]
                if key.endswith("guard"):
                    row += [f"{s['emptied400'][0]:7.2f}", f"{s['emptied_median'][0]:7g}"]
                elif "pilot" in key:
                    row += [f"{'':7s}"] * 2
                if "pilot" in key:
                    row += [f"{s['stop_median_missed'][0]:6g}", f"{s['ref_pilot'][0]:8.3g}",
                            f"{s['stop_unseen_both'][0]:7.2f}"]
                print(f"  {rho:5g} {key:12s} " + " ".join(row))
    print("\nAt the 20% stop, with the safeguard: false acceptances (FA); those although the pilot or the sequence had "
          "reached\nmode B; sequences that stop although neither had (B unseen); and sequences that have not stopped "
          f"by n = {TMAX}. Percent\nof all sequences with 95% intervals; the last column is in percent of the "
          "sequences that stop.")
    print(f"  {'b':>4s} {'rho':>5s} {'v_d':>5s} {'FA':>21s} {'FA, B reached':>21s} {'B unseen':>21s} {'no stop':>23s} "
          f"{'FA if stopped':>23s}")
    for c, (b, rho) in enumerate(CASES):
        for key in ("pilot_guard", "true_guard"):
            s = res[c]["methods"][key]
            print(f"  {b:4g} {rho:5g} {key.split('_')[0]:>5s} {pct(s['stop_fa']):>21s} "
                  f"{pct(s['stop_fa_reached']):>21s} {pct(s['stop_unseen_both']):>21s} {pct(s['stop_none']):>23s} "
                  f"{pct(s['stop_fa_given_stop']):>23s}")
    print("\nThe sequence with the pilot's v_d and the safeguard beside the Student-t interval: false acceptances in "
          "percent of all\nsequences with 95% intervals, each at its own 20% stop with the median n, and the Student-t "
          f"interval after the same n\nrepetitions as the sequence and after the {PILOT} of the pilot and these n.")
    print(f"  {'b':>4s} {'rho':>5s} {'sequence':>21s} {'n':>6s} {'Student-t, own stop':>21s} {'n':>6s} "
          f"{'Student-t, same n':>21s} {f'Student-t, {PILOT} + n':>21s}")
    for c, (b, rho) in enumerate(CASES):
        s, st = (res[c]["methods"][key] for key in ("pilot_guard", "student_t"))
        print(f"  {b:4g} {rho:5g} {pct(s['stop_fa']):>21s} {s['stop_median'][0]:6g} {pct(st['stop_fa']):>21s} "
              f"{st['stop_median'][0]:6g} {pct(s['t_same_n']):>21s} {pct(s['t_with_pilot']):>21s}")
    hw = stats.t.ppf(0.975, 49) * np.sqrt(V_A / 50)
    print("Arithmetic: while mode B is unseen, the Student-t interval after 50 repetitions has a relative half-width "
          f"of about {100 * hw:.0f}%,\nagainst the {100 * HW_STOP:.0f}% of the set at its stop.")
    print(f"\nBy n = {TMAX}, with the safeguard: pilots that missed mode B, and sequences in which p_F has been lost "
          "(outside the set,\nor the set empty, after some n), with a false acceptance, and with an emptied set. "
          "Percent of sequences with 95%\nintervals.")
    print(f"  {'b':>4s} {'rho':>5s} {'pilots that missed B':>21s} {'pilot v_d, p_F lost':>21s} {'pilot v_d, FA':>21s} "
          f"{'pilot v_d, emptied':>21s} {'true v, p_F lost':>21s}")
    for c, (b, rho) in enumerate(CASES):
        s, sv = (res[c]["methods"][key] for key in ("pilot_guard", "true_guard"))
        print(f"  {b:4g} {rho:5g} {pct(res[c]['missed']):>21s} {pct(s['out400']):>21s} {pct(s['fa400']):>21s} "
              f"{pct(s['emptied400']):>21s} {pct(sv['out400']):>21s}")
    print(f"Arithmetic on the pilot alone: its {PILOT} repetitions all miss mode B with a probability above delta = "
          f"{100 * DELTA:.0f}% when rho\nis below {1 - DELTA ** (1 / PILOT):.3f}.")

    # ------------------------------------------------------------ files
    written = []

    def write(fname, text):
        with open(os.path.join(tables, fname), "w") as f:
            f.write(text)
        written.append(fname)

    for c, case in enumerate(CASES):
        for key in VARIANTS:
            write(f"e_missed_{tag(*case)}_{key}.dat", table_text(curve(done[c][f"{key}__first_fa"])))
        write(f"e_missed_{tag(*case)}_pilot_empty.dat", table_text(curve(done[c]["pilot_guard__first_empty"])))

    def cells(e):
        return " ".join("nan" if not np.isfinite(x) else f"{x:.4f}" for x in e)

    cols = ["fa40", "fa100", "fa400", "stop_fa", "stop_inside", "stop_below", "stop_emptied", "stop_none",
            "stop_median", "ref", "stop_unseen", "stop_median_missed", "ref_pilot", "emptied400", "emptied_median",
            "out400", "stop_fa_given_stop", "stop_unseen_both", "stop_fa_reached", "t_same_n", "t_with_pilot"]
    pilot_only = ("stop_median_missed", "ref_pilot")
    lines = ["b rho v declared safeguard sequences " + " ".join(f"{x} {x}_lo {x}_hi" for x in ["pilot_missed"] + cols)]
    for c, (b, rho) in enumerate(CASES):
        for key in VARIANTS:
            s = res[c]["methods"][key]
            declared = "none" if key == "student_t" else key.split("_")[0]
            guard = "yes" if key.endswith("guard") else "no"
            lines.append(f"{b:g} {rho:g} {res[c]['v']:.6f} {declared} {guard} {r_seq} "
                         + " ".join([cells(res[c]["missed"])]
                                    + [cells(s[x]) if "pilot" in key or x not in pilot_only else "nan nan nan"
                                       for x in cols]))
    write("e_missed_summary.dat", "\n".join(lines) + "\n")
    more = [(f"{head}_{key}", key, x) for head, x in (("no_stop", "stop_none"), ("if_stopped", "stop_fa_given_stop"))
            for key in VARIANTS]
    more += [(f"{head}_pilot_guard", "pilot_guard", x)
             for head, x in (("unseen", "stop_unseen_both"), ("fa_reached", "stop_fa_reached"),
                             ("t_same_n", "t_same_n"), ("t_with_pilot", "t_with_pilot"))]
    for b in B_SHARES:
        lines = ["rho " + " ".join(f"{key} {key}_lo {key}_hi" for key in VARIANTS)
                 + " ref_pilot_guard ref_m_pilot_guard ref_student_t "
                 + " ".join(f"{head} {head}_lo {head}_hi" for head, _, _ in more)]
        for c, (b_, rho) in enumerate(CASES):
            if b_ == b:
                m = res[c]["methods"]
                lines.append(f"{rho:g} " + " ".join(cells(m[key]["stop_fa"]) for key in VARIANTS) + " "
                             + cells((m["pilot_guard"]["ref"][0], m["pilot_guard"]["ref_pilot"][0],
                                      m["student_t"]["ref"][0])) + " "
                             + " ".join(cells(m[key][x]) for _, key, x in more))
        write(f"e_missed_stop_b{100 * b:02.0f}.dat", "\n".join(lines) + "\n")
    where = f"build/{name}/" if args.quick else "tables/method_benchmarks/"
    print(f"\nwrote {len(written)} tables to {where}: e_missed_<case>_<curve>.dat for the cases "
          + ", ".join(tag(*case) for case in CASES) + " and the curves " + ", ".join(VARIANTS + ("pilot_empty",))
          + "; e_missed_summary.dat; " + ", ".join(f"e_missed_stop_b{100 * b:02.0f}.dat" for b in B_SHARES))
    print(f"raw arrays in build/{name}/case_*.npz; runtime {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
