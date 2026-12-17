#!/usr/bin/env python3
"""False acceptances of the anytime-valid sequence with its variance safeguard (panel (e) of the summary figure). The
Catoni tests of the sequence run at level delta/2 (threshold log(4/delta)), and the safeguard, a betting e-process on
halved squared differences of paired repetitions, runs at the other half (numerical illustration on the benchmark of
early_stopping.py; not a power-grid result).

Run from the repository folder with python3 -I method_benchmarks/variance_safeguard.py (a few minutes on one core). It writes
e_g4_*.dat (format of e_anytime_valid.dat) and prints every number. numpy and scipy only. Panel (e) draws
e_g4_true_guard.dat and e_g4_pilot_guard.dat, so these two are in tables/summary_figure/, and the other tables
are in tables/method_benchmarks/.

Preset on December 11, 2026, before any run of this script. A sizing probe of the same day (own seeds, not archived)
found that a test of the second moment, an earlier form of the safeguard, has almost no power here; this script
replaces it with the centered test below. Nothing else was looked at before it ran.

Benchmark, sequences, pilots, and inflation factor: those of declared_variance.py, unchanged (same seeds and calls):
p_F = 1e-4, repetitions Z_i of N = 50 weighted indicators under a defensive mixture (c0 = 0.1), v = 0.0953, R = 2,000
sequences of 400 repetitions from default_rng(20261018); pilots of 20 repetitions from default_rng(45001); inflation
factor k = 1.878 from default_rng(45002).

Catoni tests at level delta/2 (delta = 0.05, two-sided): a candidate p is retained after repetition n if
|S_n(p)| < n c_b^2/2 + log(4/delta), with S_n(p) the sum over i <= n of psi(c_b (Z_i/p - 1)/sqrt(v_d)),
psi(x) = sign(x) log(1 + |x| + x^2/2), c_b = sqrt(2 log(4/delta)/n*), n* = 100 (the construction of
declared_variance.py with log(4/delta) in place of log(2/delta)). The set is that of n alone, as in early_stopping.py.

Safeguard (e-process at level delta/2). After each pair of repetitions (2j-1, 2j), D_j = (Z_2j - Z_2j-1)^2 / 2, an
unbiased estimate of Var(Z_i), and x_j(p) = D_j / (v_d p^2). For each candidate p, K_j(p) = prod_{i<=j} (1 + lam_i(p)
(x_i(p) - 1)), with the bet lam_i(p) = clip((m - 1)/(s2 + (m - 1)^2), 0, 0.8), where m and s2 are the mean and variance
of 1 (one prior pseudo-observation, with second moment 2) and x_1(p), ..., x_{i-1}(p), so the bet uses past pairs only.
If Var(Z_i) <= v_d p^2, then E[x_i(p)] <= 1 and K(p) is a nonnegative supermartingale, so by Ville's inequality the
probability that K(p) ever reaches 2/delta is at most delta/2. A candidate p is removed for good once K(p) reaches
2/delta. With the Catoni tests at delta/2, the true p_F stays in every set with probability at least 1 - delta when
v_d is not under-declared. An under-declared v_d makes K grow for every p below about p_F sqrt(v/v_d), so the set can
empty instead of excluding p_F.

Outputs, for each declared v_d (true v; pilot k v_hat; v/2; v/5 printed only), with and without the safeguard:
  false acceptance by n: the share of the 2,000 sequences with a first n >= 2 at which the set is nonempty and its
  largest candidate is below p_F (the definition of early_stopping.py); emptied by n: the share whose set has been empty
  at some n' <= n;
  at the stop: the first n >= 2 at which the set is nonempty and (largest - smallest)/(largest + smallest) <= 0.2 (a
  20% relative half-width); the shares of sequences that stop with p_F below the set (false acceptance), above it, or
  inside it, that empty before stopping, or that never stop by n = 400; the Student-t bound of early_stopping.py with the
  same stopping rule (t-quantile s / sqrt(n) <= 0.2 zbar) is reported beside them.
Check: with log(2/delta), no safeguard, and the true v, the false-acceptance curve must equal the stored curve
e_anytime_valid.dat of early_stopping.py, which confirms the vectorized implementation.
Intervals are 95% Clopper-Pearson intervals.
"""
import os
import sys
import time

import numpy as np
from scipy import integrate, stats

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
T_START = time.time()

# ------------------------------------------------------------ settings of early_stopping.py and declared_variance.py
rng = np.random.default_rng(20261018)
P = 1e-4
BETA = stats.norm.isf(P)
C0, N, DELTA, TMAX, R, TSTAR = 0.1, 50, 0.05, 400, 2000, 100
PILOT, N_CAL, CAL_DRAW, Q_CAL = 20, 100_000, 5000, 0.95
SEED_PILOT, SEED_CAL = 45001, 45002
HW_STOP = 0.2
LAM_MAX = 0.8


def weight(u):
    return stats.norm.pdf(u) / (C0 * stats.norm.pdf(u) + (1 - C0) * stats.norm.pdf(u - BETA))


m2 = integrate.quad(lambda u: weight(u) ** 2 * (C0 * stats.norm.pdf(u) + (1 - C0) * stats.norm.pdf(u - BETA)),
                    BETA, BETA + 12)[0]
V = (m2 - P**2) / N / P**2


def draw(shape, gen):
    comp = gen.random(shape) < C0
    u = np.where(comp, gen.standard_normal(shape), BETA + gen.standard_normal(shape))
    return np.where(u > BETA, weight(u), 0.0).mean(axis=-1)


def psi(x):
    return np.sign(x) * np.log1p(np.abs(x) + 0.5 * x * x)


t = np.arange(1, TMAX + 1)
PGRID = P * np.logspace(np.log10(0.02), np.log10(50.0), 1600)
IP = int(np.searchsorted(PGRID, P))          # first grid index at or above p_F


def run(Z, vd, log_c, guard):
    """Vectorized over sequences and candidates. Returns first false acceptance, first empty, stop data."""
    cb = np.sqrt(2 * log_c / TSTAR)
    sv = np.sqrt(vd)[:, None]
    S = np.zeros((R, PGRID.size))
    logK = np.zeros((R, PGRID.size))
    rej = np.zeros((R, PGRID.size), dtype=bool)
    s1 = np.ones((R, PGRID.size))            # prior pseudo-observation x = 1 with second moment 2
    s2 = np.full((R, PGRID.size), 2.0)
    cnt = 1
    inv = 1.0 / (vd[:, None] * PGRID[None, :] ** 2)
    first_fa = np.full(R, TMAX + 1)
    first_empty = np.full(R, TMAX + 1)
    stop_n = np.full(R, TMAX + 1)
    stop_state = np.full(R, 4)               # 0 inside, 1 false acceptance (p_F above set), 2 p_F below set,
    lo_idx = np.zeros(R, int)                # 3 emptied before stopping, 4 never stopped
    log_thr = np.log(2 / DELTA)
    for n in range(1, TMAX + 1):
        z = Z[:, n - 1][:, None]
        S += psi(cb * (z / PGRID[None, :] - 1.0) / sv)
        if guard and n % 2 == 0:
            x = 0.5 * (z - Z[:, n - 2][:, None]) ** 2 * inv
            m = s1 / cnt
            var = np.maximum(s2 / cnt - m * m, 1e-12)
            lam = np.clip((m - 1.0) / (var + (m - 1.0) ** 2), 0.0, LAM_MAX)
            logK += np.log1p(lam * (x - 1.0))
            s1 += x
            s2 += x * x
            cnt += 1
            rej |= logK >= log_thr
        if n < 2:
            continue
        rhs = n * cb**2 / 2 + log_c
        keep = (np.abs(S) < rhs) & ~rej
        anyk = keep.any(1)
        up = np.where(anyk, PGRID.size - 1 - np.argmax(keep[:, ::-1], 1), -1)
        lo = np.where(anyk, np.argmax(keep, 1), -1)
        fa = anyk & (up < IP)
        first_fa = np.where((first_fa > TMAX) & fa, n, first_fa)
        first_empty = np.where((first_empty > TMAX) & ~anyk, n, first_empty)
        hw = np.where(anyk, (PGRID[np.maximum(up, 0)] - PGRID[np.maximum(lo, 0)])
                      / (PGRID[np.maximum(up, 0)] + PGRID[np.maximum(lo, 0)]), 1.0)
        new = (stop_n > TMAX) & anyk & (hw <= HW_STOP) & (first_empty > TMAX)
        st = np.where(up < IP, 1, np.where(PGRID[np.maximum(lo, 0)] > P, 2, 0))
        stop_state = np.where(new, st, stop_state)
        stop_n = np.where(new, n, stop_n)
        newly_empty = (stop_n > TMAX) & (first_empty == n)
        stop_state = np.where(newly_empty & (stop_state == 4), 3, stop_state)
    curve_fa = np.array([(first_fa <= n).mean() for n in t])
    curve_em = np.array([(first_empty <= n).mean() for n in t])
    return dict(first_fa=first_fa, first_empty=first_empty, curve_fa=curve_fa, curve_em=curve_em,
                stop_n=stop_n, stop_state=stop_state)


def t_stop(Z):
    zbar = np.cumsum(Z, 1) / t
    s = np.sqrt(np.maximum(np.cumsum(Z * Z, 1) / t - zbar**2, 0) * t / np.maximum(t - 1, 1))
    q = stats.t.ppf(0.975, np.maximum(t - 1, 1))
    half = q * s / np.sqrt(t)
    ok = (half <= HW_STOP * zbar) & (t >= 2) & (zbar > 0)
    n_stop = np.where(ok.any(1), np.argmax(ok, 1), TMAX)
    stopped = ok.any(1)
    ub = zbar + half
    lb = zbar - half
    ii = np.minimum(n_stop, TMAX - 1)
    fa = stopped & (ub[np.arange(R), ii] < P)
    below = stopped & (lb[np.arange(R), ii] > P)
    return dict(stop_n=np.where(stopped, n_stop + 1, TMAX + 1), fa=fa, below=below, stopped=stopped)


def cp(k, n=R):
    lo, hi = stats.binomtest(int(k), n).proportion_ci(confidence_level=0.95, method="exact")
    return f"[{100 * lo:.2f}, {100 * hi:.2f}]"


def table_text(curve):
    x = np.asarray(t[1:]).tolist()
    y = np.asarray(100 * curve[1:]).tolist()
    return "n pct\n" + "".join(f"{a} {b!r}\n" for a, b in zip(x, y))


# ------------------------------------------------------------ sequences, pilots, inflation factor (unchanged)
Z = draw((R, TMAX, N), rng)
gen_cal = np.random.default_rng(SEED_CAL)
ratio = []
for _ in range(N_CAL // CAL_DRAW):
    zp = draw((CAL_DRAW, PILOT, N), gen_cal)
    ratio.append(V / (zp.var(axis=1, ddof=1) / zp.mean(axis=1) ** 2))
K_INF = float(np.quantile(np.concatenate(ratio), Q_CAL))
zp = draw((R, PILOT, N), np.random.default_rng(SEED_PILOT))
v_hat = zp.var(axis=1, ddof=1) / zp.mean(axis=1) ** 2
print(f"v = {V:.4f}; inflation factor k = {K_INF:.4f}; {R} sequences of {TMAX} repetitions")

# ------------------------------------------------------------ check against the stored curve of early_stopping.py
chk = run(Z, np.full(R, V), np.log(2 / DELTA), guard=False)
stored = folders.table("method_benchmarks", "e_anytime_valid.dat")
if os.path.isfile(stored):
    s = np.loadtxt(stored, skiprows=1)
    same = np.allclose(s[:, 1], 100 * chk["curve_fa"][1:], atol=1e-9)
    print(f"check: log(2/delta), true v, no safeguard reproduces e_anytime_valid.dat: {same} "
          f"(n = 400: {100 * chk['curve_fa'][-1]:.2f}% against {s[-1, 1]:.2f}%)")
    if not same:
        sys.exit("vectorized implementation does not reproduce the stored curve")
else:
    print("e_anytime_valid.dat not found; check skipped")

# ------------------------------------------------------------ runs at log(4/delta)
declared = {"true v": np.full(R, V), "pilot": K_INF * v_hat, "v/2": np.full(R, V / 2), "v/5": np.full(R, V / 5)}
L4 = np.log(4 / DELTA)
res = {}
names = {0: "inside", 1: "false acceptance", 2: "p_F below set", 3: "emptied first", 4: "no stop by 400"}
for name, vd in declared.items():
    for guard in (False, True):
        r_ = run(Z, vd, L4, guard)
        res[(name, guard)] = r_
        k400 = int((r_["first_fa"] <= TMAX).sum())
        e400 = int((r_["first_empty"] <= TMAX).sum())
        st = np.bincount(r_["stop_state"], minlength=5)
        sn = r_["stop_n"][r_["stop_n"] <= TMAX]
        print(f"\n{name:6s} {'with' if guard else 'without'} safeguard: false acceptance by n = 10 "
              f"{100 * r_['curve_fa'][9]:.2f}%, n = 40 {100 * r_['curve_fa'][39]:.2f}%, n = 100 "
              f"{100 * r_['curve_fa'][99]:.2f}%, n = 400 {100 * k400 / R:.2f}% {cp(k400)}; emptied by n = 400 "
              f"{100 * e400 / R:.2f}% {cp(e400)}")
        print(f"        at the 20% stop (median n {np.median(sn) if sn.size else float('nan'):.0f}, 5th to 95th "
              f"percentile {np.quantile(sn, 0.05) if sn.size else float('nan'):.0f} to "
              f"{np.quantile(sn, 0.95) if sn.size else float('nan'):.0f}): "
              + ", ".join(f"{names[i]} {100 * st[i] / R:.2f}% {cp(st[i])}" for i in range(5)))
tt = t_stop(Z)
print(f"\nStudent-t bound at the 20% stop (median n {np.median(tt['stop_n'][tt['stopped']]):.0f}): false acceptance "
      f"{100 * tt['fa'].mean():.2f}% {cp(tt['fa'].sum())}, p_F below the interval {100 * tt['below'].mean():.2f}%, "
      f"no stop {100 * (~tt['stopped']).mean():.2f}%")

# ------------------------------------------------------------ tables
for (name, guard), fname in ((("true v", False), "e_g4_true.dat"), (("pilot", False), "e_g4_pilot.dat"),
                             (("v/2", False), "e_g4_under2.dat"), (("true v", True), "e_g4_true_guard.dat"),
                             (("pilot", True), "e_g4_pilot_guard.dat"), (("v/2", True), "e_g4_under2_guard.dat")):
    path = folders.table("method_benchmarks", fname)
    with open(path, "w") as f:
        f.write(table_text(res[(name, guard)]["curve_fa"]))
    print(f"wrote {os.path.relpath(path, HERE)}")
with open(folders.table("method_benchmarks", "e_g4_under2_empty.dat"), "w") as f:
    f.write(table_text(res[("v/2", True)]["curve_em"]))
print("wrote tables/method_benchmarks/e_g4_under2_empty.dat")
for name in ("true v", "pilot", "v/2", "v/5"):
    a, b = res[(name, False)]["curve_fa"], res[(name, True)]["curve_fa"]
    print(f"  {name:6s}: largest gap between the curves without and with the safeguard "
          f"{100 * np.max(np.abs(a - b)):.2f} points; with it, false acceptances added after n = 100: "
          f"{100 * (b[-1] - b[99]):.2f} points (without: {100 * (a[-1] - a[99]):.2f})")
print(f"runtime {time.time() - T_START:.0f} s")
