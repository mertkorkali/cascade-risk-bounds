#!/usr/bin/env python3
"""False acceptances of the anytime-valid sequence of early_stopping.py when its relative variance v is declared from an
inflated pilot estimate or under-declared twofold (numerical illustration on a benchmark with a known answer; not a
power-grid result). The summary figure does not draw these two curves. Its panel (e) draws those of
variance_safeguard.py, where the sequence runs with its variance safeguard.

Run from the repository folder with python3 -I method_benchmarks/declared_variance.py (about 1.5 minutes on one core). The script
writes tables/method_benchmarks/e_av_pilot.dat and tables/method_benchmarks/e_av_under2.dat in the format of
e_anytime_valid.dat and prints every number. numpy and scipy only.

Benchmark and sequences, those of early_stopping.py, unchanged. The limit state is linear in standard Gaussian space,
with failure when u_1 > beta_r = Phi^{-1}(1 - p_F) and p_F = 1e-4. Repetition Z_i is the mean of N = 50 weighted
failure indicators 1{u > beta_r} phi(u)/q(u), with u drawn independently from the defensive mixture
q = c0 phi + (1 - c0) phi(. - beta_r), c0 = 0.1, so the weights phi/q are at most 1/c0 = 10, E[Z_i] = p_F, and
Var(Z_i) = v p_F^2 with v = 0.0953 computed by quadrature. The R = 2,000 sequences of 400 repetitions come from
numpy's default_rng(20261018) through the same calls, in the same order, as in early_stopping.py, so they are the
same sequences.

Sequence, that of early_stopping.py with a declared value v_d in place of v. After repetition n, a candidate p is
retained if |S_n(p)| < n c_b^2/2 + log(2/delta), where S_n(p) is the sum over i <= n of psi(c_b (Z_i/p - 1)/sqrt(v_d)),
psi(x) = sign(x) log(1 + |x| + x^2/2), c_b = sqrt(2 log(2/delta)/n*) with bets tuned to n* = 100, and delta = 0.05
(two-sided, so the one-sided nominal level is 2.5%). The candidates are 1,600 values, log-spaced from 0.02 p_F to
50 p_F. A false acceptance occurs at the first n >= 2 at which the largest retained candidate is below p_F; each
table gives, for n = 2 to 400, the percentage of the 2,000 sequences with a false acceptance by repetition n.

Declared values of v:
  true v      v_d = v. This curve is that of e_anytime_valid.dat. When tables/ holds e_anytime_valid.dat and
              e_estimated_variance.dat, the script checks this curve and the Student-t curve of early_stopping.py against
              them byte for byte, which confirms that the sequences and their construction are unchanged.
  (a) pilot   v_d = k v_hat, where v_hat = s^2/zbar^2 is the squared sample coefficient of variation (s with ddof = 1)
              of a pilot of 20 repetitions for each sequence (the 2,000 pilots drawn together from
              default_rng(45001)), and k is the 95th percentile of v/v_hat over 100,000 independent pilots of 20
              repetitions, drawn from default_rng(45002) in 20 draws of 5,000 pilots (k = 1.878). The inflation
              factor is thus the benchmark's 95th-percentile ratio of true to pilot variance. The pilot repetitions
              are not part of the sequence and are not counted in n.
  (b) under2  v_d = v/2.
The script also prints, without writing tables, curve (a) with k = 1 (the pilot estimate itself) and with k = 1.5,
and the curve with v under-declared fivefold (v_d = v/5).

Half-width at n = 400. For each sequence, the two ends of the set of candidates retained at n = 400 are found by
bisection in log p (60 steps), not on the grid; the script checks that each lies within one grid step of the grid's
end. The relative half-width is (upper end - lower end)/(2 p_F), and the script prints its mean over the 2,000
sequences for the true v, (a), and (b). As in early_stopping.py, the set is that of n = 400 alone, not intersected with
the sets of earlier n.

Intervals for the shares of sequences are 95% Clopper-Pearson intervals.

Seeds (numpy default_rng):
  20261018    the 2,000 sequences, as in early_stopping.py;
  45001       the pilot of each sequence;
  45002       the 100,000 pilots that set k.
"""
import filecmp
import os
import sys
import tempfile
import time

import numpy as np
from scipy import integrate, stats

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
DATA = os.path.join(HERE, "tables", "method_benchmarks")
T_START = time.time()

# ------------------------------------------------------------ settings of early_stopping.py (unchanged)
rng = np.random.default_rng(20261018)
P = 1e-4
BETA = stats.norm.isf(P)
C0, N, DELTA, TMAX, R, TSTAR = 0.1, 50, 0.05, 400, 2000, 100

# ------------------------------------------------------------ settings of the declared v
PILOT = 20                      # repetitions in each pilot
N_CAL, CAL_DRAW = 100_000, 5000  # pilots that set the inflation factor, drawn 5,000 at a time
Q_CAL = 0.95                    # the inflation factor is this quantile of v / v_hat
SEED_PILOT, SEED_CAL = 45001, 45002
N_HALF = TMAX                   # repetition at which the half-widths are computed
BISECT = 60


def weight(u):
    return stats.norm.pdf(u) / (C0 * stats.norm.pdf(u) + (1 - C0) * stats.norm.pdf(u - BETA))


m2 = integrate.quad(lambda u: weight(u) ** 2 * (C0 * stats.norm.pdf(u) + (1 - C0) * stats.norm.pdf(u - BETA)),
                    BETA, BETA + 12)[0]
V = (m2 - P**2) / N / P**2          # relative variance of one repetition


def draw(shape, gen):
    """early_stopping.py's draw, with the generator as an argument."""
    comp = gen.random(shape) < C0
    u = np.where(comp, gen.standard_normal(shape), BETA + gen.standard_normal(shape))
    return np.where(u > BETA, weight(u), 0.0).mean(axis=-1)


def psi(x):
    return np.sign(x) * np.log1p(np.abs(x) + 0.5 * x * x)


t = np.arange(1, TMAX + 1)
CB = np.sqrt(2 * np.log(2 / DELTA) / TSTAR)      # lambda(p) * sigma(p) = CB for every candidate p
RHS = t * CB**2 / 2 + np.log(2 / DELTA)
PGRID = P * np.logspace(np.log10(0.02), np.log10(50.0), 1600)


def cs_upper(z, v):
    """early_stopping.py's cs_upper with the declared v as an argument. Also returns the grid index of the lower end at
    n = TMAX (for the check of the half-widths) and the number of n with no retained candidate."""
    S = np.cumsum(psi(CB * (z[:, None] / PGRID[None, :] - 1.0) / np.sqrt(v)), axis=0)   # T x M, decreasing in p
    keep = (-S < RHS[:, None]) & (S < RHS[:, None])
    idx = np.where(keep.any(1), len(PGRID) - 1 - np.argmax(keep[:, ::-1], 1), len(PGRID) - 1)
    return PGRID[idx], int(np.argmax(keep[-1])), int((~keep.any(1)).sum())


def false_acceptances(Z, vd):
    """Index of the first false acceptance of each sequence (TMAX if none), the curve, the grid indices of the two
    ends at n = TMAX, and the number of empty sets."""
    first, iu_last, il_last, empty = [], [], [], 0
    for r in range(R):
        ub, il, e = cs_upper(Z[r], vd[r])
        empty += e
        below = (ub < P) & (t >= 2)
        first.append(np.argmax(below) if below.any() else TMAX)
        iu_last.append(int(np.searchsorted(PGRID, ub[-1])))
        il_last.append(il)
    first = np.array(first)
    curve = np.array([(first <= i).mean() for i in range(TMAX)])
    return first, curve, np.array(iu_last), np.array(il_last), empty


def student_t_curve(Z):
    """early_stopping.py's fixed-sample bound with the sample standard deviation and Student-t quantiles."""
    first = []
    for r in range(R):
        z = Z[r]
        zbar = np.cumsum(z) / t
        s = np.sqrt(np.maximum(np.cumsum(z * z) / t - zbar**2, 0) * t / np.maximum(t - 1, 1))
        ub = np.where(t >= 2, zbar + stats.t.ppf(0.975, np.maximum(t - 1, 1)) * s / np.sqrt(t), np.inf)
        below = (ub < P) & (t >= 2)
        first.append(np.argmax(below) if below.any() else TMAX)
    return np.array([(np.array(first) <= i).mean() for i in range(TMAX)])


def cs_ends(Z, vd, n):
    """Ends of the set of candidates retained after repetition n, by bisection in log p (S_n decreases in p)."""
    zn = Z[:, :n]
    rhs = n * CB**2 / 2 + np.log(2 / DELTA)
    sv = np.sqrt(vd)[:, None]

    def S(logp):
        return psi(CB * (zn / np.exp(logp)[:, None] - 1.0) / sv).sum(axis=1)

    ends = []
    for level in (rhs, -rhs):     # S_n = rhs at the lower end and -rhs at the upper end
        lo, hi = np.full(R, np.log(PGRID[0])), np.full(R, np.log(PGRID[-1]))
        if not ((S(lo) > level).all() and (S(hi) < level).all()):
            sys.exit("bisection failed since an end lies outside the candidate range")
        for _ in range(BISECT):
            mid = 0.5 * (lo + hi)
            right = S(mid) > level
            lo, hi = np.where(right, mid, lo), np.where(right, hi, mid)
        ends.append(np.exp(0.5 * (lo + hi)))
    return ends


def table_text(curve):
    """Table in the format of export_benchmark_tables.py: header n pct, integers as str, floats as repr."""
    x = np.asarray(t[1:]).tolist()
    y = np.asarray(100 * curve[1:]).tolist()
    return "n pct\n" + "".join(f"{a} {b!r}\n" for a, b in zip(x, y))


def same_as_stored(curve, name):
    path = folders.table("method_benchmarks", name)
    if not os.path.isfile(path):
        return f"{name} not found; check skipped"
    with tempfile.NamedTemporaryFile("w", suffix=".dat", delete=False) as f:
        f.write(table_text(curve))
    same = filecmp.cmp(f.name, path, shallow=False)
    os.remove(f.name)
    return f"byte-identical to {name}" if same else f"DIFFERS from {name}"


def cp(k, n=R):
    lo, hi = stats.binomtest(int(k), n).proportion_ci(confidence_level=0.95, method="exact")
    return f"[{100 * lo:.2f}, {100 * hi:.2f}]"


# ------------------------------------------------------------ sequences (early_stopping.py's only draw from rng)
Z = draw((R, TMAX, N), rng)
print(f"beta_r = {BETA:.4f}; v = {V:.4f} ({V:.6f}); {R} sequences of {TMAX} repetitions of N = {N} samples")

# ------------------------------------------------------------ inflation factor and pilots
gen_cal = np.random.default_rng(SEED_CAL)
ratio = []
for _ in range(N_CAL // CAL_DRAW):
    zp = draw((CAL_DRAW, PILOT, N), gen_cal)
    ratio.append(V / (zp.var(axis=1, ddof=1) / zp.mean(axis=1) ** 2))
ratio = np.concatenate(ratio)
K = float(np.quantile(ratio, Q_CAL))
print(f"inflation factor k = {K:.4f}, the {100 * Q_CAL:.0f}th percentile of v/v_hat over {N_CAL:,} pilots of "
      f"{PILOT} repetitions (median {np.median(ratio):.3f}; mean of v_hat/v {np.mean(1 / ratio):.4f})")

zp = draw((R, PILOT, N), np.random.default_rng(SEED_PILOT))
v_hat = zp.var(axis=1, ddof=1) / zp.mean(axis=1) ** 2

declared = {
    "true v": np.full(R, V),
    "(a) pilot": K * v_hat,
    "(b) under2": np.full(R, V / 2),
    "pilot, k = 1": 1.0 * v_hat,
    "pilot, k = 1.5": 1.5 * v_hat,
    "v/5": np.full(R, V / 5),
}
d = declared["(a) pilot"] / V
print(f"(a) declared v / true v over the {R} sequences: mean {d.mean():.3f}, median {np.median(d):.3f}, "
      f"5th to 95th percentile {np.quantile(d, 0.05):.3f} to {np.quantile(d, 0.95):.3f}; below 1 in "
      f"{(d < 1).sum()} sequences ({100 * (d < 1).mean():.2f}%), smallest {d.min():.3f}")

# ------------------------------------------------------------ false acceptances
res = {}
print(f"\nfalse acceptances by n (percent of {R} sequences; 95% interval at n = 400)")
for name, vd in declared.items():
    first, curve, iu_last, il_last, empty = false_acceptances(Z, vd)
    res[name] = dict(first=first, curve=curve, iu_last=iu_last, il_last=il_last)
    k400 = int((first < TMAX).sum())
    under = vd < V
    extra = f"; {int((first[under] < TMAX).sum())} of them among the {int(under.sum())} sequences with v_d < v" \
        if 0 < under.sum() < R else ""
    print(f"  {name:15s} n = 10 {100 * curve[9]:5.2f}%, n = 100 {100 * curve[99]:5.2f}%, n = 400 "
          f"{100 * curve[-1]:5.2f}% {cp(k400)} ({k400} of {R}{extra})" + (f"; {empty} empty sets" if empty else ""))
c_t = student_t_curve(Z)
k_t = int(round(R * c_t[-1]))
print(f"  {'Student-t':15s} n = 10 {100 * c_t[9]:5.2f}%, n = 100 {100 * c_t[99]:5.2f}%, n = 400 {100 * c_t[-1]:5.2f}% "
      f"{cp(k_t)} ({k_t} of {R}; nonsequential bound of early_stopping.py with the sample variance; the legend prints "
      f"{100 * c_t[-1]:.1f}%)")
print(f"  true v curve {same_as_stored(res['true v']['curve'], 'e_anytime_valid.dat')}")
print(f"  Student-t curve of early_stopping.py {same_as_stored(c_t, 'e_estimated_variance.dat')}")
over = res["(b) under2"]["curve"] > 0.025
if over.any():
    print(f"  (b) first exceeds 2.5% at n = {int(np.argmax(over)) + 1}")

# ------------------------------------------------------------ half-widths at n = 400
print(f"\nrelative half-width at n = {N_HALF}, (upper end - lower end)/(2 p_F), over the {R} sequences")
hw = {}
for name in ("true v", "(a) pilot", "(b) under2"):
    lo, up = cs_ends(Z, declared[name], N_HALF)
    iu, il = res[name]["iu_last"], res[name]["il_last"]       # grid indices of the grid's ends at n = 400
    if not (0 < il.min() and iu.max() < len(PGRID) - 1 and (PGRID[il - 1] <= lo).all() and (lo <= PGRID[il]).all()
            and (PGRID[iu] <= up).all() and (up <= PGRID[iu + 1]).all()):
        sys.exit(f"half-width check failed for {name}")
    hw[name] = (up - lo) / (2 * P)
    q05, q95 = 100 * np.quantile(hw[name], [0.05, 0.95])
    print(f"  {name:15s} mean {100 * hw[name].mean():.2f}%, median {100 * np.median(hw[name]):.2f}%, "
          f"5th to 95th percentile {q05:.2f}% to {q95:.2f}%")
print(f"  ratio of the mean half-width of (a) to that of the true v {hw['(a) pilot'].mean() / hw['true v'].mean():.3f} "
      f"(median of the ratio for each sequence {np.median(hw['(a) pilot'] / hw['true v']):.3f})")

# ------------------------------------------------------------ tables
os.makedirs(DATA, exist_ok=True)
for name, fname in (("(a) pilot", "e_av_pilot.dat"), ("(b) under2", "e_av_under2.dat")):
    with open(os.path.join(DATA, fname), "w") as f:
        f.write(table_text(res[name]["curve"]))
    print(f"wrote tables/method_benchmarks/{fname}")
print(f"runtime {time.time() - T_START:.0f} s")
