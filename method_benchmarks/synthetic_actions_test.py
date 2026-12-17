#!/usr/bin/env python3
"""Brute-force check of the exact order-statistic sampler of synthetic_actions.py.

Run:   python3 -I method_benchmarks/synthetic_actions_test.py          (about 10 s on 12 cores)
       python3 -I method_benchmarks/synthetic_actions_test.py large    (40,000 and 10,000 replications, seeds 46211 and 46212; about 1 min)
Every search and verification sample is n standard normal draws; the least action whose search count is at most c is
max(0, X_(c+1) - beta0), X_(c+1) the (c+1)-th largest draw, and the verification count is the number of n new draws
above beta0 + a. The full procedure of synthetic_actions.py ((P) and (S), same thresholds and checks) runs at n =
1e5 (5,000 replications, seed 46201) and n = 1e6 (1,000 replications, seed 46202); each seed is split into 20 blocks by
numpy SeedSequence.spawn. The results are compared with the exact values of synthetic_actions.exact_values (quadrature).
On the search sample of check 1 it also tests the laws used by the sampler: U_(c_1+1) ~ Beta(c_1 + 1, n - c_1),
U_(c_P+1) ~ Beta(c_P + 1, n - c_P), and the gap B = (U_(c_P+1) - U_(c_1+1)) / (1 - U_(c_1+1)) ~ Beta(c_P - c_1,
n - c_P) independent of U_(c_1+1) (Kolmogorov-Smirnov tests and a 10 x 10 chi-square test of the joint law).

The script prints its checks and writes no data files.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest, chi2, kstest, spearmanr

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import synthetic_actions as rf  # noqa: E402

CASES = ((100_000, 5000, 46201), (1_000_000, 1000, 46202))
CASES_LARGE = ((100_000, 40_000, 46211), (1_000_000, 10_000, 46212))
BLOCKS, WORKERS, CHUNK = 20, 12, 10


def kth_largest(x, ks):
    """Values of the (k+1)-th largest entries of each row of x, for each k in ks."""
    n = x.shape[1]
    idx = sorted(n - k - 1 for k in ks)
    part = np.partition(x, idx, axis=1)
    return {k: part[:, n - k - 1] for k in ks}


def block(args):
    n, reps, seed_seq = args
    rng = np.random.default_rng(seed_seq)
    th = rf.thresholds(n)
    c, c_p = th['c'], th['c_p']
    out = dict(u1=np.empty(reps), rp=np.empty(reps), ap=np.empty(reps), rs=np.full(reps, np.nan),
               as_=np.full(reps, np.nan), acc=np.zeros(reps, dtype=np.int64), checks=np.zeros(reps, dtype=np.int64))
    for s in range(0, reps, CHUNK):
        ids = np.arange(s, min(s + CHUNK, reps))
        active = ids.copy()
        for j in range(1, rf.J_MAX + 1):
            if active.size == 0:
                break
            out['checks'][active] += 1
            x = rng.standard_normal((active.size, n))                     # new search sample
            cj = c[j - 1]
            ks = [cj, c_p] if (j == 1 and cj >= 0) else ([c_p] if j == 1 else ([cj] if cj >= 0 else []))
            top = kth_largest(x, ks) if ks else {}
            del x
            if j == 1:
                a_p = np.maximum(top[c_p] - rf.BETA0, 0.0)
                out['ap'][active] = a_p
                out['rp'][active] = rf.norm.sf(rf.BETA0 + a_p)
                out['u1'][active] = rf.norm.sf(top[cj]) if cj >= 0 else np.nan
            if cj < 0:
                continue                                                  # no candidate: the check fails
            a_j = np.maximum(top[cj] - rf.BETA0, 0.0)
            r_j = rf.norm.sf(rf.BETA0 + a_j)
            y = rng.standard_normal((active.size, n))                     # new verification sample
            k = (y > (rf.BETA0 + a_j)[:, None]).sum(axis=1)
            del y
            ub = beta_dist.ppf(1 - rf.DELTA * 2.0 ** -j, k + 1, n - k)
            acc = ub <= rf.EPS
            out['rs'][active[acc]] = r_j[acc]
            out['as_'][active[acc]] = a_j[acc]
            out['acc'][active[acc]] = j
            active = active[~acc]
    return out


def main():
    t_all = time.time()
    print(f'synthetic_actions_test.py: numpy {np.__version__}; blocks {BLOCKS}, workers {WORKERS}')
    for n, reps, seed in (CASES_LARGE if 'large' in sys.argv[1:] else CASES):
        t0 = time.time()
        seqs = np.random.SeedSequence(seed).spawn(BLOCKS)
        per = reps // BLOCKS
        with Pool(WORKERS) as pool:
            parts = pool.map(block, [(n, per, sq) for sq in seqs])
        d = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
        th = rf.thresholds(n)
        c1, c_p = th['c'][0], th['c_p']
        ex = rf.exact_values(n)
        ret = d['acc'] > 0
        print(f'\n=== n = {n:,}: {reps:,} brute-force replications (seed {seed}), {time.time() - t0:.1f} s; '
              f'c_1 = {c1}, c_P = {c_p}')
        # laws used by the sampler (search sample of check 1)
        gap = (d['rp'] - d['u1']) / (1 - d['u1'])
        for name, v, a, b in (('U_(c1+1)', d['u1'], c1 + 1, n - c1), ('U_(cP+1)', d['rp'], c_p + 1, n - c_p),
                              ('gap B', gap, c_p - c1, n - c_p)):
            ks = kstest(v, beta_dist(a, b).cdf)
            print(f'  {name:9s} against Beta({a}, {b}): Kolmogorov-Smirnov D = {ks.statistic:.4f}, p = {ks.pvalue:.3f}')
        rho = spearmanr(d['u1'], gap)
        qu = np.searchsorted(beta_dist.ppf(np.linspace(0.1, 0.9, 9), c1 + 1, n - c1), d['u1'])
        qg = np.searchsorted(beta_dist.ppf(np.linspace(0.1, 0.9, 9), c_p - c1, n - c_p), gap)
        cells = np.bincount(qu * 10 + qg, minlength=100)
        x2 = ((cells - reps / 100) ** 2 / (reps / 100)).sum()
        print(f'  joint law of (U_(c1+1), B): Spearman correlation {rho.correlation:+.4f} (p = {rho.pvalue:.3f}); '
              f'10 x 10 chi-square against independent exact marginals {x2:.1f} on 99 df, p = {chi2.sf(x2, 99):.3f}')
        # procedure
        xp = int((d['rp'] > rf.EPS).sum())
        xs = int((ret & (d['rs'] > rf.EPS)).sum())
        none = int((~ret).sum())
        pair = 100 * (d['as_'][ret] - d['ap'][ret]) / d['ap'][ret]
        star = 100 * (d['as_'][ret] - rf.A_CONT) / rf.A_CONT
        jc = np.bincount(d['acc'], minlength=rf.J_MAX + 1)
        print(f"  (P) violations {xp}/{reps} = {100 * xp / reps:.2f}% (exact {ex['P_exact']:.2f}%, binomial p = "
              f"{binomtest(xp, reps, ex['P_exact'] / 100).pvalue:.3f})")
        print(f"  (S) violations {xs}/{reps} (exact expectation {ex['S_viol'] / 100 * reps:.2f}, p = "
              f"{binomtest(xs, reps, ex['S_viol'] / 100).pvalue:.3f}); no action {none} (exact expectation "
              f"{ex['none'] / 100 * reps:.1f}, p = {binomtest(none, reps, max(ex['none'], 1e-12) / 100).pvalue:.3f})")
        print(f"  accepting check j = 1..5: {jc[1:6].tolist()} (exact {np.round(ex['acc_dist'][:5] * reps, 1).tolist()}); "
              f"mean checks {d['checks'].mean():.3f} (exact {ex['mean_checks']:.3f})")
        for name, v, e in (('paired extra cost', pair, ex['pair_mean']), ('cost over a*_cont', star, ex['star_mean'])):
            se = v.std(ddof=1) / np.sqrt(v.size)
            print(f'  {name}: mean {v.mean():.3f} +- {1.96 * se:.3f}% (exact {e:.3f}%, z = {(v.mean() - e) / se:+.2f}); '
                  f'median {np.median(v):.2f}%')
    print(f'\nTotal time {time.time() - t_all:.1f} s')


if __name__ == '__main__':
    main()
