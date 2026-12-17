#!/usr/bin/env python3
"""Point-estimate and verified actions on a synthetic Gaussian limit state with continuous actions. The summary figure
does not draw this benchmark. action_one_hour.py makes the same comparison on the DC cascade model.

Run:   python3 -I method_benchmarks/synthetic_actions.py
It writes f_*.dat and f_replications.npz in tables/method_benchmarks/ and prints every number.
numpy and scipy only. Every random number comes from the seeds below, so a rerun with the same numpy and scipy
versions reproduces every file and number.

Model (synthetic; nothing here is a power-grid model).
  X ~ N(0, 1). Action a >= 0 (continuous, no grid) at cost c(a) = a. Failure when X > beta0 + a, so the true risk is
  r(a) = 1 - Phi(beta0 + a). Risk limit eps = 1e-4. The least action with r(a) <= eps is a*_cont = z_eps - beta0,
  z_eps = Phi^{-1}(1 - eps). The elasticity e = lambda* eps / c(a*_cont), with lambda* = 1 / |r'(a*_cont)| =
  1 / phi(z_eps), is set to 0.2 by a*_cont = eps / (0.2 phi(z_eps)) and beta0 = z_eps - a*_cont: to first order, a 1%
  stricter limit raises the least cost by 0.2%.

Exact sampler (order statistics, common random numbers).
  On one sample of n draws the failure count N(a) = #{i : X_i > beta0 + a} is nonincreasing in a, and N(a) <= c
  exactly when beta0 + a is at least the (c+1)-th largest draw. With U_i = 1 - Phi(X_i) (i.i.d. uniform), the least
  action a >= 0 with N(a) <= c therefore has true risk min(U_(c+1), r(0)), U_(c+1) the (c+1)-th smallest U_i,
  U_(c+1) ~ Beta(c + 1, n - c). On the same sample and for c' > c, U_(c'+1) = U_(c+1) + (1 - U_(c+1)) B with
  B ~ Beta(c' - c, n - c') independent of U_(c+1), since the n - c - 1 values above U_(c+1) are i.i.d. uniform on
  (U_(c+1), 1). The action with true risk r costs a = isf(r) - beta0 (scipy.stats.norm.isf, accurate in the tail).
  synthetic_actions_test.py checks this sampler against brute-force normal draws.

Methods, for each n (new samples per search and per check), R = 2,000 independent replications:
  (S) Verified action (select-then-verify). se = sqrt(eps (1 - eps) / n). Check j = 1, ..., 8 at level
      delta_j = 0.05 * 2^-j (sum 0.0498): draw a new search sample of n; margin s_j = (n_sigma + j - 1) se, n_sigma = 2
      (each rejection adds one standard error); candidate = least action whose search count is at most
      c_j = floor(n (eps - s_j)) (if c_j < 0 there is no candidate and the check fails); draw n new verification
      samples, K ~ Bin(n, r(candidate)); accept if the one-sided Clopper-Pearson bound beta.ppf(1 - delta_j, K + 1,
      n - K) is at most eps. If no check accepts, no action is returned (counted; not a violation).
  (P) Point-estimate action: least action whose count is at most c_P = floor(n eps) on the search sample of check 1
      (common random numbers with (S)), drawn from the conditional law above with c = c_1, c' = c_P.
      Its exact violation share is P(U_(c_P+1) > eps) = P(Bin(n, eps) <= c_P).
  Violation: an action is returned and its true risk, an exceedance probability, exceeds eps.
  Paired extra cost: 100 (a_S - a_P) / a_P, over the replications that return an action.
  Also: 100 (a_S - a*_cont) / a*_cont.
Also R = 20,000 replications at n = 1e6 (own seed), the main run.

Exact values (no Monte Carlo) by quadrature over the Beta laws above, for comparison: candidate risk at check j
  u_j ~ Beta(c_j + 1, n - c_j); acceptance probability A_j(u) = P(Bin(n, u) <= k_j), k_j the largest count with
  Clopper-Pearson bound <= eps; checks are independent, so P(reach j) = prod_{i<j} (1 - E A_i). The paired mean needs
  the joint law of (u_1, r_P) only, since checks j >= 2 use new samples. Simpson's rule in log u.

The repository does not track f_replications.npz (see .gitignore), since no table or figure reads it and a rerun
rewrites it byte for byte.
"""
import os
import sys
import time

import numpy as np
import scipy
from scipy.stats import beta as beta_dist
from scipy.stats import binom, binomtest, norm

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
DATA = os.path.join(HERE, 'tables', 'method_benchmarks')

# ---------------------------------------------------------------- settings (all preset)
EPS = 1e-4                       # risk limit
ELASTICITY = 0.2                 # e = lambda* eps / c(a*_cont)
DELTA = 0.05                     # total level of the checks
J_MAX = 8                        # checks at levels delta 2^-j, j = 1..J_MAX
N_SIGMA = 2                      # search margin of check 1, in standard errors; check j uses N_SIGMA + j - 1
NS = (100_000, 200_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000)
R = 2000                         # replications for each n
SEEDS = {n: 46001 + i for i, n in enumerate(NS)}   # numpy default_rng seed for each n
N_HEAD, R_HEAD, SEED_HEAD = 1_000_000, 20000, 46101  # main run
SEED_BOOT, SEED_BOOT_HEAD, B_BOOT = 46301, 46302, 4000   # bootstrap intervals of the mean paired cost (a check)
NPTS_1D, NPTS_2D = 8001, 2001    # Simpson nodes (odd) for the exact values

# ---------------------------------------------------------------- derived constants
Z_EPS = norm.isf(EPS)
PHI_Z = norm.pdf(Z_EPS)
LAMBDA_STAR = 1.0 / PHI_Z
Z_HALF = norm.isf(DELTA / 2)


def model(e=ELASTICITY):
    """a*_cont, beta0, and r(0) for elasticity e."""
    a_star = EPS / (e * PHI_Z)
    beta0 = Z_EPS - a_star
    return a_star, beta0, norm.sf(beta0)


A_CONT, BETA0, R0 = model()


def action(risk, beta0):
    """Action (= cost) whose true risk is `risk` (risk <= r(0)); isf is accurate for small tail probabilities."""
    return norm.isf(risk) - beta0


def thresholds(n, n_sigma=N_SIGMA):
    """Search counts c_j (j = 1..J_MAX; -1 = no candidate), c_P, and acceptance counts k_j of the checks."""
    se = np.sqrt(EPS * (1 - EPS) / n)
    c_p = int(round(n * EPS))
    assert abs(n * EPS - c_p) < 1e-9, 'n eps must be an integer here (then floor(n eps) = n eps)'
    c, k = [], []
    for j in range(1, J_MAX + 1):
        thr = n * EPS - (n_sigma + j - 1) * np.sqrt(n * EPS * (1 - EPS))      # n (eps - s_j)
        if thr >= 0:
            assert abs(thr - round(thr)) > 1e-7, f'threshold {thr} too close to an integer for floor()'
            c.append(int(np.floor(thr)))
        else:
            c.append(-1)
        dj = DELTA * 2.0 ** -j
        kk = np.arange(c_p + 1)
        ok_cp = beta_dist.ppf(1 - dj, kk + 1, n - kk) <= EPS                   # Clopper-Pearson bound
        ok_dual = binom.cdf(kk, n, EPS) <= dj                                  # same event by duality
        assert np.array_equal(ok_cp, ok_dual), 'Clopper-Pearson boundary differs between the two computations'
        assert np.all(np.diff(ok_cp.astype(int)) <= 0), 'acceptance must be monotone in the count'
        k.append(int(kk[ok_cp].max()) if ok_cp.any() else -1)
    return dict(se=se, c=c, c_p=c_p, k=k)


# ---------------------------------------------------------------- Monte Carlo (exact sampler)
def run_n(n, reps, seed, e=ELASTICITY, n_sigma=N_SIGMA):
    rng = np.random.default_rng(seed)
    a_star, beta0, r0 = model(e)
    th = thresholds(n, n_sigma)
    c, c_p, kmax = th['c'], th['c_p'], th['k']
    r_s = np.full(reps, np.nan)                  # true risk of the verified action
    acc_at = np.zeros(reps, dtype=np.int64)      # accepting check (0 = no action)
    n_search = np.zeros(reps, dtype=np.int64)    # search samples drawn (checks reached)
    n_verif = np.zeros(reps, dtype=np.int64)     # verification samples drawn (checks with a candidate)
    clamp = 0                                    # candidates at a = 0 (risk capped at r(0)); expected none
    active = np.arange(reps)
    r_p = None
    for j in range(1, J_MAX + 1):
        m = active.size
        if m == 0:
            break
        n_search[active] += 1
        cj = c[j - 1]
        u = rng.beta(cj + 1, n - cj, size=m) if cj >= 0 else None     # U_(c_j+1) of the new search sample
        if j == 1:                                                     # (P) on the same search sample
            if cj >= 0:
                assert c_p > cj
                r_p = u + (1 - u) * rng.beta(c_p - cj, n - c_p, size=m)
            else:
                r_p = rng.beta(c_p + 1, n - c_p, size=m)
        if u is None:
            continue                                                   # no candidate: the check fails
        risk = np.minimum(u, r0)
        clamp += int((u > r0).sum())
        kv = rng.binomial(n, risk)                                     # n new verification samples
        assert np.all(kv < n)
        ub = beta_dist.ppf(1 - DELTA * 2.0 ** -j, kv + 1, n - kv)      # one-sided Clopper-Pearson bound
        acc = ub <= EPS
        assert np.array_equal(acc, kv <= kmax[j - 1])
        n_verif[active] += 1
        r_s[active[acc]] = risk[acc]
        acc_at[active[acc]] = j
        active = active[~acc]
    clamp += int((r_p > r0).sum())
    r_p = np.minimum(r_p, r0)
    ret = acc_at > 0
    a_p = action(r_p, beta0)
    a_s = np.full(reps, np.nan)
    a_s[ret] = action(r_s[ret], beta0)
    assert np.all(a_p > 0)
    return dict(n=n, seed=seed, reps=reps, e=e, n_sigma=n_sigma, th=th, a_star=a_star, r_p=r_p, a_p=a_p, r_s=r_s,
                a_s=a_s, acc_at=acc_at, n_search=n_search, n_verif=n_verif, clamp=clamp)


def cp_two_sided(x, m, conf=0.95):
    a = (1 - conf) / 2
    lo = 0.0 if x == 0 else float(beta_dist.ppf(a, x, m - x + 1))
    hi = 1.0 if x == m else float(beta_dist.ppf(1 - a, x + 1, m - x))
    return lo, hi


def summarize(res, boot_rng):
    n, reps, th = res['n'], res['reps'], res['th']
    se, c_p = th['se'], th['c_p']
    ret = res['acc_at'] > 0
    o = dict(n=n, seed=res['seed'], reps=reps)
    o['rel_hw_z'] = 100 * Z_HALF * se / EPS                          # z_{0.025} se / eps
    o['rel_hw_cp'] = 100 * (c_p - th['k'][0]) / c_p                   # Clopper-Pearson acceptance boundary, check 1
    o['c'] = th['c']
    o['k'] = th['k']
    x = int((res['r_p'] > EPS).sum())
    lo, hi = cp_two_sided(x, reps)
    o.update(P_x=x, P_pct=100 * x / reps, P_lo=100 * lo, P_hi=100 * hi,
             P_exact=100 * binom.cdf(c_p, n, EPS))
    x = int((ret & (res['r_s'] > EPS)).sum())
    lo, hi = cp_two_sided(x, reps)
    o.update(S_x=x, S_pct=100 * x / reps, S_lo=100 * lo, S_hi=100 * hi)
    none = int((~ret).sum())
    lo, hi = cp_two_sided(none, reps)
    o.update(none=none, none_pct=100 * none / reps, none_lo=100 * lo, none_hi=100 * hi)
    pair = 100 * (res['a_s'][ret] - res['a_p'][ret]) / res['a_p'][ret]
    m = pair.size
    sd = pair.std(ddof=1)
    o.update(m=m, pair_mean=pair.mean(), pair_sd=sd, pair_lo=pair.mean() - Z_HALF * sd / np.sqrt(m),
             pair_hi=pair.mean() + Z_HALF * sd / np.sqrt(m), pair_med=np.median(pair),
             pair_p5=np.percentile(pair, 5), pair_p95=np.percentile(pair, 95),
             pair_gt5=100 * np.mean(pair > 5), pair_gt10=100 * np.mean(pair > 10))
    bm = np.empty(B_BOOT)
    for b in range(0, B_BOOT, 500):
        bm[b:b + 500] = pair[boot_rng.integers(0, m, size=(500, m))].mean(1)
    o['pair_boot_lo'], o['pair_boot_hi'] = np.percentile(bm, [2.5, 97.5])
    rel = 100 * (res['a_s'][ret] - res['a_star']) / res['a_star']
    sd = rel.std(ddof=1)
    o.update(star_mean=rel.mean(), star_lo=rel.mean() - Z_HALF * sd / np.sqrt(m),
             star_hi=rel.mean() + Z_HALF * sd / np.sqrt(m), star_med=np.median(rel),
             star_p5=np.percentile(rel, 5), star_p95=np.percentile(rel, 95))
    o['P_star_mean'] = (100 * (res['a_p'] - res['a_star']) / res['a_star']).mean()
    o['tight_pct'] = 100 * ((EPS - res['r_s'][ret]) / EPS).mean()
    o['tight_se'] = ((EPS - res['r_s'][ret]) / se).mean()
    o['j_counts'] = [int((res['acc_at'] == j).sum()) for j in range(1, J_MAX + 1)]
    o['mean_checks'] = res['n_search'].mean()
    o['mean_samples'] = (res['n_search'] + res['n_verif']).mean()   # new samples of (S) per replication, in units of n
    o['clamp'] = res['clamp']
    return o


# ---------------------------------------------------------------- exact values by quadrature
def beta_nodes(a, b, npts, lower=None):
    """Nodes u and weights w with sum(w f(u)) = E[f(U); U > lower], U ~ Beta(a, b), by Simpson's rule in log u over
    [ppf(1e-15), isf(1e-15)]."""
    lo, hi = beta_dist.ppf(1e-15, a, b), beta_dist.isf(1e-15, a, b)
    if lower is not None:
        lo = max(lo, lower)
    if lo >= hi:
        return np.empty(0), np.empty(0)
    x = np.linspace(np.log(lo), np.log(hi), npts)
    u = np.exp(x)
    w = np.ones(npts)
    w[1:-1:2], w[2:-1:2] = 4, 2
    w *= (x[1] - x[0]) / 3 * np.exp(beta_dist.logpdf(u, a, b) + x)
    return u, w


def exact_values(n, e=ELASTICITY, n_sigma=N_SIGMA, npts1=NPTS_1D, npts2=NPTS_2D):
    a_star, beta0, r0 = model(e)
    th = thresholds(n, n_sigma)
    c, c_p, kmax = th['c'], th['c_p'], th['k']

    def acc_prob(j, u):
        return binom.cdf(kmax[j - 1], n, u) if kmax[j - 1] >= 0 else np.zeros_like(u)

    def act(u):
        return action(np.minimum(u, r0), beta0)

    p, viol, g = np.zeros(J_MAX + 1), np.zeros(J_MAX + 1), np.zeros(J_MAX + 1)
    norm_err = 0.0
    for j in range(1, J_MAX + 1):
        if c[j - 1] < 0:
            continue
        u, w = beta_nodes(c[j - 1] + 1, n - c[j - 1], npts1)
        norm_err = max(norm_err, abs(w.sum() - 1))
        aj = acc_prob(j, u)
        p[j] = (w * aj).sum()
        g[j] = (w * aj * act(u)).sum()
        u, w = beta_nodes(c[j - 1] + 1, n - c[j - 1], npts1, lower=EPS)
        viol[j] = (w * acc_prob(j, u)).sum() if u.size else 0.0
    reach = np.ones(J_MAX + 2)
    for j in range(1, J_MAX + 1):
        reach[j + 1] = reach[j] * (1 - p[j])
    acc_dist = np.array([reach[j] * p[j] for j in range(1, J_MAX + 1)])
    p_ret = acc_dist.sum()
    out = dict(n=n, e=e, n_sigma=n_sigma, P_exact=100 * binom.cdf(c_p, n, EPS),
               S_viol=100 * sum(reach[j] * viol[j] for j in range(1, J_MAX + 1)),
               none=100 * (1 - p_ret), acc_dist=acc_dist, mean_checks=reach[1:J_MAX + 1].sum(), norm_err=norm_err)
    out['star_mean'] = 100 * (sum(reach[j] * g[j] for j in range(1, J_MAX + 1)) / p_ret / a_star - 1)
    u, w = beta_nodes(c_p + 1, n - c_p, npts1)
    out['P_star_mean'] = 100 * ((w * act(u)).sum() / a_star - 1)
    # paired mean: joint law of (u_1, r_P) on the search sample of check 1
    c1 = c[0]
    u1, w1 = beta_nodes(c1 + 1, n - c1, npts2)
    bb, wb = beta_nodes(c_p - c1, n - c_p, npts2)
    inv_ap = 1.0 / act(u1[:, None] + (1 - u1[:, None]) * bb[None, :])     # 1 / a_P on the grid
    e_inv = inv_ap @ wb                                                   # E[1 / a_P | u_1]
    a1 = acc_prob(1, u1)
    i1 = (w1 * a1 * act(u1) * e_inv).sum()                                # E[A_1 a(u_1) / a_P]
    i2 = (w1 * (1 - a1) * e_inv).sum()                                    # E[(1 - A_1) / a_P]
    later = 0.0
    for j in range(2, J_MAX + 1):
        later += np.prod(1 - p[2:j]) * g[j]
    out['pair_mean'] = 100 * ((i1 + i2 * later) / p_ret - 1)
    return out


def write_table(path, header, rows, fmt):
    with open(path, 'w') as f:
        f.write(' '.join(header) + '\n')
        for row in rows:
            f.write(' '.join(fm % v for fm, v in zip(fmt, row)) + '\n')


def zstat(mc, sd, m, exact):
    return (mc - exact) / (sd / np.sqrt(m))


def print_row(o, ex):
    print(f"\nn = {o['n']:,} (seed {o['seed']}, {o['reps']:,} replications): relative half-width z se/eps "
          f"{o['rel_hw_z']:.2f}%, Clopper-Pearson acceptance boundary of check 1 {o['rel_hw_cp']:.2f}% "
          f"(c_j = {o['c']}, k_j = {o['k']})")
    print(f"  (P) violations {o['P_x']}/{o['reps']} = {o['P_pct']:.2f}% [{o['P_lo']:.2f}, {o['P_hi']:.2f}] "
          f"(exact {o['P_exact']:.2f}%); mean cost vs a*_cont {o['P_star_mean']:+.3f}% (exact {ex['P_star_mean']:+.3f}%)")
    pv = binomtest(o['S_x'], o['reps'], ex['S_viol'] / 100).pvalue
    print(f"  (S) violations {o['S_x']}/{o['reps']} = {o['S_pct']:.3f}% [{o['S_lo']:.3f}, {o['S_hi']:.3f}] "
          f"(exact {ex['S_viol']:.4f}%, expected count {ex['S_viol'] / 100 * o['reps']:.2f}, binomial p = {pv:.2f}); "
          f"no action {o['none']}/{o['reps']} = {o['none_pct']:.2f}% [{o['none_lo']:.2f}, {o['none_hi']:.2f}] "
          f"(exact {ex['none']:.3f}%)")
    print(f"  paired extra cost of (S) over (P), {o['m']:,} replications with an action: mean {o['pair_mean']:.3f}% "
          f"[{o['pair_lo']:.3f}, {o['pair_hi']:.3f}] (bootstrap [{o['pair_boot_lo']:.3f}, {o['pair_boot_hi']:.3f}]; "
          f"exact {ex['pair_mean']:.3f}%, z = {zstat(o['pair_mean'], o['pair_sd'], o['m'], ex['pair_mean']):+.2f}); "
          f"sd {o['pair_sd']:.2f}; median {o['pair_med']:.3f}%; 5th to 95th percentile {o['pair_p5']:.2f} to "
          f"{o['pair_p95']:.2f}%; share above 5% {o['pair_gt5']:.1f}%, above 10% {o['pair_gt10']:.1f}%")
    print(f"  extra cost of (S) over a*_cont: mean {o['star_mean']:.3f}% [{o['star_lo']:.3f}, {o['star_hi']:.3f}] "
          f"(exact {ex['star_mean']:.3f}%); median {o['star_med']:.3f}%; 5th to 95th percentile {o['star_p5']:.2f} to "
          f"{o['star_p95']:.2f}%")
    print(f"  accepting check j = 1..{J_MAX}: {o['j_counts']} (exact {np.round(ex['acc_dist'] * o['reps'], 1).tolist()}); "
          f"no action {o['none']}; mean checks {o['mean_checks']:.3f} (exact {ex['mean_checks']:.3f}); new samples "
          f"of (S) per replication {o['mean_samples']:.2f} n; mean tightening {o['tight_pct']:.1f}% of eps = "
          f"{o['tight_se']:.2f} se; candidates capped at a = 0: {o['clamp']}")


def main():
    t_start = time.time()
    os.makedirs(DATA, exist_ok=True)
    print(f'synthetic_actions.py: Python {sys.version.split()[0]}, numpy {np.__version__}, scipy {scipy.__version__}')
    print('=== Model (continuous actions)')
    print(f'eps = {EPS:g}; z_eps = {Z_EPS:.6f}; phi(z_eps) = {PHI_Z:.6e}; lambda* = 1/phi(z_eps) = {LAMBDA_STAR:.3f}')
    print(f'a*_cont = eps/(0.2 phi(z_eps)) = {A_CONT:.6f}; beta0 = z_eps - a*_cont = {BETA0:.6f}; '
          f'e = lambda* eps / a*_cont = {LAMBDA_STAR * EPS / A_CONT:.6f}; r(0) = {R0:.4e} = {R0 / EPS:.1f} eps')
    print(f'delta = {DELTA}; levels delta 2^-j, j = 1..{J_MAX}, sum {DELTA * (1 - 2.0 ** -J_MAX):.6f}; '
          f'z_(delta/2) = {Z_HALF:.6f}; n_sigma = {N_SIGMA}; replications {R} (seeds {SEEDS}); main run '
          f'{R_HEAD:,} replications at n = {N_HEAD:,} (seed {SEED_HEAD}); bootstrap seeds {SEED_BOOT}, {SEED_BOOT_HEAD}')

    boot_rng = np.random.default_rng(SEED_BOOT)
    results, exacts, raw = [], [], {}
    for n in NS:
        t0 = time.time()
        res = run_n(n, R, SEEDS[n])
        raw[n] = res
        results.append(summarize(res, boot_rng))
        exacts.append(exact_values(n))
        results[-1]['time'] = time.time() - t0
    t0 = time.time()
    head_res = run_n(N_HEAD, R_HEAD, SEED_HEAD)
    head = summarize(head_res, np.random.default_rng(SEED_BOOT_HEAD))
    ex_head = exacts[NS.index(N_HEAD)]
    head['time'] = time.time() - t0

    # check of the quadrature: fewer nodes give the same values
    chk = exact_values(N_HEAD, npts1=4001, npts2=1001)
    print(f"\nQuadrature check at n = 1e6 (8,001/2,001 against 4,001/1,001 nodes): paired mean {ex_head['pair_mean']:.6f} "
          f"against {chk['pair_mean']:.6f}%; mean cost vs a*_cont {ex_head['star_mean']:.6f} against {chk['star_mean']:.6f}%;"
          f" (S) violations {ex_head['S_viol']:.6f} against {chk['S_viol']:.6f}%; largest normalization error "
          f"{max(x['norm_err'] for x in exacts):.1e}")

    print('\n=== Results by n (percent; violation intervals are two-sided 95% Clopper-Pearson; cost intervals are '
          'mean +- 1.96 sd/sqrt(m))')
    for o, ex in zip(results, exacts):
        print_row(o, ex)
    print(f"\n=== Main run, n = {N_HEAD:,}, {R_HEAD:,} replications ({head['time']:.1f} s)")
    print_row(head, ex_head)

    print('\n=== Summary table (percent)')
    print('n | rel. hw (z / CP) | (P) viol. x/R [CP] (exact) | (S) viol. x/R [CP] | no action | paired cost mean [95%] '
          '| median | 5th-95th | vs a*_cont mean | accepting j = 1..8 | mean checks')
    for o in results + [head]:
        print(f"{o['n']:.0e} ({o['reps']}) | {o['rel_hw_z']:.1f} / {o['rel_hw_cp']:.1f} | {o['P_x']}/{o['reps']} = "
              f"{o['P_pct']:.2f} [{o['P_lo']:.2f}, {o['P_hi']:.2f}] ({o['P_exact']:.2f}) | {o['S_x']}/{o['reps']} "
              f"[{o['S_lo']:.3f}, {o['S_hi']:.3f}] | {o['none']} | {o['pair_mean']:.2f} [{o['pair_lo']:.2f}, "
              f"{o['pair_hi']:.2f}] | {o['pair_med']:.2f} | {o['pair_p5']:.2f}-{o['pair_p95']:.2f} | "
              f"{o['star_mean']:.2f} | {o['j_counts']} | {o['mean_checks']:.3f}")

    print('\n=== Exact values (quadrature), all n')
    print('n | (P) share | (S) violations | no action | paired mean | vs a*_cont | (P) vs a*_cont | accepting j (per 1) | '
          'mean checks')
    for ex in exacts:
        print(f"{ex['n']:.0e} | {ex['P_exact']:.3f} | {ex['S_viol']:.5f} | {ex['none']:.4f} | {ex['pair_mean']:.4f} | "
              f"{ex['star_mean']:.4f} | {ex['P_star_mean']:+.4f} | {np.round(ex['acc_dist'], 4).tolist()} | "
              f"{ex['mean_checks']:.4f}")

    print('\n=== Exact paired mean extra cost at n = 1e6 by elasticity e and margin n_sigma (not plotted)')
    for e in (0.10, 0.15, 0.20):
        row = [exact_values(N_HEAD, e=e, n_sigma=ns) for ns in (1, 2, 3)]
        print(f"  e = {e:.2f}: " + '; '.join(f"n_sigma = {x['n_sigma']}: paired {x['pair_mean']:.2f}%, vs a*_cont "
                                             f"{x['star_mean']:.2f}%, violations {x['S_viol']:.4f}%" for x in row))

    # ---------------------------------------------------------------- data files
    write_table(os.path.join(DATA, 'f_point_violations.dat'), ('n', 'pct', 'lo', 'hi', 'count', 'exact'),
                [(o['n'], o['P_pct'], o['P_lo'], o['P_hi'], o['P_x'], o['P_exact']) for o in results],
                ('%d', '%.2f', '%.2f', '%.2f', '%d', '%.2f'))
    write_table(os.path.join(DATA, 'f_verified_violations.dat'), ('n', 'pct', 'lo', 'hi', 'count', 'none'),
                [(o['n'], o['S_pct'], o['S_lo'], o['S_hi'], o['S_x'], o['none']) for o in results],
                ('%d', '%.2f', '%.2f', '%.2f', '%d', '%d'))
    write_table(os.path.join(DATA, 'f_extra_cost.dat'),
                ('n', 'pct', 'lo', 'hi', 'median', 'p5', 'p95', 'vs_astar'),
                [(o['n'], o['pair_mean'], o['pair_lo'], o['pair_hi'], o['pair_med'], o['pair_p5'], o['pair_p95'],
                  o['star_mean']) for o in results],
                ('%d',) + ('%.3f',) * 7)
    cols = ('n', 'reps', 'seed', 'rel_hw_z', 'rel_hw_cp', 'P_x', 'P_pct', 'P_lo', 'P_hi', 'P_exact', 'S_x', 'S_pct',
            'S_lo', 'S_hi', 'none', 'none_pct', 'm', 'pair_mean', 'pair_lo', 'pair_hi', 'pair_boot_lo',
            'pair_boot_hi', 'pair_sd', 'pair_med', 'pair_p5', 'pair_p95', 'pair_gt5', 'pair_gt10', 'star_mean',
            'star_lo', 'star_hi', 'star_med', 'star_p5', 'star_p95', 'P_star_mean', 'tight_pct', 'tight_se',
            'mean_checks', 'mean_samples')
    fmt = tuple('%d' if c in ('n', 'reps', 'seed', 'P_x', 'S_x', 'none', 'm') else '%.4f' for c in cols)
    hdr = cols + tuple(f'j{j}' for j in range(1, J_MAX + 1))
    rows = [tuple(o[c] for c in cols) + tuple(o['j_counts']) for o in results]
    write_table(os.path.join(DATA, 'f_results_by_n.dat'), hdr, rows, fmt + ('%d',) * J_MAX)
    write_table(os.path.join(DATA, 'f_headline_n1e6.dat'), hdr,
                [tuple(head[c] for c in cols) + tuple(head['j_counts'])], fmt + ('%d',) * J_MAX)
    write_table(os.path.join(DATA, 'f_exact_by_n.dat'),
                ('n', 'P_exact', 'S_viol', 'none', 'pair_mean', 'star_mean', 'P_star_mean', 'mean_checks')
                + tuple(f'j{j}' for j in range(1, J_MAX + 1)),
                [(x['n'], x['P_exact'], x['S_viol'], x['none'], x['pair_mean'], x['star_mean'], x['P_star_mean'],
                  x['mean_checks']) + tuple(x['acc_dist']) for x in exacts],
                ('%d',) + ('%.6f',) * (7 + J_MAX))
    arrays = {}
    for n, res in list(raw.items()) + [('head', head_res)]:
        for key in ('r_p', 'a_p', 'r_s', 'a_s', 'acc_at', 'n_search', 'n_verif'):
            arrays[f'{key}_{n}'] = res[key]
    np.savez_compressed(os.path.join(DATA, 'f_replications.npz'), **arrays)

    # ---------------------------------------------------------------- main numbers
    o6 = results[NS.index(N_HEAD)]
    print('\n=== Main numbers')
    print(f"delta reference line: {100 * DELTA:.0f}%")
    print(f"main run: paired extra cost at n = 1e6 = {head['pair_mean']:.3f}% "
          f"[{head['pair_lo']:.3f}, {head['pair_hi']:.3f}] from {head['m']:,} of {R_HEAD:,} replications, rounded "
          f"{head['pair_mean']:.1f}%; exact {ex_head['pair_mean']:.3f}%")
    print(f"main run: (P) violations {head['P_x']:,}/{R_HEAD:,} = {head['P_pct']:.2f}% [{head['P_lo']:.2f}, "
          f"{head['P_hi']:.2f}] (exact {head['P_exact']:.2f}%); (S) violations {head['S_x']}/{R_HEAD:,} = "
          f"{head['S_pct']:.3f}% [{head['S_lo']:.3f}, {head['S_hi']:.3f}]; no action {head['none']}; median paired "
          f"cost {head['pair_med']:.2f}%, 5th to 95th percentile {head['pair_p5']:.2f} to {head['pair_p95']:.2f}%; "
          f"cost over a*_cont {head['star_mean']:.2f}%")
    print(f"2,000-replication curve at n = 1e6: (P) {o6['P_pct']:.2f}%, (S) {o6['S_x']} of {R}, paired cost "
          f"{o6['pair_mean']:.2f}%")
    print(f"relative half-width at n = 1e6: z se / eps = {o6['rel_hw_z']:.2f}%; Clopper-Pearson boundary "
          f"{o6['rel_hw_cp']:.1f}% ({o6['k'][0]} of {int(N_HEAD * EPS)} expected exceedances)")
    print(f"over all n (2,000 replications): (P) violations {min(o['P_pct'] for o in results):.2f} to "
          f"{max(o['P_pct'] for o in results):.2f}% (exact {min(x['P_exact'] for x in exacts):.2f} to "
          f"{max(x['P_exact'] for x in exacts):.2f}%); (S) violations at most {max(o['S_x'] for o in results)} of {R} "
          f"(largest upper 95% limit {max(o['S_hi'] for o in results):.3f}%); no action at n = 1e5: "
          f"{results[0]['none']} of {R}; paired cost {results[-1]['pair_mean']:.2f} to {results[0]['pair_mean']:.2f}%")
    print(f'\nTotal time {time.time() - t_start:.1f} s; tables written to {DATA}')


if __name__ == '__main__':
    main()
