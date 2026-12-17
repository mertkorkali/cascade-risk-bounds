#!/usr/bin/env python3
"""Point-estimate and verified preventive actions on the DC IEEE 118-bus model at 7 PM, against a risk limit, with the
true risk of every action known from a large pool of runs.

Run:   python3 -I dc_model_studies/action_one_hour.py [--procs 30] [--reuse] [--quick]
It needs dl/case118.m (see README). It writes tables/dc_model_studies/f_grid_*.dat and prints every number. numpy and scipy
only. The pool stage (21 actions x 2 x 10^7 runs, 16.46 core-hours in the archived run) is stored in
build/action_one_hour/pool.npz; --reuse reads it and reruns only the replications (about a minute). --quick runs a small
test (2 chunks, 200 replications) into build/action_one_hour_quick/ and writes no table.

Everything below was preset on December 11, 2026, before any run of this script. The action family was chosen after a
probe of the same day (reserve levels 0.10, 0.15, 0.20, and 0.30 at 2 x 10^6 runs each, own seeds, not archived),
which showed that the reserve level moves the risk at 7 PM, not always downward. No other number of this script was
looked at before it ran.

Model. dc_cascade_model.py unchanged (DC quasi-steady-state cascade; ratings 2.5 times the largest base-case flow; linear
costs), at hour h = 19 (7 PM) with the copula loading LAMBDA_H[19].

Actions. The reserve each unit keeps in the dispatch: the DC OPF of dc_cascade_model.py (linear costs, rating limits) is
re-solved with every unit's output capped at (1 - r) Pmax, for the 21 levels r = 0.10, 0.11, ..., 0.30. r = 0.10 is
the model's own dispatch (no action). A larger r spreads output over more units, so more units run with headroom when
an outage hits (in dc_cascade_model.py a unit can pick up load in an island only if it runs). The cost of an action is the
dispatch cost c(r) = cost . Pg(r) in $/h, nondecreasing in r since the feasible set shrinks (checked); its extra
cost is dc(r) = c(r) - c(0.10). The order of the actions by r is therefore their order by cost.

Pool. N_POOL = 2 x 10^7 runs for every action, with common random numbers: run i uses the same standard Gaussian vector
u_i (initiating outages and forecast errors) for every action. The u_i come in 200 chunks of 10^5 rows, chunk k from
numpy default_rng(SeedSequence(20261211).spawn(200)[k]). For every action and run the script keeps ENS when it exceeds
100 MWh (sparse storage).

Risk and limit. Failure: ENS > l = 1,000 MWh. The true risk of action r is its share of failures in the pool, p(r).
The limit is eps = p(0.10)/2, half the no-action risk. The least-cost action that meets it is a* = min{r : p(r) <= eps}.

Population. The replications draw pool runs with replacement, so every draw is an independent draw from the pool's
empirical law, whose risks p(r) are known exactly; p(r) is the "true risk" in the tables. (Drawing without replacement
at n near the pool size would make replications nearly identical.)

Methods. For n in NS, R = 2,000 replications (numpy default_rng(47001 + index of n)):
  (S) Verified action: the check rule of synthetic_actions.py with a finite action set. Checks j = 1, ..., 8 at levels
      delta_j = 0.05 * 2^-j (sum 0.0498). For check j, a new search sample of n draws (the same draws for every action)
      gives each action's failure count; the candidate is the least-cost action whose count is at most
      c_j = floor(n (eps - s_j)), with margin s_j = (2 + j - 1) sqrt(eps (1 - eps)/n) (no candidate, and the check
      fails, if c_j < 0 or no action qualifies); n new verification draws give K ~ Bin(n, p(candidate)) failures;
      the check accepts if the one-sided Clopper-Pearson bound at 1 - delta_j is at most eps. If no check accepts, no
      action is returned (counted; not a violation).
  (P) Point-estimate action: the least-cost action whose count on check 1's search sample is at most floor(n eps)
      (common random numbers with (S)). None if no action qualifies.
  Violation: an action is returned and its true risk exceeds eps.
  Extra cost: 100 (dc(S) - dc(P)) / dc(P), paired over the replications in which both return an action, and
  100 (dc(S) - dc(a*)) / dc(a*) over the replications in which (S) returns an action.

Sampler. Drawing n pool runs with replacement and counting each action's failures is done exactly: the number of draws
that land in F, the runs that fail under at least one action, is m ~ Bin(n, |F|/N_POOL), and those m draws are uniform
on F. The script checks this sampler against brute-force draws of n pool indices (two-sample comparison of the mean
counts, printed).

Seeds: 20261211 (pool), 47001 to 47005 (replications for each n), 47101 (sampler check).
"""
import argparse
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binom, binomtest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import dc_cascade_model as c118  # noqa: E402

DATA = os.path.join(HERE, "tables", "dc_model_studies")
CASE = os.path.join(HERE, "dl", "case118.m")

# ---------------------------------------------------------------- settings (all preset)
H = 19
LAM = float(c118.LAMBDA_H[H])
R_LEVELS = np.round(0.10 + 0.01 * np.arange(21), 2)       # 0.10 ... 0.30
R0_INDEX = 0                                               # r = 0.10, the model's dispatch (no action)
N_CHUNK, CHUNK = 200, 100_000                              # pool: 2 x 10^7 runs for every action
SEED_POOL = 20261211
KEEP_MWH = 100.0                                           # ENS kept when above this (sparse)
L_MAIN = 1000.0                                            # failure threshold (MWh)
L_OTHER = (500.0, 1500.0)                                  # also reported
DELTA, J_MAX, N_SIGMA = 0.05, 8, 2
NS = (100_000, 200_000, 500_000, 1_000_000, 2_000_000)
R_REPS = 2000
SEED_REPS = {n: 47001 + i for i, n in enumerate(NS)}
SEED_CHECK = 47101
ACTION_GROUPS = 3                                          # each pool task runs one chunk for 7 of the 21 actions

G = None
PG = None


def _init():
    """Worker setup: the grid and the dispatch of every action at hour H."""
    global G, PG
    G = c118.Grid118(CASE, verbose=False)
    PG = []
    old = c118.RESERVE
    try:
        for r in R_LEVELS:
            c118.RESERVE = float(r)
            pg, _ = G.dcopf(H)
            PG.append(pg)
    finally:
        c118.RESERVE = old
    PG = np.array(PG)


def pool_task(args):
    k, group, seed_seq = args
    rng = np.random.default_rng(seed_seq)
    U = rng.standard_normal((CHUNK, G.udim))
    out = []
    t0 = time.perf_counter()
    for a in group:
        G.Pg0[H] = PG[a]
        ens = G.simulate(H, LAM, U)["ens"]
        idx = np.flatnonzero(ens > KEEP_MWH)
        out.append((a, (k * CHUNK + idx).astype(np.int64), ens[idx].astype(np.float64)))
    return k, out, time.perf_counter() - t0


def build_pool(procs, n_chunk, build):
    from multiprocessing import get_context
    os.makedirs(build, exist_ok=True)
    children = np.random.SeedSequence(SEED_POOL).spawn(N_CHUNK)[:n_chunk]
    groups = np.array_split(np.arange(len(R_LEVELS)), ACTION_GROUPS)
    tasks = [(k, list(g), children[k]) for k in range(n_chunk) for g in groups]
    idx = [[] for _ in R_LEVELS]
    ens = [[] for _ in R_LEVELS]
    busy = 0.0
    t0 = time.time()
    with get_context("fork").Pool(procs, initializer=_init) as pool:
        for i, (k, out, dt) in enumerate(pool.imap_unordered(pool_task, tasks, chunksize=1)):
            busy += dt
            for a, ii, ee in out:
                idx[a].append(ii)
                ens[a].append(ee)
            if (i + 1) % 60 == 0 or i + 1 == len(tasks):
                print(f"  pool tasks {i + 1}/{len(tasks)}, wall {time.time() - t0:.0f} s, busy {busy / 3600:.2f} core-h",
                      flush=True)
    _init()                                                    # dispatch and costs in the main process
    cost = PG @ G.cost
    arrs = {}
    for a in range(len(R_LEVELS)):
        ii = np.concatenate(idx[a]) if idx[a] else np.zeros(0, np.int64)
        ee = np.concatenate(ens[a]) if ens[a] else np.zeros(0)
        o = np.argsort(ii)
        arrs[f"idx{a}"], arrs[f"ens{a}"] = ii[o], ee[o]
    np.savez_compressed(os.path.join(build, "pool.npz"), n_pool=n_chunk * CHUNK, r=R_LEVELS, cost=cost, pg=PG,
                        busy_core_s=busy, wall_s=time.time() - t0, **arrs)
    print(f"pool stored in {build}/pool.npz ({n_chunk * CHUNK:,} runs for each of {len(R_LEVELS)} actions; "
          f"{busy / 3600:.2f} core-hours, {busy / (n_chunk * CHUNK * len(R_LEVELS)) * 1e3:.4f} ms per run)")


def load_pool(build):
    z = np.load(os.path.join(build, "pool.npz"))
    n_pool = int(z["n_pool"])
    A = len(z["r"])
    idx = [z[f"idx{a}"] for a in range(A)]
    ens = [z[f"ens{a}"] for a in range(A)]
    return n_pool, z["r"], z["cost"], idx, ens, float(z["busy_core_s"])


def thresholds(n, eps):
    se = np.sqrt(eps * (1 - eps) / n)
    c_p = int(np.floor(n * eps))
    assert abs(n * eps - round(n * eps)) > 1e-7 or abs(n * eps - c_p) < 1e-9
    c, k = [], []
    for j in range(1, J_MAX + 1):
        thr = n * eps - (N_SIGMA + j - 1) * np.sqrt(n * eps * (1 - eps))
        if thr >= 0:
            assert abs(thr - round(thr)) > 1e-7, "threshold too close to an integer for floor()"
            c.append(int(np.floor(thr)))
        else:
            c.append(-1)
        dj = DELTA * 2.0 ** -j
        kk = np.arange(c_p + 1)
        ok_cp = beta_dist.ppf(1 - dj, kk + 1, n - kk) <= eps
        ok_dual = binom.cdf(kk, n, eps) <= dj
        assert np.array_equal(ok_cp, ok_dual), "Clopper-Pearson boundary differs between the two computations"
        assert np.all(np.diff(ok_cp.astype(int)) <= 0)
        k.append(int(kk[ok_cp].max()) if ok_cp.any() else -1)
    return dict(se=se, c=c, c_p=c_p, k=k)


class Sampler:
    """Exact counts of each action's failures in n draws with replacement from the pool."""

    def __init__(self, fail_idx, n_pool):
        self.F = np.unique(np.concatenate(fail_idx))                 # runs failing under at least one action
        self.pat = np.zeros((self.F.size, len(fail_idx)), dtype=np.int32)
        for a, ii in enumerate(fail_idx):
            self.pat[np.searchsorted(self.F, ii), a] = 1
        self.q = self.F.size / n_pool
        self.n_pool = n_pool

    def counts(self, rng, n, reps):
        m = rng.binomial(n, self.q, size=reps)
        draws = rng.integers(0, self.F.size, size=int(m.sum()))
        rep = np.repeat(np.arange(reps), m)
        out = np.zeros((reps, self.pat.shape[1]), dtype=np.int64)
        for a in range(self.pat.shape[1]):
            out[:, a] = np.bincount(rep, weights=self.pat[draws, a], minlength=reps)
        return out


def check_sampler(sampler, fail_idx, n_pool, n=100_000, reps=300):
    """Two-sample check of the mean counts: exact sampler against brute-force draws of n pool indices."""
    rng = np.random.default_rng(SEED_CHECK)
    a_ = sampler.counts(rng, n, reps)
    b_ = np.zeros_like(a_)
    for r in range(reps):
        ii = rng.integers(0, n_pool, size=n)
        for a, fi in enumerate(fail_idx):
            if fi.size == 0:
                continue
            pos = np.minimum(np.searchsorted(fi, ii), fi.size - 1)
            b_[r, a] = int((fi[pos] == ii).sum())
    z = (a_.mean(0) - b_.mean(0)) / np.sqrt(a_.var(0, ddof=1) / reps + b_.var(0, ddof=1) / reps + 1e-12)
    return float(np.abs(z).max()), a_.mean(0), b_.mean(0)


def replicate(sampler, p, dc, eps, a_star, n, reps, seed):
    rng = np.random.default_rng(seed)
    th = thresholds(n, eps)
    A = len(p)
    sel_s = np.full(reps, -1)
    acc_at = np.zeros(reps, dtype=int)
    sel_p = np.full(reps, -1)
    active = np.arange(reps)
    samples = np.zeros(reps)
    for j in range(1, J_MAX + 1):
        if active.size == 0:
            break
        cnt = sampler.counts(rng, n, active.size)
        samples[active] += n
        if j == 1:                                            # point estimate on check 1's search sample
            okp = cnt <= th["c_p"]
            sel_p = np.where(okp.any(1), np.argmax(okp, 1), -1)
        cj = th["c"][j - 1]
        if cj < 0:
            continue
        ok = cnt <= cj
        has = ok.any(1)
        cand = np.where(has, np.argmax(ok, 1), -1)
        K = np.full(active.size, np.iinfo(np.int64).max)
        hc = np.flatnonzero(has)
        K[hc] = rng.binomial(n, p[cand[hc]])
        samples[active[hc]] += n
        acc = has & (K <= th["k"][j - 1])
        sel_s[active[acc]] = cand[acc]
        acc_at[active[acc]] = j
        active = active[~acc]
    return dict(sel_s=sel_s, sel_p=sel_p, acc_at=acc_at, samples=samples, th=th)


def cp_ci(k, n):
    lo, hi = binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")
    return 100 * lo, 100 * hi


def mean_ci(x):
    x = np.asarray(x, float)
    if x.size < 2:
        return np.nan, np.nan, np.nan
    m, s = x.mean(), x.std(ddof=1) / np.sqrt(x.size)
    return m, m - 1.96 * s, m + 1.96 * s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=30)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if not os.path.isfile(CASE):
        sys.exit("dl/case118.m not found (see README)")
    t_start = time.time()
    build = os.path.join(HERE, "build", "action_one_hour_quick" if args.quick else "action_one_hour")
    n_chunk = 2 if args.quick else N_CHUNK
    reps = 200 if args.quick else R_REPS
    if not args.reuse:
        print(f"pool: {n_chunk} chunks of {CHUNK:,} runs x {len(R_LEVELS)} actions, {args.procs} processes", flush=True)
        build_pool(args.procs, n_chunk, build)
    n_pool, r, cost, idx, ens, busy = load_pool(build)
    assert np.array_equal(r, R_LEVELS)
    assert np.all(np.diff(cost) >= -1e-6), "dispatch cost must be nondecreasing in r"
    dc = cost - cost[R0_INDEX]
    fail = [ii[ee > L_MAIN] for ii, ee in zip(idx, ens)]
    p = np.array([f.size for f in fail]) / n_pool
    eps = p[R0_INDEX] / 2
    meets = np.flatnonzero(p <= eps)
    if meets.size == 0:
        sys.exit("no action meets the limit in the pool (preset rule: report and stop)")
    a_star = int(meets[0])
    print(f"\npool: {n_pool:,} runs per action; busy {busy / 3600:.2f} core-hours")
    print(f"limit eps = p(0.10)/2 = {eps:.4e} (no-action risk {p[R0_INDEX]:.4e}, {fail[R0_INDEX].size} failures)")
    print(f"least-cost action meeting eps: r = {r[a_star]:.2f}, p = {p[a_star]:.4e}, extra cost "
          f"{dc[a_star]:.1f} $/h = {100 * dc[a_star] / cost[R0_INDEX]:.3f}% of {cost[R0_INDEX]:.0f} $/h")
    print(" r     cost($/h)  extra(%)   P(ENS>500)  P(ENS>1000)  P(ENS>1500)  p/eps")
    for a in range(len(r)):
        pa = [(ens[a] > l).sum() / n_pool for l in (500.0, 1000.0, 1500.0)]
        print(f" {r[a]:.2f}  {cost[a]:9.1f}  {100 * dc[a] / cost[R0_INDEX]:7.3f}   {pa[0]:.4e}  {pa[1]:.4e}  "
              f"{pa[2]:.4e}   {p[a] / eps:.3f}")
    sampler = Sampler(fail, n_pool)
    zmax, ma, mb = check_sampler(sampler, fail, n_pool, reps=100 if args.quick else 300)
    print(f"sampler check at n = 10^5: largest |z| over the {len(r)} actions = {zmax:.2f} (exact sampler against "
          f"brute-force draws; |F| = {sampler.F.size:,}, share of the pool {sampler.q:.3e})")

    rows = []
    for n in NS:
        res = replicate(sampler, p, dc, eps, a_star, n, reps, SEED_REPS[n] + (1000 if args.quick else 0))
        ss, sp = res["sel_s"], res["sel_p"]
        has_s, has_p = ss >= 0, sp >= 0
        vs = has_s & (p[np.maximum(ss, 0)] > eps)
        vp = has_p & (p[np.maximum(sp, 0)] > eps)
        both = has_s & has_p & (dc[np.maximum(sp, 0)] > 0)
        pair = 100 * (dc[ss[both]] - dc[sp[both]]) / dc[sp[both]]
        vs_star = 100 * (dc[ss[has_s]] - dc[a_star]) / dc[a_star]
        row = dict(n=n, reps=reps, P_x=int(vp.sum()), P_none=int((~has_p).sum()), S_x=int(vs.sum()),
                   S_none=int((~has_s).sum()), pair=mean_ci(pair), pair_med=np.median(pair) if pair.size else np.nan,
                   star=mean_ci(vs_star), dcS=mean_ci(100 * dc[ss[has_s]] / cost[R0_INDEX]),
                   dcP=mean_ci(100 * dc[sp[has_p]] / cost[R0_INDEX]),
                   pS=np.mean(p[ss[has_s]] / eps) if has_s.any() else np.nan,
                   pP=np.mean(p[sp[has_p]] / eps) if has_p.any() else np.nan,
                   checks=np.bincount(res["acc_at"], minlength=J_MAX + 1), samples=res["samples"].mean(),
                   selS=np.bincount(ss[has_s], minlength=len(r)), selP=np.bincount(sp[has_p], minlength=len(r)),
                   th=res["th"])
        rows.append(row)
        lo, hi = cp_ci(row["P_x"], reps)
        lo2, hi2 = cp_ci(row["S_x"], reps)
        print(f"\nn = {n:,}: c_P = {row['th']['c_p']}, c_1..c_8 = {row['th']['c']}, k_1..k_8 = {row['th']['k']}")
        print(f"  point estimate: violations {100 * row['P_x'] / reps:.2f}% [{lo:.2f}, {hi:.2f}] ({row['P_x']} of "
              f"{reps}), none {row['P_none']}, mean p/eps of the returned action {row['pP']:.3f}")
        print(f"  verified:       violations {100 * row['S_x'] / reps:.2f}% [{lo2:.2f}, {hi2:.2f}] ({row['S_x']} of "
              f"{reps}), none {row['S_none']}, mean p/eps {row['pS']:.3f}, accepting check counts "
              f"{row['checks'][1:].tolist()}, mean samples {row['samples']:.3g}")
        print(f"  extra cost of verified over point (paired, {both.sum()} reps): mean {row['pair'][0]:.2f}% "
              f"[{row['pair'][1]:.2f}, {row['pair'][2]:.2f}], median {row['pair_med']:.2f}%; over a*: mean "
              f"{row['star'][0]:.2f}%")
        print(f"  extra dispatch cost, % of the no-action cost: verified {row['dcS'][0]:.3f}%, point {row['dcP'][0]:.3f}%"
              f", a* {100 * dc[a_star] / cost[R0_INDEX]:.3f}%")
        print(f"  actions chosen (r: count) verified "
              + ", ".join(f"{r[a]:.2f}:{c}" for a, c in enumerate(row['selS']) if c)
              + " | point " + ", ".join(f"{r[a]:.2f}:{c}" for a, c in enumerate(row['selP']) if c))

    if args.quick:
        print(f"\nquick test done in {time.time() - t_start:.0f} s; no table written")
        return
    os.makedirs(DATA, exist_ok=True)

    def w(name, header, lines):
        with open(os.path.join(DATA, name), "w") as f:
            f.write(header + "\n" + "".join(lines))
        print(f"wrote tables/dc_model_studies/{name}")

    w("f_grid_point_violations.dat", "n pct lo hi count none",
      [f"{x['n']} {100 * x['P_x'] / reps:.2f} {cp_ci(x['P_x'], reps)[0]:.2f} {cp_ci(x['P_x'], reps)[1]:.2f} "
       f"{x['P_x']} {x['P_none']}\n" for x in rows])
    w("f_grid_verified_violations.dat", "n pct lo hi count none",
      [f"{x['n']} {100 * x['S_x'] / reps:.2f} {cp_ci(x['S_x'], reps)[0]:.2f} {cp_ci(x['S_x'], reps)[1]:.2f} "
       f"{x['S_x']} {x['S_none']}\n" for x in rows])
    w("f_grid_extra_cost.dat", "n pct lo hi median vs_astar dcS_pct dcP_pct",
      [f"{x['n']} {x['pair'][0]:.3f} {x['pair'][1]:.3f} {x['pair'][2]:.3f} {x['pair_med']:.3f} {x['star'][0]:.3f} "
       f"{x['dcS'][0]:.4f} {x['dcP'][0]:.4f}\n" for x in rows])
    w("f_grid_actions.dat", "r cost dc_pct p500 p1000 p1500 p_over_eps",
      [f"{r[a]:.2f} {cost[a]:.3f} {100 * dc[a] / cost[R0_INDEX]:.4f} {(ens[a] > 500).sum() / n_pool:.6e} "
       f"{p[a]:.6e} {(ens[a] > 1500).sum() / n_pool:.6e} {p[a] / eps:.4f}\n" for a in range(len(r))])
    print(f"runtime {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
