"""Stratification by initiating-event family, tested on the DC cascade model.

In the stored comparison of hourly_risk.py, plain fixed-level subset simulation (SuS) estimated P(ENS > 1,000 MWh) at
19 h (about 6.3e-4) with 2.2 times the work of direct Monte Carlo, since its Markov chains could not leave their
initiating event. One answer is to stratify by initiating-event family, with a defensive mixture
q = (1 - c) q_pilot + c mu over families and weights mu/q of at most 1/c. This script tests that answer on the same
model, at the same hour, with the same copula, against a direct reference of 1e8 runs, at seven ENS thresholds from
500 to 2,000 MWh, and compares it with direct sampling and with plain SuS rerun at each threshold.

Model (dc_cascade_model.py, unchanged; see its docstring and docs/RESULTS.md). Hour h = 19 (7 PM), hourly copula loading
lam = LAMBDA_H[19] = 0.8. Every run maps a standard Gaussian vector U of dimension 16 to ENS. Its first three entries
(u0, u1, u2) set the initiating outage set F0 exactly through Grid118.initiating, and u3 (the common factor) and
u4, ..., u15 set the zonal forecast errors. At 19 h the solar forecast is zero, so only the six zonal load errors act.

Families and their probabilities mu. There are 17,392 families: no outage, each of the 186 single branches, and each
of the 17,205 unordered pairs of distinct branches. Grid118.initiating gives no outage when Phi(u0) < P_NONE = 0.5,
one branch when 0.5 <= Phi(u0) < 0.75, and two branches otherwise; l1 = floor(186 Phi(u1)) is uniform on the 186
branches, and l2 = floor(185 Phi(u2)), raised by one when it is at least l1, is uniform on the other 185. Hence
  mu(no outage) = 0.5,  mu({l}) = 0.25/186,  mu({a, b}) = 0.25 x 2/(186 x 185),
since each unordered pair arises from exactly two ordered pairs (l1, l2). Stage "mu" checks the map by enumeration,
checks that the representative inputs below give every family exactly, and compares the family counts of 1e7 draws
of Grid118.initiating (seed 20261211) and of the 1e8 reference runs with mu by chi-square tests.

Drawing within a family. The forecast errors are independent of (u0, u1, u2), so the conditional law of ENS given
F0 = F is obtained by setting (u0, u1, u2) to values that map to F and drawing u3, ..., u15 from N(0, I). The
representatives are u0 = Phi^-1(0.25), Phi^-1(0.625), or Phi^-1(0.875) for no outage, one branch, or two branches,
u1 = Phi^-1((l1 + 0.5)/186), and, for a pair {a, b} with a < b, l1 = a and u2 = Phi^-1((b - 1 + 0.5)/185).

Two designs, which differ only in the screen.
  A  Screen at the median forecast (u3 = ... = u15 = 0), one run per family (17,392 runs), with score z = ENS_med/l.
     This design was fixed before the reference was examined.
  B  Screen at the median forecast and at a high-load point (u3 = Phi^-1(0.99) = 2.3263, the common factor at its
     99th percentile, so every zonal load is 5.7% above its forecast; u4 = ... = u15 = 0), two runs per family
     (34,784 runs), with score z = max(ENS_med, ENS_high)/l. Design B was chosen after the reference showed that
     design A's screen missed pairs that shed about 600 MWh at the median forecast but more than 1,750 MWh at high
     load; no other setting was changed, and no further design was tried.
Both screens are deterministic, so they are computed once; their runs are counted in full in every repetition and
at every threshold, although one screen serves all thresholds of the hour.

Stages and parameters (all seeds are numpy SeedSequence entropies; children come from SeedSequence(seed).spawn).
  ref     Direct reference of N_REF = 1e8 runs in 1,000 chunks of 1e5, chunk i drawing from child i of
          SeedSequence(20261210). Records the counts of ENS > l on a grid of l from 0 to 4,000 MWh in steps of
          10 MWh and on the threshold grid of hourly_risk.py, the draws and exceedances of every family at 13
          thresholds, and every run with ENS > 300 MWh (value, family, chunk, row). The model's own initiating map
          is compared with the family index of every run. Seconds per run are the simulation time of the chunks
          (each worker on one core) over N_REF; a separate single-process timing, with no other process running,
          uses 5 chunks of 1e5 drawn from child 0 of SeedSequence(20261214).
  screen  The screens of designs A and B (17,392 runs at each of the two points).
  strat   Family-stratified estimator, for each design and each threshold l in THRESHOLDS = 500, 750, 1,000,
          1,250, 1,500, 1,750, and 2,000 MWh, with R_STRAT = 1,000 independent repetitions; repetition r at the
          j-th threshold draws from child r of child j of SeedSequence(20261212) for design A and of
          SeedSequence(20261216) for design B. Each repetition, with nothing taken from the reference,
            (i) sorts the families by the screen score z into the tiers T1 = [0.5, 0.75), T2 = [0.75, 1), and
                T3 = [1, infinity), and the rest, z < 0.5;
           (ii) fits a fresh pilot, M_PILOT = 100 runs in each nonempty tier (families drawn in proportion to mu
                within the tier, forecast errors from N(0, I)), with x exceedances giving pi_T = (x + 0.5)/(M_PILOT + 1);
          (iii) sets q_pilot(F) = a_T mu(F)/mu(T) for F in tier T, with a_T proportional to mu(T) pi_T^(1/2) (the
                allocation that minimizes the variance when each drawn family gets one forecast-error draw), and
                q_pilot = 0 on the rest, then q = (1 - C_DEF) q_pilot + C_DEF mu with C_DEF = 0.1, so mu/q <= 10;
           (iv) draws N_MAIN = 4,000 families from q, one forecast-error draw each, and returns the mean of
                Y = (mu/q) 1{ENS > l}, which is unbiased for any pilot.
          Runs counted in each repetition are the screen, the pilot (100 for each nonempty tier), and N_MAIN. The
          runs for a 10% CoV are the screen and pilot runs plus N_MAIN (CoV/0.1)^2, with CoV the standard deviation
          over the mean of the R_STRAT estimates; the main stage is a mean of independent draws given q, so its
          variance scales as 1/N_MAIN exactly. Intervals for the CoV and the runs come from 10,000 bootstrap
          resamples of the repetitions (seed 20261215). The reference's exceedance share of each family, pi(F),
          enters only afterwards, in the variance that each repetition's q implies, sum over F of mu(F)^2 pi(F)/q(F)
          minus p^2 for one main draw (the "implied" columns). It includes the draws too rare for 1,000 repetitions
          to contain, and its 95% intervals come from 2,000 redraws of each family's reference exceedance count from
          a Poisson law with the observed mean (seed 20261217).
  sus     Plain fixed-level SuS rerun at each threshold of THRESHOLDS, the sampler of hourly_risk.py unchanged
          (3,000 samples per level, conditional-sampling moves with rho = 0.8, joint move of the initiating
          inputs with probability 0.25), R_SUS = 100 repetitions per threshold, repetition r at the j-th threshold
          drawing from child r of child j of SeedSequence(20261213). Its levels follow the rule of hourly_risk.py
          (conditional probabilities near 0.25 on its threshold grid), applied to the reference curve; the levels
          and the reference used to set them are not counted in its cost, as in the stored study. At 1,000 MWh the
          rule gives the stored study's levels (0, 420, 710, 920, and 1,000 MWh). Runs for a 10% CoV are the mean
          runs times (CoV/0.1)^2.
  tables  Writes tables/dc_model_studies/d_grid_*.dat and prints every number.
Cost is counted in model runs, the unit of the cost estimates of surrogate_bias_and_cost.py (an assumed 11 s per accurate
run). In this vectorized DC code, runs that share an outage set are solved together, and half of the direct runs have no
outage, so a direct run takes far less time than a run of the stratified estimator, most of whose runs start from
distinct pairs; stage "tables" also prints the seconds per run of each estimator.

Usage, from the repository folder (needs dl/case118.m, as hourly_risk.py does):
python3 -I dc_model_studies/stratified_sampling_one_hour.py with
  no option     all stages (about 46 minutes with 29 worker processes)
  --procs 8     the same with 8 worker processes
  --reuse       reuse the stage results stored in build/grid_strat/ (about 10 seconds, writes the tables again)
  --quick       small sizes, to test the code (writes no tables)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"                      # one thread per process; multithreaded BLAS is slow on these solves
import sys, json, time, argparse
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
from scipy.special import ndtr, ndtri
from scipy import stats
from dc_cascade_model import Grid118, LAMBDA_H, P_NONE, P_ONE, MAX_GEN

# ------------------------------------------------------------------ parameters (stated in the docstring)
H = 19
LAM = float(LAMBDA_H[H])
SEED_REF, SEED_MU, SEED_STRAT, SEED_SUS, SEED_TIME, SEED_BOOT = 20261210, 20261211, 20261212, 20261213, 20261214, 20261215
SEED_BOOT_REF = 20261217                  # Poisson resampling of the reference's exceedance counts by family
SEED_STRAT_B = 20261216
U3_HIGH = float(ndtri(0.99))             # high-load screen point: common factor at its 99th percentile
DESIGNS = (("A", ("median",), SEED_STRAT), ("B", ("median", "high"), SEED_STRAT_B))
N_REF, REF_CHUNK, REF_CHUNKS_PER_TASK = 10 ** 8, 10 ** 5, 5
N_MU = 10 ** 7
L_GRID = np.arange(0.0, 4000.0 + 1e-9, 10.0)                                   # reference curve (MWh)
LGRID_HOURLY = np.concatenate([[0.0], np.logspace(0, np.log10(4000), 97)])      # threshold grid of hourly_risk.py
L_FAM = np.array([0, 100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 3000], float)
THRESHOLDS = np.array([500, 750, 1000, 1250, 1500, 1750, 2000], float)
TAIL_MIN = 300.0
TIER_EDGES = (0.5, 0.75, 1.0)            # T1 = [0.5, 0.75), T2 = [0.75, 1), T3 = [1, inf) in z = ENS0/l
M_PILOT = 100
C_DEF = 0.1
N_MAIN = 4000
R_STRAT = 1000
R_SUS, SUS_NS, SUS_RHO, SUS_PJOINT = 100, 3000, 0.8, 0.25
SUS_STORED_LEVELS = [0.0, 420.0, 710.0, 920.0, 1000.0]
N_TIME_CHUNKS = 5
N_BOOT = 10000
N_BOOT_REF = 2000
Z95 = 1.959964
BUILD = os.path.join(HERE, "build", "grid_strat")
PGF = os.path.join(HERE, "tables", "dc_model_studies")
G = SCORE = MU = REP = None               # Grid118, screen score of each design, mu, and family inputs of each process


def _init(score=None):
    global G, SCORE, MU, REP
    G = Grid118(os.path.join(HERE, "dl", "case118.m"), verbose=False)
    MU = mu_exact(G.nl)
    REP = representatives(G.nl)
    SCORE = score


# ------------------------------------------------------------------ families
def n_families(nl):
    return 1 + nl + nl * (nl - 1) // 2


def pair_index(a, b, nl):
    """Index of the unordered pair a < b in lexicographic order."""
    return a * (2 * nl - a - 1) // 2 + (b - a - 1)


def family_list(nl):
    return [()] + [(l,) for l in range(nl)] + [(a, b) for a in range(nl) for b in range(a + 1, nl)]


def family_index(U, nl):
    """Family of each row of U, with the formulas of Grid118.initiating."""
    p = ndtr(U[:, 0])
    one = (p >= P_NONE) & (p < P_NONE + P_ONE)
    two = p >= P_NONE + P_ONE
    l1 = np.minimum((ndtr(U[:, 1]) * nl).astype(int), nl - 1)
    l2 = np.minimum((ndtr(U[:, 2]) * (nl - 1)).astype(int), nl - 2)
    l2 = l2 + (l2 >= l1)
    fam = np.zeros(U.shape[0], dtype=np.int64)
    fam[one] = 1 + l1[one]
    a, b = np.minimum(l1, l2), np.maximum(l1, l2)
    fam[two] = 1 + nl + pair_index(a[two], b[two], nl)
    return fam, one, two, l1, l2


def mu_exact(nl):
    mu = np.empty(n_families(nl))
    mu[0] = P_NONE
    mu[1:1 + nl] = P_ONE / nl
    mu[1 + nl:] = (1.0 - P_NONE - P_ONE) * 2.0 / (nl * (nl - 1))
    return mu


def representatives(nl):
    """(u0, u1, u2) of each family (rows in family-index order)."""
    fams = family_list(nl)
    R = np.zeros((len(fams), 3))
    for i, F in enumerate(fams):
        if len(F) == 0:
            R[i, 0] = ndtri(0.25)
        elif len(F) == 1:
            R[i, 0], R[i, 1] = ndtri(0.625), ndtri((F[0] + 0.5) / nl)
        else:
            a, b = F
            R[i, 0], R[i, 1], R[i, 2] = ndtri(0.875), ndtri((a + 0.5) / nl), ndtri((b - 1 + 0.5) / (nl - 1))
    return R


def families_from_out(out):
    """Family index from the n x nl outage matrix of Grid118.initiating (independent of family_index)."""
    n, nl = out.shape
    rows, cols = np.nonzero(out)
    cnt = np.bincount(rows, minlength=n)
    first = np.full(n, -1)
    second = np.full(n, -1)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    has1 = cnt >= 1
    first[has1] = cols[start[has1]]
    has2 = cnt == 2
    second[has2] = cols[start[has2] + 1]
    fam = np.zeros(n, dtype=np.int64)
    fam[cnt == 1] = 1 + first[cnt == 1]
    fam[has2] = 1 + nl + pair_index(first[has2], second[has2], nl)
    return fam, cnt


# ------------------------------------------------------------------ stage "mu"
def mu_task(args):
    seq, n = args
    rng = np.random.default_rng(seq)
    U = rng.standard_normal((n, G.udim))
    out, ninit = G.initiating(U)
    fam, cnt = families_from_out(out)
    assert np.array_equal(cnt, ninit)
    fam2 = family_index(U, G.nl)[0]
    return np.bincount(fam, minlength=n_families(G.nl)), int(np.sum(fam != fam2))


def chi2_check(counts, probs, label):
    n = counts.sum()
    e = n * probs
    x2 = float(np.sum((counts - e) ** 2 / e))
    df = len(counts) - 1
    pval = float(stats.chi2.sf(x2, df))
    print(f"    {label}: chi-square {x2:.1f} on {df} degrees of freedom, p = {pval:.3f} (n = {n})")
    return dict(chi2=x2, df=df, p=pval, n=int(n))


def stage_mu(pool, nproc, quick):
    print("=" * 100)
    nl = G.nl
    NF = n_families(nl)
    mu = mu_exact(nl)
    # enumeration of the ordered map (l1, l2') -> unordered pair
    cnt = np.zeros(NF, int)
    for l1 in range(nl):
        for l2p in range(nl - 1):
            l2 = l2p + (l2p >= l1)
            a, b = min(l1, l2), max(l1, l2)
            assert a != b
            cnt[1 + nl + pair_index(a, b, nl)] += 1
    enum_ok = bool(np.all(cnt[1 + nl:] == 2))
    # representatives map to their families exactly
    Rep = representatives(nl)
    U = np.zeros((NF, G.udim))
    U[:, :3] = Rep
    out, ninit = G.initiating(U)
    fam_rep, _ = families_from_out(out)
    rep_ok = bool(np.array_equal(fam_rep, np.arange(NF))) and bool(np.array_equal(family_index(U, nl)[0], np.arange(NF)))
    fl = family_list(nl)
    rep_ok = rep_ok and all(tuple(np.flatnonzero(out[i])) == fl[i] for i in range(NF))
    print(f"mu: {NF} families (1 + {nl} + {nl * (nl - 1) // 2}); mu(no outage) = {mu[0]}, mu(single) = {mu[1]:.10e}, "
          f"mu(pair) = {mu[-1]:.10e}; sum = {mu.sum():.15f}")
    print(f"  every unordered pair arises from exactly 2 ordered (l1, l2): {enum_ok}; representatives give every family "
          f"exactly: {rep_ok}")
    n_mu = 10 ** 5 if quick else N_MU
    seqs = np.random.SeedSequence(SEED_MU).spawn(100)
    per = n_mu // 100
    res = pool.map(mu_task, [(s, per) for s in seqs])
    counts = sum(r[0] for r in res)
    mism = sum(r[1] for r in res)
    print(f"  empirical check on {n_mu:.0e} draws of Grid118.initiating (seed {SEED_MU}); family_index disagrees with "
          f"the model's outage sets in {mism} draws")
    chk = dict(n=int(n_mu), mismatch=int(mism), enum_ok=enum_ok, rep_ok=rep_ok,
               share_none=float(counts[0] / n_mu), share_one=float(counts[1:1 + nl].sum() / n_mu),
               share_two=float(counts[1 + nl:].sum() / n_mu))
    print(f"    shares: none {chk['share_none']:.6f}, one {chk['share_one']:.6f}, two {chk['share_two']:.6f} "
          f"(exact 0.5, 0.25, 0.25)")
    classes = np.array([counts[0], counts[1:1 + nl].sum(), counts[1 + nl:].sum()])
    chk["classes"] = chi2_check(classes, np.array([0.5, 0.25, 0.25]), "classes (none, one, two)")
    chk["singles"] = chi2_check(counts[1:1 + nl], np.full(nl, 1.0 / nl), "single branches given one outage")
    chk["pairs"] = chi2_check(counts[1 + nl:], np.full(NF - 1 - nl, 1.0 / (NF - 1 - nl)), "pairs given two outages")
    chk["all"] = chi2_check(counts, mu, "all families against mu")
    return dict(mu_check=chk)


# ------------------------------------------------------------------ stage "ref"
def ref_task(args):
    chunk_ids, seqs, chunk = args
    nl, NF = G.nl, n_families(G.nl)
    agg = dict(cnt_grid=np.zeros(len(L_GRID), np.int64), cnt_lgrid=np.zeros(len(LGRID_HOURLY), np.int64),
               fam_n=np.zeros(NF, np.int64), fam_k=np.zeros((NF, len(L_FAM)), np.int64),
               ngen_hist=np.zeros(MAX_GEN + 2, np.int64), capped=0, sim_s=0.0, mismatch=0,
               chunk_ids=[], chunk_counts=[], chunk_sim_s=[], tail_ens=[], tail_fam=[], tail_chunk=[], tail_row=[])
    for cid, ss in zip(chunk_ids, seqs):
        rng = np.random.default_rng(ss)
        U = rng.standard_normal((chunk, G.udim))
        t0 = time.perf_counter()
        r = G.simulate(H, LAM, U)
        dt = time.perf_counter() - t0
        ens = r["ens"]
        fam, one, two, l1, l2 = family_index(U, nl)
        out, ninit = G.initiating(U)
        bad = (out.sum(1) != ninit) | (ninit != one + 2 * two)
        sel = one | two
        bad[sel] |= ~out[np.flatnonzero(sel), l1[sel]]
        bad[two] |= ~out[np.flatnonzero(two), l2[two]]
        agg["mismatch"] += int(bad.sum())
        es = np.sort(ens)
        agg["cnt_grid"] += chunk - np.searchsorted(es, L_GRID, side="right")
        agg["cnt_lgrid"] += chunk - np.searchsorted(es, LGRID_HOURLY, side="right")
        agg["fam_n"] += np.bincount(fam, minlength=NF)
        for j, l in enumerate(L_FAM):
            agg["fam_k"][:, j] += np.bincount(fam[ens > l], minlength=NF)
        agg["ngen_hist"] += np.bincount(np.minimum(r["ngen"], MAX_GEN + 1), minlength=MAX_GEN + 2)
        agg["capped"] += int(r["capped"].sum())
        agg["sim_s"] += dt
        agg["chunk_ids"].append(cid)
        agg["chunk_counts"].append([int(np.sum(ens > l)) for l in THRESHOLDS])
        agg["chunk_sim_s"].append(dt)
        t = np.flatnonzero(ens > TAIL_MIN)
        agg["tail_ens"].append(ens[t]); agg["tail_fam"].append(fam[t].astype(np.int32))
        agg["tail_chunk"].append(np.full(len(t), cid, np.int32)); agg["tail_row"].append(t.astype(np.int32))
    for k in ("tail_ens", "tail_fam", "tail_chunk", "tail_row"):
        agg[k] = np.concatenate(agg[k])
    return agg


def stage_ref(pool, nproc, quick):
    n_ref, chunk = (2 * 10 ** 5, 10 ** 4) if quick else (N_REF, REF_CHUNK)
    nchunk = n_ref // chunk
    seqs = np.random.SeedSequence(SEED_REF).spawn(nchunk)
    tasks = [(list(range(i, min(i + REF_CHUNKS_PER_TASK, nchunk))), seqs[i:i + REF_CHUNKS_PER_TASK], chunk)
             for i in range(0, nchunk, REF_CHUNKS_PER_TASK)]
    t0 = time.time()
    res = []
    for k, a in enumerate(pool.imap_unordered(ref_task, tasks)):
        res.append(a)
        if (k + 1) % 20 == 0:
            print(f"  reference: {k + 1}/{len(tasks)} tasks, {time.time() - t0:.0f} s", flush=True)
    wall = time.time() - t0
    tot = {k: sum(a[k] for a in res) for k in ("cnt_grid", "cnt_lgrid", "fam_n", "fam_k", "ngen_hist", "capped",
                                                "sim_s", "mismatch")}
    order = np.argsort(np.concatenate([a["chunk_ids"] for a in res]))
    chunk_counts = np.concatenate([np.array(a["chunk_counts"]) for a in res])[order]
    chunk_sim_s = np.concatenate([np.array(a["chunk_sim_s"]) for a in res])[order]
    tails = {k: np.concatenate([a[k] for a in res]) for k in ("tail_ens", "tail_fam", "tail_chunk", "tail_row")}
    o = np.lexsort((tails["tail_row"], tails["tail_chunk"]))
    tails = {k: v[o] for k, v in tails.items()}
    ref = dict(n=n_ref, chunk=chunk, wall_s=wall, nproc=nproc, chunk_counts=chunk_counts, chunk_sim_s=chunk_sim_s,
               **tot, **tails)
    return ref


def time_task(args):
    seq, chunk, k = args
    rng = np.random.default_rng(seq)
    out = []
    for _ in range(k):
        U = rng.standard_normal((chunk, G.udim))
        t0 = time.perf_counter()
        G.simulate(H, LAM, U)
        out.append(time.perf_counter() - t0)
    return out


# ------------------------------------------------------------------ stage "screen"
def stage_screen():
    """Every family at the median forecast (all errors zero) and at the high-load point (u3 = U3_HIGH, others zero)."""
    nl, NF = G.nl, n_families(G.nl)
    out = {}
    for name, u3 in (("median", 0.0), ("high", U3_HIGH)):
        U = np.zeros((NF, G.udim))
        U[:, :3] = representatives(nl)
        U[:, 3] = u3
        t0 = time.perf_counter()
        r = G.simulate(H, LAM, U)
        out[name] = dict(ens=r["ens"], ngen=r["ngen"], sim_s=time.perf_counter() - t0)
    return out


# ------------------------------------------------------------------ stage "strat"
def tiers_for(ens0, l):
    z = ens0 / l
    tier = np.full(len(ens0), -1)
    for t, lo in enumerate(TIER_EDGES):
        hi = TIER_EDGES[t + 1] if t + 1 < len(TIER_EDGES) else np.inf
        tier[(z >= lo) & (z < hi)] = t
    return tier


def strat_task(args):
    """One repetition of the family-stratified estimator at threshold l: fresh pilot, q, and main stage."""
    design, l, rep, seq, n_main, m_pilot = args
    rng = np.random.default_rng(seq)
    mu, NF, nt = MU, len(MU), len(TIER_EDGES)
    tier = tiers_for(SCORE[design], l)
    x, m, a_raw, muT = np.zeros(nt, int), np.zeros(nt, int), np.zeros(nt), np.zeros(nt)
    t0 = time.perf_counter()
    for t in range(nt):                                   # pilot: m_pilot runs in each nonempty tier
        mem = np.flatnonzero(tier == t)
        if mem.size == 0:
            continue
        muT[t] = mu[mem].sum()
        f = rng.choice(mem, size=m_pilot, p=mu[mem] / muT[t])
        U = np.empty((m_pilot, G.udim))
        U[:, :3] = REP[f]
        U[:, 3:] = rng.standard_normal((m_pilot, G.udim - 3))
        ens = G.simulate(H, LAM, U)["ens"]
        x[t], m[t] = int(np.sum(ens > l)), m_pilot
        a_raw[t] = muT[t] * np.sqrt((x[t] + 0.5) / (m_pilot + 1))
    a = a_raw / a_raw.sum() if a_raw.sum() > 0 else np.zeros(nt)
    qp = np.zeros(NF)
    for t in range(nt):
        if a[t] > 0:
            mem = tier == t
            qp[mem] = a[t] * mu[mem] / muT[t]
    q = (1.0 - C_DEF) * qp + C_DEF * mu if a.sum() > 0 else mu.copy()
    q = q / q.sum()
    f = rng.choice(NF, size=n_main, p=q)                  # main stage: families from q, one error draw each
    U = np.empty((n_main, G.udim))
    U[:, :3] = REP[f]
    U[:, 3:] = rng.standard_normal((n_main, G.udim - 3))
    ens = G.simulate(H, LAM, U)["ens"]
    sim_s = time.perf_counter() - t0
    w = mu[f] / q[f]
    hit = ens > l
    Y = w * hit
    grp = np.where(tier[f] >= 0, tier[f], nt)            # 0..nt-1 the tiers, nt the rest
    return dict(design=design, l=float(l), rep=int(rep), est=float(Y.mean()), var_y=float(Y.var(ddof=1)), k=int(hit.sum()),
                x=x.tolist(), m=m.tolist(), a=a.tolist(),
                contrib=[float(Y[grp == g].sum() / n_main) for g in range(nt + 1)],
                draws=np.bincount(grp, minlength=nt + 1).tolist(), hits=np.bincount(grp[hit], minlength=nt + 1).tolist(),
                wmax=float(w.max()), wmax_hit=float(w[hit].max()) if hit.any() else 0.0,
                pilot_runs=int(m.sum()), main_runs=int(n_main), sim_s=sim_s)


# ------------------------------------------------------------------ stage "sus" (sampler of hourly_risk.py)
def sus_fixed(g, rng, levels, ns=SUS_NS, rho=SUS_RHO, p_joint=SUS_PJOINT):
    """One fixed-level SuS estimate, as sus_fixed in hourly_risk.py with rng, levels, and the grid passed in."""
    U = g.sample_u(rng, ns)
    Y = g.simulate(H, LAM, U)["ens"]
    cost, p, cond, acc = ns, 1.0, [], []
    for j, b in enumerate(levels):
        ok = Y > b
        pj = float(ok.mean())
        cond.append(pj)
        p *= pj
        if j == len(levels) - 1 or pj == 0.0:
            break
        cur, cury = U[ok].copy(), Y[ok].copy()
        nseed = len(cur)
        steps = int(np.ceil((ns - nseed) / nseed))
        Us, Ys, nacc, nprop = [cur.copy()], [cury.copy()], 0, 0
        for _ in range(steps):
            prop = rho * cur + np.sqrt(1 - rho * rho) * rng.standard_normal(cur.shape)
            keep_event = rng.random(len(cur)) >= p_joint
            prop[keep_event, :3] = cur[keep_event, :3]
            y = g.simulate(H, LAM, prop)["ens"]
            cost += len(prop)
            a = y > b
            nacc += int(a.sum()); nprop += len(a)
            cur = np.where(a[:, None], prop, cur)
            cury = np.where(a, y, cury)
            Us.append(cur.copy()); Ys.append(cury.copy())
        acc.append(nacc / nprop)
        U, Y = np.concatenate(Us)[:ns], np.concatenate(Ys)[:ns]
    return p, cond, cost, acc


def sus_task(args):
    key, rep, seq, levels, ns = args
    rng = np.random.default_rng(seq)
    t0 = time.perf_counter()
    p, cond, cost, acc = sus_fixed(G, rng, levels, ns=ns)
    return dict(key=key, rep=rep, p=p, cond=cond, cost=cost, acc=acc, sim_s=time.perf_counter() - t0)


def sus_levels(cnt_grid, cnt_lgrid, n, l_star):
    """Level rule of hourly_risk.py (conditional probabilities near 0.25 on its threshold grid LGRID_HOURLY, levels
    rounded to 10 MWh), applied to a reference curve given as the counts of ENS > l on L_GRID (10-MWh steps) and on
    LGRID_HOURLY."""
    def p10(v):
        return cnt_grid[int(round(v / 10.0))] / n
    PL = cnt_lgrid / n
    p_star = p10(l_star)
    levels = [0.0]
    while True:
        r_prev = p10(levels[-1])
        cand = [i for i, l in enumerate(LGRID_HOURLY) if l > levels[-1] and PL[i] <= 0.25 * r_prev]
        if not cand or PL[cand[0]] <= 1.5 * p_star or LGRID_HOURLY[cand[0]] >= l_star:
            break
        levels.append(float(round(LGRID_HOURLY[cand[0]] / 10.0) * 10.0))
    levels.append(float(l_star))
    return levels


# ------------------------------------------------------------------ helpers
def wilson(k, n):
    p = k / n
    den = 1 + Z95 * Z95 / n
    c = (p + Z95 * Z95 / (2 * n)) / den
    hw = Z95 * np.sqrt(p * (1 - p) / n + Z95 * Z95 / (4 * n * n)) / den
    return float(max(c - hw, 0.0)), float(min(c + hw, 1.0))


def boot_cov(x, rng, nboot=N_BOOT):
    """Bootstrap 95% percentile interval of sd/mean over resamples of the repetitions."""
    n = len(x)
    idx = rng.integers(0, n, size=(nboot, n))
    xs = x[idx]
    with np.errstate(invalid="ignore"):            # 0/0 for a resample of zeros, as with --quick, stays nan
        cv = xs.std(axis=1, ddof=1) / xs.mean(axis=1)
    return float(np.percentile(cv, 2.5)), float(np.percentile(cv, 97.5))


def write_table(path, cols, rows):
    """Plain text, first row the column names, space-separated; floats in Python repr (round-trip exact)."""
    with open(path, "w") as f:
        f.write(" ".join(cols) + "\n")
        for r in rows:
            f.write(" ".join(repr(float(v)) if isinstance(v, (float, np.floating)) else str(v) for v in r) + "\n")


def cached(path, reuse, fn):
    """Run fn() and pickle its result to path, or load it when reuse is set and the file exists."""
    import pickle
    if reuse and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f), True
    out = fn()
    with open(path, "wb") as f:
        pickle.dump(out, f, protocol=4)
    return out, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=29)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    quick = args.quick
    build = BUILD + ("_quick" if quick else "")
    os.makedirs(build, exist_ok=True)
    T0 = time.time()
    r_strat, n_main, m_pilot, r_sus, sus_ns = (20, 500, 20, 4, 600) if quick else (R_STRAT, N_MAIN, M_PILOT, R_SUS, SUS_NS)
    print("=" * 100)
    print(f"Family-stratified estimation of P(ENS > l) at {H} h, hourly copula (lam = {LAM}), DC cascade model of the "
          f"IEEE 118-bus system{' (QUICK TEST SIZES)' if quick else ''}")
    _init()
    nl, NF = G.nl, n_families(G.nl)
    mu = MU

    # ---------------------------------------------------------------- screen (deterministic) and one-core timing
    scr, hit_s = cached(os.path.join(build, "screen.pkl"), args.reuse, stage_screen)
    ens_med, ens_high = scr["median"]["ens"], scr["high"]["ens"]
    score = {"A": ens_med, "B": np.maximum(ens_med, ens_high)}
    screen_runs = {d: NF * len(pts) for d, pts, _ in DESIGNS}
    print(f"screen{' (stored)' if hit_s else ''}: {NF} families at the median forecast, {scr['median']['sim_s']:.1f} s on "
          f"one core, families with ENS > 0: {int(np.sum(ens_med > 0))}, largest ENS {ens_med.max():.1f} MWh; at the "
          f"high-load point (u3 = {U3_HIGH:.4f}, load multiplier {np.exp(0.03 * LAM * U3_HIGH - 0.5 * 0.03 ** 2):.4f}), "
          f"{scr['high']['sim_s']:.1f} s, families with ENS > 0: {int(np.sum(ens_high > 0))}, largest ENS "
          f"{ens_high.max():.1f} MWh; families with high-load ENS below the median ENS: {int(np.sum(ens_high < ens_med))}")
    print(f"  screen runs counted: design A {screen_runs['A']} (median), design B {screen_runs['B']} (median and high load)")

    def one_core_timing():
        g = Grid118(os.path.join(HERE, "dl", "case118.m"), verbose=False)
        rng = np.random.default_rng(np.random.SeedSequence(SEED_TIME).spawn(1)[0])
        ts = []
        for _ in range(1 if quick else N_TIME_CHUNKS):
            U = rng.standard_normal((REF_CHUNK // (10 if quick else 1), g.udim))
            t0 = time.perf_counter()
            g.simulate(H, LAM, U)
            ts.append(time.perf_counter() - t0)
        return dict(chunk_s=ts, chunk=REF_CHUNK // (10 if quick else 1))
    tim, _ = cached(os.path.join(build, "timing.pkl"), args.reuse, one_core_timing)
    s_run_1core = float(np.sum(tim["chunk_s"]) / (tim["chunk"] * len(tim["chunk_s"])))
    print(f"one-core timing, nothing else running: {len(tim['chunk_s'])} chunks of {tim['chunk']} direct runs, "
          f"{', '.join(f'{t:.2f}' for t in tim['chunk_s'])} s; {s_run_1core * 1e3:.4f} ms per run")

    with get_context("spawn").Pool(args.procs, initializer=_init, initargs=(score,)) as pool:
        # ------------------------------------------------------------ mu
        res_mu, _ = cached(os.path.join(build, "mu.pkl"), args.reuse, lambda: stage_mu(pool, args.procs, quick))
        if args.reuse:
            print("mu check (stored):", json.dumps({k: v for k, v in res_mu["mu_check"].items()}, default=str))
        # ------------------------------------------------------------ reference
        print("=" * 100)
        ref, hit_r = cached(os.path.join(build, "reference.pkl"), args.reuse, lambda: stage_ref(pool, args.procs, quick))
        # ------------------------------------------------------------ stratified repetitions (designs A and B)
        def run_strat():
            tasks = []
            for d, _, seed in DESIGNS:
                seq_l = np.random.SeedSequence(seed).spawn(len(THRESHOLDS))
                tasks += [(d, float(l), r, sq, n_main, m_pilot) for j, l in enumerate(THRESHOLDS)
                          for r, sq in enumerate(seq_l[j].spawn(r_strat))]
            t0 = time.time()
            out = []
            for k, a in enumerate(pool.imap_unordered(strat_task, tasks, chunksize=4)):
                out.append(a)
                if (k + 1) % 1000 == 0:
                    print(f"  stratified: {k + 1}/{len(tasks)} repetitions, {time.time() - t0:.0f} s", flush=True)
            return dict(reps=out, wall_s=time.time() - t0)
        st, _ = cached(os.path.join(build, "strat.pkl"), args.reuse, run_strat)
        # ------------------------------------------------------------ plain SuS reruns
        sus_cfg = []
        for l in THRESHOLDS:
            sus_cfg.append((f"rule_{int(l)}", sus_levels(ref["cnt_grid"], ref["cnt_lgrid"], ref["n"], float(l))))
        assert dict(sus_cfg)["rule_1000"] == SUS_STORED_LEVELS or quick, "level rule differs from the stored study"
        seq_s = np.random.SeedSequence(SEED_SUS).spawn(len(sus_cfg))

        def run_sus():
            tasks = [(key, r, sq, lev, sus_ns) for j, (key, lev) in enumerate(sus_cfg)
                     for r, sq in enumerate(seq_s[j].spawn(r_sus))]
            t0 = time.time()
            out = list(pool.imap_unordered(sus_task, tasks))
            return dict(reps=out, wall_s=time.time() - t0)
        su, _ = cached(os.path.join(build, "sus.pkl"), args.reuse, run_sus)

    # ================================================================ analysis and printing
    N = ref["n"]
    li = lambda l: int(round(l / 10.0))
    print("=" * 100)
    print(f"1. Direct reference: N = {N:.0e} runs (seed {SEED_REF}; {N // ref['chunk']} chunks of {ref['chunk']}), "
          f"{ref['nproc']} processes, {ref['wall_s']:.0f} s wall")
    s_run_par = ref["sim_s"] / N
    print(f"  simulation time {ref['sim_s']:.0f} core-seconds: {s_run_par * 1e3:.4f} ms per run with {ref['nproc']} "
          f"processes at once; one core alone: {s_run_1core * 1e3:.4f} ms per run")
    print(f"  family index disagrees with Grid118.initiating in {ref['mismatch']} runs; runs capped at {MAX_GEN} "
          f"generations: {ref['capped']}; generations histogram {ref['ngen_hist'].tolist()}")
    ref_rows = []
    for l in L_GRID:
        k = int(ref["cnt_grid"][li(l)])
        lo, hi = wilson(k, N) if k > 0 else (0.0, 1 - 0.025 ** (1 / N))
        ref_rows.append((int(l), k, k / N, lo, hi))
    for l in [0, 100, 300, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 3000]:
        _, k, p, lo, hi = ref_rows[li(l)]
        cv = np.sqrt((1 - p) / k) if k > 0 else float("nan")
        print(f"  ENS > {l:4d} MWh: k = {k:9d}, p = {p:.4e}, 95% [{lo:.4e}, {hi:.4e}], CoV {cv:.4f}; direct runs for a "
              f"10% CoV {(1 - p) / (p * 0.01) if p > 0 else float('inf'):.4e}")
    emax = float(ref["tail_ens"].max())
    print(f"  largest ENS in the reference: {emax:.1f} MWh; runs with ENS > 300 MWh stored: {len(ref['tail_ens'])}")
    # chunk dispersion (batch counts should be binomial)
    disp = {}
    for j, l in enumerate(THRESHOLDS):
        c = ref["chunk_counts"][:, j]
        p = c.sum() / N
        with np.errstate(invalid="ignore"):        # 0/0 without an exceedance in any chunk, as with --quick, stays nan
            D = float(np.sum((c - c.mean()) ** 2) / (c.mean() * (1 - p)))
        df = len(c) - 1
        disp[int(l)] = (D, df, float(2 * min(stats.chi2.cdf(D, df), stats.chi2.sf(D, df))))
    print("  dispersion of the 1,000 chunk counts (chi-square on 999 degrees of freedom, two-sided p): " +
          ", ".join(f"{l}: {d[0]:.0f} (p = {d[2]:.2f})" for l, d in disp.items()))
    # mu against the reference's family counts
    print("  family counts of the reference against mu:")
    chk_ref = chi2_check(ref["fam_n"], mu, "all families (1e8 reference runs)")

    # ---------------------------------------------------------------- reference exceedance shares by family (analysis only)
    jl = {int(l): j for j, l in enumerate(L_FAM)}
    pi_ref = {int(l): ref["fam_k"][:, jl[int(l)]] / np.maximum(ref["fam_n"], 1) for l in THRESHOLDS}

    # ---------------------------------------------------------------- stratified estimator
    print("=" * 100)
    print(f"2. Family-stratified estimator: {r_strat} repetitions per threshold and design (fresh pilot each), c = {C_DEF}, "
          f"{m_pilot} pilot runs per nonempty tier, {n_main} main runs; the screen is counted in every repetition")
    print(f"  wall time {st['wall_s']:.0f} s on {args.procs} processes for both designs")
    sus_stored = json.load(open(os.path.join(HERE, "dc_model_studies", "hourly_risk_results.json")))["sus"]
    runs10_sus_stored = sus_stored["work_normalized_variance"]["sus"] / 0.01
    brng = np.random.default_rng(SEED_BOOT)
    rref = np.random.default_rng(SEED_BOOT_REF)
    strat_rows = {d: [] for d, _, _ in DESIGNS}
    tier_rows, sus_rows = [], []
    summary = {}
    nt = len(TIER_EDGES)
    for d, pts, seed in DESIGNS:
        print(f"  design {d}: screen at {' and '.join(pts)} forecast ({screen_runs[d]} runs), seed {seed}")
        for l in THRESHOLDS:
            R = sorted([r for r in st["reps"] if r["design"] == d and r["l"] == float(l)], key=lambda r: r["rep"])
            est = np.array([r["est"] for r in R])
            k_ref = int(ref["cnt_grid"][li(l)])
            if k_ref == 0:
                print(f"    l = {int(l)}: no reference exceedances (quick test); skipped")
                continue
            p_ref = k_ref / N
            mean, sd = est.mean(), est.std(ddof=1)
            cov = sd / mean
            cov_lo, cov_hi = boot_cov(est, brng)
            rel = mean / p_ref - 1
            rel_hw = Z95 * np.sqrt((sd / np.sqrt(len(est)) / p_ref) ** 2 + (mean / p_ref) ** 2 * (1 - p_ref) / k_ref)
            pilot = np.array([r["pilot_runs"] for r in R])
            assert np.all(pilot == pilot[0])
            fixed = screen_runs[d] + int(pilot[0])
            runs_rep = fixed + n_main
            runs10 = fixed + n_main * cov ** 2 / 0.01
            runs10_lo, runs10_hi = fixed + n_main * cov_lo ** 2 / 0.01, fixed + n_main * cov_hi ** 2 / 0.01
            direct10 = (1 - p_ref) / (p_ref * 0.01)
            g_direct, g_direct_lo, g_direct_hi = direct10 / runs10, direct10 / runs10_hi, direct10 / runs10_lo
            # variance checks: within-repetition sample variances, and the variance that each repetition's q implies
            # with the reference's exceedance share of each family (an evaluation; q never uses it)
            cov_within = np.sqrt(np.mean([r["var_y"] for r in R]) / n_main) / p_ref
            tier = tiers_for(score[d], l)
            muT = np.array([mu[tier == t].sum() for t in range(nt)])
            piF = pi_ref[int(l)]
            p_fam = float(np.sum(mu * piF))
            s2, inv_q = [], np.zeros(NF)
            for r in R:
                aa = np.array(r["a"])
                qp = np.zeros(NF)
                for t in range(nt):
                    if aa[t] > 0:
                        qp[tier == t] = aa[t] * mu[tier == t] / muT[t]
                q = (1 - C_DEF) * qp + C_DEF * mu if aa.sum() > 0 else mu.copy()
                s2.append(np.sum(mu ** 2 * piF / (q / q.sum())))
                inv_q += q.sum() / q
            s2 = np.array(s2)
            inv_q /= len(R)                                       # mean over the repetitions of 1/q(F)
            cov_impl = np.sqrt(max(s2.mean() - p_fam ** 2, 0.0) / n_main) / p_fam
            runs10_impl = fixed + n_main * cov_impl ** 2 / 0.01
            # 95% interval of the implied runs and gain from the reference's own noise: the exceedance count of each
            # family is redrawn from a Poisson law with its observed mean (families without exceedances stay at zero)
            kF, nF = ref["fam_k"][:, jl[int(l)]], np.maximum(ref["fam_n"], 1)
            nzF = np.flatnonzero(kF > 0)
            impl_b, gain_b = [], []
            for _ in range(N_BOOT_REF):
                pib = rref.poisson(kF[nzF]) / nF[nzF]
                pb = float(np.sum(mu[nzF] * pib))
                if pb <= 0:
                    continue
                cb = np.sqrt(max(float(np.sum(mu[nzF] ** 2 * pib * inv_q[nzF])) - pb ** 2, 0.0) / n_main) / pb
                impl_b.append(fixed + n_main * cb ** 2 / 0.01)
                gain_b.append((1 - pb) / (pb * 0.01) / impl_b[-1])
            runs10_impl_lo, runs10_impl_hi = np.percentile(impl_b, [2.5, 97.5])
            g_impl = direct10 / runs10_impl
            g_impl_lo, g_impl_hi = np.percentile(gain_b, [2.5, 97.5])
            exp_rest_hits = len(R) * n_main * C_DEF * float(np.sum(mu[tier < 0] * piF[tier < 0]))
            rest = tier < 0
            share_ref = [float(np.sum(mu[tier == t] * piF[tier == t]) / p_fam) for t in range(nt)] + \
                        [float(np.sum(mu[rest] * piF[rest]) / p_fam)]
            contrib = np.mean([r["contrib"] for r in R], 0)
            share_est = (contrib / contrib.sum()).tolist()
            s2_rest = float(np.sum(mu[rest] * piF[rest]) / C_DEF)        # q = C_DEF mu on the rest
            frac_s2_rest = s2_rest / s2.mean()
            x_mean = np.mean([r["x"] for r in R], 0)
            a_mean = np.mean([r["a"] for r in R], 0)
            hits_total = np.sum([r["hits"] for r in R], 0)
            draws_total = np.sum([r["draws"] for r in R], 0)
            wmax_hit = max(r["wmax_hit"] for r in R)
            nfam_t = [int(np.sum(tier == t)) for t in range(nt)]
            n_rest_hit_reps = int(sum(1 for r in R if r["hits"][nt] > 0))
            summary[f"{d}_{int(l)}"] = dict(
                design=d, ell=int(l), p_ref=p_ref, k_ref=k_ref, mean=mean, sd=sd, cov=cov, cov_lo=cov_lo, cov_hi=cov_hi,
                rel=rel, rel_hw=rel_hw, screen=screen_runs[d], pilot=int(pilot[0]), main=n_main, runs_rep=runs_rep,
                runs10=runs10, runs10_lo=runs10_lo, runs10_hi=runs10_hi, direct10=direct10, gain_direct=g_direct,
                gain_direct_lo=g_direct_lo, gain_direct_hi=g_direct_hi, cov_within=cov_within, cov_implied=cov_impl,
                runs10_implied=runs10_impl, runs10_implied_lo=runs10_impl_lo, runs10_implied_hi=runs10_impl_hi,
                gain_direct_implied=g_impl, gain_direct_implied_lo=g_impl_lo, gain_direct_implied_hi=g_impl_hi,
                exp_rest_hits=exp_rest_hits, share_ref=share_ref,
                share_est=share_est, frac_s2_rest=frac_s2_rest, x_mean=x_mean.tolist(), a_mean=a_mean.tolist(),
                hits_total=hits_total.tolist(), draws_total=draws_total.tolist(), wmax_hit=wmax_hit, nfam_t=nfam_t,
                muT=muT.tolist(), mu_rest=float(mu[rest].sum()), min_est=float(est.min()), max_est=float(est.max()),
                median_est=float(np.median(est)), n_zero=int(np.sum(est == 0)), n_rest_hit_reps=n_rest_hit_reps)
            print(f"    l = {int(l)} MWh: reference p = {p_ref:.4e} (k = {k_ref}); tiers T1, T2, T3 hold {nfam_t} families "
                  f"(mu {', '.join(f'{v:.3e}' for v in muT)}), the rest mu {mu[rest].sum():.6f}")
            print(f"      mean of {len(est)} estimates {mean:.4e}; relative difference {100 * rel:+.2f}% +/- "
                  f"{100 * rel_hw:.2f}%; CoV of one repetition {cov:.4f} (95% bootstrap [{cov_lo:.4f}, {cov_hi:.4f}]); "
                  f"median {np.median(est):.4e}, min/max {est.min():.3e}/{est.max():.3e}; zero estimates "
                  f"{int(np.sum(est == 0))}")
            print(f"      runs per repetition {runs_rep} (screen {screen_runs[d]}, pilot {int(pilot[0])}, main {n_main}); "
                  f"runs for a 10% CoV {runs10:.0f} [{runs10_lo:.0f}, {runs10_hi:.0f}]; direct {direct10:.4e}; gain over "
                  f"direct {g_direct:.3f} [{g_direct_lo:.3f}, {g_direct_hi:.3f}]")
            print(f"      variance checks: CoV from within-repetition variances {cov_within:.4f}; CoV implied by the "
                  f"reference's family probabilities and each repetition's q {cov_impl:.4f} (runs for a 10% CoV "
                  f"{runs10_impl:.0f} [{runs10_impl_lo:.0f}, {runs10_impl_hi:.0f}], gain over direct {g_impl:.3f} "
                  f"[{g_impl_lo:.3f}, {g_impl_hi:.3f}]; intervals from {N_BOOT_REF} Poisson redraws of the reference's "
                  f"family counts)")
            print(f"      shares of p in T1, T2, T3, rest: reference {', '.join(f'{v:.4f}' for v in share_ref)}; estimator "
                  f"{', '.join(f'{v:.4f}' for v in share_est)}; share of the implied second moment from the rest "
                  f"{frac_s2_rest:.3f}; repetitions with an exceedance in the rest {n_rest_hit_reps} (expected "
                  f"{exp_rest_hits:.2f})")
            print(f"      mean pilot exceedances per tier {np.round(x_mean, 2).tolist()} of {m_pilot}; mean allocation "
                  f"{np.round(a_mean, 4).tolist()}; main draws by group {draws_total.tolist()}, exceedances "
                  f"{hits_total.tolist()}; largest weight of an exceedance {wmax_hit:.3f}")
            strat_rows[d].append((int(l), p_ref, mean, rel, rel_hw, cov, cov_lo, cov_hi, runs_rep, runs10, runs10_lo,
                                  runs10_hi, direct10, g_direct, g_direct_lo, g_direct_hi, cov_impl, runs10_impl,
                                  runs10_impl_lo, runs10_impl_hi, g_impl, g_impl_lo, g_impl_hi))
            tier_rows.append((d, int(l), *nfam_t, *[float(v) for v in muT], float(mu[rest].sum()),
                              *[float(v) for v in x_mean], *[float(v) for v in a_mean], *share_ref, *share_est,
                              frac_s2_rest, n_rest_hit_reps, cov_within, cov_impl))

    # ---------------------------------------------------------------- plain SuS
    print("=" * 100)
    print(f"3. Plain fixed-level SuS rerun (sampler of hourly_risk.py; {sus_ns} samples per level, rho {SUS_RHO}, joint "
          f"move {SUS_PJOINT}; {r_sus} repetitions per threshold, seed {SEED_SUS}); wall time {su['wall_s']:.0f} s")
    for key, lev in sus_cfg:
        R = sorted([r for r in su["reps"] if r["key"] == key], key=lambda r: r["rep"])   # completion order varies
        ps = np.array([r["p"] for r in R])
        cost = np.array([r["cost"] for r in R])
        l = lev[-1]
        k_ref = int(ref["cnt_grid"][li(l)])
        if k_ref == 0:
            print(f"  {key}: no reference exceedances (quick test); skipped")
            summary[f"sus_{key}"] = dict(runs10=float("nan"))
            continue
        p_ref = k_ref / N
        mean, sd = ps.mean(), ps.std(ddof=1)
        cov = sd / mean if mean > 0 else float("inf")
        cov_lo, cov_hi = boot_cov(ps, brng) if mean > 0 else (float("nan"), float("nan"))
        rel = mean / p_ref - 1
        rel_hw = Z95 * np.sqrt((sd / np.sqrt(len(ps)) / p_ref) ** 2 + (mean / p_ref) ** 2 * (1 - p_ref) / k_ref)
        runs10 = cost.mean() * cov ** 2 / 0.01
        r_lo, r_hi = cost.mean() * cov_lo ** 2 / 0.01, cost.mean() * cov_hi ** 2 / 0.01
        cond = np.mean([r["cond"] + [np.nan] * (len(lev) - len(r["cond"])) for r in R], 0)
        n_zero = int(np.sum(ps == 0))
        print(f"  {key}: levels {lev}; mean {mean:.4e} vs reference {p_ref:.4e}: {100 * rel:+.1f}% +/- {100 * rel_hw:.1f}%; "
              f"CoV {cov:.3f} [{cov_lo:.3f}, {cov_hi:.3f}]; mean runs {cost.mean():.0f}; runs for a 10% CoV {runs10:.4e} "
              f"[{r_lo:.4e}, {r_hi:.4e}]; zero estimates {n_zero}; mean conditional probabilities {np.round(cond, 4).tolist()}")
        sus_rows.append((key, int(l), len(lev) - 1, mean, p_ref, rel, rel_hw, cov, cov_lo, cov_hi, float(cost.mean()),
                         runs10, r_lo, r_hi, n_zero))
        summary[f"sus_{key}"] = dict(levels=lev, mean=mean, rel=rel, rel_hw=rel_hw, cov=cov, cov_lo=cov_lo,
                                     cov_hi=cov_hi, runs_mean=float(cost.mean()), runs10=runs10, runs10_lo=r_lo,
                                     runs10_hi=r_hi, n_zero=n_zero)
    print(f"  the level rule on the reference curve gives the stored study's levels at 1,000 MWh: "
          f"{dict(sus_cfg)['rule_1000'] == SUS_STORED_LEVELS}")
    print(f"  stored study (hourly_risk_results.json, 40 repetitions at 1,000 MWh): CoV {sus_stored['sus_cov']:.4f}, mean runs "
          f"{sus_stored['sus_runs_mean']:.1f}, runs for a 10% CoV {runs10_sus_stored:.4e}")

    # ---------------------------------------------------------------- gains
    print("=" * 100)
    print("4. Runs for a 10% CoV (the stratified estimator includes its screen and pilot) and gain factors")
    for d, _, _ in DESIGNS:
        for l in THRESHOLDS:
            key = f"{d}_{int(l)}"
            if key not in summary:
                continue
            S, sr = summary[key], summary[f"sus_rule_{int(l)}"]
            S["runs10_sus_rerun"] = sr["runs10"]
            S["gain_sus_rerun"] = sr["runs10"] / S["runs10"]
            S["gain_sus_rerun_lo"], S["gain_sus_rerun_hi"] = sr["runs10"] / S["runs10_hi"], sr["runs10"] / S["runs10_lo"]
            S["gain_sus_rerun_implied"] = sr["runs10"] / S["runs10_implied"]
            line = (f"  design {d}, l = {int(l)}: p = {S['p_ref']:.3e}; direct {S['direct10']:.4e}; plain SuS (rerun) "
                    f"{sr['runs10']:.4e}; stratified {S['runs10']:.4e} [{S['runs10_lo']:.4e}, {S['runs10_hi']:.4e}]; gain "
                    f"over direct {S['gain_direct']:.3f} [{S['gain_direct_lo']:.3f}, {S['gain_direct_hi']:.3f}], over plain "
                    f"SuS {S['gain_sus_rerun']:.3f} [{S['gain_sus_rerun_lo']:.3f}, {S['gain_sus_rerun_hi']:.3f}]; with the "
                    f"implied runs {S['runs10_implied']:.4e}, gain over direct {S['gain_direct_implied']:.3f} "
                    f"[{S['gain_direct_implied_lo']:.3f}, {S['gain_direct_implied_hi']:.3f}], over plain SuS "
                    f"{S['gain_sus_rerun_implied']:.3f}")
            if int(l) == 1000:
                S["gain_sus_stored"] = runs10_sus_stored / S["runs10"]
                S["gain_sus_stored_lo"] = runs10_sus_stored / S["runs10_hi"]
                S["gain_sus_stored_hi"] = runs10_sus_stored / S["runs10_lo"]
                S["gain_sus_stored_implied"] = runs10_sus_stored / S["runs10_implied"]
                line += (f"; over the stored plain SuS ({runs10_sus_stored:.4e}) {S['gain_sus_stored']:.3f} "
                         f"[{S['gain_sus_stored_lo']:.3f}, {S['gain_sus_stored_hi']:.3f}], with the implied runs "
                         f"{S['gain_sus_stored_implied']:.3f}")
            print(line)

    # ---------------------------------------------------------------- seconds per run
    print("=" * 100)
    sec_run = {"direct": s_run_par}
    for d, _, _ in DESIGNS:
        R = [r for r in st["reps"] if r["design"] == d]
        sec_run[f"strat_{d}"] = sum(r["sim_s"] for r in R) / sum(r["pilot_runs"] + r["main_runs"] for r in R)
    sec_run["sus"] = sum(r["sim_s"] for r in su["reps"]) / sum(r["cost"] for r in su["reps"])
    sec_run["screen_one_core"] = scr["median"]["sim_s"] / NF
    summary["seconds_per_run"] = sec_run
    print(f"5. Seconds per run, simulation time of the workers ({ref['nproc']} processes at once): direct "
          f"{1e3 * sec_run['direct']:.4f} ms; " + "; ".join(f"stratified, design {d}, {1e3 * sec_run[f'strat_{d}']:.4f} ms"
                                                        for d, _, _ in DESIGNS) +
          f"; plain SuS {1e3 * sec_run['sus']:.4f} ms; the screen, on one core, {1e3 * sec_run['screen_one_core']:.4f} ms")

    # ---------------------------------------------------------------- tables
    if quick:
        print("quick test: no tables written")
    else:
        os.makedirs(PGF, exist_ok=True)
        lo_i, hi_i = li(500), li(2000)
        write_table(os.path.join(PGF, "d_grid_direct.dat"), ["ell", "p", "runs"],
                    [(r[0], r[2], (1 - r[2]) / (r[2] * 0.01)) for r in ref_rows[lo_i:hi_i + 1]])
        cols = ["ell", "pref", "mean", "reldiff", "reldiffhw", "cov", "covlo", "covhi", "runsrep", "runs", "runslo",
                "runshi", "direct", "gain", "gainlo", "gainhi", "covimplied", "runsimplied", "runsimpliedlo",
                "runsimpliedhi", "gainimplied", "gainimpliedlo", "gainimpliedhi"]
        for d, name in (("A", "onepoint"), ("B", "twopoint")):
            write_table(os.path.join(PGF, f"d_grid_strat_{name}.dat"), cols, strat_rows[d])
        write_table(os.path.join(PGF, "d_grid_sus.dat"),
                    ["ell", "nlevels", "mean", "pref", "reldiff", "reldiffhw", "cov", "covlo", "covhi", "runsmean", "runs",
                     "runslo", "runshi", "zeros"], [r[1:] for r in sus_rows if r[0].startswith("rule_")])
        write_table(os.path.join(PGF, "d_grid_sus_stored.dat"), ["ell", "cov", "runsmean", "runs", "source"],
                    [(1000, sus_stored["sus_cov"], sus_stored["sus_runs_mean"], runs10_sus_stored, "hourly_risk_results.json"),
                     (1000, summary["sus_rule_1000"]["cov"], summary["sus_rule_1000"]["runs_mean"],
                      summary["sus_rule_1000"]["runs10"], "rerun")])
        write_table(os.path.join(PGF, "d_grid_reference.dat"), ["ell", "count", "p", "lo", "hi"], ref_rows)
        write_table(os.path.join(PGF, "d_grid_tiers.dat"),
                    ["design", "ell", "nT1", "nT2", "nT3", "muT1", "muT2", "muT3", "murest", "xT1", "xT2", "xT3", "aT1", "aT2",
                     "aT3", "refshareT1", "refshareT2", "refshareT3", "refsharerest", "estshareT1", "estshareT2",
                     "estshareT3", "estsharerest", "restsecondmoment", "restexceedreps", "covwithin", "covimplied"],
                    tier_rows)
        mc = res_mu["mu_check"]
        write_table(os.path.join(PGF, "d_grid_mu_check.dat"), ["test", "draws", "chi2", "df", "p"],
                    [(k, mc[k]["n"], mc[k]["chi2"], mc[k]["df"], mc[k]["p"]) for k in ("classes", "singles", "pairs", "all")] +
                    [("reference_all", chk_ref["n"], chk_ref["chi2"], chk_ref["df"], chk_ref["p"])])
        write_table(os.path.join(PGF, "d_grid_sus_levels.dat"), ["config", "ell", "level", "value"],
                    [(key, int(lev[-1]), i, float(v)) for key, lev in sus_cfg for i, v in enumerate(lev)])
        print("tables written: tables/dc_model_studies/d_grid_direct.dat, d_grid_strat_onepoint.dat, d_grid_strat_twopoint.dat, "
              "d_grid_sus.dat, d_grid_sus_stored.dat, d_grid_reference.dat, d_grid_tiers.dat, "
              "d_grid_mu_check.dat, d_grid_sus_levels.dat")
    with open(os.path.join(build, "summary.json"), "w") as f:
        json.dump(dict(summary=summary, s_run_1core=s_run_1core, s_run_parallel=s_run_par, mu_check=res_mu["mu_check"],
                       mu_check_reference=chk_ref, dispersion=disp), f, indent=1, default=float)
    print(f"TOTAL wall time {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
