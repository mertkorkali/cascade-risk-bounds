"""Randomized routing between a fast and an accurate model on top of the stratified estimator of
stratified_sampling_one_hour.py (DC cascade model). The result is negative. With this fast model and its measured cost,
routing reduces the work at no threshold (see docs/RESULTS.md).

The stored stratified design B of stratified_sampling_one_hour.py needs 4 to 9 times fewer runs than direct Monte Carlo
at 1,000 to 1,750 MWh, all runs counted. This script measures what routing between a fast and an accurate model adds on
the same model, at the same hour, at the same seven thresholds, against the same 1e8-run direct reference, with every
run counted.
In this DC code the fast model (a truncated cascade) costs about 80% of an accurate run, and about 96% of design B's
runs at 1,000 MWh are its screen, so moving the screen to the fast model cuts accurate runs by itself. Three designs are
therefore compared, and routing is credited only with the step from (b) to (c):
  (a) design B of stratified_sampling_one_hour.py exactly as stored (screen, pilot, and main stage on the accurate
      model). It is not rerun: its 1,000 repetitions are read from build/grid_strat/strat.pkl and summary.json.
  (b) design B with its screen on the fast model, and its pilot and main stage on the accurate model;
  (c) design (b) plus randomized routing in the main stage (the estimator Y_c below).

Model (dc_cascade_model.py, unchanged). Hour h = 19 (7 PM), lam = LAMBDA_H[19] = 0.8; every run maps a standard Gaussian
vector U of dimension 16 to ENS, as in stratified_sampling_one_hour.py, whose families, probabilities mu,
representatives, and tiers are imported unchanged. Accurate model: Grid118.simulate(h, lam, U), the full cascade (at most
MAX_GEN = 20 generations). Fast model: Grid118.simulate(h, lam, U, max_gen=K_FAST), the same cascade stopped after K_FAST = 3
generations of trips (the "3 generations" variant of model_form.py). Its ENS is that of the first K_FAST generations
of the full cascade, so ENS_fast <= ENS_acc should hold; the script counts violations and nothing relies on it.

Designs, stages, and parameters (preset before any run; all seeds are numpy SeedSequence entropies used nowhere else in
the repository; children come from SeedSequence(seed).spawn).
  screen  Design B's two-point screen (every one of the 17,392 families at the median forecast and at the high-load
          point u3 = Phi^-1(0.99)) on the fast model, 34,784 fast runs, score z = max(ENS_fast,med, ENS_fast,high)/l.
          The accurate screen is rerun in the same process, only to time it and to check it against
          build/grid_strat/screen.pkl; design (a) counts its 34,784 accurate runs, (b) and (c) count none. Each model
          runs the screen in N_SCREEN_PAIRS = 3 timed pairs, each model on a fresh Grid118 in every pair, the order
          alternating (fast, accurate), (accurate, fast), (fast, accurate).
  timing  The fast-to-accurate cost ratio rho, on one process with every BLAS library on one thread, before the worker
          pool starts: the screen pairs above, and the pilot and main-stage draws of N_TIME_REPS = 3 repetitions of
          design (b) at 1,000 MWh (child r of SeedSequence(48004)), run in N_TIME_PAIRS = 4 timed pairs, each model on a
          fresh Grid118 in every pair, the order alternating (accurate, fast), (fast, accurate), ... Each pair gives fast
          seconds over accurate seconds on the same draws; rho_screen and rho_main are the medians over the pairs, and
          the log prints their range. The 1-minute load average is read before each timed stage; above LOAD_MAX = 1.5
          the log and summary.json hold a WARNING (with --wait-idle M the script first waits up to M minutes for the
          load to fall). Work in accurate-run units is accurate runs + rho_screen x fast screen runs + rho_main x other
          fast runs; it is also given with rho = 0.01 and 0.001 for every fast run, PROJECTIONS for an accurate model
          that costs seconds per run (a more detailed AC model).
  mf      For each threshold l in THRESHOLDS = 500, 750, 1,000, 1,250, 1,500, 1,750, and 2,000 MWh (those of
          stratified_sampling_one_hour.py), R_MF = 1,000 repetitions. Repetition r at the j-th threshold draws families
          and forecast errors from child r of child j of SeedSequence(48001) and its routing variables from child r of
          child j of SeedSequence(48002), so designs (b) and (c) share every pilot and main draw (common random numbers)
          and differ only in routing. Each repetition, with nothing taken from the reference,
            (i)   sorts the families by the fast screen score into the tiers of design B (z in [0.5, 0.75), [0.75, 1),
                  [1, infinity), and the rest);
            (ii)  runs the pilot of design B on the accurate model, M_PILOT = 100 draws in each nonempty tier, sets
                  q = 0.9 q_pilot + 0.1 mu exactly as stratified_sampling_one_hour.strat_task (same calls in the same
                  order), and also runs the fast model on the pilot draws (counted as fast runs of design (c));
            (iii) sets the margin gamma_hat from the pilot by the rule below;
            (iv)  draws N_MAIN = 4,000 families from q, one forecast-error draw each, and runs both models on every
                  draw (the accurate runs of all draws are needed for design (b); design (c) uses only those it routes).
          Design (b) returns the mean of Y_b = w 1{ENS_acc > l}, w = mu/q, as design B. Design (c) evaluates the fast
          model on every main draw, routes draw i to the accurate model with probability pi_i = 1 when
          |ENS_fast,i/l - 1| <= gamma_hat and pi_i = R_MIN = 0.05 otherwise (R_i ~ Bernoulli(pi_i)), and returns the
          mean of Y_c = w [1{ENS_fast > l} + (1{ENS_acc > l} - 1{ENS_fast > l}) R/pi], unbiased for any gamma_hat and
          any fast model, since E[R/pi | U] = 1. With pi = 1 for every draw, Y_c = Y_b exactly; each repetition checks
          this identity bit for bit. Given q and gamma_hat, Var(Y_c) - Var(Y_b) = E[w^2 D^2 (1 - pi)/pi] with
          D = 1{ENS_acc > l} - 1{ENS_fast > l}, the variance that routing adds; each repetition records the sample mean
          A of w^2 D^2 (1 - pi)/pi over its main draws (all accurate values are known here), and the script compares
          the variance of est_c - est_b over the repetitions with mean(A)/N_MAIN. This main-draw A is only a
          cross-check: it cannot see the rare misses among the rest families (weight w = 10, and w/pi = 200 when routed
          outside the margin), which dominate the routing variance; stage "reftail" supplies the complete term.
  reftail The fast model on the stored direct reference. Every reference run with ENS > min(THRESHOLDS) (about 1.46e6
          of the 1e8; with --quick, ENS > 1,000 MWh) is regenerated as row tail_row of chunk tail_chunk, U drawn as
          standard_normal((REF_CHUNK, 16)) from child tail_chunk of SeedSequence(20261210), exactly as
          stratified_sampling_one_hour.ref_task draws it, and both models are run on these rows in the pool. The accurate
          rerun is checked against the stored tail_ens (values move by about 1e-13 MWh with the batch, so the check is the
          classification at every threshold, with mismatches printed); the stored tail_ens and tail_fam, which also
          made the reference's counts by family, are used. These runs evaluate the designs and set nothing in them.
  verify  The stratified sampler of this script, with the accurate screen score and design B's seed 20261216, must
          reproduce repetitions 0 to N_VERIFY - 1 = 2 of the stored design B at 1,000 MWh (strat.pkl) bit for bit.
          These runs check the code and enter no result.

Margin rule (preset). Among the pilot draws of the repetition (all nonempty tiers pooled, unweighted), s_1, ..., s_n are
the scores |ENS_fast/l - 1| of the n draws whose fast and accurate classifications disagree, 1{ENS_fast > l} !=
1{ENS_acc > l}. With k = ceil((n + 1)(1 - GAMMA_ALPHA)) and GAMMA_ALPHA = R_MIN = 0.05, gamma_raw is the k-th smallest
score (the split-conformal quantile), or +infinity when k > n (fewer than 19 disagreements), and
gamma_hat = min(GAMMA_CAP, max(GAMMA_FLOOR, gamma_raw)) with GAMMA_FLOOR = 0.25 and GAMMA_CAP = 0.75. Reasons:
  - Routing adds to the variance (1/r_min - 1) times the probability of a misclassification outside the margin. A
    conformal quantile at level 1 - alpha leaves a new disagreeing draw of the pilot's law outside the margin with
    probability at most about alpha, so alpha = r_min keeps the added variance at about (1 - r_min) times the
    misclassification probability, no more than the variance of the indicator of the misclassified set.
  - The floor keeps every draw within 25% of l routed even when a pilot of a few hundred runs shows few disagreements.
  - The cap keeps the margin's lower edge at l/4 or more, so the draws on which the fast model sheds less than a
    quarter of l (among them every draw it ends without load loss) are left to the random share r_min; a margin that
    reached zero would route almost every draw and turn (c) into (b) plus fast runs.
  The margin is symmetric, although with ENS_fast <= ENS_acc the draws with ENS_fast > l never disagree.
  The rule changes only the variance and the cost of (c): routing outside the margin keeps (c) unbiased for any margin.

Disclosure. Before these presets were written, an unarchived probe (numpy default_rng seeds 888000 to 888029, 3e6 draws
of which about 1.5e6 have an initiating outage) compared the truncations after k = 1, 2, and 3 generations with the full
cascade at 500, 1,000, and 1,500 MWh, with fixed margins 0.25 and 0.5. It showed that k <= 2 misses a third to all of
the exceedances, which set K_FAST = 3, and its margin 0.25 is the floor above. No other fast model, margin rule, or r_min
was tried. Before the archived run, repetitions 0 to 9 at 1,000 and 1,500 MWh (the quick test, --quick, written to
build/grid_mf_smoke/ and rerun while the code was written and reviewed, with identical estimates) and repetitions 0 and
1 at every threshold (a one-process cost check) were run with the archived seeds, and a code review ran the fast model
on the 60,893 reference runs above 1,000 MWh, which showed that the main-draw routing term misses the rest families and
led to stage "reftail"; no preset was changed afterwards. The stage "reftail", the implied-basis figures, the Holm
adjustment, the repeated timing pairs with the load check, and the seed 48005 were added after that review; they change
no draw of the stage "mf". Design B itself was chosen after the direct reference (see stratified_sampling_one_hour.py).

Accounting. Every repetition counts, at every threshold, the screen (34,784 accurate runs for (a); 34,784 fast runs for
(b) and (c)), the pilot (100 accurate runs per nonempty tier; for (c) as many fast runs too), and the main stage (4,000
accurate runs for (a) and (b); for (c) 4,000 fast runs and the routed draws as accurate runs). Accurate runs for a 10%
CoV are the screen and pilot accurate runs plus the main-stage accurate runs scaled by (CoV/0.1)^2. For (c) the number
of routed draws is random; given q and gamma_hat the routed main stage is still a mean of N_MAIN independent terms,
each with expected accurate cost E[pi], so its variance scales as 1/N_MAIN and its expected accurate runs as N_MAIN,
and the script scales the mean number of routed draws per repetition. Fast runs for a 10% CoV of (c) scale its 4,000
main fast runs the same way; screen and pilot runs are not scaled. Direct Monte Carlo needs (1 - p)/(0.01 p) accurate
runs. The factor (a)/(b) is the fast screen's; the factor (b)/(c) is the only part creditable to routing. Every figure
is given on two bases.
  implied   (the main basis, as in stratified_sampling_one_hour.py) The CoV that each repetition's q and gamma_hat imply
            under the 1e8-run reference, which includes the draws too rare for 1,000 repetitions to contain. For (a) and (b),
            Var(Y) = mean over repetitions of sum_F mu_F^2 pi_F/q_r(F), minus p^2, with pi_F the reference's exceedance
            share of family F, as stratified_sampling_one_hour.py computes it. For (c) the routing term
            A_r = (1/R_MIN - 1) sum_F mu_F^2/q_r(F) m_F(l, gamma_r)/n_F is added, m_F the reference runs of family F that
            the fast model misclassifies (ENS_acc > l >= ENS_fast, or the reverse) with |ENS_fast/l - 1| > gamma_r, n_F
            the reference runs of family F (the added variance above). 95% intervals come from N_BOOT_REF = 2,000
            Poisson redraws of the reference's counts (seed 48005), each family's runs split by classification and by
            the margin cells, so (a), (b), and (c) are redrawn jointly, as stratified_sampling_one_hour.py redraws the
            family counts.
  empirical The standard deviation over the mean of the R_MF estimates, with 95% intervals from N_BOOT = 10,000
            bootstrap resamples of the repetitions (seed 48003), paired for (b) and (c), independent for (a). It cannot
            see the rare events above; the log prints it second, marked UNRELIABLE, wherever the expected number of
            those events over the repetitions is below RARE_MIN = 5 (for (a) and (b), exceedances among the rest
            families; for (c), the smaller of that count and the routed misclassified rest draws outside the margin).
The bias of each design is tested by z = (mean - p_ref)/sqrt(var/R + p_ref(1 - p_ref)/N_ref), with the empirical
variance of the repetitions and, separately, with the implied variance; Holm-adjusted p-values are given over all the
tests of each kind (3 designs x 7 thresholds).

Outputs (in build/grid_mf/; build/grid_mf_smoke/ for --quick): random_accurate_runs_one_hour.log (everything printed),
summary.json, mf_grid_a.dat, mf_grid_b.dat, mf_grid_c.dat (one row per threshold), mf_grid_factors.dat, and the stage results
screen_fast.pkl, timing.pkl, reftail.pkl, mf.pkl, and verify.pkl. Nothing outside these folders is written (the script
writes no bytecode).

Usage, from the repository folder (needs dl/case118.m and build/grid_strat/ from stratified_sampling_one_hour.py), on an
idle machine: python3 -I -B dc_model_studies/random_accurate_runs_one_hour.py with
  no option       all stages (3,574 s with 30 processes in the archived run; see the log)
  --procs 8       the same with 8 worker processes
  --wait-idle 20  first wait up to 20 minutes for the load average to fall below 1.5
  --reuse         reuse the stage results stored in build/grid_mf/
  --quick         quick test: 10 repetitions at 1,000 and 1,500 MWh, build/grid_mf_smoke/
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"                      # one thread per process; multithreaded BLAS is slow on these solves
import sys, json, time, math, pickle, argparse
sys.dont_write_bytecode = True                # importing stratified_sampling_one_hour must not write __pycache__ into the repository
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
from scipy import stats
from dc_cascade_model import Grid118
import stratified_sampling_one_hour as rgs
from stratified_sampling_one_hour import (H, LAM, U3_HIGH, TIER_EDGES, C_DEF, M_PILOT, N_MAIN, L_FAM, n_families, mu_exact,
                            representatives, tiers_for, write_table, cached)

# ------------------------------------------------------------------ presets (stated in the docstring; set before any run)
K_FAST = 3                                   # fast model: cascade stopped after 3 generations of trips
R_MIN = 0.05                                 # routing probability outside the margin
GAMMA_FLOOR, GAMMA_CAP, GAMMA_ALPHA = 0.25, 0.75, R_MIN   # margin rule
THRESHOLDS = np.array([500, 750, 1000, 1250, 1500, 1750, 2000], float)   # those of stratified_sampling_one_hour.py
assert np.array_equal(THRESHOLDS, rgs.THRESHOLDS)
R_MF = 1000
SEED_MF, SEED_ROUTE, SEED_BOOT, SEED_TIME = 48001, 48002, 48003, 48004
SEED_STORED_B = rgs.SEED_STRAT_B             # 20261216, used only by stage "verify"
N_VERIFY, L_VERIFY = 3, 1000.0
N_TIME_REPS, L_TIME = 3, 1000.0
N_BOOT = 10000
RHO_PROJ = (0.01, 0.001)
# added after the code review of the quick test (analysis and timing only; no draw of stage "mf" depends on them)
SEED_POIS = 48005                            # Poisson redraws of the reference counts (implied-basis intervals)
N_BOOT_REF = rgs.N_BOOT_REF                  # 2,000, as stratified_sampling_one_hour.py
N_SCREEN_PAIRS, N_TIME_PAIRS = 3, 4          # timed pairs (fast and accurate on fresh grids, order alternating)
LOAD_MAX = 1.5                               # 1-minute load average above which the timing gets a WARNING
RARE_MIN = 5.0                               # expected rare events below which the empirical CoV is marked unreliable
QUICK = dict(reps=10, thresholds=(1000.0, 1500.0), n_time=1, n_verify=2, n_boot=2000, n_screen_pairs=2, n_time_pairs=2,
             n_boot_ref=500)
STORED = os.path.join(HERE, "build", "grid_strat")
BUILD = os.path.join(HERE, "build", "grid_mf")
G = MU = REP = SCORES = None                  # Grid118, mu, family inputs, and screen scores (set before the fork)


class Tee:
    """Write everything printed to the terminal and to the log."""
    def __init__(self, path):
        self.f, self.out = open(path, "w"), sys.stdout

    def write(self, s):
        self.out.write(s); self.f.write(s)

    def flush(self):
        self.out.flush(); self.f.flush()


def new_grid():
    return Grid118(os.path.join(HERE, "dl", "case118.m"), verbose=False)


# ------------------------------------------------------------------ stage "screen"
def screen_inputs(nl, u3):
    U = np.zeros((n_families(nl), 16))
    U[:, :3] = representatives(nl)
    U[:, 3] = u3
    return U


def wait_idle(label, wait_min):
    """Wait up to wait_min minutes for the 1-minute load average to fall to LOAD_MAX; return the load average."""
    t_end = time.time() + 60.0 * wait_min
    while os.getloadavg()[0] > LOAD_MAX and time.time() < t_end:
        time.sleep(15.0)
    la = os.getloadavg()
    print(f"  load average before stage {label}: {tuple(round(v, 2) for v in la)}", flush=True)
    return la


def stage_screen(n_pairs, wait_min):
    """Design B's two screen points on the fast model, and on the accurate model for timing and the check, in n_pairs
    timed pairs; in every pair each model runs on a fresh Grid118 (empty topology cache), the order alternating
    (fast, accurate), (accurate, fast), ..."""
    out, pairs = {}, []
    load_start = wait_idle("screen", wait_min)
    for k in range(n_pairs):
        tp = {}
        for model in (("fast", "acc") if k % 2 == 0 else ("acc", "fast")):
            g, tp[model] = new_grid(), 0.0
            for name, u3 in (("median", 0.0), ("high", U3_HIGH)):
                U = screen_inputs(g.nl, u3)
                t0 = time.perf_counter()
                r = g.simulate(H, LAM, U) if model == "acc" else g.simulate(H, LAM, U, max_gen=K_FAST)
                dt = time.perf_counter() - t0
                tp[model] += dt
                key = f"{model}_{name}"
                if key in out:                            # later passes: same values, time added
                    assert np.array_equal(out[key]["ens"], r["ens"])
                    out[key]["sim_s"] += dt
                else:
                    out[key] = dict(ens=r["ens"], ngen=r["ngen"], sim_s=dt)
        pairs.append(dict(first="fast" if k % 2 == 0 else "acc", fast_s=tp["fast"], acc_s=tp["acc"],
                          load=os.getloadavg()))
    out["pairs"], out["load_start"] = pairs, load_start
    return out


# ------------------------------------------------------------------ one repetition (pilot, q, main draws)
def rep_core(g, score, l, rng, n_main, m_pilot, fast=True):
    """Pilot, q, and main draws of design B, with the calls of stratified_sampling_one_hour.strat_task in the same order (so the same
    seed gives the same draws and estimate), plus the fast model on every pilot and main draw when fast is set."""
    mu, NF, nt = MU, len(MU), len(TIER_EDGES)
    tier = tiers_for(score, l)
    x, m, a_raw, muT = np.zeros(nt, int), np.zeros(nt, int), np.zeros(nt), np.zeros(nt)
    p_acc, p_fast, p_tier, p_U, t_acc, t_fast = [], [], [], [], 0.0, 0.0
    for t in range(nt):                                   # pilot: m_pilot accurate runs in each nonempty tier
        mem = np.flatnonzero(tier == t)
        if mem.size == 0:
            continue
        muT[t] = mu[mem].sum()
        f = rng.choice(mem, size=m_pilot, p=mu[mem] / muT[t])
        U = np.empty((m_pilot, g.udim))
        U[:, :3] = REP[f]
        U[:, 3:] = rng.standard_normal((m_pilot, g.udim - 3))
        t0 = time.perf_counter()
        ens = g.simulate(H, LAM, U)["ens"]
        t_acc += time.perf_counter() - t0
        if fast:
            t0 = time.perf_counter()
            p_fast.append(g.simulate(H, LAM, U, max_gen=K_FAST)["ens"])
            t_fast += time.perf_counter() - t0
        p_acc.append(ens); p_tier.append(np.full(m_pilot, t)); p_U.append(U)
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
    U = np.empty((n_main, g.udim))
    U[:, :3] = REP[f]
    U[:, 3:] = rng.standard_normal((n_main, g.udim - 3))
    t0 = time.perf_counter()
    ens_acc = g.simulate(H, LAM, U)["ens"]
    t_acc += time.perf_counter() - t0
    ens_fast = None
    if fast:
        t0 = time.perf_counter()
        ens_fast = g.simulate(H, LAM, U, max_gen=K_FAST)["ens"]
        t_fast += time.perf_counter() - t0
    cat = lambda v: np.concatenate(v) if v else np.zeros(0)
    return dict(tier=tier, x=x, m=m, a=a, q=q, f=f, U=U, w=mu[f] / q[f], ens_acc=ens_acc, ens_fast=ens_fast,
                p_acc=cat(p_acc), p_fast=cat(p_fast) if fast else None, p_tier=cat(p_tier).astype(int), p_U=p_U,
                t_acc=t_acc, t_fast=t_fast)


def gamma_rule(p_fast, p_acc, l):
    """Margin from the pilot: conformal (1 - GAMMA_ALPHA) quantile of |ENS_fast/l - 1| over disagreeing pilot draws,
    floored at GAMMA_FLOOR and capped at GAMMA_CAP."""
    dis = (p_fast > l) != (p_acc > l)
    s = np.sort(np.abs(p_fast[dis] / l - 1.0))
    n = len(s)
    k = math.ceil((n + 1) * (1.0 - GAMMA_ALPHA))
    raw = float(s[k - 1]) if k <= n else float("inf")
    return min(GAMMA_CAP, max(GAMMA_FLOOR, raw)), raw, n


def routed_Y(w, yf, ya, pi, u):
    """Terms Y_c of design (c). Draw i goes to the accurate model when u_i < pi_i (u uniform on [0, 1)), and only
    routed draws use the accurate value, Y = w [yf + (ya - yf) R/pi]."""
    route = u < pi
    corr = np.zeros(len(w))
    corr[route] = (ya[route] - yf[route]) / pi[route]
    return w * (yf + corr), route


# ------------------------------------------------------------------ stage "mf" (and "verify")
def mf_task(args):
    """One repetition of designs (b) and (c) at threshold l (or, with kind "verify", of the stored design B)."""
    kind, l, j, rep, seq_draw, seq_route, n_main, m_pilot = args
    rng = np.random.default_rng(seq_draw)
    if kind == "verify":
        R = rep_core(G, SCORES["acc"], l, rng, n_main, m_pilot, fast=False)
        return dict(kind=kind, l=l, rep=rep, est=float((R["w"] * (R["ens_acc"] > l)).mean()))
    R = rep_core(G, SCORES["fast"], l, rng, n_main, m_pilot, fast=True)
    w, ea, ef = R["w"], R["ens_acc"], R["ens_fast"]
    ya, yf = (ea > l).astype(float), (ef > l).astype(float)
    Yb = w * ya
    gam, gam_raw, n_dis_pilot = gamma_rule(R["p_fast"], R["p_acc"], l)
    inm = np.abs(ef / l - 1.0) <= gam
    pi = np.where(inm, 1.0, R_MIN)
    u = np.random.default_rng(seq_route).random(n_main)
    Yc, route = routed_Y(w, yf, ya, pi, u)
    Yc1, route1 = routed_Y(w, yf, ya, np.ones(n_main), u)   # same code path, every draw routed: must equal Yb
    D = ya - yf
    nt = len(TIER_EDGES)
    grp = np.where(R["tier"][R["f"]] >= 0, R["tier"][R["f"]], nt)
    a_term = w ** 2 * D ** 2 * (1.0 - pi) / pi
    A = float(np.mean(a_term))
    miss, false = (ya > 0) & (yf == 0), (yf > 0) & (ya == 0)
    dis = miss | false
    pa, pf = R["p_acc"], R["p_fast"]
    return dict(
        kind=kind, l=float(l), rep=int(rep), est_b=float(Yb.mean()), est_c=float(Yc.mean()),
        allrouted_equal=bool(route1.all() and Yc1.mean() == Yb.mean() and np.array_equal(Yc1, Yb)),
        var_y_b=float(Yb.var(ddof=1)), var_y_c=float(Yc.var(ddof=1)), A=A, wmean=float(w.mean()), qsum=float(R["q"].sum()),
        A_grp=[float(a_term[grp == g].sum() / n_main) for g in range(nt + 1)],
        n_routed_fexc=int(np.sum(route & (yf > 0))), dis_out_grp=np.bincount(grp[dis & ~inm], minlength=nt + 1).tolist(),
        dis_out_routed_grp=np.bincount(grp[dis & ~inm & route], minlength=nt + 1).tolist(),
        gamma=gam, gamma_raw=gam_raw, n_dis_pilot=int(n_dis_pilot), x=R["x"].tolist(), m=R["m"].tolist(),
        a=R["a"].tolist(), pilot_runs=int(R["m"].sum()), main_runs=int(n_main),
        n_routed=int(route.sum()), n_inmargin=int(inm.sum()), k_acc=int(ya.sum()), k_fast=int(yf.sum()),
        n_miss=int(miss.sum()), n_false=int(false.sum()), n_dis_out=int((dis & ~inm).sum()),
        n_miss_out=int((miss & ~inm).sum()), n_miss_routed_out=int((miss & ~inm & route).sum()),
        wsum_acc=float(np.sum(w * ya)), wsum_miss=float(np.sum(w * miss)), wsum_dis_out=float(np.sum(w * (dis & ~inm))),
        mono_viol=int(np.sum(ef > ea) + np.sum(pf > pa)), mono_maxdiff=float(max(np.max(ef - ea), np.max(pf - pa, initial=-np.inf))),
        pilot_miss=int(np.sum((pa > l) & (pf <= l))), pilot_k=int(np.sum(pa > l)),
        draws=np.bincount(grp, minlength=nt + 1).tolist(), hits=np.bincount(grp[ya > 0], minlength=nt + 1).tolist(),
        routed_grp=np.bincount(grp[route], minlength=nt + 1).tolist(),
        t_acc=R["t_acc"], t_fast=R["t_fast"])


# ------------------------------------------------------------------ stage "timing" (one process, before the pool)
def stage_timing(score_fast, n_reps, n_main, m_pilot, n_pairs, wait_min):
    """Draws of n_reps repetitions of design (b) at L_TIME, then both models on the same draws in n_pairs timed pairs;
    in every pair each model runs on a fresh Grid118 (empty topology cache), the order alternating (accurate, fast),
    (fast, accurate), ..."""
    batches = []                                          # the pilot batches and the main batch of each repetition
    for seq in np.random.SeedSequence(SEED_TIME).spawn(n_reps):
        R = rep_core(new_grid(), score_fast, L_TIME, np.random.default_rng(seq), n_main, m_pilot, fast=False)
        batches += R["p_U"] + [R["U"]]
    nrun = sum(len(U) for U in batches)
    load_start = wait_idle("timing", wait_min)
    res, pairs = {"acc": [], "fast": []}, []
    for k in range(n_pairs):
        tp = {}
        for model in (("acc", "fast") if k % 2 == 0 else ("fast", "acc")):
            g = new_grid()
            t0 = time.perf_counter()
            for U in batches:
                if model == "acc":
                    g.simulate(H, LAM, U)
                else:
                    g.simulate(H, LAM, U, max_gen=K_FAST)
            tp[model] = time.perf_counter() - t0
            res[model].append(tp[model])
        pairs.append(dict(first="acc" if k % 2 == 0 else "fast", fast_s=tp["fast"], acc_s=tp["acc"], load=os.getloadavg()))
    return dict(n_runs=nrun, acc_s=res["acc"], fast_s=res["fast"], pairs=pairs, load_start=load_start,
                load=os.getloadavg())


# ------------------------------------------------------------------ stage "reftail" (fast model on the stored reference)
def reftail_task(args):
    """Both models on the stored reference rows of a few chunks, U regenerated as stratified_sampling_one_hour.ref_task draws it."""
    items, chunk = args
    out = []
    for cid, seq, rows in items:
        U = np.random.default_rng(seq).standard_normal((chunk, G.udim))[rows]
        t0 = time.perf_counter()
        ea = G.simulate(H, LAM, U)["ens"]
        t1 = time.perf_counter()
        ef = G.simulate(H, LAM, U, max_gen=K_FAST)["ens"]
        out.append((cid, ea, ef, t1 - t0, time.perf_counter() - t1))
    return out


def stage_reftail(pool, ref, lmin):
    """Every stored reference run with ENS > lmin, rerun on both models; arrays aligned with ref['tail_*'][sel]."""
    sel = np.flatnonzero(ref["tail_ens"] > lmin)
    tc, tr = ref["tail_chunk"][sel], ref["tail_row"][sel]
    assert np.all(np.diff(tc) >= 0) and ref["chunk"] == rgs.REF_CHUNK
    nchunk = ref["n"] // ref["chunk"]
    seqs = np.random.SeedSequence(rgs.SEED_REF).spawn(nchunk)
    st = np.searchsorted(tc, np.arange(nchunk + 1))
    items = [(c, seqs[c], tr[st[c]:st[c + 1]]) for c in range(nchunk) if st[c + 1] > st[c]]
    tasks = [(items[i:i + 5], ref["chunk"]) for i in range(0, len(items), 5)]
    ea, ef = np.full(len(sel), np.nan), np.full(len(sel), np.nan)
    t_acc = t_fast = 0.0
    t0 = time.time()
    for res in pool.imap_unordered(reftail_task, tasks):
        for cid, a, f, ta, tf in res:
            ea[st[cid]:st[cid + 1]], ef[st[cid]:st[cid + 1]] = a, f
            t_acc += ta; t_fast += tf
    assert np.all(np.isfinite(ea)) and np.all(np.isfinite(ef))
    return dict(lmin=float(lmin), sel=sel, ens_acc=ea, ens_fast=ef, t_acc=t_acc, t_fast=t_fast, wall_s=time.time() - t0)


# ------------------------------------------------------------------ helpers
def ztest(est, p_ref, n_ref, var_rep=None):
    """z test of the mean of the repetitions against the reference; var_rep is the variance of one repetition's
    estimate (the empirical variance of the repetitions when not given)."""
    v = est.var(ddof=1) if var_rep is None else var_rep
    se = math.sqrt(v / len(est) + p_ref * (1 - p_ref) / n_ref)
    z = (est.mean() - p_ref) / se
    return float(z), float(2 * stats.norm.sf(abs(z)))


def holm(pv):
    """Holm step-down adjusted p-values."""
    pv = np.asarray(pv, float)
    o = np.argsort(pv)
    adj = np.minimum(1.0, np.maximum.accumulate((len(pv) - np.arange(len(pv))) * pv[o]))
    out = np.empty_like(adj)
    out[o] = adj
    return out


def tier_index(score, l):
    """Tier of every family (0..nt-1), nt for the rest."""
    t = tiers_for(score, l)
    return np.where(t >= 0, t, len(TIER_EDGES))


def gmat(a_list, tidx):
    """g[r, t] = mu(F)/q_r(F) for every family F of tier t (t = nt the rest) in repetition r, with q_r built from the
    pilot allocation a_r exactly as rep_core builds it (q = 0.9 q_pilot + 0.1 mu, renormalized)."""
    nt = len(TIER_EDGES)
    A = np.array(a_list, float)
    muT = np.bincount(tidx, weights=MU, minlength=nt + 1)[:nt]
    rel = A / np.where(muT > 0, muT, 1.0)
    S = (1.0 - C_DEF) * A.sum(1) + C_DEF * MU.sum()
    g = np.ones((len(A), nt + 1))
    ok = A.sum(1) > 0
    g[ok, :nt] = S[ok, None] / ((1.0 - C_DEF) * rel[ok] + C_DEF)
    g[ok, nt] = S[ok] / C_DEF
    return g


def implied(l, a_a, a_b, gam, tidx_a, tidx_b, ref, tail, n_main, n_redraw, prng):
    """Implied second moments of designs (a), (b), and (c) at threshold l under the 1e8-run reference.
    (a), (b): mean over repetitions of sum_F mu_F^2 pi_F/q_r(F), pi_F the reference's exceedance share of family F.
    (c): that of (b) plus A = mean_r (1/R_MIN - 1) sum_F mu_F^2/q_r(F) m_F(l, gamma_r)/n_F, m_F the reference runs of F
    misclassified by the fast model with |ENS_fast/l - 1| > gamma_r. tail = (family, stored ENS_acc, ENS_fast) of the
    reference runs rerun by stage "reftail". Poisson redraws: every family's runs are split into cells (agreeing
    exceedances; misclassified runs by the set of repetitions whose margin leaves them out), each cell count redrawn
    from a Poisson law with its observed mean, so the counts by family are redrawn as in stratified_sampling_one_hour.py."""
    nt, NF = len(TIER_EDGES), len(MU)
    kF, nF = ref["fam_k"][:, list(L_FAM).index(l)], np.maximum(ref["fam_n"], 1)
    piF = kF / nF
    p = float(np.sum(MU * piF))
    ga, gb = gmat(a_a, tidx_a), gmat(a_b, tidx_b)
    Ga, Gb = ga.mean(0), gb.mean(0)
    s2a, s2b = float(np.sum(MU * piF * Ga[tidx_a])), float(np.sum(MU * piF * Gb[tidx_b]))
    fam, ea, ef = tail
    E, Fx = ea > l, ef > l
    miss, false = E & ~Fx, Fx & ~E
    D = miss | false
    R = len(gam)
    order = np.argsort(gam, kind="stable")
    gs = np.asarray(gam, float)[order]
    cg = np.vstack([np.zeros(nt + 1), np.cumsum(gb[order], 0)])           # sums of g over repetitions sorted by gamma
    cig = np.vstack([np.zeros(nt + 1), np.cumsum(1.0 / gb[order], 0)])
    kk = np.zeros(len(fam), np.int64)
    kk[D] = np.searchsorted(gs, np.abs(ef[D] / l - 1.0), side="left")    # repetitions with gamma_r < |ENS_fast/l - 1|
    fD, kD = fam[D], kk[D]
    tD, cD = tidx_b[fD], MU[fD] / nF[fD]
    A_grp = (1.0 / R_MIN - 1.0) * np.bincount(tD, weights=cD * cg[kD, tD] / R, minlength=nt + 1)
    out_grp = n_main * np.bincount(tD, weights=cD * cig[kD, tD], minlength=nt + 1)   # summed over the repetitions
    # cells for the Poisson redraws
    typ = np.zeros(len(fam), np.int64)
    typ[miss], typ[false] = 1, 2
    use = E | false
    uk, cnt = np.unique((fam[use].astype(np.int64) * (R + 1) + kk[use]) * 3 + typ[use], return_counts=True)
    cf, ck, ct = uk // (3 * (R + 1)), (uk // 3) % (R + 1), uk % 3
    cc, inE = MU[cf] / nF[cf], (ct != 2).astype(float)
    hv = np.where(ct > 0, cg[ck, tidx_b[cf]] / R, 0.0)
    Wm = np.vstack([cc * inE, cc * inE * Ga[tidx_a[cf]], cc * inE * Gb[tidx_b[cf]], (1.0 / R_MIN - 1.0) * cc * hv])
    pt = Wm @ cnt
    red = []
    for b0 in range(0, n_redraw, 50):
        nb = min(50, n_redraw - b0)
        red.append(Wm @ prng.poisson(cnt[:, None].astype(float), size=(len(cnt), nb)))
    red = np.hstack(red)
    return dict(p=p, s2a=s2a, s2b=s2b, A=float(A_grp.sum()), A_grp=A_grp, out_grp=out_grp, Ga=Ga, Gb=Gb,
                kF_check=bool(np.array_equal(np.bincount(fam[E], minlength=NF), kF)),
                cells_check=float(np.max(np.abs(pt / np.array([p, s2a, s2b, max(A_grp.sum(), 1e-300)]) - 1.0)
                                         * np.array([1, 1, 1, A_grp.sum() > 0]))),
                k_tail=int(E.sum()), n_miss=int(miss.sum()), n_false=int(false.sum()), n_cells=int(len(cnt)),
                red=dict(p=red[0], s2a=red[1], s2b=red[2], A=red[3]))


def cov_from(s2, p, n_main):
    return np.sqrt(np.maximum(s2 - p ** 2, 0.0) / n_main) / p


def cov_boot(xs):
    m = xs.mean(axis=1)
    return xs.std(axis=1, ddof=1) / np.where(m > 0, m, np.nan)


def pct(v):
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (float("nan"), float("nan"))


def main():
    global G, MU, REP, SCORES
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=30)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--wait-idle", type=float, default=0.0, help="minutes to wait for an idle machine before timing")
    args = ap.parse_args()
    assert 1 <= args.procs <= 30
    quick = args.quick
    build = BUILD + ("_smoke" if quick else "")
    os.makedirs(build, exist_ok=True)
    sys.stdout = Tee(os.path.join(build, "random_accurate_runs_one_hour.log"))
    T0 = time.time()
    reps = QUICK["reps"] if quick else R_MF
    thr = [float(l) for l in (QUICK["thresholds"] if quick else THRESHOLDS)]
    n_time, n_verify, n_boot = (QUICK["n_time"], QUICK["n_verify"], QUICK["n_boot"]) if quick else (N_TIME_REPS, N_VERIFY, N_BOOT)
    n_spairs, n_tpairs, n_boot_ref = ((QUICK["n_screen_pairs"], QUICK["n_time_pairs"], QUICK["n_boot_ref"]) if quick
                                      else (N_SCREEN_PAIRS, N_TIME_PAIRS, N_BOOT_REF))
    l_tail = min(thr)                                     # stage "reftail" reruns the reference runs above this
    n_main, m_pilot = N_MAIN, M_PILOT
    print("=" * 100)
    print(f"Multifidelity routing on the family-stratified estimator at {H} h (lam = {LAM}), DC cascade model of the IEEE "
          f"118-bus system{' (QUICK TEST: ' + str(reps) + ' repetitions at ' + ', '.join(f'{l:.0f}' for l in thr) + ' MWh)' if quick else ''}")
    print(f"presets: K_FAST = {K_FAST}, R_MIN = {R_MIN}, margin floor {GAMMA_FLOOR}, cap {GAMMA_CAP}, conformal level "
          f"{1 - GAMMA_ALPHA}; M_PILOT = {m_pilot}, N_MAIN = {n_main}, C_DEF = {C_DEF}; repetitions {reps}; seeds "
          f"{SEED_MF} (draws), {SEED_ROUTE} (routing), {SEED_BOOT} (bootstrap), {SEED_TIME} (timing draws), {SEED_POIS} (Poisson "
          f"redraws of the reference, added after the review)")
    print(f"started {time.strftime('%Y-%m-%d %H:%M:%S')}, load average {os.getloadavg()}")
    G = new_grid()
    MU = mu_exact(G.nl)
    REP = representatives(G.nl)
    NF, nt = len(MU), len(TIER_EDGES)

    # ---------------------------------------------------------------- stored design B (design (a)) and reference
    summ_a = json.load(open(os.path.join(STORED, "summary.json")))["summary"]
    st_a = pickle.load(open(os.path.join(STORED, "strat.pkl"), "rb"))
    scr_a = pickle.load(open(os.path.join(STORED, "screen.pkl"), "rb"))
    ref = pickle.load(open(os.path.join(STORED, "reference.pkl"), "rb"))
    N_ref = ref["n"]

    # ---------------------------------------------------------------- screen (fast, and accurate for the check)
    warnings = []
    scr, hit = cached(os.path.join(build, "screen_fast.pkl"), args.reuse, lambda: stage_screen(n_spairs, args.wait_idle))
    acc_score = np.maximum(scr["acc_median"]["ens"], scr["acc_high"]["ens"])
    fast_score = np.maximum(scr["fast_median"]["ens"], scr["fast_high"]["ens"])
    stored_score = np.maximum(scr_a["median"]["ens"], scr_a["high"]["ens"])
    SCORES = {"fast": fast_score, "acc": stored_score}
    screen_runs = 2 * NF
    t_scr_f = scr["fast_median"]["sim_s"] + scr["fast_high"]["sim_s"]
    t_scr_a = scr["acc_median"]["sim_s"] + scr["acc_high"]["sim_s"]
    rs_pairs = [pp["fast_s"] / pp["acc_s"] for pp in scr["pairs"]]
    rho_screen = float(np.median(rs_pairs))
    print("=" * 100)
    print(f"screen{' (stored)' if hit else ''}: {screen_runs} runs per model; fast {t_scr_f:.2f} s, accurate {t_scr_a:.2f} s "
          f"in {len(rs_pairs)} timed pairs on one process (fresh grids, order alternating); rho_screen = median over the "
          f"pairs {rho_screen:.4f} (range {min(rs_pairs):.4f} to {max(rs_pairs):.4f}; pooled {t_scr_f / t_scr_a:.4f}); "
          f"1-minute load average before {scr['load_start'][0]:.2f}, after each pair "
          + ", ".join(f"{pp['load'][0]:.2f}" for pp in scr["pairs"]))
    if scr["load_start"][0] > LOAD_MAX:
        warnings.append(f"WARNING: 1-minute load average {scr['load_start'][0]:.2f} > {LOAD_MAX} before the screen timing; "
                        f"rho_screen was measured on a busy machine")
        print("  " + warnings[-1])
    same = bool(np.array_equal(acc_score, stored_score))
    print(f"  accurate screen rerun equals build/grid_strat/screen.pkl bit for bit: {same}")
    sv = int(np.sum(scr["fast_median"]["ens"] > scr["acc_median"]["ens"]) + np.sum(scr["fast_high"]["ens"] > scr["acc_high"]["ens"]))
    print(f"  screen draws with ENS_fast > ENS_acc: {sv} of {screen_runs}; largest score: fast {fast_score.max():.1f}, "
          f"accurate {acc_score.max():.1f} MWh")
    for l in thr:
        tf, ta = tiers_for(fast_score, l), tiers_for(stored_score, l)
        print(f"  l = {l:.0f}: families in T1, T2, T3 by the fast screen {[int(np.sum(tf == t)) for t in range(nt)]} "
              f"(mu {', '.join(f'{MU[tf == t].sum():.3e}' for t in range(nt))}), by the accurate screen "
              f"{[int(np.sum(ta == t)) for t in range(nt)]}")

    # ---------------------------------------------------------------- timing on one process (before the pool)
    tim, hit = cached(os.path.join(build, "timing.pkl"), args.reuse,
                      lambda: stage_timing(fast_score, n_time, n_main, m_pilot, n_tpairs, args.wait_idle))
    rm_pairs = [pp["fast_s"] / pp["acc_s"] for pp in tim["pairs"]]
    rho_main = float(np.median(rm_pairs))
    print(f"timing{' (stored)' if hit else ''}: {tim['n_runs']} pilot and main draws of {n_time} repetition(s) of design (b) "
          f"at {L_TIME:.0f} MWh in {len(rm_pairs)} timed pairs (fresh grids, order alternating): accurate "
          f"{', '.join(f'{v:.2f}' for v in tim['acc_s'])} s, fast {', '.join(f'{v:.2f}' for v in tim['fast_s'])} s; "
          f"rho_main = median over the pairs {rho_main:.4f} (range {min(rm_pairs):.4f} to {max(rm_pairs):.4f}; pooled "
          f"{np.sum(tim['fast_s']) / np.sum(tim['acc_s']):.4f}); {1e3 * np.sum(tim['acc_s']) / (len(rm_pairs) * tim['n_runs']):.4f} "
          f"ms per accurate run; 1-minute load average before {tim['load_start'][0]:.2f}, after each pair "
          + ", ".join(f"{pp['load'][0]:.2f}" for pp in tim["pairs"]))
    if tim["load_start"][0] > LOAD_MAX:
        warnings.append(f"WARNING: 1-minute load average {tim['load_start'][0]:.2f} > {LOAD_MAX} before the timing of the "
                        f"main-stage draws; rho_main was measured on a busy machine")
        print("  " + warnings[-1])
    rhos = [("measured", rho_screen, rho_main)] + [(f"{r:g}", r, r) for r in RHO_PROJ]

    # ---------------------------------------------------------------- pool: verify and mf
    sys.stdout.flush()
    with get_context("fork").Pool(args.procs) as pool:
        def run_verify():
            j = int(np.flatnonzero(THRESHOLDS == L_VERIFY)[0])
            seqs = np.random.SeedSequence(SEED_STORED_B).spawn(len(THRESHOLDS))[j].spawn(rgs.R_STRAT)
            tasks = [("verify", L_VERIFY, j, r, seqs[r], None, n_main, m_pilot) for r in range(n_verify)]
            return pool.map(mf_task, tasks)
        ver, _ = cached(os.path.join(build, "verify.pkl"), args.reuse, run_verify)

        def run_mf():
            tasks = []
            for l in thr:
                j = int(np.flatnonzero(THRESHOLDS == l)[0])
                sd = np.random.SeedSequence(SEED_MF).spawn(len(THRESHOLDS))[j].spawn(reps)
                sr = np.random.SeedSequence(SEED_ROUTE).spawn(len(THRESHOLDS))[j].spawn(reps)
                tasks += [("mf", l, j, r, sd[r], sr[r], n_main, m_pilot) for r in range(reps)]
            t0 = time.time()
            out = []
            for k, a in enumerate(pool.imap_unordered(mf_task, tasks, chunksize=2)):
                out.append(a)
                if (k + 1) % 500 == 0:
                    print(f"  mf: {k + 1}/{len(tasks)} repetitions, {time.time() - t0:.0f} s", flush=True)
            return dict(reps=out, wall_s=time.time() - t0, procs=args.procs, reps_per_l=reps, thresholds=thr)
        mf, _ = cached(os.path.join(build, "mf.pkl"), args.reuse, run_mf)
        rt, _ = cached(os.path.join(build, "reftail.pkl"), args.reuse, lambda: stage_reftail(pool, ref, l_tail))
    assert mf["reps_per_l"] == reps and mf["thresholds"] == thr, "stored mf.pkl was made with other settings"
    assert rt["lmin"] == l_tail, "stored reftail.pkl was made with other settings"

    stored_by = {(r["l"], r["rep"]): r["est"] for r in st_a["reps"] if r["design"] == "B"}
    ver_ok = all(v["est"] == stored_by[(L_VERIFY, v["rep"])] for v in ver)
    print("=" * 100)
    print(f"verify: this script's sampler with the accurate screen and seed {SEED_STORED_B} reproduces stored design B at "
          f"{L_VERIFY:.0f} MWh, repetitions 0 to {n_verify - 1}, bit for bit: {ver_ok} "
          "(" + ", ".join(f"{v['est']:.10e}" for v in sorted(ver, key=lambda v: v["rep"])) + ")")
    print(f"mf: {len(mf['reps'])} repetitions, {mf['wall_s']:.0f} s wall on {mf['procs']} processes")
    t_acc = sum(r["t_acc"] for r in mf["reps"]); t_fast = sum(r["t_fast"] for r in mf["reps"])
    n_acc_all = sum(r["pilot_runs"] + r["main_runs"] for r in mf["reps"])
    print(f"  simulation time in the workers: accurate {t_acc:.0f} s ({1e3 * t_acc / n_acc_all:.4f} ms per run), fast "
          f"{t_fast:.0f} s ({1e3 * t_fast / n_acc_all:.4f} ms per run); in-pool ratio {t_fast / t_acc:.4f}; "
          f"{(t_acc + t_fast) / len(mf['reps']):.2f} core-seconds per repetition")
    allrouted = all(r["allrouted_equal"] for r in mf["reps"])
    print(f"  design (c) with every draw routed equals design (b) bit for bit in every repetition: {allrouted}")
    wm = np.array([r["wmean"] for r in mf["reps"]])
    print(f"  weights: mean over repetitions of the mean of mu/q over the main draws {wm.mean():.5f} (E_q[mu/q] = 1; z = "
          f"{(wm.mean() - 1) / (wm.std(ddof=1) / math.sqrt(len(wm))):+.2f}); largest |sum q - 1| "
          f"{max(abs(r['qsum'] - 1) for r in mf['reps']):.1e}")

    # ---------------------------------------------------------------- stage "reftail": checks
    sel = rt["sel"]
    fam_t, ea_t, ef_t, ea_re = ref["tail_fam"][sel].astype(np.int64), ref["tail_ens"][sel], rt["ens_fast"], rt["ens_acc"]
    tail = (fam_t, ea_t, ef_t)
    cls_mis = {int(l): int(np.sum((ea_re > l) != (ea_t > l))) for l in THRESHOLDS if l >= l_tail}
    fpos = {int(l): int(np.sum((ef_t > l) & (ea_t <= l))) for l in thr}
    mono_ref, mono_ref_st = int(np.sum(ef_t > ea_re)), int(np.sum(ef_t > ea_t + 1e-9))
    print("=" * 100)
    print(f"reftail: {len(sel)} reference runs with ENS > {l_tail:.0f} MWh rerun on both models ({rt['wall_s']:.0f} s wall; "
          f"simulation time accurate {rt['t_acc']:.0f} s, fast {rt['t_fast']:.0f} s); largest |ENS_acc rerun - stored| "
          f"{np.max(np.abs(ea_re - ea_t)):.2e} MWh; classification mismatches with the stored values by threshold: {cls_mis}")
    print(f"  ENS_fast > ENS_acc (rerun) in {mono_ref} runs (largest difference {np.max(ef_t - ea_re):.3g} MWh); ENS_fast > "
          f"stored ENS_acc + 1e-9 MWh in {mono_ref_st}; false positives (ENS_fast > l >= ENS_acc) by threshold: {fpos} (runs "
          f"with ENS_acc <= {l_tail:.0f} MWh are not rerun; ENS_fast is a partial sum of the same nonnegative sheds)")

    # ---------------------------------------------------------------- analysis by threshold
    brng = np.random.default_rng(SEED_BOOT)
    prng = np.random.default_rng(SEED_POIS)
    jl = {int(v): j for j, v in enumerate(L_FAM)}
    summary = {}
    names = {"a": "(a) accurate screen (stored design B)", "b": "(b) fast screen", "c": "(c) fast screen + routing"}
    rnames = [nm for nm, _, _ in rhos]
    rlab = lambda nm: f"rho {nm}" + (f" = {rho_screen:.3f} (screen), {rho_main:.3f} (other)" if nm == "measured" else
                                     " (projection)")
    two = lambda flag, imp, emp: (imp, emp) if flag else (emp, imp)
    for l in thr:
        R = sorted([r for r in mf["reps"] if r["l"] == l], key=lambda r: r["rep"])
        Ra = sorted([r for r in st_a["reps"] if r["design"] == "B" and r["l"] == l], key=lambda r: r["rep"])
        Sa = summ_a[f"B_{int(l)}"]
        k_ref = int(ref["cnt_grid"][int(round(l / 10.0))])
        p_ref = k_ref / N_ref
        direct10 = (1 - p_ref) / (0.01 * p_ref)
        est = {"a": np.array([r["est"] for r in Ra]), "b": np.array([r["est_b"] for r in R]),
               "c": np.array([r["est_c"] for r in R])}
        nR = len(R)
        pilot = np.array([r["pilot_runs"] for r in R]); assert np.all(pilot == pilot[0]); pilot = int(pilot[0])
        routed = np.array([r["n_routed"] for r in R], float)
        # (a) must match the stored design B
        mean_a, cov_a = est["a"].mean(), est["a"].std(ddof=1) / est["a"].mean()
        a_match = abs(mean_a / Sa["mean"] - 1) < 1e-12 and abs(cov_a / Sa["cov"] - 1) < 1e-9
        # bootstrap of the repetitions (paired for b and c, independent for a)
        ib = brng.integers(0, nR, size=(n_boot, nR))
        ia = brng.integers(0, len(Ra), size=(n_boot, len(Ra)))
        cvb = {"a": cov_boot(est["a"][ia]), "b": cov_boot(est["b"][ib]), "c": cov_boot(est["c"][ib])}
        routed_b = routed[ib].mean(axis=1)
        # counts per repetition: accurate runs fixed (screen + pilot) and in the main stage (scaled for a 10% CoV);
        # fast runs of the screen and of the pilot (fixed) and of the main stage (scaled)
        cnt = {"a": dict(acc_screen=screen_runs, acc_pilot=int(Sa["pilot"]), main=float(n_main), main_b=float(n_main),
                         f_screen=0.0, f_fixed=0.0, f_main=0.0),
               "b": dict(acc_screen=0, acc_pilot=pilot, main=float(n_main), main_b=float(n_main),
                         f_screen=float(screen_runs), f_fixed=0.0, f_main=0.0),
               "c": dict(acc_screen=0, acc_pilot=pilot, main=float(routed.mean()), main_b=routed_b,
                         f_screen=float(screen_runs), f_fixed=float(pilot), f_main=float(n_main))}
        # implied second moments under the reference (stage "reftail" for the routing term of (c))
        tidx_a, tidx_b = tier_index(stored_score, l), tier_index(fast_score, l)
        I = implied(l, [r["a"] for r in Ra], [r["a"] for r in R], [r["gamma"] for r in R], tidx_a, tidx_b, ref, tail,
                    n_main, n_boot_ref, prng)
        p_fam, rd = I["p"], I["red"]
        cov_I = {"a": float(cov_from(I["s2a"], p_fam, n_main)), "b": float(cov_from(I["s2b"], p_fam, n_main)),
                 "c": float(cov_from(I["s2b"] + I["A"], p_fam, n_main))}
        cov_Ir = {"a": cov_from(rd["s2a"], rd["p"], n_main), "b": cov_from(rd["s2b"], rd["p"], n_main),
                  "c": cov_from(rd["s2b"] + rd["A"], rd["p"], n_main)}
        with np.errstate(divide="ignore", invalid="ignore"):
            direct_r = (1 - rd["p"]) / (0.01 * rd["p"])
        A_main = float(np.mean([r["A"] for r in R]))
        A_main_grp = np.mean([r["A_grp"] for r in R], 0)
        cov_c_main = float(cov_from(I["s2b"] + A_main, p_fam, n_main))      # cross-check: routing term of the main draws
        piF = ref["fam_k"][:, jl[int(l)]] / np.maximum(ref["fam_n"], 1)
        exp_rest_hits = nR * n_main * C_DEF * float(np.sum(MU[tidx_b == nt] * piF[tidx_b == nt]))
        obs_rest_hits = int(sum(r["hits"][nt] for r in R))
        exp_rout_rest = R_MIN * float(I["out_grp"][nt])
        exp_rare = {"a": float(Sa["exp_rest_hits"]), "b": exp_rest_hits, "c": min(exp_rest_hits, exp_rout_rest)}
        emp_ok = {d: exp_rare[d] >= RARE_MIN for d in "abc"}
        D, BT, BI = {}, {}, {}                               # BT, BI: bootstrap and Poisson-redraw replicates
        for d in "abc":
            e, C = est[d], cnt[d]
            mean, sd = e.mean(), e.std(ddof=1)
            cov = sd / mean if mean > 0 else float("inf")
            z, pz = ztest(e, p_ref, N_ref)
            zi, pzi = ztest(e, p_ref, N_ref, var_rep=(cov_I[d] * p_fam) ** 2)
            acc10 = lambda cv, mainruns: C["acc_screen"] + C["acc_pilot"] + mainruns * cv ** 2 / 0.01
            fast10 = lambda cv: C["f_fixed"] + C["f_main"] * cv ** 2 / 0.01      # fast runs other than the screen
            work = lambda r10, cv, rs, rm: r10 + rs * C["f_screen"] + rm * fast10(cv)
            r10, r10_b = acc10(cov, C["main"]), acc10(cvb[d], C["main_b"])
            W = {nm: work(r10, cov, rs, rm) for nm, rs, rm in rhos}
            Wb = {nm: work(r10_b, cvb[d], rs, rm) for nm, rs, rm in rhos}
            ri, ri_r = acc10(cov_I[d], C["main"]), acc10(cov_Ir[d], C["main"])
            Wi = {nm: work(ri, cov_I[d], rs, rm) for nm, rs, rm in rhos}
            Wi_r = {nm: work(ri_r, cov_Ir[d], rs, rm) for nm, rs, rm in rhos}
            D[d] = dict(mean=float(mean), sd=float(sd), cov=float(cov), cov_ci=pct(cvb[d]), rel=float(mean / p_ref - 1),
                        z=z, pz=pz, z_impl=zi, pz_impl=pzi, exp_rare=exp_rare[d], emp_reliable=bool(emp_ok[d]),
                        acc_screen=C["acc_screen"], acc_pilot=C["acc_pilot"], acc_main=C["main"],
                        acc_main_sd=float(routed.std(ddof=1)) if d == "c" else 0.0,
                        fast_screen=C["f_screen"], fast_pilot=C["f_fixed"], fast_main=C["f_main"],
                        fast_rep=C["f_screen"] + C["f_fixed"] + C["f_main"],
                        runs10_acc=float(r10), runs10_acc_ci=pct(r10_b), runs10_fast=float(C["f_screen"] + fast10(cov)),
                        work=W, gain_direct_acc=direct10 / r10, gain_direct_work={k: direct10 / v for k, v in W.items()},
                        cov_implied=cov_I[d], cov_implied_ci=pct(cov_Ir[d]), runs10_implied=float(ri),
                        runs10_implied_ci=pct(ri_r), runs10_fast_implied=float(C["f_screen"] + fast10(cov_I[d])),
                        work_implied=Wi, work_implied_ci={nm: pct(Wi_r[nm]) for nm in rnames},
                        gain_direct_acc_implied=direct10 / ri, gain_direct_acc_implied_ci=pct(direct_r / ri_r),
                        gain_direct_work_implied={nm: direct10 / Wi[nm] for nm in rnames},
                        gain_direct_work_implied_ci={nm: pct(direct_r / Wi_r[nm]) for nm in rnames})
            BT[d], BI[d] = dict(_acc=r10_b, **Wb), dict(_acc=ri_r, **Wi_r)
        D["a"].update(cov_ci_stored=(Sa["cov_lo"], Sa["cov_hi"]), runs10_stored=Sa["runs10"], cov_implied_stored=Sa["cov_implied"],
                      runs10_implied_stored=Sa["runs10_implied"],
                      runs10_implied_stored_ci=(Sa["runs10_implied_lo"], Sa["runs10_implied_hi"]))
        a_impl_rel = D["a"]["runs10_implied"] / Sa["runs10_implied"] - 1
        for d in "ab":
            D[d]["cov_implied_main"] = D[d]["cov_implied"]
        D["c"]["cov_implied_main"] = cov_c_main
        D["c"]["runs10_implied_main"] = pilot + routed.mean() * cov_c_main ** 2 / 0.01
        # factors (a)/(b) (fast screen) and (b)/(c) (routing), on both bases, in accurate runs and in work
        fac = {}
        for basis, rk, wk, BB in (("emp", "runs10_acc", "work", BT), ("impl", "runs10_implied", "work_implied", BI)):
            for kind in ["acc"] + rnames:
                v = {d: (D[d][rk] if kind == "acc" else D[d][wk][kind]) for d in "abc"}
                bk = "_acc" if kind == "acc" else kind
                for which, (num, den) in (("screen", ("a", "b")), ("route", ("b", "c"))):
                    fac[f"{which}_{basis}_{kind}"] = float(v[num] / v[den])
                    with np.errstate(divide="ignore", invalid="ignore"):
                        fac[f"{which}_{basis}_{kind}_ci"] = pct(BB[num][bk] / BB[den][bk])
        # shares and routing diagnostics
        tot = lambda k: float(sum(r[k] for r in R))
        totg = lambda k: np.sum([r[k] for r in R], 0)
        sh = dict(routed=tot("n_routed") / (nR * n_main), inmargin=tot("n_inmargin") / (nR * n_main),
                  routed_fexc=tot("n_routed_fexc") / max(tot("n_routed"), 1),
                  miss_of_exc=tot("n_miss") / max(tot("k_acc"), 1), false_of_fast=tot("n_false") / max(tot("k_fast"), 1),
                  miss_of_exc_w=tot("wsum_miss") / max(tot("wsum_acc"), 1e-300),
                  miss_of_exc_ref=I["n_miss"] / max(I["k_tail"], 1),
                  dis_out_of_dis=tot("n_dis_out") / max(tot("n_miss") + tot("n_false"), 1),
                  dis_out_w_of_exc_w=tot("wsum_dis_out") / max(tot("wsum_acc"), 1e-300),
                  miss_out=int(tot("n_miss_out")), miss_routed_out=int(tot("n_miss_routed_out")),
                  pilot_miss_of_exc=tot("pilot_miss") / max(tot("pilot_k"), 1),
                  mono_viol=int(tot("mono_viol")), mono_maxdiff=float(max(r["mono_maxdiff"] for r in R)),
                  routed_rest=float(sum(r["routed_grp"][nt] for r in R)) / (nR * n_main),
                  obs_dis_out_grp=totg("dis_out_grp").tolist(), exp_dis_out_grp=I["out_grp"].tolist(),
                  obs_dis_out_routed_grp=totg("dis_out_routed_grp").tolist(),
                  exp_dis_out_routed_grp=(R_MIN * I["out_grp"]).tolist())
        gam = np.array([r["gamma"] for r in R])
        gstat = dict(mean=float(gam.mean()), min=float(gam.min()), max=float(gam.max()),
                     at_floor=float(np.mean(gam == GAMMA_FLOOR)), at_cap=float(np.mean(gam == GAMMA_CAP)),
                     n_dis_pilot=float(np.mean([r["n_dis_pilot"] for r in R])))
        # variance added by routing: est_c - est_b against mean(A)/N, A from the main draws and from the reference
        dd = est["c"] - est["b"]
        extravar_main = float(dd.var(ddof=1) / (A_main / n_main)) if A_main > 0 else float("nan")
        extravar_ref = float(dd.var(ddof=1) / (I["A"] / n_main)) if I["A"] > 0 else float("nan")
        extravar_z = float(dd.mean() / (dd.std(ddof=1) / math.sqrt(nR))) if dd.std() > 0 else 0.0
        summary[str(int(l))] = dict(
            ell=l, p_ref=p_ref, k_ref=k_ref, p_fam=p_fam, direct10=direct10, pilot=pilot, designs=D, factors=fac, shares=sh,
            gamma=gstat, a_matches_stored=bool(a_match), a_implied_rel_diff_stored=float(a_impl_rel),
            extravar_ratio_main=extravar_main, extravar_ratio_ref=extravar_ref, extravar_mean_z=extravar_z,
            A_main=A_main, A_main_grp=A_main_grp.tolist(), A_ref=I["A"], A_ref_grp=I["A_grp"].tolist(),
            exp_rest_hits_b=exp_rest_hits, obs_rest_hits_b=obs_rest_hits, exp_routed_out_rest_c=exp_rout_rest,
            reftail=dict(k_tail=I["k_tail"], n_miss=I["n_miss"], n_false=I["n_false"], n_cells=I["n_cells"],
                         kF_check=I["kF_check"], cells_check=I["cells_check"], false_pos=fpos.get(int(l))),
            cov_within={"b": math.sqrt(np.mean([r["var_y_b"] for r in R]) / n_main) / p_ref,
                        "c": math.sqrt(np.mean([r["var_y_c"] for r in R]) / n_main) / p_ref})
        # ------------------------------------------------------------ print
        print("=" * 100)
        print(f"l = {l:.0f} MWh: reference p = {p_ref:.4e} (k = {k_ref} of {N_ref:.0e}); direct runs for a 10% CoV "
              f"{direct10:.4e}; (a) read from build/grid_strat matches summary.json (mean and CoV): {a_match}; implied "
              f"runs of (a) recomputed here / the stored runs - 1 = {a_impl_rel:.1e}; reference counts by family rebuilt from the "
              f"stored runs: {I['kF_check']}")
        print(f"  expected rare events over the repetitions (empirical CoV marked UNRELIABLE below {RARE_MIN:g}): (a) "
              f"rest-family exceedances {exp_rare['a']:.2f}; (b) rest-family exceedances {exp_rest_hits:.2f} (observed "
              f"{obs_rest_hits}); (c) routed misclassified rest draws outside the margin {exp_rout_rest:.2f} (observed "
              f"{sh['obs_dis_out_routed_grp'][nt]})")
        for d in "abc":
            S = D[d]
            fl = not S["emp_reliable"]
            unrel = f" (UNRELIABLE: {S['exp_rare']:.2f} expected rare events)" if fl else ""
            print(f"  {names[d]}: mean {S['mean']:.4e} ({100 * S['rel']:+.2f}%); bias z = {S['z_impl']:+.2f} (p = "
                  f"{S['pz_impl']:.3f}) with the implied variance, z = {S['z']:+.2f} (p = {S['pz']:.3f}) with the "
                  f"empirical variance{unrel}")
            f1, f2 = two(fl, f"implied CoV {S['cov_implied']:.4f} [{S['cov_implied_ci'][0]:.4f}, {S['cov_implied_ci'][1]:.4f}]"
                             + (f" (routing term from the main draws only: {cov_c_main:.4f})" if d == "c" else ""),
                         f"empirical CoV {S['cov']:.4f} [{S['cov_ci'][0]:.4f}, {S['cov_ci'][1]:.4f}]{unrel}")
            print(f"      {f1}; {f2}")
            print(f"      per repetition: accurate runs screen {S['acc_screen']}, pilot {S['acc_pilot']}, main "
                  f"{S['acc_main']:.1f}; fast runs screen {S['fast_screen']:.0f}, pilot {S['fast_pilot']:.0f}, main "
                  f"{S['fast_main']:.0f}")
            f1, f2 = two(fl, f"implied {S['runs10_implied']:.4e} [{S['runs10_implied_ci'][0]:.4e}, "
                             f"{S['runs10_implied_ci'][1]:.4e}] (gain over direct {S['gain_direct_acc_implied']:.3f} "
                             f"[{S['gain_direct_acc_implied_ci'][0]:.3f}, {S['gain_direct_acc_implied_ci'][1]:.3f}]; fast "
                             f"runs {S['runs10_fast_implied']:.4e})",
                         f"empirical {S['runs10_acc']:.4e} [{S['runs10_acc_ci'][0]:.4e}, {S['runs10_acc_ci'][1]:.4e}] "
                         f"(gain over direct {S['gain_direct_acc']:.3f}; fast runs {S['runs10_fast']:.4e}){unrel}")
            print(f"      accurate runs for a 10% CoV: {f1}; {f2}")
            if d == "a":
                print(f"      (stored design B: implied runs {Sa['runs10_implied']:.4e} [{Sa['runs10_implied_lo']:.4e}, "
                      f"{Sa['runs10_implied_hi']:.4e}], empirical {Sa['runs10']:.4e})")
            wi = "; ".join(f"{rlab(nm)} {S['work_implied'][nm]:.4e} (gain over direct "
                           f"{S['gain_direct_work_implied'][nm]:.3f} [{S['gain_direct_work_implied_ci'][nm][0]:.3f}, "
                           f"{S['gain_direct_work_implied_ci'][nm][1]:.3f}])" for nm in rnames)
            we = "; ".join(f"{rlab(nm)} {S['work'][nm]:.4e} (gain over direct {S['gain_direct_work'][nm]:.3f})"
                           for nm in rnames)
            f1, f2 = two(fl, "implied: " + wi, "empirical" + unrel + ": " + we)
            print(f"      work in accurate-run units (accurate + rho x fast) for a 10% CoV, {f1}")
            print(f"        {f2}")
        for which, lab, (num, den) in (("screen", "(a)/(b), the FAST SCREEN", ("a", "b")),
                                       ("route", "(b)/(c), ROUTING (the only part creditable to routing)", ("b", "c"))):
            fl = not (emp_ok[num] and emp_ok[den])
            line = lambda basis: f"accurate runs {fac[f'{which}_{basis}_acc']:.3f} [{fac[f'{which}_{basis}_acc_ci'][0]:.3f}, " \
                                 f"{fac[f'{which}_{basis}_acc_ci'][1]:.3f}]; work " + "; ".join(
                f"{rlab(nm)} {fac[f'{which}_{basis}_{nm}']:.3f} [{fac[f'{which}_{basis}_{nm}_ci'][0]:.3f}, "
                f"{fac[f'{which}_{basis}_{nm}_ci'][1]:.3f}]" for nm in rnames)
            f1, f2 = two(fl, "implied: " + line("impl"), "empirical" + (" (UNRELIABLE)" if fl else "") + ": " + line("emp"))
            print(f"  factor {lab}:")
            print(f"      {f1}")
            print(f"      {f2}")
        print(f"  routing: margin gamma_hat mean {gstat['mean']:.3f} (min {gstat['min']:.3f}, max {gstat['max']:.3f}; at "
              f"floor {gstat['at_floor']:.3f}, at cap {gstat['at_cap']:.3f}); disagreeing pilot draws per repetition "
              f"{gstat['n_dis_pilot']:.1f}; main draws inside the margin {sh['inmargin']:.4f}, routed {sh['routed']:.4f} "
              f"(routed from the rest {sh['routed_rest']:.4f}); routed draws with ENS_fast > l, which can never "
              f"disagree (the cost of the symmetric margin), {sh['routed_fexc']:.4f} of the routed draws")
        print(f"  fast-model misses: share of the reference's exceedances (true law) {sh['miss_of_exc_ref']:.4f} "
              f"({I['n_miss']} of {I['k_tail']}); of the main draws' exceedances {sh['miss_of_exc']:.4f} (weighted "
              f"{sh['miss_of_exc_w']:.4f}; pilot {sh['pilot_miss_of_exc']:.4f}); fast exceedances the accurate model does "
              f"not confirm {sh['false_of_fast']:.4f}; disagreements outside the margin {sh['dis_out_of_dis']:.4f} of all "
              f"disagreements (weighted, as a share of p: {sh['dis_out_w_of_exc_w']:.4f})")
        print(f"  misclassified main draws outside the margin, T1, T2, T3, rest, summed over the repetitions: observed "
              f"{sh['obs_dis_out_grp']}, expected from the reference {[round(v, 2) for v in sh['exp_dis_out_grp']]}; of "
              f"them routed: observed {sh['obs_dis_out_routed_grp']}, expected "
              f"{[round(v, 2) for v in sh['exp_dis_out_routed_grp']]}")
        print(f"  ENS_fast > ENS_acc in {sh['mono_viol']} pilot and main draws (largest difference {sh['mono_maxdiff']:.3g} MWh)")
        print(f"  variance added by routing: term A (per draw, T1, T2, T3, rest) from the reference {I['A']:.4e} "
              f"({', '.join(f'{v:.3e}' for v in I['A_grp'])}), from the main draws {A_main:.4e} "
              f"({', '.join(f'{v:.3e}' for v in A_main_grp)}); variance of est_c - est_b over the repetitions / (A/N) = "
              f"{extravar_ref:.3f} with the reference's A, {extravar_main:.3f} with the main draws' A (the variance over the "
              f"repetitions, like the main draws' A, holds the rare routed rest draws only when one occurs, so a ratio "
              f"far below 1 with the reference's A is expected); mean difference z = {extravar_z:+.2f}; "
              f"within-repetition CoV (b) {summary[str(int(l))]['cov_within']['b']:.4f}, (c) "
              f"{summary[str(int(l))]['cov_within']['c']:.4f}")

    # ---------------------------------------------------------------- bias tests: Holm over all tests of each kind
    keys = [(str(int(l)), d) for l in thr for d in "abc"]
    for pk in ("pz", "pz_impl"):
        adj = holm([summary[k]["designs"][d][pk] for k, d in keys])
        for (k, d), v in zip(keys, adj):
            summary[k]["designs"][d][pk + "_holm"] = float(v)
    print("=" * 100)
    for pk, lab in (("pz_impl", "implied"), ("pz", "empirical")):
        rej = [f"{d} at {k} MWh (p = {summary[k]['designs'][d][pk]:.4f}, Holm {summary[k]['designs'][d][pk + '_holm']:.4f})"
               for k, d in keys if summary[k]["designs"][d][pk + "_holm"] < 0.05]
        print(f"bias tests with the {lab} variance, Holm-adjusted over {len(keys)} tests: smallest adjusted p "
              f"{min(summary[k]['designs'][d][pk + '_holm'] for k, d in keys):.4f}; rejected at 5%: "
              f"{', '.join(rej) if rej else 'none'}")
    for w in warnings:
        print(w)

    # ---------------------------------------------------------------- tables and summary (build folder only)
    rsfx = {"measured": "meas", "0.01": "rho1e-2", "0.001": "rho1e-3"}
    cols = ["ell", "pref", "mean", "reldiff", "z", "pz", "pzholm", "zimpl", "pzimpl", "pzimplholm", "empreliable", "exprare",
            "cov", "covlo", "covhi", "covimpl", "covimpllo", "covimplhi", "covimplmain",
            "accscreen", "accpilot", "accmain", "fastscreen", "fastpilot", "fastmain", "fastrep",
            "runsacc", "runsacclo", "runsacchi", "runsaccimpl", "runsaccimpllo", "runsaccimplhi", "runsfast", "runsfastimpl",
            "direct", "gainacc", "gainaccimpl", "gainaccimpllo", "gainaccimplhi"] + \
           [f"work{rsfx[nm]}" for nm in rnames] + [f"gain{rsfx[nm]}" for nm in rnames] + \
           [f"workimpl{rsfx[nm]}" for nm in rnames] + [f"gainimpl{rsfx[nm]}" for nm in rnames]
    for d in "abc":
        rows = []
        for l in thr:
            Z = summary[str(int(l))]
            S = Z["designs"][d]
            rows.append((int(l), Z["p_ref"], S["mean"], S["rel"], S["z"], S["pz"], S["pz_holm"], S["z_impl"], S["pz_impl"],
                         S["pz_impl_holm"], int(S["emp_reliable"]), S["exp_rare"], S["cov"], *S["cov_ci"],
                         S["cov_implied"], *S["cov_implied_ci"], S["cov_implied_main"],
                         S["acc_screen"], S["acc_pilot"], S["acc_main"], S["fast_screen"], S["fast_pilot"], S["fast_main"],
                         S["fast_rep"], S["runs10_acc"], *S["runs10_acc_ci"], S["runs10_implied"], *S["runs10_implied_ci"],
                         S["runs10_fast"], S["runs10_fast_implied"], Z["direct10"], S["gain_direct_acc"],
                         S["gain_direct_acc_implied"], *S["gain_direct_acc_implied_ci"],
                         *[S["work"][nm] for nm in rnames], *[S["gain_direct_work"][nm] for nm in rnames],
                         *[S["work_implied"][nm] for nm in rnames], *[S["gain_direct_work_implied"][nm] for nm in rnames]))
        write_table(os.path.join(build, f"mf_grid_{d}.dat"), cols, rows)
    fcols, frows = ["ell"], []
    for which in ("screen", "route"):
        for basis, bs in (("emp", ""), ("impl", "impl")):
            for kind in ["acc"] + rnames:
                nmc = f"{which}{bs}{'acc' if kind == 'acc' else rsfx[kind]}"
                fcols += [nmc, nmc + "lo", nmc + "hi"]
    fcols += ["routedshare", "marginshare", "routedfexcshare", "missshare", "missshareref", "disoutshare", "gammamean",
              "gammaatcap", "extravarratioref", "extravarratiomain", "Aref", "Amain", "Arefrest", "Amainrest", "exproutedoutrest",
              "obsroutedoutrest", "exprestb", "obsrestb", "monoviol", "pfam"]
    for l in thr:
        Z = summary[str(int(l))]
        fac, sh, gstat = Z["factors"], Z["shares"], Z["gamma"]
        row = [int(l)]
        for which in ("screen", "route"):
            for basis in ("emp", "impl"):
                for kind in ["acc"] + rnames:
                    row += [fac[f"{which}_{basis}_{kind}"], *fac[f"{which}_{basis}_{kind}_ci"]]
        row += [sh["routed"], sh["inmargin"], sh["routed_fexc"], sh["miss_of_exc"], sh["miss_of_exc_ref"],
                sh["dis_out_of_dis"], gstat["mean"], gstat["at_cap"], Z["extravar_ratio_ref"], Z["extravar_ratio_main"], Z["A_ref"],
                Z["A_main"], Z["A_ref_grp"][nt], Z["A_main_grp"][nt], Z["exp_routed_out_rest_c"],
                sh["obs_dis_out_routed_grp"][nt], Z["exp_rest_hits_b"], Z["obs_rest_hits_b"], sh["mono_viol"], Z["p_fam"]]
        frows.append(row)
    write_table(os.path.join(build, "mf_grid_factors.dat"), fcols, frows)
    with open(os.path.join(build, "summary.json"), "w") as f:
        json.dump(dict(presets=dict(K_FAST=K_FAST, R_MIN=R_MIN, GAMMA_FLOOR=GAMMA_FLOOR, GAMMA_CAP=GAMMA_CAP,
                                    GAMMA_ALPHA=GAMMA_ALPHA, R=reps, thresholds=thr, N_MAIN=n_main, M_PILOT=m_pilot,
                                    C_DEF=C_DEF, seeds=dict(draws=SEED_MF, routing=SEED_ROUTE, bootstrap=SEED_BOOT,
                                                            timing=SEED_TIME, verify=SEED_STORED_B, poisson=SEED_POIS),
                                    N_BOOT=n_boot, N_BOOT_REF=n_boot_ref, RARE_MIN=RARE_MIN, quick=quick),
                       timing=dict(rho_screen=rho_screen, rho_main=rho_main, rho_screen_pairs=rs_pairs,
                                   rho_main_pairs=rm_pairs, screen_fast_s=t_scr_f, screen_acc_s=t_scr_a,
                                   screen_pairs=scr["pairs"], screen_load_start=scr["load_start"],
                                   **{k: v for k, v in tim.items()}, in_pool_ratio=t_fast / t_acc,
                                   core_s_per_rep=(t_acc + t_fast) / len(mf["reps"]), warnings=warnings, load_max=LOAD_MAX),
                       reftail=dict(n=int(len(sel)), lmin=l_tail, wall_s=rt["wall_s"], t_acc=rt["t_acc"], t_fast=rt["t_fast"],
                                    max_abs_diff=float(np.max(np.abs(ea_re - ea_t))), class_mismatch=cls_mis,
                                    mono_viol=mono_ref, mono_viol_stored=mono_ref_st, false_pos=fpos),
                       checks=dict(verify_stored_B=ver_ok, allrouted_equals_b=allrouted, accurate_screen_equal=same,
                                   screen_mono_viol=sv, wmean=float(wm.mean())),
                       wall_mf_s=mf["wall_s"], procs=mf["procs"], summary=summary), f, indent=1, default=float)
    print("=" * 100)
    print(f"written to {os.path.relpath(build, HERE)}/: mf_grid_a.dat, mf_grid_b.dat, mf_grid_c.dat, mf_grid_factors.dat, "
          f"summary.json, random_accurate_runs_one_hour.log")
    print(f"TOTAL wall time {time.time() - T0:.0f} s")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
