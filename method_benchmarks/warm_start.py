"""Warm-started rare-event sweep over 24 hours, tested on a benchmark with known answers.

Question. Over a 24-hour sweep, is a warm-started importance-sampling estimator (described
below) at least 2 times less costly than running fixed-level subset simulation (SuS)
independently for each hour, while staying unbiased, when the failure region moves smoothly
inside one fixed standard Gaussian space?

Space: standard Gaussian in d = 10 dimensions. Two hour-dependent failure regions with a
reference p_F(h) known to high accuracy:
  (A) linear limit state g_h(u) = beta_h - a_h'u, unit direction a_h rotating in the (e1, e2)
      plane by OMEGA0*speed radians per hour; p_F(h) = Phi(-beta_h) exactly.
  (B) four-branch series system (as in surrogate_bias_and_cost.py) acting on x = B_h u, where the two
      orthonormal rows of B_h rotate out of the (e1, e2) plane toward (e3, e4) at the same
      angular rate; p_F(h) is a one-dimensional quadrature (exact to ~1e-10) and is cross-checked
      against 1e7 direct Monte Carlo samples.
In both cases log10 p_F(h) = -3.5 + 0.5 cos(2 pi (h - 19)/24): 1e-4 at 7:00, 1e-3 at 19:00.

Baseline: for each hour, a low-cost adaptive pilot (N_PILOT_SUS per level, p0 = 0.1) fixes the
levels and the pCN step size; then fixed-level SuS with N samples per level (sized from the
Au-Beck formula with an assumed chain-correlation factor of 2 for a 10% CoV). With levels fixed
in advance and seeds drawn from the survivors, the product estimator is unbiased (Del Moral
2004; Cerou et al. 2012; Brehier et al. 2016). pCN moves; all chain states kept.

Warm start. Hour 0 runs SuS. For hour h+1, a Gaussian mixture (K chosen by BIC
among 1..4, weighted EM) is fitted to the weighted failure samples of hour h on the first DF = 5
coordinates ("latent-factor block"; the standard normal is kept on the other 5), the defensive
mixture q = c0 phi + (1 - c0) GM with c0 = 0.1 is sampled, and p_F(h+1) is estimated by
importance sampling with weights phi/q <= 1/c0. A discarded pilot batch of N_PILOT_WARM samples
gives the ESS of its failure samples; the main batch size is set from that ESS to reach a 10%
CoV, and the hour falls back to SuS if the ESS is below ESS_MIN (that is, if the predicted batch
would exceed N_FALLBACK samples).

Cost: limit-state evaluations per hour. Since N is set from a pilot, the measured CoV over
REPS repetitions differs from 10%; the cost "to reach 10% CoV" is work-normalized as
C10 = C_fixed + C_var (CoV/0.1)^2 (pilot evaluations fixed, the rest scaling with 1/variance).

Not a power-grid result: a benchmark with analytical limit states only. The summary figure
does not draw it.
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"           # one core

import numpy as np
from scipy import integrate, optimize, special, stats
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

T_START = time.time()
SEED = 20261021
rng = np.random.default_rng(SEED)

# ---------------- settings ----------------
D, DF = 10, 5                 # dimension; block on which the mixture is fitted
HOURS = np.arange(24)
P0 = 0.1                      # SuS conditional probability
DELTA = 0.10                  # target CoV
REPS = 30
C0 = 0.10                     # defensive weight of phi in q
N_PILOT_WARM = 200            # discarded pilot batch of the warm start
N_FALLBACK = 5000             # fall back to SuS if the predicted main batch exceeds this
ESS_MIN = N_PILOT_WARM / (1.0 + DELTA**2 * N_FALLBACK)   # = 3.92 failure samples
N_MIN_WARM = 200              # smallest main batch
N_PILOT_SUS = 500             # pilot samples per level (fixes levels and step sizes)
GAMMA_ASSUMED = 2.0           # Au-Beck chain-correlation factor used to size N
RHO_PILOT = 0.5               # pCN step in the pilot
ACC_TARGET = 0.40             # acceptance targeted when setting the main-run pCN step
OMEGA0 = np.deg2rad(5.0)      # base rotation per hour (speed 1x)
SPEEDS = (1, 2, 4, 8)
K_MAX = 4                     # mixture components considered by BIC
INFL_STD = 1.5                # fitted component std inflated by this factor (covariance x 2.25)
N_FIT_MAX = 2000              # at most this many failure samples enter the fit
P_LOG10 = -3.5 + 0.5 * np.cos(2 * np.pi * (HOURS - 19) / 24)
P_TARGET = 10.0**P_LOG10

# ---------------- limit states ----------------


class Counter:
    """Wraps a limit-state function and counts evaluations (rows)."""

    def __init__(self, fun):
        self.fun, self.n = fun, 0

    def __call__(self, u):
        self.n += u.shape[0]
        return self.fun(u)


def beta_linear(p):
    return stats.norm.isf(p)


def p_fourbranch(beta):
    """Exact p_F of the four-branch system with apex/linear distance beta (1-D quadrature)."""
    val = integrate.quad(lambda y: stats.norm.pdf(y) * 2 * stats.norm.sf(beta + 0.2 * y * y),
                         -beta, beta, epsabs=0, epsrel=1e-10, limit=200)[0]
    return 2 * stats.norm.sf(beta) + val


def beta_fourbranch(p):
    return optimize.brentq(lambda b: p_fourbranch(b) - p, 1.0, 8.0, xtol=1e-12)


def make_g(case, speed, h, beta):
    th = OMEGA0 * speed * h
    if case == "linear":
        a = np.zeros(D)
        a[0], a[1] = np.cos(th), np.sin(th)
        return Counter(lambda u: beta - u @ a)
    B = np.zeros((2, D))
    B[0, 0], B[0, 2] = np.cos(th), np.sin(th)
    B[1, 1], B[1, 3] = np.cos(th), np.sin(th)
    s2 = np.sqrt(2.0)

    def g(u):
        x = u @ B.T
        x1, x2 = x[:, 0], x[:, 1]
        q = 0.1 * (x1 - x2) ** 2
        return np.minimum.reduce([beta + q - (x1 + x2) / s2, beta + q + (x1 + x2) / s2,
                                  (x1 - x2) + s2 * beta, (x2 - x1) + s2 * beta])
    return Counter(g)

# ---------------- subset simulation (fixed levels, pCN moves) ----------------


def mcmc_level(g, seeds, gseeds, b, n, rho, rng):
    """n samples of phi(.| g <= b) from the seeds by pCN chains; seeds are kept as states.

    Chain lengths differ by at most one (the remainder is assigned to random seeds), so the
    level kernel is a convex combination of target-invariant kernels. Returns samples, their
    g values, the number of evaluations (n - number of seeds), and the acceptance rate.
    """
    ns = len(seeds)
    t0, r = divmod(n, ns)
    extra = np.zeros(ns, bool)
    extra[rng.choice(ns, r, replace=False)] = True
    out_u, out_g = [seeds], [gseeds]
    u, gv = seeds, gseeds
    ro = np.sqrt(1.0 - rho * rho)
    n_acc, n_prop = 0, 0
    for t in range(1, t0 + (1 if r else 0)):
        prop = ro * u + rho * rng.standard_normal(u.shape)
        gp = g(prop)
        acc = gp <= b
        u = np.where(acc[:, None], prop, u)
        gv = np.where(acc, gp, gv)
        if t < t0:
            out_u.append(u); out_g.append(gv); n_acc += acc.sum(); n_prop += ns
        else:
            out_u.append(u[extra]); out_g.append(gv[extra]); n_acc += acc[extra].sum(); n_prop += r
    return np.concatenate(out_u), np.concatenate(out_g), n - ns, n_acc / max(n_prop, 1)


def sus_pilot(g, n, rng):
    """Adaptive pilot: p0-quantile levels until the failure threshold 0 is reached.

    Returns the intermediate levels (> 0) and a pCN step for each, set from the pilot
    acceptance so that the main run is near ACC_TARGET. Levels and steps are then fixed.
    """
    u = rng.standard_normal((n, D))
    gv = g(u)
    levels, rhos = [], []
    for _ in range(60):
        b = np.quantile(gv, P0)
        if b <= 0:
            break
        idx = np.flatnonzero(gv <= b)
        u, gv, _, acc = mcmc_level(g, u[idx], gv[idx], b, n, RHO_PILOT, rng)
        levels.append(b)
        rhos.append(float(np.clip(RHO_PILOT * np.sqrt(max(acc, 0.02) / ACC_TARGET), 0.1, 0.95)))
    return levels, rhos


def sus_fixed(g, levels, rhos, n, rng):
    """Fixed-level SuS product estimator; returns p_hat, failure samples, mean acceptance."""
    u = rng.standard_normal((n, D))
    gv = g(u)
    p, accs = 1.0, []
    for b, rho in zip(levels, rhos):
        idx = np.flatnonzero(gv <= b)
        p *= len(idx) / n
        if len(idx) == 0:
            return 0.0, np.zeros((0, D)), np.nan
        u, gv, _, acc = mcmc_level(g, u[idx], gv[idx], b, n, rho, rng)
        accs.append(acc)
    fail = gv <= 0
    p *= fail.mean()
    return p, u[fail], (np.mean(accs) if accs else np.nan)


def sus_hour(g, rng):
    """Baseline for one hour: pilot (fixes levels), then fixed-level SuS sized for a 10% CoV."""
    n0 = g.n
    levels, rhos = sus_pilot(g, N_PILOT_SUS, rng)
    c_pilot = g.n - n0
    m = len(levels) + 1
    n_main = int(np.ceil((1 - P0) / P0 * m * (1 + GAMMA_ASSUMED) / DELTA**2))
    p, fail, acc = sus_fixed(g, levels, rhos, n_main, rng)
    return dict(p=p, fail_u=fail, fail_w=np.ones(len(fail)), c_fixed=c_pilot,
                c_var=g.n - n0 - c_pilot, m=m, acc=acc)

# ---------------- Gaussian mixture on the DF block, defensive mixture, warm start ----------------

LOG2PI = np.log(2 * np.pi)


def gm_logpdf(x, means, chols):
    """log N(x; m_k, S_k) for each component, (n, K); chols are Cholesky factors of S_k."""
    out = np.empty((x.shape[0], means.shape[0]))
    for k in range(means.shape[0]):
        z = np.linalg.solve(chols[k], (x - means[k]).T)
        out[:, k] = -0.5 * (z * z).sum(0) - np.log(np.diag(chols[k])).sum() - 0.5 * x.shape[1] * LOG2PI
    return out


def fit_gm(x, w, K, rng, iters=60, tol=1e-5, reg=1e-2):
    """Weighted EM for a K-component full-covariance mixture; returns params and weighted loglik."""
    n, d = x.shape
    w = w / w.sum()
    # k-means++ style seeding on the weighted points
    centers = [x[rng.choice(n, p=w)]]
    for _ in range(1, K):
        d2 = np.min([((x - c) ** 2).sum(1) for c in centers], axis=0)
        pr = w * d2
        pr = pr / pr.sum() if pr.sum() > 0 else w
        centers.append(x[rng.choice(n, p=pr)])
    means = np.array(centers)
    covs = np.array([np.cov(x.T, aweights=w) + reg * np.eye(d)] * K)
    pis = np.full(K, 1.0 / K)
    prev = -np.inf
    for _ in range(iters):
        chols = np.linalg.cholesky(covs)
        lp = gm_logpdf(x, means, chols) + np.log(pis)
        lse = special.logsumexp(lp, axis=1)
        resp = np.exp(lp - lse[:, None]) * w[:, None]
        nk = resp.sum(0) + 1e-12
        pis = nk / nk.sum()
        means = resp.T @ x / nk[:, None]
        for k in range(K):
            diff = x - means[k]
            covs[k] = (resp[:, k, None] * diff).T @ diff / nk[k] + reg * np.eye(d)
        ll = float((w * lse).sum())
        if ll - prev < tol * abs(ll):
            break
        prev = ll
    return dict(pis=pis, means=means, chols=INFL_STD * np.linalg.cholesky(covs)), ll


def fit_mixture(fail_u, fail_w, rng):
    """Fit the sampling mixture for the next hour on the failure samples of this hour (first DF coords).

    K is chosen by BIC among 1..K_MAX, with the ESS of the weights as the sample size.
    """
    if len(fail_u) > N_FIT_MAX:
        idx = rng.choice(len(fail_u), N_FIT_MAX, replace=False)
        fail_u, fail_w = fail_u[idx], fail_w[idx]
    x, w = fail_u[:, :DF], fail_w / fail_w.sum()
    n_eff = 1.0 / (w * w).sum()
    k_max = int(max(1, min(K_MAX, n_eff // (3 * (DF + 1)))))
    best = None
    for K in range(1, k_max + 1):
        params, ll = fit_gm(x, w, K, rng)
        n_par = K * (DF + DF * (DF + 1) // 2) + (K - 1)
        bic = -2 * n_eff * ll + n_par * np.log(n_eff)
        if best is None or bic < best[0]:
            best = (bic, K, params)
    return best[2], best[1]


def sample_q(mix, n, rng):
    """Draw n samples from q = c0 phi + (1 - c0) GM(first DF coords) phi(rest); return weights phi/q."""
    u = rng.standard_normal((n, D))
    gm = rng.random(n) >= C0
    ng = int(gm.sum())
    k = rng.choice(len(mix["pis"]), size=ng, p=mix["pis"])
    z = rng.standard_normal((ng, DF))
    u[gm, :DF] = mix["means"][k] + np.einsum("nij,nj->ni", mix["chols"][k], z)
    x = u[:, :DF]
    log_gm = special.logsumexp(gm_logpdf(x, mix["means"], mix["chols"]) + np.log(mix["pis"]), axis=1)
    log_phi = -0.5 * (x * x).sum(1) - 0.5 * DF * LOG2PI
    w = 1.0 / (C0 + (1 - C0) * np.exp(log_gm - log_phi))
    return u, w


def warm_hour(g, mix, rng):
    """Warm-started IS estimate for one hour; None if the pilot ESS triggers the fallback."""
    u, w = sample_q(mix, N_PILOT_WARM, rng)
    f = g(u) <= 0
    wf = w[f]
    ess = wf.sum() ** 2 / (wf * wf).sum() if f.any() else 0.0
    if ess < ESS_MIN:
        return None
    n_main = int(min(N_FALLBACK, max(N_MIN_WARM, np.ceil((N_PILOT_WARM / ess - 1) / DELTA**2))))
    u2, w2 = sample_q(mix, n_main, rng)
    f2 = g(u2) <= 0
    p = float((w2 * f2).sum() / n_main)
    return dict(p=p, fail_u=np.vstack([u[f], u2[f2]]), fail_w=np.concatenate([wf, w2[f2]]),
                c_fixed=N_PILOT_WARM, c_var=n_main, ess=ess, n_main=n_main,
                ess_main=float((w2[f2].sum() ** 2 / (w2[f2] ** 2).sum()) if f2.any() else 0.0),
                max_w=float(w2[f2].max()) if f2.any() else 0.0, n_heavy=int((w2[f2] > 0.5 / C0).sum()))

# ---------------- sweeps ----------------


def run_config(case, speed, betas, p_ref, rng):
    Z = lambda dt=float: np.zeros((REPS, 24), dt)
    R = dict(p_s=Z(), cf_s=Z(), cv_s=Z(), acc_s=Z(), m_s=Z(int), p_w=Z(), cf_w=Z(), cv_w=Z(),
             fb=Z(bool), ess=np.full((REPS, 24), np.nan), ess_main=np.full((REPS, 24), np.nan),
             K=Z(int), nmain=np.full((REPS, 24), np.nan), nfail=Z(int),
             maxw=np.full((REPS, 24), np.nan), nheavy=Z(int))
    for rep in range(REPS):
        prev = None
        for h in HOURS:
            g = make_g(case, speed, h, betas[h])
            r = sus_hour(g, rng)
            R["p_s"][rep, h], R["cf_s"][rep, h], R["cv_s"][rep, h] = r["p"], r["c_fixed"], r["c_var"]
            R["acc_s"][rep, h], R["m_s"][rep, h] = r["acc"], r["m"]
            g = make_g(case, speed, h, betas[h])
            if h == 0:
                r = sus_hour(g, rng)
            else:
                mix, K = fit_mixture(prev["fail_u"], prev["fail_w"], rng)
                R["K"][rep, h] = K
                r = warm_hour(g, mix, rng)
                if r is None:
                    r = sus_hour(g, rng)
                    r["c_fixed"] += N_PILOT_WARM
                    R["fb"][rep, h] = True
                else:
                    R["ess"][rep, h], R["ess_main"][rep, h] = r["ess"], r["ess_main"]
                    R["nmain"][rep, h] = r["n_main"]
                    R["maxw"][rep, h], R["nheavy"][rep, h] = r["max_w"], r["n_heavy"]
            R["p_w"][rep, h], R["cf_w"][rep, h], R["cv_w"][rep, h] = r["p"], r["c_fixed"], r["c_var"]
            R["nfail"][rep, h] = len(r["fail_u"])
            prev = r
    return R


def summarize(R, p_ref):
    S = {}
    for tag in ("s", "w"):
        p, cf, cv = R["p_" + tag], R["cf_" + tag], R["cv_" + tag]
        cov = p.std(0, ddof=1) / p_ref
        S["cov_" + tag] = cov
        S["C_" + tag] = (cf + cv).mean(0)
        S["C10_" + tag] = cf.mean(0) + cv.mean(0) * (cov / DELTA) ** 2
        S["err_" + tag] = p / p_ref - 1
    S["ratio_sweep"] = S["C10_s"].sum() / S["C10_w"].sum()
    S["ratio_sweep_h1"] = S["C10_s"][1:].sum() / S["C10_w"][1:].sum()
    S["ratio_raw"] = S["C_s"].sum() / S["C_w"].sum()
    S["ratio_wnv"] = (S["C_s"] * S["cov_s"] ** 2).sum() / (S["C_w"] * S["cov_w"] ** 2).sum()
    S["ratio_h"] = S["C10_s"] / S["C10_w"]
    S["fb_count"] = int(R["fb"].sum())
    S["fb_hours"] = np.flatnonzero(R["fb"].any(0))
    e = S["err_w"][:, 1:][~R["fb"][:, 1:]]          # warm-started estimates only
    S["bias_w"] = (e.mean(), e.std(ddof=1) / np.sqrt(e.size), e.size)
    e = S["err_w"][:, 1:].ravel()                   # whole warm-start sweep (incl. fallback hours)
    S["bias_w_all"] = (e.mean(), e.std(ddof=1) / np.sqrt(e.size), e.size)
    e = S["err_s"].ravel()
    S["bias_s"] = (e.mean(), e.std(ddof=1) / np.sqrt(e.size), e.size)
    ok = ~R["fb"][:, 1:]                             # warm-started hours
    err, ess, heavy = S["err_w"][:, 1:], R["ess"][:, 1:], R["nheavy"][:, 1:] > 0
    cat = ok & (err > 1.0)                           # relative error above +100%
    S["frac_heavy"] = heavy[ok].mean()
    S["n_cat"] = int(cat.sum())
    S["ess_cat"] = float(np.median(ess[cat])) if cat.any() else np.nan
    S["ess_ok"] = float(np.median(ess[ok]))
    S["heavy_in_cat"] = float(heavy[cat].mean()) if cat.any() else np.nan
    return S


def fmt_bias(b):
    return f"{100 * b[0]:+.2f}% +- {100 * b[1]:.2f}% (n = {b[2]})"


# ---------------- reference probabilities ----------------
beta_lin = beta_linear(P_TARGET)
beta_fb = np.array([beta_fourbranch(p) for p in P_TARGET])
p_fb = np.array([p_fourbranch(b) for b in beta_fb])
assert np.allclose(p_fb, P_TARGET, rtol=1e-9)
print(f"target log10 p_F(h): min {P_LOG10.min():.2f} (h={P_LOG10.argmin()}), max {P_LOG10.max():.2f} (h={P_LOG10.argmax()})")
print(f"linear beta_h: {beta_lin.min():.3f} .. {beta_lin.max():.3f}; four-branch beta_h: {beta_fb.min():.3f} .. {beta_fb.max():.3f}")
for s in SPEEDS:
    step = 2 * np.sin(OMEGA0 * s / 2)
    print(f"speed {s}x: rotation {np.rad2deg(OMEGA0 * s):.0f} deg/h, design-point displacement "
          f"{step * beta_lin.min():.2f}..{step * beta_lin.max():.2f} sigma per hour (linear case)")
# direct MC cross-check of the four-branch quadrature (1e7 samples in the active plane)
NMC = 10_000_000
y1, y2 = rng.standard_normal(NMC), rng.standard_normal(NMC)
worst = 0.0
for h in HOURS:
    b = beta_fb[h]
    fail = (np.abs(y2) >= b) | (np.abs(y1) >= b + 0.2 * y2 * y2)
    pm = fail.mean()
    se = np.sqrt(pm * (1 - pm) / NMC)
    worst = max(worst, abs(pm - p_fb[h]) / se)
    if h in (7, 19):
        print(f"  four-branch h={h:2d}: quadrature {p_fb[h]:.4e}, direct MC (1e7) {pm:.4e} +- {se:.1e} ({100*se/pm:.1f}%)")
print(f"  four-branch MC vs quadrature over 24 hours: max |diff|/s.e. = {worst:.2f}")
del y1, y2, fail

# ---------------- run all configurations ----------------
CASES = {"linear": (beta_lin, P_TARGET), "fourbranch": (beta_fb, P_TARGET)}
INFL_MAIN = INFL_STD
# main grid (inflated fit) plus an ablation without inflation at speed 1x
CONFIGS = [(c, s, INFL_MAIN) for c in CASES for s in SPEEDS] + [(c, 1, 1.0) for c in CASES]
results = {}
for case, s, infl in CONFIGS:
        betas, p_ref = CASES[case]
        INFL_STD = infl
        t0 = time.time()
        R = run_config(case, s, betas, p_ref, rng)
        S = summarize(R, p_ref)
        results[(case, s, infl)] = (R, S)
        print(f"\n=== {case}, speed {s}x, std inflation {infl:.1f}  ({time.time() - t0:.0f} s) ===")
        print(f"sweep cost (evals, mean over {REPS} reps): SuS {S['C_s'].sum():.3e}, warm {S['C_w'].sum():.3e}; "
              f"raw ratio {S['ratio_raw']:.2f}")
        print(f"mean CoV over hours 1..23: SuS {100 * S['cov_s'][1:].mean():.1f}%, warm {100 * S['cov_w'][1:].mean():.1f}%")
        print(f"work-normalized sweep ratio (10% CoV): {S['ratio_sweep']:.2f} (hours 0..23), "
              f"{S['ratio_sweep_h1']:.2f} (hours 1..23); variance x cost ratio {S['ratio_wnv']:.2f}")
        rh = S["ratio_h"][1:]
        print(f"ratio for each hour (h=1..23): min {rh.min():.2f}, median {np.median(rh):.2f}, max {rh.max():.2f}")
        print(f"fallbacks: {S['fb_count']} of {REPS * 23} warm hours; hours with any fallback: {list(S['fb_hours'])}")
        print(f"rel. error, warm-started estimates: {fmt_bias(S['bias_w'])}; whole warm sweep h>=1: {fmt_bias(S['bias_w_all'])}; "
              f"SuS: {fmt_bias(S['bias_s'])}")
        print(f"pilot ESS of failure samples: median {np.nanmedian(R['ess']):.1f}, min {np.nanmin(R['ess']):.1f}; "
              f"main batch: median {np.nanmedian(R['nmain']):.0f}, max {np.nanmax(R['nmain']):.0f}; "
              f"K chosen: {np.bincount(R['K'][:, 1:].ravel(), minlength=K_MAX + 1)[1:]}; "
              f"SuS levels m: {np.bincount(R['m_s'].ravel())[1:]}; pCN acceptance {np.nanmean(R['acc_s']):.2f}")
        print(f"heavy weights (w > {0.5 / C0:.0f}, half the bound) among main-batch failures in {100 * S['frac_heavy']:.1f}% "
              f"of warm-started hours; estimates with relative error > +100%: {S['n_cat']} "
              f"(median pilot ESS there {S['ess_cat']:.1f} vs {S['ess_ok']:.1f} overall; "
              f"share with a heavy weight {100 * S['heavy_in_cat']:.0f}%)")
        if True:
            print("  h  p_ref     m  C_SuS   CoV_S  C_warm  CoV_W  C10_S   C10_W   ratio  fb  ESS  nmain")
            for h in HOURS:
                print(f"  {h:2d} {p_ref[h]:.2e} {R['m_s'][:, h].mean():.1f} {S['C_s'][h]:7.0f} {100*S['cov_s'][h]:5.1f}% "
                      f"{S['C_w'][h]:7.0f} {100*S['cov_w'][h]:5.1f}% {S['C10_s'][h]:7.0f} {S['C10_w'][h]:7.0f} "
                      f"{S['ratio_h'][h]:6.1f} {R['fb'][:, h].sum():3d} {np.nanmean(R['ess'][:, h]) if h else np.nan:5.1f} "
                      f"{np.nanmean(R['nmain'][:, h]) if h else np.nan:6.0f}")

print(f"\n--- degradation with faster motion (work-normalized sweep ratio, fallbacks; std inflation {INFL_MAIN:.1f}) ---")
for case in CASES:
    print("  " + case + ": " + "; ".join(f"{s}x: {results[(case, s, INFL_MAIN)][1]['ratio_sweep']:.2f} "
                                      f"({results[(case, s, INFL_MAIN)][1]['fb_count']} fb)" for s in SPEEDS))
e_w = np.concatenate([results[(c, s, INFL_MAIN)][1]["err_w"][:, 1:][~results[(c, s, INFL_MAIN)][0]["fb"][:, 1:]]
                      for c in CASES for s in (1, 2)])
e_s = np.concatenate([results[(c, s, INFL_MAIN)][1]["err_s"].ravel() for c in CASES for s in (1, 2)])
print("--- pooled relative error, speeds 1x and 2x, both cases (working regime) ---")
print(f"  warm-started estimates: {fmt_bias((e_w.mean(), e_w.std(ddof=1) / np.sqrt(e_w.size), e_w.size))}; "
      f"SuS: {fmt_bias((e_s.mean(), e_s.std(ddof=1) / np.sqrt(e_s.size), e_s.size))}")
e_s = np.concatenate([results[k][1]["err_s"].ravel() for k in results])
print(f"  SuS, all {len(results)} configurations pooled: {fmt_bias((e_s.mean(), e_s.std(ddof=1) / np.sqrt(e_s.size), e_s.size))}")
print("--- ablation at speed 1x: std inflation 1.0 vs main ---")
for case in CASES:
    print("  " + case + ": " + "; ".join(f"infl {i:.1f}: ratio {results[(case, 1, i)][1]['ratio_sweep']:.2f}, "
                                      f"bias {fmt_bias(results[(case, 1, i)][1]['bias_w'])}, max hourly CoV "
                                      f"{100 * results[(case, 1, i)][1]['cov_w'][1:].max():.0f}%" for i in (1.0, INFL_MAIN)))

# ---------------- figure ----------------
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cc7"
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.6, "lines.linewidth": 1.4,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "pdf.fonttype": 42,
})
W, H = 2.12, 1.62
RECT = [0.235, 0.215, 0.725, 0.745]


def panel():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes(RECT)
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig, ax


FIG_CASE, FIG_SPEED = "fourbranch", 1
R, S = results[(FIG_CASE, FIG_SPEED, INFL_MAIN)]
fig, ax = panel()
ax.semilogy(HOURS, S["C10_s"], "-o", color=S2, ms=2.6, mec="white", mew=0.5, label="Independent SuS")
ax.semilogy(HOURS, S["C10_w"], "-s", color=S1, ms=2.6, mec="white", mew=0.5, label="Warm start")
fb_frac = R["fb"].mean(0)
if S["fb_hours"].size:
    hh = S["fb_hours"]
    ax.plot(hh, S["C10_w"][hh], "x", color=INK, ms=4, mew=0.8, zorder=6, label="Returned to SuS")
ax.text(23.3, 1.3e2, f"sweep {S['ratio_sweep']:.1f}x fewer evaluations", ha="right", va="bottom", fontsize=6.8, color=INK2)
ax.set_xlim(-0.5, 23.5)
ax.set_xticks([0, 6, 12, 18, 23])
ax.set_ylim(1e2, 1e6)
ax.set_yticks([1e2, 1e3, 1e4, 1e5, 1e6])
ax.set_xlabel("Hour of day", labelpad=1)
ax.set_ylabel("Evaluations for 10% CoV", labelpad=1)
ax.legend(frameon=False, loc="upper right", handlelength=1.3, borderaxespad=0.0, labelspacing=0.2)
fig.savefig("warm_start.pdf")
plt.close(fig)
print(f"\nfigure: {FIG_CASE} case at speed {FIG_SPEED}x, std inflation {INFL_MAIN:.1f} -> warm_start.pdf")
print(f"total runtime {time.time() - T_START:.0f} s")
