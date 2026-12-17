"""Simulated allowance of each generation from ONE calibration across cascade generations on a copula
benchmark, and a test of two conjectures on that benchmark. Not a power-grid result.

Conjectures. (1) If the errors of every two generations have a correlation of at least 0.5 (the smaller of
the two values of r simulated here), the gain of alpha_4 over the union bound, defined below, is at least
1.25 at alpha = 0.10. (2) At alpha = 0.01, this gain exceeds 1.1 times that of a Gaussian copula with the
same rank correlation only when the errors are tail dependent.

Setup. Normalized errors e_k = e_k/sigma_k of generations k = 1..K are drawn from
  (a) a Gaussian copula with equicorrelation r (common factor: Z_k = sqrt(r) W + sqrt(1-r) eps_k), and
  (b) a Student-t copula with nu = 3 degrees of freedom and the SAME correlation parameter r, hence the
      same Kendall tau = (2/pi) arcsin(r) (both are elliptical copulas); it is upper-tail dependent,
      lambda_U = 2 t_{nu+1}(-sqrt((nu+1)(1-r)/(1+r))), whereas the Gaussian copula has lambda_U = 0.
The t sample re-uses the Gaussian sample's normal vector (X = Z / sqrt(V/nu)), so the two copulas are
compared with common random numbers within a seed. Margins: standard normal (e = Phi^{-1}(F(X))), so
case (a) is exactly the common-factor model of the analytical check in surrogate_bias_and_cost.py, panel (b).
The allowance depends only on the copula: with identical continuous margins, a monotone change of
margin commutes with the maximum and with the order statistic, so every exceedance indicator is
unchanged. The script verifies this with unit-exponential margins on the first seed.

Construction. S_j = max_{k <= K_j} e_jk on n = 1e5 calibration cascades,
q_hat = S_(ceil((n+1)(1-alpha))) (no ties with continuous margins); on an independent test set of
1e6 cascades, alpha_k = Pr(e_k > q_hat | K >= k) and the joint miss Pr(exists k <= K: e_k > q_hat).
Gain over the union bound = alpha_k / (alpha / K) at fixed depth K = 4, and alpha_k / (alpha / E[K])
in the random-depth variant K_j = min(1 + G_j, 6), G_j ~ Geometric(1/3) on {0, 1, ...} (E[1 + G] = 3
before truncation; E[K] = sum_{k=1}^{6} (2/3)^{k-1} = 2.737 after), K_j independent of the errors.
Everything is repeated over 20 seeds (independent calibration and test sets); the standard errors are
the standard deviation over seeds divided by sqrt(20).

Tail dependence. The script computes, from the rank-transformed test errors, the empirical
upper-tail dependence coefficient lambda_hat(u) = Pr(U_i > u, U_j > u)/(1-u) at u = 0.99, averaged
over the 6 pairs at K = 4, and the Ledford-Tawn coefficient eta of pairwise minima (mean excess of
min(-log(1-U_i), -log(1-U_j)) above its 99%, 99.5%, and 99.9% quantiles on the 1e6 test cascades, and
above its 99% quantile on the first 1e5 of them, a smaller sample; eta = 1 under asymptotic
dependence, (1+r)/2 for the Gaussian copula). Exact finite-u values of lambda(u) are computed for both
copulas as a check of the sampler.

Outputs: joint_calibration.pdf (one panel in the style of surrogate_bias_and_cost.py),
joint_calibration.png (preview), and all numbers printed to stdout (docs/RESULTS.md lists the main ones).
"""
import time
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from scipy import integrate, optimize, stats

T_START = time.time()

# ---------------- style copied from surrogate_bias_and_cost.py ----------------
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
W, H = 2.12, 1.62                      # canvas of every panel (inches)
RECT = [0.235, 0.215, 0.725, 0.745]    # identical axes box in every panel


def panel():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes(RECT)
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig, ax


# ---------------- experiment settings ----------------
SEED0 = 20261021
N_SEEDS = 20
N_CAL, N_TEST = 100_000, 1_000_000
K_FIX, K_MAX = 4, 6
NU = 3
RS = (0.5, 0.8)
COPULAS = ("gauss", "t")
ALPHAS_TABLE = (0.10, 0.05, 0.01, 0.001)
ALPHAS = np.unique(np.concatenate([np.logspace(-3, -1, 13), ALPHAS_TABLE]))
P_GEO = 1.0 / 3.0                      # K = min(1 + G, K_MAX), G ~ Geometric(P_GEO) on {0, 1, ...}
U_TAIL = 0.99
P_K_GE = (1 - P_GEO) ** np.arange(K_MAX)          # Pr(K >= k), k = 1..K_MAX (exact, truncated at K_MAX)
E_K = float(P_K_GE.sum())                          # E[K] of the truncated depth = 2.737


# ---------------- analytical references (same code as surrogate_bias_and_cost.py, general alpha) ----------------
def noexceed_factor(z, k, r):
    a, b = np.sqrt(r), np.sqrt(1 - r)
    return integrate.quad(lambda w: stats.norm.pdf(w) * stats.norm.cdf((z - a * w) / b) ** k, -9, 9, limit=200)[0]


def noexceed_markov(z, k, r):
    cov = r ** np.abs(np.subtract.outer(np.arange(k), np.arange(k)))
    return stats.multivariate_normal(mean=np.zeros(k), cov=cov).cdf(np.full(k, z))


def gain_analytic(k, r, alpha, f=noexceed_factor):
    z = optimize.brentq(lambda z: 1 - f(z, k, r) - alpha, -2, 9)
    return (1 - stats.norm.cdf(z)) / (alpha / k)


def lam_gauss_u(u, r):
    """Exact Pr(U2 > u | U1 > u) for the Gaussian copula with correlation r."""
    z = stats.norm.ppf(u)
    joint = stats.multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([z, z])
    return (1 - 2 * u + joint) / (1 - u)


def lam_t_u(u, r, nu):
    """Exact Pr(U2 > u | U1 > u) for the t copula (nu, r): mix the Gaussian tail over V ~ chi2(nu)."""
    x = stats.t.ppf(u, nu)
    mvn = stats.multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]])

    def tail(v):
        s = x * np.sqrt(v / nu)
        return stats.chi2.pdf(v, nu) * (1 - 2 * stats.norm.cdf(s) + mvn.cdf([s, s]))
    val = integrate.quad(tail, 0, 200, limit=400)[0]
    return val / (1 - u)


def lam_t_limit(r, nu):
    return 2 * stats.t.cdf(-np.sqrt((nu + 1) * (1 - r) / (1 + r)), nu + 1)


# ---------------- sampling ----------------
def sample_both(rng, n, K, r):
    """Gaussian common-factor errors Z (standard normal margins, equicorrelation r) and the t-copula
    errors with the same correlation parameter and normal margins, built from the same Z."""
    Wf = rng.standard_normal((n, 1))
    eps = rng.standard_normal((n, K))
    Z = np.sqrt(r) * Wf + np.sqrt(1 - r) * eps
    V = rng.chisquare(NU, size=(n, 1))
    X = Z / np.sqrt(V / NU)
    U_t = stats.t.cdf(X, NU)
    E_t = stats.norm.ppf(U_t)
    return Z, E_t, U_t


def sample_depth(rng, n):
    return np.minimum(1 + rng.geometric(P_GEO, size=n) - 1, K_MAX)   # numpy geometric is on {1, 2, ...}


# ---------------- calibration and test ----------------
def calibrate_test(e_cal, e_test, K_cal=None, K_test=None):
    """Returns, for each alpha in ALPHAS: alpha_k (array over k), the joint miss probability, and q_hat."""
    K = e_cal.shape[1]
    if K_cal is None:
        S = e_cal.max(axis=1)
    else:
        S = np.where(np.arange(K)[None, :] < K_cal[:, None], e_cal, -np.inf).max(axis=1)
    S = np.sort(S)
    n = len(S)
    if K_test is not None:
        mask_t = np.arange(K)[None, :] < K_test[:, None]
        n_ge = mask_t.sum(axis=0)
    res = {}
    for a in ALPHAS:
        m = int(np.ceil((n + 1) * (1 - a)))
        q = S[m - 1]
        exc = e_test > q
        if K_test is None:
            alpha_k = exc.mean(axis=0)
            joint = exc.any(axis=1).mean()
        else:
            exc &= mask_t
            alpha_k = exc.sum(axis=0) / n_ge
            joint = exc.any(axis=1).mean()
        res[float(a)] = (alpha_k, float(joint), float(q), m)
    return res


ETA_QS = (0.99, 0.995, 0.999)          # thresholds (quantiles of the pairwise minima) for the eta estimate
N_SMALL = 100_000                      # a smaller sample size, for the eta estimate at that size


def eta_excess(T, q):
    thr = np.quantile(T, q)
    ex = T[T > thr] - thr
    return ex.mean(), len(ex)


def tail_stats(U_hat):
    """Rank-based pairwise statistics at K = 4, averaged over the 6 pairs: empirical lambda(u = U_TAIL), and the
    Ledford-Tawn eta as the mean excess of the pairwise minima on the standard-exponential scale above their
    q-quantile, for q in ETA_QS on all n rows and for q = ETA_QS[0] on the first N_SMALL rows."""
    n, K = U_hat.shape
    lam, eta = [], {q: [] for q in ETA_QS}
    eta_small, kex = [], {q: 0 for q in ETA_QS}
    Ex = -np.log1p(-U_hat)
    for i in range(K):
        for j in range(i + 1, K):
            lam.append(np.mean((U_hat[:, i] > U_TAIL) & (U_hat[:, j] > U_TAIL)) / (1 - U_TAIL))
            T = np.minimum(Ex[:, i], Ex[:, j])
            for q in ETA_QS:
                m, k = eta_excess(T, q)
                eta[q].append(m)
                kex[q] = k
            # the smaller sample size; the first N_SMALL rows are ranked again, so the margins are empirical at that size
            Us = (np.argsort(np.argsort(U_hat[:N_SMALL, [i, j]], axis=0), axis=0) + 1) / (N_SMALL + 1)
            Es = -np.log1p(-Us)
            m, k_small = eta_excess(np.minimum(Es[:, 0], Es[:, 1]), ETA_QS[0])
            eta_small.append(m)
    return (float(np.mean(lam)), {q: float(np.mean(v)) for q, v in eta.items()}, kex,
            float(np.mean(eta_small)), k_small)


def corr_stats(E, U):
    n, K = E.shape
    pear, tau, spear = [], [], []
    for i in range(K):
        for j in range(i + 1, K):
            pear.append(np.corrcoef(E[:, i], E[:, j])[0, 1])
            tau.append(stats.kendalltau(U[:, i], U[:, j]).correlation)
            spear.append(stats.spearmanr(U[:, i], U[:, j]).correlation)
    return float(np.mean(pear)), float(np.mean(tau)), float(np.mean(spear))


# ---------------- one seed (run in parallel over seeds; each seed has its own RNG stream) ----------------
cfgs = [(c, r) for r in RS for c in COPULAS]


def run_seed(s):
    t_seed = time.time()
    rng = np.random.default_rng([SEED0, s])
    res = {cfg: {} for cfg in cfgs}
    exp_check = None
    for r in RS:
        Zc, Tc, Uc_t = sample_both(rng, N_CAL, K_MAX, r)
        Zt, Tt, Ut_t = sample_both(rng, N_TEST, K_MAX, r)
        Kc, Kt = sample_depth(rng, N_CAL), sample_depth(rng, N_TEST)
        for c in COPULAS:
            ec, et = (Zc, Zt) if c == "gauss" else (Tc, Tt)
            o = res[(c, r)]
            o["fix"] = calibrate_test(ec[:, :K_FIX], et[:, :K_FIX])
            o["rnd"] = calibrate_test(ec, et, Kc, Kt)
            # rank-based tail statistics and correlations on the K = 4 test errors
            e4 = et[:, :K_FIX]
            U_hat = (np.argsort(np.argsort(e4, axis=0), axis=0) + 1) / (N_TEST + 1)
            o["lam"], o["eta"], o["kex"], o["eta_small"], o["k_small"] = tail_stats(U_hat)
            o["pear"], o["tau"], o["spear"] = corr_stats(e4, U_hat)
            if s == 0 and c == "gauss" and r == RS[0]:
                # margin-invariance check: unit-exponential margins on the same copula sample
                Uc, Ut = stats.norm.cdf(ec[:, :K_FIX]), stats.norm.cdf(et[:, :K_FIX])
                res_exp = calibrate_test(-np.log1p(-Uc), -np.log1p(-Ut))
                exp_check = max(np.max(np.abs(res_exp[a][0] - o["fix"][a][0])) for a in res_exp)
    print(f"seed {s:2d} done in {time.time() - t_seed:5.1f} s", flush=True)
    return s, res, exp_check


if __name__ == "__main__":
    import multiprocessing as mp_
    with mp_.get_context("fork").Pool(processes=min(N_SEEDS, max(1, mp_.cpu_count() - 2))) as pool:
        per_seed = pool.map(run_seed, range(N_SEEDS), chunksize=1)
    per_seed.sort(key=lambda t: t[0])
    exp_check = per_seed[0][2]
    out = {cfg: {"fix": [], "rnd": [], "lam": [], "eta": {q: [] for q in ETA_QS}, "kex": None, "eta_small": [],
                 "k_small": None, "pear": [], "tau": [], "spear": []} for cfg in cfgs}
    for _, res, _ in per_seed:
        for cfg in cfgs:
            o, src = out[cfg], res[cfg]
            for key in ("fix", "rnd", "lam", "eta_small", "pear", "tau", "spear"):
                o[key].append(src[key])
            for q in ETA_QS:
                o["eta"][q].append(src["eta"][q])
            o["kex"], o["k_small"] = src["kex"], src["k_small"]

    # ---------------- summaries ----------------
    def mean_se(x):
        x = np.asarray(x, float)
        return x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(len(x))


    def gains_fixed(cfg, a, k=None):
        """Gain alpha_k / (alpha / K) of each seed at fixed depth; k = None gives alpha_4 (the last generation)."""
        kk = K_FIX - 1 if k is None else k
        return np.array([res[a][0][kk] for res in out[cfg]["fix"]]) / (a / K_FIX)


    def gains_fixed_mean_k(cfg, a):
        return np.array([res[a][0].mean() for res in out[cfg]["fix"]]) / (a / K_FIX)


    def gains_rnd(cfg, a, k):
        return np.array([res[a][0][k] for res in out[cfg]["rnd"]]) / (a / E_K)


    def joint_fixed(cfg, a):
        return np.array([res[a][1] for res in out[cfg]["fix"]])


    def joint_rnd(cfg, a):
        return np.array([res[a][1] for res in out[cfg]["rnd"]])


    name = {("gauss", 0.5): "Gaussian r=0.5", ("gauss", 0.8): "Gaussian r=0.8",
            ("t", 0.5): "t(nu=3) r=0.5", ("t", 0.8): "t(nu=3) r=0.8"}

    print("\n=== Analytical common-factor Gaussian gains at K=4 (surrogate_bias_and_cost.py method) ===")
    ana = {}
    for r in RS:
        for a in ALPHAS_TABLE:
            ana[(r, a)] = gain_analytic(K_FIX, r, a)
        print(f"r={r}: " + "  ".join(f"alpha={a:g}: {ana[(r, a)]:.4f}" for a in ALPHAS_TABLE))
    print(f"Markov (lag-1) r=0.5, K=4, alpha=0.10: {gain_analytic(K_FIX, 0.5, 0.10, noexceed_markov):.4f}"
          f"  (lag-3 correlation {0.5**3:.3f}, outside the premise of conjecture 1)")
    print(f"Markov (lag-1) r=0.8, K=4, alpha=0.10: {gain_analytic(K_FIX, 0.8, 0.10, noexceed_markov):.4f}")
    sidak = {a: (1 - (1 - a + 1 / (N_CAL + 1)) ** (1 / K_FIX)) / (a / K_FIX) for a in ALPHAS_TABLE}
    print("Sidak lower bound on the gain, K=4: " + "  ".join(f"{a:g}: {sidak[a]:.4f}" for a in ALPHAS_TABLE))
    print(f"Expected joint miss 1 - ceil((n+1)(1-alpha))/(n+1): " + "  ".join(
        f"{a:g}: {1 - np.ceil((N_CAL + 1) * (1 - a)) / (N_CAL + 1):.6f}" for a in ALPHAS_TABLE))
    print(f"Exact E[K] of truncated depth: {E_K:.4f}; Pr(K>=k) = {np.round(P_K_GE, 4).tolist()}")

    print("\n=== Fixed depth K=4: gain of alpha_4 over the union bound alpha/4 (mean +- SE over seeds) ===")
    for cfg in cfgs:
        row = []
        for a in ALPHAS_TABLE:
            m, se = mean_se(gains_fixed(cfg, a))
            row.append(f"{a:g}: {m:.3f}+-{se:.3f}")
        print(f"{name[cfg]:15s} " + "  ".join(row))
    print("\n=== Fixed depth K=4: gain averaged over k=1..4 (mean +- SE) ===")
    for cfg in cfgs:
        row = []
        for a in ALPHAS_TABLE:
            m, se = mean_se(gains_fixed_mean_k(cfg, a))
            row.append(f"{a:g}: {m:.3f}+-{se:.3f}")
        print(f"{name[cfg]:15s} " + "  ".join(row))
    print("\n=== Fixed depth K=4: alpha_k for each k (mean over seeds), alpha=0.10 and 0.01 ===")
    for cfg in cfgs:
        for a in (0.10, 0.01):
            ak = np.mean([res[a][0] for res in out[cfg]["fix"]], axis=0)
            print(f"{name[cfg]:15s} alpha={a:g}: " + " ".join(f"{v:.5f}" for v in ak) + f"  (union {a / K_FIX:.5f})")

    print("\n=== Gaussian simulated vs analytical (alpha_4 gain; difference in SE units) ===")
    for r in RS:
        for a in ALPHAS_TABLE:
            m, se = mean_se(gains_fixed(("gauss", r), a))
            print(f"r={r} alpha={a:g}: sim {m:.4f}+-{se:.4f}  analytic {ana[(r, a)]:.4f}  z={(m - ana[(r, a)]) / se:+.2f}")

    print("\n=== Ratio of t-copula gain to Gaussian-copula gain at the same rank correlation (paired by seed) ===")
    ratio = {}
    for r in RS:
        row = []
        for a in ALPHAS_TABLE:
            rr = gains_fixed(("t", r), a) / gains_fixed(("gauss", r), a)
            m, se = mean_se(rr)
            ratio[(r, a)] = (m, se)
            row.append(f"{a:g}: {m:.3f}+-{se:.3f}")
        print(f"r={r}: " + "  ".join(row))
    print("Same ratio using the ANALYTICAL Gaussian gain at the rank correlation MEASURED on the t sample (the comparator of conjecture 2):")
    ratio_ref = {}
    for r in RS:
        row = []
        tau_m = np.mean(out[("t", r)]["tau"])
        rho_hat = np.sin(np.pi * tau_m / 2)
        for a in ALPHAS_TABLE:
            g_ref = gain_analytic(K_FIX, rho_hat, a)
            m, se = mean_se(gains_fixed(("t", r), a) / g_ref)
            ratio_ref[(r, a)] = (m, se, g_ref)
            row.append(f"{a:g}: {m:.3f}+-{se:.3f} (ref {g_ref:.3f})")
        print(f"r={r} (tau_hat={tau_m:.4f}, rho_hat={rho_hat:.4f}): " + "  ".join(row))
    print("Self-comparison for the GAUSSIAN data (simulated Gaussian gain / analytical Gaussian gain at the measured tau; should be about 1):")
    ratio_self = {}
    for r in RS:
        row = []
        tau_m = np.mean(out[("gauss", r)]["tau"])
        rho_hat = np.sin(np.pi * tau_m / 2)
        for a in ALPHAS_TABLE:
            g_ref = gain_analytic(K_FIX, rho_hat, a)
            m, se = mean_se(gains_fixed(("gauss", r), a) / g_ref)
            ratio_self[(r, a)] = (m, se)
            row.append(f"{a:g}: {m:.3f}+-{se:.3f}")
        print(f"r={r} (tau_hat={tau_m:.4f}, rho_hat={rho_hat:.4f}): " + "  ".join(row))

    print("\n=== Joint miss probability Pr(exists k: e_k > q_hat), fixed K=4: mean, sd over seeds, max, share > alpha ===")
    for cfg in cfgs:
        for a in ALPHAS_TABLE:
            j = joint_fixed(cfg, a)
            m_rank = int(np.ceil((N_CAL + 1) * (1 - a)))
            beta_sd = np.sqrt((N_CAL + 1 - m_rank) * m_rank / ((N_CAL + 1) ** 2 * (N_CAL + 2)))
            print(f"{name[cfg]:15s} alpha={a:g}: mean {j.mean():.6f}  sd {j.std(ddof=1):.6f} (Beta law {beta_sd:.6f})"
                  f"  max {j.max():.6f}  share>alpha {np.mean(j > a):.2f}")

    print("\n=== Random depth K=min(1+Geom, 6), E[K]=%.3f: conditional alpha_k gain over alpha/E[K] (mean +- SE) ===" % E_K)
    for cfg in cfgs:
        for a in ALPHAS_TABLE:
            row = []
            for k in range(K_MAX):
                m, se = mean_se(gains_rnd(cfg, a, k))
                row.append(f"k{k + 1}: {m:.3f}+-{se:.3f}")
            print(f"{name[cfg]:15s} alpha={a:g}: " + "  ".join(row))
    print("Random depth: joint miss (mean, max over seeds, share > alpha)")
    for cfg in cfgs:
        for a in ALPHAS_TABLE:
            j = joint_rnd(cfg, a)
            print(f"{name[cfg]:15s} alpha={a:g}: mean {j.mean():.6f}  max {j.max():.6f}  share>alpha {np.mean(j > a):.2f}")

    print("\n=== Correlations of the normalized errors (normal margins), K=4 test set, mean over 6 pairs and seeds ===")
    for cfg in cfgs:
        (mp, sp), (mt, st), (ms, ss) = mean_se(out[cfg]["pear"]), mean_se(out[cfg]["tau"]), mean_se(out[cfg]["spear"])
        print(f"{name[cfg]:15s} Pearson {mp:.4f}+-{sp:.4f}  Kendall tau {mt:.4f}+-{st:.4f} (theory {2 / np.pi * np.arcsin(cfg[1]):.4f})"
              f"  Spearman {ms:.4f}+-{ss:.4f}")

    print("\n=== Upper-tail dependence coefficient lambda (rank-based, K=4 test set, mean over 6 pairs; mean +- SE over seeds) ===")
    for cfg in cfgs:
        ml, sl = mean_se(out[cfg]["lam"])
        exact = lam_gauss_u(U_TAIL, cfg[1]) if cfg[0] == "gauss" else lam_t_u(U_TAIL, cfg[1], NU)
        limit = 0.0 if cfg[0] == "gauss" else lam_t_limit(cfg[1], NU)
        print(f"{name[cfg]:15s} lambda_hat(0.99) {ml:.4f}+-{sl:.4f}  exact lambda(0.99) {exact:.4f}  limit lambda_U {limit:.4f}")
    print("\n=== Ledford-Tawn eta of pairwise minima (mean excess above the q-quantile; mean +- SE over seeds; "
          "[asymptotic SE eta/sqrt(k); one-sided upper 95% limit]) ===")
    for cfg in cfgs:
        eta_th = (1 + cfg[1]) / 2 if cfg[0] == "gauss" else 1.0
        row = []
        for q in ETA_QS:
            me, s_e = mean_se(out[cfg]["eta"][q])
            k = out[cfg]["kex"][q]
            row.append(f"q={q}: {me:.4f}+-{s_e:.4f} [k={k}, SE {me / np.sqrt(k):.4f}, upper {me + 1.645 * me / np.sqrt(k):.4f}]")
        me, s_e = mean_se(out[cfg]["eta_small"])
        k = out[cfg]["k_small"]
        row.append(f"n=1e5, q={ETA_QS[0]}: {me:.4f}+-{s_e:.4f} [k={k}, SE {me / np.sqrt(k):.4f}, upper {me + 1.645 * me / np.sqrt(k):.4f}]")
        print(f"{name[cfg]:15s} (theory {eta_th:.2f})\n   " + "\n   ".join(row))

    print(f"\nMargin-invariance check (exponential vs normal margins, max |diff| in alpha_k, seed 0): {exp_check:.3e}")

    # ---------------- the two conjectures on this benchmark ----------------
    print("\n=== The two conjectures on this benchmark ===")
    for cfg in cfgs:
        m, se = mean_se(gains_fixed(cfg, 0.10))
        print(f"Conjecture 1 (alpha_4 gain >= 1.25 at alpha=0.10): {name[cfg]:15s} {m:.3f}+-{se:.3f} -> {'holds' if m >= 1.25 else 'fails'}")
    for r in RS:
        m, se = ratio[(r, 0.01)]
        m2, se2, _ = ratio_ref[(r, 0.01)]
        print(f"Conjecture 2 (t gain at alpha=0.01 > 1.1 x Gaussian gain at same tau): r={r}: ratio {m:.3f}+-{se:.3f}"
              f" (analytical comparator {m2:.3f}+-{se2:.3f}) -> {'holds' if m > 1.1 else 'fails'}")
        m3, se3 = ratio[(r, 0.001)]
        print(f"   same at alpha=0.001: ratio {m3:.3f}+-{se3:.3f}")
        ms, ses = ratio_self[(r, 0.01)]
        print(f"   Gaussian data vs its own Gaussian comparator at alpha=0.01: {ms:.3f}+-{ses:.3f}"
              f" -> {'no excess over 1.1, as conjecture 2 requires' if ms <= 1.1 else 'excess without tail dependence'}")

    # ---------------- figure ----------------
    fig, ax = panel()
    styles = {("gauss", 0.5): (S2, "-", "s", 3.0, r"Gauss $r$=0.5"),
              ("gauss", 0.8): (S3, "-", "^", 3.4, r"Gauss $r$=0.8"),
              ("t", 0.5): (S4, "--", "o", 3.0, r"$t_3$ $r$=0.5"),
              ("t", 0.8): (S1, "--", "D", 2.6, r"$t_3$ $r$=0.8")}
    ax.axhline(1.0, color=INK2, lw=0.7, ls="--", zorder=1)
    ax.text(0.105, 1.025, "union bound", color=MUTED, fontsize=6.3, ha="right", va="bottom")
    curves = {}
    for cfg in cfgs:
        col, ls, mk, ms, lab = styles[cfg]
        g = np.array([mean_se(gains_fixed(cfg, float(a)))[0] for a in ALPHAS])
        curves[cfg] = g
        ax.plot(ALPHAS, g, ls=ls, color=col, label=lab, zorder=3)
        gm = np.array([mean_se(gains_fixed(cfg, a)) for a in ALPHAS_TABLE])
        ax.errorbar(ALPHAS_TABLE, gm[:, 0], yerr=gm[:, 1], fmt=mk, ms=ms, color=col, mec="white", mew=0.5,
                    ecolor=col, elinewidth=0.6, capsize=1.2, zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(8e-4, 1.25e-1)
    ymax = max(c.max() for c in curves.values())
    ax.set_ylim(0.85, np.ceil((ymax + 0.4) * 2) / 2)
    ax.set_yticks([1.0, 1.5, 2.0, 2.5])
    ax.set_xticks([1e-3, 1e-2, 1e-1])
    ax.set_xlabel(r"Miss level $\alpha$", labelpad=1)
    ax.set_ylabel(r"Gain $\alpha_4\,/\,(\alpha/4)$", labelpad=1)
    ax.legend(frameon=False, loc="upper left", handlelength=1.6, borderaxespad=0.0, labelspacing=0.2, fontsize=6.6, ncol=2,
              columnspacing=0.8, handletextpad=0.4)
    fig.savefig("joint_calibration.pdf")
    fig.savefig("joint_calibration.png", dpi=400)
    plt.close(fig)
    print("\nFigure curves (mean gain of alpha_4 over seeds) on the alpha grid:")
    print("alpha: " + " ".join(f"{a:.4g}" for a in ALPHAS))
    for cfg in cfgs:
        print(f"{name[cfg]:15s} " + " ".join(f"{v:.3f}" for v in curves[cfg]))
    print(f"\nTotal runtime: {time.time() - T_START:.1f} s")
