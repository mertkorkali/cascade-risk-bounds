"""Analytical and numerical illustrations in three panels, called (a) to (c) in this script. Panel (c),
surrogate_bias.pdf, shows the data of panel (c) of the summary figure. Panel (a), computing_cost.pdf, shows estimates of
the computing cost, and panel (b), analytical_allowance.pdf, shows analytical allowances, with which the simulated gains
of joint_calibration.py can be compared. The summary figure draws neither of these two.

Each panel is written as its own PDF in the current directory, with an identical canvas and axes box, so that the
three plots line up.

Panel (a): single-core wall-clock needed to estimate a tail probability p_F to a 10% coefficient
of variation at 11 s per evaluation. Direct MC: N = (1-p)/(p d^2). Subset simulation (Au & Beck):
p0 = 0.1, chain-correlation factor nu-bar (the constant GAMMA below) = 2 on levels >= 2. Multifidelity SuS: same
sample count, 5% of evaluations call the 11-s model and the rest a 0.01-s surrogate. These are rough estimates. The
11 s, the factor 2, the 5%, and the 0.01 s are assumptions, not measurements.

Panel (b): allowance alpha_k for each generation that keeps the overall miss probability at
alpha = 0.10 over K generations. Union bound: alpha/K. Gaussian dependence of the generation errors,
either a common factor (equicorrelation r) or Markov (lag-1 correlation r, i.e., r^|i-j|).

Panel (c): numerical illustration on the four-branch series-system benchmark (two standard normal
inputs). A deliberately inaccurate surrogate misclassifies part of the failure region. Estimators of
p_F from N samples, with their keys in the code and the printout: surrogate only (surr); fixed-margin
routing, which uses the accurate model only when the surrogate output is within gamma of the threshold
(hms); randomized routing with inverse-probability weighting, which also routes any other sample with
known probability pi_min (hms2); direct Monte Carlo (mc).
Relative errors over R independent repetitions. Not a power-grid result.
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import integrate, optimize, stats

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


# ---------------- panel (a) ----------------
C_HF, DELTA, P0, GAMMA, F_HF, C_LF = 11.0, 0.10, 0.1, 2.0, 0.05, 0.01
p = np.unique(np.concatenate([np.logspace(-2, -7, 201), [1e-4]]))[::-1]
n_mc = (1 - p) / (p * DELTA**2)
m = np.log(p) / np.log(P0)
n_l = (1 - P0) / P0 * (1 + (m - 1) * (1 + GAMMA)) / DELTA**2
n_sus = n_l * (1 + (m - 1) * (1 - P0))
t_mc, t_sus, t_mf = n_mc * C_HF, n_sus * C_HF, n_sus * (C_LF + F_HF * C_HF)
HOUR, DAY, YEAR = 3600, 86400, 3.156e7
fig, ax = panel()
for t, lab in ((HOUR, "1 h"), (DAY, "1 day"), (YEAR, "1 yr")):
    ax.axhline(t, color=AXIS, lw=0.5, zorder=1)
    ax.text(1.4e-7, t * 1.3, lab, color=MUTED, fontsize=6.5, ha="right", va="bottom")
ax.loglog(p, t_mc, color=S1, label="Direct MC")
ax.loglog(p, t_sus, color=S2, label="SuS")
ax.loglog(p, t_mf, color=S3, label="MF-SuS")
i4 = int(np.argmin(abs(np.log10(p) + 4)))
for t, c, txt in ((t_mc, S1, f"{t_mc[i4]/DAY:.0f} d"), (t_sus, S2, f"{t_sus[i4]/DAY:.1f} d"), (t_mf, S3, f"{t_mf[i4]/HOUR:.1f} h")):
    ax.plot(1e-4, t[i4], "o", ms=3.6, color=c, mec="white", mew=0.8, zorder=5)
    ax.annotate(txt, (1e-4, t[i4]), xytext=(3, -1.5), textcoords="offset points", fontsize=6.5, color=INK2, va="top")
ax.set_xlim(1e-2, 1e-7)
ax.set_ylim(1e2, 3e10)
ax.set_xticks([1e-2, 1e-4, 1e-6])
ax.set_yticks([1e2, 1e4, 1e6, 1e8, 1e10])
ax.set_xlabel(r"Tail probability $p_F$", labelpad=1)
ax.set_ylabel("Single-core time (s)", labelpad=1)
ax.legend(frameon=False, loc="upper left", handlelength=1.3, borderaxespad=0.1, labelspacing=0.25)
fig.savefig("computing_cost.pdf")   # cost estimates, not drawn by the summary figure
plt.close(fig)
print(f"(a) p=1e-4: MC {t_mc[i4]/DAY:.1f} d | SuS {t_sus[i4]/DAY:.2f} d | MF {t_mf[i4]/HOUR:.2f} h")

# ---------------- panel (b) ----------------
ALPHA, K = 0.10, np.arange(1, 9)


def noexceed_factor(z, k, r):
    if r == 0:
        return stats.norm.cdf(z) ** k
    a, b = np.sqrt(r), np.sqrt(1 - r)
    return integrate.quad(lambda w: stats.norm.pdf(w) * stats.norm.cdf((z - a * w) / b) ** k, -9, 9, limit=200)[0]


def noexceed_markov(z, k, r):
    if k == 1:
        return stats.norm.cdf(z)
    cov = r ** np.abs(np.subtract.outer(np.arange(k), np.arange(k)))
    return stats.multivariate_normal(mean=np.zeros(k), cov=cov).cdf(np.full(k, z))


def allowance(k, r, f):
    z = optimize.brentq(lambda z: 1 - f(z, k, r) - ALPHA, -2, 8)
    return 1 - stats.norm.cdf(z)


bonf = ALPHA / K
cf5 = np.array([allowance(k, 0.5, noexceed_factor) for k in K])
cf8 = np.array([allowance(k, 0.8, noexceed_factor) for k in K])
mk8 = np.array([allowance(k, 0.8, noexceed_markov) for k in K])
fig, ax = panel()
ax.plot(K, bonf, "-o", color=S1, ms=3, mec="white", mew=0.6, label="Union bound")
ax.plot(K, mk8, "--D", color=S4, ms=2.8, mec="white", mew=0.5, label=r"Markov ($r$=0.8)")
ax.plot(K, cf5, "-s", color=S2, ms=3, mec="white", mew=0.6, label=r"Factor ($r$=0.5)")
ax.plot(K, cf8, "-^", color=S3, ms=3.4, mec="white", mew=0.6, label=r"Factor ($r$=0.8)")
ax.set_xlim(0.6, 8.4)
ax.set_ylim(0, 0.105)
ax.set_xticks([1, 2, 4, 6, 8])
ax.set_xlabel(r"Cascade depth $K$", labelpad=1)
ax.set_ylabel(r"Allowance $\alpha_k$", labelpad=1)
ax.legend(frameon=False, loc="upper right", handlelength=1.4, borderaxespad=0.0, labelspacing=0.2, fontsize=6.6)
fig.savefig("analytical_allowance.pdf")   # for a comparison with the simulated gains of joint_calibration.py, not drawn by the summary figure
plt.close(fig)
print("(b) K=4 ratios to union bound: CF0.5 %.2f CF0.8 %.2f Markov0.8 %.2f" % (cf5[3] / bonf[3], cf8[3] / bonf[3], mk8[3] / bonf[3]))

# ---------------- panel (c) ----------------
rng = np.random.default_rng(20261018)


def g_hi(x1, x2):
    s = np.sqrt(2.0)
    return np.minimum.reduce([3 + 0.1 * (x1 - x2) ** 2 - (x1 + x2) / s, 3 + 0.1 * (x1 - x2) ** 2 + (x1 + x2) / s,
                              (x1 - x2) + 6 / s, (x2 - x1) + 6 / s])


def g_lo(x1, x2):  # deliberately inaccurate surrogate (smooth bias field)
    return g_hi(x1, x2) + 0.8 * np.sin(1.1 * x1 + 0.4) * np.cos(0.8 * x2) + 0.4


xr = rng.standard_normal((2, 10_000_000))
P_TRUE = float(np.mean(g_hi(*xr) <= 0))
del xr
N, R, GM, PIMIN = 20_000, 400, 0.30, 0.10
rel = {k: [] for k in ("surr", "hms", "hms2", "mc")}
cost = {k: [] for k in ("hms", "hms2")}
for _ in range(R):
    x = rng.standard_normal((2, N))
    gl, gh = g_lo(*x), g_hi(*x)
    ylo, yhi = (gl <= 0).astype(float), (gh <= 0).astype(float)
    near = np.abs(gl) <= GM
    rel["surr"].append(ylo.mean() / P_TRUE - 1)
    rel["hms"].append(np.where(near, yhi, ylo).mean() / P_TRUE - 1)
    pi = np.where(near, 1.0, PIMIN)
    b = rng.random(N) < pi
    rel["hms2"].append((ylo + b / pi * (yhi - ylo)).mean() / P_TRUE - 1)
    rel["mc"].append(yhi.mean() / P_TRUE - 1)
    cost["hms"].append(near.mean())
    cost["hms2"].append(b.mean())
fig, ax = panel()
order = [("surr", "Surrogate\nonly"), ("hms", "Preset\nmargin"), ("hms2", "Random\nrouting"), ("mc", "Direct\nMC")]
data = [100 * np.array(rel[k]) for k, _ in order]
bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=0.9),
                whiskerprops=dict(color=INK2, lw=0.6), capprops=dict(color=INK2, lw=0.6))
for patch, c in zip(bp["boxes"], [MUTED, S2, S3, S1]):
    patch.set_facecolor(c); patch.set_alpha(0.55); patch.set_edgecolor(INK2); patch.set_linewidth(0.6)
for i, d in enumerate(data, 1):
    ax.plot(i, d.mean(), "D", ms=3, color=INK, zorder=5)
ax.axhline(0, color=INK2, lw=0.7, ls="--", zorder=1)
ax.set_xticks(range(1, 5))
ax.set_xticklabels([lab for _, lab in order], fontsize=6.8)
ax.tick_params(axis="x", length=0, pad=1.5)
ax.set_ylabel("Relative error (%)", labelpad=1)
ax.set_ylim(-75, 75)
hf = {"surr": 0.0, "hms": np.mean(cost["hms"]), "hms2": np.mean(cost["hms2"]), "mc": 1.0}
for i, (k, _) in enumerate(order, 1):
    ax.text(i, 70, (f"{100*hf[k]:.1f}%" if 0 < hf[k] < 0.01 else f"{100*hf[k]:.0f}%"), ha="center", va="top", fontsize=6.5, color=INK2)
fig.savefig("surrogate_bias.pdf")
plt.close(fig)
for k, _ in order:
    d = np.array(rel[k])
    print(f"(c) {k:5s} mean bias {100*d.mean():+6.1f}%  sd {100*d.std():5.1f}%  accurate-model share {100*hf[k]:5.1f}%")
print(f"(c) p_true {P_TRUE:.3e}")
