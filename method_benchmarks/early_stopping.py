"""False acceptances of a monitored upper bound under optional stopping (numerical illustration).

Benchmark with a known answer: linear limit state in a standard Gaussian space, failure when
u_1 > beta_r, with p_F = Phi(-beta_r) = 1e-4 (beta_r is the reliability index, not a CVaR level). Each
repetition Z_i is an unbiased defensive-mixture importance-sampling estimate (n samples from
q = c0*phi + (1-c0)*phi(. - beta e_1)), so the weights are bounded by 1/c0 and Var(Z_i) = v p_F^2 with v
computed exactly by quadrature.

The rule under study accepts an action once the upper bound on its risk falls below a target. Here each
of R sequences is monitored at every t = 2..TMAX, and a "false acceptance" occurs if the upper bound ever falls
below the true p_F (so a target just below p_F would be passed). Three upper bounds, all two-sided 95%
constructions (one-sided nominal level 2.5%):
  (i)  anytime-valid: Catoni-style confidence sequence (Wang and Ramdas, 2023) obtained by inverting, at
       each candidate value p, the Catoni test with variance v p^2 (the sequence assumes that Var(Z_i) is
       at most v p_F^2); bets tuned to a design horizon TSTAR, valid simultaneously for all t;
  (ii) fixed-sample bound with the same variance information: Zbar_t / (1 - 1.96 sqrt(v/t));
  (iii) fixed-sample bound with the sample standard deviation and Student-t quantiles: Zbar_t + t_{0.975,t-1} s_t / sqrt(t).
The plot shows, against t, the fraction of sequences that have falsely passed by repetition t. Panel (e) of the
summary figure draws curve (iii) with the curves of variance_safeguard.py.
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import integrate, stats

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
S1, S2, S4 = "#2a78d6", "#eb6834", "#8a5cc7"
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.6, "lines.linewidth": 1.4, "pdf.fonttype": 42,
})
rng = np.random.default_rng(20261018)
P = 1e-4
BETA = stats.norm.isf(P)
C0, N, DELTA, TMAX, R, TSTAR = 0.1, 50, 0.05, 400, 2000, 100


def weight(u):
    return stats.norm.pdf(u) / (C0 * stats.norm.pdf(u) + (1 - C0) * stats.norm.pdf(u - BETA))


m2 = integrate.quad(lambda u: weight(u) ** 2 * (C0 * stats.norm.pdf(u) + (1 - C0) * stats.norm.pdf(u - BETA)), BETA, BETA + 12)[0]
V = (m2 - P**2) / N / P**2          # relative variance of one repetition
print(f"beta={BETA:.4f}  v = {V:.4f}")


def draw(shape):
    comp = rng.random(shape) < C0
    u = np.where(comp, rng.standard_normal(shape), BETA + rng.standard_normal(shape))
    return np.where(u > BETA, weight(u), 0.0).mean(axis=-1)


def psi(x):
    return np.sign(x) * np.log1p(np.abs(x) + 0.5 * x * x)


t = np.arange(1, TMAX + 1)
CB = np.sqrt(2 * np.log(2 / DELTA) / TSTAR)      # lambda(p) * sigma(p) = CB for every candidate p
RHS = t * CB**2 / 2 + np.log(2 / DELTA)
PGRID = P * np.logspace(np.log10(0.02), np.log10(50.0), 1600)


def cs_upper(z):
    """Upper end of the Catoni confidence sequence at t = 1..TMAX (candidate p tested with variance v p^2)."""
    S = np.cumsum(psi(CB * (z[:, None] / PGRID[None, :] - 1.0) / np.sqrt(V)), axis=0)   # T x M, decreasing in p
    keep = (-S < RHS[:, None]) & (S < RHS[:, None])
    idx = np.where(keep.any(1), len(PGRID) - 1 - np.argmax(keep[:, ::-1], 1), len(PGRID) - 1)
    return PGRID[idx]


Z = draw((R, TMAX, N))
fp = {k: np.zeros(TMAX, bool) for k in ("cs", "kv", "sd")}
first = {k: [] for k in fp}
hw_ratio = []
for r in range(R):
    z = Z[r]
    zbar = np.cumsum(z) / t
    s = np.sqrt(np.maximum(np.cumsum(z * z) / t - zbar**2, 0) * t / np.maximum(t - 1, 1))
    ub = {"cs": cs_upper(z)}
    a = 1.96 * np.sqrt(V / t)
    ub["kv"] = np.where(a < 1, zbar / np.maximum(1 - a, 1e-12), np.inf)
    ub["sd"] = np.where(t >= 2, zbar + stats.t.ppf(0.975, np.maximum(t - 1, 1)) * s / np.sqrt(t), np.inf)
    for k in fp:
        below = (ub[k] < P) & (t >= 2)
        first[k].append(np.argmax(below) if below.any() else TMAX)
    hw_ratio.append((ub["cs"][99] - zbar[99]) / (ub["kv"][99] - zbar[99]))
curve = {k: np.array([(np.array(first[k]) <= i).mean() for i in range(TMAX)]) for k in fp}
for k in fp:
    print(f"{k}: false-acceptance rate by n=10 {100*curve[k][9]:.1f}%, n=100 {100*curve[k][99]:.1f}%, n=400 {100*curve[k][-1]:.1f}%")
print(f"median ratio of upper half-widths (sequence / known-v fixed-sample) at t=100: {np.median(hw_ratio):.2f}")

fig = plt.figure(figsize=(2.75, 1.62))
ax = fig.add_axes([0.17, 0.215, 0.79, 0.745])
ax.grid(True, which="major", color=GRID, lw=0.5)
ax.set_axisbelow(True)
for sname in ("top", "right"):
    ax.spines[sname].set_visible(False)
ax.axhline(2.5, color=INK2, lw=0.7, ls="--")
ax.text(TMAX, 2.5 + 1.2, "nominal 2.5%", ha="right", va="bottom", fontsize=6.5, color=INK2)
for k, c, lab in (("sd", S4, "Nonsequential, estimated variance"), ("kv", S2, "Nonsequential, same $v$"), ("cs", S1, "Anytime-valid sequence")):
    ax.plot(t[1:], 100 * curve[k][1:], color=c, label=f"{lab} ({100*curve[k][-1]:.1f}%)")
ax.set_xscale("log")
ax.set_xlim(2, TMAX)
ax.set_ylim(0, 62)
ax.set_yticks([0, 20, 40, 60])
ax.set_xlabel(r"Repetitions $n$", labelpad=1)
ax.set_ylabel("False acceptances (%)", labelpad=1)
h, l = ax.get_legend_handles_labels()
ax.legend(h[::-1], l[::-1], frameon=False, loc="upper left", handlelength=1.3, borderaxespad=0.1, labelspacing=0.25)
fig.savefig("false_acceptances.pdf")
