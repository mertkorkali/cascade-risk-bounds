#!/usr/bin/env python3
"""Gains of the random routing to the AC model, computed from the failures of the direct runs (IEEE 118-bus system, AC model, days 3 and 4).

Run:   python3 -I ac_model_studies/risk_estimation/random_accurate_runs_gains.py [--procs 8]
It makes no new run. It needs the stored stages of verified_actions.py, random_accurate_runs.py, random_accurate_runs_day4.py, and the scores of the direct
failures that random_accurate_runs_level.py stores. It writes tables/ac_model_studies/day_ac_routing_gains.dat, the source of panel (d) of the
summary figure (README.md).

Why a further calculation. random_accurate_runs.py and random_accurate_runs_level.py compute the AC runs needed for a 10% coefficient of variation from the
failures that the routed runs met. A failure with a low routing probability r adds most to the variance, but the routed runs rarely meet one. Their
estimate of the variance is therefore often too low, and the interval from resampling them does not show this. The direct runs met their failures without
regard to the score, so the mean of 1/r over these failures has no such difficulty. A second calculation with separate code found this after the
results of the two scripts had been read, and this script follows its method. It changes no setting of the estimators.

Estimators, as in random_accurate_runs_level.py
  A  random routing of all inputs with r = min(1, max(0.002, 3 sqrt(p))), unbiased
  B  the same for the inputs above one level of the score, which 2% of the inputs exceed, and no AC run below it. B misses the failures below the level.

Steps
1. AC runs for a 10% coefficient of variation at each hour. Direct sampling needs 100 (1/q - 1), with q = k/n from the k failures of the n direct runs.
   A needs 100 (mean(1/r)/q - 1) m/n, with the mean over the k failures and m/n the share of the inputs that the routing sent to the AC model. B needs the same
   with the failures above the level, their own probability, and the AC runs above the level.
2. Ratios of the sums over the hours, without and with the 163,822 training runs, for each day and for both days with the training runs counted once. The
   95% intervals come from 4,000 resamples with Poisson counts of the direct failures, the same for all three estimators.
3. The same ratios against direct sampling that omits the inputs without an outage, which are half of the inputs and never fail. For B also the runs
   for an equal mean squared error, with the share of the failures below the level at each hour counted as a bias, and the ratios with levels that 3%,
   1%, and 0.5% of the inputs exceed.
4. Coverage of the intervals. The direct failures of a day are taken as the population, and 300 samples of direct and of routed runs are drawn from it. Each
   sample gives an interval from its routed failures and one from its direct failures (500 resamples each). The share of the intervals that contain the gain
   of the population is printed.

One AC run is one input evaluated under both collapse rules. An input with a collapse that does not exceed the threshold under the first rule needs a second
cascade for the other rule, which this count leaves out.
Seeds: 20261395 (intervals), 20261396 (coverage).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, argparse
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
import verified_actions as A
import stratified_sampling_day as gd
import random_accurate_runs as R
import random_accurate_runs_level as L

TRAIN, SHARE, N_BOOT, SEED, SEED_COVER, REPS, B_COVER = L.TRAIN, L.MAIN, 4000, 20261395, 20261396, 300, 500


def runs(w, inv, q, m):
    """AC runs for a 10% coefficient of variation. w: counts of the failures (resamples x failures), inv: 1/r of each failure, q: their probability
    in each resample, m: share of the inputs that go to the AC model."""
    mean = (w * inv).sum(1) / np.maximum(w.sum(1), 1e-9)
    return 100 * np.maximum(mean / q - 1, 0) * m + 1


def hour(p, n, e, m_all, m_up, w):
    """Direct sampling, A, and B for one hour from the scores p of its direct failures among n runs, with the counts w of the failures."""
    r = R.rates(p, R.C_RATE, R.R_MIN)
    up = p >= e
    q = np.maximum(w.sum(1), 0.5) / n
    q_up = np.maximum((w * up).sum(1), 0.5) / n
    return 100 * (1 / q - 1), runs(w, 1 / r, q, m_all), runs(w * up, 1 / r, q_up, m_up)


def counts(rng, k, size):
    return np.concatenate([np.ones((1, k)), rng.poisson(1.0, (size, k))])


def text(x, t="{:.1f}"):
    return f"{t.format(x[0])} [{t.format(np.percentile(x[1:], 2.5))}, {t.format(np.percentile(x[1:], 97.5))}]"


def coverage(H, rng):
    """Shares of the 95% intervals that contain the gain of the population, from the routed and from the direct failures."""
    D = sum(100 * (h["n"] / h["p"].size - 1) for h in H)
    one = {"A": 0.0, "B": 0.0}
    for h in H:
        _, a, b = hour(h["p"], h["n"], h["e"], h["m_all"], h["m_up"], np.ones((1, h["p"].size)))
        one["A"] += a[0]; one["B"] += b[0]
    true = {k: D / (v + TRAIN) for k, v in one.items()}
    hit = {(s, k): [] for s in ("routed", "direct") for k in "AB"}
    for _ in range(REPS):
        S = {(s, k): np.zeros(1 + B_COVER) for s in ("routed", "direct") for k in "DAB"}
        for h in H:
            p, n, r = h["p"], h["n"], R.rates(h["p"], R.C_RATE, R.R_MIN)
            i = np.repeat(np.arange(p.size), rng.poisson(1.0, p.size))                          # failures of new direct runs
            j = np.repeat(np.arange(p.size), rng.poisson(h["n_routed"] / n * r))                 # failures that new routed runs meet
            wi = counts(rng, i.size, B_COVER)
            d, a, b = hour(p[i], n, h["e"], h["m_all"], h["m_up"], wi)
            for k, x in zip("DAB", (d, a, b)):
                S["direct", k] += x
            S["routed", "D"] += d
            wj, Y, up = counts(rng, j.size, B_COVER), 1 / r[j], p[j] >= h["e"]
            for k, y, m in (("A", Y, h["m_all"]), ("B", Y * up, h["m_up"])):                     # as random_accurate_runs_level.runs_needed
                q = np.maximum((wj * y).sum(1) / h["n_routed"], 1e-12)
                S["routed", k] += 100 * np.maximum((wj * y * y).sum(1) / h["n_routed"] / q ** 2 - 1, 0) * m + 1
        for s in ("routed", "direct"):
            for k in "AB":
                x = S[s, "D"] / (S[s, k] + TRAIN)
                hit[s, k].append((x[0], np.percentile(x[1:], 2.5), np.percentile(x[1:], 97.5)))
    return true, {key: np.array(v) for key, v in hit.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()
    t0, say = time.time(), lambda t: print(t, flush=True)
    say("=" * 100)
    say("Gains of the random routing to the AC model from the failures of the direct runs, days 3 and 4" + time.strftime(", started %Y-%m-%d %H:%M"))
    rng, rows, total, days = np.random.default_rng(SEED), [], np.zeros((3, 1 + N_BOOT)), {}
    for d in (3, 4):
        before, sched, P, _, seed, n_direct = L.load_day(d)
        use, _ = R.thresholds(before)
        pd, _ = L.scores(d, before, sched, use, seed, n_direct, args.procs)
        X, H, below, mse, other = np.zeros((3, 1 + N_BOOT)), [], 0, 0.0, {s: [0.0, 0] for s in L.SHARES if s != SHARE}
        low = [0, 0, 0]
        for h, l in use.items():
            a, p = P[h], np.asarray(pd[h])
            e, _ = L.level(a, SHARE)
            z = dict(p=p, n=before[h]["n"], e=e, m_all=a["r"].size / a["n"], m_up=(a["p"] >= e).sum() / a["n"], n_routed=a["n"])
            x = np.array(hour(p, z["n"], e, z["m_all"], z["m_up"], counts(rng, p.size, N_BOOT)))
            X += x
            H.append(z)
            below += int((p < e).sum())
            chi = (p < e).mean()
            mse += x[2, 0] * 0.01 * (1 - chi) ** 2 / (0.01 - chi ** 2)
            for s in other:
                e_s, _ = L.level(a, s)
                other[s][0] += hour(p, z["n"], e_s, z["m_all"], (a["p"] >= e_s).sum() / a["n"], np.ones((1, p.size)))[2][0]
                other[s][1] += int((p < e_s).sum())
            at = a["r"] <= R.R_MIN * (1 + 1e-9)
            low = [low[0] + int(at.sum()), low[1] + a["r"].size, low[2] + int((a["ens"][:, at].max(0) > l).sum())]
            rows.append([d, h, l, p.size / z["n"], *x[:, 0]])
        total += X
        days[d] = H
        k = sum(z["p"].size for z in H)
        say("-" * 100)
        say(f"day {d}, {len(H)} hours, {k} direct failures, {below} of them below the level: direct {X[0, 0]:.4e}, A {text(X[1], '{:.3e}')}, B {text(X[2], '{:.3e}')} AC runs")
        show(X, say)
        say(f"    B at an equal mean squared error {mse:.3e} AC runs, direct over B with the training runs {X[0, 0] / (mse + TRAIN):.1f}; " + "; ".join(
            f"level exceeded by {100 * s:g}% of the inputs, {c} failures below it, direct over B with the training runs {X[0, 0] / (v + TRAIN):.1f}" for s, (v, c) in other.items()))
        say(f"    stored routed runs with the lowest routing probability: {low[0]} of {low[1]} ({100 * low[0] / low[1]:.0f}%), with {low[2]} failures")
        y = np.array([r[4:] for r in rows if r[0] == d])
        g = y[:, 0][:, None] / y[:, 1:]
        hh = [r[1] for r in rows if r[0] == d]
        say("    direct over A and over B at single hours, without the training runs: " + ", ".join(
            f"{k} {g[:, j].min():.1f} ({hh[int(g[:, j].argmin())]} h) to {g[:, j].max():.0f} ({hh[int(g[:, j].argmax())]} h), above 100 at {(g[:, j] > 100).sum()} hours" for j, k in enumerate("AB")))
    say("-" * 100)
    say("both days, training runs counted once")
    show(total, say)
    say("-" * 100)
    for d, H in days.items():
        true, hit = coverage(H, np.random.default_rng([SEED_COVER, d]))
        for k in "AB":
            for s in ("routed", "direct"):
                x, lo, hi = hit[s, k].T
                say(f"day {d}, {k}, gain of the population {true[k]:.1f} with the training runs: from the {s} failures of {REPS} samples, median {np.median(x):.1f}, 95% of the estimates "
                    f"{np.percentile(x, 2.5):.1f} to {np.percentile(x, 97.5):.1f}; the interval contains the gain in {100 * np.mean((lo <= true[k]) & (true[k] <= hi)):.0f}%, "
                    f"lies above it in {100 * np.mean(lo > true[k]):.0f}%, below it in {100 * np.mean(hi < true[k]):.0f}%")
    gd.write_table(folders.table("ac_model_studies", "day_ac_routing_gains.dat"), ["day", "h", "threshold", "risk", "runs_direct", "runs_A", "runs_B"], rows)
    say(f"elapsed {time.time() - t0:.0f} s")


def show(X, say):
    D, QA, QB = X
    say(f"    A over B {text(QA / QB, '{:.2f}')}")
    say(f"    direct over A {text(D / QA)}, with the training runs {text(D / (QA + TRAIN))}; direct over B {text(D / QB)}, with the training runs {text(D / (QB + TRAIN))}")
    out = D / 2                                                           # half of the inputs start without an outage and never fail
    say(f"    against direct sampling that omits the inputs without an outage, with the training runs: A {text(out / (QA + TRAIN))}, B {text(out / (QB + TRAIN))}")


if __name__ == "__main__":
    main()
