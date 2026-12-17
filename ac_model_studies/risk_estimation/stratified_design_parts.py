#!/usr/bin/env python3
"""Where the runs of the stratified design go in the AC model (IEEE 118-bus system, day 3, schedule without action).

Run:   python3 -I ac_model_studies/risk_estimation/stratified_design_parts.py [--procs 12]
It needs the stored stages schedules, base, and screens of verified_actions.py (build/day_ac/) and prints every number. It writes no table.

Written on December 12, 2026, AFTER the results of verified_actions.py were read, to explain one of them: the design of
stratified_sampling_day.py, which needs 44 times fewer runs than direct sampling in the DC model, needs only about 5 times fewer in the AC
model. It changes no setting and tests no new design.

For each hour, the threshold, the groups of initiating families (tiers, watch, rest), and the pilots are those of verified_actions.py, with
the same seeds. The number of runs for a 10% coefficient of variation is 100 times the relative second moment of one weighted run. This
moment is a sum over the failures of the direct runs, so it splits into the parts of the three groups:
  tiers  families with a loss of at least 0.2 of the threshold in the screens at the high point of net load;
  watch  families with a smaller loss or with a loading of at least 0.9 of a trip threshold there;
  rest   all other families, which show no sign of a loss. They are drawn at 0.1 of their direct rate, so each of their failures has
         ten times the weight that it has in direct sampling.
The last column gives the number of runs for the best split of the runs among the same groups, if the share of failures in each group
were known in advance. It shows how much of the loss comes from the preset split and how much from the groups themselves.
A table after the two models repeats the count with a loading cut-off of 0.85 and 0.95 instead of the preset 0.9 (both chosen after the
fact), to show how strongly the result depends on it.
A second part looks at the failures themselves: in how many of them a collapse rule acted, and whether the DC screens, at either point of
net load, showed a loss above the threshold for their family.
The last part takes N_RUNS runs of direct sampling and of the design (DC screens) at each hour: the share of runs with a trip after the
initiating outages, the share in which a collapse rule acted, so that the run was repeated with the second rule, and the processor time of
both kinds of runs. With the number of runs that each method needs at each hour, these times give the processor time of both methods and the
part of it that runs with a collapse rule take, with both rules and with the uniform rule alone. Seed 20261257.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, pickle, argparse
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
import verified_actions as A
import stratified_sampling_day as gd


N_RUNS, SEED = 2000, 20261257


def start(schedules):
    A.W = A.Worker(A.DAY, schedules)


def stage(name):
    with open(os.path.join(HERE, "build", "day_ac", name + ".pkl"), "rb") as f:
        return pickle.load(f)


def kind_task(a):
    """Direct sampling, then the design: runs with further trips, runs with a collapse rule, and seconds of the runs without a collapse
    rule, of the first run (uniform rule) of those with one, and of their second run."""
    h, T, x, ss = a
    g, st, rng, mu = A.W.g, A.W.state(h, 0), np.random.default_rng(ss), A.W.mu
    muG = np.array([mu[T == t].sum() for t in range(gd.NT + 2)])
    q = mu * (gd.group_q(gd.allocation(x, muG), muG) / np.where(muG > 0, muG, 1.0))[T]
    res = []
    for p in (mu / mu.sum(), q / q.sum()):
        U = rng.standard_normal((N_RUNS, g.udim))
        U[:, :3] = A.W.rep[rng.choice(p.size, size=N_RUNS, p=p)]
        (Pl, Ql, Ps), out = A.W.inputs(h, U), g.initiating(U)[0]
        a = np.zeros(5)
        for i in range(N_RUNS):
            o, t0 = np.flatnonzero(out[i]), time.process_time()
            r = A.W.ac.run(st, Pl[i], Ql[i], Ps[i], o, factor=1.0)
            t1 = time.process_time()
            a[0] += r["ngen"] > 0
            if r["collapse"]:
                A.W.ac.run(st, Pl[i], Ql[i], Ps[i], o, factor=1.0, local=True)
                a[[1, 3, 4]] += 1, t1 - t0, time.process_time() - t1
            else:
                a[2] += t1 - t0
        res.append(a / N_RUNS)
    return np.array(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=12)
    procs = ap.parse_args().procs
    sch, base, scr, mu = stage("schedules"), stage("base"), stage("screens"), gd.mu_exact(186)
    near, jobs = {}, []
    for h, sq in zip(range(24), np.random.SeedSequence(A.SEEDS["pilot"]).spawn(24)):
        B = base[h, 0]
        p = np.array([A.count(B, l) / B["n"] for l in A.L_NEAR])
        near[h] = float(A.L_NEAR[np.argmin(np.abs(np.log(np.maximum(p, 0.5 / B["n"]) / A.EPS)))])
        E, M = scr[h][:2]
        jobs += [(h, m, A.groups(E[m], M[m], near[h]), ss) for m, ss in zip((0, 1), sq.spawn(2))]
    with get_context("spawn").Pool(procs, start, (sch,)) as pool:
        pilots = pool.map(A.pilot_task, [(h, 0, near[h], T, ss) for h, m, T, ss in jobs], chunksize=1)
        kinds = pool.map(kind_task, [(h, T, r[2], ss) for (h, m, T, _), r, ss in zip(jobs[::2], pilots[::2], np.random.SeedSequence(SEED).spawn(24))],
                         chunksize=1)
    need = np.full((24, 2), np.nan)
    for m, name in enumerate(("DC", "AC")):
        print("=" * 100)
        print(f"Screens with the {name} model{' (their own AC runs, which verified_actions.py counts, are left out here)' if m else ''}; failures and runs for a 10% coefficient of variation by group (tiers, watch, rest)")
        K, N, P, best, direct = np.zeros(3, int), np.zeros(3), 0, 0.0, 0.0
        seen = 0.0
        for (h, mm, T, _), r in zip(jobs, pilots):
            if mm != m:
                continue
            B, n = base[h, 0], base[h, 0]["n"]
            fam = B["fam"][np.maximum(B["u"], B["l"]) > near[h]]
            p = fam.size / n
            if p < A.P_LOW:
                print(f"  {h:2d} h  left out, {fam.size} failures above {near[h]:.0f} MWh")
                continue
            muG = np.array([mu[T == t].sum() for t in range(gd.NT + 2)])
            Q = gd.group_q(gd.allocation(r[2], muG), muG)
            w, g = (mu / (mu * (Q / np.where(muG > 0, muG, 1.0))[T]))[fam], T[fam]
            sel = (g < gd.NT, g == gd.WATCH, g == gd.REST)
            k = np.array([int(s.sum()) for s in sel])
            x = np.array([100 * w[s].sum() / n / p ** 2 for s in sel])
            s = np.array([np.sqrt(muG[t] * (g == t).sum() / n) for t in range(gd.NT + 2)])
            b, d = 100 * (s.sum() ** 2 - p * p) / p ** 2, 100 * (1 - p) / p
            c = gd.M_PILOT * int(sum((T == t).any() for t in range(gd.NT)))
            K += k; N += x; P += c; best += b; direct += d
            seen += c + x[:2].sum()
            if m == 0:
                need[h] = d, x.sum() + c
            print(f"  {h:2d} h  above {near[h]:.0f} MWh, risk {p:.2e}; failures {k[0]}, {k[1]}, {k[2]}; runs {x[0]:.2e}, {x[1]:.2e}, {x[2]:.2e}; pilots {c}; direct {d:.2e}; "
                  f"best split {b:.2e}")
        tot = N.sum() + P
        print(f"all hours: failures {K[0]}, {K[1]}, {K[2]} (rest {100 * K[2] / K.sum():.2f}%); runs {N[0]:.3e}, {N[1]:.3e}, {N[2]:.3e} and pilots {P}, together {tot:.3e}; "
              f"shares {100 * N[0] / tot:.1f}%, {100 * N[1] / tot:.1f}%, {100 * N[2] / tot:.1f}%")
        print(f"direct {direct:.3e} runs, {direct / tot:.1f} times as many; best split of the runs among the groups {best:.3e}, {direct / best:.1f} times fewer than direct; "
              f"without the runs that the failures of the group rest cause, {direct / seen:.1f} times fewer")
    print("=" * 100)
    print("Other loading cut-offs of the watch group (preset: 0.9), same hours, thresholds, and pilots; the runs of the AC screens are left out")
    for m, name in enumerate(("DC", "AC")):
        for gd.MARGIN in (0.85, 0.9, 0.95):
            miss = runs = direct = k = 0
            for (h, mm, T0, _), r in zip(jobs, pilots):
                if mm != m:
                    continue
                B, n = base[h, 0], base[h, 0]["n"]
                fam = B["fam"][np.maximum(B["u"], B["l"]) > near[h]]
                p = fam.size / n
                if p < A.P_LOW:
                    continue
                T = A.groups(scr[h][0][m], scr[h][1][m], near[h])
                miss, k, direct = miss + int((T[fam] == gd.REST).sum()), k + fam.size, direct + 100 * (1 - p) / p
                runs += A.implied(mu, T, r[2], fam, n)
            print(f"  {name} screens, {gd.MARGIN:.2f}: {miss} of {k} failures without any sign; {direct / runs:.1f} times fewer runs than direct sampling")
    gd.MARGIN = 0.9
    print("=" * 100)
    print("Failures without action, the collapse rules, and the losses in the DC screens (larger loss of the two rules; both points of net load)")
    for text, l in (("ENS > 500 MWh", {h: 500.0 for h in range(24)}), ("ENS > 1000 MWh", {h: 1000.0 for h in range(24)}), ("threshold nearest to a risk of 1e-4", near)):
        n, rule, shown, top, low, ratio = 0, 0, 0, 0.0, np.inf, 0.0
        for h in range(24):
            B, E = base[h, 0], scr[h][0][0].max(0)
            f = np.maximum(B["u"], B["l"]) > l[h]
            n += int(f.sum()); rule += int(B["c"][f].sum()); shown += int((E[B["fam"][f]] > l[h]).sum())
            top, low, ratio = max(top, E.max()), min(low, E.max()), max(ratio, E.max() / l[h])
        print(f"  {text}: {n} failures, a collapse rule acted in {rule}; the DC screens showed a loss above the threshold for the family of {shown}; largest loss in the "
              f"DC screens by hour {low:.0f} to {top:.0f} MWh, at most {ratio:.2f} of the threshold")
    print("=" * 100)
    k, use = np.array(kinds), np.isfinite(need[:, 0])                  # hour, method, quantity
    print(f"{N_RUNS} runs at each hour (DC screens): further trips in {100 * k[:, 0, 0].mean():.1f}% of the direct runs and {100 * k[:, 1, 0].mean():.1f}% of the runs of the "
          f"design ({100 * k[:, 1, 0].min():.0f}% to {100 * k[:, 1, 0].max():.0f}% by hour); a collapse rule acted in {100 * k[:, 0, 1].mean():.1f}% and "
          f"{100 * k[:, 1, 1].mean():.1f}%; mean time of a run {1e3 * k[:, 0, 2:].sum(1).mean():.2f} ms and {1e3 * k[:, 1, 2:].sum(1).mean():.1f} ms; with a collapse rule "
          f"{1e3 * k[:, 1, 3:].sum() / k[:, 1, 1].sum():.0f} ms, of which {1e3 * k[:, 1, 3].sum() / k[:, 1, 1].sum():.0f} ms for the first run, and without one "
          f"{1e3 * k[:, 1, 2].sum() / (1 - k[:, 1, 1]).sum():.1f} ms in the design")
    t = (need[use][:, :, None] * k[use][:, :, 2:]).sum(0) / 3600        # core-hours: method, (no rule, first run, second run)
    print(f"core-hours for a 10% coefficient of variation at {use.sum()} hours: direct {t[0].sum():.1f}, design {t[1].sum():.1f}, {t[1].sum() / t[0].sum():.1f} times as many; runs with a "
          f"collapse rule take {100 * t[0, 1:].sum() / t[0].sum():.0f}% and {100 * t[1, 1:].sum() / t[1].sum():.0f}% of them; with the uniform rule alone "
          f"{t[0, :2].sum():.1f} and {t[1, :2].sum():.1f}, {t[1, :2].sum() / t[0, :2].sum():.1f} times as many; without the runs with a collapse rule "
          f"{t[0, 0]:.1f} and {t[1, 0]:.1f}, {t[1, 0] / t[0, 0]:.2f} times as many")
    print("a mean run of the design takes as long as " + ", ".join(f"{(need[use, 1] * k[use][:, 1, c].sum(1)).sum() / need[use, 1].sum() / ((need[use, 0] * k[use][:, 0, c].sum(1)).sum() / need[use, 0].sum()):.0f} "
          f"direct runs with {w}" for c, w in ((slice(2, 5), "both rules"), (slice(2, 4), "the uniform rule alone"))))


if __name__ == "__main__":
    main()
