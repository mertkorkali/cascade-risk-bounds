#!/usr/bin/env python3
"""Further counts for the day in the AC model (verified_actions.py, IEEE 118-bus system, day 3), limit Pr(ENS > 500 MWh) <= 1e-4.

Run:   python3 -I ac_model_studies/preventive_actions/verified_actions_counts.py [--procs 24]
It needs the stored stages of verified_actions.py (build/day_ac/) and prints every number. It writes no table. The direct runs of part 5 are
stored in build/day_ac_counts/.

Written on December 12, 2026, AFTER the results of verified_actions.py were read, to answer further questions on them. It
changes no setting of that script, and its parts are not tests that were set in advance.

1. Which failures do the two kinds of screens miss? Failures of the direct runs of the schedule without action whose family shows no sign
   of a loss in the DC screens, by the group of that family in the AC screens at the same two points of net load.
2. Miss share of DC screens at the verified schedules. The screens follow screen_task of verified_actions.py (DC part only).
3. Units: unit-hours that the actions add, how many of them come from the 35 generators that the PGLib version of this system treats as
   synchronous condensers (no active power), start-ups within the day, units that run below 10 MW, and the energy cost of the stored
   schedules with the quadratic costs of case118.m instead of the linear ones.
4. Outage probabilities: the risk without action if the probabilities of one and of two outages were both smaller by the same factor, from the
   same runs with changed weights.
5. One setting for all hours: 1,000,000 direct runs an hour with 10% reserve and post-outage limits at 0.75 of the trip thresholds, the
   level that the procedure chose most often. Seed 20261258.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, argparse
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from collections import Counter
from multiprocessing import get_context
import dc_cascade_model as c118
import verified_actions as A
import stratified_sampling_day as gd
from stratified_sampling_one_hour import family_list

N_ONE, SEED, ONE = 10 ** 6, 20261258, (0.10, 0.75)


def stage(name):
    return gd.load(os.path.join(HERE, "build", "day_ac", name + ".pkl"))


def dc_screen(a):
    """DC screens of a block of families at a schedule: ENS at the median and at the high point of net load, and loading margin."""
    h, key, lo, hi = a
    g, s, lam, n = A.W.g, A.W.sched[h, key], float(c118.LAMBDA_H[h]), hi - lo
    U = np.zeros((n, g.udim)); U[:, :3] = A.W.rep[lo:hi]
    V = U.copy(); V[:, 3:] = g.high_point(h)
    ens, mar = np.zeros((2, n)), np.zeros(n)
    load, pg0 = g.Pload[h].copy(), g.Pg0[h].copy()
    try:
        g.Pload[h], g.Pg0[h] = (1.0 + s["share"]) * load, s["pg"]
        for i in range(n):
            g.margin = 0.0
            ens[1, i] = g.simulate(h, lam, V[i:i + 1])["ens"][0] / (1.0 + s["share"])
            mar[i], g.margin = g.margin, None
        c = np.flatnonzero(ens[1] >= gd.KAPPA * A.L_NEAR[0])
        if c.size:
            ens[0, c] = g.simulate(h, lam, U[c])["ens"] / (1.0 + s["share"])
    finally:
        g.Pload[h], g.Pg0[h], g.margin = load, pg0, None
    return h, lo, ens, mar


def pct(k, n):
    lo, hi = A.interval(k, n)
    return f"{k} of {n}, {100 * k / n:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=24)
    procs = ap.parse_args().procs
    sch, base, scr, chain, truth = (stage(k) for k in ("schedules", "base", "screens", "chain", "truth"))
    acc = {h: chain[h]["ver"][-1]["i"] for h in range(24)}
    H, fams = range(24), family_list(186)
    size = np.array([len(f) for f in fams])
    fail = {h: base[h, 0]["fam"][np.maximum(base[h, 0]["u"], base[h, 0]["l"]) > A.ELL] for h in H}
    print("=" * 100, flush=True)
    print("1. Failures without action that the DC screens miss, by their group in the AC screens")
    for l in (500.0, 1000.0):
        n = Counter()
        for h in H:
            E, M = scr[h][:2]
            B = base[h, 0]
            f = B["fam"][np.maximum(B["u"], B["l"]) > l]
            T = [A.groups(E[m], M[m], l)[f] for m in (0, 1)]
            n.update(all=f.size, dc=int((T[0] == gd.REST).sum()), ac=int((T[1] == gd.REST).sum()), both=int(((T[0] == gd.REST) & (T[1] == gd.REST)).sum()),
                     tier=int(((T[0] == gd.REST) & (T[1] < gd.NT)).sum()), watch=int(((T[0] == gd.REST) & (T[1] == gd.WATCH)).sum()))
        print(f"   ENS > {l:.0f} MWh: {n['all']} failures; missed by DC screens {n['dc']}, by AC screens {n['ac']}, by both {n['both']}; of those missed by the DC "
              f"screens, {n['tier']} lie in a tier of the AC screens and {n['watch']} in their watch group")
    with get_context("spawn").Pool(procs, A._init, (A.DAY, sch)) as pool:
        nf = size.size
        S = {h: (np.zeros((2, nf)), np.zeros(nf)) for h in H}
        for h, lo, e, m in pool.imap_unordered(dc_screen, [(h, acc[h], lo, min(lo + 500, nf)) for h in H for lo in range(0, nf, 500)]):
            S[h][0][:, lo:lo + m.size], S[h][1][lo:lo + m.size] = e, m
        print("2. Miss share of DC screens, ENS > 500 MWh")
        k = np.zeros((24, 4), int)
        for h in H:
            t = truth[h, acc[h]]
            f1 = t["fam"][np.maximum(t["u"], t["l"]) > A.ELL]
            k[h] = [(A.groups(S[h][0], S[h][1], A.ELL)[f1] == gd.REST).sum(), f1.size, (A.groups(scr[h][0][0], scr[h][1][0], A.ELL)[fail[h]] == gd.REST).sum(),
                    fail[h].size]
        t = k.sum(0)
        print(f"   schedules without action {pct(t[2], t[3])}; verified schedules {pct(t[0], t[1])}; largest at one hour {max(100 * a / b for _, _, a, b in k):.1f}% "
              f"and {max(100 * a / b for a, b, _, _ in k):.1f}% (at {int(np.argmax(k[:, 0] / k[:, 1]))} h, {k[int(np.argmax(k[:, 0] / k[:, 1])), 0]} of "
              f"{k[int(np.argmax(k[:, 0] / k[:, 1])), 1]})")
        print("   by hour, without action: " + " ".join(f"{100 * a / b:.1f}" for _, _, a, b in k))
        print("3. Units in operation")
        pg = np.array([[sch[h, i]["pg"] for h in H] for i in (0,)] + [[sch[h, acc[h]]["pg"] for h in H]])
        on = pg > 1e-6
        P = c118.parse_matpower(os.path.join(HERE, "dl", "pglib_opf_case118_ieee.m"))["gen"]
        Q = c118.parse_matpower(os.path.join(HERE, "dl", "case118.m"))["gen"]
        assert np.array_equal(P[:, 0], Q[:, 0])
        cond = P[:, 8] <= 0.0
        add = on[1].astype(int) - on[0].astype(int)
        starts = [int((~on[i][:-1] & on[i][1:]).sum()) for i in (0, 1)]
        short = []
        for i in (0, 1):
            c = 0
            for j in range(on.shape[2]):
                x = np.flatnonzero(np.diff(np.concatenate([[0], on[i][:, j].astype(int), [0]])))
                c += int(((x[1::2] - x[::2]) <= 2).sum())
            short.append(c)
        new = on[1] & ~on[0]
        print(f"   unit-hours {on[0].sum()} and {on[1].sum()}, added {add.sum()}, of which {add[:, cond].sum()} from the {cond.sum()} generators without active power in PGLib; "
              f"start-ups within the day {starts[0]} and {starts[1]}; periods in operation of at most 2 h {short[0]} and {short[1]}; unit-hours that the "
              f"actions start {new.sum()}, of which {(new & (pg[1] < 10.0)).sum()} below 10 MW")
        gc = c118.parse_matpower(os.path.join(HERE, "dl", "case118.m"))["gencost"]
        quad = [float((gc[:, 4] * x ** 2 + gc[:, 5] * x).sum()) for x in pg]
        print(f"   share of these generators in the scheduled energy {100 * pg[0][:, cond].sum() / pg[0].sum():.1f}% and {100 * pg[1][:, cond].sum() / pg[1].sum():.1f}%; "
              f"energy cost with the quadratic costs {quad[0]:,.0f} $ and {quad[1]:,.0f} $ ({100 * (quad[1] / quad[0] - 1):+.2f}%)")
        v = [x for x in chain[4]["ver"] if x["i"] == 0][0]
        print(f"   4 h, schedule without action: {A.count(base[4, 0], A.ELL)} failures in {base[4, 0]['n']} direct runs, {v['k']} in {v['n']} verification runs")
        print("4. Hours with a risk above the limit without action if both outage probabilities were smaller by a factor")
        none = {h: int((size[fail[h]] == 0).sum()) for h in H}
        print(f"   failures without any outage {sum(none.values())}; with one outage {sum(int((size[fail[h]] == 1).sum()) for h in H)}, with two "
              f"{sum(int((size[fail[h]] == 2).sum()) for h in H)}; verified schedules: with two outages "
              f"{sum(int((size[truth[h, acc[h]]['fam'][np.maximum(truth[h, acc[h]]['u'], truth[h, acc[h]]['l']) > A.ELL]] == 2).sum()) for h in H)} of {t[1]}")
        print("   " + ", ".join(f"factor {c}: {sum(((fail[h].size - none[h]) / c + none[h]) / base[h, 0]['n'] > A.EPS for h in H)} hours" for c in (1, 2, 5, 10, 20, 50)))
        print(f"5. One setting {ONE} for all hours, {N_ONE} direct runs an hour")
        i = A.SETTINGS.index(ONE)
        print(f"   post-outage limits chosen by the procedure: " + ", ".join(f"{m:.2f} at {n} hours" for m, n in sorted(Counter(A.SETTINGS[acc[h]][1] for h in H).items())))
        path = os.path.join(HERE, "build", "day_ac_counts", "one.pkl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            gd.store(path, A.direct(pool, [(h, i) for h in H], N_ONE, SEED))
        one = gd.load(path)
    p = {h: A.count(one[h, i], A.ELL) / one[h, i]["n"] for h in H}
    ci = {h: A.interval(A.count(one[h, i], A.ELL), one[h, i]["n"]) for h in H}
    c0, c1, c2 = (sum(sch[h, j(h)]["cost"] for h in H) for j in (lambda h: 0, lambda h: acc[h], lambda h: i))
    top = max(H, key=lambda h: p[h])
    print(f"   risk above the limit at {sum(v > A.EPS for v in p.values())} of 24 hours (estimates), whole 95% interval above it at {sum(v[0] > A.EPS for v in ci.values())}, "
          f"below it at {sum(v[1] < A.EPS for v in ci.values())}; largest {p[top]:.2e} [{ci[top][0]:.2e}, {ci[top][1]:.2e}] at {top} h")
    print("   by hour " + " ".join(f"{p[h]:.1e}" for h in H))
    print(f"   energy cost over the day {100 * (c2 / c0 - 1):+.3f}%, against {100 * (c1 / c0 - 1):+.3f}% for the actions chosen by hour; unit-hours "
          f"{sum(sch[h, i]['units'] for h in H)}")


if __name__ == "__main__":
    main()
