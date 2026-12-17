#!/usr/bin/env python3
"""New direct runs for the rarest risks of nested_levels.py (IEEE 118-bus system, AC cascade model, days 3 and 4). These runs have not been made yet.

Run:   python3 -I ac_model_studies/risk_estimation/nested_levels_reference.py [--procs 24] [--runs 2000000] [--only_tables]
It needs the stages run and direct of nested_levels.py for both days. Results are stored in build/nested_levels/day<d>/reference_<schedule>.pkl, and a
stored one is not repeated. --days and --kinds choose days and schedules, and --models other scores. numpy and scipy only.

Question. The stored direct runs hold few failures of the three schedules with the lowest risks (verified actions, dispatch with limits after all pairs of outages at the
forecast and at three net-load levels), 119 to 544 for a day. Do the estimates from several nested levels agree with many more direct runs, and which share of the
failures has a score of at most 0.001, so that no accurate run would be made there?

Method. 2,000,000 direct runs of the AC model with new seeds for every hour and each of the three schedules, together 288 million. Every failure is scored.
Known before this script was stored. Nothing of the estimates on days 3 and 4 (their run had started ten minutes earlier, and no case was complete). The earlier direct
results were known. This script changes nothing in nested_levels.py or in its outcome rules. Since then, the results of nested_levels.py have become known, and this script
still has the rules that it was stored with.

Rules for the outcome, set in advance
A2. For each of the six pairs of a day and a schedule, the sum of the 24 estimated risks is compared with the sum from the new direct runs. "No difference found" if
    the sum of the six squared z-values has a chi-square probability above 1%.
C2. The missed share "holds" if the upper 95% limit of the share of the new failures with a score of at most 0.001 lies below the declared 10% for each of the three
    schedules (both days together, exact limits).
Seeds: 20261704 with the day, the hour, and the schedule.
"""
import os, sys, time, argparse
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import nested_levels as X                                              # before numpy, since it sets the number of threads
import numpy as np
from multiprocessing import get_context
gd, A, R, KIND, SEED = X.gd, X.A, X.R, ("S", "F", "act"), 20261704
where = lambda d, k: X.build(f"day{d}", f"reference_{k}.pkl")


def task(a):
    """A.TASK direct runs of one case: the families, errors, and losses of the failures."""
    c, ss = a; W = A.W = R.W.w[c[0]]; st = W.state(c[1], c[2]); t0 = time.process_time(); U = np.random.default_rng(ss).standard_normal((A.TASK, W.g.udim))
    Pl, Ql, Ps = W.inputs(c[1], U); out = W.g.initiating(U)[0]
    e = np.array([W.cascade(st, Pl[j], Ql[j], Ps[j], np.flatnonzero(out[j]), 1.0)[:2] for j in range(A.TASK)], float)
    e[~np.isfinite(e)] = np.inf; e = e.max(1); k = np.flatnonzero(e > X.ELL)
    return c, (A.family_index(U[k], W.g.nl)[0] if k.size else np.zeros(0, int)), U[k][:, 3:].astype(np.float32), e[k], time.process_time() - t0


def run(day, kind, n, procs, models):
    t0 = time.time(); S = {c: s for c, s in X.schedules(day).items() if c[2] == kind}; prep = gd.load(X.build(f"day{day}", "screening.pkl"))
    res = {c: [] for c in S}; sec = {c: 0.0 for c in S}
    T = [(c, s) for c in sorted(S, key=str) for s in np.random.SeedSequence([SEED, day, c[1], X.code(kind)]).spawn(n // A.TASK)]
    with get_context("spawn").Pool(procs, X._init, ([day], S, models, prep)) as pool:
        for c, fam, E, e, s in pool.imap_unordered(task, T, chunksize=2): res[c].append((fam, E, e)); sec[c] += s
        out = {c: dict(n=len(v) * A.TASK, fam=np.concatenate([a[0] for a in v]).astype(int), E=np.concatenate([a[1] for a in v]), loss=np.concatenate([a[2] for a in v]),
                       sec=sec[c]) for c, v in res.items()}
        for c, s in pool.imap_unordered(X._scores, [(c, v["fam"], v["E"]) for c, v in out.items()], chunksize=1): out[c]["score"] = s
    gd.store(where(day, kind), out)
    print(f"day {day} {X.NAMES[kind]}: {sum(v['n'] for v in out.values()):,} runs, {sum(len(v['fam']) for v in out.values())} failures, "
          f"{sum(sec.values())/3600:.1f} core-hours, {time.time()-t0:.0f} s", flush=True)


def tables(days=(3, 4), kinds=KIND):
    from scipy import stats
    z, low = [], {k: [0, 0] for k in kinds}; print("New direct runs against several nested levels (sum over the 24 hours of a day)")
    for d in days:
        for k in kinds:
            v = gd.load(where(d, k)); m = se = f = 0.0; K = 0
            for c, r in v.items():
                p = np.array([a["p"] for a in gd.load(X.build(f"day{d}", f"{k}_{c[1]}.pkl"))]); m += p.mean(); se += p.var(ddof=1) / len(p) + max(len(r["fam"]), 1) / r["n"] ** 2
                f += len(r["fam"]) / r["n"]; K += len(r["fam"]); s = np.asarray(r["score"]["second"]); low[k][0] += int((s <= X.S_LOW).sum()); low[k][1] += len(s)
            z.append((m - f) / np.sqrt(se))
            print(f"   day {d} {X.NAMES[k]:55s} mean risk {m/24:.3e}, direct {f/24:.3e} ({K} failures), ratio {m/f:.3f} (standard error {np.sqrt(se)/f:.3f}), z {z[-1]:+.2f}")
    chi = float(np.sum(np.square(z))); pv = stats.chi2.sf(chi, len(z))
    print(f"   chi-square {chi:.1f} with {len(z)} degrees of freedom, p = {pv:.4f}; OUTCOME BY RULE A2 (1% level): {'no difference found' if pv > 0.01 else 'a difference is found'}"); hi = []
    for k in kinds:
        a, b = low[k]; l = X.exact(a, b); hi.append(l[1])
        print(f"   {X.NAMES[k]:55s} {a} of {b} failures with a score of at most 0.001, {100*a/max(b,1):.2f}% [{100*l[0]:.2f}, {100*l[1]:.2f}]")
    print(f"   OUTCOME BY RULE C2: the missed share {'holds' if max(hi) < X.CHI else 'does not hold'} for {'each' if max(hi) < X.CHI else 'every one'} of these schedules")


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--procs", type=int, default=24); q.add_argument("--runs", type=int, default=2000000); q.add_argument("--days", default="3,4")
    q.add_argument("--models", default=os.path.join(HERE, "cascade_models")); q.add_argument("--kinds", default=",".join(KIND)); q.add_argument("--only_tables", action="store_true"); a = q.parse_args()
    m = [X.load_score(os.path.join(a.models, n)) for n in X.SCORES]; days = [int(d) for d in a.days.split(",")]
    for k in a.kinds.split(","):
        for d in days:
            if not a.only_tables and not os.path.exists(where(d, k)): run(d, k, a.runs, a.procs, m)
    tables(days, a.kinds.split(","))
