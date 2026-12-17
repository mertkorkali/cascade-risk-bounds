#!/usr/bin/env python3
"""Number of trip generations in the failures of the direct runs near a risk of 1e-4 (IEEE 118-bus system, AC model, day 3, schedule
without action).

Run:   python3 -I ac_model_studies/risk_estimation/failure_depth.py [--procs 8]
It needs the stored stages schedules and base of verified_actions.py (build/day_ac/), and it prints every number. It writes no table.

Written on December 12, 2026, AFTER the results of verified_actions.py and random_accurate_runs.py were read, as a description of these
failures. It changes no setting and tests no design.

Question. A guarantee for predictions over several generations of a cascade matters only if severe cascades have several generations. How
many generations of branch trips follow the initiating outage in the failures of the AC model near a risk of 1e-4?

Steps
1. As in random_accurate_runs_missed.py, the inputs of the 1,000,000 direct runs of each hour are drawn again from their seeds, and every run
   whose initiating family had a failure above the threshold of the hour (500 to 4,000 MWh, see random_accurate_runs.py) is repeated at the
   same 23 hours. The number of failures must equal the stored one.
2. ac_cascade_model.py counts a generation when branches above their trip threshold open. The initiating outage is not counted. A run with a
   voltage collapse is repeated with the local collapse rule, and the count is that of the rule with the larger loss.
3. The output gives the distribution of the count, the share of runs with a voltage collapse, the share with two initiating outages, and
   the median number of branches out of service at the end.

Limits. The count belongs to the model with its trip thresholds and to the two collapse rules, and not to real cascades. All branches above
their threshold open at once, which lowers the number of generations against a model with time delays.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, argparse
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
import verified_actions as A
import random_accurate_runs as R
import random_accurate_runs_missed as M


def task(a):
    """Runs of one hour: loss, generations, collapse, number of initiating outages, and branches out at the end (rule with the larger loss)."""
    h, fam, E = a
    w = R.W.w[3]
    st, out = w.state(h, 0), []
    Pl, Ql, Ps = w.inputs(h, np.concatenate([np.zeros((len(fam), 3)), E.astype(float)], 1))
    for j, f in enumerate(fam):
        o = np.flatnonzero(R.W.out[f])
        r = [w.ac.run(st, Pl[j], Ql[j], Ps[j], o, factor=1.0)]
        if r[0]["collapse"]:
            r.append(w.ac.run(st, Pl[j], Ql[j], Ps[j], o, factor=1.0, local=True))
        e = [x["ens"] if np.isfinite(x["ens"]) else np.inf for x in r]
        x = r[int(np.argmax(e))]
        out.append((max(e), x["ngen"], r[0]["collapse"] > 0, len(o), x["nlost"]))
    return h, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    procs, t0 = ap.parse_args().procs, time.time()
    base = M.stage("day_ac", "base.pkl")
    before = {h: base[h, 0] for h in range(24)}
    use, left = R.thresholds(before)
    loss = {h: np.maximum(before[h]["u"], before[h]["l"]) for h in use}
    fams = {h: np.unique(before[h]["fam"][loss[h] > use[h]]) for h in use}
    tasks = []
    for h, sq in enumerate(np.random.SeedSequence(A.SEEDS["base"]).spawn(24)):
        if h in use:
            tasks += [(h, s, A.TASK, fams[h]) for s in sq.spawn(10**6 // A.TASK)]
    C, res = {h: ([], []) for h in use}, {h: [] for h in use}
    with get_context("spawn").Pool(procs, M.start, (3, M.stage("day_ac", "schedules.pkl"))) as pool:
        for h, f, E in pool.imap_unordered(M.draw, tasks, chunksize=4):
            C[h][0].append(f); C[h][1].append(E)
        C = {h: (np.concatenate(f), np.concatenate(E)) for h, (f, E) in C.items()}
        for h, o in pool.imap_unordered(task, [(h, f[i:i + 40], E[i:i + 40]) for h, (f, E) in C.items() for i in range(0, len(f), 40)]):
            res[h] += [x for x in o if x[0] > use[h]]
    for h in use:
        if len(res[h]) != int((loss[h] > use[h]).sum()):
            raise SystemExit(f"{h} h: the repeated failures differ from the stored ones")
    X = np.array([x for h in use for x in res[h]], float)
    g = X[:, 1].astype(int)
    print(f"{sum(len(f) for f, _ in C.values())} direct runs repeated at {len(use)} hours; {len(X)} failures, as stored; hours left out {left}")
    print("generations of trips after the initiating outage (rule with the larger loss), number of failures:",
          ", ".join(f"{k}: {int((g == k).sum())}" for k in np.unique(g)))
    print(f"median {np.median(g):.0f}, mean {g.mean():.2f}; share with at least 2, 3, and 4 generations "
          + ", ".join(f"{100 * (g >= k).mean():.1f}%" for k in (2, 3, 4)))
    med = {h: float(np.median([x[1] for x in res[h]])) for h in use}
    print(f"median by hour between {min(med.values()):g} and {max(med.values()):g}")
    print(f"with a voltage collapse {100 * X[:, 2].mean():.1f}%; with two initiating outages {100 * (X[:, 3] == 2).mean():.1f}%; "
          f"median number of branches out at the end {np.median(X[:, 4]):.0f}")
    print(f"elapsed {time.time() - t0:.0f} s")
