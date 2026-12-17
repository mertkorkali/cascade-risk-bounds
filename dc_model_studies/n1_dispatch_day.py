#!/usr/bin/env python3
"""Risk and energy cost of an N-1-secure dispatch on the day of actions_day.py (DC cascade model of the IEEE 118-bus system).

Run:   python3 -I dc_model_studies/n1_dispatch_day.py [--procs 26] [--runs 1e7]
It needs dl/case118.m, the stored chain of actions_day.py, and the day 3 reference of stratified_sampling_day.py. It writes
tables/dc_model_studies/day_n1.dat and prints every number. numpy and scipy only. Stage results are stored in build/day_n1/.

Why. The dispatch without action in actions_day.py is a DC optimal power flow with base-case line limits and a 10% reserve. It has no
limits after an outage, so a single outage can cause further trips. This script answers what the same limit on cascade risk costs if it is
met by N-1 limits instead. It was written on December 12, 2026, after the results of actions_day.py were known. Its settings below
were set before its first run, and none was changed afterward.

N-1-secure dispatch. The hour's DC optimal power flow of dc_cascade_model.py (same costs, reserve, and base-case limits), with one further
limit for each line l and each single outage k that does not split the network: at forecast load, the flow on l after the outage of k is at
most the rating of l, the level at which the model trips a line. Post-outage flows follow from line outage distribution factors, the
units do not move after the outage, and violated limits are added until none is left. Where no dispatch meets all limits, each can be
exceeded at a cost of 10,000 $/MWh, and the excess is stated. Single outages that split the network have no limit here.
Check. All 186 single outages are simulated at forecast load (forecast errors zero) for the dispatch without action, the verified action of
actions_day.py, and the N-1-secure dispatch, and those with further trips are counted.
Risk. Pr(ENS > 1,000 MWh) of the N-1-secure dispatch from RUNS new direct runs at each hour, with exact 95% intervals. The risks without
action and with the verified action come from the stored results.
Cost is the energy cost of the dispatch, as in actions_day.py. The model has no start-up or no-load cost; units in operation are stated.
An N-1-secure dispatch limits more than this one risk, so the two costs are not for the same service.
Seed: 20261241.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, argparse
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
from multiprocessing import get_context
from scipy import stats
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import dc_cascade_model as c118
import stratified_sampling_day as gd
import actions_day as da

ELL, EPS, DAY, SEED, CHUNK, PENALTY = da.ELL, da.EPS, da.DAY, 20261241, 10 ** 5, 1e4
PGN = None


def _init(pg):
    global PGN
    gd._init()
    PGN = pg


def transfer_factors(g):
    """Flow on every line for 1 MW injected at every bus (taken out at the reference bus), and the outage factors."""
    keep = np.array([i for i in range(g.nb) if i != g.ref])
    X = np.zeros((g.nb, g.nb))
    X[np.ix_(keep, keep)] = np.linalg.inv(g.Bfull[np.ix_(keep, keep)])
    ptdf = g.b[:, None] * (g.A @ X)
    pair = ptdf @ g.A.T                                               # flow on l for 1 MW sent from end to end of line k
    splits = np.zeros(g.nl, bool)
    for k in range(g.nl):
        m = np.ones(g.nl, bool); m[k] = False
        splits[k] = connected_components(csr_matrix((np.ones(g.nl - 1), (g.f[m], g.t[m])), shape=(g.nb, g.nb)), directed=False)[0] > 1
    lodf = np.zeros((g.nl, g.nl))
    s = ~splits
    lodf[:, s] = pair[:, s] / (1.0 - np.diag(pair)[s])
    lodf[np.arange(g.nl), np.arange(g.nl)] = 0.0
    return ptdf, lodf, splits


def secure_dispatch(g, h, ptdf, lodf, splits):
    """Least-cost dispatch with post-outage limits; returns output by unit and the list of limits it exceeds."""
    net = g.Pload[h] - g.Psol[h]
    S, D = ptdf @ g.Cg.T, -ptdf @ net                                 # base-case flow = S Pg + D
    rows, rhs, limits = [S, -S], [g.rating - D, g.rating + D], []
    known = set()
    while True:
        n_soft = len(limits)
        A = np.vstack(rows)
        E = np.zeros((A.shape[0], n_soft)); E[2 * g.nl:, :] = -np.eye(n_soft)
        r = linprog(np.concatenate([g.cost, np.full(n_soft, PENALTY)]), A_ub=np.hstack([A, E]), b_ub=np.concatenate(rhs),
                    A_eq=np.concatenate([np.ones(g.ng), np.zeros(n_soft)])[None, :], b_eq=[net.sum()],
                    bounds=[(0.0, (1 - c118.RESERVE) * p) for p in g.Pmax] + [(0.0, None)] * n_soft, method="highs")
        if r.status != 0:
            raise RuntimeError(f"hour {h}: {r.message}")
        pg, over = r.x[:g.ng], r.x[g.ng:]
        F = S @ pg + D
        post = F[:, None] + lodf * F[None, :]                         # flow on l after the outage of k
        post[:, splits] = 0.0
        np.fill_diagonal(post, 0.0)
        excess = np.abs(post) - g.rating[:, None]
        new = [(int(l), int(k), 1.0 if post[l, k] > 0 else -1.0) for l, k in np.argwhere(excess > 1e-5)]
        new = [v for v in new if v not in known]
        if not new:
            return pg, [(float(o), *v) for o, v in zip(over, limits) if o > 1e-4]
        new = sorted(new, key=lambda v: -excess[v[0], v[1]])[:300]
        known.update(new); limits += new
        l, k = np.array([v[0] for v in new]), np.array([v[1] for v in new])
        sg = np.array([v[2] for v in new])
        rows.append(sg[:, None] * (S[l] + lodf[l, k][:, None] * S[k]))
        rhs.append(g.rating[l] - sg * (D[l] + lodf[l, k] * D[k]))


def single_outages(g, h, pg):
    """Single outages with further trips, and their largest loss, at forecast load for a dispatch."""
    old, g.Pg0[h] = g.Pg0[h].copy(), pg
    U = np.zeros((g.nl, g.udim))
    U[:, 0] = stats.norm.ppf(c118.P_NONE + 0.5 * c118.P_ONE)
    U[:, 1] = stats.norm.ppf((np.arange(g.nl) + 0.5) / g.nl)
    U[:, 3] = 0.0
    r = g.simulate(h, float(c118.LAMBDA_H[h]), U)
    assert (r["ninit"] == 1).all() and len({tuple(x) for x in g.initiating(U)[0]}) == g.nl
    g.Pg0[h] = old
    return int((r["ngen"] > 0).sum()), int((r["ens"] > 0).sum()), float(r["ens"].max())


def risk_task(args):
    h, seqs = args
    g = gd.G[DAY]
    g.Pg0[h] = PGN[h]
    k = 0
    for ss in seqs:
        U = np.random.default_rng(ss).standard_normal((CHUNK, g.udim))
        k += int((g.simulate(h, float(c118.LAMBDA_H[h]), U)["ens"] > ELL).sum())
    return h, k, len(seqs) * CHUNK


def interval(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k else 0.0
    return lo, stats.beta.ppf(0.975, k + 1, n - k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=26)
    ap.add_argument("--runs", type=float, default=1e7)
    args = ap.parse_args()
    T0, n_runs = time.time(), int(args.runs)
    build = os.path.join(HERE, "build", "day_n1")
    os.makedirs(build, exist_ok=True)
    g = gd.DayGrid(DAY)
    pg0, cost0 = da.dispatches(g)
    chain = gd.load(os.path.join(HERE, "build", "day_actions", "chain.pkl"))
    truth = gd.load(os.path.join(HERE, "build", "day_actions", "truth.pkl"))
    acc = [chain[h]["ver"][-1]["i"] for h in range(24)]
    assert all(chain[h]["ver"][-1]["state"] == "accepted" for h in range(24))
    ptdf, lodf, splits = transfer_factors(g)
    assert np.abs(ptdf @ (pg0[12, 0] @ g.Cg - g.Pload[12] + g.Psol[12]) - g.F0[12]).max() < 1e-6      # factors give the model's own flows
    print("=" * 100)
    print(f"N-1-secure dispatch of day {DAY}; {int((~splits).sum())} of {g.nl} single outages do not split the network and have limits; "
          f"limit on risk Pr(ENS > {ELL:.0f} MWh) <= {EPS:g}")
    pg, excess = np.zeros_like(pg0[:, 0]), []
    for h in range(24):
        pg[h], e = secure_dispatch(g, h, ptdf, lodf, splits)
        excess.append(e)
    cost = pg @ g.cost
    path = os.path.join(build, f"risk_{n_runs}.pkl")
    if not os.path.exists(path):
        tasks, t0, acc_k = [], time.time(), {h: [0, 0] for h in range(24)}
        for h, s in enumerate(np.random.SeedSequence(SEED).spawn(24)):
            sq = s.spawn(n_runs // CHUNK)
            tasks += [(h, sq[i:i + 5]) for i in range(0, len(sq), 5)]
        with get_context("spawn").Pool(args.procs, initializer=_init, initargs=(pg,)) as pool:
            for h, k, n in pool.imap_unordered(risk_task, tasks):
                acc_k[h][0] += k; acc_k[h][1] += n
        gd.store(path, dict(pg=pg, k=acc_k))
        print(f"direct runs stored, {time.time() - t0:.0f} s with {args.procs} processes", flush=True)
    res = gd.load(path)
    assert np.abs(res["pg"] - pg).max() < 1e-6
    j = gd.JL[ELL]
    print("hour; units in operation, added energy cost (%), single outages with further trips, risk [95% interval]: without action | verified "
          "action | N-1-secure dispatch; limits exceeded (MW above, line, outage)")
    rows, base, viol, worst = [], 0.0, 0, 0.0
    tot = np.zeros(3)
    for h in range(24):
        ref = gd.load(os.path.join(HERE, "build", "grid_day", f"ref_{DAY}_{h:02d}.pkl"))
        k0, n0 = int(ref["fam_k"][:, j].sum()), int(ref["n"])
        k1, n1 = (k0, n0) if acc[h] == 0 else (int(truth[h][0].sum()), int(truth[h][1]))
        k2, n2 = res["k"][h]
        col = []
        for pgx, cx, k, n in ((pg0[h, 0], cost0[h, 0], k0, n0), (pg0[h, acc[h]], cost0[h, acc[h]], k1, n1), (pg[h], cost[h], k2, n2)):
            lo, hi = interval(k, n)
            col.append((int((pgx > 1e-6).sum()), 100 * (cx / cost0[h, 0] - 1), single_outages(g, h, pgx)[0], k / n, lo, hi))
        tot += [cost0[h, 0], cost0[h, acc[h]], cost[h]]
        e = max(excess[h], default=(0.0, -1, -1, 0))
        worst = max(worst, e[0])
        print(f"  {h:3d}; " + " | ".join(f"{u:2d}, {c:+.2f}, {s:2d}, {p:.2e} [{lo:.1e}, {hi:.1e}]" for u, c, s, p, lo, hi in col)
              + (f"; {len(excess[h])} limit(s), {e[0]:.1f} MW, line {e[1]}, outage {e[2]}" if excess[h] else ""))
        rows.append((h, *(x for c in col for x in c)))
    r = np.array([row[1:] for row in rows])
    print(f"hours above the limit: without action {int((r[:, 3] > EPS).sum())}, verified action {int((r[:, 9] > EPS).sum())}, N-1-secure "
          f"dispatch {int((r[:, 15] > EPS).sum())}; largest risk of the N-1-secure dispatch {r[:, 15].max():.2e}, largest upper end of its "
          f"intervals {r[:, 17].max():.2e}")
    ca, cn = 100 * (tot[1] / tot[0] - 1), 100 * (tot[2] / tot[0] - 1)
    print(f"added energy cost over the day: verified actions {ca:+.3f}%, N-1-secure dispatch {cn:+.3f}% ({cn / ca:.2f} times as much; by hour "
          f"{r[:, 13].min():+.2f}% to {r[:, 13].max():+.2f}%)")
    print(f"unit-hours in operation: {int(r[:, 0].sum())}, {int(r[:, 6].sum())}, {int(r[:, 12].sum())}; single outages with further trips, range "
          f"over the hours: {int(r[:, 2].min())} to {int(r[:, 2].max())}, {int(r[:, 8].min())} to {int(r[:, 8].max())}, {int(r[:, 14].min())} to "
          f"{int(r[:, 14].max())}; hours at which a post-outage limit is exceeded {sum(bool(e) for e in excess)}, by at most {worst:.1f} MW")
    with open(os.path.join(HERE, "tables", "dc_model_studies", "day_n1.dat"), "w") as f:
        f.write("hour u0 c0 s0 p0 lo0 hi0 u1 c1 s1 p1 lo1 hi1 u2 c2 s2 p2 lo2 hi2\n")
        for row in rows:
            f.write(" ".join(f"{x:.6g}" for x in row) + "\n")
    print(f"elapsed {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
