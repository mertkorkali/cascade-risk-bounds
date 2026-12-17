#!/usr/bin/env python3
"""One day from end to end: estimate each hour's cascade risk, choose a preventive action where the model's own dispatch is not verified to
meet the limit, and verify the chosen action on new runs, with one joint statement for the 24 hours (DC cascade model of the IEEE 118-bus
system).

Run:   python3 -I dc_model_studies/actions_day.py [--procs 26] [--stage all|chain|truth|tables] [--quick]
It needs dl/case118.m and the day 3 reference of stratified_sampling_day.py (stage ref). It writes tables/dc_model_studies/day_actions.dat
and prints every number. numpy and scipy only. Stage results are stored in build/day_actions/; --quick runs small sizes of day 2 with other
seeds in build/day_actions_quick/ and writes no table.

Set on December 12, 2026, before any run of this script on day 3 and before any result of stratified_sampling_day.py for day 3 was read. Two
choices were changed after small tests on day 2. Reserve alone left several hours above the limit, so the flow limit was added to the
actions. The first verification used the confidence sequence of stratified_sampling_day.py with a variance declared from 20 pilot repetitions; a
review showed that the pilot misses most of the variance when the watch group holds a tenth or more of an action's risk, so that an
action slightly above the limit could be accepted far too often. The test below declares no variance. After the run of day 3, and before
any of its values was read, only the tables changed: the runs of a verification count every simulated run, also those after its stop, and
the comparison with direct sampling is also stated by hour, since a total depends on the few hours nearest the limit.

Limit. At every hour, Pr(ENS > 1,000 MWh) must stay below EPS = 1e-4, with joint confidence of at least 97.5% over the 24 hours
(DELTA = 0.025).
Action. Preventive redispatch by the hour's DC optimal power flow with two settings: the reserve r that every unit holds, 0.10 (the
model's own rule), 0.14, ..., 0.30 of its capacity, and the largest base-case loading m of any line, 1 (the model's own rule), 0.50, 0.45,
or 0.40 of its rating. (0.10, 1) is no action. Settings with the same dispatch count once. Cost is the energy cost of the dispatch. Most
actions also bring more units into operation, and the model has no start-up or no-load cost, no minimum run time, and no ramp limit,
since every hour is dispatched alone; the units in operation are therefore stated.

Day. Day 3 of stratified_sampling_day.py (summer weekday load profile of the IEEE Reliability Test System, 140% of day 1's solar output),
which no design choice has used.

Chain, for each hour separately. The settings are tried in the order of their costs.
  Estimate, with the stratified design of stratified_sampling_day.py and the hour's and setting's own screen: every family once at the high
  point of net load, the families above 0.2 of the threshold once more at the median, tiers, watch group, and rest, a pilot of 100 runs in each
  nonempty tier, and N_SEARCH = 10,000 main runs, which give an estimate p and its standard error s.
  Selection. After j = 0, 1, 2, or 3 rejected verifications, a setting is skipped unless p (1 + 0.2) + (1 + j) s <= EPS. With this
  margin an action can be chosen at an hour whose risk without one is slightly below EPS.
  Verification, on new runs from the setting's mixture q. For a run in family f, Y = (mu/q) 1{ENS > 1,000 MWh}, set to 0 in the families
  of the rest, so Y lies between 0 and B, the largest weight of a scored or watched family. If the rest holds at most the share chi of
  the risk (declared, 0.001), a risk of at least c implies E[Y] >= m = (1 - chi) c. For each of 1,200 candidates c, a betting test
  multiplies a stake by 1 + b (m - Y) in every run, with b >= 0 set before each block of 100 runs from the earlier ones, b < 1/(B - m). The
  stake then has mean at most 1 if the risk is at least c, and reaches 1/level at any time with probability at most level (Ville's
  inequality), in which case c is rejected for good. The bound is the first candidate above all that remain, and it holds at every
  sample size at once. The setting is accepted as soon as its bound is at most EPS. It is rejected at any failure of a family of the
  rest, which contradicts the declared share, if its mean lies four standard errors above EPS after 50,000 runs, or after 600,000
  runs. Verification j + 1 has the level DELTA/24 2^(-j-1), so all 24 statements hold jointly with probability at least 97.5% if the
  declared share holds. No other declared value is used. After four rejections the hour has no verified setting.
Truth. The risk of the accepted setting from N_TRUTH = 1e7 new direct runs at each hour with an action and from the 2e7 reference runs of
stratified_sampling_day.py at each hour without one, with exact 95% intervals, and the share of it that the rest holds, which checks the declared
share.
Stated: hours without and with action, the settings, the bounds, the true risks before and after, the added energy cost over the day, all
runs and power-flow solutions by stage, and the direct runs whose exact one-sided binomial bounds accept the same settings at the same
confidence, at the mean count of failures and with probability 95%, by hour and over the day.
One realization of the day is run. It shows the steps at work; the error rate rests on the argument above.
Seeds: 20261231 (chain), 20261233 (truth).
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
import dc_cascade_model as c118
import stratified_sampling_day as gd
from stratified_sampling_one_hour import family_index

ELL, EPS, DELTA = 1000.0, 1e-4, 0.025
SETTINGS = [(r, m) for r in (0.10, 0.14, 0.18, 0.22, 0.26, 0.30) for m in (1.0, 0.50, 0.45, 0.40)]
HALF, N_SEARCH, J_MAX = 0.2, 10000, 4
CHI, BLOCK, N_CALL, N_HIGH, N_STOP, BET_MAX = gd.CHI_DECL, 100, 1000, 50000, 600000, 0.9
CAND = np.logspace(-6, -2, 1200)
N_TRUTH, CHUNK = 10 ** 7, 10 ** 5
SEEDS = dict(chain=20261231, truth=20261233)
DAY = 3
PG = None


def _init(pg, day):
    global PG, DAY
    gd._init()
    PG, DAY = pg, day


def dispatches(g):
    """Dispatch and cost of every hour and setting; nan where the dispatch is infeasible."""
    reserve, rating = c118.RESERVE, g.rating
    pg = np.full((24, len(SETTINGS), g.ng), np.nan)
    try:
        for i, (r, m) in enumerate(SETTINGS):
            c118.RESERVE, g.rating = r, m * rating
            for h in range(24):
                try:
                    pg[h, i] = g.dcopf(h)[0]
                except RuntimeError:
                    pass
    finally:
        c118.RESERVE, g.rating = reserve, rating
    return pg, pg @ g.cost


def order_by_cost(pg, cost):
    """Distinct feasible settings of one hour, in the order of their costs (no action first among equals)."""
    out = []
    for i in np.argsort(np.round(cost, 6), kind="stable"):
        if np.isfinite(cost[i]) and not any(np.abs(pg[i] - pg[k]).max() < 1e-6 for k in out):
            out.append(int(i))
    return out


def grid_at(h, i):
    g = gd.G[DAY]
    g.Pg0[h] = PG[h, i]
    return g, float(c118.LAMBDA_H[h])


def run(g, h, lam, fam, rng):
    U = np.empty((len(fam), g.udim))
    U[:, :3] = gd.RE[fam]; U[:, 3:] = rng.standard_normal((len(fam), g.udim - 3))
    r = g.simulate(h, lam, U)
    return r["ens"] > ELL, int((r["ngen"] + 1).sum())


def estimate(h, i, rng, n_main):
    """Own screen, groups, pilot, and estimate of one hour and setting."""
    g, lam = grid_at(h, i)
    NF = len(gd.MU)
    ens, mar, sol = np.zeros((2, NF)), np.zeros(NF), 0
    U = np.zeros((1, g.udim)); hp = g.high_point(h)
    for f in range(NF):
        U[0, :3], U[0, 3:] = gd.RE[f], hp
        g.margin = 0.0
        r = g.simulate(h, lam, U)
        ens[1, f], mar[f] = r["ens"][0], g.margin
        sol += int(r["ngen"][0]) + 1
    g.margin = None
    cand = np.flatnonzero(ens[1] >= gd.KAPPA * ELL)
    if cand.size:
        U = np.zeros((cand.size, g.udim)); U[:, :3] = gd.RE[cand]
        r = g.simulate(h, lam, U)
        ens[0, cand] = r["ens"]; sol += int((r["ngen"] + 1).sum())
    z = np.where(ens[1] >= gd.KAPPA * ELL, ens.max(0), 0.0) / ELL
    T = np.full(NF, gd.REST)
    T[(ens[1] > 0) | (mar >= gd.MARGIN)] = gd.WATCH
    for t, lo in enumerate(gd.TIER_EDGES):
        T[(z >= lo) & (z < (gd.TIER_EDGES[t + 1] if t + 1 < gd.NT else np.inf))] = t
    muG = np.array([gd.MU[T == t].sum() for t in range(gd.NT + 2)])
    x, pilot = np.zeros(gd.NT, int), 0
    for t in range(gd.NT):
        mem = np.flatnonzero(T == t)
        if mem.size:
            hit, s = run(g, h, lam, rng.choice(mem, size=gd.M_PILOT, p=gd.MU[mem] / muG[t]), rng)
            x[t] = hit.sum(); sol += s; pilot += gd.M_PILOT
    Q = gd.group_q(gd.allocation(x, muG), muG)
    q = gd.MU * (Q / np.where(muG > 0, muG, 1.0))[T]
    f = rng.choice(NF, size=n_main, p=q / q.sum())
    hit, s = run(g, h, lam, f, rng)
    Y = gd.MU[f] / q[f] * hit
    return dict(i=i, p=float(Y.mean()), s=float(Y.std(ddof=1) / np.sqrt(n_main)), T=T, q=q,
                runs=NF + int(cand.size) + pilot + n_main, sol=sol + s)


def verify(h, i, T, q, level, rng):
    """Sequential verification of one setting on new runs by betting tests on single runs; only the miss share is declared."""
    g, lam = grid_at(h, i)
    cdf, w, kept = np.cumsum(q), gd.MU / q, T != gd.REST
    B, m, thr = float(w[kept].max()), (1 - CHI) * CAND, np.log(1 / level)
    K, rej, n, sol, rest = np.zeros(CAND.size), np.zeros(CAND.size, bool), 0, 0, 0
    n0, s1, s2 = 2000, 1000 * EPS, 100 * EPS * B                      # a weak start for the two sums, used by the bets only
    up, state = np.inf, None
    while state is None:
        f = np.searchsorted(cdf, rng.random(N_CALL) * cdf[-1], side="right")
        hit, s = run(g, h, lam, f, rng)
        sol += s; rest += int((hit & ~kept[f]).sum())
        for y in (w[f] * (hit & kept[f])).reshape(-1, BLOCK):
            mean = s1 / (n0 + n)
            d, var = m - mean, max(s2 / (n0 + n) - mean ** 2, 1e-300)
            bet = np.clip(d / (var + d ** 2), 0.0, BET_MAX / (B - m))     # set before the runs of this block
            K += np.log1p(bet[:, None] * (m[:, None] - y)).sum(1)
            rej |= K >= thr
            n += BLOCK; s1 += y.sum(); s2 += (y * y).sum()
            last = np.flatnonzero(~rej)
            up = float(CAND[min(last[-1] + 1, CAND.size - 1)]) if last.size else float(CAND[0])
            mean = s1 / (n0 + n)
            state = ("rest" if rest else "accepted" if up <= EPS else
                     "above" if n >= N_HIGH and mean - 4 * np.sqrt(max(s2 / (n0 + n) - mean ** 2, 0.0) / n) > EPS else
                     "no decision" if n >= N_STOP else None)
            if state:
                break
    return dict(i=i, state=state, up=up, n=n, sol=sol, level=level, T=T.astype(np.int8), B=B)


def chain_task(args):
    """One hour: settings in the order of their costs, each estimated and, if it may meet the limit, verified."""
    h, order, seq, n_main = args
    rng, t0 = np.random.default_rng(seq), time.perf_counter()
    est, ver = [], []
    for i in order:
        R = estimate(h, i, rng, n_main)
        est.append({k: R[k] for k in ("i", "p", "s", "runs", "sol")})
        if R["p"] * (1 + HALF) + (1 + len(ver)) * R["s"] > EPS:
            continue
        ver.append(verify(h, i, R["T"], R["q"], DELTA / 24 * 2.0 ** (-len(ver) - 1), rng))
        if ver[-1]["state"] == "accepted" or len(ver) == J_MAX:
            break
    return dict(h=h, est=est, ver=ver, sec=time.perf_counter() - t0)


def truth_task(args):
    h, i, seqs, chunk = args
    g, lam = grid_at(h, i)
    k, gen = np.zeros(len(gd.MU), np.int64), 0                        # failures by family; generations
    for ss in seqs:
        U = np.random.default_rng(ss).standard_normal((chunk, g.udim))
        r = g.simulate(h, lam, U)
        gen += int(r["ngen"].sum())
        k += np.bincount(family_index(U[r["ens"] > ELL], g.nl)[0], minlength=k.size)
    return h, k, len(seqs) * chunk, gen


def direct_runs_to_accept(p, level, prob=None):
    """Direct runs whose exact one-sided upper bound is at most EPS: at the mean count, or with probability prob."""
    def largest_count(n):
        """Largest number of failures in n runs whose bound is at most EPS (-1 if none is)."""
        a, b = -1, int(n * EPS) + 1
        while b - a > 1:
            c = (a + b) // 2
            a, b = (c, b) if stats.beta.isf(level, c + 1, n - c) <= EPS else (a, c)
        return a
    lo, hi = 1e3, 1e12
    for _ in range(100):
        n = np.sqrt(lo * hi)
        if prob is None:
            ok = stats.beta.isf(level, n * p + 1, n * (1 - p)) <= EPS
        else:
            c = largest_count(n)
            ok = c >= 0 and stats.binom.cdf(c, int(n), p) >= prob
        lo, hi = (lo, n) if ok else (n, hi)
    return hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=26)
    ap.add_argument("--stage", default="all", choices=["all", "chain", "truth", "tables"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    quick, stage = args.quick, args.stage
    day, seeds = (2, dict(chain=11, truth=13)) if quick else (3, SEEDS)
    n_main, n_truth = (2000, 2 * 10 ** 5) if quick else (N_SEARCH, N_TRUTH)
    build = os.path.join(HERE, "build", "day_actions" + ("_quick" if quick else ""))
    os.makedirs(build, exist_ok=True)
    T0 = time.time()
    g = gd.DayGrid(day)
    pg, cost = dispatches(g)
    assert np.abs(pg[:, 0] - g.Pg0).max() < 1e-6                      # the first setting is the model's own dispatch
    order = [order_by_cost(pg[h], cost[h]) for h in range(24)]
    print("=" * 100)
    print(f"One day from end to end, day {day}{' (QUICK TEST, other seeds)' if quick else ''}; stage {stage}; limit Pr(ENS > {ELL:.0f} MWh) "
          f"<= {EPS:g} at every hour")
    print(f"distinct feasible settings by hour {[len(o) for o in order]}; added cost of the most expensive one, percent: "
          f"{[round(100 * (float(np.nanmax(cost[h])) / cost[h, 0] - 1), 2) for h in range(24)]}")
    path = {k: os.path.join(build, f"{k}.pkl") for k in ("chain", "truth")}
    with get_context("spawn").Pool(args.procs, initializer=_init, initargs=(pg, day)) as pool:
        if stage in ("all", "chain") and not os.path.exists(path["chain"]):
            sq, t0, res = np.random.SeedSequence(seeds["chain"]).spawn(24), time.time(), {}
            for a in pool.imap_unordered(chain_task, [(h, order[h], sq[h], n_main) for h in range(24)]):
                res[a["h"]] = a
                print(f"  hour {a['h']}: {len(a['est'])} settings estimated, {len(a['ver'])} verified, {a['sec']:.0f} s", flush=True)
            gd.store(path["chain"], res)
            print(f"chain stored, {time.time() - t0:.0f} s", flush=True)
        if stage == "chain":
            return
        res = gd.load(path["chain"])
        acc = {h: (res[h]["ver"][-1] if res[h]["ver"] and res[h]["ver"][-1]["state"] == "accepted" else None) for h in range(24)}
        if stage in ("all", "truth") and not os.path.exists(path["truth"]):
            nf = len(gd.mu_exact(g.nl))                               # number of families
            tr, tasks, t0 = {h: [np.zeros(nf, np.int64), 0, 0] for h in range(24)}, [], time.time()
            for h, s_ in enumerate(np.random.SeedSequence(seeds["truth"]).spawn(24)):
                if acc[h] and acc[h]["i"] != 0:
                    sq = s_.spawn(n_truth // CHUNK)
                    tasks += [(h, acc[h]["i"], sq[k:k + 5], CHUNK) for k in range(0, len(sq), 5)]
            for h, k, n, gen in pool.imap_unordered(truth_task, tasks):
                tr[h][0] += k; tr[h][1] += n; tr[h][2] += gen
            gd.store(path["truth"], tr)
            print(f"direct runs at the accepted settings stored, {time.time() - t0:.0f} s", flush=True)
        if stage == "truth":
            return
    tr = gd.load(path["truth"])
    ref = [gd.load(os.path.join(HERE, "build", "grid_day" + ("_quick" if quick else ""), f"ref_{day}_{h:02d}.pkl")) for h in range(24)]
    j = gd.JL[ELL]
    print("=" * 100)
    print("hour, risk without action, settings estimated, verifications (setting: state, runs), accepted setting (r, m), bound, risk with 95% "
          "interval, failures in the rest, added cost")
    rows, ok_bound, ok_limit, added, n_acted, early = [], 0, 0, 0.0, 0, 0
    by, dirs, on = np.zeros(3, int), {}, pg > 1e-6                    # failures: all, watch group, rest; direct runs; units in operation
    ndir, n95, sdir, s95, ratio = 0.0, 0.0, 0.0, 0.0, []
    made = lambda a: sum(-(-v["n"] // N_CALL) * N_CALL for v in a["ver"])          # simulated runs of an hour's verifications
    total = lambda key, kind: sum(x[key] for a in res.values() for x in a[kind])
    n_est, s_est, n_ver, s_ver = total("runs", "est"), total("sol", "est"), sum(made(a) for a in res.values()), total("sol", "ver")
    for h in range(24):
        k0, n0, a = int(ref[h]["fam_k"][:, j].sum()), ref[h]["n"], acc[h]
        att = "; ".join(f"{SETTINGS[v['i']]}: {v['state']}, {v['n']}" for v in res[h]["ver"])
        head = f"   {h:2d}  {k0 / n0:.3e}  {len(res[h]['est'])}  {att or 'none'}"
        if a is None:
            print(head + "  NO VERIFIED SETTING")
            rows.append((h, k0 / n0) + (float("nan"),) * 7)
            continue
        fam, n, gen = (ref[h]["fam_k"][:, j], n0, ref[h]["gen"]) if a["i"] == 0 else tr[h]
        k, kr = int(fam.sum()), int(fam[a["T"] == gd.REST].sum())
        by += [k, int(fam[a["T"] == gd.WATCH].sum()), kr]
        ci = stats.binomtest(k, int(n)).proportion_ci(confidence_level=0.95, method="exact")
        dc = cost[h, a["i"]] - cost[h, 0]
        added += dc; n_acted += a["i"] != 0; early += a["i"] != 0 and k0 / n0 <= EPS
        ok_bound += k / n <= a["up"]; ok_limit += ci[1] <= EPS
        p_ = max(k / n, 1e-9)
        x, y = direct_runs_to_accept(p_, a["level"]), direct_runs_to_accept(p_, a["level"], 0.95)
        dirs[h] = y
        ndir += x; n95 += y; sdir += x * (1 + gen / n); s95 += y * (1 + gen / n)
        est, ver = res[h]["est"], res[h]["ver"]
        ratio.append([x / made(res[h]), y / made(res[h]), x / (made(res[h]) + sum(e["runs"] for e in est)), y / (made(res[h]) + sum(e["runs"] for e in est)),
                      x * (1 + gen / n) / sum(e["sol"] for e in est + ver), y * (1 + gen / n) / sum(e["sol"] for e in est + ver)])
        rows.append((h, k0 / n0, *SETTINGS[a["i"]], a["up"], k / n, ci[0], ci[1], 100 * dc / cost[h, 0]))
        print(f"{head}  {SETTINGS[a['i']]}, bound {a['up']:.3e}, risk {k / n:.3e} [{ci[0]:.3e}, {ci[1]:.3e}], {kr} of {k}, +{100 * dc / cost[h, 0]:.2f}%")
    n_over = sum(int(ref[h]["fam_k"][:, j].sum()) / ref[h]["n"] > EPS for h in range(24))
    print(f"hours above the limit without action {n_over}; verified at {sum(a is not None for a in acc.values())} of 24 hours, {n_acted} of them with an "
          f"action; risk below its bound at {ok_bound}, upper end of its 95% interval below the limit at {ok_limit}; settings estimated "
          f"{sum(len(a['est']) for a in res.values())}, verifications {sum(len(a['ver']) for a in res.values())}; hours with an action although the risk "
          f"without one is at most the limit {early}")
    print(f"failures of the accepted settings in the direct runs {by[0]}: {100 * by[1] / max(by[0], 1):.1f}% in the watch group, {by[2]} in the rest, whose "
          f"share is at most {stats.beta.ppf(0.95, by[2] + 1, max(by[0] - by[2], 1)):.2e} (one-sided 95%, pooled over the hours; declared {CHI})")
    print(f"units in operation without and with the action: "
          f"{ {h: (int(on[h, 0].sum()), int(on[h, a['i']].sum())) for h, a in acc.items() if a and a['i']} }")
    ok = [h for h in range(24) if acc[h]]
    print(f"added energy cost over the {len(ok)} hours with a verified setting {100 * added / cost[ok, 0].sum():.3f}%; largest at one hour "
          f"{max(r[-1] for r in rows if r[-1] == r[-1]):.2f}%")
    print(f"runs: estimates {n_est:.3e}, verifications {n_ver:.3e}, together {n_est + n_ver:.3e}; power-flow solutions {s_est:.3e}, {s_ver:.3e}, together "
          f"{s_est + s_ver:.3e}; {sum(a['sec'] for a in res.values()) / 3600:.2f} core-hours on a busy machine")
    print(f"direct runs whose exact bounds accept the same settings: {n95:.3e} with probability 95% ({n95 / max(n_ver, 1):.1f} times the verification runs, "
          f"{n95 / (n_est + n_ver):.1f} times all runs; in solutions {s95 / max(s_ver, 1):.1f} and {s95 / (s_est + s_ver):.1f}); {ndir:.3e} at the mean count "
          f"({ndir / max(n_ver, 1):.1f} and {ndir / (n_est + n_ver):.1f}; in solutions {sdir / max(s_ver, 1):.1f} and {sdir / (s_est + s_ver):.1f}); hour "
          f"{max(dirs, key=dirs.get)} alone needs {100 * max(dirs.values()) / n95:.0f}% of the first number")
    q = np.array(ratio)
    for name, c in (("the runs of the hour's verifications", 0), ("all runs of the hour", 2), ("all power-flow solutions of the hour", 4)):
        print(f"direct runs by hour over {name}: median {np.median(q[:, c + 1]):.2f}, smallest {q[:, c + 1].min():.2f}, largest {q[:, c + 1].max():.2f} with "
              f"probability 95%; {np.median(q[:, c]):.2f}, {q[:, c].min():.2f}, {q[:, c].max():.2f} at the mean count")
    if not quick:
        gd.write_table(os.path.join(gd.PGF, "day_actions.dat"), ["h", "risk_before", "reserve", "flow_limit", "bound", "risk_after", "risk_lo",
                       "risk_hi", "added_cost_pct"], rows)
    print(f"elapsed {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
