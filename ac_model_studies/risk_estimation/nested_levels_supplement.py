#!/usr/bin/env python3
"""Additional evaluation of nested_levels.py: the estimator and the missed share seen separately (IEEE 118-bus system, AC cascade model, days 3 and 4).

Run:   python3 -I ac_model_studies/risk_estimation/nested_levels_supplement.py   (after all stages of nested_levels.py and, for part 2, nested_levels_reference.py)
Part 5 also needs the stored stages of n1_dispatch_with_risk_limit.py for days 3 and 4. numpy and scipy only.

Why. The estimates of nested_levels.py leave out the failures with a score of at most 0.001, since no accurate run is made there. Rule A of that script compares them with all
direct failures, so a missed share of a few percent already leads to "a difference is found", although every other part of the estimator may be right. This script
separates both effects. It makes no new run and changes nothing in the outcome by the rules of nested_levels.py, which stays the main result.

Known before this script was stored. The estimates at hours 0 to 11 of day 3 and the scores of the direct failures at these hours, where the score missed 0.1% of the failures
without action, 9% to 10% for three schedules, 23% for the one with the lowest risk, and up to half at single hours. Nothing was known about hours 12 to 23 of
day 3 or about day 4. A reader of the program proposed this comparison.

Method
1. For the 12 pairs of a day and a schedule, the sum of the 24 estimates is compared with the direct failures whose score exceeds 0.001, from the same direct runs as in
   nested_levels.py. "The estimator agrees" if the sum of the 12 squared z-values has a chi-square probability above 1%.
2. The same for the six pairs with 2,000,000 new direct runs an hour.
3. Missed share by schedule and by hour with exact 95% intervals: number of hours with at least 10 failures at which more than 10% were missed, and at which the whole interval lies
   above 10%.
4. Slope of the accurate runs for a 10% coefficient of variation on one over the risk with and without the 4,500 runs of the screening (2,000 resamples of the 48 hours
   of both days, so that the six schedules of an hour stay together), and the increase of the number of levels for a risk ten times smaller.
5. Added after all results and a second calculation with separate code were known (20,000 resamples). It repeats the numbers of this second calculation that qualify the main
   result, with the same random numbers, and adds what nested_levels.py leaves out.
   - Slope with blocks of three hours resampled together. Slope of the mean number of accurate runs instead of its mean logarithm (quasi-likelihood with a logarithmic
     link and a standard deviation proportional to the mean, unbiased squared coefficients of variation, hours resampled).
   - Ratios of direct sampling to the levels with 95% intervals for every class of the risk and for all risks together, and the missed failures by class and by day. The ratios and
     the missed share with whole hours resampled, since the six schedules of an hour share their loads and the missed failures lie at a few hours. The ratios with direct runs
     that follow from a risk with the missed failures, since the estimates leave them out.
   - All accurate runs behind the two scores. nested_levels.py counts the 1,514,688 runs whose losses enter a fit or a feature. 71,440 further runs helped to choose the inputs of
     other training runs (nested_levels_training.py). Runs that only served to choose settings are in neither number. Among them is one run of every family at the forecast of
     the 240 training schedules, from which the number of 1,500 screened families was taken.
   - The rehearsal for the verified actions against the direct runs up to the decisions of n1_dispatch_with_risk_limit.py, also in processor time.
   - The hours at which the limit was shown although a declared value does not hold there, and the missed share at the risks between half and twice the limit.
   - The missed failures that contain a branch whose outage alone never failed in the training (if the stored runs of nested_levels_training.py exist).
Seeds: 20261705 (resamples of part 4), 918273 (part 5, with a 1 added for the lines with whole hours).
"""
import os, sys, io, contextlib
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import nested_levels as X                                              # before numpy, since it sets the number of threads
import numpy as np
from scipy import stats
import dc_cascade_model as c118
gd = X.gd
N_MORE, N_BOOT = 50505 + 20935, 20000                                  # part 5: further accurate runs behind the scores; resamples
N_SETTING = 240 * X.NF                                                 # one accurate run of every family at the forecast of the 240 training schedules; 50,505 of them are in N_MORE


def load(days, name="day{}"):
    """Estimates, direct counts, and scores of all cases."""
    C = {}
    for d in days:
        pre, ref = gd.load(X.build(name.format(d), "screening.pkl")), gd.load(X.build(name.format(d), "direct.pkl"))
        for c in pre:
            r = gd.load(X.build(name.format(d), f"{c[2]}_{c[1]}.pkl")); p = np.array([a["p"] for a in r]); s = np.asarray(ref[c]["score"]["second"])
            C[c] = dict(m=p.mean(), v=p.var(ddof=1), J=len(p), runs=np.mean([a["runs"] for a in r]), pre=pre[c]["runs"], levels=np.mean([len(a["T"]) for a in r]),
                        n=ref[c]["n"], k=len(s), low=int((s <= X.S_LOW).sum()))
    return C


def agree(C, pairs, text):
    z = []; print(text)
    for d, k in pairs:
        g = [x for c, x in C.items() if c[0] == d and c[2] == k]
        e = sum(x["m"] for x in g); f = sum((x["k"] - x["low"]) / x["n"] for x in g); a = sum(x["k"] / x["n"] for x in g)
        se = np.sqrt(sum(x["v"] / x["J"] for x in g) + sum(max(x["k"] - x["low"], 1) / x["n"] ** 2 for x in g)); z.append((e - f) / se)
        print(f"   day {d} {X.NAMES[k]:<52} estimate {e/len(g):.3e}; direct, score above the limit {f/len(g):.3e}, ratio {e/f:.3f} (standard error {se/f:.3f}), "
              f"z {z[-1]:+.2f}; all direct failures {a/len(g):.3e}, ratio {e/a:.3f}")
    q = float(np.square(z).sum()); p = float(stats.chi2.sf(q, len(z)))
    print(f"   chi-square {q:.1f} with {len(z)} degrees of freedom, p = {p:.4f}; OUTCOME (1% level): "
          f"{'the estimator agrees' if p > 0.01 else 'a difference is found'} above the score limit")


def shares(C, text, least=10):
    print(text)
    for k in [k for k in X.KINDS if any(c[2] == k for c in C)] + [None]:
        g = {c: x for c, x in C.items() if k is None or c[2] == k}; a, b = sum(x["low"] for x in g.values()), sum(x["k"] for x in g.values()); l = X.exact(a, b)
        big = {c: x for c, x in g.items() if x["k"] >= least}; over = [c for c, x in big.items() if x["low"] > X.CHI * x["k"]]
        sure = [c for c in over if X.exact(big[c]["low"], big[c]["k"])[0] > X.CHI]
        top = sorted(over, key=lambda c: -big[c]["low"] / big[c]["k"])[:6]; w = sum(x["low"] / x["n"] for x in g.values()) / sum(x["k"] / x["n"] for x in g.values())
        print(f"   {X.NAMES[k] if k is not None else 'all schedules':<52} {a} of {b}, {100*a/max(b,1):.1f}% [{100*l[0]:.1f}, {100*l[1]:.1f}] (of the risk {100*w:.1f}%); "
              f"hours with at least {least} failures {len(big)}, of them above {100*X.CHI:.0f}% {len(over)}, whole interval above {len(sure)}"
              + ("; largest " + ", ".join(f"{c[1]} h of day {c[0]}{'' if k is not None else ' ' + str(c[2])} {big[c]['low']}/{big[c]['k']}" for c in top) if top else ""))


def effort(C, seed=20261705):
    cases = sorted(C, key=str); hours = sorted({c[:2] for c in cases}); rng = np.random.default_rng(seed)
    x = {c: np.log10(1 / C[c]["m"]) for c in cases}; own = {c: C[c]["v"] / C[c]["m"] ** 2 * C[c]["runs"] / 0.01 for c in cases}
    by = {h: [c for c in cases if c[:2] == h] for h in hours}; slope = lambda g, y: np.polyfit([x[c] for c in g], [y[c] for c in g], 1)[0]
    for text, y in (("accurate runs with the screening", {c: np.log10(own[c] + C[c]["pre"]) for c in cases}), ("accurate runs without the screening", {c: np.log10(own[c]) for c in cases}),
                    ("number of levels", {c: C[c]["levels"] for c in cases})):
        b = [slope([c for i in rng.integers(0, len(hours), len(hours)) for c in by[hours[i]]], y) for _ in range(2000)]; l = np.quantile(b, [0.025, 0.975])
        what = "more levels for a risk ten times smaller" if "levels" in text else "slope of the logarithms (direct sampling 1)"
        print(f"   {text:<38} {slope(cases, y):.3f} [{l[0]:.3f}, {l[1]:.3f}] {what}")
    for lo, hi in ((1e-3, 1), (1e-4, 1e-3), (1e-5, 1e-4), (0, 1e-5)):
        g = [c for c in cases if lo <= C[c]["m"] < hi]
        if g: print(f"   risks {lo:g} to {hi:g}: {len(g)} risks, accurate runs for 10%: {np.mean([own[c] for c in g]):.0f} on average (median {np.median([own[c] for c in g]):.0f}) and "
                    f"{np.mean([C[c]['pre'] for c in g]):.0f} of the screening, {np.mean([C[c]['levels'] for c in g]):.1f} levels")


# ------------------------------------------------------------------ part 5, added after the results
def slope(x, y, w):
    """Slope of the least-squares line for every row of weights w."""
    s = w.sum(1); mx, my = w @ x / s, w @ y / s; return (w @ (x * y) / s - mx * my) / (w @ (x * x) / s - mx * mx)


def slope_of_mean(x, n, w):
    """Slope of log10 E[n] on x for every row of weights w. The relative residuals n / fit - 1 have the mean zero and no correlation with x."""
    s = w.sum(1); xm = w @ x / s; sxx = w @ (x * x) / s - xm ** 2; a, b = np.log(w @ n / s), np.zeros(len(w))
    for _ in range(100):
        e = w * (n / np.exp(np.clip(a[:, None] + b[:, None] * (x - xm[:, None]), -60, 60)) - 1); da = e.sum(1) / s; db = ((e * x).sum(1) / s - da * xm) / sxx
        a += np.clip(da, -1, 1); b += np.clip(db, -1, 1)
        if max(np.abs(da).max(), np.abs(db).max()) < 1e-5: break
    return b / np.log(10)


def added(days):
    """Part 5. C: the numbers of nested_levels.tables for every case, in the order day, schedule, hour."""
    with contextlib.redirect_stdout(io.StringIO()): C = X.tables(days, write=False)
    cases = sorted(C, key=lambda c: (c[0], X.code(c[2]), c[1])); u = [C[c] for c in cases]; g = lambda f: np.array([f(a) for a in u], float); rng = np.random.default_rng(918273)
    low, fails = g(lambda a: a["low"]).astype(int), g(lambda a: a["k"]).astype(int)
    m, need, direct, work, time_ = g(lambda a: a["m"]), g(lambda a: a["need"]), g(lambda a: a["direct"]), g(lambda a: a["work"]), g(lambda a: a["direct"] * a["direct_sec"])

    def resamples(label): i = np.unique(label, return_inverse=True)[1]; n = i.max() + 1; return rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT)[:, i].astype(float)
    show = lambda v, s, f: f"{v:{f}} [{np.quantile(s, 0.025):{f}}, {np.quantile(s, 0.975):{f}}]"; x, one = -np.log10(m), np.ones((1, len(u)))
    _, hours, blocks = resamples(np.arange(len(u))), resamples([24 * c[0] + c[1] for c in cases]), resamples([24 * c[0] + c[1] // 3 for c in cases])
    for j in (10, 20): rng.integers(0, 4320, (400, 144, j))           # random numbers of a step of the second calculation that is not repeated here
    print("5. Added after the results were known"); y = np.log10(need); own = g(lambda a: a["v"] / max(a["m"] ** 2 - a["v"] / a["J"], 0.1 * a["m"] ** 2) / 0.01 * a["runs"].mean() + a["pre"]["runs"])
    print(f"   accurate runs for 10%, slope of the logarithms, blocks of three hours resampled together: {show(slope(x, y, one)[0], slope(x, y, blocks), '.3f')}")
    print(f"   the same, slope of the mean number instead of the mean logarithm, hours resampled: {show(slope_of_mean(x, own, one)[0], slope_of_mean(x, own, hours), '.3f')}")
    print(f"   screening: median {100*np.median(X.N_AC * (1 + X.N_BAD) / need):.0f}% of the accurate runs for 10%, {100*X.N_AC*(1 + X.N_BAD)*len(u)/need.sum():.0f}% of all; "
          f"one estimate already has a coefficient of variation below 10% at {int((g(lambda a: a['cv2']) < 0.01).sum())} of {len(u)} risks")
    for lo, hi in ((1e-3, 1), (1e-4, 1e-3), (1e-5, 1e-4), (0, 1e-5), (0, 1)):
        i = (m >= lo) & (m < hi); w = resamples(np.arange(i.sum())); r = lambda a, b: (a[i].sum() / b[i].sum(), w @ a[i] / (w @ b[i]))
        print(f"   risks {lo:g} to {hi:g}: {i.sum()} risks, accurate runs for 10% {need[i].mean():,.0f} against {direct[i].mean():.3g} direct ones, ratio {show(*r(direct, need), '.0f')}; "
              f"processor time {work[i].mean():.0f} s against {time_[i].mean():.0f} s, ratio {show(*r(time_, work), '.1f')}; direct failures missed {low[i].sum()} of {fails[i].sum()}, "
              f"{100*low[i].sum()/fails[i].sum():.1f}% [{100*X.exact(low[i].sum(), fails[i].sum())[0]:.1f}, {100*X.exact(low[i].sum(), fails[i].sum())[1]:.1f}]")
    i = [np.array([c[0] == d for c in cases]) for d in days]
    print("   direct failures missed by day: " + ", ".join(f"day {d} {low[j].sum()} of {fails[j].sum()}, {100*low[j].sum()/fails[j].sum():.1f}%" for d, j in zip(days, i)))
    q, r = np.unique([24 * c[0] + c[1] for c in cases], return_inverse=True); b = np.random.default_rng([918273, 1]).multinomial(len(q), np.full(len(q), 1 / len(q)), size=N_BOOT)[:, r]
    sch = np.array([X.code(c[2]) for c in cases]); risks = [(0, 1), (1e-3, 1), (1e-4, 1e-3), (1e-5, 1e-4), (0, 1e-5)]
    print("   ratio of the accurate runs with whole hours resampled: " + "; ".join(f"risks {lo:g} to {hi:g} {show(direct[i].sum()/need[i].sum(), (b[:, i] @ direct[i]) / np.maximum(b[:, i] @ need[i], 1), '.0f')}"
          for lo, hi in risks for i in [(m >= lo) & (m < hi)]))
    full = 100 * ((1 - low / np.maximum(fails, 1)) / m - 1)
    print("   the same ratio if the direct runs follow from the estimate and the missed share of the hour: " + "; ".join(
          f"risks {lo:g} to {hi:g} {full[i].sum()/need[i].sum():.0f}" for lo, hi in risks for i in [(m >= lo) & (m < hi)]))
    part = lambda i: show(100 * low[i].sum() / fails[i].sum(), 100 * (b[:, i] @ low[i]) / np.maximum(b[:, i] @ fails[i], 1), ".1f") + "%"
    print(f"   the same share with whole hours resampled (the exact intervals treat the failures as independent): all {part(m > 0)}; " + "; ".join(f"{X.NAMES[k]} {part(sch == X.code(k))}" for k in X.KINDS)
          + "; " + "; ".join(f"risks {lo:g} to {hi:g} {part((m >= lo) & (m < hi))}" for lo, hi in risks[1:]))
    print(f"   accurate runs behind the scores: {X.N_TRAIN:,} in fits and features and {N_MORE:,} that only chose inputs, together {X.N_TRAIN + N_MORE:,}; counted once for all {len(u)} risks, "
          f"direct sampling needs {direct.sum()/(need.sum() + X.N_TRAIN + N_MORE):.0f} times the accurate runs, and {direct.sum()/(need.sum() + X.N_TRAIN + N_MORE - 50505 + N_SETTING):.0f} times with all "
          f"{N_SETTING:,} runs at the forecast, most of which only served to choose a setting")
    ms = lambda f: 1e3 * np.mean([f(a) for a in u]); by = [1e3 * np.mean([C[c]["direct_sec"] for c in cases if (c[0], c[2]) == q]) for q in sorted({(c[0], c[2]) for c in cases}, key=str)]
    print(f"   processor time of one accurate run: {ms(lambda a: a['sec'][:, 1].sum() / a['runs'].sum()):.1f} ms in the estimates, {ms(lambda a: a['pre']['sec'][1] / a['pre']['runs']):.1f} ms in the "
          f"screening, and {min(by):.1f} to {max(by):.1f} ms in the direct runs of the earlier studies (means of a day and a schedule)")
    use = {c: X.verification(C[c]["p"]) for c in cases}; shown = [c for c in cases if use[c]]; act = [c for c in shown if c[2] == "act"]; runs, sec, same = {}, {}, set()
    for d in days:
        for h in range(24):
            ver = gd.load(os.path.join(HERE, "build", "day_ac_n1_risk" + X.D.NAME[d], f"hour{h}.pkl"))["ver"]; runs[d, h] = sum(v["n"] for v in ver)
            sec[d, h] = sum(v["n"] * v["runs"]["sec"] / v["runs"]["n"] for v in ver)
            if ver[-1]["state"] == "accepted": same.add((d, h))
    mean = lambda f: np.mean([f(c) for c in act]); up = lambda c: C[c]["sec"][:use[c]].sum() + sum(C[c]["pre"]["sec"])
    print(f"   verified actions: limit shown at {len(act)} hours, with direct runs at {len(same)} ({'the same' if same == {c[:2] for c in act} else 'not the same'}); on average "
          f"{mean(lambda c: C[c]['runs'][:use[c]].sum() + C[c]['pre']['runs']):,.0f} accurate runs and {mean(up):.0f} s against {mean(lambda c: runs[c[:2]]):,.0f} direct runs and {mean(lambda c: sec[c[:2]]):.0f} s; direct runs up to the "
          f"decisions at all {len(runs)} hours " + " and ".join(f"{sum(n for q, n in runs.items() if q[0] == d):,}" for d in days) + f", {sum(runs.values())/len(runs):,.0f} an hour")
    off = [c for c in shown if X.exact(C[c]["low"], C[c]["k"])[0] > X.CHI]
    print(f"   limit shown at {len(shown)} hours; the estimated relative variance lies above the declared {X.V} at {sum(C[c]['cv2'] > X.V for c in shown)} of them and the missed share above the declared "
          f"{100*X.CHI:.0f}% (95% interval) at {len(off)}: " + ", ".join(f"{c[1]} h of day {c[0]} {c[2]} {C[c]['low']}/{C[c]['k']} (direct risk {C[c]['K']/C[c]['M']:.1e})" for c in off))
    near = [C[c] for c in cases if X.EPS / 2 <= C[c]["K"] / C[c]["M"] <= 2 * X.EPS]; a, b = sum(q["low"] for q in near), sum(q["k"] for q in near); l = X.exact(a, b)
    print(f"   missed share at the {len(near)} risks whose direct value lies between half and twice the limit: {a} of {b}, {100*a/b:.1f}% [{100*l[0]:.1f}, {100*l[1]:.1f}], above "
          f"{100*X.CHI:.0f}% (95% interval) at {sum(X.exact(q['low'], q['k'])[0] > X.CHI for q in near)} of them")


def cause(days):
    """Part 5, the missed failures and the training. Branches whose outage alone failed in no AC run of nested_levels_training.py, and the failures with such a
    branch whose outage alone fails at the same hour and schedule of a test day."""
    rounds, pre = [X.build("training", f"round_{j}.pkl") for j in range(4)], X.build("training", "screening.pkl"); failed, runs = np.zeros(X.NB, bool), np.zeros(X.NB, int)
    if not all(map(os.path.exists, rounds + [pre])): print("   missed failures and training runs: the stored runs of nested_levels_training.py do not exist"); return
    for a in [a for f in rounds for a in gd.load(f)]:
        i = X.SIZE[a["fam"]] == 1; b = X.B1[a["fam"][i]]; runs += np.bincount(b, minlength=X.NB); failed[b[a["loss"][i] > X.ELL]] = True
    for q in gd.load(pre).values(): a = q["ac"][X.SIZE == 1]; failed[X.B1[X.SIZE == 1][(a > np.log1p(X.ELL)).any(1)]] = True
    buses = c118.parse_matpower(os.path.join(HERE, "dl", "case118.m"))["branch"][:, :2].astype(int); n, none, who, has = np.zeros((2, 2), int), 0, np.zeros(X.NB, int), []
    for d in days:
        for r in gd.load(X.build(f"day{d}", "direct.pkl")).values():
            f = r["fam"].astype(int); low = np.asarray(r["score"]["second"]) <= X.S_LOW; new = np.zeros(X.NB + 1, bool); new[X.B1[f[X.SIZE[f] == 1]]] = True; new[:X.NB] &= ~failed; new[X.NB] = False
            u = new[X.BR[f]]; i = u.any(1); none += int((X.SIZE[f] == 0).sum())
            for j in (0, 1): n[j] += [(i & (low == j)).sum(), (low == j).sum()]
            who += np.bincount(X.BR[f[low]][u[low]], minlength=X.NB); has.append(X.BR[f[low]])
    top = np.argsort(-who, kind="stable")[:3]; has = np.concatenate(has)
    print(f"   the outage of {int((~failed).sum())} of the {X.NB} branches alone led to no failure in the AC runs of the training and its screenings; {n[1, 0]} of the {n[1, 1]} missed failures contain such a branch whose "
          f"outage alone fails at the same hour and schedule, against {n[0, 0]} of the {n[0, 1]} others")
    print("   most frequent of these branches in the missed failures: " + ", ".join(f"{buses[b, 0]}-{buses[b, 1]} in {(has == b).any(1).sum()} ({runs[b]:,} training runs with this outage alone)" for b in top)
          + f", at least one of the three in {np.isin(has, top).any(1).sum()}; direct failures without an initiating outage: {none} of {n[:, 1].sum()}")


def main(days=(3, 4), name="day{}", new=("S", "F", "act")):
    C = load(days, name); pairs = [(d, k) for d in days for k in X.KINDS if any(c[0] == d and c[2] == k for c in C)]
    agree(C, pairs, "1. Estimates against the direct failures with a score above the limit"); R = {}
    for d in days:
        for k in new:
            p = X.build(name.format(d), f"reference_{k}.pkl")
            if os.path.exists(p):
                for c, r in gd.load(p).items(): s = np.asarray(r["score"]["second"]); R[c] = {**C[c], "n": r["n"], "k": len(s), "low": int((s <= X.S_LOW).sum())}
    if R: agree(R, [(d, k) for d in days for k in new if any(c[0] == d and c[2] == k for c in R)], "2. The same with the new direct runs")
    shares(C, "3. Failures with a score of at most the limit, by schedule and hour, direct runs of nested_levels.py")
    if R: shares(R, "   the same with the new direct runs")
    print("4. Effort"); effort(C); added(days); cause(days)


if __name__ == "__main__":
    main()
