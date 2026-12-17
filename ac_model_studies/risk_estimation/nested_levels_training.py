#!/usr/bin/env python3
"""Training of the two scores of nested_levels.py on days 1 and 2 (IEEE 118-bus system, AC cascade model).

Run:   python3 -I ac_model_studies/risk_estimation/nested_levels_training.py [--procs 24] [--day1]
It needs dl/case118.m, the classifier trained_score_small_set.npz, and the stage dispatch of n1_dispatch_double_outages.py for days 1 and 2 with the
stored stages that it uses. Every step is stored in build/nested_levels/training/, and a stored step is not repeated. At the end, the trees of the new
scores are compared with those of the stored scores in cascade_models/, which nested_levels.py reads (its option --models names another folder). --day1
fits the second score to the runs of day 1 alone, for the design test on day 2. numpy, scipy, and scikit-learn 1.2 for the fits
(HistGradientBoostingClassifier).

Aim. One score for many schedules, the predicted probability that an input (initiating outages and forecast errors) loses more than 500 MWh in the AC
model by the larger loss of the two collapse rules. The classifiers of random_accurate_runs.py and random_accurate_runs_small_set.py were trained on the
schedule without action alone. Here, the training runs come from 240 schedules, that is, from every hour of days 1 and 2 for least-cost dispatch, AC
N-1 secure dispatch, and dispatch with limits after pairs of outages at a common bus (B) and after all pairs at the forecast (F) and at three net-load
levels (S). The verified actions are no part of the training.

Steps. The AC runs of a step are chosen with the score of the step before it. A choice by the input alone changes the precision of a fit and not its aim,
so no run has a weight.
1. Round 0, the schedule without action and N-1 dispatch of day 1 and the five schedules of day 2. At each schedule, one AC run of every single branch,
   120 of random pairs, 10 without an outage, all with random forecast errors, and 60 at each of up to five nested levels of the score of
   random_accurate_runs_small_set.py (1,500 particles, 3 sweeps, level probability 0.1, until the mean score is above 0.6). Fit of a first classifier.
2. Round 1, the same with this classifier for the five schedules of day 2.
3. First score, fitted to rounds 0 and 1. It has 29 features, 24 of the fast DC model and five of the outages.
4. Round 2, the same with the first score for all 240 schedules.
5. AC runs at the forecast. The first score ranks all 17,392 families of initiating outages by its mean over a few errors, and the 1,500 first ones of
   every schedule get one AC run without forecast errors. The loss is a further feature of an early form of the second score, fitted to rounds 0 to 2.
6. Round 3 for all 240 schedules, with 120 AC runs at each of up to eight levels of this early form (2,000 particles, 3 sweeps). The families come from
   0.3 mu + 0.7 c mu (mean score)^0.25, and up to half of the runs of a level take every family once.
7. Screening of the 240 schedules as in nested_levels.py, with 4,500 AC runs each.
8. Second score, fitted to rounds 0 to 3 with the 29 features and five features from the screening.
Every score is the mean of three classifiers. For the first score, the second and the third one are fitted to runs drawn with replacement. For the second
score, the three differ in the random tenth of the runs that decides when a fit ends.

AC runs behind the scores. The fits use 434,688 runs, and the features of the second score use 1,080,000 of the screening. Two further groups only helped
to choose the inputs of other training runs, 50,505 runs of step 5 that the screening does not repeat, and the 20,935 runs behind the score of round 0.
Together these are 1,586,128 runs. Runs that only served to choose settings are not counted. Among them are 4,174,080 runs of all families at the forecast,
from which the number 1,500 of step 5 was taken.

Known before. Days 1 and 2 served for the design, so all their results were known. No input or result of days 3 and 4 was used here. In the design test,
the second score was fitted to the runs of day 1 alone, but the first score to runs of both days.
Limits. The second score depends on the failures that occur on days 1 and 2. An outage that was harmless there can get a score near zero on another day
although it fails (docs/RESULTS.md).
Seeds: 4242 with the round, the day, the hour, and the schedule (rounds 0 to 2), 909 (errors of step 5), 4343 (round 3), 20261700 (screening), 0 to 2 (fits).
"""
import os, sys, time, argparse, shutil
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import nested_levels as X                                              # before numpy, since it sets the number of threads
import numpy as np
from multiprocessing import get_context
gd, R, NF, SIZE = X.gd, X.R, X.NF, X.SIZE

OLD = os.path.join(HERE, "cascade_models", "trained_score_small_set.npz")
N_OLD, N_OUT = 20935, len(R.FEATURES)                                 # AC runs behind this classifier, number of the features that it uses
N_PART, N_LEVEL, N_PER = 1500, 5, 60                                  # rounds 0 to 2: particles, levels, AC runs of a level
N_PART3, N_LEVEL3, N_PER3 = 2000, 8, 120                              # round 3
FIRST = dict(max_iter=350, learning_rate=0.06, max_leaf_nodes=24, min_samples_leaf=20, l2_regularization=2.0, max_bins=255, early_stopping=False)
SECOND = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, max_bins=255, early_stopping=True,
              validation_fraction=0.1, n_iter_no_change=25)
letters = lambda k: sum(map(ord, str(k)))                             # number of a schedule in the seeds
path = lambda *n: X.build("training", *n)


# ------------------------------------------------------------------ choice of the inputs
def _init(sched, score, model, forecast):
    """score: function of the features, the families, and the case that gives the scores (None: not needed); model: the classifiers that it uses."""
    global MODEL, FORECAST
    X._init([1, 2], sched, (model, None), {}); MODEL, FORECAST = model, forecast
    if score: X.score = lambda d, h, k, fam, E: score(X.features(d, h, k, fam, E), fam, (d, h, k))


def by_old(Y, fam, c): return R.predict(MODEL, Y[:, :N_OUT], X.ELL)
def by_first(Y, fam, c): return X.predict(MODEL, Y)
def by_early(Y, fam, c): return X.predict(MODEL, np.concatenate([Y, FORECAST[c]["ac"][fam][:, None]], 1))


def runs(c, fam, E, t0):
    """AC runs of the chosen inputs with their features."""
    fam, E = np.concatenate(fam), np.concatenate(E); Y = X.features(*c, fam, E); t1 = time.process_time(); loss, two = X.accurate(*c, fam, E)
    return dict(case=c, fam=fam, E=E, X=Y, loss=loss, two=two, sec=(t1 - t0, time.process_time() - t1))


def early_round(a):
    """Rounds 0 to 2 for one case c = (day, hour, schedule)."""
    c, number = a; t0 = time.process_time(); rng = np.random.default_rng([4242, number, c[0], c[1], letters(c[2])]); dim = X.dimension(c[0]); fam, E = [], []
    normal = lambda n: rng.standard_normal((n, dim)).astype(np.float32)
    def add(f, e): fam.append(f); E.append(e)
    f = np.arange(1, 1 + X.NB); add(f, normal(f.size)); f = rng.integers(1 + X.NB, NF, 120); add(f, normal(120)); add(np.zeros(10, int), normal(10))
    f = rng.choice(NF, size=N_PART, p=R.W.mu / R.W.mu.sum()); e = normal(N_PART); s = X.score(*c, f, e)
    for _ in range(N_LEVEL):
        t = np.quantile(s, 0.9); up = np.flatnonzero(s > t)
        if up.size < 2: break
        i = rng.permutation(up)[np.arange(N_PART) % up.size]; f, e, s = f[i], e[i], s[i]
        for _ in range(3):
            g, F, q = X.local(rng, f, e); go = np.flatnonzero(rng.random(N_PART) < q); new = X.score(*c, g[go], F[go]); ok = new > t; i = go[ok]
            f[i], e[i], s[i] = g[i], F[i], new[ok]
        i = rng.choice(N_PART, N_PER, replace=False); add(f[i], e[i])
        if s.mean() > 0.6: break
    return runs(c, fam, E, t0)


def few_errors(c):
    """The families with at most one outage and then all pairs, each family with the same few errors, and their features."""
    rng = np.random.default_rng([909, c[0], c[1], letters(c[2])]); dim = X.dimension(c[0])
    for group, K in ((np.flatnonzero(SIZE < 2), X.K1), (np.flatnonzero(SIZE == 2), X.K2)):
        E = np.concatenate([np.zeros((1, dim)), X.WIDE * rng.standard_normal((K - 1, dim))]).astype(np.float32); f = np.repeat(group, K)
        yield group, K, f, X.features(*c, f, np.tile(E, (group.size, 1)))


def at_forecast(c):
    """Step 5: log(1 + loss) of one AC run at the forecast for the 1,500 families with the largest mean first score."""
    t0 = time.process_time(); m, ac = np.zeros(NF), np.full(NF, np.nan, np.float32)
    for group, K, f, Y in few_errors(c): m[group] = by_first(Y, f, c).reshape(-1, K).mean(1)
    top = np.argsort(-m, kind="stable")[:X.N_AC]; t1 = time.process_time(); loss, _ = X.accurate(*c, top, np.zeros((X.N_AC, X.dimension(c[0])), np.float32))
    ac[top] = np.log1p(loss.astype(np.float32).astype(float)); return c, dict(ac=ac, sec=(t1 - t0, time.process_time() - t1))


def last_round(c):
    """Round 3 for one case."""
    t0 = time.process_time(); m = np.zeros(NF); mu = R.W.mu / R.W.mu.sum(); n = N_PART3; fam, E = [], []
    for group, K, f, Y in few_errors(c): m[group] = by_early(Y, f, c).reshape(-1, K).mean(1)
    g = mu * (m + 1e-6) ** 0.25; nu = 0.3 * mu + 0.7 * g / g.sum(); w = mu / nu; rng = np.random.default_rng([4343, 3, c[0], c[1], letters(c[2])])

    def add(x):                                                       # up to half of the runs with one input of every family, the others at random
        i = rng.permutation(len(x[0])); u = i[np.unique(x[0][i], return_index=True)[1]]; u = rng.permutation(u)[:N_PER3 // 2]
        v = np.concatenate([u, i[:N_PER3 - u.size]]); fam.append(x[0][v]); E.append(x[1][v])
    f = X.systematic(rng, nu, 3 * n); e = rng.standard_normal((3 * n, X.dimension(c[0]))).astype(np.float32); x = (f, e, X.score(*c, f, e)); add(x)
    while x[2].mean() < 0.6 and len(fam) < N_LEVEL3:
        t = float(np.quantile(x[2], 0.9)); u = x[2] > t
        if u.sum() < 20: break
        x, _, _ = X.level(rng, c, x, t, 3, n, X.Proposals(x[0][u], nu), w, False); add(x)
    return runs(c, fam, E, t0)


# ------------------------------------------------------------------ fits
def fit(Y, y, settings, bootstrap):
    """Three classifiers. With bootstrap, the second and the third one are fitted to rows drawn with replacement."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    out = []
    for j in range(3):
        i = np.random.default_rng(j).choice(len(y), len(y)) if bootstrap and j else slice(None)
        out.append(HistGradientBoostingClassifier(random_state=j, **settings).fit(Y[i], y[i]))
    return out


def save_score(file, models):
    """The trees of the classifiers in the form that nested_levels.load_score reads without scikit-learn. Inner nodes: feature, last bin that goes to the left, both
    children, and whether a missing value goes to the left. Leaves (left = 0): value. Bin b of a feature ends at its edge b. start: prediction without trees."""
    z = {k: [] for k in ("start", "edges", "feature", "bin", "left", "right", "missing_left", "value")}
    for m in models:
        N = np.stack([t[0].nodes for t in m._predictors]); leaf = N["is_leaf"] == 1; z["start"].append(m._baseline_prediction[0, 0])
        z["edges"].append([np.pad(e, (0, 255 - len(e)), constant_values=np.inf) for e in m._bin_mapper.bin_thresholds_]); z["value"].append(np.where(leaf, N["value"], 0.0))
        for name, field in (("feature", "feature_idx"), ("bin", "bin_threshold"), ("left", "left"), ("right", "right"), ("missing_left", "missing_go_to_left")):
            z[name].append(np.where(leaf, 0, N[field]).astype(bool if name == "missing_left" else np.uint8))
    np.savez_compressed(file, **{k: np.array(v) for k, v in z.items()})


def same(a, b):
    """Are all numbers of two scores the same?"""
    a, b = np.load(a), np.load(b); return all(np.array_equal(a[k], b[k]) for k in b.files)


# ------------------------------------------------------------------ steps
def stored(file, make, read=gd.load, write=gd.store):
    """The result of a step, which is made and stored first if it does not exist."""
    if not os.path.exists(file): os.makedirs(os.path.dirname(file), exist_ok=True); write(file, make())
    return read(file)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=24); ap.add_argument("--day1", action="store_true"); a = ap.parse_args()
    t0 = time.time(); say = lambda t: print(t, flush=True); S = {**X.schedules(1), **X.schedules(2)}; every = sorted(S, key=str)

    def pool(f, tasks, score=None, model=None, forecast=None):
        with get_context("spawn").Pool(a.procs, _init, (S, score, model, forecast)) as p: return p.map(f, tasks, chunksize=1)

    def new_runs(number, f, tasks, *score):
        r = stored(path(f"round_{number}.pkl"), lambda: pool(f, tasks, *score)); total = lambda g: sum(int(g(x)) for x in r)
        say(f"round {number}: {len(r)} schedules, {total(lambda x: len(x['fam'])):,} AC runs, {total(lambda x: (x['loss'] > X.ELL).sum()):,} failures, {total(lambda x: x['two'].sum()):,} second "
            f"cascades, {sum(x['sec'][0] for x in r)/3600:.2f} core-hours of fast and {sum(x['sec'][1] for x in r)/3600:.2f} of AC runs"); return r

    def new_score(name, file, sets, settings, columns, bootstrap=True):
        def make():
            t = time.time(); Y = np.concatenate([columns(x) for x in sets]); y = np.concatenate([x["loss"] > X.ELL for x in sets]); m = fit(Y, y, settings, bootstrap)
            say(f"{name}: fitted to {len(y):,} runs with {Y.shape[1]} features and {int(y.sum()):,} failures, {'/'.join(str(x.n_iter_) for x in m)} trees, {time.time()-t:.0f} s"); return m
        return stored(file, make, X.load_score, save_score)

    own, number = (lambda x: x["X"]), (lambda cases, n: [(c, n) for c in cases]); day2 = [c for c in every if c[0] == 2]
    sets = list(new_runs(0, early_round, number([c for c in every if c[0] == 1 and c[2] in (0, "n1")] + day2, 0), by_old, R.load_model(OLD)))
    model = new_score("classifier of round 0", path("score_round_0.npz"), sets, FIRST, own)
    sets += new_runs(1, early_round, number(day2, 1), by_first, model)
    first = new_score("first score", path(X.SCORES[0]), sets, FIRST, own)
    sets += new_runs(2, early_round, number(every, 2), by_first, first)
    at = stored(path("forecast.pkl"), lambda: dict(pool(at_forecast, every, None, first)))
    say(f"AC runs at the forecast: {sum(int(np.isfinite(q['ac']).sum()) for q in at.values()):,}")
    early = new_score("early form of the second score", path("score_early.npz"), sets, FIRST, lambda x: np.concatenate([x["X"], at[x["case"]]["ac"][x["fam"]][:, None]], 1))
    sets += new_runs(3, last_round, every, by_early, early, at)
    prep = stored(path("screening.pkl"), lambda: dict(pool(X.prepare, every, None, first)))
    say(f"screening: {len(prep)} schedules, {sum(q['runs'] for q in prep.values()):,} AC runs, {np.mean([q['sec'][0] for q in prep.values()]):.1f} s of fast and "
        f"{np.mean([q['sec'][1] for q in prep.values()]):.1f} s of AC runs each")
    X.W1 = first; folder = "day1" if a.day1 else ""
    if a.day1: os.makedirs(path(folder), exist_ok=True); shutil.copy(path(X.SCORES[0]), path(folder, X.SCORES[0])); sets = [x for x in sets if x["case"][0] == 1]
    new_score("second score" + (", day 1 alone" if a.day1 else ""), path(folder, X.SCORES[1]), sets, SECOND, lambda x: X.second_features(x["X"], x["fam"], prep[x["case"]]), False)
    if a.day1: return
    n = [sum(len(x["fam"]) for x in sets), sum(q["runs"] for q in prep.values()), sum(len(np.setdiff1d(np.flatnonzero(np.isfinite(at[c]["ac"])), prep[c]["top"])) for c in every), N_OLD]
    say(f"AC runs behind the scores: {n[0]:,} of the fits, {n[1]:,} of the screening, {n[2]:,} at the forecast that the screening does not repeat, and {n[3]:,} behind the score of round 0, together {sum(n):,}")
    for s in X.SCORES: say(f"trees of {s} identical to those in cascade_models/: {'yes' if same(path(s), os.path.join(HERE, 'cascade_models', s)) else 'no'}")
    say(f"elapsed {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
