#!/usr/bin/env python3
"""Training of the first score of nested_levels_screened.py with the accurate runs of days 1 and 2.

Run:   python3 -I ac_model_studies/risk_estimation/nested_levels_screened_training.py [--procs 5] [--out build/nested_levels_screened/training/screened_score.npz]
It reads the stored accurate runs behind the scores of nested_levels.py (round_0.pkl to round_3.pkl of nested_levels_training.py in build/nested_levels/training/, or in
TRAINING_RUNS: day, hour, schedule, families, errors, and losses of 434,688 runs in the 240 schedules of days 1 and 2 without action, N-1, B, F, and S). numpy and scipy
for the features, scikit-learn 1.2 for the fit.

1. For every schedule, the corrections of the fast model from 187 AC states and the 37 features of the stored runs, with the functions of nested_levels_screened.py.
2. One classifier of 400 boosted trees with at most 31 leaves for a loss above 500 MWh (learning rate 0.06, at least 40 runs in a leaf, squared penalty 1 of the leaf values).
3. The trees are stored as plain arrays: for every inner node its column, its threshold, the side of missing values, and the leaves that remain if a row goes to the right, as bits.

Changes after the runs. The script was stored with nested_levels_screened.py, after its only run. This version takes its paths from the place of the file. It reads the
training runs from the four files that nested_levels_training.py stores, while the archived run read the same 434,688 runs from five files of an earlier layout. Whether
their rows lie in the same order was not checked, and the order decides which tenth of the runs ends the fit. A new score is stored in build/ by default and no longer
replaces the stored one. The stored score in cascade_models/ was not fitted by this script but by earlier programs with a design version of the same features. On every
50th training run, the score of the archived run differs from it by 2.8e-3 on the mean (absolute difference) and by at most 0.17 (its log is in
logs/ac_model_studies/risk_estimation/).
"""
import os, sys, time, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # root of the repository
sys.path.insert(0, ROOT)
import folders                                                         # puts the folders with code on sys.path
import nested_levels_screened as G
import numpy as np
X, R, gd = G.X, G.R, G.gd
FILES = ("round_0.pkl", "round_1.pkl", "round_2.pkl", "round_3.pkl")
RUNS = os.environ.get("TRAINING_RUNS", X.build("training"))


def export(models):
    """Arrays of all trees of several classifiers of scikit-learn (HistGradientBoostingClassifier, two classes). The values of the leaves are ordered from left to right."""
    col, thr, mis, left, first, val, start, base = [], [], [], [], [0], [], [0], []
    for m in models:
        base.append(float(np.ravel(m._baseline_prediction)[0]))
        for it in m._predictors:
            nd, leaves, inner = it[0].nodes, [], []
            def walk(i):
                if nd["is_leaf"][i]: leaves.append(float(nd["value"][i])); return 1 << (len(leaves) - 1)
                a = walk(int(nd["left"][i])); inner.append((int(nd["feature_idx"][i]), float(nd["num_threshold"][i]), bool(nd["missing_go_to_left"][i]), a)); return a | walk(int(nd["right"][i]))
            walk(0); assert len(leaves) <= 32
            for c, t, g, a in inner: col.append(c); thr.append(t); mis.append(g); left.append(a)
            first.append(len(col)); val.append(leaves + [0.0] * (32 - len(leaves)))
        start.append(len(val))
    return dict(col=np.array(col, np.int16), thr=np.array(thr), mis=np.array(mis, bool), keep=~np.array(left, np.uint32), first=np.array(first, np.int64), val=np.array(val), start=np.array(start, np.int64), base=np.array(base))


def _init(days, sched): R._init(days, sched); G.FAST = {d: G.Fast(R.W.w[d]) for d in days}
def _job(a): i, c, fam, E = a; return i, G.features(c, fam, E, G.corrections(c))[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=5); ap.add_argument("--out", default=os.path.join(ROOT, "build", "nested_levels_screened", "training", G.MODEL)); a = ap.parse_args(); t0 = time.time(); S = {}; [S.update(X.schedules(d)) for d in (1, 2)]
    rows = [v for f in FILES for v in gd.load(os.path.join(RUNS, f))]; Y = [None] * len(rows)
    with G.get_context("spawn").Pool(a.procs, _init, ([1, 2], S)) as pool:
        for i, y in pool.imap_unordered(_job, sorted([(i, tuple(v["case"]), np.asarray(v["fam"], int), v["E"]) for i, v in enumerate(rows)], key=lambda t: (str(t[1]), t[0])), chunksize=1): Y[i] = y
    Y, y = np.concatenate(Y), np.concatenate([v["loss"] > X.ELL for v in rows]); print(f"{len(y)} runs, {y.sum()} failures, {len(set(tuple(v['case']) for v in rows))} schedules, features {time.time()-t0:.0f} s", flush=True)
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0, validation_fraction=0.1, early_stopping=True, n_iter_no_change=25).fit(Y, y)
    T = export([m]); p = G.probability(T, Y[::50]); print(f"{m.n_iter_} trees, {time.time()-t0:.0f} s; largest difference between the arrays and scikit-learn {np.abs(p - m.predict_proba(Y[::50])[:, 1]).max():.1e}", flush=True)
    if os.path.exists(os.path.join(G.MODELS, G.MODEL)): q = G.probability(G.trees(G.MODEL), Y[::50]); print(f"against the stored score on every 50th run: mean absolute difference {np.abs(p - q).mean():.1e}, largest {np.abs(p - q).max():.1e}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); np.savez_compressed(a.out, **T)


if __name__ == "__main__":
    main()
