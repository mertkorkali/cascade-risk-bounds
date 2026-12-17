#!/usr/bin/env python3
"""Random accurate runs on the network with 2,000 buses (ACTIVSg2000, AC model) at four other operating points, with all settings of random_accurate_runs_2000_bus.py unchanged.

Run:   CASCADE_REPO=REPOSITORY [FIRST_DIR=FOLDER] python3 other_operating_points_2000_bus.py --stage STAGE [--procs 28] [--out FOLDER]
  --stage practice   a small pass with design seeds, as a test of the code
  --stage test       the test
CASCADE_REPO is the root of the repository, and FIRST_DIR the folder with random_accurate_runs_2000_bus.py (the first script), if it is not the folder of this file. All results are stored in
parts, and the same command, given again, goes on after the last stored part with the same random numbers. The results are in results.txt of the folder of each operating point and in summary.txt.

Question. At the operating point of the case file, the method of the first script needed 207 times fewer AC runs (95% interval 183 to 230) and 29.5 times less processor time (26 to 33) than direct
sampling at the same error. Its settings (regions and corrections of the fast model, limits of the classes, probabilities of the AC runs, trees) had been chosen on about 643,000 AC runs at the same
operating point, which these numbers do not count. Do the same settings save as much at other loads and other outputs of the wind and solar units, where no setting has been chosen?

Operating points (load, output of the wind units, output of the solar units, relative to the case file)
  A  1.05, 1.0, 1.0    B  0.95, 1.0, 1.0    C  0.90, 1.0, 1.0    D  0.95, 0.8, 0.0 (evening)
The gas and coal units in service cover the change of the demand, in proportion to their output if it falls and to their headroom if it rises. Nothing else changes, neither the units in service, the
shunts, and the voltage set points nor the outages, the errors (relative to the new load and output), and the event (loss above 1,000 MWh).
How they were chosen. Only base cases with all voltages between 0.95 and 1.08 p.u. were considered. The capacitors of the case file stay in service, so with less load or less wind the voltages rise
above this range (1.10 p.u. at 85% of the load, 1.18 at 80%, 1.12 at 97% with 40% of the wind and no solar output). Of the base cases inside, the four were taken that change the load most in both
directions, with one between and one with other wind and solar output. One small estimate by the method at each of them, with other seeds, showed that the risk can be measured by direct runs (A 2.3e-3, B 7.2e-4, C 5.7e-4, and D 7.0e-4, with standard errors of 8% to 13%, from 1,718 to 2,821
AC runs for 500,000 inputs, against 1,897 at the first operating point).
No setting was changed after these estimates.

Method. Functions and settings of the first script, imported from it and unchanged (its sha256 is compared). At each operating point, four independent repetitions with 2,000,000 inputs each, and
1,500,000 direct runs. The fast model is set up anew for each operating point (one factorization), which is counted in the processor time. The score is trained anew in every repetition by its own
first round, as before.

Outcome, set in advance
  1. For every operating point the results 1 to 7 of the first script with its rules: AC runs "above a hundredfold" and processor time "above a tenfold" are answered "yes" if the lower end of the 95%
     interval is above the number, "in part" if only the ratio itself is, and "no" otherwise.
  2. All four together. "The saving carries over" is answered "yes" if both answers are "yes" at all four operating points, "in part" if none of the eight answers is "no", and "no" otherwise.
  3. Bias. The sum of the four squared differences between the mean of the repetitions and direct sampling, in units of their standard errors, is compared with the chi-square distribution with four
     degrees of freedom at the 1% level.
  4. Design runs. The direct runs with the same error as one repetition at each of the five operating points (the first one included), divided by the AC runs of these five repetitions and the 643,000
     design runs of the first script. This is a calculation and no test. It has no rule.
The results are stated whatever they are.

What was known before. No run of the stage test had been made when this script was stored. Known were the results of the first script, the base cases above, and the small estimates. At an operating
point that is not used (load 0.97, wind 0.4, no solar output, base voltages up to 1.12 p.u.) a small estimate took 8,548 AC runs for 500,000 inputs in place of about 1,700, since the limits of the
classes contain preset voltages (1.10 and 1.12 p.u.) that this base case already exceeds. So the settings do not suit base cases with such voltages, and the limits would have to be chosen again there.

Limits. As for the first script: failures are in effect power flows without a solution, a collapse is assumed to take all load of the island, the outage probabilities do not come from data, the
network is synthetic, and the processor times belong to two prototypes in Python. The four operating points are changes of one case file and no hours of a day with their own unit commitment.

Seeds (numpy SeedSequence entropies). Stage test: 20271810 + 10 j + (1 direct runs, 2 repetitions and timed runs, 3 resamples) for the operating point j = 1 to 4. Stage practice: 20272810 + 10 j + (1 to 3).
"""
import os, sys, time, hashlib, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.environ.get("FIRST_DIR") or os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import get_context
from scipy import stats
import random_accurate_runs_2000_bus as X

FIRST_SHA = "930ecaa3e50a2317c36578c2c1acaeed82901868c6f43b5c26e09ba429030314"
POINTS = {"A": (1.05, 1.0, 1.0), "B": (0.95, 1.0, 1.0), "C": (0.90, 1.0, 1.0), "D": (0.95, 0.8, 0.0)}      # load, wind, solar relative to the case file
SIZE = dict(practice=dict(direct=20000, repetitions=2, inputs=200000, timed=(6, 3, 3), seed=20272810),
            test=dict(direct=1500000, repetitions=4, inputs=2000000, timed=(60, 30, 30), seed=20271810))
FIRST = dict(same=1573595, runs=7587)                                      # first operating point: direct runs with the error of a repetition, and AC runs of a repetition
DESIGN = 643000                                                        # AC runs of the design of the first script
case_of_file = X.load_case


def load_case():
    """The network of the first script at the operating point OPERATING_POINT (set by main for the processes of a point)."""
    g = case_of_file()
    load, wind, solar = POINTS[os.environ["OPERATING_POINT"]]
    ren, moves = np.isin(g.fuel, ("wind", "solar")), np.isin(g.fuel, ("ng", "coal")) & g.unit_on & (g.Pg_case > 0)
    demand = g.Pd.sum() - g.Pg_case[ren].sum()
    g.Pd, g.Qd = load * g.Pd, load * g.Qd
    g.Pg_case = g.Pg_case * np.where(g.fuel == "wind", wind, np.where(g.fuel == "solar", solar, 1.0))
    change = g.Pd.sum() - g.Pg_case[ren].sum() - demand
    part = np.where(moves, g.Pg_case if change < 0 else g.Pmax - g.Pg_case, 0.0)
    if abs(change) >= part.sum():
        raise SystemExit("the units in service cannot cover this operating point")
    g.Pg_case = g.Pg_case + change * part / part.sum()
    return g


X.load_case = load_case                                                # in every process, since the processes import this file


def point(name, j, P, procs, out, say):
    """All results of one operating point, as in the main program of the first script."""
    os.environ["OPERATING_POINT"] = name
    os.makedirs(out, exist_ok=True)
    X.W.F, t0, seed = None, time.time(), P["seed"] + 10 * j
    X.start_worker()
    g, s = X.W.g, X.W.state
    say(f"== operating point {name}: load {POINTS[name][0]}, wind {POINTS[name][1]}, solar {POINTS[name][2]} of the case file; load {g.base * g.Pd.sum():.0f} MW, gas and coal units "
        f"{g.base * X.W.start.Pg[np.isin(g.fuel, ('ng', 'coal'))].sum():.0f} MW")
    say(f"base case: largest loading {X.largest_loading(g, s):.3f} of the trip limit, voltages {s.V.min():.3f} to {s.V.max():.3f} p.u., {int((s.q != 0).sum())} of {int(g.isreg.sum())} regulated buses at a reactive limit")
    if s.V.min() < 0.95 or s.V.max() > 1.08:
        raise SystemExit("voltages outside 0.95 to 1.08 p.u.")
    with get_context("spawn").Pool(procs, initializer=X.start_worker) as pool:
        reps, timed, setups = X.repetitions(pool, out, P["repetitions"], P["inputs"], P["timed"], [seed + 2], say)
        D = X.direct_stage(pool, out, P["direct"], [seed + 1], say)
        order = np.argsort(D["c"], kind="stable")
        F = np.zeros((len(order), len(X.FEATURES)), X.F4)
        for _, (k, x), _ in pool.imap_unordered(X.do, [("features", (k, D["c"][k], [D["O"][i] for i in k], D["z"][k])) for k in np.array_split(order, max(1, len(order) // 20)) if k.size]):
            F[k] = x
    lines = []

    def both(text):
        say(text); lines.append(text)

    r = X.analysis(D, reps, timed, setups, F, seed + 3, X.N_BOOT, both)
    X.store(os.path.join(out, "results.pkl"), dict(r, X=F))
    open(os.path.join(out, "results.txt"), "w").write("\n".join(lines) + "\n")
    say(f"operating point {name}: {time.time() - t0:.0f} s")
    return r


def answer(r, limit):
    return "yes" if r[1] > limit else "in part" if r[0] > limit else "no"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=SIZE, required=True)
    ap.add_argument("--procs", type=int, default=28)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sha = lambda path: hashlib.sha256(open(path, "rb").read()).hexdigest()
    if sha(X.__file__) != FIRST_SHA:
        raise SystemExit("random_accurate_runs_2000_bus.py is not the version of the first test")
    out = os.path.abspath(a.out or os.path.join(X.HERE, "build", "other_operating_points_2000_bus", a.stage))
    os.makedirs(out, exist_ok=True)
    mark, program = os.path.join(out, "program.txt"), sha(os.path.abspath(__file__))
    if os.path.exists(mark) and open(mark).read().split() != [program, a.stage]:
        raise SystemExit(f"{out} holds results of another stage or of another version of this program")
    open(mark, "w").write(f"{program} {a.stage}\n")
    log = open(os.path.join(out, "progress.txt"), "a")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n"); log.flush()

    say(f"{time.strftime('%Y-%m-%d %H:%M')}, stage {a.stage}, {a.procs} processes, program {program}")
    R = {name: point(name, j, SIZE[a.stage], a.procs, os.path.join(out, name), say) for j, name in enumerate(POINTS, 1)}
    lines = [f"stage {a.stage}, program {program}", "Summary: operating point, risk, direct failures, ratio of the AC runs (95% interval), ratio of the processor times (95% interval), coefficient of variation, difference (z)"]
    for name, r in R.items():
        lines.append(f"  {name} {POINTS[name]}: {r['q']:.2e}, {r['kD']}, {r['ratio'][0]:.0f} ({r['ratio'][1]:.0f} to {r['ratio'][2]:.0f}), {r['ratio_t'][0]:.1f} ({r['ratio_t'][1]:.1f} to {r['ratio_t'][2]:.1f}), "
                     f"{100 * np.sqrt(r['V'].mean()) / r['q']:.1f}%, {100 * (r['est'].mean() / r['q'] - 1):+.1f}% ({r['z']:+.2f}); above a hundredfold: {answer(r['ratio'], 100)}; above a tenfold: {answer(r['ratio_t'], 10)}; "
                     f"direct failures by class {r['classes'].tolist()}")
    A = [answer(r[k], limit) for r in R.values() for k, limit in (("ratio", 100), ("ratio_t", 10))]
    chi = sum(r["z"] ** 2 for r in R.values())
    runs = sum(r["runs"].mean() for r in R.values()) + FIRST["runs"]
    lines += [f"The saving carries over to all four operating points: {'yes' if set(A) == {'yes'} else 'in part' if 'no' not in A else 'no'}",
              f"Bias, four operating points together: chi-square {chi:.2f} with 4 degrees of freedom, p = {stats.chi2.sf(chi, 4):.3f}; a difference at the 1% level: {'yes' if stats.chi2.sf(chi, 4) < 0.01 else 'no'}",
              f"With the {DESIGN} design runs, one repetition at each of the five operating points: {sum(r['same'] for r in R.values()) + FIRST['same']:.0f} direct runs against {runs + DESIGN:.0f} AC runs, "
              f"{(sum(r['same'] for r in R.values()) + FIRST['same']) / (runs + DESIGN):.1f} times fewer"]
    for t in lines:
        say(t)
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
