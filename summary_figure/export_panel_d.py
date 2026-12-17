"""export_panel_d.py writes the table of panel (d) of the summary figure from stored results of the test day in the AC model.

Usage (from the repository folder):  python3 -I summary_figure/export_panel_d.py

Writes tables/summary_figure/day_ac_runs.dat with the AC runs for a 10% coefficient of variation of one risk near 1e-4 at each of 23 hours:
  h, threshold     hour and loss threshold (MWh)
  runs_direct      direct sampling, from tables/ac_model_studies/day_ac_routing_gains.dat (written by random_accurate_runs_gains.py)
  runs_strat       the stratified design preset for the DC model, with screens by the DC model, from
                   logs/ac_model_studies/preventive_actions/verified_actions.log
  runs_routed      random routing without its 163,822 training runs, from the same table (estimator A, day 3)
  runs_level       the same with routing only among the inputs above one level of the score, which 2% of the inputs exceed (estimator B)
and prints the sums over the hours and their ratios. At 7 h no threshold has a risk near 1e-4, so the hour is left out.
"""
import os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
TRAIN = 163822
T = np.genfromtxt(folders.table("ac_model_studies", "day_ac_routing_gains.dat"), names=True)
T = T[T["day"] == 3]
with open(os.path.join(folders.LOGS, "ac_model_studies", "preventive_actions", "verified_actions.log")) as f:
    S = {int(h): (int(l), float(d), float(s)) for h, l, d, s in
         re.findall(r"^\s+(\d+) h\s+threshold (\d+) MWh.*?AC runs for 10%: direct (\S+), screens with DC (\S+), screens with AC", f.read(), re.M)}
rows = []
for t in T:
    h = int(t["h"])
    l, d, s = S[h]
    if l != int(t["threshold"]) or abs(d / t["runs_direct"] - 1) > 2e-3:
        raise SystemExit(f"{h} h: the two sources differ in the threshold or in the direct runs")
    rows.append((h, l, round(float(t["runs_direct"])), round(s), round(float(t["runs_A"])), round(float(t["runs_B"]))))
with open(folders.table("ac_model_studies", "day_ac_runs.dat"), "w") as f:
    f.write("h threshold runs_direct runs_strat runs_routed runs_level\n")
    f.writelines(" ".join(map(str, r)) + "\n" for r in rows)
d, s, r, e = (sum(x[j] for x in rows) for j in (2, 3, 4, 5))
print(f"{len(rows)} hours; AC runs for a 10% coefficient of variation: direct {d:.3e}, stratified {s:.3e}, routed {r:.3e}")
print(f"direct / stratified {d/s:.2f}; direct / routed {d/r:.1f}, with the {TRAIN:,} training runs {d/(r+TRAIN):.1f}; "
      f"stratified / routed {s/r:.1f}, with the training runs {s/(r+TRAIN):.1f}")
print(f"with one level {e:.3e}; direct / with one level {d/e:.1f}, with the training runs {d/(e+TRAIN):.1f}")
