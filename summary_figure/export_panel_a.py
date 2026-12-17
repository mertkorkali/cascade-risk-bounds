"""export_panel_a.py writes the tables of panel (a) of the summary figure from the "sweep" record of
hourly_risk_results.json (the 24-hour sweep of hourly_risk.py with 2 x 10^4 samples for each hour and copula, seed
20261021).

Usage (from the repository folder):  python3 -I summary_figure/export_panel_a.py [FILE] [FOLDER]

Writes, in percent:
  a_sweep_hourly.dat        hour, Pr(ENS > 100 MWh) under the hour's copula C_h, and its 95% Wilson interval
  a_sweep_annual.dat        the same under the annual copula C_ann
  a_sweep_band_hourly.dat   closed polygon of the C_h Wilson band (upper edge forward, lower edge back)
  a_sweep_marked_hours.dat  hours 7, 12, and 19 (those of the main runs of hourly_risk.py), on the C_h curve
and prints the peak-to-minimum ratio over the day, and whether the copula swap stays inside the 95% interval of its
log ratio (delta100 +/- delta100_hw) at every hour.

By default, the script reads dc_model_studies/hourly_risk_results.json and writes to tables/summary_figure/, and the
marked hours, which the figure does not draw, to tables/dc_model_studies/. The two optional arguments replace the file
that it reads and the folder to which it writes all four tables.
"""
import json, os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path

src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "dc_model_studies", "hourly_risk_results.json")
out = sys.argv[2] if len(sys.argv) > 2 else None
sw = json.load(open(src))["sweep"]
H = range(24)

def table(name, header, rows):
    with open(os.path.join(out, name) if out else folders.table("dc_model_studies", name), "w") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(" ".join(str(r[0]) if i == 0 else f"{v:.4f}" for i, v in enumerate(r)) + "\n")

for cop, name in (("C_h", "a_sweep_hourly.dat"), ("C_ann", "a_sweep_annual.dat")):
    table(name, "hour pct lo hi", [(h, 100 * sw[str(h)][cop]["R100"], 100 * sw[str(h)][cop]["R100_wilson"][0],
                                     100 * sw[str(h)][cop]["R100_wilson"][1]) for h in H])
band = [(h, 100 * sw[str(h)]["C_h"]["R100_wilson"][1]) for h in H] + \
       [(h, 100 * sw[str(h)]["C_h"]["R100_wilson"][0]) for h in reversed(H)]
table("a_sweep_band_hourly.dat", "hour pct", band)
table("a_sweep_marked_hours.dat", "hour pct", [(h, 100 * sw[str(h)]["C_h"]["R100"]) for h in (7, 12, 19)])

r = {h: sw[str(h)]["C_h"]["R100"] for h in H}
hmin, hmax = min(r, key=r.get), max(r, key=r.get)
inside = [abs(sw[str(h)]["delta100"]) < sw[str(h)]["delta100_hw"] for h in H]
worst = max(H, key=lambda h: abs(sw[str(h)]["delta100"]))
print(f"minimum {100 * r[hmin]:.2f}% at {hmin} h, peak {100 * r[hmax]:.2f}% at {hmax} h, ratio {r[hmax] / r[hmin]:.2f}")
print(f"copula swap inside its 95% interval at {sum(inside)} of 24 hours; largest |log ratio| "
      f"{abs(sw[str(worst)]['delta100']):.3f} at {worst} h (half-width {sw[str(worst)]['delta100_hw']:.3f})")
