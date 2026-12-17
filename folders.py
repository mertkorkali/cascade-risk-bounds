"""Folders of the repository, and the tables that the panels of the summary figure draw.

Every script finds the root of the repository from its own path, puts the root on sys.path, and imports this module, which
puts the folders with code on sys.path too. All scripts therefore run with python3 -I from any current directory, and one
script can import another one from any folder, since no two modules have the same name.

  dl/      public data files (downloaded, not in the repository)
  build/   stage results of the long runs (written by the scripts, not in the repository)
  tables/  plot tables, in the folders summary_figure/, method_benchmarks/, dc_model_studies/, and ac_model_studies/
  logs/    printed output of the archived runs, in the folders of their scripts
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
TABLES, LOGS = os.path.join(ROOT, "tables"), os.path.join(ROOT, "logs")
CODE = ("cascade_models", "method_benchmarks", "dc_model_studies", "ac_model_studies/model_tests", "ac_model_studies/risk_estimation",
        "ac_model_studies/preventive_actions", "ac_model_studies/error_bounds", "ac_model_studies/stress_variables", "summary_figure")
# The tables that panels (a) to (f) of the summary figure draw. They are in tables/summary_figure/, whichever script writes them.
PANELS = {
    "a": ("a_sweep_hourly.dat", "a_sweep_annual.dat", "a_sweep_band_hourly.dat"),
    "b": ("b_gauss_r05_curve.dat", "b_gauss_r05_points.dat", "b_gauss_r08_curve.dat", "b_gauss_r08_points.dat",
          "b_t3_r05_curve.dat", "b_t3_r05_points.dat", "b_t3_r08_curve.dat", "b_t3_r08_points.dat"),
    "c": ("c_boxstats.dat", "c_means.dat"),
    "d": ("day_ac_runs.dat",),
    "e": ("e_estimated_variance.dat", "e_g4_true_guard.dat", "e_g4_pilot_guard.dat"),
    "f": ("day_ac.dat", "day_ac_n1.dat", "day_ac_n1_risk.dat"),
}
DRAWN = {name for names in PANELS.values() for name in names}

sys.path[:0] = [p for p in (os.path.join(ROOT, *f.split("/")) for f in CODE) if p not in sys.path]


def table(study, name):
    """Path of a table, in tables/summary_figure/ if a panel of the summary figure draws it and in tables/<study>/ otherwise."""
    return os.path.join(TABLES, "summary_figure" if name in DRAWN else study, name)
