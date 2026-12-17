# Tables of the summary figure

The summary figure consists of six plots, the panels (a) to (f), that show the main results. The scripts in this folder write 15 of the 20 tables with the data of these panels to [`tables/summary_figure/`](../tables/summary_figure/). The [README of the repository](../README.md#summary-figure) lists the tables and the scripts of each panel.

| Script | What it writes | Input | Runtime |
|---|---|---|---|
| [`export_panel_a.py`](export_panel_a.py) | The three tables of panel (a), and `a_sweep_marked_hours.dat` in [`tables/dc_model_studies/`](../tables/dc_model_studies/) | [`hourly_risk_results.json`](../dc_model_studies/hourly_risk_results.json) | about 1 s |
| [`export_benchmark_tables.py`](export_benchmark_tables.py) | The tables of panels (b) and (c), the table `e_estimated_variance.dat` of panel (e), further tables of the benchmarks in [`tables/method_benchmarks/`](../tables/method_benchmarks/) and of `hourly_risk.py` in [`tables/dc_model_studies/`](../tables/dc_model_studies/), and [`tables/manifest.json`](../tables/manifest.json) with axes, ticks, labels, and styles | No data file. In a copy of the repository, it runs `joint_calibration.py`, `surrogate_bias_and_cost.py`, `early_stopping.py`, `warm_start.py`, and `hourly_risk.py --figs-only`, which reads `hourly_risk_results.json` | about 2 min |
| [`export_panel_d.py`](export_panel_d.py) | The table of panel (d) | [`day_ac_routing_gains.dat`](../tables/ac_model_studies/day_ac_routing_gains.dat) and [`verified_actions.log`](../logs/ac_model_studies/preventive_actions/verified_actions.log) | about 1 s |

Four other scripts write the remaining five tables. They are [`variance_safeguard.py`](../method_benchmarks/variance_safeguard.py) for panel (e), and [`verified_actions.py`](../ac_model_studies/preventive_actions/verified_actions.py), [`n1_dispatch.py`](../ac_model_studies/preventive_actions/n1_dispatch.py), and [`n1_dispatch_with_risk_limit.py`](../ac_model_studies/preventive_actions/n1_dispatch_with_risk_limit.py) for panel (f).

**Reference plots.** The folder [`reference_figures/`](reference_figures/) holds five Matplotlib plots. The script `export_benchmark_tables.py` draws the same plots again and writes their data to tables. If PyMuPDF is installed, it also compares the new plots with those in this folder.
- [`joint_calibration.pdf`](reference_figures/joint_calibration.pdf) and [`surrogate_bias.pdf`](reference_figures/surrogate_bias.pdf) show the data of panels (b) and (c).
- [`false_acceptances.pdf`](reference_figures/false_acceptances.pdf) shows the false acceptances of two classical bounds and of the anytime-valid sequence from `early_stopping.py`. Panel (e) has one of these curves, that of the bound with an estimated variance.
- [`hourly_risk.pdf`](reference_figures/hourly_risk.pdf) shows exceedance curves at 7, 12, and 19 h from the DC model, which are not in the summary figure.
- [`warm_start.pdf`](reference_figures/warm_start.pdf) shows the warm-start benchmark, which is not in the summary figure.
