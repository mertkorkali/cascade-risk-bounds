# Rare-event estimation and error bounds for the risk of cascading outages

This repository holds Python code, stored results, and plot tables on the risk of cascading outages in power grids. In a cascading outage, the loss of one or two lines can overload other lines, which then trip too. Large losses of load are rare. For a probability of 1e-4, direct Monte Carlo (plain random sampling) needs about one million runs of a cascade model to reach a 10% coefficient of variation. The studies test methods that need fewer runs of an accurate model, remove the bias of a fast model, and give error bounds with a stated confidence level. They also choose preventive actions and verify with new runs that these actions keep the risk below a limit.

The studies belong to two groups.
- **Studies on the IEEE 118-bus system** use two cascade models. One is a transparent DC model that was written from scratch. The other is a preliminary AC model that adds losses, voltages, and voltage collapse. Neither is a validated cascade simulator, and their outage probabilities are far above real ones, except in four studies and in parts of three others, which use the outage rates of two utilities, Bonneville (BPA) and New York (NYISO). The computed risks therefore hold within these models and are not rates of real blackouts. Three studies of random accurate runs use the AC model on the synthetic Texas system ACTIVSg2000, with 2,000 buses, in place of the 118-bus system.
- **Benchmarks with known answers** test the statistical methods. They contain no power grid, and their results are not power-grid results.

[docs/RESULTS.md](docs/RESULTS.md) lists the numbers with their conditions and limits, including the results that do not favor the methods.

## Folders

| Folder | Contents |
|---|---|
| [`cascade_models/`](cascade_models/) | The DC and the AC cascade model, and five learned scores for random accurate runs (see [Terms](#terms)) |
| [`method_benchmarks/`](method_benchmarks/) | Statistical methods on problems with known answers |
| [`dc_model_studies/`](dc_model_studies/) | Studies with the DC model |
| [`ac_model_studies/`](ac_model_studies/) | Studies with the AC model, in the folders [`model_tests/`](ac_model_studies/model_tests/), [`risk_estimation/`](ac_model_studies/risk_estimation/), [`preventive_actions/`](ac_model_studies/preventive_actions/), [`error_bounds/`](ac_model_studies/error_bounds/), and [`stress_variables/`](ac_model_studies/stress_variables/) |
| [`summary_figure/`](summary_figure/) | Scripts that export the tables of the [summary figure](#summary-figure), and reference plots |
| [`tables/`](tables/) | Plot tables, in folders named after the folders above |
| [`logs/`](logs/) | Printed output of archived runs, in folders named after the folders above |
| [`docs/`](docs/) | [RESULTS.md](docs/RESULTS.md) (numbers and their conditions) and [REPRODUCE.md](docs/REPRODUCE.md) (setup, data files, order of the runs, options, seeds, tests of reproducibility) |

The READMEs of the folders with benchmarks and studies list for every script what it answers, its tables, its log, and its runtime. The module [`folders.py`](folders.py) puts the folders with code on the import path, so that the scripts can import each other. It also lists the tables of each panel of the summary figure.

## Summary figure

The tables in [`tables/summary_figure/`](tables/summary_figure/) hold the data of six plots, (a) to (f), that show the main results, in a format for pgfplots. In this repository, these six plots together are called the *summary figure*, and each of them is a *panel*.

Matplotlib plots of the data of some panels are in [`summary_figure/reference_figures/`](summary_figure/reference_figures/). [`joint_calibration.pdf`](summary_figure/reference_figures/joint_calibration.pdf) shows panel (b), [`surrogate_bias.pdf`](summary_figure/reference_figures/surrogate_bias.pdf) shows panel (c), and [`false_acceptances.pdf`](summary_figure/reference_figures/false_acceptances.pdf) shows, among others, one of the three curves of panel (e). The other panels can be drawn from their tables, for example with pgfplots or Matplotlib.

| Panel | Tables | Scripts | Numbers |
|---|---|---|---|
| (a) Strong hour effect, weak copula effect<br>(DC model) | [`a_sweep_hourly.dat`](tables/summary_figure/a_sweep_hourly.dat),<br>[`a_sweep_annual.dat`](tables/summary_figure/a_sweep_annual.dat),<br>[`a_sweep_band_hourly.dat`](tables/summary_figure/a_sweep_band_hourly.dat) | [`hourly_risk.py`](dc_model_studies/hourly_risk.py),<br>[`export_panel_a.py`](summary_figure/export_panel_a.py) | [24-hour sweep](docs/RESULTS.md#24-hour-sweep-summary_figureexport_panel_apy-panel-a), [runs at three hours](docs/RESULTS.md#runs-at-7-12-and-19-h-dc_model_studieshourly_riskpy) |
| (b) Joint calibration gain, synthetic errors<br>(benchmark) | [`b_*.dat`](tables/summary_figure/), eight tables | [`joint_calibration.py`](method_benchmarks/joint_calibration.py),<br>[`export_benchmark_tables.py`](summary_figure/export_benchmark_tables.py) | [gain of one calibration](docs/RESULTS.md#one-calibration-across-cascade-generations-method_benchmarksjoint_calibrationpy-panel-b) |
| (c) Random accurate runs remove the bias<br>(benchmark) | [`c_boxstats.dat`](tables/summary_figure/c_boxstats.dat),<br>[`c_means.dat`](tables/summary_figure/c_means.dat) | [`surrogate_bias_and_cost.py`](method_benchmarks/surrogate_bias_and_cost.py),<br>[`export_benchmark_tables.py`](summary_figure/export_benchmark_tables.py) | [bias and share of accurate runs](docs/RESULTS.md#surrogate-bias-and-random-accurate-runs-method_benchmarkssurrogate_bias_and_costpy-panel-c) |
| (d) Multifidelity estimators reduce AC runs<br>(AC model) | [`day_ac_runs.dat`](tables/summary_figure/day_ac_runs.dat) | [`random_accurate_runs.py`](ac_model_studies/risk_estimation/random_accurate_runs.py),<br>[`random_accurate_runs_level.py`](ac_model_studies/risk_estimation/random_accurate_runs_level.py),<br>[`random_accurate_runs_gains.py`](ac_model_studies/risk_estimation/random_accurate_runs_gains.py),<br>[`verified_actions.py`](ac_model_studies/preventive_actions/verified_actions.py),<br>[`export_panel_d.py`](summary_figure/export_panel_d.py) | [first test day](docs/RESULTS.md#random-ac-runs-guided-by-a-fast-model-on-the-test-day-ac_model_studiesrisk_estimationrandom_accurate_runspy-panel-d), [one level of the score](docs/RESULTS.md#one-level-of-the-score-in-the-multifidelity-estimator-ac_model_studiesrisk_estimationrandom_accurate_runs_levelpy-panel-d), [gains on both days](docs/RESULTS.md#gains-of-the-multifidelity-estimator-from-the-failures-of-the-direct-runs-ac_model_studiesrisk_estimationrandom_accurate_runs_gainspy-panel-d) |
| (e) Classical bounds fail at adaptive stops<br>(benchmark) | [`e_estimated_variance.dat`](tables/summary_figure/e_estimated_variance.dat),<br>[`e_g4_true_guard.dat`](tables/summary_figure/e_g4_true_guard.dat),<br>[`e_g4_pilot_guard.dat`](tables/summary_figure/e_g4_pilot_guard.dat) | [`early_stopping.py`](method_benchmarks/early_stopping.py),<br>[`variance_safeguard.py`](method_benchmarks/variance_safeguard.py),<br>[`export_benchmark_tables.py`](summary_figure/export_benchmark_tables.py) | [false acceptances](docs/RESULTS.md#false-acceptances-under-adaptive-stopping-method_benchmarksearly_stoppingpy-panel-e), [variance safeguard](docs/RESULTS.md#variance-safeguard-method_benchmarksvariance_safeguardpy-panel-e) |
| (f) Verified actions lower the risk<br>(AC model) | [`day_ac.dat`](tables/summary_figure/day_ac.dat),<br>[`day_ac_n1.dat`](tables/summary_figure/day_ac_n1.dat),<br>[`day_ac_n1_risk.dat`](tables/summary_figure/day_ac_n1_risk.dat) | [`verified_actions.py`](ac_model_studies/preventive_actions/verified_actions.py),<br>[`n1_dispatch.py`](ac_model_studies/preventive_actions/n1_dispatch.py),<br>[`n1_dispatch_with_risk_limit.py`](ac_model_studies/preventive_actions/n1_dispatch_with_risk_limit.py) | [verified actions](docs/RESULTS.md#one-day-with-the-ac-model-from-post-outage-limits-to-verified-actions-ac_model_studiespreventive_actionsverified_actionspy-panel-f), [N-1 security](docs/RESULTS.md#a-dispatch-constrained-by-ac-n-1-security-on-the-same-day-ac_model_studiespreventive_actionsn1_dispatchpy-panel-f), [N-1 security and risk limit](docs/RESULTS.md#one-dispatch-for-both-ac-n-1-security-and-a-limit-on-the-cascade-risk-ac_model_studiespreventive_actionsn1_dispatch_with_risk_limitpy-panel-f) |

## Terms

- **Risk** is the probability that the energy not served (ENS) in a cascade exceeds a stated amount.
- **Multifidelity estimators** combine many runs of a fast model with few runs of an accurate one. Here they use **random accurate runs**. The fast model gives every input a score, and the accurate model then runs with a known probability, the *selection probability*, that depends on this score. Each accurate run is weighted by the inverse of this probability, which removes the bias of the fast model. The code and the logs call the random choice *routing* and this probability the *routing probability*.
- An action is called **verified** if new runs, which had no part in its choice, show with a stated confidence that its risk lies below the limit. This statement holds within the cascade model.
- An **anytime-valid** bound is built to keep its error level even if it is evaluated after every repetition and the runs may stop at any time. A classical bound has its stated level only for a number of runs that is set in advance.
- The scripts and the logs use some other words, such as *schedule* for dispatch. The table at the top of [docs/RESULTS.md](docs/RESULTS.md) lists them.

## Quick start

The code needs macOS or Linux and Python 3.10 or later with NumPy, SciPy, and Matplotlib. It was tested on macOS with Python 3.10.9, NumPy 1.24.2, SciPy 1.10.1, and Matplotlib 3.7.1. Run all commands in the folder of the repository.

```bash
# Virtual environment outside the repository, with the packages
python3 -m venv ../venv-cascade
source ../venv-cascade/bin/activate
pip install -r requirements.txt

# Tables of panels (a), (b), (c), and (e), without any data file
python3 -I summary_figure/export_panel_a.py             # about 1 s, from stored results
python3 -I summary_figure/export_benchmark_tables.py    # about 2 min
python3 -I method_benchmarks/variance_safeguard.py      # about 2 min
```

With the flag `-I`, Python ignores packages in the user folder, so the packages should be installed in a virtual environment. The run times are from a computer with 36 cores (Apple M5 Ultra). The second script starts up to 20 worker processes, so it can take longer on a computer with fewer cores.

These three scripts write 42 of the 193 stored tables again. On macOS with the tested versions (`pip install numpy==1.24.2 scipy==1.10.1 matplotlib==3.7.1`, for Python 3.10 or 3.11), `git status` then shows only `tables/manifest.json` as changed, since this file records run times. With newer versions, such as NumPy 2.4.6, SciPy 1.17.1, and Matplotlib 3.10.9, the four tables of the warm-start benchmark also change (`d_*.dat` in [`tables/method_benchmarks/`](tables/method_benchmarks/)), since small rounding differences lead to other random samples there. On Linux, the last digits of further tables may differ.

The cascade models need the data file `case118.m` of the IEEE 118-bus system from MATPOWER. The code parses this file as text and never executes it.

```bash
mkdir -p dl && curl -L -o dl/case118.m https://raw.githubusercontent.com/MATPOWER/matpower/8.1/data/case118.m
# Small test, 1 to 1.5 min, writes no table
python3 -I dc_model_studies/stratified_sampling_one_hour.py --quick --procs 8
```

Every script prints its numbers and finds its files from any current directory. A full run of a script overwrites its stored tables, and `git checkout tables` restores them. Most studies with the cascade models take minutes to hours on many cores. Several of them read results that earlier studies have stored in the folder `build/`, which is not part of the repository. [docs/REPRODUCE.md](docs/REPRODUCE.md) gives the order of the runs and the addresses of three further data files, which five of the scripts need.

## Citation

M. Korkali, "Rare-event estimation and error bounds for the risk of cascading outages," open-source Python code and data, GitHub repository cascade-risk-bounds, Dec. 2026.

## License

This repository is available under the MIT license (see [LICENSE](LICENSE)). The public data files that the scripts read from `dl/`, such as `case118.m`, are not part of the repository, and this license does not cover them. The license file of MATPOWER states that its case files are not covered by its BSD license.
