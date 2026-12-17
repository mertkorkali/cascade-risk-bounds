# Reproducing the results

## Setup

The code needs macOS or Linux and Python 3.10 or later with NumPy, SciPy, and Matplotlib. It does not run fully on Windows, since four scripts start their worker processes with the method `fork`, which Python does not offer there. The code was tested on macOS with Python 3.10.9, NumPy 1.24.2, SciPy 1.10.1, and Matplotlib 3.7.1.

```bash
python3 -m venv ../venv-cascade
source ../venv-cascade/bin/activate
pip install -r requirements.txt
```

The last line installs recent versions of the packages. Only the fits of `nested_levels_training.py` (tested with scikit-learn 1.2.2) and `nested_levels_screened_training.py` also need scikit-learn 1.2. Byte-for-byte agreement with all stored tables needs the tested versions, which this command installs (Python 3.10 or 3.11).

```bash
pip install numpy==1.24.2 scipy==1.10.1 matplotlib==3.7.1
```

Every script runs with `python3 -I`, for example `python3 -I method_benchmarks/numbers_of_runs.py`. The flag `-I` runs Python in isolated mode, which ignores `PYTHON*` environment variables and the packages in the user folder. The packages should therefore be installed in a virtual environment. Its folder should lie outside the repository, since `export_benchmark_tables.py` makes a copy of the repository folder.

The first three scripts of the [quick start](../README.md#quick-start) write 42 of the 193 tables again. On macOS with the tested versions, `git status` then shows only `tables/manifest.json` as changed, since this file records run times. With newer versions, such as NumPy 2.4.6, SciPy 1.17.1, and Matplotlib 3.10.9, the four tables of the warm-start benchmark also change (`d_*.dat` in [`tables/method_benchmarks/`](../tables/method_benchmarks/)), since small rounding differences lead to other random samples there. On Linux, the last digits of further tables may differ. The studies with the cascade models were not tested in full with newer versions.

## Data files

The benchmarks in [`method_benchmarks/`](../method_benchmarks/) need no data file. The cascade models read public data files from the folder `dl/`. The code parses these files as text and never executes them. They are not part of the repository.

| File | Source | Used by |
|---|---|---|
| `case118.m` | MATPOWER data folder, IEEE 118-bus system | all scripts in `dc_model_studies/` and `ac_model_studies/` except the three whose names contain `2000_bus` |
| `pglib_opf_case118_ieee.m` | PGLib-OPF v23.07, the same system with branch ratings | `ac_model_tests.py`, `verified_actions_counts.py` |
| `case_ACTIVSg2000.m` | MATPOWER data folder, 2,000-bus synthetic Texas system | `ac_model_tests.py`, `random_accurate_runs_2000_bus.py`, `other_operating_points_2000_bus.py`, `random_accurate_runs_2000_bus_points.py` |
| `pglib_opf_case118_ieee_acpf_solution_p_and_v.json` | tests of the Egret package, a published power-flow solution | `ac_model_tests.py` |

```bash
mkdir -p dl
curl -L -o dl/case118.m https://raw.githubusercontent.com/MATPOWER/matpower/8.1/data/case118.m

# Only for ac_model_tests.py and verified_actions_counts.py
curl -L -o dl/pglib_opf_case118_ieee.m https://raw.githubusercontent.com/power-grid-lib/pglib-opf/v23.07/pglib_opf_case118_ieee.m

# Only for ac_model_tests.py and the three scripts whose names contain 2000_bus
curl -L -o dl/case_ACTIVSg2000.m https://raw.githubusercontent.com/MATPOWER/matpower/8.1/data/case_ACTIVSg2000.m

# Only for ac_model_tests.py
curl -L -o dl/pglib_opf_case118_ieee_acpf_solution_p_and_v.json https://raw.githubusercontent.com/grid-parity-exchange/Egret/0.6.2/egret/models/tests/transmission_test_instances/acpf_solution_files/pglib_opf_case118_ieee_acpf_solution_p_and_v.json
```

Each address names a fixed version of its source. The docstring of [`ac_model_tests.py`](../ac_model_studies/model_tests/ac_model_tests.py) lists the SHA-256 checksums of the four files, and this script stops if a file differs. The three scripts whose names contain `2000_bus` compare the checksum of `case_ACTIVSg2000.m` as well. The command `shasum -a 256 dl/*` computes the checksums.

## How the scripts find their files

Every script finds the root of the repository from its own path, so it runs from any current directory. The module [`folders.py`](../folders.py) puts the folders with code on the import path. Scripts import each other by name, and no two scripts have the same name.

- `dl/` holds the data files.
- `build/` holds the stage results, that is, the stored intermediate results of the long studies. A complete set takes about 3.3 GB and is not part of the repository. A script that reads the stage results of another one therefore runs only after that script.
- `tables/` holds the plot tables. A full run overwrites the tables of its script. `git checkout tables` restores them.
- `logs/` holds the printed output of the archived runs. The scripts print to the terminal and do not write there.

## Order of the runs

In each table below, the scripts run in the order of the rows. The column "Needs" names the scripts whose stored results a script reads. If it is empty, the data file `case118.m` is enough. The runtimes come from one computer with 36 cores (Apple M5 Ultra), part of them while other programs used it. The number of processes in parentheses is that of the archived run.

### Benchmarks and tables of the summary figure

| Script | Needs | Runtime |
|---|---|---|
| [`summary_figure/export_panel_a.py`](../summary_figure/export_panel_a.py) | `dc_model_studies/hourly_risk_results.json` (stored in the repository) | about 1 s |
| [`summary_figure/export_benchmark_tables.py`](../summary_figure/export_benchmark_tables.py) | nothing | about 2 min |
| [`method_benchmarks/variance_safeguard.py`](../method_benchmarks/variance_safeguard.py) | nothing | 109 s |
| [`method_benchmarks/declared_variance.py`](../method_benchmarks/declared_variance.py) | nothing | 1.5 min |
| [`method_benchmarks/rare_failure_mode.py`](../method_benchmarks/rare_failure_mode.py) | nothing | 81 s (8 processes) |
| [`method_benchmarks/synthetic_actions.py`](../method_benchmarks/synthetic_actions.py) | nothing | 3 s |
| [`method_benchmarks/synthetic_actions_test.py`](../method_benchmarks/synthetic_actions_test.py) | nothing | 7 s (12 processes) |
| [`method_benchmarks/numbers_of_runs.py`](../method_benchmarks/numbers_of_runs.py) | nothing | under 1 s |
| [`summary_figure/export_panel_d.py`](../summary_figure/export_panel_d.py) | the table of `random_accurate_runs_gains.py` and the log of `verified_actions.py` (both stored in the repository) | about 1 s |

The exporter `export_benchmark_tables.py` runs `joint_calibration.py` (30 s), `surrogate_bias_and_cost.py` (1 min), `early_stopping.py` (15 s), and `warm_start.py` (2 min) in parallel. Each of them can also run alone. It then prints its numbers and draws its PDF files, and `joint_calibration.py` also a PNG file, in the current directory.

### Studies with the DC model

The scripts are in `dc_model_studies/`.

| Script | Needs | Runtime |
|---|---|---|
| [`hourly_risk.py`](../dc_model_studies/hourly_risk.py) | | 635 s |
| [`model_form.py`](../dc_model_studies/model_form.py) | | 629 s (8 processes) |
| [`stratified_sampling_one_hour.py`](../dc_model_studies/stratified_sampling_one_hour.py) | `hourly_risk_results.json` (stored in the repository) | about 46 min (29 processes) |
| [`random_accurate_runs_one_hour.py`](../dc_model_studies/random_accurate_runs_one_hour.py) | `stratified_sampling_one_hour.py`, an idle computer | 3,574 s (30 processes) |
| [`action_one_hour.py`](../dc_model_studies/action_one_hour.py) | | 2,055 s (30 processes) |
| [`action_cvar_one_hour.py all`](../dc_model_studies/action_cvar_one_hour.py) | | about 41 min (26 processes) |
| [`stratified_sampling_day.py`](../dc_model_studies/stratified_sampling_day.py) | | about 2.4 h for days 3, 2, and 1 (24 to 26 processes) |
| [`actions_day.py`](../dc_model_studies/actions_day.py) | `stratified_sampling_day.py` | about 30 min (26 processes) |
| [`n1_dispatch_day.py`](../dc_model_studies/n1_dispatch_day.py) | `stratified_sampling_day.py`, `actions_day.py` | 17 min (26 processes) |

### Studies with the AC model

The scripts are in the five folders of `ac_model_studies/`.

| Script | Needs | Runtime |
|---|---|---|
| [`model_tests/ac_model_tests.py all`](../ac_model_studies/model_tests/ac_model_tests.py) | an idle computer for the run times | about 25 min (24 processes) |
| [`preventive_actions/verified_actions.py`](../ac_model_studies/preventive_actions/verified_actions.py) | `actions_day.py` | 2 h 27 min (33 processes) |
| [`preventive_actions/verified_actions_counts.py`](../ac_model_studies/preventive_actions/verified_actions_counts.py) | `verified_actions.py` | about 14 min (24 processes) |
| [`preventive_actions/n1_dispatch.py`](../ac_model_studies/preventive_actions/n1_dispatch.py) | `verified_actions.py` | 51 min (7 processes), ended after 400,000 of the 500,000 runs planned for each hour of the day |
| [`preventive_actions/n1_dispatch_with_risk_limit.py`](../ac_model_studies/preventive_actions/n1_dispatch_with_risk_limit.py) | `verified_actions.py`, `n1_dispatch.py` | 37 min (15 processes) |
| [`preventive_actions/cvar_limit.py`](../ac_model_studies/preventive_actions/cvar_limit.py) | `verified_actions.py` | 1 h 53 min (11 processes) |
| [`preventive_actions/trip_thresholds.py`](../ac_model_studies/preventive_actions/trip_thresholds.py) | `verified_actions.py` | 62 min (21 processes), with limits on the computing time |
| [`preventive_actions/trip_thresholds_rest.py`](../ac_model_studies/preventive_actions/trip_thresholds_rest.py) | `verified_actions.py`, `trip_thresholds.py` | 22 min (16 processes) |
| [`risk_estimation/stratified_design_parts.py`](../ac_model_studies/risk_estimation/stratified_design_parts.py) | `verified_actions.py` | about 1.5 min (24 processes) |
| [`risk_estimation/stratified_design.py`](../ac_model_studies/risk_estimation/stratified_design.py) | `verified_actions.py` (only for day 3 and for the stages `fit` and `verify`) | about 2 h 10 min (11 processes) |
| [`risk_estimation/stratified_design_second_reference.py`](../ac_model_studies/risk_estimation/stratified_design_second_reference.py) | `stratified_design.py` | about 30 min (11 processes) |
| [`risk_estimation/random_accurate_runs.py --stage design`](../ac_model_studies/risk_estimation/random_accurate_runs.py) | | about 20 min (9 processes) |
| [`risk_estimation/random_accurate_runs.py --stage test`](../ac_model_studies/risk_estimation/random_accurate_runs.py) | `verified_actions.py`, the stage `design` | 1,276 s (9 processes) |
| [`risk_estimation/random_accurate_runs_missed.py`](../ac_model_studies/risk_estimation/random_accurate_runs_missed.py) | `verified_actions.py`, `random_accurate_runs.py` | 136 s |
| [`risk_estimation/failure_depth.py`](../ac_model_studies/risk_estimation/failure_depth.py) | `verified_actions.py` | 175 s (8 processes) |
| [`risk_estimation/random_accurate_runs_day4.py`](../ac_model_studies/risk_estimation/random_accurate_runs_day4.py) | `verified_actions.py`, `random_accurate_runs.py` | 4,898 s (16 processes) |
| [`risk_estimation/random_accurate_runs_level.py`](../ac_model_studies/risk_estimation/random_accurate_runs_level.py) | `verified_actions.py`, `random_accurate_runs.py`, `random_accurate_runs_day4.py` | 106 s (12 processes) |
| [`risk_estimation/random_accurate_runs_gains.py`](../ac_model_studies/risk_estimation/random_accurate_runs_gains.py) | `verified_actions.py`, `random_accurate_runs.py`, `random_accurate_runs_day4.py`, `random_accurate_runs_level.py` | 56 s (10 processes) |
| [`risk_estimation/random_accurate_runs_small_set.py --stage train`](../ac_model_studies/risk_estimation/random_accurate_runs_small_set.py), then `look`, `test`, and `bound` | for the stage `look`, the three scripts in the row of `random_accurate_runs_level.py` | 85 min in all (24 to 26 processes) |
| [`risk_estimation/warm_start_ac.py`](../ac_model_studies/risk_estimation/warm_start_ac.py) | `verified_actions.py`, `random_accurate_runs.py`, `random_accurate_runs_day4.py`, and the stages `train` and `test` of `random_accurate_runs_small_set.py` | 117 min (17 and 18 processes) |
| [`risk_estimation/random_accurate_runs_adaptive.py --stage test --day 7`](../ac_model_studies/risk_estimation/random_accurate_runs_adaptive.py), then with `--day 8`, and then without `--day` | the stage `train` of `random_accurate_runs_small_set.py`, and for the stage `practice` also the runs of `verified_actions.py`, `random_accurate_runs.py`, `random_accurate_runs_day4.py`, and `warm_start_ac.py` | 4 h 3 min and 4 h 26 min for the two days, run at the same time (about 10 processes each), and a few seconds for both together |
| [`risk_estimation/all_outages_baseline.py`](../ac_model_studies/risk_estimation/all_outages_baseline.py) | the stage `test` of `random_accurate_runs_adaptive.py` for both days and the stage `train` of `random_accurate_runs_small_set.py` | 56 min (2 processes for the new AC runs, one for the rest) |
| [`risk_estimation/random_accurate_runs_further_outages.py --stage train --out build/day_ac_further_outages`](../ac_model_studies/risk_estimation/random_accurate_runs_further_outages.py), then with `--stage practice` and `--stage test` and the same folder | the dispatches of days 1, 2, and 7 that `random_accurate_runs_small_set.py` and `random_accurate_runs_adaptive.py` store (`build/day_ac_routing_small/schedules.pkl` and `build/day_ac_adaptive/day7/schedules.pkl`); without them, it computes these dispatches with the same functions, which was not tested | 231 s, 653 s, and 2 h 49 min (24 processes) |
| [`risk_estimation/random_accurate_runs_2000_bus.py --stage test`](../ac_model_studies/risk_estimation/random_accurate_runs_2000_bus.py) | the data file `case_ACTIVSg2000.m` in place of `case118.m` | 3,664 s (28 processes) |
| [`risk_estimation/other_operating_points_2000_bus.py --stage practice`](../ac_model_studies/risk_estimation/other_operating_points_2000_bus.py) | `random_accurate_runs_2000_bus.py` in the same folder, unchanged | 842 s (8 processes); the stage `test` has not been run |
| [`risk_estimation/random_accurate_runs_2000_bus_points.py --stage test --points FILE`](../ac_model_studies/risk_estimation/random_accurate_runs_2000_bus_points.py) | `random_accurate_runs_2000_bus.py` in the same folder, unchanged, the file of the operating points, and the file `random_accurate_runs_2000_bus_points_score.json` with the trees of its score, which is not part of this repository | 12,722 s (18 processes) |
| [`preventive_actions/verified_actions_random_accurate_runs.py`](../ac_model_studies/preventive_actions/verified_actions_random_accurate_runs.py), then with `--stage repeat`, `day4`, and `level` | `verified_actions.py`, `random_accurate_runs.py`, and `random_accurate_runs_day4.py` for the stage `day4` | about 17 min (14 processes) |
| [`risk_estimation/variance_and_missed_share.py`](../ac_model_studies/risk_estimation/variance_and_missed_share.py), then with `--stage unbiased` | `random_accurate_runs_level.py`, `verified_actions_random_accurate_runs.py`, and the scripts that they need | 170 s and 52 s (5 and 4 processes) |
| [`preventive_actions/n1_dispatch_with_risk_limit.py --stage day4`](../ac_model_studies/preventive_actions/n1_dispatch_with_risk_limit.py) | | 19 min (15 processes) |
| [`preventive_actions/cvar_limit_day4.py`](../ac_model_studies/preventive_actions/cvar_limit_day4.py) | `random_accurate_runs_day4.py`, `n1_dispatch_with_risk_limit.py --stage day4` | 25 min (32 processes) |
| [`preventive_actions/n1_dispatch_double_outages.py`](../ac_model_studies/preventive_actions/n1_dispatch_double_outages.py), then with `--day 4` | `verified_actions.py`, `n1_dispatch.py`, `n1_dispatch_with_risk_limit.py`, and for day 4 also the stage `day4` of the last one, `random_accurate_runs_day4.py`, and `cvar_limit_day4.py` | 3 h 5 min and 2 h 46 min (8 processes) |
| [`preventive_actions/threshold_sensitivity_n1.py`](../ac_model_studies/preventive_actions/threshold_sensitivity_n1.py) | `n1_dispatch_double_outages.py` for days 3 and 4 and the scripts that it needs | 78 min (24 processes) |
| [`risk_estimation/nested_levels_training.py`](../ac_model_studies/risk_estimation/nested_levels_training.py) | with `--day 1` and `--day 2`, the stages `secure` of `n1_dispatch.py` and `dispatch` of `n1_dispatch_double_outages.py`, and for day 2 `verified_actions.py --quick` | about 11 core-hours for its AC and fast runs, and about 3 min for the fits (1 process) |
| [`risk_estimation/nested_levels.py`](../ac_model_studies/risk_estimation/nested_levels.py), then with `--day 4`, and then with `--stage tables` | `n1_dispatch_double_outages.py` for days 3 and 4 and the scripts that it needs | 6 h 43 min (32 processes) |
| [`risk_estimation/nested_levels_supplement.py`](../ac_model_studies/risk_estimation/nested_levels_supplement.py) | `nested_levels.py` with all stages, `nested_levels_training.py` for its last lines, and for its part 2 the new direct runs of `nested_levels_reference.py` in the next row | under a minute (1 process) |
| [`risk_estimation/nested_levels_reference.py`](../ac_model_studies/risk_estimation/nested_levels_reference.py) | `nested_levels.py` for days 3 and 4 | 288 million AC runs, made by another program with the function and the seeds of this script in 1 h 43 min for day 4 and 1 h 41 min for day 3 (24 processes); `--only_tables` then printed the outcome of its rules from the stored runs in under a second |
| [`risk_estimation/nested_levels_screened.py --stage run`](../ac_model_studies/risk_estimation/nested_levels_screened.py), then with `--stage direct` and `--stage tables` | `nested_levels.py` for day 4 and the scripts that it needs, and for the stage `direct` also the new direct runs of `nested_levels_reference.py --days 4` | 1 h 55 min for the stage `run` (24 processes), 24 s for `direct`, and under a second for `tables` |
| [`risk_estimation/nested_levels_complete.py`](../ac_model_studies/risk_estimation/nested_levels_complete.py) | `nested_levels_screened.py` with all stages | 57 s for the new inputs and 680 s for the real runs (24 processes) |
| [`risk_estimation/nested_levels_screened_training.py`](../ac_model_studies/risk_estimation/nested_levels_screened_training.py) | `nested_levels_training.py`; the other scripts read the stored score and do not need it | 82 s (5 processes) |
| [`preventive_actions/utility_outage_rates.py`](../ac_model_studies/preventive_actions/utility_outage_rates.py) | `n1_dispatch.py`, `n1_dispatch_with_risk_limit.py` with both stages, `cvar_limit_day4.py` | 49 min (14 processes), and 35 min for `--stage added` (20 processes) |
| [`preventive_actions/n1_dispatch_verified_hours.py`](../ac_model_studies/preventive_actions/n1_dispatch_verified_hours.py) | `verified_actions.py`, `n1_dispatch.py`, `n1_dispatch_with_risk_limit.py` with both stages, `random_accurate_runs_day4.py`, `cvar_limit_day4.py`, `utility_outage_rates.py` | 82 min (30 processes) |
| [`preventive_actions/double_outage_limits_utility_rates.py`](../ac_model_studies/preventive_actions/double_outage_limits_utility_rates.py) | the dispatches S and F that `n1_dispatch_double_outages.py` chose for days 3 and 4 (`build/day_ac_n1_double/` and `build/day_ac_n1_double_day4/`), for the test also the stored stages of day 3 that `n1_dispatch_double_outages.py` reads, and the runs of `utility_outage_rates.py` in `build/day_ac_utility_rates/` (its stage `added` is not needed) | 22 min (18 processes) |
| [`preventive_actions/no_outage_runs_double_limits.py`](../ac_model_studies/preventive_actions/no_outage_runs_double_limits.py) | `utility_outage_rates.py` with its stage `added`, `n1_dispatch_double_outages.py` for days 3 and 4, and the stored runs of `double_outage_limits_utility_rates.py` in `build/day_ac_n1_double_utility/` | 61 min (18 processes) |
| [`model_tests/propagation_of_outages.py`](../ac_model_studies/model_tests/propagation_of_outages.py) | the scripts in the row of `n1_dispatch_verified_hours.py`, or only `n1_dispatch.py --day 1` and `--day 2` with `--design` or `--quick` | 4 min (28 processes) |
| [`preventive_actions/further_outages_as_in_records.py --out build/further_outages_as_in_records`](../ac_model_studies/preventive_actions/further_outages_as_in_records.py) | `utility_outage_rates.py`, `n1_dispatch_double_outages.py` for days 3 and 4, and the scripts that they and `propagation_of_outages.py` need | 71 min (16 processes) |
| [`preventive_actions/no_outage_runs_further_outages.py --results build/further_outages_as_in_records --out build/no_outage_runs_further_outages`](../ac_model_studies/preventive_actions/no_outage_runs_further_outages.py) | `further_outages_as_in_records.py` with all stages | 1 h 58 min (24 processes) |
| [`preventive_actions/missed_share_and_action_cost.py`](../ac_model_studies/preventive_actions/missed_share_and_action_cost.py) | `n1_dispatch.py`, `n1_dispatch_with_risk_limit.py` with both stages, `cvar_limit_day4.py`, `utility_outage_rates.py`, also with `--stage added`, and tables that are stored in the repository | about 2 min (1 process) |
| [`preventive_actions/risk_outside_secure_operation.py --stage runs --day 3`](../ac_model_studies/preventive_actions/risk_outside_secure_operation.py), then with `--day 4`, and then with `--stage tables`, `repeat`, and `added` | `n1_dispatch.py`, `n1_dispatch_with_risk_limit.py` with both stages, `cvar_limit_day4.py` | 50 min and 41 min for the runs of the two days (6 processes), 25 min for `repeat`, and under a minute for `tables` and `added` |
| [`preventive_actions/guarantee_cost.py`](../ac_model_studies/preventive_actions/guarantee_cost.py), then with `--stage resample` | | 29 min (14 processes) |
| [`preventive_actions/guarantee_cost_day4.py --stage runs`](../ac_model_studies/preventive_actions/guarantee_cost_day4.py), then `analysis`, `direct`, and `parts` | `guarantee_cost.py` for the stage `analysis` | 45 min in all (20 processes) |
| [`preventive_actions/net_load_rule.py`](../ac_model_studies/preventive_actions/net_load_rule.py), then with `--stage new`, `value`, and `cost` | `guarantee_cost_day4.py` | 36 min in all (10 processes) |
| [`error_bounds/bound_coverage.py`](../ac_model_studies/error_bounds/bound_coverage.py), then with `--stage added` | `random_accurate_runs_level.py`, `verified_actions_random_accurate_runs.py`, and the scripts that they need | 20 min and 8 min (8 processes) |
| [`error_bounds/bound_coverage_floor.py`](../ac_model_studies/error_bounds/bound_coverage_floor.py) | `random_accurate_runs_level.py` and the scripts that it needs | 32 min (10 processes) |
| [`error_bounds/joint_calibration_ac.py`](../ac_model_studies/error_bounds/joint_calibration_ac.py), then with `--stage nested`, and both again with `--repeat` | `verified_actions.py`, `random_accurate_runs_day4.py` | about 11 min in all (9 processes) |
| [`stress_variables/stress_variables_by_season.py --data test`](../ac_model_studies/stress_variables/stress_variables_by_season.py) | | 96 min (11 processes) |
| [`stress_variables/voltage_margin.py --data test`](../ac_model_studies/stress_variables/voltage_margin.py) | `stress_variables_by_season.py --data test` | 196 s (8 processes) |
| [`stress_variables/stress_variables_new_seasons.py --data test`](../ac_model_studies/stress_variables/stress_variables_new_seasons.py) | `stress_variables_by_season.py --data test` and `voltage_margin.py --data test`, whose stage results must have the SHA-256 values in its code | 207 s until the predictions are stored and 3,275 s for the runs (18 processes) |

The five learned scores are stored in [`cascade_models/`](../cascade_models/). The stages `design` of `random_accurate_runs.py` and `train` of `random_accurate_runs_small_set.py` fit a score only if its file does not exist. `nested_levels_training.py` stores its two scores in `build/nested_levels/training/` and says whether their trees equal the stored ones. `nested_levels_screened_training.py` stores its score in `build/nested_levels_screened/training/` and compares it with the stored one, from which it differs slightly. The training runs are not part of the repository, and a score fitted to new training runs can differ slightly from the stored one.

The three scripts whose names contain `2000_bus` need no stored results of other scripts. `random_accurate_runs_2000_bus_points.py` compares the SHA-256 of `random_accurate_runs_2000_bus.py` and of its score file (92ae61a1c9b30972d4bfaede642aaccf7b1df554d5794b1f9ea990f7ddc1764a) and stops if one differs. The score file holds the 300 trees that were fitted once to the AC runs of its design, and it is not part of this repository, so this script cannot run from the repository alone. Its test read the operating points from a file with these lines, whose SHA-256, with the final line break, is dd9caaec3b6296f81efff78b11c625a45112c3ff2bc6b08e601e1cf0bd5e04d0, as in the first line of its log.

```json
[{"name": "P1", "load": 1.04, "wind": 0.9, "solar": 0.5},
 {"name": "P2", "load": 1.02, "wind": 0.8, "solar": 1.0},
 {"name": "P3", "load": 0.97, "wind": 1.0, "solar": 0.0},
 {"name": "P4", "load": 0.93, "wind": 0.9, "solar": 0.0},
 {"name": "P5", "load": 0.92, "wind": 1.0, "solar": 1.0}]
```

## Options

- `--procs N` sets the number of worker processes of `rare_failure_mode.py` and of the studies with the cascade models except `hourly_risk.py`, `missed_share_and_action_cost.py`, and `nested_levels_supplement.py`, which run in one process. `joint_calibration.py` and `synthetic_actions_test.py` do not have this option and start up to 20 and 12 processes.
- `--stage NAME` runs one stage of a study. `action_cvar_one_hour.py` and `ac_model_tests.py` take the name as their first argument. Each stage stores its results in `build/`, so a later stage can be repeated alone. The docstring of a script lists its stages.
- `--quick` runs a small test of the code and writes no table. Most scripts use other seeds for it, and some use those of the full run. The docstring of a script says whether it has this option, and `variance_and_missed_share.py` has `--stage quick` instead. If a script needs the stage results of another one, its small test can need them too. For example, `actions_day.py --quick` reads those of `stratified_sampling_day.py --quick`, and `verified_actions.py --quick` reads those of `actions_day.py --quick`. `cvar_limit_day4.py --quick` tests the code on the first test day, so it reads the results of `verified_actions.py`, `n1_dispatch.py`, and `n1_dispatch_with_risk_limit.py` for that day. In `random_accurate_runs_small_set.py`, `--stage test --quick` reads the training runs of the stage `train`, and `--stage bound --quick` reads the results of the full stage `test`. One script is different from the others. `hourly_risk.py --quick` overwrites `hourly_risk_results.json`, so it should run only in a copy of the repository.
- `hourly_risk.py --figs-only` draws `hourly_risk.pdf` (exceedance curves at 7, 12, and 19 h) and `subset_simulation.pdf` (subset simulation against direct Monte Carlo) from `hourly_risk_results.json`.
- `--reuse` starts `stratified_sampling_one_hour.py`, `action_one_hour.py`, and `random_accurate_runs_one_hour.py` from the stage results that a full run stored in `build/`. The first two then write their tables again in about 10 s and about a minute.
- `--until HH:MM` limits the computing time of `trip_thresholds.py`, `guarantee_cost.py`, or `net_load_rule.py`, since the runs end at this time of the day. `--chain-until HH:MM` does the same for the choice of the actions in `trip_thresholds.py`. The archived run of `trip_thresholds.py` had both limits, and `trip_thresholds_rest.py` completes the part of the study that they cut off. The archived run of `guarantee_cost.py` had the first limit, and its runs were complete before it.
- The timing stages of `stratified_sampling_day.py` (`--stage time`) and `ac_model_tests.py` (`time118` and `time2000`) need an idle computer. `ac_model_tests.py` refuses a timing on a busy one. Its stage `tables` reads the stored run times only with the same `--procs` as in the timing stages, where every number above 8 counts as 8.
- `random_accurate_runs_one_hour.py` measures run times. With `--wait-idle M` it first waits up to M minutes for an idle computer.
- `all_outages_baseline.py` uses `--procs` for its new AC runs only. It does not repeat these runs and the calculation of the baselines that learn if their results are stored in `build/day_ac_all_outages/`.
- `random_accurate_runs_further_outages.py` needs `--out FOLDER`, the same folder for all its stages, and writes nothing elsewhere. Its table by hour is `day7/hours.dat` in this folder, which the repository holds as `tables/ac_model_studies/day7_ac_further_outages.dat`. `--stage tables` prints the tables, the outcome, and the last line again from the stored files. `--repo ROOT` names the root of the repository if the script lies elsewhere. `--design` and `--size N` give the training runs other seeds and divide the numbers of runs by N, for tests of the code, and the stage `test` refuses both. An interrupted stage goes on with the same random numbers.
- `nested_levels.py` runs one day at a time. With `--stage run`, the options `--hours 5 --kinds S --name test` repeat the estimates of single hours and dispatches in a folder of their own, and `--reps` sets their number. `--models` names a folder with other scores. A stored hour is not repeated.
- `nested_levels_screened.py` runs day 4 unless `--day` names another day. With `--stage run`, the options `--hours`, `--kinds`, and `--name` repeat single hours and dispatches in a folder of their own, `--reps` sets the number of their estimates, and `--seed_shift` gives other random numbers for design runs. With `--partial`, the stage `direct` goes on with the stored estimates and direct runs alone. `nested_levels_complete.py` has the stages `inputs`, `runs`, and `tables`, and the options `--risks`, `--lots`, `--seed_shift`, and `--partial` for design runs. Both scripts write their tables into `tables/` only for the folder `day<d>` of the day that they run, and otherwise into their folders in `build/`.
- `nested_levels_training.py --day1` fits the second score to the runs of day 1 alone, for the design test on day 2. `nested_levels_reference.py --only_tables` prints the results of stored runs, and `--runs`, `--days`, and `--kinds` choose other sizes, days, and dispatches.
- `missed_share_and_action_cost.py --part 1 3` prints only the named parts of this script.
- `risk_outside_secure_operation.py --day 2`, with the stage `runs` and then `tables`, repeats the trial of this script on the design day with small sizes. It needs the runs of `n1_dispatch.py --day 2` and writes no table.
- `propagation_of_outages.py --design` runs the design days 1 and 2 with other seeds. `--quick` does the same with fewer runs. Both need the runs of `n1_dispatch.py --day 1` and `--day 2`, have no verified actions, and write their tables into `build/`.
- `random_accurate_runs_2000_bus.py`, `other_operating_points_2000_bus.py`, and `random_accurate_runs_2000_bus_points.py` have the stages `practice`, a reduced run with design seeds that checks the code, and `test`. `--out FOLDER` sets the folder of their results, which is otherwise `build/` followed by the name of the script and the stage. The same command, given again, goes on after the last stored part. `random_accurate_runs_2000_bus_points.py` needs `--points FILE`, a JSON list of operating points with values relative to the case file, and its stage `practice` is meant for the five design points of its docstring. The environment variable `CASCADE_REPO` names the root of the repository and `FIRST_DIR` the folder of `random_accurate_runs_2000_bus.py`. Neither is needed in the layout of this repository.
- `further_outages_as_in_records.py` needs `--out`, and `no_outage_runs_further_outages.py` needs `--out` and `--results` with the folder of the first one. `further_outages_as_in_records.py --stage propagation`, `risk`, or `attempts` runs one stage, and `--stage tables` prints all results again from the stored files and names what is missing. `--days 1,2` runs the design days with other seeds, and the stages `fit` and `tests` and the options `--hours`, `--scale`, `--limit`, `--keys`, `--design`, and `--stored` belong to these days only. `--double` names another root of the repository with the stored dispatches S.
- `--only_tables` makes `threshold_sensitivity_n1.py`, `no_outage_runs_further_outages.py`, and `no_outage_runs_double_limits.py` print their results from the stored runs. `threshold_sensitivity_n1.py --runs N --days 3` sets the number of runs for each hour and dispatch and the days.
- `double_outage_limits_utility_rates.py --stage tables` prints its results from the stored runs, and `--stage test` repeats only its test at 3 h of day 3. With `--stage runs`, a stored hour is not run again.
- `stress_variables_new_seasons.py --data test` runs the test. `--data functional`, the default, is a test of the code in which the two old winter days take the place of the new days and the models are fitted on the other three seasons, and `--data old` predicts each season of the old hours from the other three without a run. With every value of `--data`, the script first compares `dl/case118.m` and the ten stage results of `stress_variables_by_season.py --data test` and `voltage_margin.py --data test` in `build/` with the SHA-256 values in its code and stops if one differs. `--runs N` sets the number of runs for each hour and family of the functional test, a multiple of 2,500, and `--no_runs` stops when the predictions are stored, before the first run. `--out FOLDER` sets the folder of its results, by default `build/stress_variables_new_seasons/` followed by the value of `--data`, and the script writes nothing elsewhere. Its table is `stress_variables_new_seasons.dat` in this folder, which the repository holds as `tables/ac_model_studies/stress_variables_new_seasons.dat`. `--root ROOT` names the root of the repository if the script lies elsewhere, and then `--out` is needed. The same command goes on after an interruption, with the same random numbers.
- `synthetic_actions_test.py large` runs the larger test described in [RESULTS.md](RESULTS.md#verified-actions-on-a-synthetic-limit-state-method_benchmarkssynthetic_actionspy).

## The exporter of the benchmark tables

`export_benchmark_tables.py` copies the code to `build/pgf_run/`, runs `joint_calibration.py`, `surrogate_bias_and_cost.py`, `warm_start.py`, `early_stopping.py`, and `hourly_risk.py --figs-only` there unchanged, and records their Matplotlib calls. It writes one table for each plotted series, further tables with the same data in other forms, and the file `tables/manifest.json` with the axes, ticks, labels, and styles. It deletes or overwrites no table of another script. If PyMuPDF is installed, it also compares the PDFs with [`summary_figure/reference_figures/`](../summary_figure/reference_figures/). With `--export-only` it writes the tables again from the records of the last run in `build/pgf_capture/`. With `--only b,c` it runs only the named plots, and the manifest then lists the plots that have a record. With the tested versions, a new run of all plots changes only the time stamp, the recorded runtimes, and the object ids in the manifest.

## Seeds

Every random number comes from seeds that are set in the scripts. The docstring at the top of each script states its method and its settings. This table uses the words of [RESULTS.md](RESULTS.md), and the table at the top of RESULTS.md lists the words that the scripts use instead.

| Script | Seeds |
|---|---|
| `hourly_risk.py`, `joint_calibration.py`, `warm_start.py` | 20261021 |
| `surrogate_bias_and_cost.py`, `early_stopping.py` | 20261018 |
| `variance_safeguard.py`, `declared_variance.py` | 20261018 for the sequences, 45001 for the preliminary samples, 45002 for the inflation factor |
| `rare_failure_mode.py` | 49401 to 49403 |
| `synthetic_actions.py` | 46001 to 46007 and 46101 for the replications, 46301 and 46302 for the bootstrap |
| `synthetic_actions_test.py` | 46201 and 46202, or 46211 and 46212 with `large` |
| `model_form.py` | 20261212, and 20261213 for the bootstrap |
| `stratified_sampling_one_hour.py` | 20261210 to 20261217 |
| `stratified_sampling_day.py` | 20261221 to 20261225 (reference, repetitions, joint test, bootstrap, run times) |
| `random_accurate_runs_one_hour.py` | 48001 to 48005 |
| `action_one_hour.py` | 20261211 for the pool, 47001 to 47005 for the replications, 47101 for the test of the sampler |
| `action_cvar_one_hour.py` | 2026121201 to 2026121206 |
| `actions_day.py` | 20261231 for the procedure, 20261233 for the direct runs that confirm the result |
| `n1_dispatch_day.py` | 20261241 |
| `ac_model_tests.py` | 2026121231 to 2026121235 |
| `random_accurate_runs.py` | 20261301 to 20261303 (inputs and choice of the AC runs, run times, bootstrap), 101, 102, and 201 for the training runs |
| `random_accurate_runs_day4.py` | 20261321 to 20261325 (inputs and choice of the AC runs, run times, bootstrap, direct runs, bootstrap over both days) |
| `random_accurate_runs_level.py` | 20261351 for the bootstrap |
| `random_accurate_runs_gains.py` | 20261395 for the intervals, 20261396 for their coverage |
| `random_accurate_runs_missed.py` | 20261310 for the bootstrap |
| `random_accurate_runs_small_set.py` | 20261461 to 20261472 (training runs, choice of the AC runs, inputs, times, bootstrap, direct runs, gains, sequences, preliminary samples, resamples of the hours) |
| `warm_start_ac.py` | 20261481 to 20261483 (chains, processor time, resamples), each with the day; `--quick` adds 5,000 to the first two |
| `random_accurate_runs_adaptive.py` | 20261601 to 20261605 (direct runs, chains, inputs for the comparison with the first score, processor time, resamples), each with the day; the stage `practice` adds 5,000 |
| `all_outages_baseline.py` | 20261751 with the day and the hour (new AC runs), 20261214 (resamples), 20261215 (baselines that learn), and the seeds of the stored direct runs |
| `random_accurate_runs_further_outages.py` | 20261911 to 20261915 (direct runs, chains, inputs for the rules that learn nothing during the day, processor time, resamples), each with the day and, where needed, the chain, the hour, and the lot; 20261916 and 20261917 (the two rounds of training runs) with the day and the hour; the stage `practice` and the option `--design` add 9,000,030 |
| `random_accurate_runs_2000_bus.py` | 20271801 (direct runs), 20271802 (repetitions and timed runs), 20271803 (resamples); the stage `practice` uses 20272801 to 20272803 |
| `other_operating_points_2000_bus.py` | 20271810 + 10 j + 1 (direct runs), + 2 (repetitions and timed runs), and + 3 (resamples) for the operating point j = 1 to 4; the stage `practice` uses 20272810 + 10 j + 1 to 3 |
| `random_accurate_runs_2000_bus_points.py` | 20271900 + 10 j + 1 (direct runs), + 2 (repetitions and timed runs), and + 3 (resamples) for the operating point j = 1, 2, ... in the order of the file; the stage `practice` uses 29274900 + 10 j + 1 to 3 |
| `nested_levels.py` | 20261700 (screening), 20261701 (estimates, also with their number), and 20261702 (levels of the earlier classifiers), each with the day, the hour, and the dispatch, and 20261703 (resamples) |
| `nested_levels_training.py` | 4242 (rounds 0 to 2), 909 (errors of the ranking), 4343 (round 3), each with the day, the hour, and the dispatch, 20261700 (screening), and 0 to 2 (fits) |
| `nested_levels_supplement.py` | 20261705 (resamples of part 4), 918273 (part 5) |
| `nested_levels_reference.py` | 20261704 with the day, the hour, and the dispatch |
| `nested_levels_screened.py` | 20261731 (screening) and 20261732 (estimates, through `nested_levels.py`, also with their number), each with the day, the hour, and the dispatch, and 20261733 (resamples); `--seed_shift` adds to the first two |
| `nested_levels_screened_training.py` | 0 (fit) |
| `nested_levels_complete.py` | 20261921 (new inputs) and 20261922 (real runs, also with the number of the task), each with the day, the hour, and the dispatch, and 20261923 (resamples); `--seed_shift` adds to all three. The design runs and tests on day 3 used 29261941 to 29261974 |
| `stratified_design.py` | 20261271 to 20261277 (direct runs, allocation runs, main stage, times, bootstrap, design of `verified_actions.py`, test of the early end), 777001 and 777002 (direct runs of days 1 and 2) |
| `stratified_design_second_reference.py` | 20261278 and 20261279 |
| `stratified_design_parts.py` | 20261256 (the allocation runs of `verified_actions.py`) and 20261257 |
| `variance_and_missed_share.py` | 20261411 (resamples, splits, and the test of the intervals), 20261412 (synthetic tests) |
| `verified_actions.py` | 20261251 to 20261256 (procedure, direct runs that confirm the result, least-cost dispatch, lower trip thresholds, settings of `actions_day.py`, allocation runs) |
| `verified_actions_counts.py` | 20261258 |
| `verified_actions_random_accurate_runs.py` | 20261331 to 20261334 (levels, test, synthetic sequences, bootstrap) |
| `n1_dispatch.py` | 20261373 (20261371 and 20261372 on the design days) |
| `n1_dispatch_with_risk_limit.py` | 20261341 (first test day), 20261342 (second test day), 20261343 (`--quick`) |
| `n1_dispatch_double_outages.py` | 20261503 (day 3), 20261504 (day 4), 20261501 and 20261502 (design days 1 and 2), 20261511 and 20261512 (stage `tests`) |
| `cvar_limit.py` | 20261281 for the test, 20261282 for the bootstrap, 20261283 for the design stage, 20261284 to 20261286 for the earlier runs of `--quick`, whose other seeds are 1,000 higher |
| `cvar_limit_day4.py` | 20261451 for the test, 20261452 for the N-1 dispatch, 20261453 for the bootstrap, 1,000 more for `--quick` |
| `utility_outage_rates.py` | 20261491 (runs), 20261492 (stage `added`), 1,000 more for `--quick` |
| `n1_dispatch_verified_hours.py` | 20261771 with the day and the hour (runs without an outage), and the seeds of the stored direct runs |
| `double_outage_limits_utility_rates.py` | 20261491 with the day, the hour, and the group, the seed of the runs of `utility_outage_rates.py`, so that S, F, and the two dispatches of that script face the same inputs and outages |
| `no_outage_runs_double_limits.py` | 20261492, the seed of the stage `added` of `utility_outage_rates.py`, so that the dispatches face the same inputs without an outage |
| `propagation_of_outages.py` | 20261531 (days 3 and 4) and 20269531 (design days, also for `--quick`), each with the day, the hour, and the number of branches out |
| `further_outages_as_in_records.py` | 20261901 (propagation), 20261902 (risk), 20261903 (attempts), each with the day, the hour, and the group; 29261911 to 29261915 on the design days, and 29261920 and above for other design runs |
| `no_outage_runs_further_outages.py` | 20261951 with the day, the hour, and the part (the same inputs for all dispatches); 29261951, 29261952, and 29261981 and above for tests of the code |
| `missed_share_and_action_cost.py` | 20261601 with the number of the part (tests of equal shares, simulations of the intervals and of the sequential test) |
| `risk_outside_secure_operation.py` | 20261501 with the day, the hour, and the kind of the runs (new inputs and outages), 20261502 (bootstrap), 990005 (stage `repeat`), and the seeds of the stored direct runs |
| `trip_thresholds.py`, `trip_thresholds_rest.py` | 20261401, 20261402, 20261403 (`--quick`) |
| `threshold_sensitivity_n1.py` | 20261721 (day 3) and 20261722 (day 4), one child for every dispatch, and 20261723 for the resamples |
| `guarantee_cost.py` | 20261361 to 20261364 (inputs, sampling of the AC runs, simulation for the probability, simulation for the CVaR) |
| `guarantee_cost_day4.py` | 20261431 to 20261434 (inputs, sampling of the AC runs, simulation, tests and division into halves) |
| `net_load_rule.py` | 20261441 (resampling), 20261442 (tests; the new inputs add 1,000 to 3,000) |
| `bound_coverage.py` | 20261381 to 20261384 (sequences, preliminary samples, resamples of the hours, `--quick`) |
| `bound_coverage_floor.py` | 20261385 to 20261387 (sequences, preliminary samples, resamples of the hours) |
| `joint_calibration_ac.py` | 20261421 (inputs), 20261422 (splits), 20261423 (`--quick`); the repetition adds 1,000 |
| `stress_variables_by_season.py` | 20261261 (AC runs) and 20261262 (DC runs), and these plus 1,000 for the design days |
| `voltage_margin.py` | 20261263 for the sampling error (the margins use no random numbers) |
| `stress_variables_new_seasons.py` | 20261861, 20261862, and 20261865 (runs of the three parts), 20261863 (inputs for the shares of first trips), and 20261864 (redrawn failures); the functional test and `--data old` add 9,000,000 |

`numbers_of_runs.py` uses no random numbers, and `failure_depth.py` repeats runs of `verified_actions.py` with the seeds of that script.

## Tests of reproducibility

Byte-for-byte agreement needs the package versions given under [Setup](#setup). All tests were made on macOS.

**First tests**
- `surrogate_bias_and_cost.py`, `joint_calibration.py`, `warm_start.py`, `early_stopping.py`, `synthetic_actions.py`, `synthetic_actions_test.py`, `declared_variance.py`, `export_panel_a.py`, and `hourly_risk.py --figs-only` were run again from a clean copy of the repository. They reproduced every number in [RESULTS.md](RESULTS.md) that they print.
- `export_benchmark_tables.py`, `export_panel_a.py`, and `synthetic_actions.py` rewrote all tables that they write (31, 4, and 6) byte for byte in clean copies.
- `variance_safeguard.py` and `numbers_of_runs.py` reproduced their stored output apart from the runtime. This test covered only the first part of `numbers_of_runs.py`, since its second and third parts were added later.

**Later tests.** Each run of the first three items used its own copy of the repository and started from a directory outside of it. Together these runs wrote again 175 of the 177 tables that the repository held at that time. Every table was identical byte for byte to the stored one.
- **Full runs, 103 tables.** The ten scripts in `method_benchmarks/`, the three in `summary_figure/`, `hourly_risk.py`, and `model_form.py` were run in full. Where a log is stored, the printed lines equal it apart from runtimes. The file `hourly_risk_results.json` holds the same values apart from runtimes. The five PDF files of the exporter equal those in `reference_figures/` apart from their creation dates.
- **Runs from stored stage results, 72 tables.** A further 36 scripts repeated their analysis with the stage results of the archived runs, which are not part of the repository. Where a log is stored, the numbers that they printed equal those of the log apart from measured run times, with one exception. In `random_accurate_runs_missed.py` and `random_accurate_runs_day4.py`, the bootstrap intervals of the ratio from the direct failures depend on the order in which the worker processes finish, so their last digits change from run to run.
- **Small tests.** Apart from the two scripts of the next item, 24 scripts have a small test (`--quick` or `--stage quick`). Each of them ran through it without an error and wrote no table.
- **Two further scripts, the other 2 tables.** `warm_start_ac.py` and `utility_outage_rates.py` were tested separately. Each ran through its small test without an error and repeated its analysis from the stored stage results. Both tables are identical byte for byte to the stored ones, and the printed lines differ from the logs only in times.
- **Two scripts added later, 3 tables.** `random_accurate_runs_adaptive.py` (the command without `--day`) and `n1_dispatch_double_outages.py` (`--stage tables` for both days) repeated their analysis from their stored stage results in a copy of the repository. The three tables are identical byte for byte to the stored ones. The lines that these commands print differ from those of the logs only in times and in the outcome at the end of the log of day 3, which was printed before the runs of day 4 were complete. These scripts have no small test.
- **Two further scripts added later, 2 tables.** `missed_share_and_action_cost.py` and `risk_outside_secure_operation.py` (`--stage tables` and `--stage added`) repeated their analysis from the stored stage results in a copy of the repository. The two tables are identical byte for byte to the stored ones, and the printed lines differ from those of the logs only in times. For `risk_outside_secure_operation.py`, 18 h of day 3 and 19 h of day 4, 6 h of day 3 and 17 h of day 4 in the stage `repeat`, and the trial on day 2 were also run again from their seeds. All stored results of these runs are the same apart from processor times and the order of the records, which follows the worker processes. These scripts have no small test.
- **A further script, 1 table.** `all_outages_baseline.py` ran in full in one copy of the repository, which gave the stored log and table. In another copy, it ran with the stored new AC runs of its first version. Both runs gave the same table byte for byte, and their printed lines differ only in times and where the second run reads the new AC runs. These AC runs come from the same seeds in both versions and have the same failures for every outage and hour. This script has no small test.
- **Two more scripts, 5 tables.** `n1_dispatch_verified_hours.py` and `propagation_of_outages.py` (both with `--stage tables`) repeated their analysis from the stored runs in a fresh copy of the repository. The five tables are identical byte for byte to the stored ones, and the printed lines differ from those of the logs only in times. All numbers equal those of the first versions of the two scripts, which made the runs. Parts of these runs were made again from their seeds, all 1,800,000 runs at 12 h of day 3 for `n1_dispatch_verified_hours.py` and all inputs at 12 h of day 3 and at 19 h of day 4 (95,742 cascades) for `propagation_of_outages.py`. All stored results of these parts are the same apart from processor times. The small test of `propagation_of_outages.py` ran through without an error and gave the values of the design days in its docstring. The other script has no small test.
- **Nested levels, 1 table.** `nested_levels.py --stage tables` and `nested_levels_supplement.py` repeated their analysis from the stored stage results in a copy of the repository. The table is identical byte for byte to the stored one, and the lines of the results are the same as in the first output. All estimates at 5 h of day 3 for dispatch S and at 14 h of day 4 for the N-1 dispatch, 30 in all, were run again from their seeds with the scores from the npz files. All numbers of these 30 estimates are the same as in the first run. On all 434,688 training inputs and 120,000 random ones, these scores equal those of scikit-learn to the last digit. `nested_levels_training.py` repeated the fits from the stored training runs, with the same trees, and 24 dispatches (four of each step with AC runs) from their seeds, with the same results. The command of `nested_levels_reference.py` has not been run for its direct runs, which another program made with its function and seeds (see the order of the runs). With `--only_tables`, it printed the outcome of its rules from the stored new direct runs in a copy of the repository, started from a directory outside of it, with Python 3.10.9, NumPy 1.24.2, and SciPy 1.10.1. Its log holds these lines, which equal those that the function `tables` of its stored version printed in a process of the second calculation. With the same runs in the copy, `nested_levels_supplement.py` printed the 43 lines of `nested_levels_supplement_new_direct_runs.log` unchanged and then its part 5, which equals that of `nested_levels_supplement.log` apart from its last two lines, since the copy did not hold the stored runs of `nested_levels_training.py`. These scripts have no small test.
- **Nested levels with a corrected score, 2 tables.** `nested_levels_screened.py --stage tables` and `nested_levels_complete.py --stage tables` repeated their analysis from the stored stage results of day 4 in a copy of the repository, with Python 3.10.9, NumPy 1.24.2, and SciPy 1.10.1. Both tables are identical byte for byte to the stored ones. The lines that the first script prints equal those of the stage `tables` in its log. Those of the second script equal its log apart from the first line, which names the stage, the date, and the hashes of the present scripts. The estimates, the new inputs, and the real runs were not made again.
- **Not repeated.** The long runs behind the other stored stage results were not repeated in full.

In every run, `declared_variance.py` and `variance_safeguard.py` compare their sequences with the stored tables of `early_stopping.py`.
