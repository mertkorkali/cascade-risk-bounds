# Studies with the AC model

These scripts run the preliminary AC cascade model, [`ac_cascade_model.py`](../cascade_models/ac_cascade_model.py), on the IEEE 118-bus system. Three scripts in `risk_estimation/`, whose names contain `2000_bus`, run it on the synthetic Texas system ACTIVSg2000 with 2,000 buses instead. It is not a validated cascade simulator, and all risks and costs hold within this model. Panel letters refer to the [summary figure](../README.md#summary-figure).

| Folder | Question | Scripts |
|---|---|---|
| [`model_tests/`](model_tests/) | Does the AC model reproduce published power-flow solutions, how long does one run take, how does its risk differ from that of the DC model, and do outages propagate in it as in the outage records of a utility? | 2 |
| [`risk_estimation/`](risk_estimation/) | How many fewer AC runs does a risk estimate need with random accurate runs (panel (d)), with several nested levels of a score, with stratified sampling, or with importance sampling guided by earlier AC runs? | 25 |
| [`preventive_actions/`](preventive_actions/) | Can an action be chosen and verified at each hour that keeps the risk below a limit, and what does it cost (panel (f))? | 22 |
| [`error_bounds/`](error_bounds/) | Do statistical error bounds keep their stated error level on results of the AC model? | 3 |
| [`stress_variables/`](stress_variables/) | Do a few physical variables of an hour explain its risk? | 3 |

Many scripts read the stored dispatches and direct runs of [`verified_actions.py`](preventive_actions/verified_actions.py), so this script runs before them, and after `actions_day.py` of the DC studies. [docs/REPRODUCE.md](../docs/REPRODUCE.md#studies-with-the-ac-model) lists what each script needs.

**Days.** The studies use the 24 hours of these days. Days 1 to 6 have the same peak load, and those of days 7 and 8 are 6.5% and 6% lower.

| Day | Load profile | Solar output relative to day 1 | Use |
|---|---|---|---|
| 1 | That of `dc_cascade_model.py` | 100% | Design |
| 2 | Winter weekday | 60% | Design |
| 3 | Summer weekday | 140% | First test day, and a design day for `stratified_design.py`, `warm_start_ac.py`, `nested_levels_screened.py`, and `nested_levels_complete.py` |
| 4 | Spring and fall weekday | 100% | Second test day |
| 5 | Winter weekend | 60% | Further test day for `random_accurate_runs_small_set.py` and `warm_start_ac.py` |
| 6 | Summer weekend | 140% | Further test day for `random_accurate_runs_small_set.py` and `warm_start_ac.py` |
| 7 | Spring and fall weekend, times 0.935 | 100% | Test day for `random_accurate_runs_adaptive.py`, also used by `all_outages_baseline.py` and `random_accurate_runs_further_outages.py` |
| 8 | Summer weekday, times 0.94 | 60% | Test day for `random_accurate_runs_adaptive.py`, also used by `all_outages_baseline.py` |

The load profiles of days 2 to 8 are those of the IEEE Reliability Test System, for days 7 and 8 with the factors in the table. The settings of `random_accurate_runs_adaptive.py` were chosen on days 3 to 6. The studies in `stress_variables/` use days of their own. [docs/RESULTS.md](../docs/RESULTS.md) states for each study which results had been read before its design was set.
