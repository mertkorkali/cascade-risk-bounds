# Results

This page lists the numbers that the scripts of this repository produce, with the conditions under which they hold. The script named in a section heading, with its folder, prints the numbers of that section, except where a line states how a number follows from printed numbers or from a stored record. The text names other scripts without their folder, since no two scripts have the same name. Confidence limits are 95%. ENS is the energy not served in a cascade, and Pr(ENS > ℓ) is the probability that it exceeds ℓ. CoV is the coefficient of variation of an estimate, and SuS is subset simulation. Panel letters refer to the summary figure described in [README.md](../README.md). Where a section says that a script was stored before a run, its settings were not changed between that moment and the run, except where stated. The last section lists, for most scripts, what was known when they were stored. Several sections report a second calculation of a study with separate code, which is not part of this repository.

The page has three parts:
- the power-grid model, a transparent DC quasi-steady-state (QSS) cascade model of the IEEE 118-bus system (`dc_cascade_model.py`), and a preliminary AC model (`ac_cascade_model.py`), neither of which is a validated cascade simulator;
- benchmarks with known answers, which are not power-grid results;
- arithmetic on stated assumptions.

**Words of the scripts and logs.** Some scripts and logs use other words than this page, as follows.

| Scripts and logs | This page |
|---|---|
| schedule; schedule without action | dispatch; least-cost dispatch |
| AC N-1 secure schedule or dispatch, N-1 secure dispatch, `n1` | N-1 dispatch |
| N-1-secure dispatch of `n1_dispatch_day.py` (DC model) | dispatch with N-1 limits |
| limits after (all) double outages, limits for all pairs | limits for harmful double outages (S, F, B) |
| local rule, local collapse rule, separation rule; larger loss of the two collapse rules | milder rule; stricter rule |
| direct sampling | direct Monte Carlo |
| pilot | preliminary sample; allocation runs where it sets the sampling shares before the main runs; preliminary run where it sets the thresholds of nested levels |
| stage `practice`, small pass | reduced run that checks the code; for `random_accurate_runs_adaptive.py`, a run of complete chains that checks the code |
| routing probability, probability of an AC run; miss share | selection probability; missed share |

## Power-grid model

The docstring of `dc_cascade_model.py` states the rules of the model, and the constants at the top of that file set its parameters. Hours are hours of the day, so 19 h is 7 PM. The hourly copula C_h and the annual copula C_ann describe the dependence among the forecast errors. The effect of the copula swap, Δ_h(ℓ), is the logarithm of the ratio of Pr(ENS > ℓ) at hour h under C_h to that under C_ann, with the same marginal distributions.

### 24-hour sweep (`summary_figure/export_panel_a.py`, panel (a))

**Setup.** The script reads the "sweep" record of `hourly_risk_results.json`, which `hourly_risk.py` wrote with seed 20261021 and 2e4 samples for each hour and copula. Half of the samples start with one or two random line outages.

**Hour dependence** of Pr(ENS > 100 MWh) under the hour's copula C_h:
- the minimum is 1.61%, at 2 h, and the peak is 6.06%, at 19 h;
- the peak-to-minimum ratio is 3.76.

**Copula swap.** Replacing each hour's copula C_h by the annual copula C_ann changes no hour beyond sampling error:
- at all 24 hours, |Δ_h(100 MWh)| is below the half-width of its 95% interval, so every interval contains zero;
- the largest |Δ_h| is 0.130, at 3 h, with half-width 0.148;
- the largest |z|, with z = Δ_h divided by its standard error (the half-width over 1.96), is 1.82, at 0 h (Δ_0 = −0.100 ± 0.108). The script does not print this value; it follows from the same record.

### Runs at 7, 12, and 19 h (`dc_model_studies/hourly_risk.py`)

**Setup.** Seed 20261021; 1e5 samples for each hour and copula.

**Hour dependence.** Pr(ENS > 100 MWh) is 2.85 times larger at 19 h than at 7 h.

**Copula swap.** The factor in the table is exp(Δ_h), the ratio of the probability under C_h to that under C_ann.

| Hour | Δ_h(100 MWh) | Factor |
|---|---|---|
| 7 h | −0.019 ± 0.060 | 0.981 |
| 12 h | −0.008 ± 0.046 | 0.992 |
| 19 h | −0.010 ± 0.035 | 0.990 |

So |Δ_h(100 MWh)| ≤ 0.08 at 95% confidence, and the point estimates change the probability by at most 2%. All three intervals contain zero, so at 100 MWh the swap again changes nothing beyond sampling error. The script also prints Δ_h at 300 and 1,000 MWh, and five of these six intervals contain zero. The sixth, Δ_7(300 MWh) = −0.092 ± 0.085 (factor 0.912), does not. After a Holm adjustment over the nine intervals, its p-value is 0.30.

**Planning-type marginals** (10% load and 30% solar errors) give these factors:
- 0.97 to 1.12 at 100 MWh;
- near 1 at 300 MWh;
- 1.22 to 1.26 at 1,000 MWh.

Three of the nine values exclude zero at 95% confidence:
- Δ_h(100 MWh) = 0.109 ± 0.040 at 12 h (factor 1.12);
- Δ_h(100 MWh) = 0.083 ± 0.033 at 19 h (factor 1.09);
- Δ_h(1,000 MWh) = 0.233 ± 0.156 at 19 h (factor 1.26).

All three are far below log 2 ≈ 0.69, which would be a doubling.

**Subset simulation against direct Monte Carlo** at 19 h, for ENS > 1,000 MWh. Plain SuS is less efficient than direct Monte Carlo here.

| Quantity | Value |
|---|---|
| Direct Monte Carlo | 63 of 1e5 samples, p = 6.3e-4 (Wilson interval 4.9e-4 to 8.1e-4) |
| Fixed-level SuS (levels 420, 710, 920, 1,000 MWh; 40 repetitions) | mean 5.61e-4 |
| Relative difference | −11% ± 26% |
| Work-normalized variance of direct Monte Carlo over that of SuS | 0.458 (from `hourly_risk_results.json`; the script prints 0.5), so SuS is 2.2 times less efficient |

### Model-form sensitivity (`dc_model_studies/model_form.py`)

**Setup.** 1e7 runs for each variant at 19 h, with common random numbers. The last three columns of the table are ratios to the base probability. The intervals are 95% bootstrap intervals that resample chunks of runs; the table shows them at 1,000 MWh, and the log lists them all. The script checks that the rating changes leave the dispatch at 19 h unchanged. The log is `logs/dc_model_studies/model_form.log` (runtime 629 s).

| Threshold | Base Pr(ENS > ℓ) | Ratings −10% | Ratings +10% | Propagation stopped after 3 generations |
|---|---|---|---|---|
| 100 MWh | 5.811e-2 | 1.342 | 0.690 | 0.925 |
| 500 MWh | 1.461e-2 | 1.322 | 0.653 | 0.789 |
| 1,000 MWh | 6.157e-4 | 2.015 (1.976 to 2.058) | 0.778 (0.759 to 0.799) | 0.482 (0.468 to 0.494) |
| 1,500 MWh | 1.584e-4 | 1.676 | 0.381 | 0.146 |

**Size of the ratings.** The ratings are 2.5 times the largest base-case flow of the day and at least 50 MW. They were not taken from data. A first version of the model, before any run listed here, used 1.3 times. With 1.3, about 22% of all runs at 19 h lose more than 1,000 MWh, against 0.06% with 2.5 (20,000 runs of `Grid118(path, rating_mult=1.3)`, seed 991, which no script of this repository repeats). The choice of 2.5 thus makes large losses rare in this model.

The probabilities on this page therefore depend on the form of the model. At 1,000 MWh, for example, ratings that are 10% lower about double the probability, and a stop after 3 generations about halves it.

### Stratification by initiating-event family at 19 h (`dc_model_studies/stratified_sampling_one_hour.py`)

This computation tests whether stratification by initiating-event family needs fewer model runs than direct Monte Carlo and plain SuS.

**Setup.** The target is Pr(ENS > ℓ) at 19 h under the hourly copula (λ = 0.8), for ℓ = 500 to 2,000 MWh.
- **Families.** The 17,392 initiating-event families are no outage, 186 single branches, and 17,205 unordered pairs. Their exact probabilities μ are 0.5, 0.25/186, and 0.5/(186 × 185). The family counts of 1e7 draws of the model's initiating map (seed 20261211) and of the 1e8 reference runs agree with μ (chi-square p = 0.735 and 0.244). A family is drawn by setting the three initiating inputs to values that map to it, with new forecast errors.
- **Screen and tiers.** A screen scores every family by the ratio of its ENS to ℓ. The tiers are scores of 0.5 to 0.75, 0.75 to 1, and 1 or more.
- **Estimator.** Each repetition draws 4,000 families from q = 0.9 q_pilot + 0.1 μ, one run each, and averages (μ/q) 1{ENS > ℓ}. The weights μ/q are at most 10. The allocation q_pilot gives each tier T a share proportional to μ(T) π_T^(1/2), with π_T from 100 new allocation runs in each tier. It gives nothing to the families scored below 0.5, which only the defensive share 0.1 μ draws.
- **Design A (one-point screen)** screens every family at the median forecast (17,392 runs). It was fixed before the reference was examined.
- **Design B (two-point screen)** adds a screen at a high load, with the common factor at its 99th percentile (34,784 runs in all), and scores each family by the larger of its two ENS values. It was chosen after the reference showed what design A missed (see below). No other setting changed, and no other design was tried.
- **Counted runs.** Each repetition counts its screen, its allocation runs, and its 4,000 main runs, at every threshold. Runs for a 10% CoV are the screen and allocation runs plus 4,000 (CoV/0.1)^2, with the CoV of one repetition. There are 1,000 repetitions for each design and threshold (seeds 20261212 and 20261216). Intervals come from 10,000 bootstrap resamples of the repetitions (seed 20261215).
- **Plain SuS** is the sampler of `hourly_risk.py`, unchanged (3,000 samples at each level), rerun with 100 repetitions at each threshold (seed 20261213). Its levels come from the rule of that script applied to the reference curve, at no cost to it. At 1,000 MWh they are the stored levels (420, 710, 920, and 1,000 MWh). Its runs for a 10% CoV are its mean runs times (CoV/0.1)^2.

**Direct reference** (1e8 runs, seed 20261210, in 1,000 chunks of 1e5):

| ℓ (MWh) | Exceedances | Pr(ENS > ℓ) | 95% interval | Direct runs for a 10% CoV |
|---|---|---|---|---|
| 500 | 1,464,467 | 1.464e-2 | 1.462e-2 to 1.467e-2 | 6.728e3 |
| 750 | 389,886 | 3.899e-3 | 3.887e-3 to 3.911e-3 | 2.555e4 |
| 1,000 | 60,893 | 6.089e-4 | 6.041e-4 to 6.138e-4 | 1.641e5 |
| 1,250 | 23,488 | 2.349e-4 | 2.319e-4 to 2.379e-4 | 4.256e5 |
| 1,500 | 15,140 | 1.514e-4 | 1.490e-4 to 1.538e-4 | 6.604e5 |
| 1,750 | 7,426 | 7.426e-5 | 7.259e-5 to 7.597e-5 | 1.347e6 |
| 2,000 | 128 | 1.280e-6 | 1.077e-6 to 1.522e-6 | 7.812e7 |

The largest ENS in the reference is 2,163.3 MWh. The counts of the 1,000 chunks are consistent with a binomial law at every threshold (dispersion tests, p = 0.07 to 0.98). A direct run takes 0.0866 ms on one core with no other process running (5 chunks of 1e5, seed 20261214) and 0.119 ms on each of 29 cores running at once (11,881 core-seconds for the 1e8 runs).

**Result, counted in model runs.** The gains below use the implied runs of the next table, with every screen and allocation run counted. The gains of design B are post hoc, since design B was chosen after the reference was examined. They do not hold in computing time (see "Cost in seconds" below).
- Against direct Monte Carlo, design B needs 4.3 to 8.8 times fewer runs for ℓ = 1,000 to 1,750 MWh (p = 6.1e-4 to 7.4e-5).
- At 2,000 MWh (p = 1.3e-6), design B needs 4.2 times fewer runs than direct Monte Carlo. The 95% interval of this gain is wide (1.9 to 533 from the Poisson redraws below, or 1.5 to 19 from exact Poisson limits), since the reference holds only three exceedances among the families that design B leaves to the defensive share.
- At 500 and 750 MWh, design B needs more runs than direct Monte Carlo (gains of 0.19 and 0.71), since its screen alone costs more runs than direct Monte Carlo needs.
- Against plain SuS, design B needs 7.9 to 31 times fewer runs at 1,000 to 1,750 MWh but more runs at 500 and 2,000 MWh (gains of 0.30 and 0.47). Plain SuS is a weak reference, since it needs more runs than direct Monte Carlo at every threshold below 2,000 MWh.
- Design A, fixed before the reference was examined, gains 4.7-fold over direct Monte Carlo at 1,000 MWh but only 1.25- and 1.07-fold at 1,250 and 1,500 MWh. At 500, 1,750, and 2,000 MWh it needs more runs than direct Monte Carlo (gains of 0.37, 0.56, and 0.43).
- Every mean of design B agrees with the reference within the 95% interval of its 1,000 repetitions (see the table of design B below).

**Implied cost.** The implied variance of one main draw is computed from each repetition's q and the reference's exceedance share of each family. It includes the draws that 1,000 repetitions rarely contain, those of the families scored below 0.5, which only the defensive share draws, with weight 10. Its 95% intervals come from 2,000 Poisson redraws of the reference's exceedance count of each family (seed 20261217). At 2,000 MWh, only three exceedances of the reference lie among the families that design B leaves to the defensive share, so these redraws shift the interval toward fewer exceedances. Exact 95% Poisson limits on that count (0.62 to 8.77), with the tiers held at their estimates, give a gain of 1.5 to 19 in place of 1.9 to 533. These limits were computed outside the script, which prints only the redraw interval. The implied cost uses the reference only to evaluate the designs, and no q uses it.

| Design | ℓ (MWh) | Share of p in the families scored below 0.5 | Their exceedances in the 1,000 repetitions, observed (expected) | Implied CoV of one repetition | Implied runs for a 10% CoV | Gain over direct | Gain over plain SuS (rerun) |
|---|---|---|---|---|---|---|---|
| B | 500 | 0.12% | 7 (6.81) | 0.018 | 3.52e4 [3.52e4, 3.52e4] | 0.19 [0.19, 0.19] | 0.30 |
| B | 750 | 0.14% | 4 (2.23) | 0.041 | 3.57e4 [3.57e4, 3.58e4] | 0.71 [0.71, 0.72] | 1.26 |
| B | 1,000 | 0.10% | 0 (0.24) | 0.085 | 3.79e4 [3.76e4, 3.84e4] | 4.33 [4.27, 4.39] | 7.88 |
| B | 1,250 | 0.54% | 2 (0.51) | 0.243 | 5.88e4 [5.48e4, 6.29e4] | 7.24 [6.74, 7.74] | 21.6 |
| B | 1,500 | 0.59% | 0 (0.36) | 0.316 | 7.50e4 [6.72e4, 8.29e4] | 8.80 [7.94, 9.80] | 31.3 |
| B | 1,750 | 1.15% | 1 (0.34) | 0.624 | 1.91e5 [1.59e5, 2.25e5] | 7.05 [5.97, 8.44] | 19.0 |
| B | 2,000 | 2.36% | 0 (0.01) | 6.802 | 1.85e7 [1.48e5, 4.24e7] | 4.21 [1.86, 533] | 0.47 |
| A | 500 | 0.59% | 35 (34.78) | 0.034 | 1.82e4 [1.81e4, 1.82e4] | 0.37 [0.37, 0.37] | 0.58 |
| A | 750 | 0.61% | 10 (9.58) | 0.068 | 1.95e4 [1.95e4, 1.96e4] | 1.31 [1.30, 1.31] | 2.31 |
| A | 1,000 | 1.00% | 4 (2.42) | 0.209 | 3.52e4 [3.40e4, 3.66e4] | 4.66 [4.49, 4.84] | 8.48 |
| A | 1,250 | 7.58% | 5 (7.16) | 0.897 | 3.39e5 [3.25e5, 3.55e5] | 1.25 [1.19, 1.30] | 3.73 |
| A | 1,500 | 9.14% | 8 (5.55) | 1.227 | 6.20e5 [5.89e5, 6.54e5] | 1.07 [1.01, 1.12] | 3.79 |
| A | 1,750 | 17.73% | 7 (5.26) | 2.444 | 2.41e6 [2.28e6, 2.54e6] | 0.56 [0.53, 0.59] | 1.51 |
| A | 2,000 | 23.13% | 0 (0.12) | 21.235 | 1.80e8 [1.22e8, 2.53e8] | 0.43 [0.33, 0.63] | 0.05 |

**The 1,000 repetitions.** The next two tables use the CoV of the 1,000 estimates of each design. Its bootstrap interval contains the implied CoV wherever the 1,000 repetitions expect two or more exceedances among the families left to the defensive share (design B at 500 and 750 MWh, design A at 500 to 1,750 MWh). Where they expect fewer than one (design B at 1,000 MWh and above, design A at 2,000 MWh), the CoV of the estimates rests on few of those rare exceedances, or on none. Its interval then lies below the implied CoV for design B at 1,000, 1,500, and 2,000 MWh and for design A at 2,000 MWh. Design B at 2,000 MWh expects 0.01 such exceedances in all 1,000 repetitions. Its CoV is 0.507 against the implied 6.80, so its apparent 568-fold gain is an artifact. Design A at 2,000 MWh drew none of the 0.12 it expects, which is why its mean is 28.4% low, and its apparent gain is an artifact as well. The gains of these two tables are therefore not estimates of the cost where fewer than one such exceedance is expected.

**Stratified estimator, design B** (screen at the median forecast and at the high load), from the 1,000 repetitions:

| ℓ (MWh) | Mean of the estimates | Relative difference from the reference | CoV of one repetition | Runs of one repetition | Runs for a 10% CoV | Gain over direct |
|---|---|---|---|---|---|---|
| 500 | 1.464e-2 | −0.0% ± 0.2% | 0.018 [0.013, 0.022] | 39,084 | 3.52e4 [3.52e4, 3.53e4] | 0.19 [0.19, 0.19] |
| 750 | 3.908e-3 | +0.2% ± 0.4% | 0.048 [0.032, 0.063] | 39,084 | 3.60e4 [3.55e4, 3.67e4] | 0.71 [0.70, 0.72] |
| 1,000 | 6.085e-4 | −0.1% ± 0.9% | 0.056 [0.053, 0.058] | 39,084 | 3.63e4 [3.62e4, 3.64e4] | 4.52 [4.51, 4.53] |
| 1,250 | 2.405e-4 | +2.4% ± 3.2% | 0.466 [0.047, 0.712] | 39,084 | 1.22e5 [3.60e4, 2.38e5] | 3.49 [1.79, 11.8] |
| 1,500 | 1.518e-4 | +0.2% ± 1.6% | 0.044 [0.042, 0.045] | 39,084 | 3.58e4 [3.58e4, 3.59e4] | 18.4 [18.4, 18.5] |
| 1,750 | 7.666e-5 | +3.2% ± 7.0% | 1.033 [0.059, 1.680] | 39,084 | 4.62e5 [3.65e4, 1.16e6] | 2.91 [1.16, 36.9] |
| 2,000 | 1.305e-6 | +2.0% ± 18.0% | 0.507 [0.482, 0.533] | 38,984 | 1.38e5 [1.28e5, 1.49e5] | 568 [526, 611] |

**Stratified estimator, design A** (screen at the median forecast only), from the 1,000 repetitions:

| ℓ (MWh) | Mean of the estimates | Relative difference from the reference | CoV of one repetition | Runs of one repetition | Runs for a 10% CoV | Gain over direct |
|---|---|---|---|---|---|---|
| 500 | 1.463e-2 | −0.1% ± 0.3% | 0.034 [0.029, 0.040] | 21,692 | 1.82e4 [1.80e4, 1.83e4] | 0.37 [0.37, 0.37] |
| 750 | 3.907e-3 | +0.2% ± 0.5% | 0.069 [0.049, 0.086] | 21,692 | 1.96e4 [1.86e4, 2.06e4] | 1.31 [1.24, 1.37] |
| 1,000 | 6.141e-4 | +0.8% ± 1.8% | 0.263 [0.140, 0.363] | 21,692 | 4.53e4 [2.55e4, 7.03e4] | 3.62 [2.33, 6.43] |
| 1,250 | 2.308e-4 | −1.7% ± 4.8% | 0.765 [0.360, 1.023] | 21,692 | 2.52e5 [6.95e4, 4.36e5] | 1.69 [0.98, 6.12] |
| 1,500 | 1.588e-4 | +4.9% ± 10.3% | 1.571 [0.934, 2.047] | 21,692 | 1.00e6 [3.67e5, 1.69e6] | 0.66 [0.39, 1.80] |
| 1,750 | 7.894e-5 | +6.3% ± 17.6% | 2.640 [1.683, 3.013] | 21,692 | 2.81e6 [1.15e6, 3.65e6] | 0.48 [0.37, 1.17] |
| 2,000 | 9.161e-7 | −28.4% ± 12.5% | 0.383 [0.367, 0.399] | 21,592 | 7.63e4 [7.14e4, 8.14e4] | 1024 [960, 1095] |

**Plain SuS**, rerun (100 repetitions at each threshold):

| ℓ (MWh) | Levels after 0 (MWh) | Mean relative difference | CoV of one repetition | Mean runs | Runs for a 10% CoV | Zero estimates |
|---|---|---|---|---|---|---|
| 500 | 500 | +0.2% ± 2.6% | 0.134 [0.118, 0.147] | 5,861 | 1.05e4 [8.19e3, 1.27e4] | 0 |
| 750 | 420, 750 | +2.4% ± 4.6% | 0.231 [0.198, 0.261] | 8,492 | 4.52e4 [3.33e4, 5.79e4] | 0 |
| 1,000 | 420, 710, 920, 1,000 | −5.9% ± 8.6% | 0.464 [0.399, 0.525] | 13,864 | 2.99e5 [2.20e5, 3.82e5] | 0 |
| 1,250 | 420, 710, 920, 1,250 | −12.2% ± 16.5% | 0.957 [0.757, 1.141] | 13,821 | 1.27e6 [7.91e5, 1.80e6] | 1 |
| 1,500 | 420, 710, 920, 1,190, 1,500 | −4.7% ± 22.3% | 1.189 [1.001, 1.398] | 16,588 | 2.35e6 [1.66e6, 3.24e6] | 2 |
| 1,750 | 420, 710, 920, 1,190, 1,750 | +9.1% ± 31.9% | 1.486 [1.219, 1.724] | 16,452 | 3.63e6 [2.45e6, 4.89e6] | 5 |
| 2,000 | 420, 710, 920, 1,190, 1,840, 2,000 | −18.7% ± 36.8% | 2.135 [1.638, 2.590] | 19,078 | 8.70e6 [5.12e6, 1.28e7] | 14 |

At 1,000 MWh the stored plain SuS of `hourly_risk_results.json` (40 repetitions) needs 3.47e5 runs for a 10% CoV. Design B therefore needs 9.13 times fewer runs by its implied cost (9.54 by its empirical CoV), and design A needs 9.83 times fewer (7.65).

**What design A missed.** An outage of branch 8-9 or 9-10 (bus numbers) disconnects the generator at bus 10. A pair that also contains branch 20-21, 21-22, or 22-23, on the chain from bus 19 to bus 23, sheds 591.8 MWh at the median forecast but 1,942.4 to 1,973.5 MWh at the high-load point. In the reference these six pairs exceed 1,750 MWh in 120 to 286 of their 1,413 to 1,525 runs each. Design A scores them below 0.5 for every ℓ of 1,250 MWh or more. It leaves them, with the other families it scores below 0.5, to the defensive share, which draws them with weight 10. These families account for 17.7% of Pr(ENS > 1,750 MWh) and 23.1% of Pr(ENS > 2,000 MWh) in the reference, against 1.1% and 2.4% for design B. Design A stays unbiased. However, the rare draws of the families it scores below 0.5 account for over 99.98% of its second moment at these two thresholds, and only 7 and 0 of its 1,000 repetitions drew one that exceeded the threshold. The script does not print the numbers of these six pairs or the 99.98%, which follow from the stage results that it stores in `build/grid_strat/`.

**Cost in seconds.** The costs above count model runs. In this vectorized DC code, runs that share an outage set are solved together, and half of the direct runs have no outage, so the time of one run differs among the methods:
- a direct run took 0.119 ms on each of 29 busy cores;
- an allocation or main run of the stratified estimator took 0.88 ms (design A) and 1.06 ms (design B);
- a run of plain SuS took 0.71 ms;
- a screen run took 0.56 ms on one core.

An allocation or main run of design B thus took about 9 times as long as a direct run, while design B gains 4.3- to 8.8-fold in runs at 1,000 to 1,750 MWh. With these times, design B takes about 1.2, 0.9, 0.8, and 1.2 times as long as direct Monte Carlo at 1,000, 1,250, 1,500, and 1,750 MWh, so in this DC code it saves little time or none. In a more detailed cascade model, runs without an initiating outage may also end sooner than runs from a pair, in which case gains in runs overstate gains in time there too.

### Random accurate runs with a fast and an accurate model (`dc_model_studies/random_accurate_runs_one_hour.py`), a negative result

**Setup.** The model, the hour (19 h), the seven thresholds, and the direct reference of 1e8 runs are those of the stratification section above. There are 1,000 repetitions for each design and threshold. The fast model is the same cascade stopped after 3 generations of trips. The script compares three designs, which its log calls (a), (b), and (c):
- (a) design B of `stratified_sampling_one_hour.py`, as above;
- (b) the same design with its screen on the fast model;
- (c) design (b) with random accurate runs in the main stage. A main run goes to the accurate model with certainty inside a conformal margin around the threshold (floor 0.25, cap 0.75) and with probability 0.05 outside it.

Only the step from (b) to (c) is credited to the random accurate runs. The measured cost of a fast run relative to an accurate run is 0.934 in the screen (on a busy computer, load 3.0) and 0.676 in the allocation and main stages. Work counts the accurate runs plus the fast runs times this cost ratio. Each factor in the table is a ratio of implied accurate runs, or of work, for a 10% CoV, and a factor above 1 is a gain. The log is `logs/dc_model_studies/random_accurate_runs_one_hour.log`, the printed output of the archived run of December 11, 2026 (3,574 s on 30 processes). It gives a 95% bootstrap interval for every factor. The script writes its output files to `build/grid_mf/`.

| Threshold | Reference p | Share of exceedances that the fast model misses | Fast screen, (a)/(b), accurate runs | Fast screen, (a)/(b), work | Random choice, (b)/(c), accurate runs | Random choice, (b)/(c), work |
|---|---|---|---|---|---|---|
| 500 MWh | 1.46e-2 | 21.0% | 3.35 | 0.82 | 0.84 | 0.78 |
| 750 MWh | 3.90e-3 | 21.3% | 1.54 | 0.64 | 1.00 | 0.76 |
| 1,000 MWh | 6.09e-4 | 52.9% | 2.79 | 0.82 | 0.15 | 0.24 |
| 1,250 MWh | 2.35e-4 | 68.3% | 0.91 | 0.61 | 0.19 | 0.11 |
| 1,500 MWh | 1.51e-4 | 87.0% | 1.63 | 0.96 | 0.78 | 0.41 |
| 1,750 MWh | 7.43e-5 | 98.4% | 1.22 | 1.01 | 1.94 (1.30 to 3.32) | 0.56 |
| 2,000 MWh | 1.28e-6 | 99.2% (127 of 128) | 1.01 | 1.00 | 1.22 | 0.67 |

**Conclusions.**
- With this fast model, random accurate runs never reduce the work, since every work factor of (b)/(c) is below 1.
- Moving the screen to the fast model does not reduce the work either. Its work factors are 0.61 to 1.01, so at best the work stays about the same.
- The reason is the fast model. The truncated cascade costs 68% to 93% of an accurate run and misses most exceedances above 1,000 MWh.
- No bias test rejects (Holm adjustment over 21 tests; the smallest adjusted p is 0.38 with the implied variance).
- Design B alone gains about 4- to 9-fold in runs at 1,000 to 1,750 MWh. With this fast model, random accurate runs add no gain in work to it.
- The assumption that about 5% of the samples reach the accurate model (see "Computing cost" below) is not supported for a fast model this crude.
- A useful test of random accurate runs needs a fast model that is much cheaper than the accurate model and misses few exceedances. This DC code does not have one. The section on `random_accurate_runs.py` tests random accurate runs with a learned score and the AC model as the accurate one.

### Select-then-verify choice of a preventive action at 19 h (`dc_model_studies/action_one_hour.py`)

**Setup.** The two methods are those of the synthetic benchmark (see "Verified actions on a synthetic limit state" below), here with a finite set of actions.
- **Actions.** An action is the reserve r that each unit keeps in the DC optimal power flow (OPF) dispatch at 19 h, from r = 0.10 (no action) to 0.30 in steps of 0.01.
- **True risks.** A pool of 2e7 runs for every action, with common random numbers, gives the risk of each action. The replications draw their samples from this pool, so the shares of the pool are the true risks.
- **Limit.** The risk limit is half the no-action Pr(ENS > 1,000 MWh) of 6.186e-4, so ε = 3.093e-4. The least-cost action that meets it is r = 0.18 (2.856e-4; extra dispatch cost 0.732% of 140,509 $/h). The risk is not monotone in r (2.7 ε at r = 0.15 and 1.03 ε at r = 0.17).
- **Replications.** There are 2,000 replications for each n, and every replication returned an action under both methods. A check of the sampler at n = 1e5 gives a largest |z| of 1.67 over the 21 actions.

The log is `logs/dc_model_studies/action_one_hour.log` (16.46 core-hours, 0.141 ms for each run).

| n | Point-estimate actions above the limit (95% interval) | Verified actions above the limit | Extra cost of verified over point-estimate actions (paired mean) | Extra dispatch cost of verified and of point-estimate actions (% of the no-action cost) |
|---|---|---|---|---|
| 1e5 | 41.75% (39.58 to 43.95) | 0 of 2,000 (0 to 0.18%) | 106.15% (104.12 to 108.18) | 1.534, 0.780 |
| 2e5 | 40.15% | 0 of 2,000 | 92.70% | 1.403, 0.752 |
| 5e5 | 37.05% | 0 of 2,000 | 65.46% | 1.179, 0.727 |
| 1e6 | 31.65% (29.61 to 33.74) | 0 of 2,000 | 46.85% (45.78 to 47.93) | 1.040, 0.716 |
| 2e6 | 24.45% (22.58 to 26.40) | 0 of 2,000 | 29.96% (29.16 to 30.77) | 0.920, 0.710 |

Point-estimate actions exceed the limit in 24.45% to 41.75% of the replications, and verified actions exceed it in none. Verification has a price. The extra dispatch cost of the verified action is on average 29.96% (n = 2e6) to 106.15% (n = 1e5) higher than that of the point-estimate action.

### Stratified sampling over a full day that the design had not seen (`dc_model_studies/stratified_sampling_day.py`)

**Question.** Does a stratified design that is set in advance keep its gain at all hours of a day that had no part in setting it? The stratification section above compares designs at one hour, and its better design was chosen after the direct runs there.

**Order of the steps.**
- Days 1 and 2 were used to set the design. Day 1 has the load and solar profiles of `dc_cascade_model.py`. Day 2 has the winter weekday load profile of the IEEE Reliability Test System and 60% of day 1's solar output.
- Day 3 is the test day, with the summer weekday load profile of the same system and 140% of day 1's solar output. No run of day 3 was made before the design and the script were stored.
- Two reviews of the script, made on days 1 and 2, led to more test cases, a stricter comparison with direct Monte Carlo, and controlled run times. These changes were stored before any result of day 3 was read. They changed neither the design nor the runs.
- After the results of day 3 were read, one change was made, which prints the implied costs in power-flow solutions.

**Setup.** The model is that of `dc_cascade_model.py`. The 17,392 initiating events (no outage, one branch, two branches) are the families, with their exact probabilities. Every family is run once under a high-load forecast error in 12 of the 24 hours, and the other 12 hours use the closest of these screens. Families that lose load there are rerun at the hour itself and sorted into four tiers by the energy not served. Families that lose less load, or that come within 10% of a rating, form a watch group, and all others form the rest. Allocation runs, 100 in each tier, set the sampling shares, with 30% for the watch group and 10% for all families together. The estimate uses 4,000 main runs with exact weights, so it is unbiased for any screen and any set of allocation runs. The docstring gives every setting.

**Result on the test day.** Each hour has one threshold, the multiple of 250 MWh whose risk is nearest to 1e-4 in 2e7 separate direct runs (500 to 1,250 MWh, risks 5.47e-5 to 2.20e-4). Costs are those of one estimate with a 10% coefficient of variation at each hour. They include all screens and allocation runs. "Measured" uses the variance of 100 independent repetitions at each hour, and "implied" uses the variance that follows from the shares of every family in the direct runs.

| Quantity, all 24 hours together | Direct Monte Carlo | Stratified, measured | Stratified, implied |
|---|---|---|---|
| Runs | 2.536e7 | 5.550e5 | 5.773e5 |
| Gain in runs | 1 | 45.7 [44.0, 47.9] | 43.9 |
| Gain in runs, smallest and largest at one hour | | 15.4, 92.5 | 15.1, 81.6 |
| Power-flow solutions | 2.820e7 | 1.269e6 | 1.328e6 |
| Gain in solutions | 1 | 22.2 | 21.2 |
| Gain against direct Monte Carlo that skips runs without an outage, in runs and in solutions | | 22.8, 12.2 | 22.0, 11.7 |

- The interval covers the repetitions only. If the families of the rest held the largest share of the risk that the direct runs allow (5.5e-5 at 95% confidence, pooled over the day), the measured gain would be 44.6.
- No exceedance in the direct runs came from the rest (0 of 54,321).
- The estimates agree with the direct runs at all 24 hours (p = 0.705 for all hours together).
- The screens take 252,398 of the 5.55e5 runs. With a screen at every hour instead of 12 shared ones, the implied gain is 34.8.
- A main run of the design has 2.77 power-flow solutions on average, against 1.05 to 1.15 for a direct run, so the gain in solutions is about half the gain in runs.
- In processor time, the gain on the test day is only 2.5. This code solves direct runs together in batches of 400,000, and most of them need a single solution, so a direct run takes 0.038 ms on average. An allocation or main run of the design takes 0.62 ms and a screen 0.61 ms. The gain in solutions would matter in a model whose time goes mostly into power-flow solutions; this was not measured here. Days 1 and 2 were not timed.

**Joint test of 24 hourly bounds.** Each hour has an upper bound from a confidence sequence that stops at a 20% relative half-width. Its variance is declared as 1.878 times that of a preliminary sample of 20 repetitions, and the share of the risk in the rest as 0.001. Each bound has the level 0.025/24, so all 24 should hold together with probability 97.5%. The day is replicated 2,000 times by drawing from the finite population that the direct runs define.

| Case | Days with a false bound | Days with all 24 bounds stated and correct | Runs for a day, with screens, allocation runs, and preliminary samples | Direct runs for exact binomial bounds that are as tight |
|---|---|---|---|---|
| As declared | 0.00% [0.00, 0.18] | 100.00% | 3.127e6 | 4.998e7 (16.0 times) |
| Declared variance halved | 0.25% [0.08, 0.58] | 99.75% | 2.244e6 | 5.250e7 (23.4 times) |
| Declared share of the rest ten times smaller | 0.90% [0.53, 1.42] | 99.10% | 2.252e6 | 4.849e7 (21.5 times) |
| Half the variance of the preliminary sample, no inflation, no share of the rest | 26.30% [24.38, 28.29] | 73.00% | 7.776e5 | not comparable |
| One fifth of the variance of the preliminary sample, likewise | 77.15% [75.25, 78.97] | 18.70% | 5.128e5 | not comparable |
| The rest holds 1% of the risk, 0.0001 declared | 1.65% [1.14, 2.31] | 98.25% | 2.258e6 | 5.238e7 (23.2 times) |

- The first case has no false day since the declared values exceed the true ones at most hours. It shows that the test is conservative, not that the nominal level is reached.
- The second and third cases still declare more than the true variance at most hours. The last three break the assumptions on purpose. The safeguard of `variance_safeguard.py` does not prevent the false bounds in the fourth and fifth cases, since the sequences stop after few repetitions. The declared variance therefore matters.

**Days 1 and 2, which the design had used,** were run again with new random numbers.

| Quantity, all 24 hours together | Day 1 | Day 2 |
|---|---|---|
| Gain in runs, measured | 46.7 [44.4, 49.8] | 55.1 [52.9, 57.9] |
| Gain in runs, implied (smallest and largest at one hour) | 48.5 (22.3, 106.1) | 53.0 (20.8, 107.2) |
| Gain in power-flow solutions, implied | 24.2 | 26.8 |
| Exceedances of the direct runs that came from the rest | 0 of 25,843 | 1 of 30,964 |
| Agreement of the estimates with the direct runs (p-value) | 0.870 | 0.304 |
| Days with a false bound, as declared | 0 of 2,000 | 0 of 2,000 |
| Runs for a day of 24 bounds, and direct runs for equally tight exact bounds | 2.670e6, 5.060e7 (19.0 times) | 2.883e6, 5.159e7 (17.9 times) |

The gain on the test day is thus close to the gains on the days that the design had used.

**Limits.**
- The model is a DC cascade model with 118 buses. All families can be screened there. A system with thousands of branches has millions of double outages, so a fast model must screen them.
- The test day has another load profile and more solar output, but the same network, ratings, forecast-error model, and outage probabilities.
- The gain is for one threshold at each hour. Direct Monte Carlo gives the whole risk curve of an hour from the same runs. The thresholds come from the direct runs.
- The runs that led to the design (days 1 and 2) are not counted.
- The gain holds for the DC model. In the AC model, the same design would need only 4.6 times fewer runs than direct Monte Carlo and 8.5 times the processor time (see the section on `verified_actions.py`). A design set for the AC model is tested in the section on `stratified_design.py`.

### One day from risk estimate to verified action (`dc_model_studies/actions_day.py`)

**Question.** Can one preset procedure take a day that it has not seen from risk estimates to preventive actions whose risk is verified on new runs, with one joint statement for the 24 hours?

**Order of the steps.** The day is day 3 of the section above. The script was stored before its first run on that day and before any result of that day was read. After the run, and before its values were read, the tables were changed to count every simulated run and to state the comparison with direct Monte Carlo by hour. Two choices followed small tests on day 2. The flow limit joined the reserve as an action, since reserve alone left several hours above the limit. The check uses a betting test that declares no variance, since a review of the script had shown that a variance declared from a preliminary sample can accept actions whose risk lies slightly above the limit.

**Setup.** The limit is Pr(ENS > 1,000 MWh) ≤ 1e-4 at each hour. An action is the hour's DC optimal power flow with a reserve of 10% to 30% of capacity on every unit and a largest base-case line loading of 100%, 50%, 45%, or 40% of the rating. The settings are tried in the order of their energy costs, starting with the model's own dispatch (no action). Each is estimated with the stratified design of the section above and, if the estimate lies below the limit with a margin, checked on new runs. The check is a betting test on single weighted runs. It holds at every sample size at once, and its only declared value is the share of the risk in the families that the screen leaves unflagged (the rest), at most 0.001. Each hour has the level 0.025/24, halved after every rejected check, so the 24 statements hold together with probability at least 97.5% if the declared share holds.

**Result.**
- Without action, the risk exceeds the limit at 19 of 24 hours, by up to five times (4.987e-4 at 14 h).
- The procedure verified a setting at all 24 hours, 19 with an action and 5 without one. Every setting passed its first check. It estimated 103 settings in all.
- New direct runs, 1e7 at each hour with an action, give the risk of the accepted settings. It lies below the stated bound at all 24 hours, and the upper end of its 95% interval lies below the limit at all 24. The largest is 8.16e-5 [7.61e-5, 8.74e-5] at 17 h. At 2 to 5 h no run exceeded 1,000 MWh.
- The actions add 0.473% to the energy cost of the day, and at most 1.26% at one hour (18 h).
- Of the 9,013 exceedances of the accepted settings in the direct runs, none came from the rest. Its share is at most 3.32e-4 (one-sided 95%), below the declared 0.001.

**Computation.**

| Quantity | Runs | Power-flow solutions |
|---|---|---|
| Estimates | 2.976e6 | 5.853e6 |
| Checks | 1.034e6 | 2.945e6 |
| Together | 4.010e6 | 8.798e6 |
| Direct runs for exact binomial bounds that accept the same settings with probability 95% | 2.543e7 | |
| Ratio of the direct runs to the checks, and to all runs | 24.6, 6.3 | 9.7, 3.3 |

By hour, the ratio to the checks has the median 10.7 (6.3 to 53.4), the ratio to all runs of the hour the median 2.1 (0.8 to 27.8), and the ratio to all power-flow solutions the median 1.0 (0.5 to 11.5). Most of the total comes from the few hours whose accepted risk is nearest the limit. At the median hour, the full procedure thus takes half as many runs as direct checks alone, and as many power-flow solutions.

**Comparison with N-1 limits (`n1_dispatch_day.py`).** The script was written after the results above were known, and it was stored before its first run. It dispatches the same day with limits on the flows after each of the 177 single branch outages that do not split the network, at the trip thresholds of the DC model, and gives each hour 1e7 direct runs.

| Day 3, DC model | Without action | Verified actions | Dispatch with N-1 limits |
|---|---|---|---|
| Hours with Pr(ENS > 1,000 MWh) above 1e-4 | 19 | 0 | 0 |
| Largest risk | 4.99e-4 (14 h) | 8.16e-5 (17 h) | 4.20e-6 (17 h) |
| Added energy cost over the day | 0 | 0.473% | 2.378% (1.59% to 2.93% by hour) |
| Unit-hours in operation | 178 | 219 | 368 |
| Single branch outages with further trips, by hour | 5 to 16 | 4 to 17 | 0 to 1 |

In this model, N-1 limits alone thus hold the risk far below the limit, at five times the added energy cost of the verified actions. The two costs do not buy the same service, since N-1 limits prevent further trips after every single branch outage and the verified actions limit one risk only. One limit (line 120 after the outage of line 124) cannot be met at 10 to 14 h and is exceeded by at most 3.0 MW.

**Limits.**
- The outage rates of the model are far above those of real power grids (one random branch in 25% of the hours, two in 25%). Double outages give 88% to 99.9% of the risk without action at the 19 hours above the limit. With double outages ten times less likely, no hour would exceed the limit. The limit of 1e-4 is therefore a limit within this model.
- The DC model sees neither voltage nor reactive power. In the AC model, the same settings lower the risk but do not bring it below the limit (see the section on `verified_actions.py`).
- Every hour is dispatched alone, without start-up or no-load costs, minimum run times, or ramp limits. The actions bring one to four more units into operation at all 19 hours with an action, so 0.47% is a part of the cost only.
- The accepted setting is the lowest-cost one that passed, not the cheapest one that meets the limit.
- The joint statement holds if the rest has at most 0.1% of the risk. The direct runs check each accepted risk without this condition.
- One realization of the day was run. It shows the steps at work. The error rate rests on the argument in the docstring, not on this one day.

### AC quasi-steady-state model (`cascade_models/ac_cascade_model.py`, `ac_model_studies/model_tests/ac_model_tests.py`)

**Question.** Does the daily pattern of panel (a) remain when losses, voltages, reactive limits, and voltage collapse are modeled, with ratings that come from a published library? How far does the level of the risk depend on modeling choices? How long does one run of such a model take?

**Model.** `ac_cascade_model.py` solves the full AC power flow with reactive limits by Newton's method and shares the slack among the committed units. Load buses below 0.90 p.u. shed load. A branch trips when its apparent power exceeds a trip factor times its rating. The factor is 1.5, the loadability criterion of NERC Reliability Standard PRC-023, and 1.25 in the sensitivity case. The ratings are the benchmark values of PGLib-OPF v23.07, which its authors assigned by a statistical model, so they are not the ratings of real lines. Where an island has no power-flow solution, the load that is lost follows from an assumption. Two rules are used. The uniform rule sheds load over the whole island, and the milder rule opens the corridor with the largest angle difference. The DC model is run with the same dispatch, losses, ratings, and random numbers. Two reviews of the code preceded the archived runs. The second collapse rule and the dispatch that covers losses came from these reviews, and both lower the AC risk. The docstrings give every rule and the reason for every change.

**Checks** (`logs/ac_model_studies/model_tests/ac_model_tests.log`, stage validate).
- IEEE 118-bus case as given: the voltages agree with those stored in the case file within 0.00099 p.u. at all buses but bus 30 (0.0175 p.u.). The stored voltages themselves leave a mismatch of 7.2 MW and 129.7 Mvar at bus 30.
- ACTIVSg2000, the 2,000-bus synthetic Texas system: agreement with the stored solution within 6.7e-5 p.u., 0.0035 degrees, and 0.098 MVA of branch flow.
- PGLib 118-bus case without reactive limits: agreement with the published solution of the Egret package within 3.2e-6 p.u. and 5.0e-5 degrees.
- 60 severe cascades (20 on the 118-bus system under both rules, 40 on the 2,000-bus system): the active and reactive power balance holds at every bus within 1e-4 MW and 1e-4 Mvar, and no reactive limit is exceeded.
- The collapse rules acted in 89 (uniform rule) and 186 (milder rule) islands of 2,000 runs on the 118-bus system. Continuation from low load found no solution at full load in any of them, so the rules acted only where no solution is known. On the 2,000-bus system, continuation found a solution at full load in 1 of 9 islands in which the rule had acted, and the check was not conclusive in 2.
- With losses, reactive power, and voltage changes removed, the AC code gives the outages and the energy not served of the DC code in all of 4,000 runs.

**Hourly risk on the 118-bus system**, 200,000 runs at each of 24 hours, with common random numbers across hours, models, trip factors, and rules. Each entry is the largest hourly value over the smallest one. In every column and at every threshold, the largest value is at 19 h and the smallest at 5 h. The largest is clearly resolved, at 100 MWh by 5.7 to 7.4 standard errors from the second-largest. The smallest is not in every case. At factor 1.5 and 100 MWh, 894 runs exceed the threshold at 5 h and 897 at 1 h.

| Threshold | AC, factor 1.5, uniform / milder rule | AC, factor 1.25, uniform / milder rule | DC, factor 1.5 / 1.25 |
|---|---|---|---|
| 100 MWh | 3.82 [3.63, 4.04] / 3.68 [3.50, 3.88] | 7.61 [7.25, 8.00] / 7.63 [7.26, 8.02] | 2.41 [2.30, 2.53] / 8.97 [8.50, 9.46] |
| 250 MWh | 41.2 [31.8, 55.4] / 38.2 [29.3, 52.2] | 18.6 [17.0, 20.5] / 17.1 [15.7, 18.9] | 28.7 [21.0, 42.9] / 40.6 [35.5, 46.8] |
| 500 MWh | 38.9 [29.6, 53.9] / 33.7 [24.5, 50.4] | 82.6 [69.8, 100.8] / 149.8 [113.1, 215.5] | 52.1 [35.0, 91.9] / 164.0 [125.3, 225.1] |

Pr(ENS > 100 MWh) at 19 h is 1.71% and 1.65% (factor 1.5, uniform and milder rule) and 5.09% and 5.08% (factor 1.25). At 5 h it is 0.447% under both rules and 0.668% and 0.666%.

**What the runs show.**
- The riskiest hour, 19 h, does not depend on the choices tested.
- The level does. At one hour, the four AC variants differ by up to 4.3 times at 100 MWh (17 h, median over the hours 3.1) and by up to 28 times at 250 MWh. These differences are far larger than the sampling error, so the choice of trip factor and collapse rule needs a sensitivity analysis of its own.
- No statement is made on whether the AC or the DC model gives the higher risk. The uniform and the milder rule agree on the sign of the difference at the lower thresholds, but a collapse rule acts in nearly all AC runs that lose 250 MWh or more at most hours. Without any assumption on the load lost by a collapse, the daily mean of Pr(ENS > 250 MWh) at factor 1.5 can lie anywhere between 0.15 and 4.3 times that of the DC model.

**Limits.**
- The intervals cover the sampling error only, not the dispatch, the ratings, or the rules.
- At 100 MWh, the hourly value mainly counts the single outages that are critical at that hour. The outage of branch 68-116 alone sheds 110 to 184 MWh at every hour, which sets a floor of about 0.40%.
- The dispatch is not secure against single outages, and one to three branches exceed their rating by up to 3.2% in the base case, since the DC optimal power flow ignores reactive flows.
- The model has no line temperatures, no redispatch after a generation of trips, no relay dynamics, and no restoration. It has not been validated against observed cascades. Only the propagation of its outages has been compared with the outage records of a utility, in the section on `propagation_of_outages.py`. By the rules set in advance, it is not like the records.

**Run times.** Single runs were timed on one core each, with eight at once. The stage accepts a timing only if the load average of the last minute before it is below 8 (on 36 cores) and the runs receive at least 95% of a core. Both timings met this (99.8% and 99.6%). Means are given with 95% half-widths. Mixture is the model's own distribution of initiating events, half of which have no outage. Severe events have 20 random branch outages, regional events have the 20 branches nearest to a random branch, and stressed events are regional ones with a trip factor of 1. The rule for voltage collapse is the uniform one.

| System, events | Runs | Mean time of a run | Runs with further trips | Mean time of these | Longest run |
|---|---|---|---|---|---|
| 118 buses, mixture | 2,000 | 1.21 ± 0.24 ms | 32 | 31 ± 11 ms | 84 ms |
| 118 buses, severe | 500 | 37.0 ± 3.0 ms | 344 | 52 ± 3 ms | 140 ms |
| 118 buses, regional | 500 | 12.1 ± 1.8 ms | 131 | 31 ± 5 ms | 99 ms |
| 2,000 buses, mixture | 2,000 | 17.2 ± 0.4 ms | 0 | | 80 ms |
| 2,000 buses, severe | 500 | 47.5 ± 2.8 ms | 1 | 331 ms | 331 ms |
| 2,000 buses, regional | 500 | 0.27 ± 0.06 s | 57 | 0.77 ± 0.40 s | 8.4 s |
| 2,000 buses, stressed | 500 | 0.57 ± 0.08 s | 224 | 0.98 ± 0.13 s | 5.2 s |

- On the 2,000-bus system, the time of the mixture is the time of one AC power flow, since no run had a further trip. A run with further trips takes about 1 s on average (281 runs in the last two rows).
- These are the times of a simple model. A complete reference that redispatches after each generation of trips and simulates protection in time steps takes longer. The 11 s for each run that the cost estimates in this file assume is an assumption for such a reference, not a measured value. It is not the cost of a basic AC quasi-steady-state run.

### One day with the AC model, from post-outage limits to verified actions (`ac_model_studies/preventive_actions/verified_actions.py`, panel (f))

**Question.** The actions of the section on `actions_day.py` were chosen and verified with the DC model, and they started from a dispatch without limits after an outage. Here the accurate model is the AC model `ac_cascade_model.py`, and the least-cost dispatch already has DC limits on the flows after single branch outages. At how many hours does the cascade risk of this dispatch exceed a limit, can a tighter dispatch be verified to meet it, and at what energy cost?

**Order of the steps.** The day is day 3 again. The script was stored before its first run on this day. The results of the DC model for day 3 had been read by then. Tests of the AC model on day 2 led to the design, and two reviews of the script preceded the run. Its docstring lists what changed after these tests. The main change moved the limit from 1,000 MWh to 500 MWh, since on day 2 the least-cost dispatch exceeded a risk of 1e-4 above 1,000 MWh at most hours with only one of the two rules for voltage collapse, and above 500 MWh with both. The limit at 500 MWh is the tighter one, since a loss above 1,000 MWh also lies above 500 MWh.

**Setup.**
- Least-cost dispatch (without action): the DC dispatch of least cost in which, at forecast load, no branch exceeds its trip threshold after any one of the 177 single branch outages that do not split the network. Every unit holds a reserve of 10%, and the losses of the AC base case are covered. Where one limit cannot be met, the dispatch exceeds it by the smallest amount that a high price allows.
- Action: a preventive redispatch with tighter post-outage limits (95% to 70% of the trip thresholds), a larger reserve (15% to 30%), or both. It spreads the generation over more units.
- Limit: Pr(ENS > 500 MWh) ≤ 1e-4 at each hour, jointly with confidence of at least 97.5% over the 24 hours. All runs are direct runs of the AC model, so no variance and no missed share is declared.
- Voltage collapse: every run whose island has no power-flow solution is repeated with the second collapse rule, and the larger loss of the two counts (the stricter rule). A risk below the limit then holds under either rule. Hours above the limit are counted for each rule and for both.
- Settings are tried in the order of their cost. Each is estimated with up to 100,000 runs and, if the estimate lies below the limit with a margin, verified on new runs by a betting test that holds at every sample size.

**Result.**
- Without action, the risk for the stricter rule lies above the limit at 23 of 24 hours, and its whole 95% interval at 22. The largest risk is 4.30e-3 [4.17e-3, 4.43e-3] at 16 h. At 3 and 4 h the risk equals the limit within its error (9.70e-5 and 1.02e-4; the 1,000,000 verification runs of the same dispatch at 4 h gave 9.00e-5).
- This count depends on the collapse rule. With the uniform rule alone, the risk lies above the limit at 23 hours, and with the milder rule alone at 10 (8, 9 and 15 to 22 h). With both rules it lies above the limit at 10 hours. At 13 of the other 14 hours, a tighter dispatch is needed only if a voltage collapse follows the uniform rule; at 3 h the estimated risk is below the limit with either rule.
- The procedure verified a dispatch at all 24 hours, each with an action. One verification was enough at 7 hours, two were needed at 14, and three at 3 (0, 4 and 17 h). Hours whose risk without action lies near the limit also received an action, since the checks could not confirm the dispatch without one.
- In 2,000,000 new runs at each hour, the risk of the verified dispatches lies between 2.60e-5 (8 h) and 7.50e-5 (14 h), and the whole 95% interval lies below the limit at 24 of 24 hours. With the milder rule alone, the risk is at most 7.00e-6 [3.83e-6, 1.17e-5] at 7 h.
- The limits after an outage were tightened by 10% to 25%. The reserve was raised at 19 hours and stayed at 10% at the others (4, 12 to 14 and 16 h). Between 1 (3 h) and 13 (15 h) more units run. The number of units in operation, summed over the hours, rises from 398 to 566 (42%). Of the 168 added unit-hours, 133 come from the 35 units that are synchronous condensers in the PGLib version of the system. Start-ups within the day rise from 17 to 37, and 63 of the 177 unit-hours that the actions start run below 10 MW, so the energy cost understates the cost of the actions.
- At 8 to 22 h, one or more of the tightened limits cannot be met and are exceeded by 12 to 32 MW. The same holds for the least-cost dispatch at 9 to 17 h, by at most 5.5 MW.

| Day 3, AC model, Pr(ENS > 500 MWh) | Least-cost dispatch | Verified dispatch |
|---|---|---|
| Hours with a risk above 1e-4, stricter rule (whole 95% interval above) | 23 (22) | 0 (0) |
| Hours with a risk above 1e-4, uniform rule, milder rule, both rules | 23, 10, 10 | 0, 0, 0 |
| Largest risk over the day | 4.30e-3 [4.17e-3, 4.43e-3] at 16 h | 7.50e-5 [6.35e-5, 8.80e-5] at 14 h |
| Smallest risk over the day | 9.70e-5 [7.87e-5, 1.18e-4] at 3 h | 2.60e-5 [1.94e-5, 3.41e-5] at 8 h |
| Largest risk with the milder rule alone | 1.28e-3 [1.21e-3, 1.35e-3] at 16 h | 7.00e-6 [3.83e-6, 1.17e-5] at 7 h |
| Hours with Pr(ENS > 1,000 MWh) above 1e-4, stricter rule, both rules | 17, 1 | 0, 0 |
| Energy cost over the day | 0 (reference) | +1.611% (0.21% at 3 h to 2.55% at 17 h) |
| Units in operation, summed over the hours | 398 | 566 |

**Order of cost.** The accepted setting is the first one in the order of cost that passed the search and the verification. It is not the cheapest setting below the limit, since the search passes over most settings whose risk lies above half the limit. The post-outage limits of the least-cost dispatch already cost 1.121% more than a dispatch without them. Costs are energy costs with one linear cost for each unit, its average cost at full output. Priced with the quadratic costs of the case file, the verified dispatches would cost 2.56% less than the least-cost dispatch, which is least-cost only for the linear costs. The model has no start-up or no-load cost; a no-load cost of about 250 $/h for each additional unit would double the added cost.

**Computation.** The search took 3.88e7 runs (551 settings) and the verification 3.21e7 (44 verifications, 24 accepted), together 26 core-hours at a mean of 1.3 ms a run. The whole study, with the runs that confirm the result, took 2 h 27 min with 33 processes.

**One setting for all hours.** The choice of a setting for each hour is not what lowers the risk. With one setting for all hours, 10% reserve and post-outage limits at 0.75 of the trip thresholds, the risk lies above the limit at no hour (estimates from 1,000,000 direct runs each), with the whole 95% interval below it at 21 of 24, and is at most 8.90e-5 [7.15e-5, 1.10e-4] at 21 h, for 1.70% more energy cost over the day, against 1.61% for the actions chosen by hour. This setting was chosen after the results were read and was not verified by the procedure (`verified_actions_counts.py`). The procedure adds the verification, not a lower risk or a clearly lower cost.

**The settings chosen with the DC model.** The settings that `actions_day.py` verified for Pr(ENS > 1,000 MWh) ≤ 1e-4 with the DC model were run in the AC model, 100,000 runs at each hour. For the same loss and the stricter rule, their risk lies above 1e-4 at 24 of 24 hours, with the whole 95% interval at 24, and is at most 9.14e-3 [8.56e-3, 9.75e-3] at 18 h. With the milder rule alone, it lies above 1e-4 at 3 hours (17, 20 and 22 h). Without action, these counts are 24 and 16. The actions lower the risk at 17 of the 19 hours with an action (at 16 beyond sampling error) but do not bring it below the limit. At 10, 11, and 13 to 15 h, their limits leave out of the dispatch 118 to 138 MW of the AC losses, which the units in operation then cover. These settings have no limits after an outage, and the DC model has neither reactive flows nor voltage collapse. An action verified with a fast model therefore needs a check on the accurate one.

**Sensitivity to the trip thresholds.** With all trip thresholds 10% lower and the same dispatches (400,000 runs at each hour), the risk of the verified dispatches lies above 1e-4 at 16 of 24 hours (1 to 5, 7, 9 to 14, 16, 20, 22 and 23 h), with the whole 95% interval at 11, and is at most 3.70e-4 [3.13e-4, 4.35e-4] at 7 h. With the milder rule alone, it lies above at no hour. The least-cost dispatch then exceeds the limit at 24 hours with the stricter rule and at 15 with both rules, and its largest risk is 1.65e-2 [1.61e-2, 1.69e-2] at 17 h. A verified action thus holds for the trip thresholds that the model assumes, and errors in them must be part of the input model or be covered by a margin.

**Fast models for the screens.** The DC model with the same dispatch, losses, and trip thresholds screened all 17,392 initiating families at a high point of net load, and those that lost at least 100 MWh there once more at the median. Of the 35,817 AC failures (ENS > 500 MWh) in the direct runs without action, 389 started from a family that these screens left in the group without any sign of a loss. The missed share is thus 1.09% [0.98, 1.20], between 0 and 6.2% (11 of 177 failures at 2 h) at single hours. For ENS > 1,000 MWh it is 196 of 19,384, or 1.01% [0.88, 1.16]. Screens with the AC model at the same two points miss 698 of 35,817, or 1.95% [1.81, 2.10], of which 554 at 12 h, and 55 of 19,384 (0.28%) above 1,000 MWh. The two kinds of screens miss different failures (`verified_actions_counts.py`). Of the 389 that the DC screens miss, the AC screens give a sign for 266, so about two thirds of these misses come from the DC approximation and one third from the choice of the two points. For ENS > 1,000 MWh they give a sign for 163 of the 196. At the verified dispatches, the DC screens miss 76 of 2,333 failures, or 3.3% [2.6, 4.1], and 16 of 80 at 12 h. Missed failures are found only by random checks, so a missed share of 1.1% limits the gain in accurate runs over direct Monte Carlo to about 90 times over the day and to 16 to 40 times at the ten hours with the largest shares (see the section on `numbers_of_runs.py`).

**The stratified design in the AC model.** The gain of 44 times in the section on `stratified_sampling_day.py` does not hold in the AC model. With the rules of `stratified_sampling_day.py`, which were set for the DC model, with screens by the DC model, and with allocation runs by the AC model, the design would need 4.74e6 AC runs for a 10% coefficient of variation at 23 hours. Direct Monte Carlo would need 2.19e7, 4.6 times as many. With AC screens, which count as runs, the ratio is 5.1. Each hour has the threshold whose risk is nearest to 1e-4 (500 to 4,000 MWh, risks 7.4e-5 to 5.5e-4), and 7 h is left out, since its risk there is below 5e-5. These counts follow from the failures of the direct runs and were not measured over repetitions. If the missed share were at its upper confidence limit, the ratios would be 4.0 and 4.4. At single hours, the ratio with DC screens lies between 1.1 (10 h) and 843 (6 h). The value at 6 h is uncertain, since it rests on 74 failures, and one more failure without any sign in the screens would lower it to about 7.

`stratified_design_parts.py`, written after these results were read, shows where the runs go.

| Family of the failure in the DC screens | Failures | Share of the needed runs that these failures cause |
|---|---|---|
| Lost at least 0.2 of the threshold | 1,372 | 0.6% |
| Weak sign (smaller loss, or a loading of at least 0.9 of a trip threshold) | 1,535 | 38.4% |
| No sign of a loss | 31 (1.06%) | 61.0% |

All of these failures involve a voltage collapse, which a DC model cannot show. At no hour does a loss in the DC screens exceed the threshold, so the screens predict none of the failures and give only a sign of them, such as a smaller loss or a highly loaded branch. The design draws the families without any sign at a tenth of their direct rate, so each of their failures has ten times its direct weight. These 1% of the failures therefore cause most of the runs, and without the runs that they cause, the ratio would be 11.8. The best split of the runs among the same groups would need 14.7 times fewer runs than direct Monte Carlo, so a better split alone would not be enough. The screens must also give a sign for more of the failures.

The ratio depends strongly on the loading cut-off of 0.9 that defines a weak sign, which was preset for the DC model. With 0.85, chosen after the fact, no failure would be left without a sign, and the ratio would be 9.2. With 0.95, 690 of the 2,938 failures would be, and the ratio would be 1.4.

In processor time, the design takes 8.5 times as long as direct Monte Carlo in this preliminary model, 45 against 5.3 core-hours on an otherwise idle machine (113 against 13 in `verified_actions.py`, which used all cores, and 59 with AC screens). Only 4% of the direct runs have a trip after the initiating outages, against 57% of the runs of the design. A collapse rule acts in 0.5% of the direct runs and in 24% of the design's runs. These runs are solved twice, once with each rule, and take 94% of the design's time. With the uniform rule alone, the design would take 3.5 times as long as direct Monte Carlo, and without the runs with a collapse, 0.69 times. A gain in processor time therefore needs a fast model that replaces most of these accurate runs. The section on `stratified_design.py` tests a design that was set for the AC model after these results.

**Limits.**
- The AC model reproduces published power-flow solutions but has not been validated against observed cascades.
- The result depends on the collapse rules. Of the 35,817 runs without action that lost more than 500 MWh, 1,674 involved no collapse rule, and of the 19,384 that lost more than 1,000 MWh, 0. With the verified dispatches, these counts are 25 of 2,333 and 0 of 838. The verification holds for these two rules only. A harsher rule, under which an island without a power-flow solution loses its whole load, was not part of the run and could raise the risk above the limit at some hours.
- The trip thresholds are 2.5 times the largest base-case flow of day 1, and 119 of the 186 lie below the ratings of the PGLib version of the system. The post-outage limits of the least-cost dispatch equal these thresholds, so it has no margin between a flow after an outage and a trip. Protection practice keeps a larger one, since relays must not operate at or below 150% of a rating.
- The least-cost dispatch is not N-1 secure in the AC model: its limits leave out reactive flows and outages of units.
- An outage of one branch in 25% of the hours and of two branches in another 25% is far above real rates, so the limit of 1e-4 is a limit within this model and no rate of real blackouts. With both outage probabilities ten times smaller, the risk without action would lie above 1e-4 at 14 hours, and with twenty times smaller ones at 7.
- 35 units that are synchronous condensers in the PGLib version can produce up to 100 MW at about 41 $/MWh here, as in the case file of MATPOWER, and all 54 units hold the voltage of their bus.
- Each hour is dispatched alone, without ramp limits or minimum run times.
- One day was run once. It shows the steps at work and does not test the confidence level of 97.5%, which follows from the argument in the docstring.

### Random AC runs guided by a fast model on the test day (`ac_model_studies/risk_estimation/random_accurate_runs.py`, panel (d))

**Question.** The risk at one hour is estimated from many inputs that a fast model scores, and the AC model runs with a known selection probability r that depends only on this score. The estimate is the mean of (B/r) Y, with B ~ Bernoulli(r) and Y the failure indicator of the AC model. It is unbiased for every score as long as r stays above a positive minimum. The truncated DC cascade of `random_accurate_runs_one_hour.py` gave no gain as the fast model. How many AC runs does the multifidelity estimator save against direct Monte Carlo, with a score that also estimates reactive power, and how large is the bias without the random part?

**Design.** The script and its classifier were stored before the first run of the script on day 3. The stored results of `verified_actions.py` for this day had been read by then, among them the fact that all failures near a risk of 1e-4 involve a voltage collapse, which led to the reactive balance in the fast model. All settings were chosen on days 1 and 2.
- Model, dispatch, and thresholds: the AC model and the least-cost dispatch of `verified_actions.py`, with the stricter rule. Each hour has the threshold whose risk in the 1,000,000 stored direct runs is nearest to 1e-4 (500 to 4,000 MWh). As before, 7 h is left out, since its risk there is below 5e-5 (41 failures), so 23 hours remain.
- Fast model: the DC cascade for the same input, with a linear balance of reactive power after every generation of trips. It estimates voltages, reactive outputs, and reactive flows, and its branches trip on the estimated apparent power.
- Score: 800 boosted trees of depth 3 on 24 features of the fast run and on the ratio of the threshold to the load. They were trained on 163,822 AC runs of days 1 and 2 and predict the probability p of a failure.
- Preset rule for all hours: r = min(1, max(0.002, 3√p)), with 3,000,000 new inputs at each hour. The minimum of 0.002 is 20 times the best value on the design days. It is a margin against failures that the score misses. No AC screens are used.

**Result.** The multifidelity estimator scored 69,000,000 inputs and made 261,677 AC runs (0.379%), which met 5,667 failures.

| Day 3, sum over 23 hours | Value [95% interval] |
|---|---|
| AC runs for a 10% CoV at each hour, direct Monte Carlo | 2.19e7 |
| The same, multifidelity estimator | 3.35e5 [2.96e5, 3.86e5] |
| Ratio, without the training runs | 65.4 [57.8, 74.4] |
| Ratio, with the training runs counted once for the day | 43.9 [40.4, 48.0] |
| Ratio against direct Monte Carlo that omits the runs without an outage, with the training runs | 22.0 [20.2, 24.0] |
| Ratio of processor times, without and with the training runs | 4.58, 3.26 |

The first five rows come from the failures of the direct runs (`random_accurate_runs_gains.py`, see its section below), and one AC run stands for one input evaluated under both collapse rules. The failures of the randomly chosen AC runs, which this script uses, give nearly the same ratios (65.3 and 43.8), but the intervals in its log are not valid, as that section explains.

| Estimate of the risk, relative to the direct estimate, sum over 23 hours | Value [95% interval] |
|---|---|
| Random accurate runs | 1.008 [0.954, 1.065] |
| Runs with r = 1 alone (p of at least 1/9; 13,106 AC runs) | 0.397 [0.379, 0.417] |
| Runs above the score cut that sends as many inputs to the AC model as the preset rule | 0.963 [0.915, 1.011] |
| Mean prediction of the classifier, no AC run on day 3 | 0.695 [0.670, 0.722] |
| Loss of the fast model above the threshold, no AC run | 0 [0, 0.0004] (0 of 69,000,000 runs) |

- Bias: the multifidelity estimates agree with the direct ones. The chi-square statistic over the hours is 18.1 with 23 degrees of freedom (p = 0.75), and the 95% interval of the ratio contains 1 at all 23 hours. The largest deviation is 1.90 standard errors (22 h, ratio 0.781 [0.616, 1.004]).
- AC runs within a margin alone: the region with r = 1 misses 60.6% [58.8, 62.4] of the risk, between 16% and 100% at single hours. It misses everything at 9 and 15 h, where the threshold is 4,000 MWh. With as many AC runs as the multifidelity estimator, the score cut misses 4.5% [2.0, 7.3] of the risk over the day and up to 36.8% at one hour (12 h, from 3 failures). These 4.5% rest on 14 of the 5,667 failures. The paragraph on `random_accurate_runs_missed.py` below gives a second estimate of this share from the failures of the direct runs. At 14 hours no met failure lies below the cut, which is no proof that nothing is missed there.
- Fast model alone: the classifier predicts 0.03 to 1.93 times the direct risk at single hours. It is thus useful as a ranking and not as an estimate.
- Single hours: from the failures of the direct runs, the ratio of AC runs lies between 21.6 (12 h) and 231 (3 h), and above 100 at 10 hours.
- Processor time: the direct runs need 14.76 core-hours and the multifidelity estimator 3.22, of which 2.34 for AC runs. The time gain is much smaller than the gain in runs, since the randomly chosen AC runs are the long ones. They take 25 ms on average at the needed numbers, against 2.4 ms for a direct run. In the stored runs, 11% of the randomly chosen AC runs take more than 50 ms each and 84% of the time.

The stratified design of `stratified_sampling_day.py` with DC screens would need 4.74e6 AC runs at the same hours and thresholds (see the section on `verified_actions.py`), a ratio of 4.6 to direct Monte Carlo. The multifidelity estimator would thus need 14 times fewer runs than this design, and 9.5 times fewer with its training runs counted. Against the version of the design with AC screens (4.29e6 runs, the screens included), these factors are 12.8 and 8.6. The stratified design uses no training runs. The table of panel (d), `tables/summary_figure/day_ac_runs.dat`, holds the runs by hour (`export_panel_d.py`).

**Failures that the score misses (`random_accurate_runs_missed.py`).** The randomly chosen AC runs meet a failure with the lowest selection probability only once in 500 times, so they say little about the failures that the score misses. The stored direct runs met 2,938 failures at the same hours and thresholds without regard to the score. After the results above were read, this script drew their inputs again from the seeds, repeated the AC runs, and computed their scores. It changes no setting.
- The repeated runs give the same 2,938 failures at all 23 hours. None of them has the lowest selection probability, 0.002 (one-sided 95% upper limit 0.10%). 2 have a probability of at most 0.005, 32 of at most 0.02, and 1,216 have r = 1. The smallest is 0.0028.
- 122 of the 2,938 failures, 4.2% [3.5, 4.9], lie below the score cut that sends as many inputs to the AC model as the preset rule. This agrees with the 4.5% above.
- The AC runs that the estimator needs can also be computed from these failures, with the same share of inputs sent to the AC model. The ratio is then 65.4 [57.8, 74.4] without and 43.9 [40.5, 48.1] with the training runs, as in the table above. With a share of 0.10% of the failures of every hour at r = 0.002, the ratios would be 58.0 and 40.5.
- The log is `logs/ac_model_studies/risk_estimation/random_accurate_runs_missed.log`.

**Generations of the failures (`failure_depth.py`, written after the results above were read).** The 2,938 failures were repeated once more to count the generations of branch trips that follow the initiating outage, which is not counted itself. The table gives the number of failures by the count, for the stricter rule.

| Generations | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|
| Failures | 684 | 1,126 | 508 | 197 | 202 | 133 | 39 | 49 |

The median is 3, the mean 3.63, and 38.4% of the failures have four or more generations. The median of a single hour lies between 2 and 5. All of these failures involve a voltage collapse, 90.0% start with two line outages, and the median number of branches out of service at the end is 15. The counts belong to this model and its trip thresholds. All branches above their threshold open at once, so a model with time delays could give more generations.

**Limits.**
- The number of needed AC runs in the log of this script is an estimate from the failures that the randomly chosen AC runs met. No met failure had the lowest selection probability of 0.002. The smallest r of a met failure was 0.016 (stored runs), a weight of 61, and a failure at 0.002 would have a weight of 500. One more at a single hour would raise the needed runs of the day by a factor of 1.13 to 2.61, and one more at every hour by a factor of 29, which would lower the ratio to 2.2. The interval in the log does not include this case. None of the 5,666 failures of the direct runs of both days had this probability.
- Single runs already matter. At 12 h one run holds 19% of the estimate, and at 17 h one run holds 77% of the second moment.
- The comparison with the direct runs has a half-width of about 5.5% for the day and of 12% to 59% at single hours, so a smaller bias would not be seen. The absence of bias follows from the known selection probabilities and not from this comparison.
- The needed runs are computed from the variance of the estimator and were not measured over repetitions.
- The failures are those of the first collapse rule in nearly all cases. Only 11 of the 2,938 failures also exceed the threshold under the milder rule. The load lost by the collapse rule itself makes up a median of 97% of the loss. The gains therefore belong to this rule.
- The classifier was trained and tested on the same network, outage model, and kind of dispatch. The training runs count once for a single day here, and another network or dispatch may need new ones. The AC runs of quick tests on the design days are not counted.
- 75,567 of the 261,677 AC runs started without an outage, and none of them was a failure. A design that omits these inputs would need fewer runs. This was seen after the test and was not tested.
- The gain in processor time depends on the day. In a small run of the final rule on design day 2, the multifidelity estimator needed 1.7 times the processor time of direct Monte Carlo.
- The threshold of each hour follows from the same direct runs that give the direct estimate, which can shift this estimate slightly toward 1e-4.
- The times were measured while other programs used the machine, and the training time leaves out the fast runs of the first training round and the fit of the classifier.
- The loss of the fast model is that of a DC cascade with trips on estimated apparent power. The loss with trips on active power alone was not computed.
- The direct estimate uses the 1,000,000 stored runs of each hour alone. The earlier verification runs at 3 and 4 h are not added, since their number depended on their results.
- Before the script was stored, a test on the design days showed that the score of a few runs depended on the order of the tasks. This was corrected, and 2 of 2,400 training runs had features that it had changed. The classifier was not fitted again. Nothing was changed after the test.
- The fast model and the AC model are preliminary and have not been validated against observed cascades.

The run took 1,276 s with 9 processes on a busy machine. The log is `logs/ac_model_studies/risk_estimation/random_accurate_runs.log`, and the table by hour is `tables/ac_model_studies/day_ac_routing.dat`, whose last row (h = 24) is the sum over the hours.

### The same multifidelity estimator on a second test day, with unchanged settings (`ac_model_studies/risk_estimation/random_accurate_runs_day4.py`)

**Question.** The estimator above was tested on day 3, whose direct runs had been read before its design. Does it keep its gain, and does it agree with direct Monte Carlo, on a day for which nothing had been computed?

**Design.** The script was stored before its first run on day 4, which was also the first run of any script on this day. The results of day 3 had been read, and no result of any script for day 4 had been read. The fast model, the classifier, the rule r = min(1, max(0.002, 3√p)), the 3,000,000 inputs at each hour, and the choice of the threshold are those of `random_accurate_runs.py`. Day 4 has the spring/fall weekday load profile of the IEEE Reliability Test System, with the peak of the other days, and the solar output of day 1. Its direct reference has 1,000,000 new runs at each hour. No hour is left out, since every hour has a threshold with a risk above 5e-5.

**Result.** The gain of the first test day is repeated.

| Sum over the hours of the day | Day 3 (23 hours) | Day 4 (24 hours) | Both days |
|---|---|---|---|
| AC runs for a 10% CoV at each hour, direct Monte Carlo | 2.19e7 | 2.41e7 | 4.60e7 |
| The same, multifidelity estimator | 3.35e5 | 3.66e5 | 7.00e5 |
| Ratio, without the training runs | 65.4 [57.8, 74.4] | 66.0 [57.3, 76.6] | 65.7 [59.8, 72.5] |
| Ratio, with the 163,822 training runs counted once | 43.9 [40.4, 48.0] | 45.6 [41.3, 50.7] | 53.3 [49.4, 57.7] |
| Estimate of the risk, relative to the direct estimate | 1.008 [0.954, 1.065] | 1.034 [0.955, 1.139] | |
| Failures of the direct runs with the lowest selection probability | 0 of 2,938 | 0 of 2,728 | 0 of 5,666 |
| Ratio against direct Monte Carlo that omits the runs without an outage, with the training runs | 22.0 [20.2, 24.0] | 22.8 [20.7, 25.4] | 26.6 [24.7, 28.8] |
| Ratio of processor times, without and with the training runs | 4.58, 3.26 | 2.33, 1.81 | |

- Bias on day 4: the chi-square statistic over the hours is 20.2 with 24 degrees of freedom (p = 0.69). The largest deviation is 2.36 standard errors (18 h, ratio 0.643 [0.435, 0.923]).
- The rows on the AC runs come from the failures of the direct runs (`random_accurate_runs_gains.py`). The failures of the randomly chosen AC runs, used in the log of this script, give 63.5 and 44.4 for day 4.
- Single hours of day 4: from the failures of the direct runs, the ratio of AC runs lies between 23.5 (13 h) and 240 (0 h), and above 100 at 13 hours.
- At 9 h, one failure with a small selection probability holds 44% of the estimate and 99% of the second moment. The estimate at this hour is 2.07 [0.98, 4.25] times the direct one.
- Runs with r = 1 alone miss 61.6% [58.8, 64.7] of the risk of day 4.
- The gain in processor time is small on day 4, 1.8-fold with the training runs, since the randomly chosen AC runs take 10 to 86 ms on average at single hours, against 1.0 to 2.5 ms for a direct run. The times were measured on a busy machine.

A second calculation with separate code found the same failures and the same scores. A second sample of 24,000,000 direct runs of day 4 met 2,753 failures, 15 of them below the level of the next section, and new runs of the multifidelity estimator for both days (1,000,000 inputs at each hour of day 3 and 3,000,000 at each hour of day 4) agree with the direct ones. The second calculation also counted the generations of branch trips in the 2,728 failures of day 4.

| Generations, day 4 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Failures | 1 | 600 | 1,098 | 550 | 259 | 125 | 60 | 19 | 16 |

The median is 3, as on day 3, and the mean 3.47. All of these failures involve a voltage collapse. The new samples hold one failure with ten generations on each day.

The run took 4,898 s with 16 processes, of which the direct runs took 3,797 s. The log is `logs/ac_model_studies/risk_estimation/random_accurate_runs_day4.log`, and the table by hour is `tables/ac_model_studies/day4_ac_routing.dat`. The limits of the section above apply.

### One level of the score in the multifidelity estimator (`ac_model_studies/risk_estimation/random_accurate_runs_level.py`, panel (d))

**Question.** Of the randomly chosen AC runs, 41% (day 3) and 49% (day 4) go to inputs with the lowest selection probability, and none of them met a failure. How many AC runs remain if only the inputs above one level of the score are sampled, and which share of the failures does this estimate then miss? This is the simplest case of nested levels of a score, with one intermediate level.

**Design.** The stored runs of both days are used again, so there are no new AC runs of the estimator. The level of an hour is the score that 2% of its inputs exceed. Inputs below the level are never sent to the AC model, and those above it follow the rule of the sections above. The share of 2% was chosen from the runs of day 3, whose result had been read before the script was stored. Day 4 is the test. When the script was stored, the direct runs of day 4 were complete but had not been read, and no score and no randomly chosen AC run of day 4 had been stored. The result was to be called positive if, on day 4, the 95% interval of the ratio of the estimator without the level to that with the level lies above 1, the interval of the missed share lies below 10%, and no hour has an estimated share above 10%.

**Result.** The test on day 4 is positive.

| Sum over the hours of the day | Day 3 (known before the script was stored) | Day 4 (test) | Both days |
|---|---|---|---|
| AC runs for a 10% CoV at each hour, with the level | 1.02e5 [9.2e4, 1.15e5] | 1.11e5 [9.9e4, 1.28e5] | 2.13e5 |
| Ratio of direct Monte Carlo to it, without the training runs | 214 [194, 237] | 217 [193, 244] | 216 [199, 234] |
| The same, with the 163,822 training runs counted once | 82.3 [79.0, 86.9] | 87.7 [83.6, 93.4] | 122.0 [117.0, 128.5] |
| Ratio of the estimator without the level to that with the level | 3.28 [2.99, 3.61] | 3.29 [2.96, 3.67] | 3.28 [3.06, 3.53] |
| Failures of the direct runs below the level | 22 of 2,938, 0.75% [0.47, 1.13] | 22 of 2,728, 0.81% [0.51, 1.22] | 44 of 5,666 |
| Largest share at one hour | 5 of 96, 5.2% [1.7, 11.7] (12 h) | 5 of 79, 6.3% [2.1, 14.2] (18 h) | |
| Ratio of direct Monte Carlo to it at an equal mean squared error, with the training runs | 81.0 | 85.5 | |
| Ratio of processor times, without the training runs | 6.88 | 4.02 | |

The rows on the AC runs come from the failures of the direct runs (`random_accurate_runs_gains.py`, next section). The failures of the randomly chosen AC runs, used in the log of this script, gave higher ratios for day 4 (95.7 with the training runs) and for both days (133.7), and their intervals are not valid.

- The estimate with a level is biased. It estimates the probability of a failure above the level, which is (1 − χ) times the risk, with χ the share of the failures below it. The counts of the first four rows hold for a 10% CoV of this estimate, and the missed share must be stated with them.
- With the missed share of each hour counted as a bias, the runs for an equal mean squared error give the ratios of the row above the last one. They are rough, since the share of single hours rests on 0 to 5 failures.
- With the training runs, the ratio at a single day lies below 100. Over both days, for which the training runs count once, it lies above 100. With an eighth as many training runs, it lies above 100 at each of two further days (see the section on `random_accurate_runs_small_set.py`).
- Levels that 3%, 1%, and 0.5% of the inputs exceed, as information: on day 4 they missed 8, 58, and 110 of 2,728 failures, with ratios of 80.0, 103.2, and 113.4 including the training runs.
- The share of the failures below the level is known here only from the 47,000,000 direct runs of both days. In a study of a larger system, the AC runs below the level would have to estimate it, and these runs count.

The script took 106 s with 12 processes. The log is `logs/ac_model_studies/risk_estimation/random_accurate_runs_level.log`, and the table by hour is `tables/ac_model_studies/day_ac_routing_level.dat`. The limits of the two sections above apply.

### Gains of the multifidelity estimator from the failures of the direct runs (`ac_model_studies/risk_estimation/random_accurate_runs_gains.py`, panel (d))

**Reason.** The two scripts above compute the AC runs that an estimator needs from the failures that its randomly chosen AC runs met. A failure with a low selection probability r adds most to the variance, and the randomly chosen runs rarely meet one, so their estimate of the variance is often too low. Resampling the failures that were met does not show this. The direct runs met their failures without regard to the score, and the mean of 1/r over these failures has no such difficulty. A second calculation of the two studies with separate code showed this after their results had been read. This script follows its method. It makes no new run and changes no setting.

**Result.** The ratios of direct Monte Carlo to the multifidelity estimator are those of the tables above. With the 163,822 training runs they are 43.9 [40.4, 48.0] on day 3 and 45.6 [41.3, 50.7] on day 4 for the estimator without bias, and 82.3 [79.0, 86.9] and 87.7 [83.6, 93.4] with one level of the score.

**Coverage of the intervals.** The direct failures of a day are taken as the population, and 300 samples of direct runs and of runs of the multifidelity estimator are drawn from it. The table gives the share of the 95% intervals that contain the ratio of the population.

| Interval from | Day 3, without a level | Day 3, one level | Day 4, without a level | Day 4, one level |
|---|---|---|---|---|
| the failures of the randomly chosen AC runs | 33% | 50% | 25% | 39% |
| the failures of the direct runs | 96% | 90% | 93% | 91% |

The intervals from the failures of the randomly chosen runs lie above the ratio of the population in all other cases. The same holds for the intervals of the ratios of processor times in the logs, so the tables above give these ratios without intervals.

**What one AC run means.** One AC run is one input evaluated under both collapse rules. An input with a collapse and no failure yet needs a second cascade for the other rule. The second calculation repeated the stored inputs and found this second cascade for 9% (day 3) and 14% (day 4) of the runs of the estimator without a level, for 24% and 34% of those with one level, for 13% of the training runs, and for 0.5% of the direct runs. With every cascade counted, the ratios with the training runs are 39 [36, 43] and 40 [36, 44] without a level and 70 [66, 74] and 72 [68, 76] with one level.

**Limits.** The population of the coverage test consists of the failures that the direct runs met, so failures with a still lower probability are not part of it. All other limits of the two sections above apply. The log is `logs/ac_model_studies/risk_estimation/random_accurate_runs_gains.log`, and the table by hour is `tables/ac_model_studies/day_ac_routing_gains.dat`, the source of panel (d).

### Verification of the actions from the inputs with a high score (`ac_model_studies/preventive_actions/verified_actions_random_accurate_runs.py`)

**Question.** `verified_actions.py` verified 24 actions with direct runs of the AC model. An action can also be verified by sampling only the inputs whose score exceeds a level, bounding the probability of a failure there at any stopping time, and dividing the bound by 1 − χ, with χ a declared upper limit on the share of the failures below the level. Does this work for the same actions, how many AC runs does it take, and does the declared χ hold under the actions?

**Design.** The actions, the inputs of day 3, the limit Pr(ENS > 500 MWh) ≤ 1e-4, and the stricter rule are those of `verified_actions.py`. The score is the one of `random_accurate_runs.py`, trained on days 1 and 2 without action and not fitted again. The script was stored before any score of a run with an action had been computed.
- The level of an hour is the score that 2% of the inputs exceed under its action. Inputs above it go to the AC model with probability r = min(1, max(0.1, 3√p)), and χ = 10% is declared at every hour.
- A stake multiplies with every input and accepts the action when it reaches 24/0.025 = 960, so all accepted hours hold jointly at 97.5% if the declared share is right. One attempt at each hour with at most 30,000,000 inputs.
- On 460,000 synthetic sequences at the limit, the test accepted falsely in 0.052% of the cases (at most 0.080% at one hour), against a level of 0.104%.

**Result.** All 24 actions were verified, with 164,707 AC runs for 66,500,000 inputs (0.25%).

| Share of the failures of direct runs below the level | Value [95% interval] |
|---|---|
| Day 3, with the 24 actions (limit 500 MWh) | 0 of 2,333, 0% [0, 0.16]; at single hours 0 of 52 to 0 of 150 |
| Day 3, without action (threshold of each hour) | 22 of 2,938, 0.75% [0.47, 1.13] |
| Day 4, without action (threshold of each hour) | 22 of 2,728, 0.81% [0.51, 1.22] |

| AC runs for the 24 verifications at the level 0.025/24 | Value |
|---|---|
| Direct Monte Carlo, expected number | 14,663,000 |
| Multifidelity estimator, runs made, and expected number over repetitions | 164,707, and 203,238 |
| Ratio of the expected numbers, without and with the 163,822 training runs | 72.3 [67.3, 92.2], 40.0 [37.7, 55.2] |
| Ratio with the runs made, without and with the training runs | 89.0, 44.6 |
| Ratio with the direct runs that `verified_actions.py` made (11,626,000, at lower levels) | 70.6, 35.4 |

- The run was a favorable one. It needed fewer AC runs than 91% of the repetitions, so the ratio of the expected numbers is the better summary. This stage was added after the results had been read. It changes no setting and makes no run of a cascade model.
- All 24 hours would be accepted in 60% of the repetitions. The exception is 14 h, whose risk (7.5e-5) lies nearest to the limit. The expected numbers count a repetition without acceptance at this hour with its 30,000,000 inputs. If every test continued until it accepts, the ratio would be 61 without and 36 with the training runs. With the risks pooled from the direct runs and two runs of the multifidelity estimator it would be 77 and 40.
- A direct run is an AC run of any input. Nearly all direct failures with the actions (2,329 of 2,333) start with two outages, which a quarter of the inputs have. Direct runs of these inputs alone, with the same declared share, would need about 6.1 million AC runs, so a factor of about 2.4 needs no fast model.
- The estimates of the probability of a failure above the level are 0.966 (standard error 0.031) of the direct ones (chi-square 28.8 with 24 degrees of freedom, p = 0.23).
- The processor time falls 3.5-fold at the expected numbers without the training runs and about twofold with them. Most of it (81%) goes to the fast runs. At least 45,567 of the 164,707 inputs needed a second cascade with the other collapse rule, which the count of AC runs leaves out.
- A second calculation with separate code repeated the direct failures at all hours and 12,000,000 inputs of the test and found the same failures. A second test with new random numbers verified all 24 actions again, with 172,527 AC runs.

**Limits.** The verified statement holds only if the declared share is right at every hour, and the test itself cannot show that it is wrong. The share was estimated here from 48,000,000 direct runs, more than a direct verification needs, so this is a test of the method and no step of it. The level of 2% had been chosen on the failures of day 3 without action, so the share of 0.75% on these failures is no independent result. Since no failure lies below the level at any hour, a statement on all hours at once needs no division of the error level among them. If the share were above the declared 10% at any hour, the probability of this outcome would be at most 0.42% (0.9^52, for the 52 failures at 8 h, the fewest at any hour). The upper limits of the share that hold jointly at 95% are largest at 8 and 15 h, 5.6% and 5.3%, and lie below the declared 10%. The actions had been chosen and first verified with direct runs, which are not counted. The log is `logs/ac_model_studies/preventive_actions/verified_actions_random_accurate_runs.log`, and the table by hour is `tables/ac_model_studies/day_ac_routing_verify.dat`.

### A dispatch constrained by AC N-1 security on the same day (`ac_model_studies/preventive_actions/n1_dispatch.py`, panel (f))

**Question.** The least-cost dispatch of `verified_actions.py` has DC limits on the flows after branch outages only, and nearly all of its failures involve a voltage collapse. Would ordinary N-1 security, tested with AC power flows and a loadability margin, already bring the cascade risk below the limit Pr(ENS > 500 MWh) ≤ 1e-4, and at what cost?

**Order of the steps.** The script was stored before its first run on day 3. The results of `verified_actions.py` for this day had been read by then. The design comes from days 1 and 2 only, and a review of the script, made on day 2, preceded the run. Two points differ from the first design.
- The first design chose among the settings of `verified_actions.py` and 20 tighter ones. On day 2, none of these 55 settings met the criterion at any hour, since their dispatch has no limits for outages of units. A dispatch that is tightened step by step from an AC contingency analysis replaced it before the script was stored.
- 500,000 runs an hour were planned. The run was ended after 51 minutes to limit the computing time, before any result was read, with 400,000 runs an hour complete. The script states the rule for this case. All complete batches of runs are used, and their number depends on the time only.

**Setup.**
- Cases: the base case, each of the 177 single branch outages that do not split the network, and the outage of each unit in operation, at forecast load and solar output. A lost unit gives neither active nor reactive power, and the other units take over its output by their headroom.
- Criterion for each case: the AC power flow with reactive limits has a solution at 100% and at 105% of the load, every voltage is at least 0.90 p.u. after an outage (0.94 p.u. in the base case), no branch exceeds its trip threshold, and no load is shed.
- Dispatch: least-cost DC dispatch with 10% reserve and with post-outage limits at the trip thresholds, also after outages of units. Where the AC solution shows an overload, the limit of this branch after this outage is tightened, for up to 25 rounds. No Monte Carlo run is used in the choice.
- A second dispatch leaves out the outages of units. The cascade model starts with branch outages only, so this dispatch shows how much of the cost and of the effect comes from the unit outages.
- The criterion was verified with a second power-flow code on days 1 and 2. Both codes found the same failed cases in all 32 dispatches compared.

**Result.**
- The N-1 dispatch, built for the criterion above with branch and unit outages, lowers the mean risk over the day 5.2 times, from 1.49e-3 to 2.88e-4, but does not bring it below the limit. With the stricter rule, the risk lies above 1e-4 at 16 of 24 hours (8 to 23 h), and its whole 95% interval at 15. The whole interval lies below the limit at 3 hours (3 to 5 h). The largest risk is 7.53e-4 [6.70e-4, 8.42e-4] at 19 h.
- This result depends on the collapse rule. With the uniform rule alone, the risk lies above the limit at the same number of hours, 16 (15). With the milder rule alone, it lies above the limit at no hour and is at most 3.75e-5 [2.10e-5, 6.18e-5] at 16 h. N-1 security would thus be enough if a voltage collapse followed the milder rule. Without action, the risk exceeds the limit at 10 hours even with this rule.
- The dispatch meets the whole criterion at 11 of 24 hours. At 9 to 21 h, one case fails. After the outage of branch 79-80, branch 77-78 feeds the loads of buses 78 and 79 alone and is at 1.00 to 1.09 of its trip threshold, which redispatch of the units cannot change. At 19 and 20 h the excess is 0.04%, so the count of 11 hours is sensitive to the threshold and to the voltage set point at bus 77 (see the next section). None of the failures with one initiating outage comes from this case. Of the 11 hours that meet the criterion, 3 (8, 22 and 23 h) have an estimated risk above the limit, at 8 h within the sampling error.
- Runs with two initiating outages cause 2,444 of the 2,761 failures (88.5% [87.3, 89.7]), runs with one cause 316 (11.4% [10.3, 12.7]), and runs with none cause 1. Runs with two outages alone put the risk above the limit at the same 16 hours. N-1 security does not cover these outages. The tighter post-outage limits and larger reserves of the verified actions lower this part of the risk as well.
- Of the 316 failures with one outage, 281 start with a branch whose outage meets the criterion at that hour, 232 of them with branch 38-37. These outages cause no trip at forecast load, so the errors of the load and solar forecasts cause them. The other 35 start with an outage that splits the network and is not a case of the criterion.
- The dispatch without the outages of units costs 0.23% more than the least-cost dispatch and lowers the mean risk 2.9 times (100,000 runs an hour, an estimate only). Nearly all of the added cost of N-1 security, 4.08%, therefore comes from the outages of units, which the cascade model never draws.
- The verified actions cost 1.61% more and hold the risk below the limit at all hours. Their mean risk is 5.9 times lower than that of the N-1 dispatch. They do not give the same service, since they meet the security criterion at no hour. They fail it in 1 or 2 branch outages and 2 to 5 unit outages at every hour.

| Day 3, AC model, Pr(ENS > 500 MWh) | Without action | N-1 dispatch, branch outages only | N-1 dispatch, branch and unit outages | Verified actions |
|---|---|---|---|---|
| Runs at each hour | 1,000,000 | 100,000 | 400,000 | 2,000,000 |
| Hours with a risk above 1e-4, stricter rule (whole 95% interval above) | 23 (22) | 21 (18) | 16 (15) | 0 (0) |
| Hours with a risk above 1e-4, uniform rule, milder rule, both rules | 23, 10, 10 | 21, 5, 5 | 16, 0, 0 | 0, 0, 0 |
| Hours with the whole 95% interval below 1e-4 | 0 | 0 | 3 | 24 |
| Largest risk over the day | 4.30e-3 [4.17e-3, 4.43e-3] at 16 h | 1.13e-3 [9.31e-4, 1.36e-3] at 16 h | 7.53e-4 [6.70e-4, 8.42e-4] at 19 h | 7.50e-5 [6.35e-5, 8.80e-5] at 14 h |
| Mean risk over the day | 1.49e-3 | 5.16e-4 | 2.88e-4 | 4.86e-5 |
| Mean risk from runs with two outages, with one | 1.14e-3, 3.57e-4 | 4.43e-4, 7.33e-5 | 2.55e-4, 3.29e-5 | 4.85e-5, 6.3e-8 |
| Share of the failures with two initiating outages | 76.1% (27,249 of 35,817) | 85.8% (1,062 of 1,238) | 88.5% (2,444 of 2,761) | 99.8% (2,329 of 2,333) |
| Hours that meet the AC N-1 criterion | 0 | 11, for branch outages | 11 | 0 |

| Cost over the day, against the least-cost dispatch | N-1 dispatch, branch outages only | N-1 dispatch, branch and unit outages | Verified actions |
|---|---|---|---|
| Added energy cost (lowest to highest at one hour) | 0.233% (0.19% to 0.30%) | 4.077% (2.67% to 4.89%) | 1.611% (0.21% to 2.55%) |
| Unit-hours in operation, added to 398 | 16 | 137 | 168 |
| Start-ups within the day, added to 17 | 1 | 10 | 20 |
| Added cost with 250 $ for each added unit-hour | 0.387% | 5.393% | 3.225% |
| Added cost with 1,000 $ for each added start-up | 0.271% | 4.461% | 2.380% |

The no-load cost of 250 dollars an hour and the start-up cost of 1,000 dollars are assumed values, since the case file has none. They are applied to the net differences in the daily totals, and the percentages refer to the energy cost of the least-cost dispatch (2,602,463 dollars), which contains neither.

**Limits.**
- The criterion asks for no margin below the trip thresholds at forecast load, and the dispatch brings an overloaded branch down to only about 99% of its threshold. The thresholds are no equipment ratings. Operators work with ratings that lie below relay settings, so ordinary practice is tighter than this baseline. The conclusion holds for N-1 security at the trip thresholds without a margin for forecast errors. Such a margin was not tested. The verified actions, with tighter post-outage limits, show that a margin also lowers the risk from two outages, which alone puts the risk of this dispatch above the limit at 16 hours.
- The dispatch is the first secure one that the procedure finds and not the secure dispatch of least cost, so its added cost is an upper value for this reserve.
- The loadability margin of 5% and the voltage limit decided no case of this dispatch on day 3. All of its failed cases are branch loadings.
- One random branch in 25% of the hours and two in another 25% is far above real rates. With both outage probabilities ten times smaller, the risk of the N-1 dispatch would exceed 1e-4 at no hour (at most 7.5e-5), that of the least-cost dispatch at 14. This was calculated from the same runs after the results were read. On day 4 it would exceed the limit at two hours (see the section on `cvar_limit_day4.py`).
- Outages of units without output, which still support the voltage, are not cases of the criterion.
- Each hour is dispatched alone, without ramp limits or minimum run times.
- One day and one test system were used, and the AC model is preliminary and has not been validated against observed cascades.

### One dispatch for both AC N-1 security and a limit on the cascade risk (`ac_model_studies/preventive_actions/n1_dispatch_with_risk_limit.py`, panel (f))

**Question.** The verified actions of `verified_actions.py` hold the cascade risk below the limit at every hour of day 3 but meet the AC N-1 criterion at none. The N-1 dispatch of the section above has a risk above the limit at 16 hours. Can one dispatch meet both requirements at each hour, and what does it cost, compared with the least-cost dispatch, with the N-1 dispatch alone, and with the verified actions alone?

**Order of the steps.** The script was stored before its first run on day 3 and was not changed afterwards. All results of the two scripts for this day had been read by then. The settings come from them, so their choice is informed by day 3, while the verification uses new samples only. Before it was stored, the script ran on four hours of day 2 as a test of the code.

**Setup.**
- The dispatch is the iterative one of `n1_dispatch.py` with the same criterion for outages of branches and of units, the same limit of 25 rounds, and the same choice of the round. Two starting values differ. Every unit holds a reserve of r instead of 10%, and the limits on the flows after branch outages start at m times the trip thresholds instead of 1.0. Limits are tightened where the AC solution shows an overload and never relaxed.
- Up to three settings are tried at each hour. The first is the setting (r, m) that `verified_actions.py` accepted at this hour. The second has m lower by 0.05. The third has r higher by 0.05, up to 30%, and m lower by 0.10.
- Each attempt is verified on new direct AC runs with the betting test of `verified_actions.py` and the same limit, Pr(ENS > 500 MWh) ≤ 1e-4 for the stricter rule. There is no search. The error probability is divided among the 24 hours and the three attempts, so all accepted dispatches have a risk below the limit jointly with a confidence of at least 97.5%.
- After an accepted attempt, further new runs bring the number of runs of this dispatch to at least 500,000. This number depends on the data, since the test stops early when failures are few, so the 95% intervals below are exact only for a fixed number of runs. The verified statement does not rest on them.

**Result.**
- The risk was verified at 23 of 24 hours, each time at the first attempt, that is, with the reserve and the limits of the verified actions. At 11 of these hours (0 to 8, 22, and 23 h), the dispatch also meets the AC N-1 criterion in full. At the other 12 (9 to 11 and 13 to 21 h), it meets the criterion except for one case, the loading of branch 77-78 after the outage of branch 79-80 (at 1.0004 to 1.09 of its trip threshold from 9 to 21 h). Redispatch of the units cannot change this loading, since the branch then carries the whole load of buses 78 and 79. At 19 and 20 h, a voltage set point of 1.012 instead of 1.006 p.u. at bus 77 would remove the excess, and at the other hours even 1.06 p.u. would not. No other case fails at any hour.
- At 12 h, none of the three attempts was accepted. With the first setting (10% reserve, limits at 0.75), 70 of 1,000,000 runs were failures, and the test reached no decision. The estimate of 7.00e-5 [5.46e-5, 8.84e-5] lies below the limit, but this is no verified statement. Tighter limits did not lower the risk at this hour. With limits at 0.70, the attempt ended above the limit (120 failures in 760,000 runs, 1.58e-4 [1.31e-4, 1.89e-4]). With 15% reserve and limits at 0.65, the test again reached no decision (98 failures in 1,000,000 runs, 9.80e-5 [7.96e-5, 1.19e-4]). Failures with one initiating outage rose from 5 in the first attempt to 30 and 26 in the other two, 15 of which start with the outage of branch 79-80, the one case that fails the criterion. The dispatches of all three attempts meet the criterion except for this case. A second calculation with 800,000 new runs of the first attempt found 76 failures, 9.50e-5 [7.5e-5, 1.19e-4], so its estimate of 7.00e-5 should not be read as a sign that this hour meets the limit.
- The risk of the 23 accepted dispatches lies between 2.00e-6 [5.1e-8, 1.11e-5] at 17 h and 4.62e-5 [2.96e-5, 6.87e-5] at 13 h, with the whole 95% interval below the limit at all of them. The mean over the 24 hours, with the last attempt at 12 h, is 2.69e-5, against 2.88e-4 with the N-1 dispatch alone and 4.86e-5 with the verified actions alone.
- Of the 275 failures of the accepted dispatches, 273 start with two outages and 2 with the outage of branch 8-9, which splits the network. At 12 h, 32 of the 98 failures of the last attempt start with one outage or none.
- All failures occur with the uniform collapse rule. With the milder rule alone, no failure occurred in the 12,520,000 runs of the dispatches of the last attempts (one in 12.2 million new runs of the second calculation, at 20 h).
- The energy cost over the day is 5.151% higher than that of the least-cost dispatch, 1.032% higher than that of the N-1 dispatch, and 3.484% higher than that of the verified actions. These totals contain the last attempt at 12 h, which is not verified. Over the 23 hours with a verified dispatch, the figures are 5.109%, 0.995%, and 3.448%.
- The energy cost understates the cost of meeting both requirements, since more units run. Unit-hours rise from 398 without action to 686, and start-ups within the day from 17 to 57. With the assumed 250 dollars for each added unit-hour and 1,000 dollars for each added start-up, the added cost is 9.455% against the least-cost dispatch and 3.534% against the N-1 dispatch.
- All energy costs use one linear cost for each unit, its average cost at full output, and the comparison depends on this choice. Evaluated with the quadratic costs of the case file, the stored dispatches for both requirements would cost 0.84% more than the least-cost dispatch and 2.57% less than the N-1 dispatch on day 3 (1.43% more and 1.85% less on day 4). No dispatch was optimized for these costs, so this is a sensitivity and not a result.

| Day 3, AC model, Pr(ENS > 500 MWh) | Without action | N-1 dispatch, branch and unit outages | Verified actions | Both requirements |
|---|---|---|---|---|
| Runs at each hour | 1,000,000 | 400,000 | 2,000,000 | 500,000 to 1,000,000 |
| Hours with a verified risk | 0 | not tested | 24 | 23 (not at 12 h) |
| Hours that meet the AC N-1 criterion in full, except for the one case | 0, 0 | 11, 13 | 0, 0 | 11, 13 |
| Hours with a verified risk that also meet the criterion in full, except for the one case | 0, 0 | not tested | 0, 0 | 11, 12 |
| Hours with an estimated risk above 1e-4 (whole 95% interval above) | 23 (22) | 16 (15) | 0 (0) | 0 (0) |
| Hours with the whole 95% interval below 1e-4 | 0 | 3 | 24 | 23 |
| Largest risk over the day | 4.30e-3 [4.17e-3, 4.43e-3] at 16 h | 7.53e-4 [6.70e-4, 8.42e-4] at 19 h | 7.50e-5 [6.35e-5, 8.80e-5] at 14 h | 9.80e-5 [7.96e-5, 1.19e-4] at 12 h (not verified), otherwise 4.62e-5 [2.96e-5, 6.87e-5] at 13 h |
| Mean risk over the day | 1.49e-3 | 2.88e-4 | 4.86e-5 | 2.69e-5 |
| Share of the failures with two initiating outages | 76.1% | 88.5% | 99.8% | 99.3% (273 of 275) at the verified hours, 67.3% (66 of 98) at 12 h |

| Cost over the day | N-1 dispatch, against no action | Verified actions, against no action | Both requirements, against no action | Both requirements, against the N-1 dispatch |
|---|---|---|---|---|
| Added energy cost (lowest to highest at one hour) | 4.077% (2.67% to 4.89%) | 1.611% (0.21% to 2.55%) | 5.151% (2.61% to 6.26%) | 1.032% (-0.09% to 1.98%) |
| Unit-hours in operation, added (398 without action, 535 with the N-1 dispatch) | 137 | 168 | 288 | 151 |
| Start-ups within the day, added (17 without action, 27 with the N-1 dispatch) | 10 | 20 | 40 | 30 |
| Added cost with 250 $ for each added unit-hour | 5.393% | 3.225% | 7.918% | 2.426% |
| Added cost with 1,000 $ for each added start-up | 4.461% | 2.380% | 6.688% | 2.140% |
| Added cost with both | 5.777% | 3.994% | 9.455% | 3.534% |

The percentages refer to the energy cost of the dispatch of comparison (2,602,463 dollars without action and 2,708,561 dollars for the N-1 dispatch), and the assumed values apply to the net differences in the daily totals. The setting, the risk with its interval, and the cost at each hour are in `tables/summary_figure/day_ac_n1_risk.dat`.

**A second test day.** The stage `day4` repeated the study on day 4 of `random_accurate_runs_day4.py`, with the spring/fall weekday load profile and 100% of day 1's solar output. Its settings and steps were in the script when it was stored, before its first run on this day, and nothing was changed afterwards. One setting holds for all hours. The first one, 10% reserve and limits at 0.75, was set before the first run of this script on day 4, but it had been run on day 3. It had kept the estimated risk below the limit at all hours of day 3 with the dispatch of `verified_actions.py` (see the paragraph on one setting for all hours there). Limits at 0.70, and 15% reserve with limits at 0.65, were the second and the third.
- The first setting was verified at all 24 hours at the first attempt, again jointly with a confidence of at least 97.5% for this day. The dispatches meet the AC N-1 criterion in full at 14 hours and except for the one case at the other 10 (8 to 13 and 17 to 20 h, at 13 and 17 h by 0.04% only). No other case fails, and the second power-flow code found the same failed cases.
- The risk lies between 2.00e-6 [5.1e-8, 1.11e-5] at 2 h and 5.56e-5 [3.97e-5, 7.57e-5] at 6 h (500,000 to 720,000 runs an hour), with a mean of 3.30e-5 and the whole 95% interval below the limit at all hours. All 421 failures start with two outages and occur with the uniform collapse rule. With the milder rule alone, none of the 12,480,000 runs is a failure.
- The energy cost over the day is 4.902% higher than that of the least-cost dispatch (2.68% to 6.23% at one hour) and 0.751% higher than that of the N-1 dispatch of this day (-0.53% to 1.53%), which costs 4.120% more than the least-cost dispatch. Unit-hours rise from 397 without action to 701, and start-ups within the day from 28 to 39. With the assumed values for both, the added cost is 8.131% against the least-cost dispatch and 2.052% against the N-1 dispatch, which adds 5.994% itself.
- This study did not estimate the risk of the N-1 dispatch on day 4. By later estimates, it lies above the limit at 21 hours of this day (see the section on `cvar_limit_day4.py`).
- The same first setting was tried at 12 to 14 and 16 h of day 3 and was not verified at 12 h, so it is no setting that always passes.

Over both days, 47 of 48 hours have a verified dispatch. It meets the criterion in full at 25 of them and except for the one case at 22. Each day has its own error probability of 2.5%, so the statements of both days hold jointly with a confidence of at least 95%. The table of day 4 is `tables/ac_model_studies/day4_ac_n1_risk.dat`.

**Computation.** The 26 attempts took 7,919,000 runs up to their decisions and, with the further runs, 14,280,000 runs or 4.6 core-hours. The whole run took 37 minutes with 15 processes on a computer in use by other runs. Day 4 took 12,480,000 runs, 3.1 core-hours, and 19 minutes. Outside the script, the second power-flow code of `n1_dispatch.py` (its function `second_task`) repeated all cases for the 24 dispatches of the last attempts on each day and found the same failed cases. The largest differences were 8e-6 p.u. and 0.2% of a trip threshold.

**Limits.**
- The settings were chosen after day 3 had been read. The verification holds for the dispatches of each day, but the number of verified hours is no forecast for other days. The statement for day 3 has its own error probability of 2.5%, beside that of `verified_actions.py`.
- The numbers of runs of the test were set before the run. At 12 h, a longer test might have accepted the first setting. It was not tried.
- The criterion asks for no margin below the trip thresholds at forecast load, and these thresholds are no equipment ratings.
- Each dispatch is one that the procedure finds in at most 25 rounds and not the least costly one, so its added cost is an upper value. The same holds for the N-1 dispatch, which costs 0.09% more at 4 h than the dispatch that meets both requirements. The difference of 1.032% between the two is therefore no exact price of the limit on the risk.
- At 8 to 22 h, a limit after a branch outage cannot be met. The largest excess, 12 to 89 MW, is that of the one case, whose flow follows from the loads of two buses. At 17 h of day 3 and at 18 to 21 h of day 4, the flows of branches 19-20 and 53-54 also exceed their tightened limits, by at most 4.0 MW. The units cannot change these flows either, and they cause no failed case.
- The verification holds for the two collapse rules and for the outage probabilities of the model, which are far above real ones.
- Each hour is dispatched alone, without ramp limits or minimum run times, and the 57 start-ups within the day were not limited.
- One test system was used, and the AC model is preliminary and has not been validated against observed cascades.

### N-1 dispatch with limits for harmful double outages (`ac_model_studies/preventive_actions/n1_dispatch_double_outages.py`)

**Question.** The N-1 dispatch has an estimated risk above 1e-4 at 16 hours of day 3 and at 21 of day 4, and 88.5% and 82.9% of its failures start with two outages. Planning and operating practice adds selected double outages to the N-1 criterion. Would this dispatch bring the risk Pr(ENS > 500 MWh) under the stricter rule below 1e-4 if it were also secured against the double outages that a deterministic screening with the AC model finds harmful? What would it cost, compared with the N-1 dispatch and with the verified actions that meet the criterion (`n1_dispatch_with_risk_limit.py`)?

**Order of the steps.** The script, with its three variants and its rules for the outcome, was stored before this dispatch was computed, screened, or run on day 3 or 4. All results of the earlier scripts for these days had been read. The dispatch was designed on days 1 and 2 only. A review of the script and a second calculation with separate code, both on days 1 and 2, came before the first run on day 3. The review led to variant B.

**Setup.**
- *Screening.* Each of the 17,205 pairs of branches and each of the 186 branches alone goes out once in the AC cascade model, from the base case of the dispatch and with both collapse rules. An outage is harmful if its loss under the stricter rule is above 500 MWh. Variant F screens all outages at the forecast of load and solar output, as in day-ahead security analysis. Variant S adds the most likely forecast errors that bring the net load to its 99% and to its 1% quantile. Variant B screens at the forecast a selected list in place of all outages, the 186 branches and the 585 pairs of branches that share a bus. This is the nearest stand-in for the selections of practice that the data of the test system allow.
- *Limits.* This dispatch starts from the N-1 dispatch. After a harmful outage, no branch may exceed its trip threshold. The DC flows after the outage are corrected where the AC solution shows a higher loading. Screening and dispatch are repeated 12 times. An outage whose loss is above 500 MWh even without a further trip gets no limits, and a limit that no dispatch can meet is left out.
- *Choice of the round.* The dispatch with the fewest failed cases of the N-1 criterion is taken, then the one with the least probability of outages that are still harmful, and then the one with the lowest cost. No random run enters the choice.
- *Verification.* New direct runs at each hour with the sequential test of `n1_dispatch_with_risk_limit.py`, in one attempt with the error level that a first attempt has there, and at least 500,000 runs an hour. All accepted dispatches of one variant and one day have a risk below 1e-4 jointly with a confidence of at least 98.75%.
- *Rules for the outcome of a variant.* "Enough" if the test accepts at 23 or more of 24 hours on both days, "not enough" if the estimate lies above 1e-4 at 4 or more hours of either day, and "nearly enough" otherwise. The verified actions are "enough" by the same rules.

**Result.** By the rules set in advance, limits for harmful double outages, screened at three net-load levels (S), are enough in this model, those at the forecast alone (F) are nearly enough, and those for the selected list (B) are not enough. In the tables, the first value of a cell belongs to day 3 and the second to day 4, except where the row names the day.

| Pr(ENS > 500 MWh), stricter rule | N-1 dispatch | F, forecast | S, three net-load levels | B, selected list | Verified actions with AC N-1 constraints |
|---|---|---|---|---|---|
| Runs at each hour, million | 0.4, 0.4 | 0.5 to 1.0, 0.5 to 1.0 | 0.5, 0.5 | 0.5 to 1.0, 0.5 to 1.0 | 0.5 to 1.0, 0.5 to 0.72 |
| Hours accepted by the test | not tested | 23, 22 | 24, 23 | 2, 2 | 23, 24 |
| Hours not accepted | not tested | 12 h, 11 and 18 h | none, 18 h | all but 1 and 2 h, all but 2 and 3 h | 12 h, none |
| Hours with an estimate above 1e-4 (whole 95% interval above) | 16 (15), 21 (16) | 0 (0), 1 (1) | 0 (0), 1 (1) | 19 (16), 19 (18) | 0 (0), 0 (0) |
| Hours with the whole 95% interval below 1e-4 | 3, 0 | 24, 23 | 24, 23 | 3, 3 | 23, 24 |
| Mean risk over the day | 2.88e-4, 3.95e-4 | 2.36e-5, 4.26e-5 | 9.92e-6, 3.25e-5 | 1.93e-4, 2.70e-4 | 2.69e-5, 3.30e-5 |
| Largest risk, day 3 | 7.53e-4 [6.70e-4, 8.42e-4] at 19 h | 7.20e-5 [5.63e-5, 9.07e-5] at 12 h | 4.00e-5 [2.44e-5, 6.18e-5] at 10 h | 3.68e-4 [3.17e-4, 4.25e-4] at 14 h | 9.80e-5 [7.96e-5, 1.19e-4] at 12 h |
| Largest risk, day 4 | 2.08e-3 [1.94e-3, 2.23e-3] at 19 h | 5.66e-4 [5.02e-4, 6.36e-4] at 18 h | 5.56e-4 [4.93e-4, 6.25e-4] at 18 h | 6.84e-4 [6.13e-4, 7.60e-4] at 18 h | 5.56e-5 [3.97e-5, 7.57e-5] at 6 h |
| Different harmful pairs of the variant, sum over the hours, in the N-1 dispatch and in the chosen dispatches | | 325 to 0, 389 to 24 | 754 to 1, 1,295 to 68 | 30 to 0, 33 to 1 | |
| Pairs with limits, sum over the hours | | 499, 519 | 930, 1,423 | 43, 47 | |

| Cost over the day | N-1 dispatch | F, forecast | S, three net-load levels | B, selected list | Verified actions with AC N-1 constraints |
|---|---|---|---|---|---|
| Added energy cost against the N-1 dispatch | | 0.842%, 0.819% | 1.221%, 1.220% | 0.080%, 0.089% | 1.032%, 0.751% |
| Lowest to highest at one hour, day 3 | | -0.08% to 1.83% | 0.20% to 2.44% | -0.08% to 0.43% | -0.09% to 1.98% |
| Lowest to highest at one hour, day 4 | | -0.03% to 1.61% | 0.00% to 2.65% | -0.08% to 0.51% | -0.53% to 1.53% |
| Added energy cost against the least-cost dispatch | 4.077%, 4.120% | 4.953%, 4.972% | 5.348%, 5.389% | 4.160%, 4.212% | 5.151%, 4.902% |
| Unit-hours in operation, added to 535 and 559 | | 67, 74 | 108, 104 | 19, 17 | 151, 142 |
| Start-ups within the day, added to 27 and 38 | | 26, 34 | 24, 29 | 19, 21 | 30, 1 |
| Added cost against the N-1 dispatch with 250 $ for each added unit-hour and 1,000 $ for each added start-up | | 2.420%, 2.690% | 3.104%, 3.180% | 0.957%, 0.989% | 3.534%, 2.052% |

- *S, three net-load levels.* The test accepted the dispatches at all 24 hours of day 3 and at 23 of day 4, for 1.221% and 1.220% more energy cost than the N-1 dispatch. The exception is 18 h of day 4. Every further round there fails more cases of the N-1 criterion than the first dispatch, from the third one on one case more, and the choice puts the criterion first. It therefore kept the N-1 dispatch with all of its 66 harmful pairs and a risk of 5.56e-4, while the verified action of this hour was accepted (2.00e-5 [9.6e-6, 3.7e-5]). From the second further round on, one harmful pair was left. No random run was made for these rounds, so it is not known whether one of them meets the limit.
- *F, the forecast alone.* The test accepted the dispatches at 23 and 22 hours, for 0.842% and 0.819% more energy cost. At 18 h of day 4, F also kept the N-1 dispatch, with 24 harmful pairs and a risk of 5.66e-4. At 12 h of day 3 and 11 h of day 4, the test reached no decision within 1,000,000 runs (72 and 66 failures, 7.20e-5 [5.6e-5, 9.1e-5] and 6.60e-5 [5.1e-5, 8.4e-5]). The verified actions were not accepted at 12 h of day 3 either, in three attempts, while S was accepted there (2.40e-5 [1.2e-5, 4.2e-5]).
- *B, the selected list.* The test accepted the dispatches at two hours of each day, for 0.080% and 0.089% more energy cost over the day. At one of these hours (2 h of day 3 and 3 h of day 4), the dispatch is the N-1 dispatch itself. The list holds only 30 of the 325 and 33 of the 389 pairs that are harmful at the forecast in the N-1 dispatches. The mean risk falls by about a third, and the estimate lies above 1e-4 at 19 hours of each day. At 8 hours of each day, it lies above that of the N-1 dispatch. The two dispatches are the same at 4 of these 16 hours, so a part of these differences is sampling error.
- *Outages without limits.* Outages that are harmful at the forecast start only 47.8% and 43.8% of the failures of the N-1 dispatch, and those that are harmful at one of the three points of S start 59.4% and 75.5%. Nevertheless, F lowers the mean risk 12 and 9 times. The limits thus also lower the risk from outages that the screening does not list.
- *Comparison with the verified actions.* The complete list of double outages does as well as the verified actions in the number of hours. S and the verified actions are each accepted at 47 of 48 hours. S has a higher energy cost than the verified actions on both days, by 0.187% and 0.465%. With the assumed no-load and start-up costs, it costs 0.425% less on day 3 and 1.120% more on day 4. F costs less on day 3 and more on day 4 by both measures (0.189% less and 0.067% more energy cost, 1.102% less and 0.633% more with the assumed costs). The variants use no random run to choose a dispatch and have one attempt at each hour. The settings of the verified actions rest on a search with random runs of day 3, and their test allowed up to three attempts.
- *N-1 criterion.* The chosen dispatches of the three variants meet the criterion in full at 11 hours of day 3 and 14 of day 4 and except for the one case, branch 77-78 after the outage of branch 79-80, at the other 13 and 10. These are the same numbers as for the verified actions.
- *Outages that stay harmful.* Apart from 18 h of day 4, only the outage of branches 45-46 and 45-49 stays harmful, with S at 21 h of day 3 and at 19 and 20 h of day 4 and with B at 19 h of day 4. Its loss lies above 500 MWh even if no branch trips, so it gets no limits. Limits that no dispatch can meet were left out with S alone, all on branch 77-78 after double outages with branch 79-80.
- *Remaining failures.* Of the 119 failures with S on day 3, 62 start with a pair that has limits. The limits hold at the three points, while the random runs have other forecast errors.
- *Collapse rule.* With the milder rule alone, the estimate for the N-1 dispatch lies above 1e-4 at no hour of day 3 and at one hour of day 4, and that of the three variants at no hour. The result thus concerns the uniform rule and the stricter rule.

**Computation.** Each variant screened 312 dispatches a day, with 5.4 million AC runs for F, 16.3 million for S, and 0.24 million for B. Screening and dispatch together took 8.6 core-hours on day 3 and 8.0 on day 4. The verification took 40.9 and 40.3 million runs (15.2 and 12.4 core-hours), of which 22.0 and 18.2 million came before the decisions. Day 3 took 11,113 s and day 4 9,949 s with 8 processes on a shared machine.

**Second calculation with separate code** (its program was finished before the runs of day 3 had ended; it is not part of the repository).
- It calculated the data of both days, the limits, the linear programs of the chosen rounds, the choice of the rounds, the screening of the first and of the chosen dispatches, the decisions of the test, the costs, the outcome, and every printed number again, and it repeated the failures of the verification with the same random numbers. Of its 10,399 comparisons for day 3 and 10,728 for day 4, none lies outside its tolerance. It uses the AC model of this repository and one function of `n1_dispatch.py`.
- New runs with other random numbers, 70,000 for each dispatch at 12 and 18 h of day 3 and at 11 and 18 h of day 4, agree with the estimates. Of the 44 p-values, for the runs with one and with two outages apart, the smallest is 0.032 (S at 12 h of day 3).

**Limits.**
- The cascade model starts with at most two outages of branches, both at the same time, and all pairs are equally likely. The screening of F and S covers every set of outages with which a run can start, and it uses the cascade model, the loss, and the collapse rules by which the risk is then judged. "Enough" for F or S therefore means that limits for a complete list of pairs are enough in this model. Outages of three branches and pairs of a branch and a unit do not occur in it.
- Practice rarely has a complete list, since a power grid with 10,000 branches has 50 million pairs. It selects pairs that are expected to be severe or that have a common cause, and it studies two outages in sequence with a redispatch between them. Other selections than that of B can do better or worse.
- The dispatches are not secure against all pairs in the usual sense, since a pair after which branches trip gets no limits if the loss stays at or below 500 MWh.
- The dispatch has no redispatch between the outages or after them, which raises its cost. The procedure finds one dispatch that meets the limits and not the least costly one. The same holds for the N-1 dispatch and for the verified actions, so a difference in cost between them can lie above or below the price of the further limits.
- All energy costs use one linear cost for each unit, its average cost at full output. Evaluated with the quadratic costs of the case file, the stored dispatches would cost less than the N-1 dispatch, by 0.34% and 0.36% with F, by 0.64% and 0.61% with S, and by 2.57% and 1.85% with the verified actions (B 0.03% less and 0.03% more). The verified actions would then cost less than F and S on both days. No dispatch was optimized for these costs, so this is a sensitivity and not a result.
- The trip thresholds are no equipment ratings, and no margin below them is asked for, which lowers the cost. Every hour is dispatched alone, without ramp limits or minimum run times.
- The probabilities of outages are far above real ones, one test system is used, and the AC model is preliminary and has not been validated against observed cascades.

The logs are `logs/ac_model_studies/preventive_actions/n1_dispatch_double_outages.log` for day 3 and `n1_dispatch_double_outages_day4.log` in the same folder for day 4, with the outcome of both days. The tables by hour are `tables/ac_model_studies/day_ac_n1_double.dat` and `tables/ac_model_studies/day4_ac_n1_double.dat`.

### A limit on the CVaR, verified for the actions of the same day in the AC model (`ac_model_studies/preventive_actions/cvar_limit.py`)

**Question.** The script `verified_actions.py` verified Pr(ENS > 500 MWh) ≤ 1e-4 for a dispatch at each hour of day 3. This limit does not say how large the losses above 500 MWh are. Do the same 24 actions also keep the conditional value-at-risk (CVaR), the mean of the worst fraction β = 1e-4 of the ENS outcomes, at or below 1,000 MWh at every hour, jointly with confidence of at least 97.5%?

**Order of the steps.** The limit of 1,000 MWh and all constants of the test were set after the estimates of the earlier runs of `verified_actions.py` for this day had been read (420 to 820 MWh with the actions and 825 to 4,260 MWh without). The limit is therefore no independent choice. The acceptance says that this limit holds in the model, and not that another limit would have been met. A review of the script was made first. The script was then stored before the first new run. The test uses new runs with a new seed only. Nothing was changed after the results were read.

**Design.**
- The actions, the dispatches, and the model are those of `verified_actions.py`, and nothing is chosen again. ENS is the loss under the stricter rule.
- For every t, the CVaR is at most t + E[(ENS − t)+]/β. At each hour, t is set in advance as the 200th largest loss of the 2,000,000 earlier runs of the action (212 to 370 MWh). The statement E[(ENS − t)+] ≤ β (1,000 − t) then implies the limit on the CVaR.
- The losses are capped at M = 1.15 times the forecast load. The part of the mean above the cap has an analytic bound, since ENS cannot exceed the load of the run, a sum of zonal lognormal terms. The bound is at most 0.065% of β (1,000 − t), and it is subtracted from the limit of the test.
- A stake that starts at 1 is multiplied in every run by a factor whose mean is at most 1 if the CVaR exceeds the limit. The action is accepted when the stake reaches 24/0.025 = 960. By Ville's inequality, a false acceptance has a probability of at most 0.025 over the day, whatever the stopping rule, and no variance is declared. The size of the bet is set before each block of 100,000 runs from earlier runs only. An attempt ends without a decision after 20,000,000 runs.
- Synthetic tests before the script was stored, with the CVaR expression at the limit, accepted falsely in 5.0e-4 to 6.8e-4 of the cases, against a level of 1.04e-3 for each hour. If the model behaves as in resamples of the earlier runs, all 24 hours were expected to be accepted with a probability of 90%.

**Result.** The limit was verified at all 24 hours.

| Day 3, AC model, CVaR at β = 1e-4, stricter rule | Least-cost dispatch (earlier runs) | Action (new runs) |
|---|---|---|
| Hours with the limit of 1,000 MWh verified, jointly with confidence of at least 97.5% | not tested | 24 of 24 |
| Hours with an estimate above 1,000 MWh | 20 | 0 |
| Hours with the whole 95% interval above, below | 19, 3 | 0, 24 |
| Largest estimate over the day, MWh | 4,257 [4,244, 4,269] at 15 h | 896 [857, 934] at 20 h |
| Smallest estimate over the day, MWh | 825 [753, 891] at 3 h | 429 [356, 515] at 8 h |
| Mean of the 24 estimates, MWh | 2,246 | 631 |
| Energy cost over the day (from `verified_actions.py`) | 0 (reference) | +1.611% |

- The estimated CVaR without action is 1.36 to 8.48 times that with the action (median 3.19).
- In the new runs, Pr(ENS > 500 MWh) with the actions lies between 2.60e-5 [1.70e-5, 3.81e-5] (8 h) and 6.50e-5 [5.02e-5, 8.28e-5] (6 h; 23 h has the same count), and the whole 95% interval lies below 1e-4 at 24 of 24 hours. This confirms the limit of `verified_actions.py` on separate runs.
- The contrast between the two dispatches depends on the collapse rule, as the next table shows.

| Hours with an estimated CVaR above 1,000 MWh (whole 95% interval above, below) | Stricter rule | Uniform rule alone | Milder rule alone | Both rules |
|---|---|---|---|---|
| Without action, 1,000,000 earlier runs an hour | 20 (19, 3) | 20 (19, 3) | 1 (1, 23) | 1 (1, 3) |
| With the actions, 1,000,000 to 15,800,000 new runs an hour | 0 (0, 24) | 0 (0, 24) | 0 (0, 24) | 0 (0, 24) |
| With the actions and trip thresholds 10% lower, 400,000 earlier runs an hour | 13 (5, 5) | 13 (5, 4) | 0 (0, 24) | 0 (0, 4) |

With the milder rule alone, the least-cost dispatch exceeds the limit only at 17 h (1,066 MWh [1,054, 1,080]), and the CVaR with the actions is at most 363 MWh [344, 379] at 7 h. According to these estimates, an action is needed for this limit at the other 19 hours (18 with the whole interval above the limit) only if a voltage collapse follows the uniform rule.

The statement on the CVaR and the earlier one on Pr(ENS > 500 MWh) each hold with a confidence of at least 97.5%, and both hold jointly with at least 95%. A second calculation from the stored runs gave the same decisions and numbers, and 11 million new runs at 8, 12, 17, 19, and 20 h gave CVaR estimates between 435 and 831 MWh, in agreement with the table.

**Computation.** The decisions took 4.61e7 runs, 500,000 (1 h) to 15,800,000 (20 h) by hour, with a median of 1,000,000. Two hours took 47% of them, 20 h (15.8 million) and 12 h (5.7 million). At 20 h, the CVaR lies nearest to the limit. At 12 h, rare losses of most of the load widen the distribution. The 12 hours that were accepted before 1,000,000 runs continued to this number for the estimates, so 4.98e7 runs were made in 15.9 core-hours, 1.15 ms a run. The study took 1 h 53 min with 11 processes on a shared machine.

**Result by hour** (estimates in MWh with 95% intervals; the values are in `day_ac_cvar.dat`).

| Hour | CVaR without action | CVaR with the action | t | Runs to the acceptance, million | With the action and trip thresholds 10% lower (estimate only) |
|---|---|---|---|---|---|
| 0 | 1,242 [1,164, 1,332] | 587 [484, 692] | 221 | 0.8 | 467 [382, 577] |
| 1 | 1,002 [950, 1,054] | 471 [398, 554] | 219 | 0.5 | 843 [719, 963] |
| 2 | 984 [920, 1,043] | 601 [518, 683] | 263 | 0.6 | 916 [828, 1,011] |
| 3 | 825 [753, 891] | 605 [541, 668] | 370 | 0.6 | 938 [855, 1,002] |
| 4 | 866 [782, 934] | 508 [426, 599] | 248 | 0.6 | 889 [817, 942] |
| 5 | 916 [852, 969] | 542 [461, 628] | 271 | 0.6 | 1,065 [943, 1,158] |
| 6 | 1,188 [1,115, 1,271] | 625 [542, 712] | 273 | 0.7 | 748 [595, 897] |
| 7 | 1,288 [1,220, 1,366] | 601 [527, 679] | 356 | 0.7 | 1,284 [1,132, 1,443] |
| 8 | 2,813 [2,523, 3,129] | 429 [356, 515] | 220 | 0.7 | 1,024 [765, 1,303] |
| 9 | 4,179 [4,169, 4,189] | 506 [425, 591] | 244 | 0.8 | 1,095 [867, 1,346] |
| 10 | 3,167 [2,812, 3,527] | 689 [599, 775] | 277 | 1.5 | 1,030 [873, 1,125] |
| 11 | 2,604 [2,313, 2,906] | 579 [491, 680] | 266 | 1.1 | 1,127 [923, 1,323] |
| 12 | 2,334 [2,070, 2,582] | 788 [711, 871] | 281 | 5.7 | 2,638 [2,114, 3,202] |
| 13 | 2,598 [2,309, 2,886] | 727 [625, 829] | 252 | 2.4 | 1,170 [958, 1,364] |
| 14 | 2,968 [2,626, 3,319] | 725 [634, 825] | 338 | 1.7 | 1,444 [1,277, 1,597] |
| 15 | 4,257 [4,244, 4,269] | 502 [420, 593] | 212 | 0.8 | 957 [760, 1,139] |
| 16 | 3,793 [3,412, 4,047] | 738 [640, 844] | 272 | 1.9 | 1,257 [1,035, 1,448] |
| 17 | 3,157 [2,822, 3,476] | 644 [539, 751] | 257 | 1.2 | 928 [712, 1,143] |
| 18 | 2,552 [2,311, 2,802] | 745 [647, 846] | 273 | 2.3 | 1,139 [804, 1,508] |
| 19 | 2,757 [2,475, 3,036] | 601 [494, 731] | 333 | 1.3 | 1,005 [695, 1,349] |
| 20 | 2,745 [2,480, 3,037] | 896 [857, 934] | 302 | 15.8 | 1,196 [1,137, 1,257] |
| 21 | 2,249 [2,086, 2,434] | 677 [590, 767] | 280 | 1.3 | 819 [661, 994] |
| 22 | 2,076 [1,903, 2,252] | 684 [577, 806] | 225 | 1.6 | 926 [779, 1,042] |
| 23 | 1,346 [1,297, 1,393] | 683 [591, 787] | 337 | 0.9 | 901 [767, 1,035] |

**Limits.**
- The result is sensitive to the trip thresholds. With thresholds 10% lower, the estimated CVaR of the same actions exceeds the limit at 13 of 24 hours, with the whole 95% interval above it at 5, and is at most 2,638 MWh [2,114, 3,202] at 12 h. These are estimates from the 40 largest losses of each hour and no verified statement. The verified limit holds only for the trip thresholds that the model assumes.
- The limit and every t were set after the earlier estimates for this day had been read. The number of hours above the limit without action is a description and no independent test. At 1 and 2 h, the interval without action includes the limit.
- At 20 h, the margin is small. The new estimate is 896 MWh, against 821 MWh in the earlier runs. At single hours, the new estimates differ from the earlier ones by −15% (19 h) to +21% (17 h), and on average by +1.2%.
- The bootstrap intervals hold for each hour separately, cover slightly less than 95% (93% to 94% on average in tests before the run, 88% at the lowest hour), and miss more often, since the upper end is too low. Where the number of runs depends on the losses, the estimates are slightly low (0.8% on average in these tests). The verified statement does not rest on these intervals.
- The AC model is preliminary and has not been validated against observed cascades. Half of its runs start with an outage, far above real rates, so β = 1e-4 is a tail fraction within this model. The statement covers the two collapse rules and no harsher one.
- The energy cost understates the cost of the actions, as stated in the section on `verified_actions.py`.
- One day was run once. The run shows the test at work, and the confidence of 97.5% follows from the argument in the docstring.

### The CVaR limit of the first test day on the second one, and the risk of the N-1 dispatch there (`ac_model_studies/preventive_actions/cvar_limit_day4.py`)

**Questions.** (1) The section above verified CVaR ≤ 1,000 MWh at β = 1e-4 on day 3, with a limit that had been set after the estimates of that day were read. Do the actions of day 4 meet the same limit, which was set before any run on day 4? (2) The N-1 dispatch of day 3 has a risk Pr(ENS > 500 MWh) above 1e-4 at 16 of 24 hours. At how many hours is this so on day 4?

**Order of the steps.** The limit, the tail fraction, the confidence level, the test with its stopping numbers, and the rule for t come from `cvar_limit.py`, which was stored before the first run of any script on day 4. The script of this section was stored later, before its own first run on day 4. All other results for day 4 that existed by then had been read, among them the estimates of Pr(ENS > 500 MWh) for these actions (2.0e-6 to 5.6e-5) and the size of the losses without action. No CVaR of any dispatch of day 4 had been computed, and the N-1 dispatch of day 4 had not been run. The decision to make this test was therefore informed by the earlier results, and its limit was not.

**Design.**
- The actions are the verified ones of `n1_dispatch_with_risk_limit.py --stage day4`, which also meet the AC N-1 criterion, except for one case at some hours. They had been chosen and verified for Pr(ENS > 500 MWh) ≤ 1e-4 and not for a limit on the CVaR.
- The test is the one of the section above, with a level of 0.025/24 at each hour, blocks of 100,000 new runs, and at least 1,000,000 and at most 20,000,000 runs an hour. The value t of each hour is the loss that is exceeded in a fraction β of the 500,000 to 720,000 earlier runs of the action (120 to 248 MWh). An hour without a decision 75 minutes after the start would have counted as undecided.
- For the second question, the N-1 dispatch (reserve 10%, no tightening) was run 400,000 times an hour. This is an estimate and no test.

**Result 1.** The limit was verified at all 24 hours, jointly with a confidence of at least 97.5%, after 300,000 to 1,700,000 runs an hour.

| Day 4, AC model, stricter rule | Without action (1,000,000 stored runs an hour) | N-1 dispatch (400,000 new runs an hour) | Verified actions with AC N-1 constraints (1,000,000 to 1,700,000 new runs an hour) |
|---|---|---|---|
| Hours with CVaR ≤ 1,000 MWh verified | not tested | not tested | 24 of 24 |
| Hours with an estimated CVaR above 1,000 MWh (whole 95% interval above, below) | 22 (21, 1) | 15 (12, 8) | 0 (0, 24) |
| Estimated CVaR, smallest, mean, largest, MWh | 910, 2,383, 4,229 | 665, 1,406, 3,018 | 163, 436, 674 |
| Hours with an estimated Pr(ENS > 500 MWh) above 1e-4 (whole interval above, below) | 24 (24, 0) | 21 (16, 0) | 0 (0, 24) |
| Largest estimate of Pr(ENS > 500 MWh) | 5.77e-3 at 8 h | 2.08e-3 at 19 h | 5.82e-5 at 16 h |

**Result 2.** The risk of the N-1 dispatch lies above the limit at 21 of 24 hours, by the estimates. Both test days together give 37 of 48 hours.

| N-1 dispatch, hours with an estimated Pr(ENS > 500 MWh) above 1e-4 (whole 95% interval above) | Day 3 | Day 4 |
|---|---|---|
| Stricter rule | 16 (15) | 21 (16) |
| Uniform rule alone | 16 (15) | 21 (15) |
| Milder rule alone | 0 | 1 (0), 1.02e-4 [7.36e-5, 1.39e-4] at 9 h |
| Runs that start with two outages alone | 16 | 21 |
| Both outage probabilities ten times smaller | 0, at most 7.5e-5 | 2, 2.08e-4 at 19 h and 1.25e-4 at 20 h |

- On day 4, 3,143 of the 3,790 failures of this dispatch start with two outages and 647 with one, 269 of them at 19 h. For the outages of all 647, the dispatch meets the criterion, which is tested at forecast load, while the runs have forecast errors. On day 3, 35 of the 316 failures with one outage start with one of the 9 branches whose outage splits the network, for which the criterion has no case.
- The row with smaller outage probabilities was calculated from the same runs after the results had been read. It makes the probability of one outage and that of two outages each ten times smaller and gives the remaining weight to runs without an outage, none of which failed on day 4. If the outage rate of every line were ten times smaller and outages were independent, two outages would be 100 times less likely, and no hour would exceed the limit (at most 8.1e-5, from the second calculations described below).
- The counts are estimates. Of the 37 hours, 31 have the whole interval above the limit, and 29 still do after a correction for 48 hours. With the further runs of the second calculations below, 35 hours have the whole interval above the limit.
- The one hour with the milder rule is within sampling error, and further runs put it below the limit (see the second calculations below).
- N-1 security at the trip thresholds is thus not enough for this limit at most hours of either day in this model, by the estimates. With the milder rule it would be enough at 47 of the 48 hours by these runs and at all 48 with the further ones, and with outage probabilities ten times smaller at 46.

**Result by hour** (estimates with 95% intervals; CVaR and t in MWh; the values are in `day4_ac_cvar.dat`).

| Hour | CVaR with the action | t | Runs to the acceptance, million | CVaR of the N-1 dispatch | Pr(ENS > 500 MWh) with the action | Pr(ENS > 500 MWh) of the N-1 dispatch |
|---|---|---|---|---|---|---|
| 0 | 324 [274, 383] | 156 | 0.5 | 762 [661, 858] | 1.60e-5 [9.15e-6, 2.60e-5] | 1.12e-4 [8.21e-5, 1.51e-4] |
| 1 | 413 [338, 490] | 136 | 0.5 | 805 [688, 907] | 3.60e-5 [2.52e-5, 4.98e-5] | 1.12e-4 [8.21e-5, 1.51e-4] |
| 2 | 163 [153, 174] | 120 | 0.3 | 665 [567, 750] | 0 [0, 3.69e-6] | 8.75e-5 [6.09e-5, 1.22e-4] |
| 3 | 295 [245, 349] | 139 | 0.4 | 732 [593, 882] | 2.70e-5 [1.78e-5, 3.93e-5] | 7.25e-5 [4.86e-5, 1.04e-4] |
| 4 | 264 [217, 313] | 126 | 0.3 | 738 [625, 819] | 1.90e-5 [1.14e-5, 2.97e-5] | 9.50e-5 [6.72e-5, 1.30e-4] |
| 5 | 327 [263, 394] | 156 | 0.4 | 875 [753, 1,002] | 2.40e-5 [1.54e-5, 3.57e-5] | 1.40e-4 [1.06e-4, 1.82e-4] |
| 6 | 530 [434, 627] | 198 | 0.8 | 1,017 [849, 1,190] | 4.50e-5 [3.28e-5, 6.02e-5] | 1.62e-4 [1.25e-4, 2.07e-4] |
| 7 | 468 [393, 553] | 180 | 0.7 | 1,417 [1,283, 1,540] | 3.80e-5 [2.69e-5, 5.22e-5] | 2.33e-4 [1.88e-4, 2.85e-4] |
| 8 | 674 [561, 792] | 194 | 1.7 | 1,639 [1,426, 1,843] | 4.76e-5 [3.78e-5, 5.92e-5] | 3.75e-4 [3.17e-4, 4.40e-4] |
| 9 | 567 [469, 664] | 224 | 1.1 | 1,990 [1,660, 2,338] | 3.64e-5 [2.60e-5, 4.95e-5] | 8.62e-4 [7.74e-4, 9.58e-4] |
| 10 | 584 [469, 707] | 226 | 1.4 | 1,634 [1,425, 1,792] | 2.86e-5 [2.04e-5, 3.89e-5] | 3.55e-4 [2.99e-4, 4.18e-4] |
| 11 | 571 [464, 691] | 248 | 1.2 | 1,278 [1,149, 1,381] | 3.00e-5 [2.10e-5, 4.15e-5] | 2.40e-4 [1.94e-4, 2.93e-4] |
| 12 | 483 [400, 569] | 236 | 0.8 | 887 [775, 992] | 3.00e-5 [2.02e-5, 4.28e-5] | 1.40e-4 [1.06e-4, 1.82e-4] |
| 13 | 473 [398, 556] | 222 | 0.8 | 868 [740, 991] | 2.90e-5 [1.94e-5, 4.16e-5] | 1.25e-4 [9.28e-5, 1.65e-4] |
| 14 | 391 [321, 465] | 191 | 0.7 | 1,027 [863, 1,170] | 2.00e-5 [1.22e-5, 3.09e-5] | 1.20e-4 [8.85e-5, 1.59e-4] |
| 15 | 480 [375, 604] | 184 | 0.8 | 1,052 [892, 1,206] | 2.90e-5 [1.94e-5, 4.16e-5] | 1.57e-4 [1.21e-4, 2.02e-4] |
| 16 | 639 [536, 744] | 213 | 1.1 | 1,737 [1,394, 2,110] | 5.82e-5 [4.48e-5, 7.43e-5] | 2.65e-4 [2.17e-4, 3.21e-4] |
| 17 | 438 [347, 535] | 185 | 0.8 | 2,575 [2,308, 2,902] | 2.70e-5 [1.78e-5, 3.93e-5] | 7.60e-4 [6.77e-4, 8.50e-4] |
| 18 | 322 [272, 380] | 192 | 0.6 | 1,845 [1,571, 2,175] | 9.00e-6 [4.12e-6, 1.71e-5] | 5.77e-4 [5.05e-4, 6.57e-4] |
| 19 | 369 [319, 427] | 197 | 0.7 | 3,018 [2,630, 3,417] | 1.90e-5 [1.14e-5, 2.97e-5] | 2.08e-3 [1.94e-3, 2.23e-3] |
| 20 | 362 [309, 426] | 190 | 0.7 | 2,706 [2,405, 3,066] | 1.80e-5 [1.07e-5, 2.84e-5] | 1.25e-3 [1.15e-3, 1.37e-3] |
| 21 | 576 [459, 705] | 182 | 0.9 | 2,413 [2,167, 2,704] | 3.70e-5 [2.61e-5, 5.10e-5] | 7.85e-4 [7.01e-4, 8.77e-4] |
| 22 | 465 [384, 555] | 189 | 0.7 | 1,318 [1,073, 1,578] | 3.90e-5 [2.77e-5, 5.33e-5] | 2.48e-4 [2.01e-4, 3.01e-4] |
| 23 | 290 [250, 335] | 174 | 0.4 | 756 [657, 857] | 9.00e-6 [4.12e-6, 1.71e-5] | 1.17e-4 [8.63e-5, 1.56e-4] |

**Computation.** The decisions took 1.83e7 of the 2.55e7 runs (8.25 core-hours, 24 min with 23 processes). The runs of the N-1 dispatch took 25 min with 9 processes at the same time.

**Second calculations** (with separate code that is not part of this repository, after the results had been read). Two calculations repeated the study.
- Both applied the test again to the stored blocks and accepted the same 24 hours after the same numbers of runs. The risks, their intervals, and the CVaR estimates of the table are the same. In their simulations at the boundary of the null hypothesis, the share of false acceptances was 0.052% (94 of 180,000 tests) and 0.023%, below the level of 0.104%.
- A second code for the AC cascades, written from the case file and the rules of this page, gave the same loss under the stricter rule within 0.01 MWh for all 732 stored failures with the actions and for 298 failures of the N-1 dispatch. In 180,000 repeated runs, 1,246 of the 1,248 losses above 100 MWh were the same, and no loss changed side at 500 MWh. This code uses the same model rules, so it tests the calculation and not the model.
- The AC N-1 criterion gave the same failed cases for all 96 dispatches of both days with a second power flow.
- New runs with other random numbers, 15.4 million in one calculation and 18.2 million in the other, agree with the estimates. For the actions of day 4, the exact upper bounds of Pr(ENS > 500 MWh) from 1,000,000 new runs an hour, each at the level 0.025/24, are at most 8.4e-5.
- With the new runs added, the estimated risk of the N-1 dispatch lies above the limit at 37 hours in one calculation and at 38 in the other (6 h of day 3 is then at 1.02e-4 [8.1e-5, 1.27e-4]), and 35 hours have the whole interval above the limit in both.
- With the milder rule alone, the estimate at 9 h of day 4 falls below the limit in both, 9.3e-5 [7.7e-5, 1.11e-4] from 1,280,000 runs and 9.1e-5 [8.0e-5, 1.03e-4] from 2,520,000.
- The bootstrap intervals of the CVaR are somewhat too narrow. At 23 h, 800,000 new runs gave a CVaR of 983 MWh [874, 1,108] for the N-1 dispatch, against 756 [657, 857] in the table.

**Limits.**
- The limits of the section above hold here too, above all the two collapse rules, the assumed trip thresholds, and the outage probabilities far above real rates. The sensitivity of these actions to lower trip thresholds was not studied.
- The estimates of the CVaR with the actions rest on the 100 to 170 largest losses of each hour. The bootstrap intervals cover slightly less than 95%, and their upper end is too low more often than their lower end is too high. The verified statement does not rest on them.
- The confidence of 97.5% holds for this day and this limit. It does not cover the limits on Pr(ENS > 500 MWh) or the results for day 3 at the same time.
- The test says nothing on cost. The costs of these actions are in the section on `n1_dispatch_with_risk_limit.py`.

### The risk at the outage rates of two utilities (`ac_model_studies/preventive_actions/utility_outage_rates.py`)

**Question.** In the cascade model, one random branch is out in 25% of the hours and two random branches in another 25%, far above real rates. With these probabilities, the N-1 dispatch has an estimated risk Pr(ENS > 500 MWh) above 1e-4 at 37 of the 48 hours of days 3 and 4. How large is the risk if outages start as often, and in such groups, as in the records of two utilities, Bonneville (BPA) and New York (NYISO)? At how many hours does it exceed one event in ten years, and do the verified actions stay below this limit?

**Order of the steps.** The rates, the groups of branches, the limit, and the numbers of runs were set on December 13, 2026, before the first run of the script and after all earlier results for days 3 and 4 had been read. The script was stored before its full run. A small test of the code at two hours of day 3, with other seeds and 1,000 runs of each group an hour, had printed 0, 3, and 12 failures with one, two, and three branches out for the N-1 dispatch and 0, 2, and 7 for the actions. Nothing was changed in response to them. The stage `added` was written after the results of the full run and those of two further calculations with separate code (see below) had been read. It was stored before its runs.

**Outage rates.** I. Dobson, D. A. Maldonado, and M. Anitescu, "The statistical spread of transmission outages on a fast protection time scale based on utility data," IEEE Transactions on Power Systems, vol. 41, no. 1, pp. 296-306, Jan. 2026, group the automatic outages of lines that begin in the same minute and share substations into patterns.

| Utility | Years | Lines | Patterns | One line | Two lines | Three or more lines | Patterns an hour for 186 branches |
|---|---|---|---|---|---|---|---|
| Bonneville (BPA) | 19 | 608 | 11,836 | 93% | 5% | 2% | 0.0218 |
| New York (NYISO) | 12 | 1,238 | 7,362 | 93% | 6% | 1% | 0.0105 |

Every branch of the test system, also a transformer, counts as a line. One branch out means any of the 186 branches, two any of the 585 pairs that share a bus (3.4% of all pairs), and three or more any of the 2,389 connected sets of three branches. Within each group, all sets have the same probability. This is an assumption, and so are the use of three branches for all larger patterns and the use of a line rate for transformers. Every outage stays for the whole hour.

**Design.** At each hour and for each of the two dispatches, new direct AC runs follow the forecast errors of the model, 200,000 with one branch out, 40,000 with two, and 40,000 with three. The two dispatches use the same random numbers. The loss is that of the stricter rule. The risk of an hour is the sum over the groups of the patterns an hour times the share of failures. The limit is a risk of 1/87,600 = 1.14e-5 in each hour, which corresponds to one event in ten years. It borrows the frequency of the customary criterion of one day in ten years for resource adequacy, which is not a criterion for cascades. The 95% intervals are those of Fay and Feuer (1997) for weighted sums of Poisson counts. An action is verified at this limit if the weighted sum of the exact upper limits of its three failure probabilities, each at the level 0.025/144, lies below it. These statements hold jointly for the 48 hours with a confidence of at least 97.5%, for the rates of both utilities.

**Result for cascades that start with a line or transformer outage.** With the rates of BPA, the N-1 dispatch exceeds one event in ten years at 14 of 48 hours by the estimate, and with those of NYISO at 2. The count of 14 depends on the assumption that transformers go out as often as lines (see below). At the 47 hours with a verified action, the action is verified below this limit too, for both utilities. At noon of day 3, no action had been verified at the limit of 1e-4. The dispatch of the last attempt is used there, and its entries below hold only for cascades that start with an outage.

| | BPA | NYISO |
|---|---|---|
| N-1 dispatch, hours above the limit | 14 (8 on day 3, 6 on day 4) | 2 (both on day 4) |
| Hours with the whole 95% interval above the limit, below it | 12, 34 | 2, 46 |
| Largest risk (19 h of day 4) | 6.66e-5 [6.21e-5, 7.14e-5] | 3.13e-5 [2.91e-5, 3.36e-5] |
| Mean risk over the 48 hours | 9.88e-6 [9.68e-6, 1.01e-5] | 4.32e-6 [4.22e-6, 4.42e-6] |
| Actions (at noon of day 3 the last attempt), hours above the limit | 0 | 0 |
| Hours verified below the limit, for cascades that start with an outage | 48 | 48 |
| Largest risk (1 h of day 4) | 4.05e-6 [3.52e-6, 4.75e-6] | 1.68e-6 [1.41e-6, 2.03e-6] |
| Largest bound | 6.49e-6 | 2.82e-6 |
| Mean risk over the 48 hours | 1.54e-6 [1.50e-6, 1.60e-6] | 5.70e-7 [5.47e-7, 5.94e-7] |
| Mean risk of the N-1 dispatch over that of the actions | 6.4 | 7.6 |

- The 14 hours are 11 h and 16 to 22 h of day 3 and 9 h and 17 to 21 h of day 4. The two hours are 19 h and 20 h of day 4. The estimate at 11 h of day 3 lies only 1% above the limit, and a repetition with as many new runs gives 13 hours (see the second calculations below).
- No hour has an estimated risk above 1e-4, for either dispatch and either utility.
- The same bound as for the actions shows the N-1 dispatch below the limit at 26 hours (BPA) and 42 hours (NYISO).
- If the two days stood for all days of a year, the mean risks would give one event in 12 and 26 years with the N-1 dispatch and in 74 and 200 years with the actions.
- Outages of one, two, and three branches contribute 40%, 29%, and 31% to the mean risk of the N-1 dispatch with the rates of BPA, and 2%, 36%, and 62% to that of the actions.
- At four hours (BPA) and six hours (NYISO), all between midnight and 6 AM, the action has a higher estimated risk than the N-1 dispatch. Both lie below the limit there.
- Under the milder rule alone, neither dispatch exceeds the limit at any hour. The largest risk is 1.75e-6 (N-1 dispatch, BPA, 9 h of day 4).

**Comparison with the stored runs.** The first 5,000 stored runs of every hour were repeated with their seeds for the N-1 dispatch of day 4 and for the actions of both days, except noon of day 3. All losses above 100 MWh are identical (1,013, 704, and 708). The numbers of failures with one branch out and with two branches that share a bus agree with those of the stored direct runs (chi-square over the hours, p between 0.29 and 1.00 in the eight comparisons). Among the stored runs without an outage, one of about 4.8 million failed for the N-1 dispatch on day 3 and none for the other three cases. The stored runs of the last attempt at noon of day 3 are not in this count.

**Cascades without an initiating outage (stage `added`).** Forecast errors alone can also load a branch above its trip threshold. New direct runs of the actions without an outage, 63.1 million at the 47 hours with a verified action, gave no failure. Together with the bounds above, the risk of all cascades is verified below one event in ten years at these 47 hours for both utilities, jointly with a confidence of at least 95% (largest bounds 1.01e-5 and 7.71e-6). At noon of day 3, the dispatch of the last attempt failed 45 times in 5,000,000 runs without an outage, a risk of 9.00e-6 [6.56e-6, 1.20e-5]. With the outages, the estimate is 1.16e-5 (BPA) and 1.01e-5 (NYISO), close to the limit. This hour is therefore not verified.

**Sensitivity of the number of hours above the limit (stage `added`).**

| Assumption | BPA | NYISO |
|---|---|---|
| As above, transformers go out as often as lines | 14 | 2 |
| Transformers go out half as often | 7 | 2 |
| Transformers go out a tenth as often | 3 | 1 |
| All rates halved, as if half of the recorded outages ended too soon to start a cascade | 2 | 1 |
| Rate for each line with parallel circuits counted once (468 lines, 179 branches) | 18 | |

The numbers are hours of the N-1 dispatch, by the estimates. The 11 transformers are the branches between two voltage levels. More than half of the failures with one branch out start with a transformer, mostly with the one between buses 38 and 37. The actions exceed the limit at no hour in any of these cases.

**Second calculations** (with separate code that is not part of this repository). Two such calculations were made. Both computed the numbers again from the stored runs and found the same values. One of them also made 26.88 million new runs with its own sampling code and random numbers. These runs give 13 (BPA) and 2 (NYISO) hours above the limit for the N-1 dispatch and none for the actions, and they agree with the runs of the study (chi-square by hour and number of branches, p = 0.66 and 0.11). This calculation also found a risk of 1.06e-5 [1.02e-5, 1.09e-5] without an outage at noon of day 3 by importance sampling. The other calculation made 32.66 million runs of the actions without an outage at the other 47 hours, found no failure, and verified the same 47 hours.

The second calculations also found two further limits.
- Connected sets of four and six branches fail more often than sets of three. If the larger patterns follow the distribution fitted in the paper, the N-1 dispatch exceeds the limit at 18 instead of 14 hours with the rates of BPA and still at 2 with those of NYISO. The actions then stay below the limit at all hours for cascades that start with an outage. For all cascades together, the runs would no longer suffice to verify them at the rates of BPA.
- The stored direct runs of the earlier studies, weighted with these rates, already give 9 to 11 hours (BPA) and 2 to 3 hours (NYISO) above the limit for the N-1 dispatch. For this dispatch, the study is thus a more exact estimate of a result that the earlier runs contained. This was found only afterwards.

**Computation.** 26.88 million new runs, 7.2 core-hours, 2,964 s with 14 processes on a shared machine. The stage `added` made 68.1 million runs in 10.8 core-hours, 2,100 s with 20 processes.

**Limits, and what the results do not show.**
- They hold within the cascade model with its assumed trip thresholds and its two collapse rules. The model has not been validated against observed cascades. The limit of one event in ten years is therefore not a statement about real blackouts.
- The outage rates belong to two real networks and not to the test system. They are means over all hours and seasons, and rates at the hours of a storm can be far higher. The paper does not state how long the outages last. They may include momentary outages, which probably rarely start a cascade.
- The paper speaks of lines only. The 14 hours with the rates of BPA become 3 if transformers go out a tenth as often as lines.
- The intervals cover the sampling error of the runs. They do not cover the uncertainty of the rates, the groups of branches, or the model.
- The hours at which the N-1 dispatch exceeds the limit are estimates and not results of a test. Only the statements on the actions are verified. The section on `n1_dispatch_verified_hours.py` verifies the hours at which this dispatch alone lies below a limit. On average over the 48 hours, the risk of the N-1 dispatch lies below the limit for both utilities.
- The actions were chosen for the probabilities of the model and the limit of 1e-4. A less costly action may meet the limit of this study, which chose no action.

The log is `logs/ac_model_studies/preventive_actions/utility_outage_rates.log`, and the table by hour is `tables/ac_model_studies/day_ac_utility_rates.dat`.

### Hours at which the N-1 dispatch alone is verified below a limit (`ac_model_studies/preventive_actions/n1_dispatch_verified_hours.py`)

**Question.** The earlier sections state at how many hours of days 3 and 4 the N-1 dispatch lies above a limit by the estimate. At which hours do the runs show, with a stated confidence, that this dispatch alone keeps Pr(ENS > 500 MWh) below the limit?

**Order of the steps.** The counts for the limit of 1e-4 and those for cascades that start with an outage follow from the stored runs of earlier studies and were known when the script was written. The script was stored on December 14, 2026, before any of its new runs, which start without an outage. A test of the code with 4,000 runs an hour and other random numbers followed before these runs, and its outcome was not used.

**Design.** The dispatch was found without any cascade simulation, so all stored direct runs are new to it.
- *Limit of 1e-4 an hour, outage probabilities of the model.* There are 400,000 stored direct runs at each hour, 19.2 million in all. An hour is verified if the exact upper limit of its risk, at the one-sided level 0.025/48, lies below 1e-4. The risk is shown to lie above 1e-4 if the exact lower limit at this level does. Each of these two counts holds jointly for the 48 hours with a confidence of at least 97.5%.
- *Limit of one event in ten years (1.14e-5 an hour), outage rates of two utilities.* For cascades that start with an outage, the bound is that of the section on `utility_outage_rates.py`. For all cascades, the exact upper limit for runs without an outage, at the level 0.025/48, is added. It comes from 129.3 million new direct runs, 1.0 to 9.4 million at an hour. This is 1.35 times the number that would verify the hour for BPA if no run failed. Where this exceeds 10 million, it is the number for NYISO, and where that exceeds 10 million too, the number for BPA with the milder rule alone. For one collapse rule, the statements on all cascades hold jointly for the 48 hours and both utilities with a confidence of at least 95% (97.5% for cascades that start with an outage).

**Result.** Whether this dispatch alone keeps the risk below the limit depends on the collapse rule, the outage rates, and the limit. The table gives numbers of hours out of 48. With the uniform rule alone, all of them are those of the stricter rule.

| Limit, outage rates, cascades | Verified below the limit, stricter rule | Above it by the estimate, stricter rule | Verified below the limit, milder rule alone | Above it by the estimate, milder rule alone |
|---|---|---|---|---|
| 1e-4 an hour, outage probabilities of the model, all cascades | 2 | 37 | 47 | 1 |
| One event in ten years, BPA, cascades that start with an outage | 26 | 14 | 48 | 0 |
| One event in ten years, BPA, all cascades | 23 | 14 | 48 | 0 |
| One event in ten years, NYISO, cascades that start with an outage | 42 | 2 | 48 | 0 |
| One event in ten years, NYISO, all cascades | 41 | 2 | 48 | 0 |

- *Limit of 1e-4.* The two verified hours are 3 h and 4 h of day 3. At 29 hours, the risk is shown to lie above the limit, and at the other 17 neither is shown. Under the milder rule alone, only 9 h of day 4 is not verified, and no hour is shown to lie above the limit.
- *Rates of BPA.* For cascades that start with an outage, the hours without a verification are 9 h, 11 to 13 h, and 16 to 22 h of day 3 and 7 h, 9 h, and 14 to 22 h of day 4. For all cascades, 8 h, 12 h, and 13 h of day 4 are added. The bound for cascades that start with an outage lies close to the limit there (1.05e-5 to 1.13e-5). More than 10 million runs would have been needed, so the number of runs was set for NYISO.
- *Rates of NYISO.* The hours without a verification are 19 h and 20 h of day 3 and 9 h and 19 to 21 h of day 4, and for all cascades also 12 h of day 3.
- *Runs without an outage.* Three of the 129.3 million failed, all under the uniform rule, two of 1.8 million at 12 h and one of 2.0 million at 13 h of day 3. The two failures are the reason why 12 h is not verified for NYISO. At 13 h, the estimate for all cascades at the rates of BPA is 1.01e-5, below the limit. An earlier estimate from about 200,000 stored runs without an outage, also with one failure, was 1.45e-5 (section on `missed_share_and_action_cost.py`).

**Second calculation with separate code** (not part of this repository; it uses the same cascade model and the same stored runs). It found the same counts. It also made 13.0 million of the new runs again from their seeds, all runs of the two hours with a failure and 200,000 at each other hour, and met the same three failures.

**Limits.**
- An hour that is not verified is not shown to lie above the limit, and it does not follow that it needs an action. The counts also depend on the numbers of runs.
- The statement that this dispatch alone is sufficient holds only together with the collapse rule, the outage rates, and the limit.
- It holds within the cascade model with its assumed trip thresholds. The rates of two networks are applied to a test system, so nothing here is a statement about the systems of these utilities. The other limits of the section on `utility_outage_rates.py` apply too.

**Computation.** The new runs took 24.0 core-hours, 4,942 s with 30 processes on a shared machine. The log is `logs/ac_model_studies/preventive_actions/n1_dispatch_verified_hours.log`, and the table by hour is `tables/ac_model_studies/n1_dispatch_verified_hours.dat`.

### Limits for harmful double outages at the outage rates of two utilities (`ac_model_studies/preventive_actions/double_outage_limits_utility_rates.py`)

**Question.** With the outage probabilities of the model, the N-1 dispatch with flow limits for the double outages that a screening finds harmful (`n1_dispatch_double_outages.py`) was accepted at the limit of 1e-4 at 47 of the 48 hours of days 3 and 4 with the screening at three points of the net load (S), and at 45 hours with the screening at the forecast alone (F). The verified actions were also accepted at 47 hours, and `utility_outage_rates.py` verified them at these hours below one event in ten years (1/87,600 an hour) at the outage rates of BPA and NYISO. Does the dispatch with limits for harmful double outages meet this second limit as well?

**Order of the steps.** The script was stored with its SHA-256 on December 14, 2026, before any run of S or F at these rates, and the run checked this hash at its start. All results of `utility_outage_rates.py` and of `n1_dispatch_double_outages.py` had been read. The second calculation (see below) was written and tested before the run. Its tests made 1,931 runs of S and F, 960 with other random numbers and without a printed outcome, and the others as repetitions of stored direct runs of `n1_dispatch_double_outages.py`. The result at one hour was not new. At 18 h of day 4, `n1_dispatch_double_outages.py` had kept the N-1 dispatch for both variants, so with the same random numbers the stored runs of `utility_outage_rates.py` already held the result of S and F at this hour. Before its new runs, the script repeated all 280,000 stored runs of the N-1 dispatch at 3 h of day 3 from their seeds and found the same 159 failures and the same lists of failing groups.

**Design.**
- *Runs.* At each hour of days 3 and 4 and for each variant, there are new direct AC runs with the forecast errors of the model, 200,000 with one branch out, 40,000 with two branches that share a bus, and 40,000 with three connected branches. They use the functions and the seeds of `utility_outage_rates.py` without a change, so S, F, the N-1 dispatch, and the verified actions face the same inputs and outages. S and F are taken from the stored rounds of `n1_dispatch_double_outages.py` by the choice rule of that script, and no other dispatch is chosen. The N-1 dispatch and the verified actions are not run again, apart from the test. Their stored runs of `utility_outage_rates.py` are read, with the dispatch of the last attempt at noon of day 3, as there.
- *Risk and test.* The loss is that of the stricter rule, and each collapse rule is also counted alone. The risk, the rates of BPA and NYISO, the 95% intervals of Fay and Feuer, and the limit of one event in ten years (1.14e-5 an hour) are those of `utility_outage_rates.py`. An hour is verified for a dispatch and a utility if the weighted sum of the exact upper limits of the three failure probabilities, each at the level 0.025/144, lies below the limit. For each variant, these statements hold jointly for the 48 hours and both utilities with a confidence of at least 97.5%, and for S and F together with at least 95%.
- *Outcome.* For each variant and utility, the number of hours above the limit by the estimate and the number verified below it, both also for 1e-4, and the mean risk over the 48 hours, compared with those of the other two dispatches by the ratio alone. Either answer was to be stated as it is. No rule set in advance says how many hours count as meeting the limit.

**Result.** For cascades that start with an outage, both variants are verified below one event in ten years at 47 of 48 hours with the rates of BPA and at all 48 with those of NYISO. The only hour without a verification is 18 h of day 4 with the rates of BPA, where both variants are the N-1 dispatch. The mean risk of S is 1.07 (BPA) and 1.04 (NYISO) times that of the verified actions, and that of F is 1.42 and 1.40 times.

| | BPA | NYISO |
|---|---|---|
| S, hours above the limit by the estimate | 1 (18 h of day 4) | 0 |
| S, hours with the whole 95% interval above the limit, below it | 1, 47 | 0, 48 |
| S, hours verified below the limit | 47 (all but 18 h of day 4) | 48 |
| F, hours above the limit by the estimate | 1 (18 h of day 4) | 0 |
| F, hours with the whole 95% interval above the limit, below it | 1, 47 | 0, 48 |
| F, hours verified below the limit | 47 (all but 18 h of day 4) | 48 |
| N-1 dispatch (stored runs), hours above the limit, hours verified below it | 14, 26 | 2, 42 |
| Verified actions (stored runs, at noon of day 3 the last attempt), hours above the limit, hours verified below it | 0, 48 | 0, 48 |
| Largest risk of S and F (18 h of day 4), the same as that of the N-1 dispatch there | 1.59e-5 | 7.04e-6 |
| Bound of S at 18 h of day 4 | 2.17e-5 | 9.78e-6 |
| Mean risk over the 48 hours, S | 1.65e-6 [1.59e-6, 1.71e-6] | 5.95e-7 [5.67e-7, 6.24e-7] |
| Mean risk over the 48 hours, F | 2.19e-6 [2.12e-6, 2.26e-6] | 8.01e-7 [7.69e-7, 8.34e-7] |
| Mean risk over the 48 hours, N-1 dispatch | 9.88e-6 [9.68e-6, 1.01e-5] | 4.32e-6 [4.22e-6, 4.42e-6] |
| Mean risk over the 48 hours, verified actions | 1.54e-6 [1.50e-6, 1.60e-6] | 5.70e-7 [5.47e-7, 5.94e-7] |
| Mean risk over that of the verified actions, S, F, N-1 dispatch | 1.07, 1.42, 6.40 | 1.04, 1.40, 7.58 |

- *18 h of day 4.* `n1_dispatch_double_outages.py` kept the N-1 dispatch there for both variants (see its section), so S, F, and this dispatch face the same runs and have the same estimates. The bound of S lies above the limit with the rates of BPA and below it with those of NYISO. At the other 47 hours, the bound of S is at most 4.73e-6 (BPA) and 2.01e-6 (NYISO), both at 15 h of day 3, by the table by hour of the log.
- *F at two further hours.* At these rates, F is also verified at 12 h of day 3 and 11 h of day 4, where the test of `n1_dispatch_double_outages.py` had reached no decision at 1e-4 within 1,000,000 runs.
- *Comparison by hour* (from the table by hour of the log). By the estimate, S lies at no hour above the N-1 dispatch. F lies above it at three hours with the rates of BPA (3 h and 4 h of day 3 and 2 h of day 4) and at four with those of NYISO (also 1 h of day 3), all far below the limit. S lies above the verified actions at 24 of 48 hours with the rates of BPA, and with those of NYISO at 22 hours and at two more at which the printed values are equal.
- *Limit of 1e-4.* No estimate lies above 1e-4, and all four dispatches are verified below 1e-4 at all 48 hours for both utilities, the N-1 dispatch too. At these rates, this limit therefore does not separate the dispatches.
- *Collapse rules.* With the uniform rule alone, every dispatch lies above the limit at the same number of hours as with the stricter rule. With the milder rule alone, no dispatch lies above it at any hour, and the largest estimate of S and F is 1.41e-7 (S, BPA, 1 h of day 3). The script prints verified hours only for the stricter rule, although its description names them for each collapse rule alone too.
- *Verified actions.* The log gives 48 verified hours for them, while the description of the script names 47. The 48 hours count only cascades that start with an outage and include noon of day 3, where the stored runs belong to the last attempt, which was not verified at 1e-4. The 47 hours are those with a verified action, at which `utility_outage_rates.py` also verifies all cascades (stage `added`).

**Second calculation with separate code** (not part of this repository; it uses the same cascade model, case file, and stored files, and its own code for the rest). Its program and its tests were finished before the run of the script. It ended with the verdict INCOMPLETE, since one of its files was missing when it ran. This file, `frozen_inputs.json`, whose hash its own list names, was to hold the hashes of all files that the script reads, taken before the results existed. The check that no input file, such as a dispatch or a stored run, had changed since then was therefore not made. None of its 27 checks failed.
- It found the SHA-256 that had been stored for the script before the run, and 48 files of results, all written after the script had been stored, with the planned numbers of runs. It calculated the numbers of the tables again from these files, and all 731 numbers of the log that it compared agree with its own within their rounding.
- It made 526,577 of the runs again from their seeds with the cascade model, among them at every hour all runs that drew a group with a stored failure, and met the stored failures of every group (12,305 failures) and the stored counts of each collapse rule. In one complete task of 1,000 runs for each hour, variant, and number of branches out, all 328 failures are in the stored lists. All 80,000 runs with two and with three branches out of F at 12 h of day 3 and of S at 19 h of day 4 gave exactly the stored lists and counts.
- Of the first 5,000 stored direct runs of `n1_dispatch_double_outages.py` at each hour, those that start with an outage were made again with the dispatches that the script reads, and every loss above 100 MWh among them (2,948) is stored there. The failures of S and F with one branch out and with two that share a bus agree with those stored direct runs (simulated p from 0.18 to 0.93 in eight comparisons by variant, number of branches, and day).
- The counts of this section therefore rest on the script and on a second calculation that did not reach the verdict CONFIRMED.

**Limits, and what the results do not show.**
- The counts cover only cascades that start with a line or transformer outage. The script makes no runs without an initiating outage, while forecast errors alone can load a branch above its trip threshold. The next section adds such runs for S.
- S and F were designed for the outage probabilities of the model and the limit of 1e-4, not for these rates. Their limits concern outages of pairs of branches, while the runs also start with three connected branches, which stand for all larger patterns.
- The mean risks are compared by their ratio alone, without an interval, so these ratios do not show whether S has a higher risk than the verified actions or the same. Nor do the counts of verified hours rank the two, since the 48 hours of the actions include noon of day 3 with the last attempt.
- An hour that is not verified is not shown to lie above the limit, and the hours above it by the estimate are not results of a test.
- The test of the script repeated only one hour of one dispatch. The repetitions of the second calculation cover all hours.
- The other limits of `utility_outage_rates.py` apply. The rates belong to two other networks and are means over all hours and seasons, every transformer counts as a line, all larger patterns count as three branches, and the trip thresholds and collapse rules are assumed. The model has not been validated against observed cascades, so nothing here is a statement about the systems of these utilities.

**Computation.** The 26.88 million new runs of S and F took 6.0 core-hours. The whole run, with the test, took 1,310 s with 18 processes on a shared machine. The log is `logs/ac_model_studies/preventive_actions/double_outage_limits_utility_rates.log`. The script prints its results and writes no table. It stores its runs in `build/day_ac_n1_double_utility/`, from which `no_outage_runs_double_limits.py` reads the bound of S.

### Cascades without an initiating outage under the limits for harmful double outages, at the outage rates of two utilities (`ac_model_studies/preventive_actions/no_outage_runs_double_limits.py`)

**Question.** The dispatch S of `n1_dispatch_double_outages.py` adds flow limits for all harmful double outages, screened at three levels of the net load, to the N-1 dispatch. At the outage rates of BPA and NYISO, the script `double_outage_limits_utility_rates.py` verified S below one event in ten years (1/87,600 an hour) at 47 of 48 hours for BPA and at all 48 for NYISO. These counts cover only cascades that start with an outage, since that script made no runs without one, and forecast errors alone can load a branch above its trip threshold. How many hours stay verified for S if such cascades are included, and how does this part change the number of hours at which the N-1 dispatch alone lies above the limit?

**Order of the steps.** The script was stored on December 14, 2026, before any run of S or F at the outage rates of the utilities and before any of its own runs. The results of `utility_outage_rates.py`, also those of its stage `added`, were known then.

**Design.**
- The runs without an outage use the function of the stage `added` of `utility_outage_rates.py` without a change and with its seed, so S, the N-1 dispatch, and the verified actions face the same inputs. A run fails if its loss under the stricter rule exceeds 500 MWh.
- *S.* At each hour, b is the exact bound of the risk of cascades that start with an outage, from the stored runs of `double_outage_limits_utility_rates.py`, with each failure probability at the level 0.025/144. The number of runs without an outage is 1.35 times the number with which no failure would verify the sum of both parts below the limit at the rates of BPA, rounded up to 100,000 and at most 3,000,000. If b lies above the limit for BPA, the rates of NYISO set this number, and if it lies above the limit for both, no run is made. An hour is verified for a utility if b plus the exact upper limit of the failure probability without an outage, at the level 0.025/48, lies below the limit. All statements on S hold jointly with a confidence of at least 95%.
- *N-1 dispatch.* 1,000,000 runs at each hour. The risk of an hour is the estimate for cascades that start with an outage plus (1 minus the sum of the rates) times the share of failures without an outage. The outcome is the number of hours at which this sum lies above the limit, for both utilities, with and without the second part.

**Result.**
- *S.* None of the 64.3 million runs without an outage failed (1.1 to 3.0 million at an hour). For BPA, S stays verified at 47 of 48 hours for all cascades, the same hours as for cascades that start with an outage. For NYISO, it is verified at 48 hours for cascades that start with an outage and at 47 for all cascades. The hour without a verification is 18 h of day 4 in both cases. For BPA, b lies above the limit there. For NYISO, no run of this hour failed either, so its runs were too few to verify it for all cascades.
- *N-1 dispatch.* Two of the 48.0 million runs failed, both under the uniform rule and at 11 h of day 3 (2 of 1,000,000). With these cascades included, the risk lies above the limit by the estimate at 14 hours for BPA and at 2 for NYISO, as without them. The mean risk over the 48 hours rises from 9.88e-6 to 9.92e-6 an hour for BPA and from 4.32e-6 to 4.36e-6 for NYISO.

**Second calculation with separate code** (not part of this repository; it uses the same cascade model and the same stored runs). It found the same numbers of runs in all 96 cells, made 20 million of the runs again from their seeds and met the same two failures, and found every line of the results in the log. The bound b comes from `double_outage_limits_utility_rates.py` (previous section). The second calculation of that script compared 731 numbers of its log without a difference and passed 27 checks, but it ended as incomplete, since a stored file that it looked for was missing. The counts for cascades that start with an outage therefore rest on that script and on a second calculation that did not reach the verdict CONFIRMED.

**Limits, and what the results do not show.**
- Those of `utility_outage_rates.py`. The rates of two networks are applied to a test system, so nothing here is a statement about the systems of these utilities.
- S was designed for the outage probabilities of the model and not for the rates of the utilities, and the N-1 dispatch was not chosen with regard to forecast errors.
- An hour that is not verified is not shown to lie above the limit. The counts depend on the numbers of runs, which are at most 3,000,000 at an hour.
- The statements on all cascades hold jointly with a confidence of at least 95%, against 97.5% for those on cascades that start with an outage.

**Computation.** The runs took 18.1 core-hours (10.3 for S and 7.8 for the N-1 dispatch), 3,652 s with 18 processes on a shared machine. The log is `logs/ac_model_studies/preventive_actions/no_outage_runs_double_limits.log`. The script prints its results and writes no table.

### Propagation of outages in the AC model and in the outage records of a utility (`ac_model_studies/model_tests/propagation_of_outages.py`), not like the records by the rules set in advance

**Question.** In the AC model, an outage can overload other branches. They trip and overload further ones, generation by generation. How many outages follow each outage in the next generation, compared with the automatic line outages that a utility recorded? Is there a factor on all trip thresholds at which the first generation has the recorded value?

**Records.** I. Dobson, B. A. Carreras, D. E. Newman, and J. M. Reynolds-Barredo, "Obtaining statistics of cascading line outages spreading in an electric transmission network from standard utility data," IEEE Transactions on Power Systems, vol. 31, no. 6, 2016, divide 10,942 automatic outages of the 614 lines of Bonneville (BPA) over 14 years into 6,687 cascades and their generations. They use only the times of the outages for this, neither the places nor the causes. Two further papers on the same records give the shares of the cascades that go on without repeated outages of a line and the shares with more than a given number of outages. The docstring of the script names all papers and the values taken from them.

**Order of the steps.** The script was written and tested on the design days 1 and 2. Their results for the N-1 dispatch (0.032, 0.88, and 0.082 for generation 1, generation 2, and the average) were known when the rules for the outcome were set, so the outcome below was expected and the rules are no test of a prediction. A review then added the two variants, the condition that a word holds in both of them, and further limits. The script was stored after that, on December 14, 2026, and before its run on days 3 and 4. Earlier studies had used these days, but none of them had counted the branches lost by generation.

**Setup.**
- *Cascades.* One, two, or three connected branches go out in 93%, 5%, and 2% of the cases, as for BPA in the section on `utility_outage_rates.py`. All values hold for cascades that start with an outage, so the rates do not matter. A generation holds the branches that are lost at one comparison with the trip thresholds. No branch returns to service.
- *Inputs.* At each of the 48 hours, 6,675 inputs with their own forecast errors are run for the least-cost dispatch, the N-1 dispatch, and the verified actions (at noon of day 3 the last attempt), 961,200 in all. Each cascade is followed with both collapse rules and with factors from 1.0 to 0.6 on all trip thresholds, with fewer inputs at the lower factors.
- *Rules.* Six quantities are compared. A value is lower than the records if its 95% interval lies below half of the recorded value, higher if the interval lies above twice this value, and comparable if it lies between these two limits. Otherwise the comparison is not decided. A dispatch at one factor counts as like the records only if all six values are comparable. The main comparison uses the N-1 dispatch and the thresholds of the model. It is repeated for lines alone, since the records hold no transformers, and for outage frequencies in proportion to the lengths of the branches, estimated from their reactances, instead of equal ones.

**Result.** With the N-1 dispatch and the thresholds of the model, outages do not propagate as in the records by these rules. The first generation, the share of cascades with further outages, and the average propagation are lower, also in both variants. The second generation is higher, but not in every variant.

| Quantity | Records | Main comparison | Lines alone | Frequencies by length |
|---|---|---|---|---|
| Outages in generation 1 for each outage at the start | 0.170 | 0.0324 [0.0319, 0.0330], lower | 0.0277 [0.0271, 0.0282], lower | 0.0405 [0.0395, 0.0416], lower |
| Share of the cascades with further outages | 0.13 | 0.0289 [0.0284, 0.0294], lower | 0.0253 [0.0248, 0.0258], lower | 0.0350 [0.0341, 0.0359], lower |
| Outages in generation 2 for each outage in generation 1 | 0.369 | 0.890 [0.872, 0.910], higher | 0.689 [0.669, 0.709], comparable | 1.288 [1.261, 1.316], higher |
| Share of the cascades with a generation 1 that go on | 0.31 | 0.529 [0.520, 0.538], comparable | 0.433 [0.424, 0.443], comparable | 0.752 [0.744, 0.761], higher |
| Average propagation (outages after the start over all outages) | 0.277 | 0.0805 [0.0789, 0.0821], lower | 0.0595 [0.0581, 0.0609], lower | 0.127 [0.123, 0.131], lower |
| Share of the cascades with more than ten outages | 0.007 | 0.0016 [0.0015, 0.0017], lower | 0.0009 [0.0008, 0.0010], lower | 0.0041 [0.0037, 0.0046], comparable |

The values are those of the uniform rule. The milder rule leads to the same words, and its values differ by at most 3.1%. Over both rules, the main comparison, and its variants, generation 1 has 0.03 to 0.04, generation 2 0.7 to 1.3, and the average 0.06 to 0.13, against 0.17, 0.37, and 0.28 in the records. These ranges are no confidence intervals.

- *First generation.* With the N-1 dispatch, hardly any single outage trips a further branch at the forecast (0.5 of 186 on average over the hours), and 93% of the cascades start with a single outage. The low value follows mainly from this dispatch. It is no finding about the way in which outages spread.
- *Later generations.* The cascades of the model do not go on more strongly in general. This is so in generation 2 only. In generations 3 to 5, 0.550, 0.451, and 0.202 outages follow each outage of the generation before, against 0.547, 0.625, and 0.671 in the records. For each outage at the start, all generations from 1 to 5 have fewer outages than in the records (0.0324, 0.0289, 0.0159, 0.0072, and 0.0014 against 0.1703, 0.0628, 0.0344, 0.0215, and 0.0144).
- *Other dispatches.* Generation 1, generation 2, and the average are 0.056, 0.708, and 0.155 for the least-cost dispatch (four of the six quantities comparable) and 0.0074, 0.551, and 0.016 for the verified actions (two of six). A model with overloads alone should have no more outages in any generation than records of all causes. The least-cost dispatch has more of them in generations 3 and 4 (0.0418 and 0.0269 for each outage at the start).
- *Lower trip thresholds.* The only case like the records is that of the verified actions with all thresholds 20% lower, which means that six numbers agree within a factor of two, and no more. The N-1 dispatch has five comparable quantities at a factor of 0.9 and four at 0.8. Its first generation reaches the recorded value at a factor of 0.842 [0.841, 0.843]. This is no calibration. The factor is about 0.81 with lines alone and 0.87 with frequencies by length (interpolated between the factors that were run, added after the results were read). At 0.842, the dispatch no longer meets its N-1 criterion, since 22.1 of 186 single outages trip a further branch at the forecast. For the other two dispatches, the matching factors (0.860 and 0.766) are not usable, since more than 5% of the inputs then have a branch above its threshold before the outage. No threshold of any study was changed.
- *Other choices* (N-1 dispatch; generation 1, generation 2, and average). Shares of one, two, and three branches as for NYISO give 0.032, 0.894, and 0.079. Shares from outages grouped by time alone give 0.037, 0.892, and 0.092. If the trips of generation 1 count as initial outages, the values are 0.028, 0.550, and 0.051. The average is 0.091 from 3 to 8 PM and 0.078 at the other hours, against 0.36 and 0.25 in the records.

**Tests.** In 2,880 cascades, the numbers of generations, lost branches, and collapses equal those of the cascade function of the model. The shares of losses above 500 MWh differ from those of the stored runs of `utility_outage_rates.py` by at most 0.9 standard errors in six cases. A difference of more than four in one of them would have ruled out every result.

**Second calculation with separate code** (not part of this repository; it uses the same cascade model). With 480,000 new inputs for each dispatch, the N-1 dispatch gives 0.0331 ± 0.0003, 0.892 ± 0.009, and 0.0807 ± 0.0008 for generation 1, generation 2, and the average (standard errors). With lines alone, the values are 0.0280, 0.675, and 0.0592, and with frequencies by length 0.0403, 1.283, and 0.1225. The last one lies 1.6 standard errors below the value of the table, so the range of the average ends at 0.12 there instead of 0.13. In 144 comparisons, which are not independent of each other, the mean square of the differences in standard errors is 1.11, where 1 is expected, and the largest difference is 2.1.

**Limits, and what the results do not show.**
- The records hold outages of all causes. In the model, branches trip by overload or open by the milder rule, and nothing else. The records are therefore no target that the model should reach, and the comparison does not show what causes the differences.
- Recorded lines can go out again within a cascade, and the branches of the model cannot. Without repeated outages, generation 1 of the records is at least 0.11, a bound that the docstring derives. It is still more than twice the values of the N-1 dispatch.
- In the records, a gap of more than one minute starts a new generation. The model has no clock, and its generations stand for no time.
- The records are means over 14 years of a network with 614 lines. The model has two weekdays and a test system with 186 branches, and its trip thresholds and outage probabilities are assumptions.
- Few branches decide the later generations. Five of the 186 single outages lead to 81% of the outages in generation 2 that follow single outages (N-1 dispatch). The recorded values rest on few events there as well (114 outages in generation 5, about 47 cascades with more than ten outages). They are treated as exact. The intervals cover only the forecast errors and the random choice of the sets of three branches.
- A value that agrees with the records does not confirm the model. Nothing here is a statement about the frequency or size of real blackouts, about the effect of an N-1 dispatch or of the actions on real outages, or about a factor by which the risks in other sections are too low or too high.

**Computation.** The 961,200 inputs, with 2.2 million cascades under the uniform rule, took 1.3 core-hours, 241 s with 28 processes. The log is `logs/ac_model_studies/model_tests/propagation_of_outages.log`. Four tables in `tables/ac_model_studies/` hold all estimates (`propagation_of_outages.dat`), the values by hour (`propagation_by_hour.dat`), generation 1 at 61 factors (`first_generation_by_factor.dat`), and the distributions of the numbers of outages and generations (`distribution_of_outages.dat`).

### Further outages next to a lost branch, as often as in the records of a utility (`ac_model_studies/preventive_actions/further_outages_as_in_records.py`)

**Question.** In the AC model, branches go out only by overload or by the milder rule. Under the N-1 dispatch, each outage is followed by 0.032 outages in generation 1, against 0.170 in the records of BPA (previous section). Utilities also record further outages that have other causes, for example errors of the protection, weather, or the same fault. The script adds such outages with one probability p, chosen on the design days 1 and 2 so that generation 1 equals the record. (A) Do the later generations, which were not used for this choice, then agree with the records on days 3 and 4? (B) At the outage rates of the same utility, at how many hours does the risk of losses above 500 MWh exceed one event in ten years under the N-1 dispatch, and do the preventive actions, which were chosen without such outages, still meet this limit? (C) Where an action does not meet it, does a tighter dispatch that is verified again meet it, and at what cost?

**Order of the steps.**
- p and the settings of the further attempts were chosen on days 1 and 2, and the docstring gives the results of these design runs. By rule A below, the later generations would agree with the records there. If the failure probabilities of these runs were true, about 38 of 48 hours would be verified for a stand-in for the actions and about 45 after three attempts, so outcomes B and C were open.
- A second reader wrote a loop of its own from the description of the mechanism. It gave the same generations as the script in 3,600 cascades, and its values of p differ from those of the script by 0.8 to 2.0 standard errors, less than 1%. The constants were kept.
- The log of a first design run (p = 0.022) was lost with a restart of the computer. Only two of the six counts that the docstring gives from it could be read again. No setting and no rule rests on them.
- The rules for the outcomes were set on December 14, 2026, before any cascade with further outages on days 3 and 4. These days had been used in many studies, always without further outages, and the docstring lists what was known about them. The script was stored before its run on these days, which began at 15:16:58 CST the same day, and the hashes of the script and of the files that it reads were checked at the start.

**Setup.**
- *Further outages.* Every input has, besides its forecast errors and its outage at the start, one uniform number x for each of the 186 branches. After each generation, every branch in service whose from-bus is energized and that shares a bus with a branch lost in the generation just before goes out if x < p. Since x stays the same, only the first exposure of a branch counts. A branch above its threshold trips by overload and does not count as a further outage. Everything else is the AC cascade model as it is. Nothing in this study shows which cause the further outages have.
- *p.* 0.0230 with all branches counted alike, 0.0247 for lines alone, and 0.0207 for frequencies by length (the three ways of counting of `propagation_of_outages.py`). Each value makes generation 1 under the N-1 dispatch equal to the record, 1347/7911 = 0.1703, on days 1 and 2 (320,400 inputs, uniform rule).
- *Propagation (A).* The quantities, intervals, and numbers of inputs of `propagation_of_outages.py`, for the least-cost dispatch, the N-1 dispatch, the verified actions of `n1_dispatch_with_risk_limit.py` (at noon of day 3 the last attempt), and S of `n1_dispatch_double_outages.py`, with both collapse rules, all three ways of counting, and p = 0 for comparison. These are 1,281,600 inputs in all.
- *Risk (B).* As in `utility_outage_rates.py`, at each hour and for the three dispatches with constraints, with the same random numbers: 200,000 inputs with one branch out, 40,000 with two that share a bus, 40,000 with three connected ones, and 100,000 with any two, with p = 0.0230. The loss is the larger one of the two collapse rules (stricter rule). An hour is verified if the sum of rate times exact upper limit of the failure probabilities lies below 1/87,600 an hour (one event in ten years), with each limit at the level 0.025/144. For one dispatch, all verified hours hold jointly with a confidence of at least 97.5%, at the rates of BPA and of NYISO together.
- *Further attempts (C).* At every hour at which the verified action is not verified at the rates of BPA with the level 0.0125/144, up to two further attempts follow, with the dispatch of `n1_dispatch_with_risk_limit.py` for a reserve r and limits after branch outages at m times the trip thresholds, (r, m) = (0.10, 0.60) and then (0.15, 0.50). Each has new runs and the level 0.00625/144, so the levels of all attempts add up to 0.025. A setting without a dispatch counts as not verified.
- *Rules set in advance.* (A) Generation k (k = 2, 3, 4) of the N-1 dispatch with all branches agrees if its estimate lies within 25% of the record under both collapse rules. The later generations agree if all three do. This holds without a condition only if both other ways of counting give the same word for generation 2. (B) At the rates of BPA, with the stricter rule, the actions hold if they are verified at 44 or more of the 48 hours, hold in part at 24 to 43, and do not hold below 24. The same words are used for S. (C) The method holds for the variant if an action is verified at 44 or more of the 48 hours after at most three attempts, jointly with a confidence of at least 97.5%.

**Result.**
- *Propagation (A).* By the rule, the later generations agree with the records only with all branches counted alike, since with frequencies by length generation 2 lies above the range. The table gives the values of the N-1 dispatch under the uniform and the milder rule.

| Way of counting, p | Generation 2 | Generation 3 | Generation 4 | Word for generation 2 |
|---|---|---|---|---|
| Records (range of the rule) | 0.369 (0.277 to 0.461) | 0.547 (0.410 to 0.684) | 0.625 (0.469 to 0.781) | |
| All branches, 0.0230 | 0.331, 0.331 | 0.594, 0.583 | 0.553, 0.564 | agrees |
| Lines alone, 0.0247 | 0.279, 0.279 | 0.552, 0.543 | 0.616, 0.626 | agrees |
| Frequencies by length, 0.0207 | 0.472, 0.473 | 0.590, 0.583 | 0.748, 0.751 | does not agree |

- Generations 3 and 4 lie within the range in all three ways of counting. With all branches, the uniform rule, and p = 0, generations 1 to 4 have 0.033, 0.900, 0.544, and 0.418. With p = 0.0230, generation 1 has 0.171. The average propagation is 0.227 against 0.277 in the records, 16.3% of the cascades have a generation 1 (records 13%), and 22.1% of these have a generation 2 (records 31%). These values decide nothing.
- Further outages make up 80.5% of generation 1 and 19.0% of generation 2. Generation 2 is an average over two kinds of cascades, with 0.173 outages for each outage of a generation 1 that holds further outages only (82% of the cascades with a generation 1) and 0.976 after one without further outages (15%). The agreement in generation 2 is therefore one of an average.
- Every further outage of the variant shares a bus with a lost branch. In the records, a generation lies next to the former one in 17% of the pairs of successive generations (21% without repeated outages of a line) and farther away in 60% (79%). The variant can agree with the records in the number of outages and not in their place.
- *Risk (B).* The table gives numbers of hours out of 48 for cascades that start with an outage, with the stricter rule and the limit of one event in ten years. The last column holds the stored runs of `utility_outage_rates.py` without further outages.

| Dispatch | BPA, above by the estimate | BPA, verified | BPA, mean risk an hour | NYISO, above by the estimate | NYISO, verified | BPA without further outages: above, verified |
|---|---|---|---|---|---|---|
| N-1 dispatch | 34 | 9 | 2.21e-5 | 19 | 20 | 14, 26 |
| Verified actions | 2 | 40 | 5.01e-6 | 0 | 48 | 0, 48 |
| S | 1 | 43 | 4.92e-6 | 1 | 47 | |

- The largest risk of the verified actions is 1.23e-5 an hour (6 h of day 4), and their mean risk rises from 1.54e-6 without further outages to 5.01e-6. S lies above the limit at 18 h of day 4 (3.00e-5). For NYISO, the N-1 dispatch lies above the limit at 2 hours without further outages and at 19 with them.
- By rule B, the verified actions hold in part (40 of 48 hours verified) and S holds in part (43). For the N-1 dispatch, the rules give no word.
- Of the failures with one branch, two that share a bus, three connected ones, and any two out at the start, 82%, 61%, 57%, and 75% come after at least one further outage under the N-1 dispatch, 99%, 68%, 61%, and 90% under the verified actions, and 94%, 77%, 61%, and 89% under S.
- With the milder rule alone, all three dispatches are verified at all 48 hours for both utilities.
- At the outage probabilities of the earlier studies and the limit of 1e-4, the N-1 dispatch lies above the limit by the estimate at all 48 hours, the verified actions at 32, and S at 20, and they are verified at 0, 1, and 2 hours. Without further outages, the N-1 dispatch lay above this limit at 37 hours, the verified actions at none, and S at one.
- *Further attempts (C).* The first attempt, the verified action itself, is not verified at 9 of the 48 hours at its level (1 and 13 h of day 3, and 1, 3, 4, 6, 16, 19, and 22 h of day 4). The second attempt leaves 4 of them (1 h of day 3, and 1, 3, and 4 h of day 4), and the third none. An action is therefore verified at 48 of 48 hours after at most three attempts (39 by the first, 5 by the second, and 4 by the third), jointly with a confidence of at least 97.5%, and the method holds for the variant by rule C. The first attempt is the verified action itself, and the second and third are the tighter settings above.
- The energy cost of these actions is 1.244% above that of the N-1 dispatch (1.171% on day 3 and 1.315% on day 4), against 0.889% for the first attempts alone. They add 372 unit-hours and 71 start-ups. With the assumed 250 dollars for each added unit-hour and 1,000 dollars for each added start-up, the added cost is 4.219%, against 2.780% for the first attempts alone.

**Second calculation with separate code** (not part of this repository; it uses the same cascade model). It ran after the script had ended. All 284 lines that it printed stand in the log with the same 5,063 numbers. It solved the 13 dispatches of the further attempts again and checked them (power balance within 0.4 MW, all outputs within the limits of the units). It followed again from their seeds 1,691 blocks of 1,000 runs of the stage risk, the 39 blocks of the attempts, and 16 parts of the stage propagation, without a difference in any failure, set of branches, further outage, generation, or collapse. With random numbers of its own, 475,200 cascades gave generations 1 to 4 within 2.8 standard errors of those of the script, and 1,008,000 runs gave mean risks at the rates of BPA of 2.18e-5, 5.27e-6, and 5.47e-6 for the N-1 dispatch, the verified actions, and S, against 2.21e-5, 5.01e-6, and 4.92e-6. The largest differences of the generations are those of frequencies by length in generations 3 and 4 (+2.1 and -2.8 standard errors, with 0.663 against 0.748 in generation 4).

**Limits, and what the results do not show.**
- The variant agrees by construction with one number of one utility. The three further numbers, which were not used, agree with all branches counted alike and with lines alone, while with frequencies by length generation 2 does not. It is no calibrated model of a real grid, and its risks are no real risks.
- Every further outage lies next to a lost branch, against 17% of the pairs of successive generations in the records. In the stored runs without further outages, two branches at the same bus led to losses above 500 MWh 2.3 times (N-1 dispatch) and 4.4 times (verified actions) as often as any two branches. The risk of the variant is therefore probably higher than with the same number of further outages spread over the network.
- The model has no clock. Errors of the protection mostly act within the same minute, and the records then count them as outages at the start, which the rates for two and three branches already hold. The variant may count a part of them twice.
- p is one number for all branches, hours, states, and dispatches. Under a stand-in for the actions on the design days, generation 1 was about 0.15 (95% interval 0.13 to 0.17) and not 0.17, and the records do not say how the propagation changes with the dispatch. A further outage lasts for the rest of the hour.
- Nearly all losses above 500 MWh come from the uniform collapse rule.
- The actions had been chosen without further outages and for the probabilities of the earlier studies, so outcome B asks whether they still suffice and is no test of the method. Statements on several dispatches, on the probabilities of the earlier studies in addition, or on outcomes B and C together have a confidence lower than 97.5%.
- An hour can have a risk below the limit and still not be verified. The intervals and confidence levels cover the random inputs and not p, the rates, the thresholds, the choice of the days, or the model. Cascades without an outage at the start are not included here. The next section adds them.

**Computation.** The run took 4,276 s with 16 processes on a shared machine: 0.90 core-hours for the propagation (1,281,600 inputs, 1.55 million cascades), 17.1 for the risk (54.7 million runs), and 0.7 for the further attempts (3.64 million runs). The log is `logs/ac_model_studies/preventive_actions/further_outages_as_in_records.log`. The script prints its tables into the log and writes none into `tables/`. The run used an earlier version of `propagation_of_outages.py` with the same functions and numbers, and the log prints its hash. The present script calls the present version (see the table at the end of this file).

### Cascades without an initiating outage, with further outages next to a lost branch (`ac_model_studies/preventive_actions/no_outage_runs_further_outages.py`)

**Question.** The previous section counts cascades that start with an outage. Forecast errors alone can also load a branch above its trip threshold, and further outages can then follow. At how many hours do the N-1 dispatch, S, the verified actions, and the actions after up to three attempts stay verified below one event in ten years at the rates of BPA and of NYISO if these cascades are included?

**Order of the steps.**
- A first version was stored on December 14, 2026, at 15:12:48 CST, before any cascade of `further_outages_as_in_records.py` on days 3 and 4. That script started at 15:16:58.
- At 15:27:40, while looking at the progress of the runs, the author saw one line of the log of that script, outcome A on the propagation (the later generations agree with the records, only with all branches counted alike). No risk, no hour, and no number of runs was seen. Nothing in this script depends on that outcome.
- A review of the code then changed the script, and this version was stored before the review was complete. It now also makes runs at hours at which only the rates of NYISO leave b below the limit, stores the counts by part, checks that the stage of the further attempts is complete, and names the hours that have no failure and too few runs. This version was stored at 17:32:54 CST, after `further_outages_as_in_records.py` and its second calculation had ended and before their results were read, except for the one line above. The run started at 22:27:52 CST the same day.

**Design.**
- The cascade function of `further_outages_as_in_records.py` with no branch out at the start, p = 0.0230 (all branches), both collapse rules, and the loss under the stricter rule. The dispatches are the N-1 dispatch, S, the verified actions, and the actions after up to three attempts (the action of the last attempt at the 9 hours with a second or third attempt). The verified actions and the first attempt share their runs.
- For each dispatch and hour, b is the exact bound of the risk of cascades that start with an outage at the rates of BPA, as in the previous section (level 0.025/144 for each failure probability, and for the actions after up to three attempts the parts of this level of the attempts). If b lies below the limit, the number of runs without an outage is 1.35 times the number with which no failure would verify the sum of both parts, rounded up to 100,000 and at most 3,000,000. If b lies above it, b at the rates of NYISO takes its place, and if that lies above the limit too, no run is made.
- An hour is verified for all cascades if b plus the exact upper limit of the failure probability without an outage, at the level 0.025/48, lies below the limit. For one dispatch, all verified hours then hold jointly with a confidence of at least 95%, at the rates of BPA and of NYISO together. With 3,000,000 runs and no failure, this upper limit is still 2.5e-6, so an hour with b above 8.9e-6 stays unverified even without a failure.
- Known before, with p = 0 and other random numbers: the verified actions had no failure without an outage in 63.1 million runs at 47 hours and 45 in 5,000,000 runs at noon of day 3, S none in 64.3 million runs, and the N-1 dispatch two in 48 million runs, both at 11 h of day 3.

**Result.** The table gives numbers of hours out of 48 that are verified below one event in ten years.

| Dispatch | Runs without an outage (hours with runs) | Failures | BPA, cascades that start with an outage | BPA, all cascades | NYISO, cascades that start with an outage | NYISO, all cascades |
|---|---|---|---|---|---|---|
| N-1 dispatch | 53.6 million (20) | 0 | 9 | 3 | 20 | 17 |
| S | 110.6 million (47) | 0 | 43 | 36 | 47 | 47 |
| Verified actions | 116.3 million (48) | 31 | 40 | 33 | 48 | 47 |
| Actions after up to three attempts | 12.7 million (9), and those of the verified actions | 0 | 48 | 39 | 48 | 47 |

- All 31 failures came at 12 h of day 3 under the verified actions, 31 of 3,000,000 runs, all under the uniform rule. This hour is not verified for all cascades at the rates of either utility. At noon of day 3, the verified action is the last attempt of `n1_dispatch_with_risk_limit.py`, where none was verified.
- For the actions after up to three attempts at the rates of BPA, 9 of the 48 hours that are verified for cascades that start with an outage are not verified for all cascades. At 8 of them (6, 11, and 14 h of day 3, and 0, 7, 13, 18, and 19 h of day 4), no run without an outage failed, and the runs were too few for the margin that b left. More runs might verify them. The ninth is 12 h of day 3, with its 31 failures.
- At the rates of BPA, all hours that drop out for the N-1 dispatch (6) and for S (7), and all but 12 h of day 3 for the verified actions (7 in all), are hours without a failure and with too few runs. For NYISO, only 12 h of day 3 drops out for both kinds of actions, nothing for S, and 3 hours without a failure for the N-1 dispatch.
- A branch tripped or a collapse rule acted in only 12 of the runs of the N-1 dispatch, 716 of S, 4,060 of the verified actions, and 4 of the further attempts.

**Second calculation with separate code** (not part of this repository; it uses the same cascade model). From the stored runs, it found the 161 numbers of 16 lines of the log without a difference, with the attempts that count (39 times the first, 5 times the second, and 4 times the third). It followed 50 parts of 100,000 runs at 11 cases again from their seeds and met 20 failures, and no part differed. It made no runs with random numbers of its own.

**Limits, and what the results do not show.**
- Those of the previous section. p was chosen for one utility.
- An hour that is not verified is not shown to lie above the limit. At most hours that drop out, no run failed, and the counts for all cascades depend on the numbers of runs, which are at most 3,000,000 at an hour.
- At an hour above the limit by the estimate for cascades that start with an outage, the risk of all cascades lies above it as well, since the added part is not negative.
- The statements on all cascades hold jointly with a confidence of at least 95%, against 97.5% for those on cascades that start with an outage.

**Computation.** The 293.2 million runs took 47.1 core-hours, 7,085 s with 24 processes on a shared machine. The log is `logs/ac_model_studies/preventive_actions/no_outage_runs_further_outages.log`. The script prints its results and writes no table.

### The missed share at other hours, and the risk and cost of the verified actions, from stored runs (`ac_model_studies/preventive_actions/missed_share_and_action_cost.py`)

**Questions.** With one level of the score, the multifidelity estimator sees no failure below the level, so its results rest on a declared upper limit on the share of the failures there (the missed share), 10% in the sections above. (1) Does one declared share hold at other hours and for other dispatches? (2) The direct runs that show the share also count. After how many hourly risks does the estimator need fewer runs in total? (3) By how much do the verified actions with AC N-1 constraints lower the risk over two days? (4) What does it cost to use them only at the hours at which the N-1 dispatch exceeds one event in ten years at the outage rates of the two utilities?

**What was known.** The script evaluates stored runs of other scripts and makes no new run of a cascade model. It was written after all results for days 1 to 6 had been read, so it describes these runs and tests nothing that was set in advance. The missed shares by day, the hourly risks, and the costs of full days were known. The limits by hour for days 3 to 6, the totals, the factors with their intervals, and the use of the actions at some hours only are new. Part 5 of the script was added after a second calculation.

**Setup.**
- *Missed share.* The failures of the direct runs below the level over all of their failures. The level is the score that 2% of the inputs exceed, a choice made on day 3. A failure is a run above the threshold of the hour (500 to 4,000 MWh, with the actions 500 MWh, stricter rule). The score was trained on days 1 and 2, with 163,822 AC runs for days 3 and 4 and with 20,935 for days 5 and 6. Four of the 96 hours are left out by the rule of the earlier scripts, since the risk at their threshold is below 5e-5.
- *Two sets of actions.* Parts 1 and 2 use the 24 actions of `verified_actions.py` for day 3, which have no AC N-1 constraints (48,000,000 direct runs). Parts 3 and 4 use the actions of `n1_dispatch_with_risk_limit.py`, which were verified at 47 of the 48 hours of days 3 and 4. They meet the AC N-1 criterion in full at 25 of these hours and except for the outage of branch 79-80 at the other 22. At noon of day 3, no action was verified, so the N-1 dispatch stays in operation there in part 4.
- *Risk with the actions.* The mean risks and the largest risk of day 4 come from runs that had no part in the decision of the sequential test, on day 3 the 6,322,000 runs after the decisions and on day 4 the first 1,000,000 runs an hour of `cvar_limit_day4.py`.

**Result 1, the missed share.** The declared 10% holds for all failures together with a wide margin. The shares of single hours differ, and 10% is not shown at each of them.

| Direct runs | Hours | Failures below the level | Missed share [95% interval] | Largest share at one hour | No hour has a share above (95% confidence) | Hours at which 10% is shown jointly (Holm's method) |
|---|---|---|---|---|---|---|
| Day 3, without action | 23 | 22 of 2,938 | 0.75% [0.47, 1.13] | 5 of 96 at 12 h | 10.7% | 20 |
| Day 4, without action | 24 | 22 of 2,728 | 0.81% [0.51, 1.22] | 5 of 79 at 18 h | 12.9% | 20 |
| Day 5, without action | 23 | 15 of 2,632 | 0.57% [0.32, 0.94] | 3 of 70 at 8 h | 10.8% | 22 |
| Day 6, without action | 22 | 11 of 2,482 | 0.44% [0.22, 0.79] | 7 of 115 at 19 h | 11.2% | 21 |
| Days 3 to 6, without action | 92 | 70 of 10,780 | 0.65% [0.51, 0.82] | 5 of 79 at 18 h of day 4 | 12.9% | 78 |
| Day 3, with the 24 actions | 24 | 0 of 2,333 | 0% [0, 0.16] | 0 of 52 at 8 h | 5.6% | 24 |

- Equal shares at the 92 hours are rejected (p < 1e-5). At 18 h of day 4, the share is 6.3% [2.1, 14.2], an interval for this hour alone. The estimate lies below 10% at all 92 hours, but 10% is shown jointly at only 78 of them. The share of all failures thus limits the missed part of the mean risk over the hours and not that of each hour.
- Days 4 to 6, which had no part in the choice of the level, give 48 of 7,842 failures, 0.61% [0.45, 0.81]. With the 92 hours drawn again as whole units, the interval for days 3 to 6 is 0.41% to 0.94%.
- Separate samples of direct runs give 0.54% (day 4), 0.99% (day 5), and 0.69% (day 6). With the score of days 3 and 4 used on days 5 and 6 as well, the share of the four days is 0.72% [0.57, 0.90], and 10% is shown jointly at 73 of the 92 hours.
- These dispatches are the least-cost dispatch without action and the actions without AC N-1 constraints. Nothing here shows the share for other dispatches, such as the N-1 dispatch.

**Result 2, the number of runs.** If 48,000,000 direct runs are spent once on the missed share, and the share found with them is taken as valid for other hours and days, the estimator with one level needs fewer AC runs in total, training runs included, than direct Monte Carlo to a 10% CoV from the 50th hourly risk on (from the 48th with the small training set). This number is the same if both sides leave out the inputs without an outage. In processor time it is about 61 and 67 (days 3 and 4). With 24 verified actions a day, the estimator needs fewer runs than direct verification from the fourth day on, and less processor time from the fifth.

| Failures of direct runs that show a missed share of at most 10% with 95% confidence (probability of success at least 90%) | Share 0.65% at every hour | Share 2% at every hour | Shares that differ as at the 92 hours |
|---|---|---|---|
| One statement on all failures together | 46 | 76 | not calculated |
| One statement that this holds at each of 24 hours | 76 an hour | 142 an hour | 693 an hour |
| Direct runs for the 24 hours over those of direct Monte Carlo to a 10% CoV (24.0 million), both at a risk of 1e-4 | 0.76 | 1.42 | 6.93 |

The estimator therefore saves many runs only if a share shown at some hours is used at others. The 92 hours support this for the share of all failures and not for each hour. With 46 failures for each of the 24 actions, the direct runs that show the share (24.2 million) exceed those of direct verification (14.7 million).

**Result 3, the risk with the actions.**

| Pr(ENS > 500 MWh), stricter rule | N-1 dispatch | Verified actions with AC N-1 constraints | Factor |
|---|---|---|---|
| Mean, day 3 without noon | 2.85e-4 | 2.65e-5 [1.94e-5, 3.86e-5] | 10.8 [7.4, 14.7] |
| Mean, day 3, N-1 dispatch kept at noon | 2.88e-4 | 3.98e-5 | 7.2 [5.6, 8.8] |
| Mean, day 4 | 3.95e-4 | 2.77e-5 [2.57e-5, 2.99e-5] | 14.2 [13.1, 15.5] |
| Mean, 47 hours with a verified action | 3.41e-4 | 2.71e-5 [2.34e-5, 3.30e-5] | 12.6 [10.3, 14.6] |
| Mean, 48 hours, N-1 dispatch kept at noon of day 3 | 3.41e-4 | 3.38e-5 | 10.1 [8.6, 11.4] |
| Largest, day 3 without noon (all runs of its earlier table) | 7.53e-4 at 19 h | 4.62e-5 at 13 h | 16.3 [8.5, 40.0] |
| Largest, day 3, N-1 dispatch kept at noon | 7.53e-4 at 19 h | 3.45e-4 at 12 h | 2.2 [1.8, 2.7] |
| Largest, day 4 | 2.08e-3 at 19 h | 5.70e-5 at 16 h | 36.5 [24.2, 63.4] |

- Over all 24 hours of day 3, the largest hourly risk falls only 2.2-fold, since noon has no verified action.
- The actions of a day are verified below 1e-4 jointly with a confidence of 97.5%. The largest risk therefore falls at least 6.2-fold over the other 23 hours of day 3 and at least 18.6-fold on day 4, each with a confidence of at least 95%.
- Estimates from the runs up to the decision of the test are too low on average, since hours with few early failures stop early. In simulations of this test, their mean lies 21% to 13% below the true risk between 1e-5 and 5e-5. For all runs of the earlier tables, it lies at most 1.5% below it up to 4e-5 and 5.8% at 5e-5.
- The two samples of day 4 differ. The runs of its earlier table contain 421 failures, against 377 expected from both samples together (p = 0.005). For the mean risk, they alone give a factor of 11.9 [10.8, 13.2], and both samples together 13.3 [12.5, 14.3].

**Result 4, the actions only where they are needed.** By the estimates of the section on `utility_outage_rates.py`, for cascades that start with a line or transformer outage, the N-1 dispatch exceeds one event in ten years (1.14e-5 an hour) at 14 hours with the rates of BPA and at 2 hours with those of NYISO.

| Both days, against the N-1 dispatch at all hours | 14 hours, BPA | 2 hours, NYISO | 47 hours, BPA | 47 hours, NYISO |
|---|---|---|---|---|
| Added energy cost | 26,153 $, 0.47% | 4,501 $, 0.08% | 46,999 $, 0.85% | 46,999 $, 0.85% |
| Added cost with 250 $ for each added unit-hour and 1,000 $ for each added start-up | 1.51% | 0.16% | 2.78% | 2.78% |
| Added energy cost with the quadratic costs of the case file | -0.57% | 0.00% | -2.17% | -2.17% |
| Mean hourly risk before and with the actions | 9.88e-6, 4.02e-6 | 4.32e-6, 3.34e-6 | 9.88e-6, 1.65e-6 | 4.32e-6, 6.18e-7 |
| Factor between the two | 2.46 [2.40, 2.51] | 1.29 [1.27, 1.31] | 5.98 [5.76, 6.20] | 6.99 [6.67, 7.30] |
| Hours above the limit by the estimate, before and with the actions | 14, 0 | 2, 0 | 14, 0 | 2, 0 |
| Hours with an upper bound below the limit, before and with the actions | 26, 40 | 42, 44 | 26, 47 | 42, 48 |
| Expected ENS avoided, MWh | 0.482 [0.458, 0.506] | 0.071 [0.065, 0.077] | 0.783 [0.753, 0.813] | 0.407 [0.391, 0.424] |
| Added energy cost for each MWh avoided, $ | 54,260 [51,651, 57,146] | 63,526 [58,312, 69,763] | 60,021 [57,783, 62,440] | 115,393 [110,895, 120,271] |
| The same with the assumed unit-hour and start-up costs, $ | 172,518 [164,223, 181,695] | 127,032 [116,606, 139,505] | 195,711 [188,413, 203,597] | 376,260 [361,594, 392,166] |

The percentages refer to the energy cost of the N-1 dispatch over both days, 5,513,470 dollars (5,014,365 dollars with the quadratic costs).

- At the rates of the utilities, each avoided MWh of expected ENS costs about 54,000 to 115,000 dollars of added energy cost, and about 127,000 to 376,000 dollars with the assumed unit-hour and start-up costs. At the far higher outage probabilities of the model, the added energy cost is 1,294 dollars (14 hours) and 1,418 dollars (47 hours).
- The 14 hours take 56% of the added energy cost of all 47 hours and give 71% of the reduction of the mean risk at the rates of BPA.
- The sign of the added cost depends on the costs of the units. With the quadratic costs of the case file, the same dispatches would cost less than the N-1 dispatch at the 14 and at the 47 hours and the same at the 2 hours. No dispatch was optimized for these costs, so this is a sensitivity and not a result.
- The mean risk of the N-1 dispatch over the 48 hours already lies below the limit for both utilities (0.87 and 0.38 events in ten years if all hours were like these). The limit is applied to each hour.

**Second calculation with separate code** (written and run before this script was read; it is not part of the repository). It gave the same counts, shares, intervals, factors, and costs from the same stored runs, and for days 5 and 6 it computed the scores again from the stored features. It led to corrections. The limits of separate hours had been used where one claim on all hours needs no division of the error level, two lower limits had been rounded up, and the restriction to cascades that start with an outage and the dependence of the cost on the linear unit costs had not been stated. Part 5 holds the numbers that it asked for.

**Limits.**
- The 48,000,000 direct runs belong to 24 actions of one day and to the threshold of 500 MWh. That their missed share is valid elsewhere is an assumption. Fourteen of the 45 hours of days 5 and 6 repeat the load, solar output, and dispatch of an hour of days 1 to 4.
- The risks at the rates of the utilities leave out cascades without an initiating outage. Among about 200,000 stored runs of the N-1 dispatch without an outage at 13 h of day 3, one failed (547 MWh). With it, the estimate for this hour at the rates of BPA is 1.45e-5 instead of 9.56e-6, above the limit. This hour is not one of the 14 hours, so it would stay above the limit with the actions at these hours. The later 2.0 million runs of `n1_dispatch_verified_hours.py` without an outage at this hour, also with one failure, give 1.01e-5, below the limit.
- The 14 hours rest on the assumption that transformers go out as often as lines. The other assumptions on the rates in the section on `utility_outage_rates.py` give 2 to 18 hours, and the costs change with the hours.
- The ENS avoided leaves out losses below 100 MWh and patterns of three or more branches, whose losses were not stored, and every loss lasts one hour. With an assumed loss for these patterns, the actions at the 47 hours avoid 0.894 MWh (BPA) and 0.434 MWh (NYISO).
- Each hour is dispatched alone, without ramp limits or minimum run times. With the actions at the 14 hours, 30 of the 102 start-ups belong to units that then run for one hour only, against 7 of 65 with the N-1 dispatch.
- At the rates of the utilities, both dispatches were run with the same random numbers, but the intervals of the factors treat the counts as independent. They are therefore probably a little too wide.
- The intervals describe the sampling error of the runs and not other days or systems. The trip thresholds, the collapse rules, and the outage probabilities are assumptions, and the AC model is preliminary and has not been validated against observed cascades.

The script runs in one process in about 2 min and writes no table. The log with all numbers, also by hour, is `logs/ac_model_studies/preventive_actions/missed_share_and_action_cost.log`.

### The risk of a preset N-1 dispatch at inputs at which an N-1 rule would change it (`ac_model_studies/preventive_actions/risk_outside_secure_operation.py`)

**Question.** An operator who applies an N-1 rule to the actual loads changes the preset dispatch whenever a single outage would overload a branch. Data from such operation contain no run of the preset dispatch at these inputs (loads and solar output), so a model fitted to them cannot show its risk there without an assumption that links these inputs to others. How large is this part of the risk in the AC cascade model?

**What was known.** The script was stored, with two rules for the outcome, before its first run on days 3 and 4 (by the file times and the hash value on the computer of the runs). All earlier results for these days had been read. The script had been developed on day 2, where 90.2% of the inputs and 97.8% of the failures lay outside the policy defined below. The outcome was therefore expected, and the rules are no strict test. The stages `repeat` and `added` were written after the results had been read.

**Setup.**
- *Dispatch.* The N-1 dispatch of `n1_dispatch.py`, held at all random inputs of its hour. It is the first secure dispatch that a repeated least-cost DC optimization with tightened limits finds. It has no margin for forecast errors and is not the least costly secure dispatch.
- *Policy.* An input lies outside the policy if, with this dispatch, the AC power flow without an outage or after one of the 177 single branch outages that do not split the network has no solution or has a branch above its trip threshold. The operator is thus assumed to act without a tolerance. Loadings that no redispatch can change are left out, such as that of branch 77-78 after the outage of branch 79-80, which fails the criterion already at the forecast at 23 of the 48 hours.
- *Shares.* 1,500 new inputs an hour give the share of the inputs outside. The inputs of the 6,551 failures in the stored direct runs (400,000 an hour) were drawn again from their seeds and give the share of the risk that starts outside.
- *Risk with the policy.* At 40 inputs an hour, the dispatch procedure was repeated with the actual input if it lies outside. The run without an outage, all 186 single outages, and 1,250 random pairs of outages were then run with both dispatches. The risk with the policy is divided by the risk of the direct runs.
- *Rules set before the run.* They concern the 12 stressed hours, whose forecast net load is at least 90% of the largest one of the day (16 to 22 h of day 3 and 17 to 21 h of day 4). (A) At least one third of the risk of the unchanged dispatch starts outside the policy. (B) The risk with the policy is lower than that of the unchanged dispatch by at least one third. A statement counts as supported if its 95% interval lies above one third, as contradicted if it lies below, and as undecided otherwise.

**Result.** The policy would change the dispatch at 91% of the inputs, and 97% of the risk Pr(ENS > 500 MWh) of the unchanged dispatch starts at these inputs. The policy does not remove this part. The risk with the policy is still 66% of that of the unchanged dispatch, and 54% at the stressed hours.

| N-1 dispatch, stricter rule | Day 3 | Day 4 | Both days | Stressed hours |
|---|---|---|---|---|
| Inputs outside the policy | 91.4% [91.1, 91.7] | 91.0% [90.7, 91.3] | 91.2% [91.0, 91.4] | 92.2% [91.8, 92.5] |
| Failures that start outside | 96.5% [95.8, 97.2] | 97.1% [96.5, 97.6] | 96.9% [96.4, 97.3] | 97.4% [96.9, 97.9] |
| The same if the risk did not depend on the input within an hour | 93.6% | 91.8% | 92.6% | 91.3% |
| Risk given an input outside over the risk given one inside | 2.61 [2.12, 3.25] | 3.30 [2.72, 4.04] | 2.97 [2.58, 3.44] | 3.20 [2.61, 3.97] |
| The same within the hours | 1.97 [1.60, 2.47] | 3.09 [2.56, 3.82] | 2.56 [2.22, 2.98] | 3.58 [2.94, 4.48] |
| Factor by which the risk is understated if the failure rate inside is used for all inputs | 2.47 [2.03, 3.05] | 3.10 [2.57, 3.77] | 2.80 [2.44, 3.22] | 3.03 [2.48, 3.73] |
| The same computed hour by hour | 1.53 [0.97, 2.26] | 2.94 [2.16, 3.91] | 2.15 [1.58, 2.73] | 2.63 [2.01, 3.41] |
| Risk with the policy over the risk of the unchanged dispatch | 0.72 [0.67, 0.77] | 0.61 [0.57, 0.66] | 0.66 [0.62, 0.69] | 0.54 [0.50, 0.58] |

- *The share of 97% mainly shows how often the policy acts.* If the risk did not depend on the input within an hour, 92.6% of the failures would still start outside, and statement (A) would be supported as well. The policy acts so often since, already at the forecast, 6 to 18 flows after single outages lie at 97% or more of their thresholds at each hour.
- *Loading.* The risk rises from 1.3e-4 at a largest loading of 0.99 to 1.00 of the trip threshold to 3.7e-4 at 1.03 to 1.05 and changes little beyond.
- *Hours.* The share of the inputs outside lies between 77.1% and 99.6%. The interval of the ratio of the two risks lies above 1 at 11 of the 48 hours, below 1 at one (3 h of day 3), and contains 1 at 36. The factor computed hour by hour leaves out the 8 hours with fewer than 10 of the 1,500 inputs inside (4 on each day, no stressed hour).
- *Rules.* Both statements are supported, (A) with 97.4% [96.9, 97.9] and (B) with 46% [42, 50]. For (B), the days differ. The stressed hours of day 3 alone give 38% [31, 44], which would be undecided, and those of day 4 give 53% [47, 58]. All 48 hours give 34% [31, 38], also undecided, and the 24 hours of day 3 only 28% [23, 33], which lies below one third. Against the unchanged dispatch at the same 480 inputs instead of the direct runs, (B) gives 39% [31, 46], undecided as well, and 45% [41, 49] with the new inputs of the repetition below.
- *The risk with the policy is the risk of other dispatches.* At the stressed hours, 28% of it comes from runs that do not fail with the unchanged dispatch, and only 44% of the risk of the unchanged dispatch comes from runs that also fail with the policy. All failures with the policy start with two outages, and none of its 357,120 runs with one outage fails.
- *Further trips at the stressed hours.* With the policy, none of 84,480 runs with one of the 176 single outages whose overloads redispatch can remove has a further trip, as the criterion implies, against 2,048 with the unchanged dispatch. After the outage of branch 79-80, 313 of 480 runs have one, with and without the policy. Of the runs with two outages, 3.3% have further trips with the policy and 6.6% without it.
- *No secure dispatch.* At 33 of the 1,766 inputs outside, all between 9 and 15 h, the procedure found no dispatch that meets the criterion. The one with the fewest failed cases was used, and 25 runs with one of the 176 outages still have a further trip there.

The shares depend on the tolerance of the operator and on the margin of the dispatch. With a tolerance of 2%, they fall to 79% of the inputs and 88% of the failures.

| Dispatch, and limit of the policy relative to the trip thresholds | Inputs outside | Failures that start outside |
|---|---|---|
| N-1 dispatch, limit 0.95 | 99.9% | 99.97% (6,549 of 6,551) |
| Limit 1.01 | 85.7% | 93.6% [93.0, 94.2] |
| Limit 1.02 | 78.8% | 88.0% [87.2, 88.8] |
| Limit 1.05 | 54.8% | 63.1% [61.9, 64.3] |
| Limit 1.10 | 25.1% | 28.6% [27.5, 29.7] |
| Limit 1.00 with the whole AC N-1 criterion, also for outages of units | 92.2% | 97.2% [96.7, 97.5] |
| Dispatch of `n1_dispatch_with_risk_limit.py`, limit 1.00, day 3 | 21.6% | 39.0% [34.0, 44.0] (173 of 373) |
| The same, day 4 | 5.8% | 9.9% [7.1, 12.8] (41 of 421) |

- The last two rows belong to a dispatch whose limits after branch outages start lower, at 0.65 to 0.90 of the thresholds on day 3 and at 0.75 on day 4. By the failures and runs in the table by hour, its mean risk is more than ten times lower on each day. Its numbers of runs differ between the hours. Every hour has the same weight in the shares, which therefore differ from the quotients of the counts. The shares depend on the day and not on the margin alone. At the hours with 0.75, 28% of the failures start outside on day 3 and 10% on day 4. At 12 h of day 3, where this dispatch was not verified, 93 of 98 failures start outside. Without this hour, day 3 has 29.0% [23.6, 34.4].
- With one outage ten times and two outages a hundred times less likely, the failures with one outage, which all start outside, have more weight. Then 98.7% of the risk of both days would start outside, and the risk with the policy would be 28% of that of the unchanged dispatch.
- *Repetition of the part on the policy (stage `repeat`).* At the 480 inputs of the stressed hours, the risk of the unchanged dispatch lay 2.4 standard errors below that of the direct runs. With 1,440 new inputs, it lies 0.3 above it, and the risk with the policy is 0.55 [0.53, 0.58] of that of the direct runs (0.69 on day 3 and 0.45 on day 4).

**Second calculation with separate code** (made after the first one was complete; it is not part of the repository).
- It found all 6,551 stored failures again, none on another side of the limit. A separately written power-flow solver gave the same largest loadings within 7e-7 of a threshold in 25,632 power flows.
- With new random numbers, 91.2% [91.0, 91.4] of 96,000 inputs and 97.1% [96.7, 97.5] of 6,603 failures lie outside. These new runs give a factor computed hour by hour of 2.39 [1.70, 3.17], and 2.29 [1.74, 3.03] on day 3 alone, so the interval of the table that contains 1 was not found again. Both sets of runs together give 2.46 [1.99, 2.96] and 2.28 [1.79, 2.88].
- With a separate redispatch program and 1,300 new inputs, the risk with the policy at the stressed hours is 0.50 [0.46, 0.53] of that of the unchanged dispatch. All inputs of both calculations give 0.53 [0.51, 0.55].
- With forecast errors half as large, 87% of the inputs would lie outside, and 56% if the operator also had a tolerance of 2%.

**Limits.**
- The shares hold for an operator without a tolerance and for a dispatch without a margin. They are no estimate for a real system. The trip thresholds are no equipment ratings. Operators act on lower ratings, which raises the shares, and a dispatch with a margin lowers them.
- The policy knows the actual loads and solar output, acts before any outage, and may move every unit without ramp limits. A real operator acts on a forecast some minutes ahead, so real data contain some runs slightly outside the criterion. An operator also redispatches for cost at inputs inside the policy, so even there real data hardly contain runs of exactly this dispatch. The first effect reduces the part without data, and the second enlarges it.
- All 963 failures with one outage start outside. For the 928 with one of the 176 outages, this follows from the criterion and is no finding about cascades.
- The intervals cover the random sampling on two fixed days and not other days or systems. One random branch in 25% of the hours and two in another 25% is far above real rates.
- Branches trip only by overload after the first outages, one test system is used, and the AC model is preliminary and has not been validated against observed cascades.

**Computation.** The runs took 50 min for day 3 and 41 min for day 4 with 6 processes (8.2 core-hours), and the repetition took 25 min. The log is `logs/ac_model_studies/preventive_actions/risk_outside_secure_operation.log`. The tables by hour are `tables/ac_model_studies/day_ac_n1_outside.dat` (shares, failures, and risks) and `tables/ac_model_studies/day_ac_n1_outside_ratio.dat` (ratio and factor with their intervals).

### A stratified design set for the AC model, tested on a new day (`ac_model_studies/risk_estimation/stratified_design.py`)

**Question.** The design of `stratified_sampling_day.py` was set for the DC model and gains only 4.6 times in runs in the AC model on day 3 (see the section on `verified_actions.py`). Does a design that was set for the AC model gain more on a day that it has not seen?

**Order of the steps.**
- Days 1 to 3 are the design days. Day 3 was the test day of the earlier sections, and all its results had been read.
- Day 4 is the test day. It has the spring/fall weekday load profile of the IEEE Reliability Test System, scaled to the same peak as days 1 to 3, and the solar output of day 1. A review of the script was made first, and the script was then stored. No result of day 4 had been read before that moment, and this script had made no dispatch, screen, or run of day 4. The first runs of day 4, those of `random_accurate_runs_day4.py`, had started shortly before.
- The run was made once, with no correction afterwards. After its results were read, a second direct reference was added (`stratified_design_second_reference.py`, see below).

**Setup.** The AC model, the trip thresholds, the rule for the least-cost dispatch, and the stricter collapse rule are those of `verified_actions.py`. The 17,392 initiating events are the families. Each hour has one threshold, the multiple of 250 MWh whose risk is nearest to 1e-4 in the direct runs.
- **Screens.** The DC model runs every family at every hour for 15 forecast errors, which are the median, two high points of net load, and one point for each of the 12 load and solar zones. This takes no AC run.
- **Classes.** The loading before any trip, the number of generations of trips, and the loss in these screens sort the families into 35 classes. A table gives the share of failures of each class, from the direct failures of days 1 to 3.
- **Allocation runs.** 2,000 AC runs at each hour update these shares for each family. Hours with similar base-case flows use their allocation runs together.
- **Main stage.** Families are drawn with probability proportional to their direct probability times the square root of their share of failures, mixed with 10% of the direct distribution. The estimate uses 100,000 weighted runs at each hour. It is unbiased for any table and any set of allocation runs, and no weight exceeds 10.
- **Early end.** A run ends as soon as its loss exceeds the threshold, and the second collapse rule runs only if the first loss stays below it. The loss never decreases during a run, so no failure indicator changes (docstring; no difference in 14,400 runs on day 3). Direct Monte Carlo uses the same rule when times are compared.

**Result on the test day.** The thresholds lie between 750 and 4,000 MWh and the direct risks between 5.70e-5 and 3.40e-4, so no hour was left out. The multiples end at 4,000 MWh. At 12 h, this upper end is the threshold (risk 2.2e-4), and at 14 h the risk falls from 3.4e-4 at 3,750 MWh to 2e-6 at 4,000 MWh, so no multiple is close to 1e-4 at these hours. Costs are those of one estimate with a 10% coefficient of variation at each hour. "Measured" uses the variance of the design's own 100,000 runs at each hour, and "implied" uses the families of the 2,754 failures among 1,000,000 direct runs at each hour.

| Quantity, all 24 hours together | Direct Monte Carlo | New design, measured | New design, implied | Design of `verified_actions.py`, DC screens, implied | Same, AC screens, implied |
|---|---|---|---|---|---|
| AC runs, with allocation runs and AC screens | 2.378e7 | 4.234e5 | 4.415e5 | 1.791e6 | 1.860e6 |
| Gain in AC runs (for the new design without the 2.88e7 AC runs of days 1 to 3 on which its table rests) | 1 | 56.2 [49.6, 63.5] | 53.9 [48.8, 59.4] | 13.3 | 12.8 |
| Gain in AC runs, smallest and largest at one hour | | 14, 343 | 16, 286 | | |
| Gain against direct Monte Carlo that omits the runs without an outage (1.189e7 runs) | | 28.1 | | | |

- The main result, set in advance, is the measured gain of 56.2. It does not count the 2.88e7 AC runs of days 1 to 3 on which the table of the design rests. With them, the ratio for day 4 alone would be 0.81, so the design would need more runs than direct Monte Carlo (see the paragraph on the cost of the table below). The interval of the gain comes from a bootstrap of the direct failures and of the main runs. It does not include the variation between sets of allocation runs. Eight new sets of allocation runs in the second calculation described below gave implied gains of 44 to 53 (mean 51) with the first reference and 47 to 57 (mean 54) with both, so the set that was drawn is slightly favorable, and with this variation the interval would be about 47 to 67.
- On the same day and with the same direct failures, the new design needs 4.1 [3.6, 4.7] times fewer AC runs than the design of `verified_actions.py` by the implied numbers. That design gains more here (13.3 times) than on day 3 (4.6 times), since only 1 of the 2,754 failures comes from its group without any sign, against 31 of 2,938 on day 3. Its gain therefore varies much from day to day.
- The gain of the new design is smallest at 10 to 13 h (14 to 21 times) and largest at 1 h (343 times). The median over the hours is 85.
- Without the allocation runs, the table alone would give an implied gain of 32.5.

**Agreement with the direct runs.** The two estimates agree within 1.96 standard errors at 23 of 24 hours (p = 0.40 for all hours together; the exception is 8 h, with +2.77). The coefficient of variation of the design's estimates is 1.2% to 8.4%, and the largest weight of a failure is 0.35. The sum of the 24 estimates is 1.040 times the direct one (+1.92 standard errors), and families with two outages cause this difference. The second reference tests whether it is an error. It has 400,000 new direct runs with an initiating outage at each hour, which stand for 800,000 direct runs, and the same thresholds. The design is 0.974 times this reference (−1.15 standard errors) and 1.010 times both references together (+0.61), whereas the first reference is 0.937 times the second (−2.32). The difference is consistent with sampling variation, and there is no sign of a bias of the design. From the failures of the second reference, the implied gain is 62.4, and from both references 57.5 [53.7, 62.2].

**Failures that the screens miss.** These numbers belong with the gain, since the main stage can miss rare failures with a large weight.
- None of the 2,754 direct failures comes from a family without any sign, that is, with a DC loading below 0.9 of every trip threshold at all 15 points. The one-sided 95% upper limit of this share is 0.109%. If the share were at this limit at every hour, with the largest weight for each such failure, the gain would be 34.9. This value follows from the number of direct failures and not from a failure that was found. The second reference has none among its 2,352 failures either.
- 71 of the 2,754 failures (2.58%, upper limit 3.13%) come from families without a trip in any DC screen. On days 1 to 3 this share was 0.2% to 0.7%. These families are found only since a high loading counts as a sign.
- Pairs of outages without a DC trip and with a loading of at least 0.95 hold 1.7% of the failures and cause 28.7% of the runs of the main stage. They are the largest single part of the remaining cost.

**Cost of the table.** The main result does not count the AC runs of the design days. The table rests on 2.88e7 of them, more than direct Monte Carlo needs for one day. If they were charged to day 4 alone, the ratio would be 0.81, so the design would need more runs than direct Monte Carlo. If the gain were the same on further similar days, the design with its table would need fewer runs after 1.2 of them, or after 1.4 if the runs without an outage that were omitted on days 1 and 2 are counted too (3.36e7, ratio 0.70). Further exploratory runs on the design days are in neither number.

**Processor time.** Times are processor times on a computer that also ran other studies, so the gain in time is about 5 to 6 and not known more closely. A separate paired timing gave 5.8.

| Quantity, test day | Direct Monte Carlo | New design | Ratio |
|---|---|---|---|
| Time of one run with the early end | 0.93 ms | 8.63 ms (main stage) | |
| Core-hours for the day, early end for both | 6.10 | 1.10 (DC screens 0.13, allocation runs 0.11, main stage 0.86) | 5.5 |
| Core-hours for the day, complete runs for both | 6.21 | 1.22 | 5.1 |
| Core-hours without the runs without an outage, early end for both | 4.37 | 1.10 | 4.0 |

The design of `verified_actions.py` would take 13.7 core-hours with complete runs, 2.2 times as long as direct Monte Carlo. The gain in time of the new design is about a tenth of its gain in runs, since its runs are those with long cascades and voltage collapses. The early end saves little, since most runs of the design end below the threshold.

**Design days (no test).** With 10,000 main runs at each hour, the measured gains on days 1, 2, and 3 were 92.9, 64.3, and 53.5, and the implied ones 72.4, 63.6, and 57.0. The table was fitted on these same days. With a table from the other two days only, the implied gains were 72.6, 57.9, and 24.1. The last value is low since days 1 and 2 together have half as many direct failures as day 3. The gain thus depends on the number of failures behind the table.

**Limits.**
- The gain holds for one threshold at each hour. Direct Monte Carlo gives the whole risk curve of an hour from the same runs.
- The thresholds come from the direct reference, whose runs are not charged to the design. In use, the threshold would be given.
- Both counts assume that the variance is known. A rule that sets the number of main runs from the allocation runs was not tested here.
- One day was tested. It has another load profile, but the same network, trip thresholds, forecast-error model, and outage probabilities as the design days. A change of any of these may need a new table.
- The AC model is preliminary and has not been validated against observed cascades, and outages are far more frequent here than in a real power grid.
- The screens run all 17,392 families at 15 points. A system with thousands of branches has millions of double outages, so this step would need a faster model or a preselection.

**Second calculation with separate code** (after all results had been read; it is not part of the repository). It gave the same numbers from the stored runs. 414,000 new main runs with the unchanged AC model and complete runs for both collapse rules gave a sum of the 24 risks 1.9 standard errors below that of the stored main stage and 1.2 below both references, with no hour out of line. The stored main stage was thus probably somewhat high too. At 8 h, the hour outside 1.96 standard errors, 3,250,000 new direct runs with an initiating outage gave a risk of 1.01e-4 (standard error 0.05e-4), in agreement with the 1.05e-4 of the design. The early end changed none of 103,500 runs. The results of day 4 were read once before the stages for the times and for the earlier design had ended, with no effect on them, since the script and its seeds were not changed.

The log is `logs/ac_model_studies/risk_estimation/stratified_design.log`. The run took 9,700 s with 11 processes. This includes about half an hour in which its processes were halted in the timing stage for other computations. The times above are processor times and do not include this pause. The log of the second reference is `logs/ac_model_studies/risk_estimation/stratified_design_second_reference.log`.

### Choice of a two-dimensional action with a verified limit on the CVaR (`dc_model_studies/action_cvar_one_hour.py`)

**Question.** A preventive action is chosen so that the conditional value-at-risk (CVaR) of the energy not served stays below a limit, at a tail fraction β of 1e-4 or 1e-3. How often does an action chosen on estimates violate the limit, how often does a check on new runs accept, and what does the check cost in runs and in dispatch cost?

**Setup.** The system is the DC power-grid model at 19 h of day 1, the day of panel (a). The check was tuned at this hour (see the limits below). An action sets the reserve r that every unit holds (10% to 30% of its capacity) and the largest base-case line loading m (40% to 100% of the rating), which gives 26 distinct dispatches. Each has 1e7 direct runs, and 2,000 replications for each β draw from them, so the true CVaR of every action in this finite population is known. The limit is a share f of the CVaR without action, which is 1,804 MWh at β = 1e-4 and 1,160 MWh at β = 1e-3.
- The point-estimate choice is the least-cost action whose estimate from 1e6 runs meets the limit.
- The verified choice adds a margin to this estimate and returns the action only if a check on new runs accepts it. The check bounds the CVaR from above over a ladder of thresholds, with anytime-valid bounds at five looks. Up to eight checks share an error probability of 2.5%. They rely on a declared variance and a declared missed share of 2%.

A review of the script was made first. The script was then stored before its archived run. After the run, a second calculation with separate code and other seeds repeated the table below. Its values agree, with one exception. At f = 0.8, the script interpolates the direct runs of the one-look design too coarsely and gives a ratio of 5.6, and the second calculation gives 5.3. The table shows the value of the second calculation, and the log shows the value of the script. The log is `logs/dc_model_studies/action_cvar_one_hour.log`.

**Result at β = 1e-4.**

| Limit, share f of the CVaR without action | 0.9 | 0.8 | 0.7 | 0.6 | 0.5 |
|---|---|---|---|---|---|
| Violations, point-estimate choice | 0% | 30.90% [28.88, 32.98] | 0% | 0% | 0% |
| Violations, verified choice (upper limit 0.18%) | 0% | 0% | 0% | 0% | 0% |
| First check accepts | 88.3% [86.9, 89.7] | 100% | 100% | 100% | 92.9% [91.7, 94.0] |
| Cost above the least-cost action that meets the limit, in percent of the dispatch cost | 0.036 | 0.388 | 0 | 0 | 1.708 |
| Runs for one check, screens included | 384,454 | 132,084 | 135,868 | 220,172 | 231,484 |
| Runs for one decision, all its checks | 434,625 | 132,084 | 135,868 | 220,172 | 248,035 |
| Direct runs of an exact binomial check with one look that accepts as often, over the runs of the check | 9.1 | 5.3 | 8.2 | 9.8 | 19.5 |
| The same with five looks | 10.0 | 6.1 | 8.9 | at most 10.5 | 11.5 |

The less favorable of the two exact binomial designs thus gives 5.3 to 11.5 times as many runs. These checks bound every threshold of the ladder with an exact binomial limit. They hold without any declared value, while the verified check holds only if its declared variance and missed share do. The ratios at equal extra cost, which also depend on the planned margins of both checks, are 10.1, 5.3, at most 8.8, at most 11.4, and 8.2 with one look.

**Result at β = 1e-3.** Neither choice violated a limit. The first check accepted in 94.2%, 100%, 100%, 100%, and 100% of the replications, with 124,041, 88,612, 131,578, 217,956, and 220,524 runs for one check. The exact binomial checks that accept as often take at most 3.7, and 1.9, 2.1, 3.5, and 5.8 times these runs (the smaller ratio of the two designs). The gain is therefore smaller at this tail fraction.

**What the runs show.**
- All but one of the 618 violations of the point-estimate choice come from one action. Its CVaR of 1,455 MWh lies 0.8% above the limit of 1,443 MWh. The second calculation found a share of 29.8% over many more replications. An estimate from 1e6 runs cannot separate the two, and the loop prefers this action since it costs less than those that meet the limit. The violation is exact for the stored 1e7 runs. For the model itself, the excess of 11 MWh has a standard error of about 7 MWh, so these runs do not settle it.
- No action above its limit reached a check, since the margin of the search left it out. The zero violations of the verified choice thus show the search margin and the check together. They do not show a check that rejects a bad action.
- The declared values held in every check. No declared variance was below the exact one (median ratio 17.1 at β = 1e-4 and 4.7 at β = 1e-3), and the largest true missed share was 0.97% against the declared 2%.
- With no missed share declared and the variance declared at one half or one quarter, the safeguard left no bound in 70% and 99.5% of the sequences on fixed actions at β = 1e-4, and no remaining bound lay below the true CVaR.
- A variant with range bounds on every rung, which declares a missed share but no variance, did as well as the preset check or better (at f = 0.9, 388,762 runs and 0.023% extra cost). The declared variance therefore saved no runs at this tail fraction. At β = 1e-3 and f = 0.9, however, this variant accepted less often at the first check (71% against 94%).

**Limits.**
- The comparison depends on the direct check. In a separate simulation, which no script of this repository repeats, a betting test of the mean excess over the lowest threshold needed only 2.3 to 3.6 times the runs of the verified check at β = 1e-4, and about as many runs at β = 1e-3.
- Half of the direct runs start without an outage and never lose load here. Skipping them would halve the ratios.
- The ratios count runs. A run of the stratified sampler takes several times as long as a direct run in this code, so most of the gain disappears in seconds.
- The search sample of 1e6 runs comes from the accurate model and is not counted. A fast model with errors would lower the acceptance and raise the cost.
- The declared missed share was set from about 5e8 earlier direct runs, which are not counted either.
- Six of the 26 actions (those with m = 1) were used to set the check, at the same hour and in the same model. The results are no test at another operating point.
- The cost is the dispatch cost. From the first to the last action, the running units rise from 10 to 27, and the model has no start-up or no-load cost.
- The replications draw from 1e7 runs for each action. The standard error of a CVaR of the model itself is 3 to 8 MWh at β = 1e-4.

### Three stress variables and the hourly risk across seasons (`ac_model_studies/stress_variables/stress_variables_by_season.py`), a negative result

**Question.** Given the family of the initiating event, do the hour and the season affect the risk only through a few physical stress variables and not through clock time? This study uses three variables, net load, the reserve margin, and the 95th percentile of the post-contingency line utilization (U95). Inertia and short-circuit ratios may also matter in real systems. They cannot be studied here, since the models of this repository do not represent them. The study asks whether a regression fitted on three seasons predicts the risk of every hour of the fourth within a factor of 1.5, and whether net load alone predicts clearly worse.

**Order of the steps.** A review of the script was made first. The script was then stored before any dispatch or run of the 192 test hours. Five design days, days 1 to 3 of `stratified_sampling_day.py` and two variants of day 1 with units on maintenance, had been used to choose the form of the regression among about 80 variants. On these days, the full model did not predict better than net load alone, so a negative result was expected. Nothing was changed after the test.

**Setup.**
- Days: a weekday and a weekend day in each of four seasons, 192 hours, with the hourly load shapes of the IEEE Reliability Test System. The weekday peaks are 0.98 (winter), 0.92 (spring), 0.96 (summer), and 0.94 (fall) of the annual peak, and a weekend peak is 0.92 of the weekday peak. These preset levels are higher than most seasonal levels of the test system, since hardly any risk with one outage would otherwise remain at night. The seasons also differ in solar output, in the standard deviations of the forecast errors, and in the units on maintenance (buses 26 and 80 in spring, 10 and 100 in fall).
- Dispatch: the least-cost dispatch of `verified_actions.py`, at every hour.
- Families: one line outage and two line outages, each with its own runs. Runs without an outage are left out.
- Runs: 40,000 for each hour and family with the AC model (the main result, with the stricter rule) and 200,000 with the DC model.
- Variables: net load, the capacity of the units in operation above net load divided by net load, and U95 over 32,745 pairs of a branch and a single outage of another branch, all computed for the sampled load and solar output of each run before the outage.
- Full model: a Poisson regression on single runs with a log link in log net load, reserve margin, U95, and the part of U95 above 0.42, with a ridge penalty. The prediction for an hour is the mean over its sampled inputs. Every season is predicted from the other three (leave-one-season-out).
- Baselines: net load alone (the same regression), one pooled value, and clock time (the mean risk of the training days at the same hour of the day).
- Rule set in advance, at 100 MWh: the hypothesis is supported if the full model lies within the band at all 192 hours and net load alone has at least 20 fewer hours within it and a larger median factor.

**Result.** The hypothesis is not supported for either family in either model. Both conditions of the rule fail in all four cases. The table gives the number of the 192 out-of-sample hours at which the direct risk lies within a factor of 1.5 of the prediction at 100 MWh, with the median and the largest factor.

| Predictor, Pr(ENS > 100 MWh) | AC, one outage | AC, two outages | DC, one outage | DC, two outages |
|---|---|---|---|---|
| Full model, three variables | 160 (1.25, 4.71) | 170 (1.21, 3.08) | 149 (1.20, 3.87) | 158 (1.17, 3.23) |
| Net load alone | 155 (1.29, 4.53) | 173 (1.21, 3.01) | 160 (1.19, 4.04) | 166 (1.17, 3.37) |
| Clock time | 125 (1.36, 4.07) | 133 (1.28, 2.82) | 165 (1.25, 3.50) | 168 (1.23, 2.96) |
| One pooled value | 105 (1.42, 9.38) | 108 (1.41, 6.05) | 127 (1.26, 6.96) | 132 (1.25, 5.80) |
| Full model with almost no penalty, as information | 154 (1.26, 4.99) | 172 (1.22, 3.23) | 144 (1.23, 3.99) | 153 (1.21, 3.29) |

The next table compares the 95% interval of the ratio of direct to predicted risk with the band, and gives the share of the variance of the log risk that is explained out of sample.

| 100 MWh | AC, one outage | AC, two outages | DC, one outage | DC, two outages |
|---|---|---|---|---|
| Full model, interval wholly inside / wholly outside / undecided | 127 / 17 / 48 | 160 / 15 / 17 | 137 / 31 / 24 | 150 / 29 / 13 |
| Net load alone, the same | 111 / 14 / 67 | 160 / 10 / 22 | 153 / 22 / 17 | 163 / 19 / 10 |
| Share of the variance, full model | 0.63 | 0.70 | 0.41 | 0.49 |
| Share of the variance, net load alone | 0.61 | 0.70 | 0.49 | 0.57 |
| Share of the variance, clock time | 0.38 | 0.43 | 0.44 | 0.45 |
| Smallest direct risk | 1.28e-3 [9.5e-4, 1.7e-3] | 4.68e-3 [4.0e-3, 5.4e-3] | 1.27e-3 [1.1e-3, 1.4e-3] | 3.68e-3 [3.4e-3, 4.0e-3] |
| Largest direct risk | 4.70e-2 [4.5e-2, 4.9e-2] | 8.59e-2 [8.3e-2, 8.9e-2] | 1.97e-2 [1.9e-2, 2.0e-2] | 4.43e-2 [4.3e-2, 4.5e-2] |

**What the runs show.**
- Sampling error does not explain the number of misses. If the predictions were exact, all 192 hours would be expected within the band in each case, and sampling error makes up at most 1.0% of the variance of the log risk. With the AC model, 17 of the 32 and 15 of the 22 misses lie outside the band beyond sampling error, and the others are undecided. The relative standard error of the full model's prediction from the runs is at most 1.4%.
- Reserve margin and U95 add little to net load. With the AC model, the full model has 5 hours more within the band (one outage) and 3 fewer (two outages), both within sampling error (95% ranges of the difference -4 to 9 and -7 to 1). With the DC model, it has 11 and 8 fewer.
- With the AC model, the full model predicts better than clock time (160 against 125 hours and 170 against 133) and than one pooled value. With the DC model, clock time has more hours within the band than the full model (165 against 149 and 168 against 158), though its median factor is larger.
- Part of the misses comes from the form of the model and not from the step to a new season. Fitted to all 192 hours at once, the full model still misses 19 and 12 hours with the AC model and 23 and 16 with the DC model. Net load alone then misses 31, 13, 26, and 14.
- With each collapse rule alone, the full model lies within the band at 160 and 171 hours (uniform rule) and at 157 and 168 (milder rule), so the result does not depend on the rule.

**Where the misses lie.** These counts were taken from `stress_variables_all.dat` after the results were read, and the explanations are not tested.
- With the AC model and one outage, 23 of the 32 misses fall in the two seasons with units on maintenance. All 12 in spring are predictions that are too high, and all 11 in fall are too low. With two outages, these counts are 11 (all too high) and 4 (all too low) of 22. With the DC model, the sign in fall is the opposite, since all 9 (one outage) and 8 (two) fall misses are predictions that are too high. Net load alone has only 14 of its 37 misses in spring and fall and 17 in summer, where no unit is on maintenance (AC, one outage).
- The units on maintenance explain part of these misses. The second calculation (see below) added runs of the spring and fall weekdays without maintenance (AC model, 6,000 runs for each hour and family). The geometric mean of the ratio of direct to predicted risk with one outage then goes from 1.28 to 0.96 in fall, but only from 0.69 to 0.80 in spring. Half of the 12 spring misses with one outage are night hours with a load between 0.534 and 0.598 of the annual peak, near the load step described below, and net load alone misses the same 6 hours.
- The largest factor with a prediction that is too low occurs on the fall weekday at 10 h (3.37 with one outage). There, the AC risk is 4.70e-2 and the DC risk 1.01e-2, close to the DC prediction of 1.04e-2. The difference must come from what only the AC model represents, such as voltage and reactive power, and none of the three variables measures it.
- The largest factor of all, 4.71, occurs on the spring weekday at 3 h, where the load is 0.534 of the annual peak. Below 0.5435, the outage of branch 68-116 disconnects less than 100 MWh, and a large part of the risk disappears in one step. The docstring stated this limit of a log-linear model before the test. This step depends on the load at one bus and not on net load.

**Second threshold.** The second threshold is the one at which the median risk of the training hours is nearest to 1e-3. It is chosen anew for each season that is left out. With the AC model, it lies between 200 and 650 MWh (one outage) and between 900 and 1,000 MWh (two outages), and with the DC model at 150 and 300 MWh. No decision was tied to it. The penalty of the full model was chosen at 100 MWh and had lowered the counts of the design days at this threshold, so the fit with almost no penalty is given next to it.

| Hours of 192 within a factor of 1.5, second threshold | AC, one outage | AC, two outages | DC, one outage | DC, two outages |
|---|---|---|---|---|
| Full model | 42 | 75 | 43 | 99 |
| Full model with almost no penalty | 42 | 88 | 45 | 92 |
| Net load alone | 35 | 68 | 56 | 70 |
| Clock time | 43 | 60 | 67 | 88 |
| Expected for the full model from sampling error alone, if it were exact | 182 | 183 | 192 | 192 |
| Full model, interval wholly inside / wholly outside / undecided | 19 / 118 / 55 | 35 / 57 / 100 | 38 / 139 / 15 | 70 / 66 / 56 |
| Hours without a failure in the runs | 37 | 1 | 52 | 0 |

The log gives 57 instead of 60 hours for clock time with the AC model and two outages. At three hours the factor is exactly 1.5, and rounding had placed them outside the band. The second calculation found this after the test, and no decision depends on it. No predictor comes close to the band at all hours there. With the AC model, sampling error leaves 55 and 100 hours undecided for the full model, so its exact count is uncertain, but 118 and 57 hours lie outside the band beyond sampling error. In three of the four cases, the full model has more hours within the band than net load alone, most clearly with the DC model and two outages (99 against 70). In the fourth, the DC model with one outage, it has fewer (43 against 56).

**Computation.** The study took 1.54e7 AC runs (10.9 core-hours) and 7.68e7 DC runs (2.5 core-hours), in 96 minutes with 11 processes on a computer shared with other studies. The log is `logs/ac_model_studies/stress_variables/stress_variables_by_season.log`. The table `stress_variables.dat` holds the direct risk and all predictions at 100 MWh with the AC model, and `stress_variables_all.dat` holds all cases.

**Second calculation with separate code.** It shares with this script only the AC solver `ac_cascade_model.py` and the stored dispatches. It repeated the counts at 100 MWh from the stored runs and drew 2.3 million new AC runs over the 192 hours. They met 13,087 failures against 13,225 expected from the stored runs (one outage) and 31,099 against 31,246 (two outages). The result is the same. An error inside the AC solver itself would not be seen in this way.

**Limits.**
- The models are preliminary and have not been validated against observed cascades, and the risks are conditional on one or two line outages. They are no rates of real blackouts.
- The models represent neither inertia nor short-circuit ratios, which may also matter in real systems. The result neither confirms nor refutes the hypothesis for a real system.
- All loads of an hour change in proportion, and one dispatch rule holds at all hours. Net load is therefore a stronger single predictor here than in a real system, where the regional pattern of the load changes with the season. The comparison with net load alone is a weak test of the added value of the other two variables.
- The season peaks, the forecast errors, and the units on maintenance are preset assumptions and not data.
- The 192 hours are fixed and depend on each other within a day. The differences between predictors are therefore counts for these days, without a significance test.
- The intervals cover the sampling error of the direct risk only.

### The voltage-stability margin and the hourly risk of large losses (`ac_model_studies/stress_variables/voltage_margin.py`), no clear effect by the rule set in advance

**Question.** In the section above, the model with net load, reserve margin, and U95 predicts the risk of the larger losses (second threshold, AC model) within a factor of 1.5 at 42 and 75 of 192 hours, only 7 hours more than net load alone. After two outages, a voltage collapse occurred in at least 19,943 of the 19,948 runs with such a loss, and after one outage in at least 13,048 of 16,340. None of the three variables measures voltage. Does the voltage-stability margin of the hour, M_V, explain the risk that they leave unexplained?

**Order of the steps.** The script was stored before any margin of a test hour was computed, and nothing was changed afterwards. The direct risks of the 192 test hours and the results of the section above had been read before. They are used again without new cascade runs, so the test is not blind to them. The form of the model was chosen among six preset forms on the five design days of the section above, with a rule that was written into the script before its first run there. On these days, the chosen form gained 8 of 120 hours in the main comparison. This corresponds to 13 of 192 hours and would count as no clear effect.

**Setup.**
- Margin of an outage: all loads, active and reactive, rise together from the forecast of the hour, and the solar output stays at its forecast. The units in operation share the additional load and losses in proportion to their capacity without an active limit, so that the margin measures voltage and not reserve. Units hold their voltage within their reactive limits as in `ac_cascade_model.py`. No branch trips, and no load is shed. The margin is the smallest increase, in percent of the load, at which the AC power flow has no solution. It is found by bisection to 0.25 percentage points.
- M_V of an hour: the mean of the five smallest margins over the 177 single branch outages that do not split the network. For a single run with net load L, it becomes (1 + M_V) L_h / L - 1, with L_h the forecast net load of the hour.
- Model with M_V: the Poisson regression of the section above with its penalty rule, on log net load and log M_V alone. On the design days, the two forms that also have the reserve margin and U95 lay within the factor at fewer hours in all four cases. The four forms without them (smallest margin or mean of five, M_V or its logarithm) had 45 to 47 of 120 hours in the main comparison. Differences of at most 2 hours there counted as equal by the rule of the choice, and the largest sum over the four cases decided (312 hours of 480, against 307 to 310 for the other three).
- Cases and direct risks: those of the section above with the AC model, with 40,000 runs for each hour and family. Every season is predicted from the other three.
- Main comparison: losses above the second threshold after two line outages, against the better of net load alone and the former full model (net load, reserve margin, and U95).
- Rule set in advance: M_V helps if the model with M_V lies within the factor of 1.5 at 20 or more hours more than the better of the two and has a smaller median factor. It harms if it does so at 20 or more hours fewer. Otherwise there is no clear effect.

**Result.** By this rule, M_V has no clear effect in the main comparison (87 hours against 75), and the same holds in the three other cases. The 75 hours are those of the former full model with its preset penalty. With almost no penalty, this model reaches 88 hours in the main comparison (see the section above). The model with M_V lies within the factor at more hours than both former models of the table below in every case, but the gain is always below 20 hours. The table gives the number of the 192 out-of-sample hours at which the direct risk lies within a factor of 1.5 of the prediction, with the median and the largest factor. The largest factor is infinite where an hour has no failure in its runs (1 hour after two outages and 37 after one, at the second threshold).

| Predictor, AC model | Two outages, second threshold (main) | One outage, second threshold | Two outages, 100 MWh | One outage, 100 MWh |
|---|---|---|---|---|
| Net load and M_V | 87 (1.58, infinite) | 51 (2.33, infinite) | 184 (1.13, 2.30) | 177 (1.17, 3.18) |
| Former full model | 75 (1.71, infinite) | 42 (3.21, infinite) | 170 (1.21, 3.08) | 160 (1.25, 4.71) |
| Net load alone | 68 (1.85, infinite) | 35 (2.62, infinite) | 173 (1.21, 3.01) | 155 (1.29, 4.53) |
| Gain over the better of the two former models | 12 | 9 | 11 | 17 |
| Statement by the rule | no clear effect | no clear effect | no clear effect | no clear effect |
| Net load, reserve margin, U95, and M_V, as information | 93 (1.51, infinite) | 50 (2.69, infinite) | 179 (1.15, 2.27) | 175 (1.18, 3.13) |
| Clock time | 60 (1.88, infinite) | 43 (3.48, infinite) | 133 (1.28, 2.82) | 125 (1.36, 4.07) |
| Expected for the model with M_V from sampling error alone, if it were exact | 179 | 179 | 192 | 192 |

The next table gives the share of the variance of the log risk that is explained out of sample, and compares the 95% interval of the ratio of direct to predicted risk with the band.

| AC model | Two outages, second threshold (main) | One outage, second threshold | Two outages, 100 MWh | One outage, 100 MWh |
|---|---|---|---|---|
| Share of the variance, net load and M_V | 0.78 | 0.37 | 0.85 | 0.82 |
| Share of the variance, former full model | 0.71 | 0.23 | 0.70 | 0.63 |
| Share of the variance, net load alone | 0.66 | 0.22 | 0.70 | 0.61 |
| Share of the variance, net load, reserve margin, U95, and M_V | 0.79 | 0.37 | 0.81 | 0.78 |
| Share of the variance, clock time | 0.52 | -0.15 | 0.43 | 0.38 |
| Share of the variance that sampling error makes up | 0.034 | 0.089 | 0.005 | 0.010 |
| Net load and M_V, interval wholly inside / wholly outside / undecided | 47 / 49 / 96 | 24 / 110 / 58 | 178 / 4 / 10 | 162 / 7 / 23 |

**What the numbers show.**
- The gain has the same sign in all four cases and is smaller than the rule asks for. The coefficient of log M_V is negative in all 16 fits, so the predicted risk falls as the margin grows. Over the 192 hours, the correlation of log M_V with the log ratio of the direct risk to the prediction of the former full model is -0.60, -0.50, -0.42, and -0.45 in the order of the table.
- Most misses at the second threshold remain. In the main comparison, the model with M_V misses 105 hours, while about 13 misses would be expected from sampling error if it were exact. At 49 hours, the whole 95% interval lies outside the band.
- Sampling error of the direct risk matters for the size of the gain. With the failures of every hour drawn anew from a Poisson distribution with the observed number as its mean, the 95% range of the gain is 3 to 21, 1 to 15, 6 to 14, and 15 to 26 hours in the order of the table. They reach the 20 hours of the rule in the main comparison and with one outage at 100 MWh. These ranges hold for fixed hours and fixed predictions and are no test of significance.
- The form with all variables and M_V has 93 hours in the main comparison, 18 more than the former full model and 6 more than the chosen form. This gain is also below 20 hours. In the three other cases, this form has 1 to 5 hours fewer than the chosen one.
- By season left out, the main comparison has 25 hours against 22 of the former full model in winter, 21 against 16 in spring, 22 against 17 in summer, and 19 against 20 in fall.
- In the section above, the largest factor belongs to a prediction that is too low at 10 h of the fall weekday (one outage, 100 MWh). There the direct risk is 3.37 times the prediction of the former full model and 2.24 times that of the model with M_V. This value was taken from `voltage_margin.dat` after the results were read.

**Second calculation with separate code** (after the results had been read; it is not part of the repository).
- It gave the same counts, medians, and largest factors. A power flow written for this purpose gave the same margin in 33,741 of 33,984 cases, with a largest difference of 1.25 points, and the counts of the table do not change with its margins. At 15 test hours, 640,000 new cascade runs agree with the stored direct risks.
- The 75 hours of the former full model hold for the penalty that was set there in advance. Fitted with almost no penalty, the same three variables reach 88 hours in the main comparison (median factor 1.63), one hour more than the model with M_V. The section above gives this value.
- The gain of M_V depends on the penalty. With one penalty for both models, it is 20, 15, 20, 24, 12, and 3 hours in the main comparison for penalties of 0, 0.005, 0.015, 0.05, 0.15 (the preset value), and 0.5. With a weaker penalty, the rule would mostly state that M_V helps. The statement by the rule set in advance stands, but it lies close to its limit.
- The correlation of -0.60 with the ratio that the former full model leaves unexplained belongs to the penalized fit. Against the fit with almost no penalty, it is -0.25.
- The main comparison shows whether M_V can replace the reserve margin and U95. Whether it adds to them follows from the form with all variables and M_V, which has 93 hours against 75 with the preset penalty and 93 against 88 with almost none.
- After one outage, 551 of 626 new runs with a loss above the second threshold (88%) showed a voltage collapse.

**The margins.** Over the 192 test hours, the smallest margin lies between 38% and 138% of the load and M_V between 57% and 167%. The outage of branch 100-103 has the smallest margin at 146 hours, branch 75-118 at 34, branch 64-65 at 7, and branch 38-37 at 5. The correlation of log M_V with the log forecast net load over the hours is -0.64.

**Numerical tests.** At every third hour of the design days, 13,647 load levels below and above the five smallest margins were tried, and none contradicted them. A second power flow with dense matrices that does not use `ac_cascade_model.py` gave the same margin in 118 of 120 cases and differed by 0.25 points in two. After the test, two more calculations were made that are not part of the repository. The second power flow gave the same margin in 317 of 320 cases at every third test hour and differed by 0.25 points in three. A separate calculation of the regressions with a general optimizer gave the same counts for net load with M_V, the former full model, and net load alone, and the same predictions to a relative difference below 1e-7.

**Computation.** The margins of one hour took 7.1 s, and the whole test took 196 s with 8 processes on a computer shared with other studies. No cascade run was added. The log is `logs/ac_model_studies/stress_variables/voltage_margin.log`, and that of the design days is `logs/ac_model_studies/stress_variables/voltage_margin_design.log`. The table `voltage_margin.dat` holds the direct risk, all predictions, and the margins of every hour in the four cases.

**Limits.**
- The risks are conditional on one or two line outages in a preliminary AC model that has not been validated against observed cascades. They are no rates of real blackouts. M_V comes from the same AC model as the risks, so the result says nothing on how well a margin from a network model would serve in a real system.
- M_V is computed at the forecast after one outage, without branch trips and load shedding. It lies far above zero at all hours, while the collapses in the runs follow further outages and trips. It can indicate the risk but is no distance to these collapses. Within an hour it depends on net load only.
- The additional load was shared by capacity. Other shares were not tried.
- The direct risks of the test hours had been read before, and the 192 hours come from eight days whose hours depend on each other. The rule of 20 hours is a convention without a significance level.
- The limits of the section above also apply, among them the missing inertia and short-circuit ratios and the fixed regional pattern of the load.

### Net load, the voltage-stability margin, and the hourly risk on four new seasons (`ac_model_studies/stress_variables/stress_variables_new_seasons.py`), a model that carries over by the rules set in advance and holds for larger losses in part

**Question.** The two sections above predict each season of their 192 test hours, here called the old hours, from the other three. Reserve margin and U95 added little to net load there, and the voltage-stability margin M_V had no clear effect by the rule of `voltage_margin.py`, which was set after the direct risks of these hours had been read. Given the family of the initiating event, do the hour and the season affect the risk only through net load and M_V? Here a model with these two variables alone is fitted once on all old hours, and its predictions for 192 hours of four other seasons were stored before any of these hours was simulated. Does the direct risk lie within a factor of 1.5 of the prediction for losses above 100 MWh in most cases, in clearly more cases than with net load alone or with clock time, and within a factor of 2 for larger losses?

**Order of the steps.**
- When the script was set, all results of the two sections above for the old hours were known, and these hours had been looked at once more with regressions on hourly counts. By its description, the main model has almost no penalty, since the second calculation of `voltage_margin.py` had found that the penalty of that regression only lowered the number of hours within the factor, and this was set before the following counts were known. By the same description, with the functions of the script (`--data old`, each old season predicted from the other three), the main model lies within a factor of 1.5 in 366 of the 384 old cases at 100 MWh and within a factor of 2 in 233 at the second threshold, and net load, reserve margin, and U95 with almost no penalty in 326 and 194. A third variable, the share of first trips, adds 2 cases at 100 MWh there and loses 9 at the second threshold, so the main model kept two variables. None of these counts is blind.
- The new days have preset values (see the setup). Their dispatch, AC base cases, margins, shares of first trips, and predictions had been computed when the script was stored, and no cascade had been run on a new day. A value was to be changed only if an hour had no dispatch, or an AC base case without a solution or with load shedding, which occurred at no hour.
- By the description, one value was changed for another reason on December 14, 2026, at 10:46 CST, before any cascade run of a new hour. The units out in late fall had first been those at buses 66 and 59. With the unit at bus 66 out, branch 65-66 carried 88 to 95 Mvar next to its active flow, and its loading in the AC base cases was 0.95 to 1.03 of its trip threshold, above 1 at 18 of the 48 hours, while no branch exceeds 0.93 at an old hour. Of 2,400 sampled inputs without an outage, 48% had a loading above 1 (at most 1.2% on an old day). The model opens such a branch without any other cause, so one line outage would mean at least two. The unit at bus 61 took the place of that at bus 66. The largest loading of the base cases is now 0.64 to 0.81, and none of 4,800 sampled inputs has a loading above 1 before an outage. The description says that the rule for a change should have named this case as well. Base cases, margins, and predictions were known for both choices when the change was made, but no risk of a new hour. The first choice runs as a third part, as information only.
- The script and its second calculation were committed with their SHA-256 values to a separate git history on December 14, 2026, at 13:16 CST. The test started at 14:17 CST. Its first start computed and stored the predictions of all 288 new hours without a cascade run and stopped. Before the runs, the job that ran the test checked that these predictions have the SHA-256 of those computed before the script was stored, and they have. The second start, at 14:21 CST, read them, made the runs, and printed the outcome, and the second calculation ran right after it.
- The file in this repository is the stored script, with the SHA-256 that the second line of its log gives. The run read the code that it imports from a copy of this repository. In the present repository, five of the imported modules differ from the versions that the run used only in sentences of their descriptions, and `stratified_sampling_one_hour.py` differs by two added lines that silence a warning in functions that this script does not use.

**Setup.**
- *Old hours.* The 192 test hours of the two sections above, a weekday and a weekend day in each of four seasons, with their stored runs.
- *New days, main part.* Four other seasons with a weekday and a weekend day each, 192 hours, with the values of the table below. The hourly load shapes are those of the old seasons, in percent of the daily peak. A weekday peak is relative to the annual peak, and a weekend peak is the weekend factor times the weekday peak. The solar output is the squared cosine of `stress_variables_by_season.py` between sunrise and sunset, with an amplitude relative to the noon output of day 1. The standard deviations are those of the zonal errors of load and solar output. The units out give neither active power nor voltage support.
- *Dispatch and base cases.* The least-cost dispatch of `verified_actions.py`, as for the old hours. It exceeds a post-outage limit at 2 hours of the cold weekday (at most 0.5 MW) and at 8 hours of the hot weekday (at most 4.4 MW). The AC base cases of the main part shed no load, their lowest voltage is 0.943 to 0.945 p.u., and their largest loading is 0.57 to 0.88 of the trip threshold.
- *Second part, days with data centers.* 48 further hours, a weekday and a weekend day with the summer shapes, a weekday peak of 0.90, a weekend factor of 0.92, the solar output and standard deviations of the hot days, and no unit out. Two flat loads of 100 MW each at buses 5 and 94 are added, with a power factor of 0.98 and without a forecast error, a load pattern that the old hours do not have. The two buses were chosen from the dispatch and the AC base cases alone. At all 48 hours, the dispatch keeps every limit, and the base case sheds no load (lowest voltage 0.946 p.u., largest loading 0.89). At 10 of these hours, M_V lies above the largest value of the old hours (up to 182.9% against 167.0% of the load), and 15 of the 48 lie outside the convex hull of the old hours in the logarithms of net load and M_V. This part is reported without a decision.
- *Third part, first choice of units.* The two days of late fall with the units at buses 66 and 59 out, as first set, 48 hours. They enter neither a rule nor a count of the main part.
- *Families and runs.* Those of the old hours: one or two line outages uniform over the branches, the AC model with the stricter rule, and 40,000 runs for each hour and family.
- *Variables.* Net load of a run, with its losses, divided by the nominal load of 4,242 MW, and M_V of the run as in `voltage_margin.py`, from the mean of the five smallest margins over the 177 single branch outages that do not split the network, at the forecast of the hour.
- *Models.* All regressions use the Poisson regression with a log link of `stress_variables_by_season.py`, unchanged, on the single runs of the 192 old hours. The main model is Pr(ENS > threshold | family) = exp(a) (net load)^b (M_V)^c, the form chosen in `voltage_margin.py`, with almost no penalty. It is compared with net load alone, with net load, reserve margin, and U95 (the full model of `stress_variables_by_season.py`) with almost no penalty and with the penalty of that script, with clock time (the mean risk of the eight old days at the same hour of the day), and with one pooled value (the mean risk of the old hours). As information, the main model is also fitted with the penalty of `voltage_margin.py`, and a further model adds the logarithm of the share of first trips. This is the share of the initiating outages of the family after which a further branch lies above its trip threshold in the DC model. The prediction for an hour is the mean over its sampled inputs, which its runs use later. No run of a new hour enters a fit.
- *Cases.* For both families, losses above 100 MWh with a factor of 1.5, above the second threshold with a factor of 2, and, as information, above 500 MWh with a factor of 2. The second threshold is the one among 100, 150, ..., 4,000 MWh at which the median risk of the old hours is nearest to 1e-3 on a logarithmic scale, 350 MWh after one outage and 950 MWh after two. A case is an hour and a family, so the main part has 384 cases. A case lies within the factor if neither the ratio of the direct risk to the prediction nor its inverse exceeds it, and an hour without a failure in its runs counts as outside.
- *Rules set in advance for the main part.* (a) The model carries over to new seasons if at least 90% of the cases at 100 MWh (346) lie within the factor of 1.5, in part from 80% (308) on, and it does not carry over below. (b) The voltage margin adds to net load if the main model has at least 20 cases more within this factor than net load alone, it harms with 20 or more fewer, and it has no clear effect otherwise. The physical variables replace the clock with at least 20 cases more than clock time, clock time predicts better with 20 or more fewer, and otherwise there is no clear difference. (c) The model holds for larger losses if at least 80% of the cases at the second threshold (308) lie within the factor of 2, in part from 50% (192) on, and it does not hold below. The second part gets the same counts without a decision.
- *Differences from the two sections above.* There, each old season is predicted from the other three, and the direct risks of the old hours were known when `voltage_margin.py` chose its model. Here, the models are fitted once on all old hours and predict four other seasons, whose risks no run had computed when the predictions were stored. The main model has the form of the model with M_V of `voltage_margin.py`, but almost no penalty in place of its preset one, one second threshold for each family from all old hours in place of one for each season left out, and a factor of 2 at this threshold in place of 1.5. The main case is losses above 100 MWh over both families, and not the second threshold after two outages. The rules ask for a share of the cases, where the rule of `stress_variables_by_season.py` asked for all 192 hours within the band and that of `voltage_margin.py` for a gain of 20 hours over the better of two models.

| New season | Load shapes | Weekday peak | Weekend factor | Sunrise, sunset, solar amplitude | Standard deviations (load, solar) | Units out (buses) |
|---|---|---|---|---|---|---|
| Cold | winter | 0.95 | 0.94 | 7.0 h, 17.0 h, 0.8 | 0.030, 0.25 | none |
| Early spring | spring and fall | 0.90 | 0.94 | 6.3 h, 17.9 h, 0.8 | 0.035, 0.15 | 65, 25 |
| Hot | summer | 0.99 | 0.90 | 5.0 h, 19.0 h, 1.2 | 0.025, 0.15 | none |
| Late fall | spring and fall | 0.93 | 0.94 | 6.6 h, 17.2 h, 0.7 | 0.030, 0.20 | 61, 59 |

The old seasons with the same load shapes have other weekday peaks (0.98 in winter, 0.92 in spring, 0.96 in summer, and 0.94 in fall), a weekend factor of 0.92, other solar output and standard deviations, and other units out (buses 26 and 80 in spring, 10 and 100 in fall). None of the 192 new hours lies outside the range of the old hours in forecast net load (0.523 to 1.008 of the nominal load) or in M_V (56.9% to 167.0% of the load), and 16 lie outside the convex hull of the old hours in the logarithms of both.

**Result.** By the rules set in advance, the model carries over to new seasons, the voltage margin adds to net load, the physical variables replace the clock, and the model holds for larger losses in part. For losses above 100 MWh, the direct risk lies within a factor of 1.5 of the prediction in 360 of the 384 cases (93.8%), against 335 (87.2%) with net load alone and 313 (81.5%) with clock time, and within a factor of 2 in 378. At the second threshold, it lies within a factor of 2 in 199 cases (51.8%), 7 more than the 192 that "in part" needs. The model with net load, reserve margin, and U95 and almost no penalty lies within the factor in more cases than the main model, 369 at 100 MWh and 213 at the second threshold. With the penalty of `stress_variables_by_season.py`, it has 367 and 189. As information, at 500 MWh the main model lies within a factor of 2 in 221 of the 384 cases (57.6%), against 201 with net load alone, 227 with net load, reserve margin, and U95 and almost no penalty, and 191 with clock time. The table gives the number of cases of the main part within the factor.

| Predictor, main part (192 hours) | 100 MWh, factor 1.5, one outage | 100 MWh, two outages | 100 MWh, both (rules a and b) | Second threshold, factor 2, one outage (350 MWh) | Second threshold, two outages (950 MWh) | Second threshold, both (rule c) |
|---|---|---|---|---|---|---|
| Net load and M_V (main model) | 176 | 184 | 360 | 79 | 120 | 199 |
| The same with the penalty of `voltage_margin.py`, as information | 175 | 182 | 357 | 77 | 114 | 191 |
| Net load alone | 161 | 174 | 335 | 70 | 98 | 168 |
| Net load, reserve margin, and U95, almost no penalty | 182 | 187 | 369 | 79 | 134 | 213 |
| The same with the penalty of `stress_variables_by_season.py` | 181 | 186 | 367 | 83 | 106 | 189 |
| Net load, share of first trips, and M_V, as information | 180 | 184 | 364 | 79 | 119 | 198 |
| Clock time | 149 | 164 | 313 | 72 | 109 | 181 |
| One pooled value | 113 | 117 | 230 | 64 | 50 | 114 |
| Expected for the main model from sampling error alone, if it were exact | 192 | 192 | 384 | 189 | 189 | 378 |

The next table gives, for losses above 100 MWh, the median and the largest factor, the share of the variance of the log risk that the prediction explains, and the comparison of the 95% interval of the direct risk with the band.

| Main part, losses above 100 MWh | One outage | Two outages |
|---|---|---|
| Main model, median and largest factor | 1.16, 4.81 | 1.14, 2.35 |
| Net load alone, the same | 1.24, 5.84 | 1.17, 2.71 |
| Net load, reserve margin, and U95, almost no penalty, the same | 1.14, 4.28 | 1.13, 2.14 |
| Clock time, the same | 1.21, 5.35 | 1.18, 2.56 |
| Share of the variance, main model | 0.75 | 0.80 |
| Share of the variance, net load alone | 0.64 | 0.72 |
| Share of the variance, net load, reserve margin, and U95, almost no penalty | 0.80 | 0.85 |
| Share of the variance, clock time | 0.58 | 0.63 |
| Share of the variance that sampling error makes up | 0.011 | 0.006 |
| Main model, interval wholly inside / wholly outside / undecided | 160 / 10 / 22 | 178 / 5 / 9 |
| Direct risk, smallest to largest (median) | 8.75e-4 to 3.74e-2 (1.03e-2) | 4.65e-3 to 8.02e-2 (2.56e-2) |

The last table gives the cases of the two other parts within the factor, by the same counts but without a decision.

| Part, 96 cases | Main model, 100 MWh, factor 1.5 | Net load alone | Net load, reserve margin, and U95, almost no penalty | Clock time | One pooled value | Main model, second threshold, factor 2 | Net load alone, second threshold |
|---|---|---|---|---|---|---|---|
| Days with data centers (second part) | 78 | 71 | 68 | 55 | 56 | 54 | 37 |
| First choice of units in late fall (third part) | 65 | 82 | 72 | 72 | 78 | 31 | 32 |

**What the numbers show.**
- *Rule (b) for net load alone lies close to its limit.* The main model has 25 cases more than net load alone, and the rule asks for 20. With the failures of every hour drawn anew from a Poisson distribution with the observed number as its mean, the 95% range of this difference is +19 to +33 cases, and that of the difference from clock time +38 to +52. These ranges hold for fixed hours and fixed predictions and are no test of significance.
- *By season.* For losses above 100 MWh, the main model lies within the factor in 95 of the 96 cases of the cold days, 81 of early spring, 94 of the hot days, and 90 of late fall. At the second threshold, these counts are 68, 36, 54, and 41. Without late fall, 270 of 288 cases lie within the factor at 100 MWh (net load alone 252, clock time 231), and 158 of 288 at the second threshold.
- *The misses at 100 MWh exceed sampling error.* If the predictions were exact, all 384 cases would be expected within the factor. In 15 of the 24 misses, the whole 95% interval of the direct risk lies outside the band, and the other 9 are undecided. The relative standard error of a prediction from the training runs is at most 1.1% after one outage and 0.7% after two.
- *Where the misses at 100 MWh lie.* These counts were taken from `stress_variables_new_seasons.dat` after the results were read, and the explanations are not tested. 8 of the 24 misses fall at the four hours with a forecast load below 0.5435 of the annual peak, 2 to 4 h of the early spring weekday and 3 h of the late fall weekday. Below this load, the outage of branch 68-116 disconnects less than 100 MWh (see the section on `stress_variables_by_season.py`), a step that a log-linear model cannot represent, as the description of the script stated before the test. At all 8, the direct risk lies below the prediction, and the largest factor, 4.81, occurs at 3 h of the early spring weekday after one outage, at a load of 0.522. 9 further misses lie in early spring with the direct risk above the prediction, 6 of them at 18 to 20 h of the weekday. The other 7 lie on the cold, hot, and late fall days, all with the direct risk below the prediction.
- *Larger losses.* At the second threshold, 185 of the 384 cases lie outside the factor of 2. In 168 of them, the direct risk lies below the prediction, among them the 51 hours without a failure after one outage, which count as outside. If the predictions were exact, 189 of the 192 hours of each family would be expected within the factor. The median factor is 2.80 after one outage and 1.52 after two.
- *The fits.* The exponent of M_V is negative in all six fits of the main model (-1.192 to -2.855), so the predicted risk falls as the margin grows, and that of net load is positive (+1.581 to +5.389). Over the old hours, the correlation of log M_V with log net load is -0.64.
- *Days with data centers (second part, without a decision).* For losses above 100 MWh, the main model lies within the factor of 1.5 in 78 of the 96 cases (81.2%), fewer than the 90% that rule (a) asks for in the main part. In all 18 misses, the direct risk lies below the prediction. The largest factor, 19.26, occurs at 5 h of the weekend day after one outage, where the direct risk is 1.75e-4. At the second threshold, the main model has 54 of the 96 cases (56.2%).
- *First choice of units (third part, information only).* With the units at buses 66 and 59 out in late fall, the main model lies within the factor of 1.5 at 100 MWh at only 32 and 33 of the 48 hours after one and two outages, 65 of 96 cases (67.7%), fewer than net load alone (82), clock time (72), and one pooled value (78). In all 31 misses, the direct risk lies above the prediction, and the share of the variance of the log risk that the main model explains is negative (-1.58 and -0.84). If these 96 cases took the place of the 96 cases of late fall, the counts without late fall in the line SUMMARY and those of this part would give 335 of 384 cases at 100 MWh (270 + 65), against 334 with net load alone (252 + 82) and 303 with clock time (231 + 72), and 189 at the second threshold (158 + 31). These sums were formed after the results were read. By the rules, the model would then carry over in part, the voltage margin would have no clear effect, the physical variables would still replace the clock, and the model would not hold for larger losses.

**Second calculation with separate code** (stored with the script before the test and run right after it; it is not part of the repository). It was written from the descriptions of this script, of the two scripts above, and of the cascade models. It shares with them only the case file, the stored results, and, for its new runs, the solver of `ac_cascade_model.py`. Its rule, set before the test, asks for equal counts and predictions that agree to a relative difference of 1e-5, the same lines of the outcome in the log, inputs that agree within preset tolerances, and new runs whose four sums of failures lie within 3 standard deviations of their expected values. All four statements hold, so it confirms the results.
- It counted the failures, chose the second thresholds, fitted the regressions with a general optimizer, and predicted every new hour again. All counts of the 1,728 rows of the table are the same, and the predictions agree to a relative difference of at most 2.7e-7. The outcome and the line SUMMARY are the same as in the log.
- It solved the AC base cases of all 288 new hours again with a power flow of its own, with largest differences of 0.04 MW in the losses, 6.3e-9 p.u. in the lowest voltage, and 3.7e-7 in the largest loading. At 12 hours, one of every day, it repeated the dispatch and all 177 margins. The margins are the same for 174 to 177 of the 177 outages, with a largest difference of 1.00 point, and M_V is the same at all 12 hours. Over the 288 hours, the mean net load of the stored sampled inputs differs from that of 20,000 samples of its own by at most 3.0 standard errors (chi-square 261), and the ratio of the standard deviations lies between 0.982 and 1.015.
- It made 2,000 new AC runs for each family at these 12 hours with seeds of its own. After one outage, they had 324 failures above 100 MWh, against 310.3 expected from the stored runs (+0.8 standard deviations), and 60 above 350 MWh, against 55.7 (+0.6). After two outages, they had 783 above 100 MWh, against 749.0 (+1.2), and 106 above 950 MWh, against 91.7 (+1.5). The smallest p-value of a single hour is 0.007, among the 12 hours after two outages at 950 MWh.
- By the times of the files, the predictions were stored at 14:21:19 and the first file of runs at 14:23:56.
- An error inside the AC solver would not be seen in this way.

**Limits, and what the results do not show.**
- The risks are conditional on one or two line outages in an AC model that has not been validated against observed cascades, and they are no rates of real blackouts. M_V comes from the same AC model as the risks.
- The new days are preset and not drawn from a distribution of days, so the shares hold for these days only. They differ from the old days in the level of the load, the solar output, the forecast errors, and the units on maintenance, but they have the same load shapes, and all loads of the main part change in proportion. Net load is therefore a stronger single predictor here than it would be with a regional pattern of the load that changes with the season. Inertia and short-circuit ratios are missing, and the network is the same.
- An outcome in favor of the model does not prove the hypothesis. It shows that these two variables suffice for days of this kind in this model. Net load, reserve margin, and U95 with almost no penalty did better on the main part, so the test does not show that M_V predicts better than the reserve margin and U95. On the days with data centers, the main model had more cases within the factor than that model (78 against 68).
- Three of the four statements of the outcome depend on the change of the units out in late fall (see the third part). The rule of the script for a change of a value did not name the case that led to this change, and the base cases, margins, and predictions for both choices were known when it was made, but no risk of a new hour.
- The 384 cases depend on each other, since the hours of a day and the two families share loads, solar output, and outages. The intervals of the shares in the log treat them as independent and are too narrow, and the rule of 20 cases is a convention without a significance level.
- At the second threshold, about half of the cases lie outside the factor of 2, and in most of these misses the model predicts a risk that is too high.
- A log-linear model cannot represent the step at a forecast load of 0.5435 of the annual peak, where 8 of the 24 misses at 100 MWh lie.

**Computation.** The first start computed the dispatch, the base cases, the margins, the shares of first trips, and the predictions of the 288 new hours in 207 s. The second start made 23,040,000 runs (40,000 for each hour and family) in 15.80 core-hours, with a mean of 1.85 ms for a run with one outage and 3.03 ms with two, and took 3,275 s in all. Both starts had 18 processes, and the log does not say whether other programs used the computer at the same time. The second calculation took 63 s. The log is `logs/ac_model_studies/stress_variables/stress_variables_new_seasons.log`, with both starts. The table `tables/ac_model_studies/stress_variables_new_seasons.dat` holds for every new hour, family, and case of the three parts (1,728 rows) the threshold, the failures and runs, the direct risk with its 95% interval, the predictions of the eight models, the forecast load and net load, the smallest margin and M_V, the shares of first trips for both families, and the largest loading of the base case. It is the file `stress_variables_new_seasons.dat` that the script writes into its folder `--out`.

### The extra cost of a verified limit, predicted by a first-order formula and simulated (`ac_model_studies/preventive_actions/guarantee_cost.py`)

**Question.** A preventive action that a new sample must verify has to be chosen with a margin below the limit, and this margin costs money. Does a first-order formula predict the extra cost within a factor of 1.5? Let c(q = L) be the cost of the least-cost action that meets a limit L on a tail quantity q. The formula is λD, with the slope λ = −dc/dq at the limit and the margin D = W + 2s, where W is the half-width of the confidence bound that the new sample must give and s is the standard error of the search estimate. For a limit on the CVaR, the excess of a preset sequence of eight thresholds is added to D.

**Order of the steps.** The main case, the factor of 1.5, and the rule for the outcome were set before the study. The results of `verified_actions.py` and of the later scripts for day 3 had been read, but no curve and no extra cost had been computed for this day. The script was tested on two hours of day 2 with other seeds and 200,000 inputs, where the ratio of the observed to the predicted extra cost was 1.50 and 1.59. This test changed no setting. The script was stored before its first run on day 3. Nothing in the design was changed afterwards, and a stage that was added after the results had been read is described below.

**Design.**
- Model, inputs, and dispatch are those of `verified_actions.py` for day 3, with the stricter rule. The action has one parameter. The reserve stays at 10%, and the post-outage limits tighten from m = 1.00 (no action) to 0.64 times the trip thresholds. The energy cost c(m) was computed at steps of 0.01.
- At ten settings (steps of 0.04) and twelve hours (0, 2, ..., 22), the tail quantities were estimated with the estimator of `verified_actions_random_accurate_runs.py` from 2,000,000 inputs, which the ten settings share. Their logarithms, fitted so that they do not rise with a tighter limit, were interpolated linearly in m. These curves are the truth of the simulation.
- Main case. The limit is 1e-4 on Pr(ENS > 500 MWh), and W is 20% of the limit. The new sample has the size that gives this half-width with a bound that holds at any stopping time, at the level 0.025/48 for the first attempt. The search sample has the same size, so D is 29.5% of the limit. An hour belongs to the case if its risk is above the limit at m = 1.00 and below half the limit at m = 0.64.
- The whole procedure was simulated 4,000 times at each hour (2,000 times for the CVaR) by resampling the stored inputs. Each repetition estimates the curve from a search sample, chooses the least-cost setting on the grid of 0.01 whose estimate plus margin is at most the limit, and returns it only if an independent new sample verifies the limit. There are up to four attempts, with halved levels and one more standard error in the margin after each rejection.
- The observed extra cost is the mean cost of the returned setting minus the cost at the setting where q equals the limit. For the predicted one, λ is the slope between the settings 0.02 below and 0.02 above this setting. By the preset rule, the formula holds if the ratio of the observed to the predicted extra cost lies within [1/1.5, 1.5] at 80% of the hours or more and for the sum over the hours, and it holds partly if only the sum lies there.

**Result.** By the preset rule, the formula does not hold in the main case. It predicts the extra cost within a factor of 1.5 at 6 of 12 hours, and the observed extra cost, summed over the hours, is 1.79 times the predicted one. The errors are mostly of one sign. The observed cost lies above the prediction at 10 of 12 hours and at no hour more than 20% below it.

| Case | Hours | Ratio of observed to predicted extra cost by hour (median) | Hours within a factor of 1.5 | Ratio of the sums | Observed extra cost, share of the dispatch cost | The same, relative to the cost of the action | By the preset rule |
|---|---|---|---|---|---|---|---|
| Main case, Pr(ENS > 500 MWh) ≤ 1e-4, W of 20% | 12 | 0.81 to 3.75 (1.50) | 6 of 12 | 1.79 | 0.54% | 0.48 | does not hold |
| The same, W of 10% | 12 | 1.23 to 2.73 (1.46) | 8 of 12 | 1.83 | 0.27% | 0.25 | does not hold |
| The same, W of 30% | 12 | 0.88 to 2.80 (1.62) | 5 of 12 | 1.67 | 0.75% | 0.68 | does not hold |
| CVaR at most 0.7 of its value without action, W of 20% | 9 | 0.74 to 5.19 (1.39) | 5 of 9 | 2.05 | 0.82% | 2.42 | does not hold |
| CVaR at most 0.5 of its value without action, W of 20% | 8 | 0.51 to 3.80 (1.41) | 2 of 8 | 1.21 | 1.24% | 1.38 | partly |

- In the main case, the margins for the search error and for the verification (together 29.5% of the limit) cost 0.54% of the dispatch cost of the twelve hours (0.05% to 1.35% by hour), in addition to the action that meets the limit without a margin, which costs 1.11%. Read along the curves, the half-width W alone causes 63% of the cost of the whole margin.
- Two evening hours dominate the sum. The hours 18 and 20 give 46% of the observed extra cost. Without 18 h the ratio of the sums is 1.51, and without both hours it is 1.37.
- At 8 of the 12 hours (8 to 22 h), no dispatch meets all post-outage limits at the setting on the limit. The largest excess is 11 to 29 MW, and its penalty is not part of the cost.
- Hour 12 belongs to the case only through the fitted curve. At m = 0.64 the estimate there is 5.8e-5, above half the limit, and the fitted value is 3.0e-5. Without this hour the outcome is the same (5 of 11 hours, ratio of the sums 1.83).
- The procedure returned an action in 99.9% to 100% of the repetitions of the main case, after 1.01 to 1.16 attempts on average. In no case did a returned action exceed the limit on the curves. With W of 30%, no action was returned in 7% of the repetitions at 20 h, and with the CVaR at 0.5 in 5% at 18 h.
- The linearization is the main cause of the error, and the discrete choice is the second one. Without sampling noise, the margin D costs 1.62 times the prediction (sum over the hours) if it is read along the curves instead of along their tangents. With the margin that each setting has, this value is 1.57, on the grid of 0.01 it is 1.78, and noise and repeated attempts change it to 1.79. At 18 h, for example, the estimated risk falls only from 8.7e-5 to 6.7e-5 between m = 0.80 and 0.72, and the extra cost is 3.75 times the prediction.
- The word "partly" in the last row rests on errors of both signs that cancel in the sum. The hours 0, 6, and 12 (CVaR at 0.7) and 0, 4, 6, and 12 (CVaR at 0.5) were left out by the preset rule, since the CVaR at m = 0.64 is not below half the limit there.

| Hour | Risk without action | m at the limit | Cost of the action at the limit | Predicted extra cost, $/h | Observed extra cost, $/h (share of the dispatch cost) | Ratio | Ratio with D along the curves, without noise |
|---|---|---|---|---|---|---|---|
| 0 | 3.36e-04 | 0.881 | 0.30% | 334 | 270 (0.29%) | 0.81 | 0.82 |
| 2 | 1.86e-04 | 0.957 | 0.07% | 33 | 40 (0.05%) | 1.22 | 1.34 |
| 4 | 1.03e-04 | 0.993 | 0.01% | 73 | 151 (0.19%) | 2.07 | 1.93 |
| 6 | 3.18e-04 | 0.831 | 0.48% | 155 | 240 (0.26%) | 1.54 | 2.86 |
| 8 | 8.11e-04 | 0.810 | 0.82% | 226 | 540 (0.48%) | 2.39 | 2.03 |
| 10 | 9.44e-04 | 0.767 | 1.54% | 380 | 350 (0.32%) | 0.92 | 0.87 |
| 12 | 1.26e-03 | 0.799 | 1.09% | 260 | 338 (0.34%) | 1.30 | 1.23 |
| 14 | 8.93e-04 | 0.782 | 1.39% | 454 | 570 (0.52%) | 1.25 | 1.16 |
| 16 | 4.38e-03 | 0.811 | 1.35% | 262 | 380 (0.30%) | 1.45 | 1.40 |
| 18 | 3.08e-03 | 0.813 | 1.56% | 490 | 1841 (1.35%) | 3.75 | 3.02 |
| 20 | 3.00e-03 | 0.800 | 1.69% | 666 | 1401 (1.03%) | 2.10 | 1.66 |
| 22 | 2.18e-03 | 0.771 | 1.81% | 566 | 874 (0.68%) | 1.54 | 1.44 |

**Stage added after the results had been read** (`--stage resample`, no new run of a cascade model).
- The stored inputs were resampled 200 times. In the main case, the ratio of the sums then lies between 1.22 and 2.07 (95% of the resamples), and the rule gives "does not hold" in 79%, "partly" in 18.5%, and "holds" in 2.5% of them. These resamples are drawn around the stored curves, which contain sampling error themselves, so they cannot separate a failure of the formula from noise. The new curves described below address this question.
- The observed extra cost was also compared with c(q = L − D) − c(q = L), the cost of the same margin read along the curves. In the main case it lies within a factor of 1.5 of this value at 11 of 12 hours (0.54 at 6 h), and the ratio of the sums is 1.11. With W of 10% and 30%, these numbers are 9 and 10 of 12 hours and 1.36 and 0.96. In the main case, the margin D is thus about right, and the slope at the limit is the weak part of the formula. This comparison was not set in advance.
- The outcome does not depend on the distance over which the slope is taken. With 0.005 to 0.08 on each side of the limit in place of 0.02, the formula does not hold in the main case either (4 to 8 of 12 hours within the factor, ratio of the sums 1.73 to 1.81).

**Second calculation with separate code and new curves** (after the results had been read; it is not part of the repository).
- Separate code gave the values of the first table from the stored runs, and a separate linear program gave the same dispatch costs at 16 hours and settings.
- The curves were estimated again from 1.89 million new AC runs. The pairs of outages that had failed in the stored runs were simulated directly (1,437,030 runs), the other pairs with 457,684 runs, and the small part of single outages and of no outage was taken from the stored runs. The standard error of the risk at the limit is then about 2% to 4% in place of 7% to 11%. The sums of the risks over the hours agree with the stored ones within 5% for m = 0.92 to 0.72.
- With the new curves, the formula again fails the preset rule in the main case, but the deviation is smaller. The ratio of the sums is 1.46 to 1.58 in place of 1.79, 5 to 8 of 11 hours lie within the factor of 1.5, and the extra cost is 0.39% to 0.44% of the dispatch cost in place of 0.54%. The ranges cover two distances of the settings (0.04 and 0.02) and three estimates for the other pairs. Hour 4 leaves the case, since its risk without action is 9.7e-5 to 9.9e-5.
- In 200 resamples of the new inputs, the rule gives "does not hold" in 58.5% and "partly" in 41.5% of them, and never "holds". With W of 10%, the new curves give "partly" (ratio of the sums 1.26 to 1.46), so the statement in the second row of the first table is not confirmed. With W of 30%, the ratio lies at the border (1.50 to 1.58).
- Both calculations together show that the first-order formula underestimates the extra cost over the hours of this day by a factor of about 1.5 to 1.8.

**Computation.** 2.4e8 scored inputs and 779,123 AC runs took 5.6 core-hours, and the archived run took 29 min with 14 processes on a shared machine. A second call reproduced the analysis from the stored runs line by line. Another calculation of the main case with separate code gave the same predictions, and its simulated costs agree within 1.8 standard errors at every hour. At m = 1.00, the estimated risks agree with the direct ones of `verified_actions.py` (0.996 of their sum over the twelve hours, standard error 0.009).

**Limits.**
- Both sides of the comparison use the same curves. The study tests the linearization, the discrete choice, the noise of the search and of the verification, and the repeated attempts. It does not test the curves, and an error of the AC model or of the fast model would change both sides.
- In an application, the slope would come from noisy estimates of the search, which is a further source of error that is not included here.
- The standard error of the risk at the limit is 7% to 11% by hour, and the slopes come from settings that are 0.04 apart. The ratio at a single hour is therefore uncertain (for 18 h, 0.93 to 4.97 in 95% of the resamples).
- One family of actions with one parameter, one day, one system, and one level of the risk were studied. Other actions, such as a larger reserve, can change both the cost and its slope.
- The half-widths are normal approximations with the variance of the sample. No allowance is made for failures below the level of the score, and losses below 500 MWh, which enter the CVaR where it is small, have not been compared with direct runs.
- The cost is energy cost, without start-up and no-load costs. The models are preliminary and have not been validated against observed cascades, and half of their inputs start with an outage, so every risk is one within this model.

The log is `logs/ac_model_studies/preventive_actions/guarantee_cost.log`, and the values by case and hour are in `tables/ac_model_studies/day_ac_guarantee_cost.dat`.

### Error level of the anytime-valid bound on estimates from the AC model (`ac_model_studies/error_bounds/bound_coverage.py`)

**Question.** Panel (e) and the sections on the declared variance below test the anytime-valid sequence on synthetic repetitions only. Does its upper bound keep the same error level on estimates of the cascade risk from random AC runs, with every rule of the method unchanged?

**Order of the steps.** The results of the multifidelity studies of both days had been read, among them the single failures that hold most of the second moment at a few hours. The block size was then set from the mean and the second moment of the stored values alone. The script, with the rule for the outcome, was stored after a test on two synthetic populations and before any sequence was run on the stored runs. The main test was not changed after its run. A further stage was written after its results had been read (stored before the first run of this stage), and it is described separately below. Once this stage had run, only its printed lines on the share of p that is rarely met were extended, and a repeated run with the same seeds gave the same results.

**Setup.**
- **Populations.** At each of 47 hours (23 of day 3 and 24 of day 4), the 3,000,000 stored inputs of the multifidelity estimator are the population. An input counts 1/r if it was sent to the AC model and failed, and 0 otherwise. One repetition is the mean over a block of 240,000 inputs, drawn with replacement, and the true value p is the mean over all stored inputs.
- **Two estimators.** B, the main one, uses only the inputs with a score above the level that 2% of the inputs exceed, so its p is the risk above the level. A uses all inputs and is unbiased for the risk. Both use the same draws. They are the same at 43 hours. At 12, 13, and 17 h of day 3 and at 9 h of day 4, one stored failure lies below the level.
- **Block size.** With 240,000 inputs at all hours and for both estimators, the median relative variance of one repetition of B is 0.0947, close to the 0.0953 of panel (e). It lies between 0.026 and 0.45 at single hours, and for A it goes up to 2.45. One repetition stands for 333 AC runs with B and 870 with A (medians over the hours).
- **Method.** The rules are those of `variance_safeguard.py` with the variance of a preliminary sample. Each sequence has its own preliminary sample of 20 repetitions, whose relative variance is raised 1.878 times, and up to 400 repetitions with an evaluation after each one, at δ = 5% and with the variance safeguard. An error is an upper bound below p after any repetition, and its nominal level is 1.25%. On the sequences of panel (e), the functions of the script reproduce the stored tables byte for byte.
- **Rule for the outcome, set in advance.** The bound keeps its level if the pooled share of errors is at most 1.25% and no hour lies significantly above it (one-sided exact test at level 0.05/47). It mostly keeps its level if only the first condition holds, and otherwise it does not keep it.

**Result.** By this rule, the bound keeps its level for B on the stored runs. For A it mostly keeps its level, with two hours above it, and it fails clearly at one of them. A harder test that was added afterwards (last table of this section) found two hours above the nominal level for B and ten for A, and a larger number of sequences shows a third hour for B (see the second calculation below).

| 10,000 sequences at each of 47 hours | B, inputs above the level (main) | A, all inputs | Synthetic repetitions of panel (e) |
|---|---|---|---|
| Upper bound below p after any repetition (nominal 1.25%) | 0.25% [0.24, 0.27] | 0.67% [0.65, 0.70] | 0.35% [0.14, 0.72] |
| Interval of this share over resampled hours | [0.22, 0.31] | [0.24, 1.45] | |
| Hours significantly above 1.25% | 0 of 47 | 2 of 47 | |
| Largest share at one hour | 1.21% [1.01, 1.44] (7 h of day 4) | 17.59% [16.85, 18.35] (9 h of day 4) | |
| Sequences without a bound at the end, all with an emptied set | 0.93%, at most 6.5% at one hour | 1.58%, at most 20.3% at one hour | 0.90% |
| Relative half-width after 400 repetitions, median (range over the hours) | 7.6% (3.9% to 16.8%) | 7.6% (3.9% to 45.1%) | 7.6% |
| Nonsequential Student-t bound below p after any repetition | 32.8% [32.6, 32.9] | 34.9% [34.8, 35.1] | 29.95% |

- The two hours of A above the nominal level are 17 h of day 3 (2.01% [1.74, 2.30]) and 9 h of day 4. At 9 h of day 4, one failure with r = 0.0032 holds 44% of p and 99% of the second moment, and this hour has 1,759 of the 3,167 errors of A.
- The share of errors of the nonsequential bound lies between 27.0% and 50.3% at single hours for B and reaches 83.4% for A.
- The safeguard changes little. Without it, the errors are 0.27% for B and 0.76% for A. If a sequence stops at a relative half-width of 20%, as in panel (e), the bound is below p in 0.01% (B) and 0.26% (A) of the sequences.
- As information, the same test on the stored inputs of the verified actions of day 3 (24 hours, limit 500 MWh, inputs above the level with r of at least 0.1) gave 0.21% [0.19, 0.23] errors, with at most 0.31% at one hour.

**Where the errors come from.** They rise where a single contribution holds at least half of the second moment. The five hours of B with such a contribution are also the five hours with the most errors.

| Share of the second moment in the largest single contribution | Below 25% | 25% to 50% | At least 50% |
|---|---|---|---|
| B, hours and errors | 36 hours, 0.21% [0.20, 0.23] | 6 hours, 0.22% [0.19, 0.26] | 5 hours, 0.61% [0.54, 0.68] |
| A, hours and errors | 34 hours, 0.21% [0.20, 0.23] | 4 hours, 0.21% [0.17, 0.26] | 9 hours, 2.63% [2.53, 2.74] |

- The weak point is the preliminary sample. It misses a given stored failure with probability 0.20. If it misses the largest contribution, the errors are 0.58% for B and 2.69% for A, against 0.17% and 0.16% otherwise. The preliminary sample declares less than the true variance in 6.6% of the sequences of B and 7.6% of those of A, and these sequences have errors in 2.60% and 7.87% of the cases, against 0.09% and 0.08% for the others.
- The share of p that 400 repetitions are unlikely to meet is zero at every hour here and explains none of these errors. All stored inputs are drawn with the same probability, and 400 repetitions draw each of them 32 times on average.

**True variance in place of that of the preliminary sample (added after the results had been read).** On the same sequences and without the safeguard, the errors are 0.88% [0.85, 0.91] for B and 0.84% [0.81, 0.86] for A, and no hour has more than 1.22%. The errors of A above the nominal level therefore come from the variance of the preliminary sample and not from the sequence.

**A harder test, with the failures of the direct runs (added after the results had been read).** The stored sample can hold a failure with a low r far more or far less often than the model. At 9 h of day 4, one such failure makes the stored estimate of A 2.07 times the direct one. The failures of the 1,000,000 direct runs of each hour were met without regard to the score. In a second set of 47 populations, each of them stands for one in 1,000,000 inputs and has the value 1/r with probability r, so the rare large values have their natural frequency as far as the direct runs show it. The method, the block size, and the definitions are the same. By the same rule, the bound now only mostly keeps its level, also for B.

| 5,000 sequences at each of 47 hours | B, inputs above the level | A, all inputs |
|---|---|---|
| Upper bound below p after any repetition (nominal 1.25%) | 0.63% [0.60, 0.67] | 1.01% [0.97, 1.05] |
| Interval of this share over resampled hours | [0.42, 0.90] | [0.66, 1.44] |
| Hours significantly above 1.25% | 2 of 47 (16 h of day 3, 13 h of day 4) | 10 of 47 |
| Largest share at one hour | 4.52% [3.96, 5.13] (13 h of day 4) | 8.22% [7.47, 9.02] (13 h of day 4) |
| Sequences without a bound at the end | 1.58%, at most 8.1% at one hour | 2.11%, at most 8.1% at one hour |
| Relative half-width after 400 repetitions, median (range over the hours) | 7.4% (3.9% to 13.9%) | 7.4% (3.9% to 17.6%) |
| Preliminary samples that declare less than the true variance | 18.9% | 25.7% |
| Share of p that 400 repetitions are unlikely to meet, all hours (largest at one hour) | 0.11% (2.5%) | 0.28% (4.1%) |
| Nonsequential Student-t bound below p after any repetition | 37.3% [37.1, 37.5] | 40.0% [39.8, 40.2] |

- The main test is thus too favorable for B at single hours. At 16 h of day 3 (4.24% [3.70, 4.84] errors), 5 of 105 direct failures have an r between 0.011 and 0.017, and at 13 h of day 4, 7 of 120 have an r between 0.006 and 0.008. The 3,000,000 stored inputs of these hours were expected to meet 0.22 and 0.15 such failures and met none (calculated from the stored scores).
- The errors follow the share of p that is rarely met. The rank correlation over the hours between the errors and the expected share of p that 400 repetitions do not meet is 0.82 for B and 0.88 for A. This share is largest at 13 h of day 4 (2.9% for B and 3.9% for A), where the errors are largest too.
- Again the preliminary sample is the cause. At the two hours of B above the nominal level, the 5 and 7 failures with an r below 0.02 hold 5% and 6% of p but 70% and 76% of the second moment, and a preliminary sample meets none of them with probability 0.70 and 0.79 (calculated). In the simulation, 65% and 78% of the preliminary samples declare less than the true variance. Over all hours, such sequences have errors in 3.02% of the cases and the others in 0.08%.
- The largest single contribution holds only 19.0% and 12.5% of the second moment at these two hours. Its share alone therefore does not show where the bound fails.
- If a sequence stops at a relative half-width of 20%, the bound is below p in 0.01% (B) and 0.02% (A) of the sequences.

**Separate calculation.** Other code with other seeds, which follows only the candidate next to p and leaves out the safeguard, gave 0.28% errors for B and 0.75% for A on the stored runs and 0.66% and 1.09% on the failures of the direct runs (10,000 sequences at each hour). The script without the safeguard gives 0.27%, 0.76%, 0.67%, and 1.06%. With the true variance, the separate code found at most 1.26% errors at one hour in either set. An error is counted once the bound falls below the first candidate above p, 1.0024 p, so all shares are slightly too high. Tested at p itself, they are 0.22% and 0.70% on the stored runs. This code is not part of the repository.

**Second calculation with separate code** (after all results had been read; it is not part of the repository).
- Separate code for the whole method, with the safeguard and with new random numbers, gave 0.25% errors for B and 0.72% for A on the stored runs, and 0.67% and 1.06% on the failures of the direct runs. With the true variance it gave 0.92% and 0.87% on the stored runs, at most 1.33% at one hour, and no hour significantly above 1.25%.
- The number of hours above the nominal level in the harder test depends on the number of sequences. With 5,000 sequences, only a share of at least 1.78% is significant. With 40,000 sequences, 18 h of day 3 is a third hour for B (1.83% [1.70, 1.97]), next to 16 h of day 3 (4.10%) and 13 h of day 4 (4.36%), and at least 11 hours lie above the level for A.
- In the main test, B has no margin at 7 h of day 4, with 1.23% [1.12, 1.34] errors in 40,000 sequences.
- The block size matters. With blocks of 60,000 inputs, B only mostly keeps its level (0.44% pooled, 3 of 47 hours above it, up to 3.33%), and A does not keep it (2.04% pooled, 65% at 9 h of day 4).
- The nonsequential bound has a nominal level of 2.5% at one number of repetitions set in advance, and the anytime-valid bound has 1.25% at any number. Read once, the nonsequential bound of B has 2.9% errors at 400 repetitions. With a nominal level of 1.25% and reading after every repetition, it has 22.5%.
- A sequence whose set is emptied gives no bound and does not count as an error. Errors and emptied sets together make up 1.13% of the sequences of B in the main test (7.4% at 7 h of day 4) and 2.15% in the harder test (10.8% at 16 h of day 3).
- 400 repetitions stand for about 133,000 AC runs and 96 million inputs at one hour, more than the stored sample holds, so the sequences are resampled and no new AC runs.

**Limits.**
- Both sets of populations are finite samples, and p is their mean and not the risk in the model. Failures that the stored inputs did not meet are absent from the first set, and failures rarer than about one in 1,000,000 inputs from the second.
- The results hold for blocks of 240,000 inputs, a preliminary sample of 20 blocks, and up to 400 repetitions. With smaller blocks, a preliminary sample misses the important failures more often (see the second calculation above).
- A bound for B covers the risk above the level only. The share of the failures below the level must be declared or estimated separately (see the sections on the level and on the verification from the inputs with a high score).
- The nominal level is that of one bound at one hour. The smaller levels of a joint statement over 24 hours were not tested.
- The level of 2% had been chosen from the runs of day 3. The hours belong to two days of one network and one outage model, and they depend on each other. Both cascade models are preliminary and have not been validated against observed cascades.

The main test took 1,186 s and the added stage 475 s, with 8 processes on a shared machine. The log of both is `logs/ac_model_studies/error_bounds/bound_coverage.log`, and the table of the main test by hour is `tables/ac_model_studies/day_ac_coverage.dat`.

### The same bound with a floor on the selection probability (`ac_model_studies/error_bounds/bound_coverage_floor.py`)

**Question.** In the harder test of the previous section, the bound with the raised variance of a preliminary sample lies below the true value too often at two or three hours, since preliminary samples miss failures that are sent to the AC model with a selection probability r below 0.02. A floor on r limits the weight 1/r of such failures. Does the bound keep its level at every hour with a floor of 0.05 on r for the inputs above the level of the score, and how many AC runs does the floor add?

**Order of the steps.** The script and its rule were written after the results of the previous section had been read. They were stored before any sequence with a floor was run on these populations. Only a short test of the code on one synthetic population came before that moment. The floor of 0.05 is no new choice, since `random_accurate_runs_one_hour.py`, run on December 11, 2026, used the same probability outside its margin. Nothing was changed after the run. The test uses the same failures that had shown the problem, so it can show that the floor removes this cause, and it is no test on new data.

**Setup.** The populations are those of the harder test, the failures of the 1,000,000 direct runs of each of the 47 hours that lie above the level (estimator B). With the floor f, a failure has the value 1/r′ with the probability r′ = max(r, f). The method, the block of 240,000 inputs, the preliminary sample of 20 repetitions with the factor 1.878, the 400 repetitions, the nominal level of 1.25%, and the rule for the outcome are those of the previous section, now with 10,000 sequences at each hour.

**Result.** By the rule, the bound keeps its level with the floor of 0.05.

| 10,000 sequences at each of 47 hours | Floor 0.05 (main test) | Floor 0.10 (as information) | No floor, previous section (5,000 sequences) |
|---|---|---|---|
| Upper bound below p after any repetition (nominal 1.25%) | 0.26% [0.24, 0.27] | 0.21% [0.20, 0.23] | 0.63% [0.60, 0.67] |
| Interval of this share over resampled hours | [0.24, 0.28] | [0.20, 0.23] | [0.42, 0.90] |
| Hours significantly above 1.25% | 0 of 47 | 0 of 47 | 2 of 47 |
| Largest share at one hour | 0.48% [0.35, 0.64] (16 h of day 3) | 0.32% | 4.52% [3.96, 5.13] (13 h of day 4) |
| Sequences without a bound at the end | 0.88%, at most 2.03% at one hour | 0.64%, at most 0.94% | 1.58%, at most 8.1% |
| Relative half-width after 400 repetitions, median (range over the hours) | 7.3% (3.7% to 12.9%) | 6.9% (3.7% to 11.7%) | 7.4% (3.9% to 13.9%) |
| Nonsequential Student-t bound below p after any repetition | 33.6% [33.4, 33.7] | 30.9% [30.8, 31.0] | 37.3% [37.1, 37.5] |
| Preliminary samples that declare less than the true variance | 7.6% | 5.3% | 18.9% |
| Failures above the level with r below the floor (of 5,622) | 128, at 36 hours | 256, at 42 hours | |
| AC runs for a 10% CoV at each hour, day 3 and day 4 | 101,900 and 111,400 | 125,100 and 137,300 | 102,100 and 111,300 |
| Gain over direct Monte Carlo with the training runs, day 3, day 4, and both days | 82.4, 87.7, 122.0 | 75.8, 80.1, 108.0 | 82.3, 87.7, 122.0 |

- At the three hours that lay above the level without a floor, the errors are 0.48% (16 h of day 3), 0.23% (18 h of day 3), and 0.20% (13 h of day 4).
- With the floor of 0.05, the AC runs for a 10% CoV change by less than 1% if they are summed over a day. More inputs go to the AC model (1.79 instead of 1.41 of every 1,000), but the variance falls by as much. This does not hold at every hour. The ratio lies between 0.54 (13 h of day 4) and 2.74 (15 h of day 3) and above 1 at 33 of the 47 hours (from the second calculation described below). With the floor of 0.10, the runs of a day rise by 23%.
- In the sequences themselves, which draw the same inputs with and without the floor, the floor of 0.05 takes 1.27 times the AC runs. Up to a relative half-width of 20%, with the preliminary sample included, it takes 1.10 times as many.
- If a sequence stops at a relative half-width of 20%, the bound is below p in fewer than 0.01% of the sequences with either floor. Without the safeguard, the errors are 0.27% and 0.22%.

**Second calculation with separate code** (after all results had been read; it is not part of the repository).
- Separate code with other random numbers gave 0.26% [0.25, 0.27] errors with the floor of 0.05 in 1,175,000 sequences, at most 0.45% [0.37, 0.54] at one hour (16 h of day 3), and no hour above 1.25%. The AC runs for a 10% CoV were 0.998 (day 3) and 1.001 (day 4) times those without a floor, and 0.999 [0.95, 1.04] times for both days.
- Without a floor, it gave 4.50% at 13 h of day 4, 4.04% at 16 h of day 3, and 1.86% at 18 h of day 3. All 4,163 errors at these three hours came from preliminary samples that met no failure with r below 0.02. These failures hold most of the second moment at the first two hours and 44% at the third.
- With blocks made smaller at each hour, so that a block with the floor takes as many AC runs as one without it, the errors are 0.27% and at most 0.50% at one hour. The relative half-width after 400 repetitions is then 8.7% instead of 7.3%.
- As a test on other failures, 2,256 failures of the second direct reference of day 4 were scored and used in the same way (`stratified_design_second_reference.py`). The errors are 0.58% without a floor, with 4.34% at 13 h and 1.89% at 19 h, and 0.25% with it, with at most 0.46% at one hour. No such test was made for day 3.
- With blocks of 60,000 inputs and the floor, the errors are 0.35% and at most 0.97% at one hour.

**Limits.** Those of the previous section. The floor was tested on the failures that had shown the problem, apart from the test on other failures of day 4 above. The bound covers the risk above the level only, and 44 of the 5,666 direct failures of both days lie below it. The nominal level is that of one bound at one hour, and failures rarer than about one in 1,000,000 inputs are absent. The numbers of AC runs are expected values from the stored runs, and no new AC run was made. The gains in the table are those of the estimates and not of a verified bound, whose preliminary samples alone would stand for about 4.0e5 AC runs over both days.

The run took 1,899 s with 10 processes on a shared machine. The log is `logs/ac_model_studies/error_bounds/bound_coverage_floor.log`, and the table by hour is `tables/ac_model_studies/day_ac_coverage_floor.dat`.

### A score trained on an eighth as many AC runs, tested on two further days (`ac_model_studies/risk_estimation/random_accurate_runs_small_set.py`)

**Questions.** (1) On days 3 and 4, the estimator with one level of the score needed 82.3 and 87.7 times fewer AC runs than direct Monte Carlo, and more than half of the AC runs counted there were the 163,822 training runs. Does a score trained on about 20,000 AC runs give a ratio above 100, training runs included, on days without any earlier run? (2) Does the bound with the raised variance of a preliminary sample and the floor of 0.05 on the selection probability keep its level on new days? Its test in the previous section used the failures that had shown the problem.

**Order of the steps.** The script with the rules for both outcomes was stored first and the classifier shortly afterwards, both before the first run on day 5 or day 6. All results for days 1 to 4 were known. The size of the training set was chosen in a trial on days 3 and 4 with random parts of the earlier training runs, in which 5,000 to 40,000 runs gave about the same ratio.

**Setup.**
- The fast model, its features, the settings of the classifier, the rule for r, and the level (the score that 2% of the inputs exceed) are those of the sections on days 3 and 4. The 20,935 training runs are new runs on days 1 and 2. They are an eighth as many as before and not a part of the earlier ones.
- Days 5 and 6 use the winter and summer weekend load shapes of the IEEE Reliability Test System, scaled to the peak of the other days, and the solar output of days 2 and 3. Every hour has 1,000,000 direct runs and 3,000,000 inputs of the multifidelity estimator.
- By the rule of the earlier days, 45 of the 48 hours are compared. At 2 h of day 5 and at 10 h and 14 h of day 6, the risk at the chosen threshold was below 5e-5.

**Result 1.** By the rule set in advance, the estimator with one level lies above a hundredfold on both days.

| Ratio of direct Monte Carlo to the AC runs for a 10% CoV at each hour, with the training runs | Day 5 | Day 6 | Both days |
|---|---|---|---|
| Estimator without bias | 57.1 [50.4, 64.6] | 61.2 [55.1, 67.7] | 60.8 [55.9, 66.0] |
| One level of the score | 144.6 [133.6, 157.4] | 152.4 [141.1, 165.0] | 159.3 [150.1, 169.4] |
| Failures of the direct runs below the level | 15 of 2,632, 0.57% [0.32, 0.94] | 11 of 2,482, 0.44% [0.22, 0.79] | 26 of 5,114 |
| Earlier score (163,822 training runs), without bias | 44.1 [40.3, 48.4] | 42.8 [39.5, 46.9] | 51.4 [47.9, 55.5] |
| Earlier score, one level | 80.9 [77.3, 85.9] | 79.9 [76.1, 85.1] | 112.8 [108.3, 118.8] |
| Against direct runs with an initiating outage only, without bias and with one level | 28.6 and 72.3 | 30.6 and 76.2 | |
| Ratio of processor times, one level, with the training | 2.69 | 2.14 | |

- The sum of the unbiased hourly estimates is 1.033 [0.978, 1.098] (day 5) and 0.946 [0.893, 1.004] (day 6) times the sum of the direct estimates.
- On the day itself, the smaller training set does not give a better score. The total number of AC runs falls, since the training takes fewer runs.

**Result 2.** By the rule, the bound keeps its level at the 45 hours. In 10,000 sequences at each hour, resampled from the failures of the direct runs above the level, the upper bound lies below the true value after any of 400 repetitions in 0.27% of the sequences (nominal 1.25%), at most in 0.58% at one hour, and at no hour significantly above 1.25%. A classical bound evaluated after every repetition is too low in 34.8% of them (nominal 2.5%).

**Second calculation with separate code** (after all results had been read; it is not part of the repository).
- Separate code gave the same numbers from the stored runs. It also made 34.4 million new direct runs at the 45 hours. From these alone, the ratios are 45.1 [37.7, 54.2] (day 5) and 58.4 [51.0, 66.8] (day 6) without bias and 137.9 [123.7, 153.7] and 156.1 [143.2, 171.1] with one level. The share of the failures below the level is 0.99% [0.61, 1.53] and 0.69% [0.37, 1.18].
- From both samples together, the ratios are 51.6 [46.5, 57.2] and 59.5 [54.8, 64.5] without bias and 141.1 [132.6, 150.5] and 152.8 [144.5, 162.2] with one level, and the shares are 0.75% and 0.55%. These are the better values, since the ratio without bias of day 5 in the table is probably too high (the two samples differ with p = 0.035).
- With every cascade counted instead of every input, the ratios are 49 and 53 without bias and 107 and 115 with one level.
- The ratio of processor times depends on the conditions of the timing. It lies between 2.1 and 2.7.
- The bound failed in 0.25% of 1,800,000 new sequences, at most in 0.43% at one hour. Evaluated exactly at the true value instead of the next candidate above it, the share is 0.19%. In 0.8% of the sequences, the safeguard left no bound, which does not count as an error.

**Limits.**
- The days are not entirely new conditions. Fourteen of the 45 hours have the load, solar output, and dispatch of an hour of days 1 to 4, six of them of the training days (five and two if only the same hour of the day is compared), and every hourly net load lies within the range of the training days. The network, the outage model, and the kind of dispatch are the same.
- The ratios are estimates from the failures of direct runs, at a 10% CoV of each hourly estimate, against direct Monte Carlo in which half of the inputs have no outage. With one level, the estimate leaves out the failures below it. The share is below 1% for each day, but about 5.5% at 19 h of day 6 (12 of 218 failures of both samples). Without the training runs, the ratio with one level is below 100 at 7 of the 45 hours (both samples).
- The trial that set the size of the training set, the settings of the classifier, and the level of 2% used earlier runs that are not counted here.
- The bound concerns the risk above the level. For the total risk it must be divided by 1 − χ with a declared share χ. Without this step, it would lie below the total risk in up to 13% of the sequences at one hour. The sequences are resampled from stored failures, and no real sequence of randomly chosen AC runs was made. With the new score, the bound stays near its nominal level on these days also without the floor, so the days do not show that the floor is needed.
- With the floor, the AC runs for a 10% CoV are 1.035 times those without it over both days (0.76 to 2.02 times at single hours). These ratios leave out the preliminary samples. With the preliminary sample of 20 repetitions at each hour, the ratio with one level falls to about 61.
- The result does not cover other test systems or a design that follows the failure region across the hours (see the sections on `random_accurate_runs_adaptive.py` and `warm_start_ac.py`).

The stages took 257 s (training, 24 processes), 4,297 s (both days, 26 processes), and 540 s (bound, 26 processes) on a shared machine. The log is `logs/ac_model_studies/risk_estimation/random_accurate_runs_small_set.log`, and the tables by hour are `tables/ac_model_studies/day56_ac_routing_small.dat` and `tables/ac_model_studies/day56_ac_coverage_floor.dat`.

### Random accurate runs that learn during the day, tested on two new days (`ac_model_studies/risk_estimation/random_accurate_runs_adaptive.py`)

**Question.** With a score trained on 20,935 AC runs, the unbiased multifidelity estimator needed an estimated 51.6 and 59.5 times fewer AC runs than direct Monte Carlo on days 5 and 6, training runs included. These numbers count the AC runs that a 10% CoV needs, as if the number of inputs were known in advance. Here, the estimator also learns from the AC runs that it has made at the earlier hours of the same day and sets its own number of inputs, and every AC run that it makes is counted. Does it need more than a hundred times fewer AC runs than direct Monte Carlo at the same accuracy, without a bias?

**Order of the steps.** The script, with its settings and its rules for the outcome, was stored before any dispatch, run, or score of day 7 or 8 was computed. All results for days 1 to 6 had been read, and the settings were chosen on days 3 to 6 from the stored runs of the earlier studies. A review of the script, simulated tests of its intervals, and a second calculation with separate code, all on days 3 to 6, came first. In these tests, the usual 2.5% and 97.5% points of the resamples contained the true main result in only 67% of the cases, so another rule for the intervals was set. A run that checks the code (stage `practice`) over days 3 and 4 was interrupted after 15 and 16 hours of the day and was not finished.

**Setup.**
- *Learning.* The AC model, the least-cost dispatch, the fast model, and the first classifier are those of the section on days 5 and 6. One pass over the 24 hours of a day is called a chain. At every hour after the first one, the classifier is fitted again with the 20,935 training runs and the AC runs that the chain has made at the earlier hours. Factors for the initiating outages and for the branches compare the failures met so far with the failures that the score had predicted. The selection probability r follows from the score and the factors and is at least 5e-4 for inputs with an outage and 2.5e-4 for the others. The chain sets the number of inputs of an hour from its own failures, with the aim of a 10% CoV.
- *No bias.* The inputs of an hour are divided into 16 parts with preset weights. The classifier, the factors, and the number of inputs of a part depend only on earlier parts and hours. Given these, the mean of every part has the risk as its expected value, and so has the weighted sum, whatever the chain has learned.
- *New days.* Day 7 has the spring/fall weekend load profile of the IEEE Reliability Test System times 0.935 and the solar output of day 1. Day 8 has the summer weekday profile of day 3 times 0.94 and 60% of the solar output of day 1.
- *Runs.* Every hour has 2,000,000 direct runs, and every day has 4 chains with random numbers of their own. The threshold of an hour is the one among 500, 750, ..., 4,000 MWh whose risk is nearest to 1e-4, and hours with a risk below 5e-5 at this threshold are left out, as in the earlier studies.
- *Main result.* The mean squared error of a chain at each hour is calculated from the failures of the direct runs. The numbers of direct runs that would give the same errors are added over the hours and divided by all AC runs that a chain made, with one run for the base case of every hour and with the training runs.
- *Stricter count.* For a CoV of 10% at every hour, a chain that missed this accuracy is charged with the further runs that it would need and gets no credit where it was more accurate.
- *Comparison.* The count of the earlier studies takes the number of inputs as known in advance, also for a CoV of 10% at every hour. By this count, the chains are compared with two rules that learn nothing during the day. The first score alone uses the first classifier with the new formula for r and without factors. The estimator of the earlier studies uses the same score with r = min(1, max(0.002, 3√p)) for every input, where p is the predicted probability of a failure.
- *Rules for the outcome.* "Yes" if the lower end of the 95% interval is above 100 on both days, "in part" if this holds on one day or if the result itself is above 100 on both days, and "no" otherwise. This rule applies to the main result and to the stricter count, both with the training runs. A third rule compares the AC runs of the first score alone with those of the chains, with the number of inputs known in advance and without the training runs. It gives "yes" if the lower end of the interval of their ratio is above 1 on both days, "in part" if this holds on one day, and "no" otherwise. A bias is found if the sum of the risks over a day differs from that of direct Monte Carlo at the 1% level.

**Result.** By the rules set in advance, all three outcomes are "yes" in this model. The chains need more than a hundred times fewer AC runs than direct Monte Carlo at the same accuracy, also by the stricter count, and fewer than the first score alone. The test for a bias finds no difference from direct Monte Carlo at the 1% level on either day, although the sum over day 7 lies 4.0% above the direct one (p = 0.030).

| Direct runs over the AC runs of a chain, training runs included except where stated | Day 7 | Day 8 | Both days, training runs counted once |
|---|---|---|---|
| Hours, failures of the direct runs | 22, 4,637 | 23, 4,597 | 45, 9,234 |
| Main result, same accuracy at every hour | 185.4 [165.0, 196.5] | 149.6 [130.5, 158.1] | 179.0 [162.1, 185.3] |
| Main result without the training runs | 221.0 [194.7, 236.7] | 172.9 [149.4, 183.6] | 194.4 [175.3, 201.7] |
| Main result with every cascade counted as a run | 160.4 [143.3, 169.7] | 132.5 [115.0, 140.1] | 157.3 [142.3, 162.8] |
| Main result against direct Monte Carlo that leaves out the inputs without an outage | 92.7 [82.5, 98.2] | 74.8 [65.2, 79.0] | 89.5 [81.0, 92.6] |
| Equally many direct runs at every hour, same accuracy of the sum over the day | 145.5 [133.9, 158.0] | 123.8 [110.7, 137.6] | 144.3 [134.4, 153.9] |
| Stricter count, 10% CoV at every hour | 164.1 [148.8, 184.8] | 119.4 [100.5, 150.1] | 146.5 [131.0, 171.3] |
| Stricter count with every cascade counted as a run | 141.6 [128.7, 159.5] | 104.6 [87.9, 131.8] | 127.7 [114.1, 149.3] |
| Number of inputs known in advance, chains | 184.0 [169.6, 200.5] | 135.1 [112.6, 172.0] | 166.4 [148.0, 195.6] |
| Number of inputs known in advance, first score alone | 109.7 [99.4, 121.2] | 89.0 [80.5, 98.5] | 102.4 [95.1, 110.5] |
| Number of inputs known in advance, estimator of the earlier studies | 72.2 [65.2, 79.9] | 54.8 [49.7, 60.6] | 63.9 [59.4, 68.8] |

By the rule on the threshold, 8 and 15 h of day 7 and 23 h of day 8 are left out (85, 79, and 98 direct failures). The rows with every cascade also count the second cascade that a run with a voltage collapse can need for the other collapse rule.
- *Numbers of runs.* A chain made 97,705 to 127,994 AC runs on day 7 and 118,456 to 148,973 on day 8. Direct Monte Carlo would need 24.0 and 23.3 million runs for the same accuracy.
- *Accuracy.* The chains aim at a CoV of 10% at every hour. They reach 7.7% to 15.2% on day 7 and 7.7% to 23.2% on day 8, with more than 10% at 14 of 22 and at 13 of 23 hours. The stricter count adds the runs that are missing there. On day 8, the lower end of its interval is 100.5, so this "yes" is a narrow one.
- *What the learning adds.* By the count of the earlier studies, the new formula for r raises the ratio of both days from 63.9 to 102.4 with the same score, and the learning during the day raises it to 166.4. Without the training runs, the first score alone needs 1.80 [1.66, 1.95] and 1.58 [1.37, 1.96] times the AC runs of the chains, and 1.67 [1.53, 1.93] times for both days together. At 8 and 10 h of day 8, however, the chains would need more AC runs than the first score alone (50,841 against 37,975 and 5,828 against 5,596).
- *Test for a bias.* The sum of the risks over the hours is 1.040 times the direct one on day 7 (standard error 0.018, p = 0.030) and 1.018 times on day 8 (standard error 0.019, p = 0.326). Neither differs at the preset level of 1%, but that of day 7 would at a level of 5%. By hour, chi-square is 31.3 over 22 hours (p = 0.090) and 11.0 over 23 hours (p = 0.983), and the largest |z| is 2.83, at 17 h of day 7. The estimator has no bias by its construction, so this test examines the code and the calculation. It finds a bias of about 6% on one day with a probability of 80%, so a smaller one could remain unseen.
- *Test of the errors.* The variance between the four chains is 1.47 times the calculated one on day 7 (one-sided p = 0.008) and 0.87 times on day 8 (p = 0.771). These p-values are a rough guide only, since they were below 1% in 6% of simulated tests without any error. The CoV that a chain finds from its own failures is 0.91 and 0.93 times the calculated one (median), so a chain states its own accuracy somewhat too favorably.

**Computation.** For the same accuracy, direct Monte Carlo takes 12.47 core-hours on day 7 and 11.90 on day 8 (1.87 and 1.84 ms a run). A chain takes 2.47 and 3.03 core-hours, of which the AC runs take 1.13 and 1.25, the fast runs 0.75 and 0.83, and the fits of the classifier 0.59 and 0.94. The training took 1.04 core-hours. For both days together, direct Monte Carlo thus takes 4.43 times the processor time of a chain, and 3.73 times with the training. The gain in processor time is only about fourfold, far smaller than the gain in AC runs. Both days ran at the same time on a shared machine, each with about 10 processes, and took 14,558 s and 15,958 s, of which the direct runs took 8,442 s and 8,140 s and the chains 5,629 s and 7,367 s. The processor times were measured with many processes at work and are rough.

**Second calculation with separate code** (its program was finished before the first run of days 7 and 8; it is not part of the repository).
- From the stored runs, it calculated the thresholds, the selection probabilities and the numbers of the AC runs, the errors, all ratios, both tests, and the outcome again. Of 88 comparisons and checks for day 7 alone and 213 for both days, none lies outside its tolerance. The ends of its intervals come from other resamples and differ from those above by at most 1.9%. For the stricter count on day 8, the lower end is 100.7 there.
- It repeated the direct failures at 3, 12, and 20 h of each day from the seeds and 1,000 stored AC runs of each day and found the same losses. The sum of 1/r over the AC runs with an outage agrees with the number of inputs with an outage (z = 0.36 and 1.89). It made no new chains.

**Limits.**
- The settings were chosen on days 3 to 6. The AC runs and direct runs of these days are not counted, and neither are the direct runs of days 7 and 8, from which the thresholds come.
- The days are not entirely new conditions. The network, the outage model, the forecast errors, and the kind of dispatch are those of days 1 to 6. At 9 hours of day 7 and 7 hours of day 8, the load and the solar output both lie within 20 MW of those of an hour of an earlier day, at 10 h of day 7 within 1 MW.
- The errors, and with them the ratios, are estimates from the failures of the direct runs, about 200 at each hour. The ratio at a single hour is uncertain.
- A kind of failure that neither the direct runs nor the chains met would not show in the ratios or in the test for a bias. No direct failure started without an outage, and none had the smallest selection probability. A tenth of the AC runs of the chains had one of the two smallest probabilities, and none of them was a failure. A kind of failure that is not among the direct failures of a day can hold up to 0.065% of the risk (upper 95% limit). If it held this share and had the smallest probability, the main result on days 7 and 8 would be 111.2 and 89.9 for inputs with an outage and 80.5 and 65.2 for inputs without one. The stricter count would be 122.5 and 92.9 in the first case and 93.9 and 72.3 in the second. None of these results lies above 100 on both days.
- The ratios refer to direct Monte Carlo with the same AC model. Half of its runs start without an outage, and no failure came from them on these days. Against direct Monte Carlo that leaves these inputs out, the main result is 89.5 [81.0, 92.6] for both days together, less than a hundredfold. Against a baseline that simulates every single and double outage, the factor is about 31 if this baseline does not learn where to spend its runs, and its processor time is nearly that of the chains. If it learns, the factor is only five to six, and the baseline takes less processor time than the chains (next section).
- The fast model runs once for every input with an outage, so the processor time falls much less than the number of AC runs.
- The outage probabilities of the model are far above real ones, one test system is used, and both models are preliminary and have not been validated against observed cascades.

The log is `logs/ac_model_studies/risk_estimation/random_accurate_runs_adaptive.log`, and the table by hour is `tables/ac_model_studies/day78_ac_adaptive.dat`.

### A baseline that simulates every single and double outage, on days 7 and 8 (`ac_model_studies/risk_estimation/all_outages_baseline.py`)

**Question.** In these studies, a cascade starts with at most two branches out. Instead of drawing the outages at random, one can therefore simulate each of the 186 single and 17,205 double outages with random forecast errors and weight the results with the probabilities of the outages. This is stratified sampling with every outage as a stratum. How many AC runs does this baseline need for the accuracy that the chains of the previous section reached at the 45 hours of days 7 and 8, and how many if it learns where to spend its runs?

**Order of the steps.** All results of the previous section were known, so no rule for an outcome was set. The runs of a baseline that does not learn were first calculated from the stored direct runs. The script was stored with this result before the new AC runs that test it were made. A first start of these runs had used a wrong load profile and gave 1,699 failures on day 7, where about 300 were expected. Nothing of it is used. The main form of the calculation, the intervals, and the baselines that learn were taken over from the second calculation, which was made after the new runs. The stricter count and the processor time of the baselines that learn were added last.

**Setup.**
- *Equal runs.* At each hour, all pairs get the same number of AC runs, and so do all single branches. The split between the two groups is the best one for each hour. It is known only afterwards, which favors the baseline. The variance within the outages comes from the 2,000,000 direct runs of each hour. The main form uses the number of direct runs of every outage, and a second form uses the failures alone. Inputs without an outage get no run, since none of their 45,009,187 direct runs failed. They can hold at most 0.03% of the risk (upper 95% limit, second calculation).
- *Learning.* The fewest runs are needed if those of an outage are proportional to w√(p(1 − p)), with its probability w in the model and its probability p of a loss above the threshold. The baseline estimates p from the runs that it has made of this outage at the same hour and at the earlier hours of the day. A failure also raises the estimates for the other outages of the same branches. An hour starts with one run of every outage, or with 3,000 runs of a random part of the outages, and the number of runs then doubles until the accuracy is reached. All these runs are counted. Their outcomes are taken from a random half of the direct runs of the hour, and the other half gives the accuracy. For comparison, p also comes from direct runs that are not counted.
- *Same accuracy.* As in the previous section, the AC runs that give the mean squared error of a chain at every hour are added over the hours and divided by all AC runs that a chain made, training runs included.
- *New AC runs.* As a test of the numbers from the direct runs, every pair got 2 new runs and every single branch 20 at each hour, 1,715,850 in all.
- *Processor time.* The time of a baseline is estimated from the AC runs of the chains. With equal runs, a run of the baseline counts with the mean time of an AC run with one or two branches out at the same hour. With learning, it counts with the mean time of a run of the same outage at the same hour, estimated without a bias from the seconds of these AC runs and their probabilities. The planning of the runs takes less than a second for all 45 hours and is left out. The time of a chain includes its fast runs, the fits of the classifier, and the training.

**Result.** For the accuracy of the chains, the baseline needs an estimated 30.6 [27.8, 32.1] times their AC runs if it does not learn where to spend its runs. If it learns from its own runs, it needs only 5.86 [5.45, 6.30] or 5.07 [4.76, 5.40] times as many, depending on its first runs. The chains have no such advantage in processor time. Without learning, the baseline takes only about 1.15 times their processor time, and with learning only about half of it, so it is then faster than the chains.

| Ratio to a chain, training included | AC runs, same accuracy at every hour | AC runs, 10% CoV at every hour | Processor time (rough), same accuracy at every hour |
|---|---|---|---|
| Direct Monte Carlo (previous section) | 179.0 [162.1, 185.3] | 166.4 [148.0, 195.6] | 3.73 |
| The same number of runs for all outages | 112.8 | 94.5 | not calculated |
| Equal runs of all pairs and of all single branches | 30.6 [27.8, 32.1] | 28.3 [25.0, 33.7] | 1.15 |
| Learning from its own runs, first one run of every outage | 5.86 [5.45, 6.30] | 5.30 [4.64, 6.06] | 0.48 |
| Learning from its own runs, first 3,000 runs | 5.07 [4.76, 5.40] | 4.58 [4.03, 5.20] | 0.49 |
| Learning from direct runs that are not counted | 2.46 to 4.83 | 2.19 to 4.04 | not calculated |

For the 10% CoV, the number of inputs of the chains is taken as known in advance, as in the last rows of the table of the previous section. By the main form of this script, the first row would be 180.4, 165.0, and 3.76. Two other counts of the previous section give smaller factors for equal runs. By the stricter count, the factor for the 10% CoV is 24.8 [22.1, 29.3]. With every cascade counted as a run, the factor at the same accuracy is 27.2 instead of 30.8 (second form, second calculation).
- *Equal runs.* The baseline needs 8.09 million [7.29, 8.46] AC runs, 5.9 times fewer than direct Monte Carlo. The factor is 35.7 [31.7, 38.4] on day 7 and 22.3 [19.5, 23.8] on day 8. The second form gives 30.8 [27.7, 32.3] for both days, 35.0 for day 7, and 23.0 for day 8. Without the training runs, the factor lies between 5.0 (8 h of day 8) and 138.0 (11 h of day 7) at single hours. The best split gives single branches no run at 28 of the 45 hours, at which no direct failure has a single branch out. With one split for all hours, 20 runs of every single branch for one of every pair, the factor is 35.3.
- *Learning.* The two baselines that learn from their own runs need 1.55 million [1.47, 1.64] and 1.34 million [1.27, 1.42] AC runs. Their factors are 7.1 and 6.7 on day 7 and 4.0 and 3.0 on day 8. At single hours, without the training runs, the table by hour gives 2.2 to 35.3 and 1.4 to 33.7. If a failure does not raise the estimates for other outages, the factors are 9.9 and 10.2 for both days. One run of every outage at each hour already takes 782,595 runs, 3.0 times those of the chains, and gives a CoV of 21% to 188% at an hour (median 33%, against 10.4% for the chains).
- *Processor time.* The baseline takes 7.5 core-hours if it does not learn and 3.2 if it learns. A chain takes 5.5, of which its AC runs take 2.4, and the training 1.0. The ratios of the processor time are far smaller than those of the AC runs for two reasons. The chains also need fast runs and fits of the classifier, and their AC runs are long (35 ms on average, against 3.4 ms for a run of the baseline with equal runs and 7 and 9 ms for those of the baselines that learn). If only the AC runs took time, as with a much slower AC model, the ratios would be 2.9 without learning and 1.2 with learning.
- *New AC runs.* They gave 647 failures, where 615.1 are expected from the direct runs (p = 0.12). The sum of the 45 risks is 1.031 times the direct one (standard error 0.035), and the variance within the pairs is 0.976 times the direct one (standard error 0.066). The first version of the script had also set the AC runs for a 10% CoV from the new runs alone as a test. They are 7.03 million, against 8.67 million from the direct runs. This number is too low on average, since it contains the square root of a variance from few failures. In the main form, the new runs give 6.97 million, where 7.50 million are expected if the direct runs are right, with 95% of the cases between 6.42 and 8.93 million (second calculation).

**Second calculation with separate code** (after the results of the first version of the script had been read; it is not part of the repository).
- It gave the factors of the first version again, 28.8 for a 10% CoV and 30.8 for the accuracy of the chains, and found that their intervals left out the uncertainty of the chains.
- In simulated tests with known failure probabilities, the numbers for equal runs were right within 0.2% on average. For a 10% CoV, 92% to 95% of the intervals for the baseline with equal runs, for direct Monte Carlo, and for their ratio contained the true value. The intervals of the baselines that learn were not tested. The numbers of the two baselines that learn were 2.5% and 5.0% too low. In a harsher test, with rare failures spread over more outages, the first of them was 19% too low. There, the calculation gives 2.47 million AC runs for a 10% CoV, and for the data 1.60 million, so this test does not resemble the data.
- It made no new AC runs.
- A third calculation, also not part of the repository, repeated the two baselines that learn from their own runs, with code written from the docstring of the script, the same settings, and other random numbers. It gives 5.9 and 5.0 times the AC runs of the chains at the same accuracy, 5.3 and 4.7 times for a 10% CoV, and about half of their processor time.
- It also tested the intervals in 1,000 simulated data sets, with the direct failures drawn again and each chain drawn from the four stored ones. The true value lay in 93% to 94% of the intervals of the factors over the chains and in 90% to 92% of the others. At the same accuracy, the factors of direct Monte Carlo and of the baseline with equal runs were 3.3% and 2.5% too high on average, which favors the chains.
- To test the processor times, it repeated 1,050 AC runs of the chains at each of 10 hours, with the same losses, and in between made AC runs as the baselines plan them. Relative to the runs of the chains, these took 1.04 times (equal runs) and 1.01 times (learning) the estimated time. The fast runs and fits of a chain, repeated at the same 10 hours, took 1.2 and 1.4 times as long, relative to its AC runs, as by the stored times. With these times, the baseline would take about 1.0 times the processor time of a chain if it does not learn and 0.4 times if it learns.

**Limits.**
- The factor of about 31 holds only for a baseline that does not learn where to spend its runs. None of the factors in AC runs holds for the processor time.
- No number of runs of a baseline is measured. All of them are calculated from the 9,234 failures of the direct runs.
- The learning is one design, and its settings for a day were chosen on the other day. It ends an hour as if the accuracy were known. The small bias of an estimate whose plan depends on its own runs is left out, and the planned numbers of runs are not rounded to whole numbers, which lowers them by about 1%. All this favors the baseline, but a better design could need fewer runs. The design of `stratified_design.py` was not tested here. Its table rests on 2.88e7 AC runs of days 1 to 3, and without counting them, it needed 56.2 times fewer AC runs than direct Monte Carlo on day 4.
- The processor times were measured with many processes at work and are rough. The chains and the baselines plan for few AC runs and not for little processor time, so each of them could be faster.
- At 37 of the 45 hours, the direct runs hold at most 4 failures of single branches, 14 in all. The numbers for equal runs can be up to 5% too low for this reason.
- This is no comparison with the screening of double outages in practice, which asks another question than the probability of a large loss under random loads.
- The factors hold for one test system, two days, at most two branches out at the start, the outage probabilities of the model, and risks near 1e-4. How they change with the size of the system was not examined.

**Computation.** The new AC runs took 44 min with 2 processes and the baselines that learn 11 min with one, on a shared machine. The log is `logs/ac_model_studies/risk_estimation/all_outages_baseline.log`, and the table by hour is `tables/ac_model_studies/day78_ac_all_outages.dat`.

### Random accurate runs with further outages of branches next to a lost one, on day 7 (`ac_model_studies/risk_estimation/random_accurate_runs_further_outages.py`), above a hundredfold only in part by the rule set in advance

**Question.** In the AC model, a branch goes out only by overload or by a collapse rule. With the N-1 dispatch, generation 1 has far fewer outages than the outage records of one utility, and generation 2 has more in most variants (section on `propagation_of_outages.py`). On day 7, the chains of `random_accurate_runs_adaptive.py` needed 185.4 [165.0, 196.5] times fewer AC runs than direct Monte Carlo at the same accuracy, training runs included. Does this gain rest on the way in which outages spread in the model? Here, a branch next to a lost one also goes out with a fixed probability, chosen such that generation 1 has about as many outages as the records. Does the same estimator, with training runs of its own in this variant, still need more than a hundred times fewer AC runs than direct Monte Carlo on day 7, without a bias?

**Order of the steps.** The script, with its settings and its rules for the outcome, was stored on December 14, 2026, with the SHA-256 hashes of all files that it reads, before any cascade with further outages had been followed on day 7. Day 7, its dispatch, and its result without further outages were known, and all settings of the estimator are those of `random_accurate_runs_adaptive.py`, which were chosen without further outages. Tests of the code on the design days 1, 2, 5, and 6 and with synthetic data, with at most two processes, came first. In one of them, the analysis of this script, applied to the stored runs of `random_accurate_runs_adaptive.py` for day 7, gave its main result, its stricter count, and its test for a bias again. A training at full size with other seeds and a look at three hours of day 6 with further outages, 200,000 direct runs at each hour, and one chain were also made before the script was stored. Their numbers are no results and are not given here, and the description of the script has an unfilled placeholder after "Design results". The stage `test` itself and runs with more than two processes had not been tested. On December 15, the training runs, a reduced run on three hours of day 2 with other seeds and fewer runs, and the test on day 7 ran once each, in this order, and the hashes were checked before the training runs and before the test. The reduced run tests the code of the stage `test`. It printed 45.2 [23.8, 63.1] with the training runs and 65.5 [34.6, 91.0] without them, which the script marks as no result. A review of the script and a second calculation with separate code came after the test. The program of the second calculation was finished and tested before its author read any result of day 7. The file in this repository is the stored one. Six of the files that it reads differ from the versions that the runs used. Five of them have the same code, and `stratified_sampling_one_hour.py` has two added lines that silence a warning in functions that this script does not call.

**Setup.**
- *Further outages.* Every input has, besides its outage at the start and its forecast errors, one uniform number for each of the 186 branches. After each generation, a branch in service whose from-bus is energized and that shares a bus with a branch lost in the generation just before goes out if its number is below p. Since the number stays the same, only the first exposure of a branch counts. A branch that the milder rule opens counts in the next generation. p is 0.0230 for all branches. The study of `further_outages_as_in_records.py`, described in the section on that script, chose this value on days 1 and 2 under the N-1 dispatch, such that generation 1 has as many outages as in the records of Bonneville (BPA). By the docstrings of both scripts, generations 1 to 4 had 0.171, 0.317, 0.638, and 0.543 outages there for each outage of the generation before, against 0.170, 0.369, 0.547, and 0.625 in the records. The branches with a number below p are a part of the input, so the fast model knows them too.
- *Fast model.* That of `random_accurate_runs.py`, a DC cascade with a linear estimate of the voltages and the reactive power, with the same further outages. Its features are those of the earlier studies, since the loss, the generations, the branches lost, and the loads after every generation already show the further outages.
- *Training.* The two rounds of `random_accurate_runs_small_set.py` on days 1 and 2, with further outages and the same numbers: 60,000 inputs at each hour with about 112 AC runs, chosen by the tail shares of the stress features, and then 1,000,000 inputs at each hour with about 312 AC runs, chosen by a classifier trained on the first round. All 20,674 AC runs are new and are counted, 5,397 in the first round and 15,277 in the second, and 3,916 of them had a second cascade for the other collapse rule. The classifiers of the earlier studies, trained without further outages, are not used.
- *Estimator and counts.* Those of `random_accurate_runs_adaptive.py`, with all of its settings, its main result, its stricter count, and its comparisons. Day 7 has 2,000,000 new direct runs at each hour and 4 chains. The threshold of an hour is the one among 500, 750, ..., 4,000 MWh whose risk is nearest to 1e-4 on a logarithmic scale, and hours with a risk below 5e-5 at this threshold are left out.
- *Rules for the outcome.* The gain "stays above a hundredfold" if the lower end of the 95% interval of the main result, with the training runs, is above 100. It does so "in part" if the result itself is above 100, and it "falls below a hundredfold" otherwise. A bias is found if the sum of the risks over the day differs from that of direct Monte Carlo at the 1% level.

**Result.** By the rules set in advance, the gain stays above a hundredfold only in part, and no bias is found. The chains need 102.1 [88.6, 106.7] times fewer AC runs than direct Monte Carlo at the same accuracy, training runs included, against 185.4 [165.0, 196.5] on the same day without further outages. The lower end of the interval lies below 100, and every other count in the table below that includes the training runs gives less than a hundredfold. The stricter count for a 10% CoV at every hour gives 65.0 [40.8, 133.8]. The sum of the risks over the day agrees with direct Monte Carlo (p = 0.617). In processor time, direct Monte Carlo takes 2.32 times as long as a chain with the training, against 3.55 times without further outages.

| Direct runs over the AC runs of a chain on day 7, training runs included except where stated | With further outages | Without them (`random_accurate_runs_adaptive.py`) |
|---|---|---|
| Hours, failures of the direct runs | 23, 5,802 | 22, 4,637 |
| Main result, same accuracy at every hour | 102.1 [88.6, 106.7] | 185.4 [165.0, 196.5] |
| Main result without the training runs | 115.1 [99.9, 120.3] | 221.0 [194.7, 236.7] |
| Main result with every cascade counted as a run | 85.4 [74.1, 89.2] | 160.4 [143.3, 169.7] |
| Main result against direct Monte Carlo that leaves out the inputs without an outage | 51.1 [44.3, 53.3] | 92.7 [82.5, 98.2] |
| Equally many direct runs at every hour, same accuracy of the sum over the day | 74.2 [61.7, 100.7] | 145.5 [133.9, 158.0] |
| Stricter count, 10% CoV at every hour | 65.0 [40.8, 133.8] | 164.1 [148.8, 184.8] |
| Stricter count with every cascade counted as a run | 54.1 [33.8, 111.4] | 141.6 [128.7, 159.5] |
| Number of inputs known in advance, chains | 67.2 [40.9, 140.4] | 184.0 [169.6, 200.5] |
| Number of inputs known in advance, first score alone | 47.3 [26.4, 108.0] | 109.7 [99.4, 121.2] |
| Number of inputs known in advance, estimator of the earlier studies | 63.6 [59.7, 68.2] | 72.2 [65.2, 79.9] |
| Processor time of direct Monte Carlo over that of a chain, with the training | 2.32 | 3.55 |

The second column repeats day 7 of the section on `random_accurate_runs_adaptive.py`, whose 20,935 training runs had no further outages. By the rule on the threshold, 3 h is left out here (96 direct failures above 1,250 MWh), and 8 and 15 h were left out there.
- *Numbers of runs.* A chain made 148,514 to 178,390 AC runs, against 97,705 to 127,994 without further outages. One direct failure started without an outage, against none without further outages, and 13,420 of the 23,999,826 direct runs without an outage lost a branch.
- *Failures with a further outage.* 4,401 of the 5,802 direct failures (75.9%) had at least one further outage in the cascade of the stricter collapse rule, 31% to 94% at an hour. For the risk of these failures alone, the main result is 93.1 [79.7, 97.6], and for that of the other failures 166.0 [147.7, 173.8]. The two numbers do not average to the main result. The estimator thus gains less on the failures with a further outage.
- *Accuracy.* The chains aim at a CoV of 10% at every hour and reach 7.8% to 34.6%, with more than 10% at 14 of the 23 hours. Without further outages, the largest CoV on day 7 was 15.2%. The stricter count adds the runs that are missing. At 14 h, the CoV is 34.6%, and the ratio of the hour without the training runs is 11. With the number of inputs known in advance, a chain would need 125,824 AC runs at this hour for a 10% CoV, the first score alone 209,683, and the estimator of the earlier studies 21,731 (table by hour).
- *What the learning adds.* By the count of the earlier studies, the new formula for r lowers the ratio of day 7 from 63.6 to 47.3 with the same score, and the learning during the day raises it to 67.2 [40.9, 140.4]. Without further outages, these ratios were 72.2, 109.7, and 184.0. With further outages, the chains thus gain little over the estimator of the earlier studies, and the interval of their ratio is wide.
- *Test for a bias.* The sum of the risks over the 23 hours is 0.991 times the direct one (standard error 0.018, p = 0.617). By hour, chi-square is 12.5 over 23 hours (p = 0.961), and the largest |z| is 1.70. The estimator has no bias by its construction, so this test examines the code and the calculation.
- *Test of the errors.* The variance between the four chains is 0.91 times the calculated one (one-sided p = 0.679, a rough guide). The CoV that a chain finds from its own failures is 0.89 times the calculated one (median), so a chain states its own accuracy somewhat too favorably, as without further outages (0.91). The largest share of one failure in the estimate of an hour is 18%.
- *Failures not seen.* No direct failure with an outage had the smallest selection probability, over all parts and chains (0 of 371,264 cases). 6% of the AC runs of the chains had one of the two smallest probabilities, and none of them was a failure. A kind of failure that is not among the 5,802 direct failures can hold up to 0.052% of the risk (upper 95% limit). If it held this share and had the smallest probability, the main result would be 71.5 for inputs with an outage and 55.8 for inputs without one, and the stricter count 55.8 and 48.0.
- *Propagation on day 7.* In the direct runs of all 24 hours with the least-cost dispatch, for the cascades that start with an outage, with weights close to those of the records (93% one branch and 7% two that share a bus) and the uniform collapse rule, generations 1 to 4 have 0.188, 0.349, 0.946, and 0.737 outages for each outage of the generation before, against 0.170, 0.369, 0.547, and 0.625 in the records. Further outages make up 74% of generation 1 and 19% of generation 2. Generations 1 and 2 are thus near the records, and generations 3 and 4 lie above them. With the weights of the model or the milder rule, the values differ by at most 0.033.
- *Processor time.* For the same accuracy, direct Monte Carlo takes 12.67 core-hours (2.44 ms a run), and a chain 4.21, of which the AC runs take 2.12, the fast runs 1.32, and the fits of the classifier 0.77. The training took 1.25 core-hours. Direct Monte Carlo thus takes 3.01 times the processor time of a chain, and 2.32 times with the training. Without further outages, these factors were 5.04 and 3.55 on day 7.

**Second calculation with separate code** (its program was finished and tested before its author read any result of day 7; it is not part of the repository).
- A review of the script came first. It found no error that changes the estimate, its weights, the gain, its interval, or the outcome, and it noted four minor points. In the training runs, the second cascade is skipped once the loss under the uniform rule exceeds 2,160 MWh, and in the chains once it exceeds the threshold of the hour, as in the earlier studies. A training run can thus count as no failure at a higher threshold of the training although the milder rule would give a loss above it. This adds noise to the score and no bias, since the failure at the threshold of the hour is always right. The job files of the runs work only under the shell zsh, under which they ran. The chains draw their forecast errors in single precision and the direct runs in double precision, a relative difference of about 1e-7 in the inputs. The description calls the interval of the main result a 95% interval, which is the coverage of this rule in the simulated tests of `random_accurate_runs_adaptive.py`. The review also showed, in worker processes started as in the runs, that they use the load profiles of days 7, 2, and 1.
- Before any result of day 7 was read, the calculation confirmed the reduced run on day 2 (237 printed numbers, none differs). It reported all nine errors that were planted in copies of the stored runs, the log, and the script, and it confirmed the two unchanged copies.
- From the stored runs of day 7, it calculated the selection probabilities, the numbers of inputs of the parts, the scores of 443,864 stored runs, 919 printed numbers of the log, and the table by hour again. None differs. With the resamples of the script, it gives 102.12 [88.55, 106.66] and p = 0.6169 for the test for a bias, and with resamples of its own 102.1 [88.6, 106.9].
- With the AC model of the repository and the functions of the further outages of the earlier study, it repeated 37,441 AC runs of the chains (all 17,441 stored failures and 20,000 others), all 105,536 stored direct runs, all 2,000,000 direct runs of 7 h from their seeds, one task of 5,000 direct runs at each other hour, and 1,000 training runs. None differs. The AC model printed 21 warnings about invalid values in some worker processes, which were not examined further.
- New direct runs with seeds of its own, 4,000,000 at each of 11, 5, and 8 h, gave 1,196, 1,174, and 471 failures, against 629, 547, and 238 in the 2,000,000 stored runs (exact conditional tests, p = 0.31, 0.18, and 0.90). They agree with the chains as well (p = 0.60, 0.25, and 0.53).

**Limits, and what the results do not show.**
- One day with 23 hours is tested. The intervals cover the random numbers of the direct runs and of the chains, not other days. Day 7, its dispatch, and its result without further outages were known, and all settings of the estimator had been chosen on days 3 to 6 without further outages.
- The two gains, 102.1 and 185.4, come from different random numbers on the same day, and their intervals are wide. Their difference was not tested.
- p is one number for all branches, hours, and states. It was chosen for generation 1 under the N-1 dispatch on days 1 and 2, while this test uses the least-cost dispatch, and on day 7 generations 3 and 4 have more outages than the records. The variant agrees with a few numbers of the records of one utility and is no calibrated model of a real grid. All further outages lie next to a lost branch, while in the records most of the next outages lie farther away. The design runs on days 1 and 2 that chose p have no log in this repository, and their results stand in the docstring of `further_outages_as_in_records.py`.
- The fast model knows the branches that can go out further, since they are drawn with the input, also for direct Monte Carlo. If the further outages were drawn inside the AC model and were unknown to the fast model, the score could not use them, and the gain would be lower.
- A failure counts as one with a further outage if its cascade had one, also where the further outage did not change the loss.
- The limits of the section on `random_accurate_runs_adaptive.py` hold here too. The ratios are estimates from 109 to 629 direct failures at an hour. They refer to direct Monte Carlo with the same AC model, half of whose runs start without an outage. The outage probabilities of the model are far above real ones, one test system is used, and neither model has been validated against observed cascades. The processor times were measured with many processes at work and are rough.

**Computation.** The training runs took 231 s, the reduced run 653 s, and the test 2 h 49 min, each with 24 processes. In the test, the direct runs took 4,442 s and 28.8 core-hours, and the chains 5,567 s and 16.8 core-hours. The second calculation took 23 min with 24 processes. The log is `logs/ac_model_studies/risk_estimation/random_accurate_runs_further_outages.log`, with the stages `train`, `practice`, and `test` in this order. The table by hour is `tables/ac_model_studies/day7_ac_further_outages.dat`, the file `day7/hours.dat` that the script writes into its folder `--out`.

### Random accurate runs on a 2,000-bus system at the operating point of its case file (`ac_model_studies/risk_estimation/random_accurate_runs_2000_bus.py`)

**Question.** On the 118-bus system, random accurate runs needed 194 times fewer AC runs than direct Monte Carlo at the same accuracy on days 7 and 8, without the training runs, but only 4.4 times less processor time, since an AC run of that system takes only about 1.9 ms (`random_accurate_runs_adaptive.py`). An AC run of the synthetic Texas system ACTIVSg2000, with 2,000 buses, takes 20 to 30 ms. Does the method still need more than a hundred times fewer AC runs there, and does the processor time fall by a larger factor than 4.4 and by more than tenfold?

**Order of the steps.** All results of the 118-bus studies were known. The fast model, the limits of the classes, the selection probabilities, and the form of the score were chosen at the operating point of the test, on design runs with other seeds. These were about 220,000 direct runs and about 423,000 AC runs on inputs that the fast model had selected, about 643,000 AC runs in all, and about 55,000 further direct runs made in reduced runs that checked the code and in tests of the program (design notes, which are not part of the repository). A review of the script before the test found no error in the code and corrected or completed eight passages of its docstring. The rule for the bias was added in this review. The test started on December 14, 2026, at 07:34 CST, with the version that the review had left. The first line of the log gives the SHA-256 of the script, and the file in this repository has the same SHA-256, so its docstring, with the rules for the outcome, is the one of the test. The script was committed to a separate folder only at 12:08 CST, after the test. After the test, the reduced run of the next section ran at 08:55 CST and a second calculation with separate code at 12:49 CST. Version 2, in the section after the next one, was designed with the results of both.

**Setup.**
- *Network and event.* The load and the dispatch of the case file, 67,109 MW of load, 432 units in service, and all lines in service, with the AC model of `ac_cascade_model.py` and its trip limit of 1.5 times rateA. A failure is a loss above 1,000 MWh, 1.5% of the load for one hour. An island whose power flow has no solution, neither from the previous solution nor from a flat start, counts as a loss of all its load, and the collapse rules of the AC model are not used. The risk is therefore in effect the probability that the AC model finds no solution of the power flow after the outages, or after the trips and the undervoltage load shedding that follow them. A run ends as soon as its loss is known to exceed 1,000 MWh, in direct Monte Carlo and in the method alike.
- *Inputs.* A center line is drawn from the 2,345 lines of the case file with equal probability and is always out. Every other line is out with the probability 0.02 exp(−d/3), independently, where d is the distance of its farther end from the nearer end of the center line in branches, and lines with d > 10 stay in service. This stands for a storm or another local event. The load of each of the eight areas has a lognormal error with a standard deviation of 2%, and the output of the wind and solar units of each area a normal error of 15%, which can only lower it, since all wind and solar units are at their largest output in the case file. The errors of two areas have the correlation 0.5.
- *Fast model.* It solves the AC power-flow equations in a region within 4 to 11 branches of the center line, with one factorization of the base case for all inputs and at most seven corrections. It then removes the branches above the trip limit and solves again, for at most five topologies.
- *Classes and AC runs.* Measures of the fast model give every input a class from 0 (no sign of stress) to 3 (a strong sign). In a first round, the AC model runs with the probabilities 0.001, 0.01, 0.02, and 0.2 in the classes 0 to 3. Each repetition then fits a score of 200 boosted trees to its runs in the classes 2 and 3, and the other inputs of these classes get an AC run with the probability r = min(1, max(0.05, 1.5√p)), where p is the predicted probability of a failure. A failure counts 1,000 in class 0, 100 in class 1, and 1 or 1/r in the classes 2 and 3. The estimate has no bias by its construction, and all AC runs are counted, also those that train the score.
- *Test.* 3,000,000 direct runs, and eight independent repetitions with 2,000,000 inputs each, computed before the direct runs. The main result is the number of direct runs with the mean squared error of a repetition, calculated from the failures of the direct runs, divided by the AC runs of a repetition with one run for the base case. The ends of its 95% interval are the 1% and 99% points of 4,000 resamples, since in 1,000 simulated tests of the design the 2.5% and 97.5% points contained the true ratio in only 91% of the cases. The processor time of a repetition includes the set-up of both models, the draws, the fast model, the AC runs, the fit, and the choice of the runs. A direct run counts with the mean time of 24,000 further direct runs, which were mixed with the tasks of the repetitions.
- *Rules for the outcome.* The AC runs are "above a hundredfold" with the answer "yes" if the lower end of the 95% interval is above 100, "in part" if only the ratio itself is, and "no" otherwise. The processor time is answered in the same way against 4.4 and against 10. A bias is found if the mean of the repetitions differs from direct Monte Carlo at the 1% level.

**Result.** By the rules set in advance, all three answers are "yes", and no bias is found. The method needs 207.4 [183.2, 229.6] times fewer AC runs than direct Monte Carlo at the same accuracy and 29.5 [26.1, 32.6] times less processor time. These ratios leave out the about 643,000 AC runs of the design.

| Quantity | Value |
|---|---|
| Direct Monte Carlo | 3,000,000 AC runs, 2,614 failures, risk 8.713e-4 (standard error 1.7e-5), 25.6 ms of processor time for a run |
| Repetitions | 8 with 2,000,000 inputs each, mean 8.560e-4 (standard error 8.3e-6), 1.8% below direct Monte Carlo (z = −0.81, p = 0.418) |
| AC runs of a repetition | 7,587 (7,437 to 7,706) |
| CoV of a repetition, from the direct failures | 2.68% to 2.72% |
| Direct runs with the same mean squared error | 1,573,595 |
| Ratio of the AC runs | 207.4 [183.2, 229.6] |
| Processor time of a repetition | 1,391 s, of which 693 s for the fast model and 688 s for the AC runs |
| One direct run, timed during the repetitions | 26.1 ms |
| Ratio of the processor times | 29.5 [26.1, 32.6] |
| Direct failures in the classes 0 to 3 | 0, 2, 19, and 2,593 |

- *Failures.* All 2,614 direct failures are collapses, that is, power flows without a solution, 2,055 of them at the first topology. Only one has the center line alone out, so item 7 of the docstring, a comparison with direct Monte Carlo that leaves out these inputs, does not apply.
- *Classes.* No direct failure is in class 0, and two are in class 1, where each counts 100. The mean weight of a failure is 1.271, of which class 1 gives 0.077, class 2 0.143, and class 3 1.052. The variance between the repetitions is 0.92 times the calculated one (p = 0.973).
- *Failures that were not seen.* None of the direct failures is in class 0, with an upper 95% limit of 0.11% for the share of the risk in this class. If a kind of failure that is not among them held the share 0.115% of the risk in class 0, the ratios would be 109.1 for the AC runs and 15.5 for the processor time.
- *Processor time.* The fast model takes half of the time of a repetition, 347 µs for an input on the busy machine.

**Second calculation with separate code** (started at 12:49 CST, after the results had been read; it is not part of the repository). By its preset rule, it confirms the results. Of 9,828,819 numbers compared, no statement fails.
- From the stored parts, it gives the ratios 207.41 and 29.48. Its own 40,000 resamples give the intervals 183.6 to 229.5 and 26.1 to 32.6, and the delta method 185.1 to 232.4 and 26.3 to 33.0. The test for a bias gives −1.76% (z = −0.81).
- It repeated all 60,686 AC runs of the method from their stored inputs, all 2,614 direct failures as complete runs, 90,000 direct runs from their seeds, and the 120,528 direct runs without a stored failure in the classes 1 to 3 together with the 50,000 of class 0 nearest to the limits. No run had another outcome. The fast model of the script, run again on 2,572,197 inputs of the repetitions and on the 2,614 direct failures in other batches, gave no other class. Measured again, the ratio of the processor times is 29.7.
- It made 240,000 new direct runs, with 212 failures and the risk 8.833e-4 (standard error 6.1e-5, p = 0.868 against direct Monte Carlo and 0.669 against the repetitions). One of these 212 failures is in class 0 and two are in class 1, so their mean weight is 6.890 against 1.271 for the direct failures of the test, and the ratio of the AC runs from these new failures alone is 38.2.
- A selected AC run takes 3.48 times as long as a direct run. With an AC solver 2, 5, or 10 times faster, the ratio of the processor times would be 19.6, 9.8, or 5.3. With the about 643,000 design runs counted once, the ratio of the AC runs would be 2.4 for one repetition, 21.9 for 10, and 112.3 for 100 estimates, each with the accuracy of a repetition.

**Limits, and what the results do not show.**
- They do not show what a first use of the method gives. The settings were chosen at the same operating point and for the same distribution of the inputs, on design runs that the ratios leave out. With these runs counted, one repetition would need only 2.4 times fewer AC runs than direct Monte Carlo (second calculation). At four other operating points with the same settings, the reduced run of the next section gave ratios of only 2 and 3 at two of them.
- The ratio depends on the share of the risk in class 0, where a failure counts 1,000. With one, two, or three direct failures in class 0 among about 2,600, it would have been about 155, 126, or 107 (review of the script before the test). The new direct runs of the second calculation found such a failure, and the ratio from these 212 new failures alone is 38.2.
- Nearly all failures are power flows for which the AC model finds no solution, and a collapse is assumed to take all load of its island. Many of these collapses could stay local in reality. In samples of the design, about 5% of these failures had a solution that Newton's method did not find, mostly with voltages far above any operating range. Direct Monte Carlo and the method use the same AC model, so this does not affect their comparison, but the risk is no estimate for a real system.
- One synthetic network is studied at one peak-load operating point, and the outage probabilities do not come from data.
- The processor times belong to two programs in Python and were measured while many processes were at work. A faster AC solver lowers their ratio, and a faster fast model raises it.

**Computation.** The test took 3,664 s with 28 processes on a busy machine, and the second calculation 1,639 s with 14 processes. The runs used a copy of `ac_cascade_model.py` whose docstring differs from that of the present file in one word (the second calculation compares its SHA-256). The log is `logs/ac_model_studies/risk_estimation/random_accurate_runs_2000_bus.log`. The script writes no table.

### The same settings at four other operating points of the 2,000-bus system (`ac_model_studies/risk_estimation/other_operating_points_2000_bus.py`), a reduced run

**Question.** Do the settings of the previous section, which were chosen at the operating point of the case file, save as many AC runs and as much processor time at other loads and other outputs of the wind and solar units, where no setting was chosen?

**Order of the steps.** When the script was written, the results of the previous section, the base cases of the operating points, and one small estimate at each of them were known. Only base cases with all voltages between 0.95 and 1.08 p.u. were considered. The capacitors of the case file stay in service, so with less load or less wind the voltages rise above this range, to 1.10 p.u. at 85% of the load and to 1.18 p.u. at 80%. Of the base cases inside the range, the four were taken that change the load most in both directions, one between them, and one with other wind and solar output. One small estimate by the method at each of them, with other seeds, showed that direct runs can measure their risk, and no setting was changed after these estimates. The script was written with rules for a test with 1,500,000 direct runs and four repetitions at each point. Only its stage `practice`, a reduced run with design seeds as a test of the code, ran on December 14, 2026, at 08:55 CST, with the present file (the first line of its log gives its SHA-256). After its results, the stage `test` was not run, and the four points became design points of version 2 in the next section.

**Setup.**
- *Operating points.* A (1.05, 1.0, 1.0), B (0.95, 1.0, 1.0), C (0.90, 1.0, 1.0), and D (0.95, 0.8, 0.0), an evening, give the load, the output of the wind units, and the output of the solar units relative to the case file. The gas and coal units in service cover the change of the demand, in proportion to their output if it falls and to their headroom if it rises. The units in service, the shunts, the voltage set points, the outages, the errors relative to the new load and output, and the event do not change.
- *Method.* The functions and settings of `random_accurate_runs_2000_bus.py`, imported unchanged (the script compares its SHA-256). The fast model is set up anew at each point, and every repetition trains its own score.
- *Reduced run.* At each point, 20,000 direct runs and two repetitions with 200,000 inputs each, with 2,400 timed direct runs.
- *Rules for the outcome.* At each point those of the previous section, with "above a tenfold" for the processor time. The saving "carries over" if both answers are "yes" at all four points, "in part" if none of the eight answers is "no", and "no" otherwise. These rules were written for the stage `test`, and the script applies them to the reduced run as well.

**Result.** The settings do not carry over. At A and C, the ratio of the AC runs is only 1.7 [0.7, 65.8] and 2.9 [0.7, 244.5], since 3 of 31 and 1 of 12 direct failures are in class 0 and count 1,000 each. At B and D, it is 131.4 [74.5, 272.6] and 168.4 [116.5, 258.2]. With 9 to 31 direct failures at a point, all intervals are wide.

| Operating point (load, wind, solar) | Direct failures (classes 0 to 3) | Risk | AC runs of a repetition | Ratio of the AC runs | Ratio of the processor times | Difference from direct Monte Carlo (z) | Answers (AC runs, time) |
|---|---|---|---|---|---|---|---|
| A (1.05, 1.0, 1.0) | 31 (3, 1, 4, 23) | 1.550e-3 | 1,164 | 1.7 [0.7, 65.8] | 0.2 [0.1, 7.2] | +41.5% (+0.93) | no, no |
| B (0.95, 1.0, 1.0) | 9 (0, 0, 0, 9) | 4.500e-4 | 704 | 131.4 [74.5, 272.6] | 12.1 [7.0, 25.7] | +48.1% (+1.37) | in part, in part |
| C (0.90, 1.0, 1.0) | 12 (1, 0, 1, 10) | 6.000e-4 | 804 | 2.9 [0.7, 244.5] | 0.3 [0.1, 27.1] | −4.8% (−0.07) | no, no |
| D (0.95, 0.8, 0.0) | 15 (0, 0, 0, 15) | 7.500e-4 | 740 | 168.4 [116.5, 258.2] | 16.2 [10.8, 24.0] | −24.6% (−0.92) | yes, yes |

- The script answers "no" for the saving at all four points together. Its test for a bias finds no difference at the 1% level (chi-square 3.60 with 4 degrees of freedom, p = 0.463). With two repetitions of 200,000 inputs, the differences from direct Monte Carlo are large, but none exceeds 1.4 standard errors.
- At A, the failures in class 0 make 96.774 of the mean weight of a failure of 102.178, and at C, 83.333 of 86.242.
- With the 643,000 design runs of the previous section counted once, one repetition of the previous section and one of this reduced run at each of the four points need 2.7 times fewer AC runs than direct Monte Carlo with the same accuracy.
- The design of the next section found the reasons in its own direct runs. In the region around the center line, 18 of 231 failures at A and 3 of 85 at C had no sign of stress or a weak one. The solution was lost elsewhere in the network, a strong line far from the center line was out, or, at C, the voltages rose in large parts of the network (docstring of `random_accurate_runs_2000_bus_points.py`).

**Second calculation with separate code.** None was made for this reduced run.

**Limits, and what the results do not show.**
- This is a reduced run with design seeds, meant as a test of the code, and not the planned test. With 20,000 direct runs, a point has 9 to 31 direct failures, and the ratios at B and D do not show that the settings carry over there.
- With 200,000 inputs, the fast model takes 655 to 692 µs for an input, against 347 µs with the 2,000,000 inputs of the previous section, so the ratios of the processor times are low here.
- The points are changes of one case file and no hours of a day with their own unit commitment. At a candidate point with base voltages up to 1.12 p.u. (load 0.97, wind 0.4, no solar output), a small estimate took 8,548 AC runs for 500,000 inputs in place of about 1,700, since the limits of the classes contain preset voltages that this base case already exceeds (docstring). This point was not used.

**Computation.** The reduced run took 234, 203, 204, and 201 s at the four points with 8 processes on a busy machine. The log is `logs/ac_model_studies/risk_estimation/other_operating_points_2000_bus.log`, and it holds the stage `practice` only. The script writes no table.

### A second version at five operating points at which no setting was chosen (`ac_model_studies/risk_estimation/random_accurate_runs_2000_bus_points.py`), the saving does not carry over by the rule set in advance

**Question.** The settings of `random_accurate_runs_2000_bus.py` (version 1) were chosen at one operating point, and at two of four other points they failed (previous section). Version 2 changes the fast model and the choice of the AC runs and takes all its settings and a fixed score from design runs at five operating points. Does it need more than a hundred times fewer AC runs and more than ten times less processor time than direct Monte Carlo at five other operating points, at which no setting was chosen? How many fewer AC runs remain if the design runs of both versions are counted once?

**Order of the steps.**
- The five test points were chosen and committed with their SHA-256 on December 14, 2026, at 09:12 CST, before the design of version 2 began. Only their base cases had been solved, with voltages from 0.966 to 1.070 p.u. Neither the design nor the review of version 2 knew them. It was known only that they lie inside the range for which the method is made and differ from the design points.
- The design points were the case file and the points A to D of the previous section. All settings and the score were chosen on about 1,034,000 AC runs with other seeds at these points, among them those of the reduced run of the previous section.
- Before the test, a review applied the rules to failures at the case file that the design had not used, the 212 failures of the new direct runs of the second calculation of version 1 and 2,504 failures of the first two design populations of version 1. By the rules of version 2 before the review, the 212 had the classes 1, 2, 1, and 208 (0 to 3), and the ratio of the AC runs from them alone was 36. The review added one rule, by which an input gets at least class 1 if its fast model took all seven corrections and the last one is still above the values at which the model stops after the first one. The rule uses these stopping values of version 1, so no number was tuned, but it was chosen with these failures. With it, the 212 alone give the ratio 96.
- The script was committed with its score and version 1 on December 14 at 17:32 CST. The test started on December 15 at 00:26 CST, after a check of the SHA-256 of the script, its score, version 1, `folders.py`, the two cascade models, and the case file. The first line of the log gives the SHA-256 of the script and of the file with the points, and the file in this repository has the same SHA-256.
- A second calculation with separate code followed the test, and an investigation of its failed comparisons followed on December 15.

**Setup.**
- *Operating points.* The network, the event, the outages, and the errors are those of version 1. The loads are multiplied by "load" and the output of the wind and solar units by "wind" and "solar", and the gas and coal units in service cover the change. A base case with a voltage outside 0.95 to 1.08 p.u. is refused. The method is made for loads from 0.90 to 1.05, wind output from 0.8 to 1, and solar output from 0 to 1 of the case file. The test points (load, wind, solar) are P1 (1.04, 0.9, 0.5), P2 (1.02, 0.8, 1.0), P3 (0.97, 1.0, 0.0), P4 (0.93, 0.9, 0.0), and P5 (0.92, 1.0, 1.0).
- *Fast model.* That of version 1, with a linear estimate of all 2,000 voltages in addition. An input is solved again on the whole network if the voltage drops outside the region add up to more than 0.01 p.u. or the rises to more than 0.05 p.u. (each counted beyond 0.025 p.u. at a bus), or if it has any sign of stress in the region.
- *Classes.* An input has the higher of its two classes, by the solution in the region and by the one on the whole network. The signs of stress are those of version 1 with six changes, among them the rule of the review (docstring).
- *AC runs.* The selection probability r is 0.001 in class 0, 0.01 in class 1, min(1, max(0.05, 2√p)) in class 2, and min(1, max(0.2, 2√p)) in class 3. The score that gives p has 300 boosted trees. It was fitted once, to 69,643 AC runs of the design at the five design points, and it never changes, so no AC run at a test point trains anything. A failure counts 1/r, and the estimate has no bias by its construction.
- *Test.* At each point, four repetitions with 2,000,000 inputs, with 24,000 timed direct runs among their tasks, and then 1,500,000 direct runs. The results come from the function of version 1.
- *Rules for the outcome.* At each point those of version 1 for "above a hundredfold" (AC runs) and "above a tenfold" (processor time). The saving "carries over" if both answers are "yes" at all points, "in part" if none is "no", and "no" otherwise. A bias is found if the sum of the squared differences from direct Monte Carlo, in units of their standard errors, exceeds the 1% point of chi-square with one degree of freedom for each point. The ratio with the design runs counted once is a calculation without a rule.

**Result.** By the rule set in advance, the saving does not carry over. At P3, P4, and P5, both answers are "yes", with 183 to 234 times fewer AC runs and 18.6 to 22.8 times less processor time than direct Monte Carlo. At P2, both answers are "in part", and at P1 both are "no", with only 72.9 [41.7, 176.1] times fewer AC runs and 7.2 [4.1, 17.4] times less processor time. No bias is found (chi-square 4.18 with 5 degrees of freedom, p = 0.524). With the design runs of both versions counted once, one repetition at each of the five test points and at the point of version 1 needs only 5.2 times fewer AC runs than direct Monte Carlo (171 times fewer without them). If the 3,240,000 direct runs of the test of version 1 and of its second calculation also count as design runs, since their failures were used for the limits of the classes, it needs 1.8 times fewer.

| Operating point (load, wind, solar) | Risk | Direct failures (classes 0 to 3) | AC runs of a repetition | Ratio of the AC runs | Ratio of the processor times | Difference from direct Monte Carlo (z) | Answers (AC runs, time) |
|---|---|---|---|---|---|---|---|
| P1 (1.04, 0.9, 0.5) | 1.720e-3 | 2,580 (4, 1, 2, 2,573) | 10,465 | 72.9 [41.7, 176.1] | 7.2 [4.1, 17.4] | +1.9% (+0.80) | no, no |
| P2 (1.02, 0.8, 1.0) | 1.138e-3 | 1,707 (1, 0, 2, 1,704) | 8,768 | 140.3 [67.3, 225.6] | 14.6 [7.0, 23.6] | −1.4% (−0.51) | in part, in part |
| P3 (0.97, 1.0, 0.0) | 7.873e-4 | 1,181 (0, 0, 3, 1,178) | 7,744 | 234.1 [218.6, 247.0] | 19.5 [18.1, 20.6] | −4.3% (−1.35) | yes, yes |
| P4 (0.93, 0.9, 0.0) | 5.840e-4 | 876 (0, 0, 1, 875) | 8,236 | 222.2 [208.1, 233.2] | 22.8 [21.2, 24.0] | +0.7% (+0.18) | yes, yes |
| P5 (0.92, 1.0, 1.0) | 5.607e-4 | 841 (0, 0, 3, 838) | 9,545 | 182.7 [166.6, 196.4] | 18.6 [16.9, 19.9] | +4.5% (+1.19) | yes, yes |

- *Failures in class 0.* At P1, 4 of the 2,580 direct failures are in class 0 and 1 in class 1, and at P2, 1 of the 1,707 is in class 0. Each failure in class 0 counts 1,000. At P1, they make 1.550 of the mean weight of a failure of 2.620, and at P2, 0.586 of 1.625. At P3 to P5, the mean weight is 1.093 to 1.147. The docstring had named this risk. A kind of failure that occurs at a test point but at no design point can get a weight of up to 1,000.
- *Failures that were not seen.* If a kind of failure that is not among the direct failures held the share of the risk at its upper 95% limit (0.116% to 0.356%) and were in class 0, the ratios of the AC runs would be 50.5, 67.5, 71.0, 53.9, and 44.6 at P1 to P5.
- *Processor time.* The fast model takes 613 to 855 µs for an input on the busy machine and more than half of the time of a repetition, since it now solves 13.9% to 21.1% of the inputs again on the whole network. No AC run is made for the system-wide measure.

**Second calculation with separate code** (started at 03:58 CST on December 15, after the results had been read; it is not part of the repository). By its preset rule, it does not confirm the results. Of 10,796,131 numbers compared, 4 statements fail, all in the part that rebuilds the fast model with separate code.
- All other comparisons hold at all five points. Among them are the inputs drawn again, the choices of the AC runs, the AC runs of the method repeated from their stored inputs, the direct failures repeated as complete runs, the weights, the estimates, the intervals, the ratios, the test for a bias, and the summary over the points. Its own 40,000 resamples give, for example, 41.1 to 178.6 for the ratio of the AC runs at P1.
- The failed statements are these. At P1 and P2, 6 and 5 of 240 other stored inputs are solved on the whole network by one code and not by the other. At P2 and P4, five measures of the 68 and 27 direct failures with a last correction of at most 0.01 differ between the two codes. In 90% of these failures, the largest difference is up to 0.011 and 0.033, against the limit 0.005.
- It made 60,000 new direct runs at each point, with 110, 69, 51, 37, and 33 failures, which agree with the test (p = 0.538, 0.966, 0.632, 0.792, and 1.000 against direct Monte Carlo). None of them is in class 0 or 1, so the ratios of the AC runs from these new failures alone are 182.5, 177.8, 253.4, 242.6, and 198.7. At P2, the mean weight of the new failures in the classes 2 and 3 is higher than that of the direct failures of the test (1.282 against 1.040, p = 0.003).
- An investigation of the failed statements on December 15 (its scripts and outputs are not part of the repository) came to three conclusions. First, the precision of the fast model is not the cause. Second, for some stored inputs, the linear estimate of the script gives absurd sums of the voltage changes outside the region, for example rises that add up to as much as 55 p.u., with 2 to 5 branches out and voltages near 1 p.u., where the separate code gives about 0. Of 600 stored inputs of class 1 at each of P1 to P3, the separate code puts 40, 44, and 37 into class 0, and one at P2 into class 2. This error of the script can only add AC runs, since such inputs count as class 1 and are solved on the whole network. The weights use the probabilities with which the runs were chosen, so no estimate is affected, and the ratios are, if anything, too low. Third, the cause of the differences in the measures of the direct failures at P2 (13 of 68) and P4 (7 of 27) is open. The classes of all direct failures agree between the two codes at all points.

**Limits, and what the results do not show.**
- The second calculation does not confirm the results by its preset rule. One cause of its failed statements is an error in the linear estimate of the fast model, which changes the numbers of AC runs but no estimate. The cause of the other is open.
- The method saves AC runs on this network only if it is used at many operating points. With the design runs counted once, a repetition at each of six points needs 5.2 times fewer AC runs than direct Monte Carlo, and 1.8 times fewer if the direct runs of the test of version 1 and of its second calculation count as well.
- A kind of failure that occurs at a test point but at no design point can count 1,000, as at P1 and P2. The direct failures of a test show such a kind only if it holds more than about 0.1% to 0.3% of the risk (item 6 of version 1).
- Some limits and rules of the classes were set in response to single failures, among them the failures of the second calculation of version 1, and the design used the four points of the previous section after their results were known.
- The operating points are changes of one case file inside the range of the design and no hours of a day with their own unit commitment. At a low load, a part of the failures are solutions with high voltages that Newton's method of the AC model misses, and the risk belongs to an AC model whose shunts stay as they are.
- As for version 1, the failures are in effect power flows without a solution, a collapse is assumed to take all load of its island, the outage probabilities do not come from data, the network is synthetic, and the processor times belong to two programs in Python, measured while many processes were at work.
- The file with the 300 trees of the score is not part of the repository, so the script cannot run from the repository alone.

**Computation.** The test took 2,592, 2,534, 2,371, 2,662, and 2,563 s at the five points with 18 processes on a busy machine, 12,722 s in all. The second calculation took 3,596 s with 18 processes. The runs used `folders.py`, `dc_cascade_model.py`, and `random_accurate_runs_2000_bus.py` as they are in this repository and a copy of `ac_cascade_model.py` whose docstring differs from that of the present file in one word. The log is `logs/ac_model_studies/risk_estimation/random_accurate_runs_2000_bus_points.log`. The script writes no table.

### Several nested levels of a learned score (`ac_model_studies/risk_estimation/nested_levels.py`)

**Question.** The multifidelity estimators of the sections above draw their inputs directly, so the number of their fast runs grows like one over the risk. SuS replaces these draws by nested levels of a score. In theory, a risk ten times smaller then needs about one more level and not ten times as many runs. Does this hold for the AC cascades, whose initiating outages are discrete and whose risk can rest on a few pairs of outages? How many AC runs and how much processor time does an estimate with a 10% CoV need at risks from 5.7e-3 down to 5.8e-7?

**Order of the steps.** The method, its settings, and both scores come from days 1 and 2. Several versions were compared on day 2, where the earlier ones failed at risks near 1e-5. The script with the rules for the outcome was stored on December 14, 2026, before any of its runs on days 3 and 4, and no setting was changed afterwards. All earlier results for these days were known, among them the direct risk of every hour. The evaluation `nested_levels_supplement.py` was stored during the run, when the estimates and the missed failures at 0 to 11 h of day 3 were known. Its part 5 was added after all results and the second calculation. The script `nested_levels_reference.py` prepares 288 million further direct runs for the three dispatches with the lowest risks. These runs were made after the run of `nested_levels.py` had ended, for day 4 on December 14, 2026, and for day 3 on December 15, by a short program that is not part of this repository. It called the function `task` of the stored script with the seeds of the same hour, stored each hour, and printed only run times. The docstring of the script, written before these runs, still says that they have not been made. The outcome of its two rules was computed only after these runs, on December 15, when the runs of day 3 had ended. The version of `nested_levels_supplement.py` stored on December 14, which had no part 5, then compared the estimates with the new runs. The second calculation was run again with them and called the function `tables` of the stored `nested_levels_reference.py` in a process of its own, which printed the outcome of both rules. The present script prints the same lines from the stored runs with `--only_tables`. The next section uses the runs of day 4.

**Setup.**
- *Risks.* Pr(ENS > 500 MWh), stricter rule, at every hour of days 3 and 4 for six dispatches, 288 hourly risks in all. The dispatches are the least-cost dispatch without action, the N-1 dispatch, the verified actions of `n1_dispatch_with_risk_limit.py`, and the variants B, F, and S of `n1_dispatch_double_outages.py`.
- *Scores.* Both were trained on dispatches of days 1 and 2 (`nested_levels_training.py`), with no verified action among them. The first score uses the fast DC model. It ranks the 17,392 families of initiating outages, and the 1,500 first ones get three AC runs each. The losses of these 4,500 AC runs are features of the second score. This screening is made once for each dispatch and hour.
- *Levels.* Families with a high mean second score are drawn more often than in the model, and weights correct for this. A preliminary run of the levels, which makes no AC run, sets thresholds of the second score such that about a tenth of the inputs of a level lie above the next one. The main run has 32,000 inputs at the first level and 8,000 at each further one, which are moved three times in a way that keeps their distribution.
- *AC runs.* An input goes to the AC model with a probability that grows with the square root of its score, and its outcome is weighted by the inverse of this probability. Inputs with a score of at most 0.001 get no AC run, so the estimate leaves out the failures there (missed share).
- *Count.* The CoV of an estimate comes from 10 or 20 independent estimates of each risk, 4,320 in all. The AC runs for a 10% CoV follow from this CoV and the AC runs of one estimate, plus the 4,500 of the screening.
- *Direct runs.* The reference consists of stored direct runs of the earlier studies, 1,000,000 an hour for the least-cost dispatch, 400,000 for the N-1 dispatch, and 500,000 for the others. Of their failures, 22,288 were drawn again from their seeds and scored, for the least-cost dispatch those of the first 100,000 runs. This gives the missed share.

**Result.** By the rule set in advance (upper limit of the power below 0.25), the number of AC runs hardly depends on the risk. It grows like one over the risk to the power 0.104 [0.072, 0.139], where direct Monte Carlo has the power 1. Direct Monte Carlo needs 10 times as many AC runs at risks above 1e-3 and 1,960 times as many at risks below 1e-5. But the estimates miss the failures with a low score, 1.79% [1.62, 1.97] of the direct failures, 7.5% [6.5, 8.7] at risks from 1e-5 to 1e-4, and about half at the worst hours. By the rule for the agreement with direct Monte Carlo, a difference is found (p = 0.002). The gains in AC runs are also not gains in time. At risks above 1e-3, the levels take about twice the processor time of direct Monte Carlo.

| Risk | Number of risks | Further levels, mean | AC runs for a 10% CoV, mean (median) | Direct runs for a 10% CoV, mean | Ratio of the AC runs | Ratio of the processor times | Direct failures missed |
|---|---|---|---|---|---|---|---|
| At least 1e-3 | 30 | 0.4 | 5,012 (4,796) | 4.86e4 | 10 [8, 11] | 0.5 [0.4, 0.7] | 8 of 8,658, 0.1% |
| 1e-4 to 1e-3 | 91 | 1.0 | 5,801 (5,356) | 4.29e5 | 74 [66, 83] | 4.3 [3.7, 4.9] | 214 of 11,260, 1.9% |
| 1e-5 to 1e-4 | 117 | 1.7 | 13,894 (5,627) | 4.16e6 | 299 [171, 537] | 13.9 [8.8, 21.7] | 168 of 2,232, 7.5% |
| Below 1e-5 | 50 | 2.5 | 12,462 (6,310) | 2.44e7 | 1,960 [1,420, 2,980] | 77.9 [55, 115] | 9 of 138, 6.5% |
| All | 288 | | 10,163 | 6.07e6 | 597 [397, 877] | 26.9 [19.1, 37.3] | 399 of 22,288, 1.8% |

The ratios are those of direct Monte Carlo to the levels, for the sums over the risks of a row. They include the screening and leave out the training. Their intervals come from resampled risks and are the outer ends of 2,000 resamples of the script and 20,000 of the supplement. The rows and the direct runs follow from the estimated risks. If the missed failures are added to these risks, direct Monte Carlo needs 544 times the AC runs of the levels for all risks instead of 597 times.
- *Growth with the risk.* Most of the AC runs for a 10% CoV belong to the screening, whose number does not depend on the risk (median 82%). Without it, the power is 0.321 [0.250, 0.392], and a risk ten times smaller needs 0.788 [0.735, 0.839] more levels. If blocks of three hours are resampled together, the interval of 0.104 is [0.065, 0.155]. The rule uses the logarithm of the number of AC runs. The mean number grows faster, with the power 0.223 [0.131, 0.321], since a few risks with a large CoV need many runs. For this mean, the data show only that it grows more slowly than the square root of one over the risk.
- *Single estimates.* The CoV of one estimate is at most 0.132, 0.192, 0.684, and 0.338 in the four classes. At 172 risks it is below 10%, so the count takes less than one estimate there. With at least one whole estimate at every risk, the ratios of the AC runs are 9, 66, 294, and 1,939 in the four classes and 575 for all risks, and those of the processor times 0.5, 3.2, 13.0, 76.0, and 24.3 (second calculation). The ratios in the last row of the table rest mainly on the rarest risks. The median of the ratios of the single risks is 227 for the AC runs and 11.2 for the processor times (second calculation).
- *Training.* Behind the scores are 1,586,128 AC runs of days 1 and 2. With them counted once for all 288 risks, the ratio of the AC runs is 387 instead of 597. The script prints 394, since its count of 1,514,688 runs leaves out those that only helped to choose the inputs of other training runs. AC runs that only served to choose settings are in neither count. Among them is one run of each family at the forecast of the 240 training dispatches, 4,174,080 in all, with which the ratio would be 202. At the 30 risks above 1e-3 alone, the training takes more AC runs than direct Monte Carlo (30 times 4.86e4).
- *Agreement with direct Monte Carlo.* For the 12 pairs of a day and a dispatch, the sum of the 24 estimates is 0.82 to 1.00 times the direct one, and at 11 of them it is smaller. Chi-square is 30.5 with 12 degrees of freedom (p = 0.002, where the rule asks for more than 0.01). The missed failures explain a part of this difference. Against the direct failures above the score limit alone, no difference is found at the 1% level, but the probability is small there too (p = 0.032, and 0.049 by the count of the second calculation). The largest deviations there are ratios of 1.051 (standard error 0.021) for the N-1 dispatch on day 3 and 0.872 (0.050) for the verified actions on day 4. The further direct runs of `nested_levels_reference.py`, 2,000,000 an hour for S, F, and the verified actions on both days, were made after these results. By its rule A2, set in advance, a difference is found against all their failures (chi-square 39.6 with 6 degrees of freedom, p below 0.0001, where the rule asks for more than 0.01). The ratios are 0.844 (standard error 0.047, z -3.33) for S and 0.853 (0.032, z -4.65) for F on day 3, and 0.950 to 0.984 for the other four pairs. Against the new failures with a score above 0.001 alone, the six ratios are 0.976 to 1.154 and no difference is found at the 1% level (chi-square 9.0 with 6 degrees of freedom, p = 0.1745). The differences of S and F on day 3 thus come from the failures that the score misses. For the verified actions on day 4, the ratio above the score limit is 0.991 (0.027) and with all new failures 0.984 (0.027), so the deviation of 0.872 does not recur with the new runs. The largest deviation above the score limit is now 1.154 (0.056, z +2.76), for S on day 3, where the estimate lies above the direct risk.
- *Missed failures.* The missed share is 0.12% for the least-cost dispatch, 2.34% for the N-1 dispatch, 2.20% for B, 2.61% for the verified actions, 7.70% [5.96, 9.76] for F, and 6.48% [4.50, 8.98] for S. These intervals treat the failures as independent, but the missed ones lie at a few hours. If whole hours are resampled, the intervals are wider, [0.7, 3.4]% for all failures, [2.2, 18.2]% for F, and [1.9, 19.8]% for S. The share is 3.8% on day 3 and 0.3% on day 4. At 21 of the 210 hourly risks with at least 10 failures, it lies above 10%, and at 12 of them the whole interval does. At the worst hours, all of them on day 3, the levels miss 21 of 40, 13 of 25, and 11 of 22 failures for F (12, 13, and 11 h), 38 of 76 for B (3 h), and 41 of 109 for the N-1 dispatch (13 h). The rule set in advance, a share below 10%, holds for all failures together, but 91% of them belong to the three dispatches with the larger risks (second calculation). Most of the missed failures go back to single outages that led to no failure in the training. Of the 399 missed failures, 235 contain a branch whose outage alone fails at the same hour and dispatch, but in no AC run of the training. Of the other 21,889 failures, 179 do. Three branches (8-9, 9-10, and 30-38, bus numbers) take part in 211 of the missed failures. In the new direct runs of `nested_levels_reference.py`, the missed share is 7.98% [6.86, 9.21] for S (169 of 2,119 failures), 6.38% [5.55, 7.29] for F (202 of 3,167), and 2.68% [2.10, 3.36] for the verified actions (71 of 2,653), both days together. All three upper limits lie below 10%, so by its rule C2, set in advance, the missed share holds for each of these dispatches. The upper limit for S, 9.21%, lies close to 10%. At 21 of the 127 hourly risks of these runs with at least 10 failures, more than 10% are missed, and at 11 of them the whole interval lies above 10%. The worst hours are again on day 3, with 40 of 67 failures missed for S at 12 h and 16 of 28 for F at 19 h.
- *Rehearsal of a verification.* A sequential test that is valid at any stopping time read the estimates of an hour one after another, at the error level of the verification in `n1_dispatch_with_risk_limit.py`. It needs two declared values, a relative variance of one estimate of at most 0.05 and a missed share of at most 10%. It shows Pr(ENS > 500 MWh) ≤ 1e-4 at 145 of the 288 hours and dispatches and at none whose direct risk lies above this limit. For the verified actions, it does so at 47 of 48 hours, the same ones as with direct runs. It takes 12,207 AC runs there on average, screening included, against 272,255 direct runs (323,271 over all 48 hours), but 458 s of processor time against 271 s. The declared values do not hold everywhere. Of the 145 cases, 14 have an estimated relative variance above 0.05 and 6 a missed share above 10% (95% interval), with up to 21 of 40 failures. The direct risk of these six is at most 8.0e-5, but the test has no stated error level where a declared value fails. This was therefore a rehearsal and no verification.
- *Processor time.* An AC run takes 49.0 ms on average in the estimates, which prefer inputs with a high score, and 5.7 ms in the screening. In the direct runs, of which half have no outage, it takes 0.9 to 2.2 ms. The fast runs of the levels add to this. A new direct run of `nested_levels_reference.py` took 0.83 to 0.95 ms (means of a day and a dispatch, from the second calculation). With these times, direct Monte Carlo needs 27.9 times the processor time of the levels for a 10% CoV, summed over the 144 risks of S, F, and the verified actions, and 35.4 times with the times of the earlier direct runs (both from the second calculation).

**Second calculation with separate code** (it is not part of the repository). It recalculated the risks, the ratios, the missed shares, and the outcomes by the rules from the stored runs. It also drew the direct failures again from their seeds and scored them with its own code for the features. Of its 348,615 comparisons, two lie outside their tolerance. One of the 4,320 estimates differs by 2.1e-5 of its value, and one AC run with the stored probability 1 has 0.997 by this calculation. Four estimates and two screenings, repeated from their seeds with the stored program, are the same. In simulated series of estimates, the sequential test kept its level of 5.2e-4 for a relative variance of 0.05. For 0.1 and 0.2, it accepted a risk at the limit with a probability of up to 1.5e-3 and 2.2e-2. On December 15, the same program was run again, now with the new direct runs for its part on the rules A2 and C2. Its first start stopped at once with an error, since its working folder was missing, and gave no result. The second start recalculated both rules with its own code: a difference by rule A2 (sum of the six squared z-values 39.617) and a missed share that holds for each of the three dispatches by rule C2. Its numbers agree within their tolerances with the lines that the function `tables` of the stored `nested_levels_reference.py` printed in a process of its own. It scored all 7,939 new failures again with its own assembly of the features and found the same first and second scores (442 of them at most 0.001). It ran 300 of these failures again in the AC model and drew the failures with an initiating outage at one hour of each of the six files again from their seeds, all with the same losses. With the new runs as the reference, the rehearsal showed the limit at no hour whose direct risk lies above it (95% interval). The stored direct risks are 1.131 (standard error 0.062) times the new ones for the verified actions on day 4, where the ratio with the stored runs was 0.872, and 0.928 to 1.056 times for the other five pairs. Of its 361,734 comparisons, the same two as before lie outside their tolerance.

**Limits, and what the results do not show.**
- They do not show that the estimates agree with direct Monte Carlo at the lowest risks. With 2,000,000 new direct runs an hour, rule A2 finds a difference, since the estimates of S and F on day 3 are 0.844 and 0.853 times the direct risks. The agreement above the score limit does not cover the missed failures, which the estimates leave out. New direct runs exist only for S, F, and the verified actions, so the other three dispatches are compared with the stored direct runs alone.
- They do not show that several levels give the risk of an hour without direct runs. Nothing in the estimates points to the missed share, which is known here only from the direct runs. At an hour whose outages were harmless on the training days, it can be about a half.
- They do not show that the levels save computing time in the same proportion as AC runs. Below a risk of 1e-5, the ratio is 77.9 in processor time and 1,960 in AC runs.
- The CoV comes from 10 or 20 estimates that share one screening. It covers neither the missed failures nor the errors of the model. How many estimates a 10% CoV needs is known only afterwards.
- They contain no comparison with the multifidelity estimators of the sections above.
- One AC run is one input under both collapse rules, as in the other sections. The cascades that the second rule needs add 24.4% to the AC runs of the estimates.
- The intervals of the ratios treat the 288 risks as independent, although the six dispatches of an hour share their load and solar output. If whole hours are resampled, they are hardly wider ([383, 915] for all risks).
- The results hold for one test system, two test days, at most two outages at the start, and the outage probabilities of the model. They say nothing about systems whose initiating outages cannot be listed.

**Computation.** The runs on both days took 6 h 43 min with 32 processes on a shared machine, 131.2 core-hours for the estimates. The logs are `nested_levels.log`, `nested_levels_supplement.log`, and `nested_levels_training.log` in `logs/ac_model_studies/risk_estimation/`, and the table by hour is `tables/ac_model_studies/day34_ac_nested_levels.dat`. Apart from the numbers marked as second calculation, those that the first log does not hold are in the second one. Both scores are stored in `cascade_models/`. The new direct runs of `nested_levels_reference.py` took 1 h 43 min for day 4 and 1 h 41 min for day 3 with 24 processes on a shared machine, made by the other program. The outcome of its rules A2 and C2 is in `nested_levels_reference.log`, and the comparison of `nested_levels_supplement.py` with these runs in `nested_levels_supplement_new_direct_runs.log`, both in the same folder.

### Several nested levels with a score that every dispatch corrects with its own AC runs, tested on day 4 (`ac_model_studies/risk_estimation/nested_levels_screened.py`)

**Question.** The levels of `nested_levels.py` make no AC run where the second score is at most 0.001, so their estimates leave out the failures there. On day 3, this missed share was 18.6% for F and 21.8% for S, since the score had never seen the branches that are weak in these dispatches. A second version corrects a new score with AC runs of the dispatch and hour itself. Does it miss less than 10% of the failures for every one of the six dispatches on day 4? Do its estimates still agree with direct Monte Carlo, and how many AC runs and how much processor time does an estimate with a 10% CoV need at risks from 5.5e-3 down to 6.7e-7?

**Order of the steps.** The new score was trained on the AC runs of days 1 and 2. Day 3 served as the design day. All its direct failures were used to compare versions of the score, and 13 of its hours to choose the sizes of the screening and of the levels, so results on day 3 are too favorable and are not used here. The declared relative variance of the rehearsal (rule E below) was raised there from 0.05 to 0.10, after the estimates of one design hour had a relative variance of 0.079. The script with the rules for the outcome was stored on December 14, 2026, at 08:01. A second reader then found one error, a count of the training runs that was too small by 380,935, and the corrected script was stored at 10:04. The method, its settings, the seeds, and the rules did not change. The runs on day 4 began at 17:17. When the script was stored, the results of `nested_levels.py` and of earlier studies for day 4 existed, among them the stored direct risk of every hour. By the description of the script, none of them was read for this version, apart from the ranges of the risks over days 3 and 4 that the descriptions of `nested_levels.py` and `nested_levels_reference.py` state. The second reader saw the mean stored direct risk of each dispatch on day 4 in one line of an earlier log, and read a description that names the gain of an earlier method on days 3 and 4. Day 4 is therefore a test day for this method, but not a day without earlier results.

**Setup.**
- *Risks.* Pr(ENS > 500 MWh), stricter rule, for the six dispatches of `nested_levels.py`, now at the 24 hours of day 4 only, 144 hourly risks.
- *Score.* A fast model with corrections: the DC cascade model with a linear reactive balance gets the differences from the AC model in 187 AC states of the dispatch and hour without a cascade, the intact network and each single outage. The first score, 400 boosted trees, gives the probability of failure from 32 features of this fast model and five of the outages. It was trained on the 434,688 AC runs of days 1 and 2 behind `nested_levels.py`.
- *Screening.* For each dispatch and hour, about 1,500 AC runs, drawn where an estimate spends its AC runs, correct the first score. The second score shifts its logit for the dispatch, for the branch that is most loaded at the first topology, and for this branch together with each initiating outage. The shifts are those of a penalized logistic regression with normal priors of standard deviation 1, so a shift stays near 0 without evidence. One screening serves all estimates of a risk.
- *Levels.* The estimator of `nested_levels.py`, whose functions are called without a change, with 320,000 inputs at the first level and 32,000 at each further one (32,000 and 8,000 in the first version), 6,000 inputs in each level of the preliminary run that sets the thresholds (3,000), and a relative variance of 0.04 for the random choice of the AC runs (0.005). Inputs with a second score of at most 0.001 still get no AC run.
- *Count.* 10 estimates of each risk for the least-cost dispatch, the N-1 dispatch, and B, and 20 for the verified actions, F, and S, 2,160 in all. The AC runs for a 10% CoV follow from their CoV as in `nested_levels.py`, plus the AC runs of the screening. The training runs are 860,503: the 434,688 runs, 44,880 AC states of their 240 dispatches, and 380,935 runs behind the earlier scores that chose the training inputs.
- *Direct runs.* The stored direct runs of the earlier studies, as for `nested_levels.py`, and for the verified actions, F, and S also 2,000,000 new direct runs an hour with the functions and seeds of `nested_levels_reference.py`. Those of day 4 were made after the stage `run` of this script and before its stage `direct`, by the program that the section above describes. Of the 225.6 million direct runs, 204 million have their failures scored, 17,915 failures in all (second calculation).
- *Rules set in advance.* A: for each dispatch, the sum of the 24 estimates against the direct one, with all direct failures and with those whose second score exceeds 0.001, "no difference found" if the chi-square probability of the six z-values lies above 1%. B: the slope of the logarithm of the AC runs for a 10% CoV on that of one over the risk, with and without the screening, where direct Monte Carlo has the slope 1. The AC runs "hardly depend on the risk" if the upper end of its 95% interval lies below 0.25, and "grow more slowly than the square root of one over the risk" if it lies below 0.5. C: the missed share is at most 10% for every dispatch if all six exact upper 95% limits lie below 10%. D: the same shares for the score of `nested_levels.py`. E: a rehearsal of the verification of Pr(ENS > 500 MWh) ≤ 1e-4, as in `nested_levels.py`, with the declared relative variance 0.10 and the declared missed share 10%.

**Result.** By the rules set in advance, the estimates agree with direct Monte Carlo (A: p = 0.143 with all direct failures and 0.241 with those above the score limit). The number of AC runs hardly depends on the risk (B). It grows like one over the risk to the power 0.107 [0.031, 0.187] with the screening, and without the screening it grows more slowly than the square root of one over the risk (0.243 [0.128, 0.355]). The missed share stays below 10% for every dispatch (C): 61 of the 17,915 direct failures, 0.34% [0.26, 0.44], and at most 0.85% [0.50, 1.36], for S. The rehearsal shows the limit at 71 of the 144 hours and dispatches, and at none whose direct risk lies above it (E). Direct Monte Carlo needs 1,384 times as many AC runs at risks from 1e-5 to 1e-4 and 2,257 times as many below 1e-5, with the screening and without the training. With the training runs counted once, the ratio for all risks falls from 1,410 to 607. In processor time, the ratios are 26.7 and 112.7, and at risks above 1e-3 the levels take about four times the processor time of direct Monte Carlo (352 s against 87 s).

| Risk | Number of risks | Further levels, mean | AC runs for a 10% CoV, mean (median) | Direct runs for a 10% CoV, mean | Ratio of the AC runs | Ratio of the processor times | Direct failures missed |
|---|---|---|---|---|---|---|---|
| At least 1e-3 | 16 | 0.4 | 2,100 (2,010) | 4.53e4 | 22 [18, 26] | 0.2 [0.2, 0.3] | 4 of 5,380, 0.07% |
| 1e-4 to 1e-3 | 49 | 1.0 | 3,122 (2,909) | 4.2e5 | 135 [114, 159] | 2.2 [1.8, 2.7] | 11 of 8,727, 0.13% |
| 1e-5 to 1e-4 | 56 | 1.6 | 3,094 (2,541) | 4.28e6 | 1,384 [1,189, 1,624] | 26.7 [22.6, 31.5] | 35 of 3,472, 1.0% |
| Below 1e-5 | 23 | 2.5 | 12,644 (3,538) | 2.85e7 | 2,257 [1,337, 5,343] | 112.7 [80.5, 173.3] | 11 of 336, 3.3% |
| All | 144 | | 4,518 (2,663) | 6.37e6 | 1,410 [1,035, 1,941] | 28.6 [18.4, 41.1] | 61 of 17,915, 0.34% |

The ratios are those of direct Monte Carlo to the levels, for the sums over the risks of a row. They include the screening and leave out the training. Their intervals come from 2,000 resamples of the risks. In the last row, the median, the intervals, and the ratio of the processor times come from the second calculation (20,000 resamples). The missed failures of the classes come from the log of `nested_levels_complete.py`, which sorts the same scored failures by the same classes.
- *Missed failures.* The missed share grows as the risk falls, from 4 of 5,380 failures above 1e-3 to 35 of 3,472 (1.0%) from 1e-5 to 1e-4 and 11 of 336 (3.3%) below 1e-5. By dispatch, it is 0.09% for the least-cost dispatch, 0.08% for the N-1 dispatch, 0.22% for B, 0.55% for the verified actions, 0.78% [0.48, 1.20] for F, and 0.85% [0.50, 1.36] for S. It lies above 10% at six hours: F at 8 h (9 of 38 failures) and 23 h (5 of 26), and S at 10 h (1 of 6), 13 h (5 of 49), 20 h (3 of 15), and 21 h (2 of 5). If whole hours are resampled, the intervals are [0.19, 0.56]% for all failures, [0.13, 3.25]% for F, and [0.16, 5.11]% for S (second calculation). At the 24 risks whose direct value lies between half and twice the limit of 1e-4, 1 of 1,366 failures is missed (second calculation).
- *The first version on the same failures.* The score of `nested_levels.py` misses 109 of the 17,915 failures, 0.61% [0.50, 0.73], with 1.36% for F and 1.90% [1.35, 2.60] for S. Its share thus also stays below 10% for every dispatch, so day 4 does not separate the two versions by rule C. On day 3, where the first version missed 18.6% for F and 21.8% for S, the new score missed 2 of 290 and 3 of 119 failures, but it was designed there.
- *Agreement with direct Monte Carlo.* The sums of the estimates are 0.941 to 0.997 times the direct ones, below them for all six dispatches. The largest deviation belongs to the N-1 dispatch, 0.941 (standard error 0.023, z -2.61), and remains against the direct failures above the score limit alone (z -2.58). The six z-values taken together (-2.40), a test that was not set in advance, have a two-sided probability of 0.017 (second calculation). Against the new direct runs alone, the ratios are 0.995 for the verified actions, 0.985 for F, and 0.972 for S (second calculation). At the 114 risks with at least 30 expected direct failures, the single ratios lie between 0.65 and 1.37, their mean on a logarithmic scale is 0.9825 (standard error 0.0080), and their scatter fits chance (chi-square 118.9 with 113 degrees of freedom, second calculation). The direct counts of 8 of the 144 risks lie outside their central 99% range given the estimate, a range that leaves out the error of the estimate.
- *Growth with the risk.* The screening takes a median of 62% of the AC runs for a 10% CoV, and 36% over all risks together (second calculation). If blocks of three hours are resampled together, the interval of the power 0.107 is [0.007, 0.205] (second calculation). The rule uses the logarithm of the number of AC runs. The mean number grows faster: a fit of the mean gives the power 0.244 [0.081, 0.328] with the screening and 0.415 [0.221, 0.511] without it (second calculation). For this mean without the screening, the data do not show that it grows more slowly than the square root of one over the risk. A few risks need many runs. S at 21 h needs 116,097 AC runs for a 10% CoV, and three risks of S need more than 15,000. At 18 risks, the CoV of one estimate is below 10%, so the count takes less than one estimate there, and with at least one whole estimate at every risk, the power is 0.110 [0.036, 0.186] (second calculation).
- *Rehearsal of a verification.* The test shows Pr(ENS > 500 MWh) ≤ 1e-4 for the verified actions at 24 of 24 hours, with 3,935 AC runs on average (836 to 9,340), screening included, 7.3 estimates, and 380 s of processor time an hour. For F and S, it does so at 23 of 24 hours with 12,452 and 20,956 AC runs on average (up to 46,728 and 99,908), for B at one hour, and for the least-cost dispatch and the N-1 dispatch at none. It is never wrong, and no risk has an estimated relative variance above the declared 0.10. But the declared missed share does not hold at every hour where the limit was shown. At 2 hours of F and 4 of S, the direct missed share lies above 10%, and at one hour of F its whole 95% interval does (log of `nested_levels_complete.py`). The test has no stated error level there, so this is a rehearsal and no verification. Since the declared relative variance is twice that of `nested_levels.py`, the counts are not directly comparable with those of the first version. In made-up series with the relative variance 0.1, the test accepted a risk at the limit with a probability of at most 7.7e-5, below its level of 5.2e-4, and with 0.2 and 0.4 with up to 1.4e-3 and 2.2e-2 (second calculation).
- *Processor time.* An AC run takes 20.85 ms in the estimates and 24.31 ms in the screening, with its 187 AC states, against 0.87 to 1.64 ms for a direct run (second calculation). The AC runs of the levels go to inputs near a failure. Measured again at another load of the machine, six estimates, two screenings, and some direct runs took 0.55, 0.49, and 0.57 times their stored processor times, which would make the gains in processor time 1.07 times as large (second calculation).
- *Training.* The 860,503 AC runs behind the score count once for all risks in the ratio of 607. The 1,586,128 runs behind the scores of `nested_levels.py` also contain its screening of the training dispatches, which this score does not need. The stored score was fitted with a design version of the features by programs that are not part of the repository. `nested_levels_screened_training.py`, stored with the script, fits it again from the same 434,688 training runs in 82 s with 5 processes. On every 50th training run, this score differs from the stored one by 2.8e-3 on the mean (absolute difference) and by at most 0.17, since the features differ by rounding (at most 4e-6). No estimate uses the refitted score.
- *Second cascades.* One AC run is one input under both collapse rules, as in the other sections. The cascades that the second rule needs add 9.4% to the AC runs of the estimates.

**Second calculation with separate code** (it is not part of the repository). It checked that the stored files were unchanged and older than the first result. It recalculated all 2,160 estimates from their stored records, the outcomes of the rules A to E, the ratios with 20,000 resamples of its own, the missed shares, and the printed tables line by line. It drew the failures of the first stored direct runs and the new direct runs at 72 hours again from their seeds, ran all 17,915 scored failures again in the AC model, and calculated their scores with its own fast model, features, and trees. One failure with a loading or a feature within rounding of a limit or of a threshold of a tree was left out of the comparison of the scores. Its scores differ by up to 0.013, and it lies on the same side of 0.001. Six estimates and two screenings, repeated from their seeds, gave the same numbers. Of its 512,602 comparisons, none lies outside its tolerance, so it confirms the results. Its own intervals of the ratios of the AC runs are [1,188, 1,612] from 1e-5 to 1e-4 and [1,353, 5,221] below 1e-5.

**Limits, and what the results do not show.**
- They do not show that the levels give the risk of an hour without direct runs. Nothing in the estimates points to the missed failures, which are known here only from the direct runs. The missed share is largest at the rarest risks (3.3% below 1e-5) and at single hours (9 of 38 failures).
- They do not show that the new score misses fewer failures than the first one on a new day in general. On day 4, both stay below 10% for every dispatch, and the new score was designed on day 3.
- Day 4 had been used by earlier studies and by `nested_levels.py`, and their results existed when the script was stored (see the order of the steps).
- They do not show gains of the same size in processor time or with the training counted (607 for all risks).
- The CoV comes from 10 or 20 estimates that share one screening. It covers neither the chance in the screening, nor the missed failures, nor the errors of the model. A new screening of day 3 with other random numbers missed about as many failures (26 of 9,448 against 31), but only 4 of the same ones (description of the script). How many estimates a 10% CoV needs is known only afterwards.
- The ratios compare with direct Monte Carlo, half of whose runs start without an outage and almost never fail. The next section gives the effect of drawing these inputs separately.
- The intervals of the ratios treat the 144 risks as independent, although the six dispatches of an hour share their load and solar output. Those of rule C treat the failures as independent, although the failures of an hour often share their outages.
- The results hold for one test system, one test day, at most two outages at the start, assumed trip thresholds, the outage probabilities of the model, and an AC model that has not been validated against observed cascades.

**Computation.** The stage `run` took 6,898 s (1 h 55 min) with 24 processes on a shared machine, 42.6 core-hours for the estimates. The screening of a dispatch took 1,619 AC runs and 37,271 fast runs on average, 39.3 s and 13.2 s of processor time. The stage `direct` took 24 s and the stage `tables` under a second. The log is `logs/ac_model_studies/risk_estimation/nested_levels_screened.log`, the table by hour is `tables/ac_model_studies/day4_ac_nested_levels_screened.dat`, and the score is `cascade_models/screened_score.npz`. The log `nested_levels_screened_training.log` in the same folder holds the refit. Apart from the numbers marked as second calculation, those that the first log does not hold are in the log of `nested_levels_complete.py` or in the description of the script.

### Nested levels with random AC runs outside them, without a declared missed share (`ac_model_studies/risk_estimation/nested_levels_complete.py`)

**Question.** The estimates of `nested_levels_screened.py` leave out the failures with a score of at most 0.001. A bound on the risk from them therefore needs a declared limit for the missed share, and its guarantee rests on this number. Random AC runs among all other inputs, each counted with the inverse of its selection probability, make this declaration unnecessary and add no bias. How many times fewer AC runs than direct Monte Carlo does this complete estimator need for a 10% CoV on day 4, near 1e-4 and below 1e-5?

**Order of the steps.** The rule for the selection probabilities of the AC runs outside the levels and the share of the variance given to them were chosen on day 3, with all its direct failures and the design estimates of `nested_levels_screened.py`. The script with its rules for the outcome was stored on December 14, 2026, at 14:55, together with a second calculation with separate code, before the run of `nested_levels_screened.py` on day 4 began. By its description, the direct runs and the results of `nested_levels.py` for day 4 were not opened for it. It ran after all stages of `nested_levels_screened.py`, and its second calculation ran right after it.

**Setup.**
- *Estimator.* The estimate of an hourly risk is the sum of two parts. The first is an estimate of `nested_levels_screened.py`, whose expected value is the probability of a failure with a score above 0.001. The second covers all other inputs, with an initiating outage or without one. Inputs are drawn from the model itself, the fast model gives each of them its score s, and an input with a score of at most 0.001 gets an AC run with the selection probability r. A failure found there counts 1/r. Every input belongs to exactly one part, so the sum has the expected value of the risk for any score that is fixed before the parts are drawn.
- *Probabilities.* r = sqrt(max(s, 1e-6)/0.001) for an input with an initiating outage and half of this value for an input without one, so r lies between 0.016 and 1. The outside part gets the share 0.4 of the allowed variance.
- *Count.* For a 10% CoV, an estimate needs the AC runs of the levels over 0.6, those of the outside part over 0.4, and those of the screening. The levels come from the stored estimates of `nested_levels_screened.py`. The outside part needs E[r; outside] E[Y/r; outside] / (0.01 p²) AC runs, with E[r; outside] from 210,000 new inputs in the fast model for each hour and dispatch (30,240,000 in all) and E[Y/r; outside] from the direct failures outside the levels. The ratio to direct Monte Carlo is formed for the sums over the risks of a class. Its 95% interval comes from 20,000 resamples of the estimates and of these failures, with one further failure added for its lower end. A straight line through the efforts of the risks between 3e-5 and 3e-4 gives the ratio at exactly 1e-4.
- *Real runs.* At 12 risks fixed in advance, the verified actions and the N-1 dispatch at 2, 6, 10, 14, 18, and 22 h, every stored estimate got an outside part of its own with real AC runs, and 10,000,000 further inputs at each risk tested the outside part alone.
- *Rules set in advance.* A: near 1e-4, "at least a hundredfold fewer AC runs without a declared share" if the lower end of the 95% interval of the ratio for the risks between 3e-5 and 3e-4, training runs not counted, lies above 100, and "in part" if only the ratio itself does. B: the same words for the risks below 1e-5. C: the sum of the 12 complete estimates against that of the direct risks, and the direct failures outside the levels at these risks against the number that the outside parts predict, each "no difference found" at the 1% level.

**Result.** By rule A, yes: at risks between 3e-5 and 3e-4, the complete estimator needs 319 [236, 371] times fewer AC runs than direct Monte Carlo, without a declared missed share and with the training runs not counted. At a risk of exactly 1e-4, the ratio is 249 [214, 274]. By rule B, no: below 1e-5 the ratio is 22 [7, 83], against 2,257 for the levels alone, which miss the failures outside. By rule C, no difference was found. The 12 complete estimates sum to 0.988 times the direct risks (z -0.19), and the outside parts predict 5.9 (standard error 1.5) direct failures outside the levels, where the direct runs hold 6. With the 860,503 training runs counted once, the ratio between 3e-5 and 3e-4 is 69 [64, 71].

| Risk | Number of risks | Direct failures outside the levels | AC runs for a 10% CoV, mean (levels, outside, screening) | Ratio of the AC runs | With the training runs | Levels alone | Ratio of the processor times |
|---|---|---|---|---|---|---|---|
| At least 1e-3 | 16 | 4 of 5,380 | 2,379 (678, 8, 1,693) | 19 [18, 20] | 1 [1, 1] | 22 | 0.2 [0.1, 0.2] |
| 1e-4 to 1e-3 | 49 | 11 of 8,727 | 4,144 (2,393, 64, 1,686) | 101 [90, 110] | 19 [19, 20] | 135 | 1.5 [1.3, 1.6] |
| 1e-5 to 1e-4 | 56 | 35 of 3,472 | 27,379 (2,507, 23,283, 1,589) | 156 [92, 259] | 100 [69, 134] | 1,384 | 13.6 [11.4, 15.7] |
| Below 1e-5 | 23 | 11 of 336 | 1,285,745 (18,584, 1,265,667, 1,494) | 22 [7, 83] | 22 [7, 75] | 2,257 | 7.5 [2.7, 22.4] |
| 3e-5 to 3e-4 | 54 | 6 of 4,108 | 4,370 (2,061, 670, 1,640) | 319 [236, 371] | 69 [64, 71] | 484 | 5.1 [4.6, 5.6] |
| All | 144 | 61 of 17,915 | 217,684 (4,833, 211,232, 1,619) | 29 [11, 95] | 28 [11, 87] | 1,410 | 7.0 [3.3, 12.8] |

The ratios are those of direct Monte Carlo to the complete estimator, for the sums over the risks of a row. They include the screening. The numbers of estimates and inputs are not rounded, and the second cascades are not counted. The column of the training runs adds the 860,503 AC runs behind the score once to each row. The column of the levels alone gives the ratios of `nested_levels_screened.py`, whose estimates miss the failures outside. The processor times use 1.66 and 0.77 ms for an AC run of an input outside the levels with and without an outage, timed on day 3.
- *Where the AC runs go.* Of the new inputs, 99.26% lie outside the levels, and one new input needs E[r; outside] = 0.0337 AC runs on the mean. None of the 61 direct failures outside the levels started without an outage. Their 1/r is 2.46 on the mean and at most 11.8. Below 1e-5, the outside part takes 1,265,667 of the 1,285,745 AC runs of a mean risk. The outside part needs inputs in proportion to one over the risk, as direct Monte Carlo does, so its ratio cannot grow at rarer risks like that of the levels alone. With r = 1 at every input with an outage outside the levels and 0.5 at every input without one, the ratios would be 167 [84, 266] between 3e-5 and 3e-4 and 4 [1, 13] below 1e-5.
- *Stricter counts.* With whole numbers of estimates and inputs, the ratio between 3e-5 and 3e-4 is 299, and 272 if the second cascades of the levels and of the screening count as further runs. A kind of failure that is not among the 17,915 direct failures has a share of at most 1.67e-4 of the risk. If it exists and has the smallest r, the ratio is 252, and 281 if it has an initiating outage. Other shares of the variance for the outside part, from 0.2 to 0.7, give ratios of 227 to 324 between 3e-5 and 3e-4 and of 11 to 37 below 1e-5.
- *Real runs.* At 18 h of the verified actions, the outside parts found 15 failures in 15,050,340 inputs, and the CoV of the complete estimates is 0.214, against 0.149 for the levels alone. At the other 11 risks, it equals that of the levels alone to three digits. With all inputs of the outside parts, the 12 risks sum to 0.991 times the direct ones (z -0.21). The real runs made 5,681,623 AC runs outside the levels, where 5,679,324 were expected.
- *Rehearsal with larger declared shares.* For the estimates of `nested_levels_screened.py` without an outside part, the declared missed shares 0.1, 0.2, 0.3, 0.4, and 0.5 let the test show the limit for the verified actions at 24, 24, 24, 20, and 16 of 24 hours, and it was never wrong. At the declared share 0.1, the direct missed share lies above it at 2 hours of F and 4 hours of S, at one hour of F with its whole 95% interval. From 0.2 on, no whole interval lies above the declared share, and from 0.4 on, no direct share does.

**Second calculation with separate code** (it is not part of the repository). It was stored with the script before the run. From the stored results, it recalculated the ratios and their intervals, the outcomes of the rules, the rehearsal, and the comparison with the real runs. It also calculated E[r; outside] again at six risks and 1,232 scores of direct failures, and it ran the 61 failures outside the levels again. All its 1,662 comparisons agree, so it confirms the results, for example 318.6 [237.2, 371.6] between 3e-5 and 3e-4, 248.7 [213.1, 274.3] at 1e-4, and 22.2 [7.2, 85.0] below 1e-5.

**Limits, and what the results do not show.**
- Few failures lie outside the levels, 61 on the whole day, 6 of them between 3e-5 and 3e-4 and 11 below 1e-5. The ratios rest on them. With few such failures, the ratio itself is too large on the mean, below 1e-5 by about 20% with ten failures and by about 50% with three (simulated days in the description of the script), so the lower end of an interval is the number to rely on.
- The intervals hold for the risks of this day. They do not cover another day whose outages the score misjudges.
- The complete estimator needs no declared missed share. A bound with a stated confidence still needs a declared or bounded relative variance, and a kind of failure that no run has met is missing in a measured variance as well.
- The ratios are those of direct Monte Carlo, half of whose runs start without an outage and almost never fail. By the description of the script, direct Monte Carlo that draws these inputs separately needs 0.52 times as many runs, so all ratios against it would be about half as large. The ratios of the section above use the same count of direct runs.
- The numbers of estimates and inputs for a 10% CoV are taken as known, while a user has to find them from the runs. The processor times come from programs that ran at different loads of the machine, and the time of the training runs is not counted.
- The test with real runs has little power, since only about six direct failures outside the levels were expected at the 12 risks.
- The results hold for one test system, one test day, assumed trip thresholds and outage probabilities, and an AC model that has not been validated against observed cascades. The 144 risks of the day are not independent.

**Computation.** The 30,240,000 new inputs took 57 s and the real runs 680 s (4.47 core-hours), with 24 processes on a shared machine. The script reads the stage results of `nested_levels_screened.py` and does not repeat them. The log is `logs/ac_model_studies/risk_estimation/nested_levels_complete.log`, whose first line gives the first 12 digits of the SHA-256 of the stored versions of the three scripts, and the table by hour is `tables/ac_model_studies/day4_ac_nested_levels_complete.dat`.

### Importance sampling guided from hour to hour by the failures of the earlier hours (`ac_model_studies/risk_estimation/warm_start_ac.py`)

**Question.** The failures of the AC model at one hour show where those of the next hour may lie. But the commitment of the units and the threshold change in steps, so the failure region can jump, while the failures of the benchmark of `warm_start.py` drift smoothly. Over the 24 hours of a day, how many AC runs does importance sampling need whose mixture is fitted to the runs of the earlier hours, compared with direct Monte Carlo, for a 10% CoV at each hour? At which hours does it fail, and what does a preset rule that replaces it there give?

**Order of the steps.** All settings were chosen on day 3. The script with the rules for the outcome was stored on December 13, 2026, before any AC run or analysis of a warm start on days 4, 5, and 6. The test on these days ran once, and no setting was changed afterwards. All earlier results for the four days were known, among them the thresholds, the risks, and the AC runs of estimator A at each hour.

**Estimator W.** At each hour, 20,000 inputs are drawn from a mixture over the 17,392 initiating families, the AC model runs on every one, and each failure counts with its weight w, the probability of its family in the model over that in the mixture. Of the inputs, 10% follow the model, 5% are single outages and 20% pairs of outages with equal probabilities, 25% are pairs in proportion to the shares of their two branches in the earlier near failures (losses above half the new threshold), and 40% are families in proportion to their probability times the square root of k/(n + 1), with n earlier runs of the family and k near failures among them. An earlier hour counts half as much for every unit whose commitment differs. The errors of load and solar output keep their distribution. The mixture depends on earlier runs alone, so the estimate is unbiased, and w is at most 1.1 for a pair, 3.3 for a single outage, and 10 without an outage.

**Start.** The 20,935 AC runs of days 1 and 2 that trained the score of `random_accurate_runs_small_set.py` form a library that starts the chain. They stay in the mixture of every hour with the further factor 0.3, and their number is counted once. The chain itself uses neither the score nor the fast model, but both had helped to choose the inputs of the library.

**Comparisons.** L uses the library alone and not the earlier hours of the day. D has no library and starts from the 1,000,000 direct runs of the first hour, which are counted. P is D with the runs of the hour before alone. A is the unbiased multifidelity estimator with the score that the same 20,935 runs trained (see the section on `random_accurate_runs_small_set.py`).

**Rule for abrupt changes (W+, D+).** A family is new at an hour if none of its earlier runs was a near failure. If new families hold more than 30% of the weights of the runs with a loss between half the threshold and the threshold, estimator A gives the estimate of this hour. The 20,000 runs of the chain are still counted. The rule does not look at the failures, since a choice by them would bias the estimates that remain.

**Count.** As in `random_accurate_runs_gains.py`, the runs needed follow from the failures of the 1,000,000 direct runs at each hour, since a chain that misses failures looks precise in its own runs. Direct Monte Carlo needs 100 (1/p - 1) runs, and a mixture 100 (m/p - 1), with p the share of the failures and m the mean of w over them. W is the mean over four independent chains, and D and P are one chain each. The intervals come from 4,000 resamples with Poisson counts of the direct failures. Those of W also draw the chains with replacement.

This count takes the runs that a 10% CoV needs at each hour, which are known only afterwards. Every chain made 20,000 runs at each hour, and these runs guide the later hours. The stricter count therefore takes at least 20,000 runs of W at each hour. At 27 of the 69 hours of the test days, a 10% CoV needs more than 20,000 runs of W, and the CoV with 20,000 runs is up to 17%.

**Result.** By the rules set in advance, W needs fewer AC runs than direct Monte Carlo on all three test days, also by more than a factor of ten, and it needs more at no hour. With the library, the ratios are 41.3, 40.3, and 37.2 by the stricter count and 53.2, 53.7, and 42.5 if only the runs needed are counted. The earlier hours (W against L) and the library (W against D) both lower its runs on all three days. Most of the gain comes from the library. The earlier hours add a factor of 1.15, 1.16, and 1.22 by the stricter count and of 1.48, 1.55, and 1.39 by the runs needed. The rule for abrupt changes does not lower the runs of W, but it lowers those of D on all three days. W is not shown to need fewer AC runs than the multifidelity estimator (A) on any day. A needs fewer than W on one of the three days by the runs needed and on all three by the stricter count.

| Ratio | Day 3 (design) | Day 4 | Day 5 | Day 6 | Days 4 to 6 |
|---|---|---|---|---|---|
| Direct Monte Carlo over W, with the library | 46.1 [42.3, 49.8] | 53.2 [50.2, 56.3] | 53.7 [49.8, 57.3] | 42.5 [39.9, 45.3] | 50.7 [48.7, 52.7] |
| The same, with the library used but its runs not counted | 48.2 [44.1, 52.2] | 55.7 [52.5, 59.1] | 56.6 [52.2, 60.5] | 44.2 [41.4, 47.2] | 51.5 [49.5, 53.5] |
| The same, with the library and at least 20,000 runs counted at each hour | 37.8 [35.2, 40.1] | 41.3 [39.4, 43.3] | 40.3 [38.0, 42.6] | 37.2 [35.1, 39.6] | 40.5 [39.2, 41.9] |
| Direct Monte Carlo with an initiating outage only over W, with the library | 23.0 [21.2, 24.9] | 26.6 [25.1, 28.2] | 26.9 [24.9, 28.6] | 21.3 [20.0, 22.7] | 25.4 [24.4, 26.3] |
| Direct Monte Carlo over L (library alone) | 27.3 [26.0, 28.7] | 35.8 [34.3, 37.4] | 34.7 [32.7, 36.5] | 30.5 [28.9, 32.2] | 34.2 [33.2, 35.3] |
| Direct Monte Carlo over D (no library) | 6.5 [5.8, 7.3] | 6.4 [5.7, 7.1] | 8.2 [7.3, 8.8] | 5.1 [4.5, 5.7] | 6.3 [5.9, 6.7] |
| The same, after the first hour | 9.7 [8.4, 11.3] | 9.3 [8.3, 10.5] | 12.3 [10.7, 14.1] | 6.2 [5.4, 7.3] | 8.5 [7.9, 9.3] |
| Direct Monte Carlo over P (no library, hour before alone) | 4.7 [4.2, 5.2] | 3.2 [2.9, 3.4] | 4.7 [4.3, 5.1] | 3.7 [3.4, 4.1] | 3.7 [3.6, 3.9] |
| Direct Monte Carlo over a mixture that learns nothing (added) | 2.8 [2.7, 2.9] | 2.6 [2.5, 2.8] | 3.0 [2.9, 3.1] | 2.5 [2.3, 2.6] | 2.7 [2.6, 2.8] |
| Direct Monte Carlo over W+ (W with the rule) | 44.3 [41.0, 47.7] | 48.9 [46.5, 51.6] | 53.7 [49.8, 57.3] | 43.4 [40.9, 46.0] | 49.7 [47.9, 51.5] |
| Direct Monte Carlo over D+ (D with the rule) | 8.8 [7.8, 9.9] | 8.1 [7.2, 9.1] | 9.8 [8.8, 10.6] | 8.7 [8.1, 9.4] | 8.8 [8.3, 9.3] |
| Direct Monte Carlo over A (multifidelity estimator) | 56.0 [51.2, 61.4] | 54.1 [46.5, 62.9] | 57.1 [50.3, 64.9] | 61.2 [55.5, 67.6] | 59.3 [54.9, 64.3] |
| L over W | 1.69 [1.58, 1.80] | 1.48 [1.43, 1.54] | 1.55 [1.49, 1.61] | 1.39 [1.35, 1.45] | 1.48 [1.45, 1.52] |
| L over W, with at least 20,000 runs of W counted at each hour (added) | 1.38 [1.30, 1.46] | 1.15 [1.10, 1.20] | 1.16 [1.12, 1.21] | 1.22 [1.18, 1.27] | 1.18 [1.16, 1.21] |
| D over W | 7.12 [6.32, 8.05] | 8.36 [7.48, 9.41] | 6.59 [5.98, 7.44] | 8.41 [7.46, 9.45] | 8.10 [7.58, 8.70] |
| W over W+ | 0.96 [0.94, 0.99] | 0.92 [0.90, 0.94] | 1.00 [1.00, 1.00] | 1.02 [0.99, 1.05] | 0.98 [0.97, 0.99] |
| D over D+ | 1.36 [1.25, 1.49] | 1.27 [1.20, 1.35] | 1.21 [1.13, 1.30] | 1.72 [1.54, 1.94] | 1.41 [1.34, 1.49] |
| A over W | 0.82 [0.74, 0.92] | 0.98 [0.84, 1.14] | 0.94 [0.82, 1.08] | 0.69 [0.62, 0.78] | 0.86 [0.79, 0.93] |
| A over W, with at least 20,000 runs of W counted at each hour (added) | 0.68 [0.61, 0.74] | 0.76 [0.65, 0.89] | 0.71 [0.62, 0.81] | 0.61 [0.55, 0.68] | 0.68 [0.63, 0.74] |
| A over W+ | 0.79 [0.71, 0.88] | 0.90 [0.78, 1.05] | 0.94 [0.82, 1.08] | 0.71 [0.64, 0.79] | 0.84 [0.77, 0.91] |
| Processor time, direct Monte Carlo over W, with the library | 2.8 [2.7, 3.0] | 2.9 [2.8, 3.1] | 3.1 [3.0, 3.3] | 2.9 [2.8, 3.0] | 4.4 [4.2, 4.6] (added) |
| Hours with more AC runs than direct Monte Carlo (W, D, P) | 0, 2, 2 | 0, 0, 2 | 0, 0, 0 | 0, 2, 1 | 0, 2, 3 |

The runs of the library are counted for W, W+, L, A, and D+, except in the second line, and the 1,000,000 direct runs of the first hour for D, D+, and P. For the three days together, the library is counted once. The figures of day 3 come from new chains, but the settings were chosen on this day. The entries marked as added were calculated after the results had been read, and the script does not print them. The two rows with at least 20,000 runs of W follow from the third line and the lines of L and A, with the same resamples. The mixture that learns nothing is the one of the script as long as no near failure is known (5% of the inputs without an outage, 7.5% single outages, and 87.5% pairs).

The intervals of D, P, and D+, and of the ratios with them, hold for the one chain that was run and leave out the variation between chains. A second chain D with other seeds gave 4.9, 7.2, and 4.6 on the test days and 5.3 for the three days together. It needed more runs than direct Monte Carlo also at 12 h and 13 h of day 4 (ratios of 0.73 and 0.85). In 60 further chains for each day, whose losses were drawn from the stored runs of the same hour and family, the ratio of a test day has a standard deviation of 0.5 to 0.8 for D and 0.3 to 0.4 for P. Their median for the three days together is 6.0 for D and 4.1 for P, so the 3.7 of P in the table is a low value.

**What the library and the earlier hours contribute.**
- Most of the gain of W comes from the library. The library alone (L) gives ratios of 35.8, 34.7, and 30.5 on the test days. The earlier hours of the day lower its runs further, by a factor of 1.48, 1.55, and 1.39. These factors count only the runs needed at each hour. With at least the 20,000 runs that each chain made, they are 1.15 [1.10, 1.20], 1.16 [1.12, 1.21], and 1.22 [1.18, 1.27]. By this count, W needs more AC runs than the library alone at 9, 9, and 3 hours.
- Without the library, the runs of the earlier hours alone (D) give ratios of 6.4, 8.2, and 5.1, and of 9.3, 12.3, and 6.2 if the first hour with its direct runs is left out. With the hour before alone (P), they are 3.2, 4.7, and 3.7. A part of this needs no learning, since the mixture that learns nothing already gives 2.6, 3.0, and 2.5. D needs 2.4, 2.7, and 2.0 times fewer AC runs than this mixture, and P 1.2, 1.6, and 1.5 times fewer.
- New families, those without an earlier near failure, cause this difference. After the first hour, they hold 7%, 3%, and 7% of the direct failures for W and 24%, 17%, and 16% of its AC runs. For D, they hold 27%, 15%, and 32% of the failures and 90%, 89%, and 94% of the runs.
- One reason why the library helps on other days is that the same few branches matter. Nine of the 186 branches take part in 92% to 96% of the direct failures on each of the four days (calculated after the results had been read).

**Hours with small ratios and their causes** (ratios by hour without the library in the count).
- W needs fewer AC runs than direct Monte Carlo at every hour of the four days. Its smallest ratios are 28.7 (8 h), 29.2 (17 h), 33.0 (18 h), and 34.1 (19 h) on day 4, 29.6 (17 h), 32.1 (3 h), 37.5 (21 h), and 40.1 (1 h) on day 5, 17.4 (0 h), 18.9 (11 h), 26.1 (17 h), and 27.2 (18 h) on day 6, and 21.3 (11 h) and 25.6 (12 h) on day 3. The medians over the hours of the test days are 60.3, 60.3, and 46.6.
- At 0 h, W has the library alone. At most of the other hours, a few pairs of outages cause a large part of the runs, although the chain had drawn few runs of them and often no near failure. At 17 h of days 4, 5, and 6, for example, new pairs hold 30%, 48%, and 31% of the weights of the failures. The pair of branches 27-28 and 30-17 (bus numbers) alone holds 27%, 16%, and 14% (4, 7, and 3 direct failures), after 19 to 35 earlier runs in each chain.
- By the direct failures, the earlier hours do not help at 9 h of day 3 and at 12 h and 18 h of day 4. W needs 3%, 13%, and 2% more AC runs there than the library alone. Other direct runs of day 4 give 12% more at 12 h but fewer at 18 h.
- Without the library, single hours gain nothing. Direct Monte Carlo needs fewer AC runs than D at 9 h and 15 h of day 3 and at 15 h of day 6, and fewer than P at 9 h and 15 h of day 3 and at 12 h and 13 h of day 4 (ratios of 0.7 to 1.0). At these five hours, the threshold is 3,750 or 4,000 MWh, and at four of them it had risen by at least 2,000 MWh since the last hour compared. More than 85% of the AC runs are due to the single outages of branches 63-59 and 63-64, which cause 29% to 39% of the failures. Each of them fails with a probability of only 1% to 7%. A chain draws each of them about eight times an hour as long as it has seen no near failure, and until then their failures keep the largest weight of 3.3. The library holds 55 or more near failures of each at these thresholds, so W has no such hour. The same two outages cause most AC runs of D at 9, 11, 12, and 13 h of day 6, where its ratio is 1.5 to 2.6.
- D and P also need more than direct Monte Carlo at 0 h of day 6 (ratio 0.9). This comes from the count alone, since the 1,000,000 direct runs of the first hour are more than the 925,826 that a 10% CoV takes there.
- After larger changes of the commitment, the ratios tend to be smaller, but the relation is loose. The rank correlation between the number of changed units and the ratio is -0.39, -0.68, and -0.39 for W on the test days and -0.38, -0.44, and -0.28 for P. On day 3 it is -0.09 and 0.01.
- Four hours are left out, since the direct runs have fewer than 50 failures at the nearest threshold (41 at 7 h of day 3, 46 at 2 h of day 5, and 38 and 45 at 10 h and 14 h of day 6). With the mixtures from the earlier hours, the ratio of W would be 56.6, 65.5, 32.3, and 35.3 there. At both hours of day 6, the library alone would need fewer runs than W (ratios of 43.4 and 48.7), and D would need more than direct Monte Carlo (0.88 and 0.75). With these hours, the ratio of W with the library would be 46.9 on day 3, 54.6 on day 5, and 40.6 on day 6.

**Rule for abrupt changes.** For W, the rule replaces all four chains at 3 h of day 4 and one or two of them at 9 h and 12 h of day 4 and at 0 h and 11 h of day 6. The ratio of the runs of W to those of W+ is 0.92 [0.90, 0.94], 1.00, and 1.02 [0.99, 1.05]. The rule makes W worse on day 4, since the 20,000 runs of the chain are still counted and W needs only about 3,000 to 16,000 runs at these hours. It acts at only two of the twelve hours of the test days that are named above for their small ratios (0 h and 11 h of day 6). For D, the rule acts at seven, two, and five hours and lowers the AC runs by a factor of 1.27, 1.21, and 1.72. D+ stays far below W and A (ratios of 8.1, 9.8, and 8.7), and so does P with the rule (P+, 8.6, 6.5, and 5.9). The rule misses 15 h of day 6, at which D needs more AC runs than direct Monte Carlo.

**Comparison with the multifidelity estimator (A).** The AC runs of A are 0.98 [0.84, 1.14], 0.94 [0.82, 1.08], and 0.69 [0.62, 0.78] times those of W on the test days and 0.86 [0.79, 0.93] times for the three days together. W needs fewer than A at 11, 11, and 3 hours. With at least 20,000 runs of W counted at each hour, A needs fewer AC runs than W on all three test days, 0.76, 0.71, and 0.61 times and 0.68 [0.63, 0.74] times for the three days together. The ratio of A on day 5 is probably too high (see the second calculation in the section on `random_accurate_runs_small_set.py`), which does not change this picture. Both estimators are unbiased. The estimator with one level of the score, which leaves out the failures below the level, needs far fewer AC runs than both (ratios of 144.6 and 152.4 on days 5 and 6).

**Movement of the failure region.** On the test days, 61%, 67%, and 55% of the direct failures belong to a family that had already failed at the hour before, and 95%, 96%, and 97% contain a branch of such a failure. If another failure of the same hour takes the place of the hour before, the shares are 84%, 90%, and 85% for the family and 100% for the branch. The limited number of failures thus explains a part of the missing share, and the movement of the failure region the rest. The region moves mainly between pairs of outages that share a few branches.

**Tests of the chains.** The estimates of the four chains W agree with those of direct Monte Carlo. Chi-square is 29.6 over 24 hours (p = 0.20), 23.8 over 23 hours (p = 0.41), and 12.1 over 22 hours (p = 0.96), and the largest |z| is 2.46 (14 h of day 4). The sum of the hourly risks is 0.995, 1.043, and 0.977 times the direct one (standard errors 0.021, 0.022, and 0.023). On day 5, the sum is about two standard errors high. The AC runs that the chains predict from their own failures are 1.07, 0.89, and 0.99 times those from the direct failures. The variance between the four chains is 0.89, 0.91, and 0.72 times the calculated one, and 0.83 times for the three days together (standard error 0.11).

The chains without library can look precise and miss failures (calculated after the results had been read). With the standard errors that they state, chi-square is 50.6, 26.0, and 45.3 for D and 106.5, 43.3, and 101.0 for P (23, 22, and 21 hours). At one hour of the test days for D and at six for P, the estimate lies more than three standard errors of the difference below the direct risk, at 0.18 to 0.63 times its value. The standard error that the chain states is 6.7 to 10.4 times smaller there than the one from the direct failures. The rule for abrupt changes replaces six of these seven hours. No single chain W differs by more than three of these standard errors at any hour of the test days.

**Processor time.** For the same precision, direct Monte Carlo takes 2.9 [2.8, 3.1], 3.1 [3.0, 3.3], and 2.9 [2.8, 3.0] times the processor time of W with the library, and 5.7, 6.4, and 5.3 times that without it. By the stricter count, the ratios with the library are 2.6, 2.8, and 2.7. For the three days together, with the library counted once, they are 4.4 by the runs needed and 3.8 by the stricter count. The gain in time is much smaller than the gain in AC runs, since half of the direct runs have no outage and most others end early. A run of W takes 8.4 to 9.3 ms on average, and a direct run about 1 ms. For A, the gain in time is smaller still. By the times of its own stage, direct Monte Carlo takes 2.3 and 1.9 times the processor time of A with its training runs on days 5 and 6, since A runs the fast model on about 95 million inputs a day.

**Second calculations** (after the results had been read; they are not part of the repository).
- Separate code for the main count gave the same numbers from the stored runs, and the AC runs of A on days 5 and 6 equal those of `tables/ac_model_studies/day56_ac_routing_small.dat` at all 45 hours. Two further calculations found the same numbers, one of them with code that does not use the script. Of the AC runs of the stored chains, 10,200 were made again and gave the same losses.
- The stored runs of the multifidelity estimator (3,000,000 inputs at each hour) hold about twice as many failures as the direct runs. With them in place of the direct failures, and with the chains fixed, the ratio of direct Monte Carlo to W with the library is 51.4 [48.6, 55.9], 58.7 [56.5, 61.0], and 40.2 [37.9, 42.9] on the test days and 50.0 [48.4, 52.1] for the three days together. For D, it is 5.3, 7.8, and 4.1, and 5.3 [4.9, 5.7] together, which is lower than in the table.
- Other direct runs at the 69 hours (58.4 million with other seeds, from second calculations of earlier sections) agree with the table. They give 52.7, 56.2, and 41.1 for W with the library and 50.5 [48.1, 52.9] together, and 6.3, 7.7, and 5.1 for D and 6.2 [5.7, 6.7] together. By the stricter count, L over W is 1.21, 1.18, and 1.23, and 1.21 [1.18, 1.25] together.
- Two new chains W with other seeds give 54.3, 54.0, and 42.4 with the library and 51.1 [49.3, 53.1] together. By the stricter count, they give 41.8, 40.4, and 37.1 and 40.7 [39.4, 42.0] together.
- Other libraries were tried with chains whose losses were drawn from the stored runs. With two new libraries of the same design, the ratio of W is 51.8 and 52.5 for the three test days, against 51.2 with the library of the study. On day 3, it is 48.3 and 32.9, against 47.4. With eight random parts of the 163,822 earlier training runs, each about as large as the library, it is only 29 to 45 for the three test days. Fewer of these runs (15% against 20%) lose more than 500 MWh.

**Settings tried on day 3.** The numbers are ratios of direct Monte Carlo to W over the 23 hours of day 3, without the library in the count. Most of them come from refits of the mixture to the stored runs of one chain, so they share the same random numbers and differ by chance less than new chains would. New chains were run for the first form (one), for the second form with 20% for equal pairs (one with and one without the library), and for the final settings.
- *First look,* before this study, at the stored direct failures of day 3: 30% of the inputs from the model, and the rest from the shares of the families and of the branches in the failures of the hour before alone. The ratio was 4.6 and 4.8 (two divisions of the rest) over the hours after the first, with two hours at which direct Monte Carlo needs fewer runs. With 10%, 20%, and 50% of the inputs from the model, it was 1.8, 3.1 to 3.4, and 6.4.
- *First form.* The three broad parts and one learned part, in proportion to μ times the square root of a failure probability that was shrunk toward an estimate from the two branches of a family. A chain of 20,000 runs an hour with 35% for equal pairs, prior weight 1, near failures above 0.7 of the threshold, factor 0.7 for a changed unit, and factor 1 for the library gave 16.6. Refits with one change each: equal pairs 20%, 50%, 65%, 75%: 19.1, 13.6, 9.9, 6.9; prior weight 0.3, 3, 10: 17.9, 15.1, 13.5; near failures above 0.5, 0.85, 1 times the threshold: 17.5, 17.9, 12.3; factor for a changed unit 0.5, 0.85, 1: 16.9, 15.7, 14.2; factor for each hour of age 0.5, 0.8: 14.9, 15.8; factor of the library 0.1, 0.3: 17.3, 17.2; equal single outages 2%, 10%: 17.0, 15.5; part of the model 5%, 20%: 17.6, 14.2. Library alone, in four settings: 8.2 to 11.5.
- *Second form,* with a part of its own (20%) for the pairs of known branches, in proportion to the sum of the failure rates of the two branches: 23.6. Square root of the sum, number of failed partners: 21.2, 21.7. Equal pairs 20%, 50%: 24.1, 18.7. Part of the branches 5%, 10%, 30%: 18.3, 21.0, 22.7. Prior weight 0.3, 3, 10: 23.4, 23.8, 23.8. Near failures above 0.5, 0.85, 1: 30.4, 22.5, 13.6. Factor for a changed unit 0.5, 0.85, 1: 26.5, 20.5, 17.2. Factor for each hour of age 0.5, 0.8: 22.3, 23.0. Factor of the library 0, 0.1, 0.3: 9.8, 26.7, 25.5. Equal single outages 2%, 10%: 23.7, 22.3. Part of the model 5%, 20%: 24.5, 20.4.
- *Second form with near failures above 0.5, factor 0.5 for a changed unit, factor 0.3 for the library, and 25% each for equal pairs and for the branches:* 40.4. Part of the branches 15%, 35%: 39.4, 36.6. Equal pairs 10%, 20%, 35%: 47.3, 43.1, 33.8. Factor for a changed unit 0.3, 0.7, 0.85: 36.8, 38.2, 34.0. Factor of the library 0.1, 1: 40.8, 37.6. Prior weight 0.3, 3: 40.2, 40.0. Near failures above 0.4, 0.6: 39.9, 35.4. Part of the model 5%: 43.5. Equal single outages 2%: 42.4. Factor for each hour of age 0.5, 0.8: 38.5, 39.6. Library alone with factor 0.5, 0.7, 1 for a changed unit: 24.8, 23.5, 17.5. 1,000, 2,000, 5,000, 10,000 runs an hour: 29, 32, 35, 37. The branch part as a shrunken estimate for every pair, in 21 settings: 25.5 to 36.8, and with 2,000, 5,000, and 10,000 runs an hour 26, 28, and 30.
- *The same with 20% for equal pairs:* 43.1, and 49.0 in a new chain. Square root of the sum, number of failed partners: 35.2, 35.8. Part of the model 5%, 2%: 45.9, 47.5. Equal single outages 2%, 10%: 44.9, 39.8. Part of the branches 20%, 30%, 40%: 42.6, 42.3, 37.9. Without the library and from the last 1, 2, 3, 6, or all earlier hours: 8.2, 10.1, 10.7, 15.5, 17.7, and 18.3 and 19.0 for all hours with factor 0.7 and 1 for a changed unit. With the library and the hour before alone: 37.3. A chain without library that started from the direct runs of the first hour, with factor 0.7: 8.0.
- *Branches by their shares in the near failures instead of their failure rates:* 42.4 to 46.4 in four variants, 29.5 to 43.1 with other values of the factors, parts, and prior weight, and 34.9 and 39.4 with the power 0.5 and 0.75 of the sum.
- *Final form:* 45.7. Part of the model 5%, 20%: 48.9, 38.5. Equal single outages 2%, 10%: 47.7, 42.2. Equal pairs 10%, 30%: 50.8, 39.2. Part of the branches 0%, 15%, 35%: 16.5, 43.5, 42.7. No part for exact families: 6.3. From the last one, the last three, and all earlier hours, 40.4, 43.6, and 45.4 with the library and 8.1, 10.7, and 18.3 without it (hours after the first). Near failures above 0.4, 0.6, 0.75, 1: 45.2, 40.2, 39.4, 17.4. Factor for a changed unit 0.3, 0.7, 1: 42.3, 44.4, 34.4. Factor of the library 0.1, 1: 46.0, 42.9. Prior weight 0.3, 3: 45.5, 45.3. Runs at each hour 10,000, 5,000, 2,500: 41.8, 39.4, 35.9, and with at least this number counted at each hour 41.0, 39.3, 35.9, against 38.7 for 20,000.
- *Rule for abrupt changes.* A first rule replaced the chain where its own failures predicted more than 40,000 runs. It was dropped, since a choice by the failures biases the estimates that remain, and since in the chain without library it did not see the hours 2, 14, and 15 h, which needed 106,000 to 251,000 runs. For the share of new families, the limits 0.2, 0.3, and 0.4 were compared.
- The larger ratios with smaller broad parts were not taken, since other days can have more new families. No shift of the errors was tried. About three quarters of the failures of day 3 come from families that fail with a probability above 0.1, and along the net load the errors of the failures have the mean 0.2 and the standard deviation 1.0.

**Limits, and what the results do not show.**
- They do not show that the failures of the earlier hours alone suffice. The large ratios need the library from two other days, and without it the ratio of a day is 5 to 8, and direct Monte Carlo needs fewer AC runs at single hours.
- They do not show that W is a method without training or without the fast model. Both had helped to choose the inputs of the library. A library of the same size from direct Monte Carlo would hold about two failures.
- They do not show that W needs fewer AC runs than the multifidelity estimator with a learned score. Over the three test days, A needs 0.86 [0.79, 0.93] times the runs of W, and 0.68 [0.63, 0.74] times by the stricter count.
- Only the initiating family is guided. It can be listed here, with at most two outages among 186 branches, and all pairs have the same probability in the model. The parts with equal probabilities keep the weights of new families small for this reason alone. The result says nothing about outages of higher order or about systems whose families cannot be listed.
- The direct runs give about 100 failures at each hour. The ratio at a single hour is uncertain, and a family with a large weight can be missing among them, which the intervals do not show. With other direct runs, the ratio of W is 175 in place of 354 at 12 h of day 5 and 31 in place of 59 at 8 h of day 6.
- The intervals hold for these days and this library. They do not cover the variation between days or between libraries.
- The threshold of each hour is known here from the direct runs, whose number is not counted. The three chains of day 3 that served to choose the settings (1,360,000 AC runs) are not counted either.
- About a factor of two of every ratio comes from the inputs without an outage, which are half of the direct runs and never failed here.
- The ratios are for the point estimate of each hourly risk at a 10% CoV. No confidence bound was computed, and no verification of an action used these estimates.
- The four days share the network, the outage model, the kind of dispatch, and the peak load, and the library comes from two days of the same kind. Up to eight units (seven on the test days) change their commitment between two hours. Larger steps of the commitment and other systems were not tested.
- The test days are not entirely new conditions for the library. Twelve of their 69 hours have the load, the solar output, and the dispatch of an hour of days 1 or 2, and 53 have a commitment that also occurs there. Without the twelve hours, the ratio of W for the three days is 50.1 (40.2 by the stricter count). At the 16 hours with another commitment, it is 42.1 (36.9).
- D and P are one chain each, so their ratios depend on chance more than those of W, both by hour and by day (see the text below the table).
- One AC run is one input under both collapse rules, as in the other sections. With every cascade counted instead of every input, the ratios of W with the library are about 48, 49, and 39, and about 37 for the three days by the stricter count (from a second calculation).

The chains and times of day 3 took 1,378 s with 18 processes, and the test on days 4, 5, and 6 took 5,635 s with 17 processes on a shared machine. The log is `logs/ac_model_studies/risk_estimation/warm_start_ac.log`, and the table by hour is `tables/ac_model_studies/day_ac_warm.dat`.

### The variance between initiating events and the tolerated share of missed failures (`ac_model_studies/risk_estimation/variance_and_missed_share.py`)

**Questions.** First, how much of the variance of an hourly risk estimate lies between the initiating events (no outage, one branch, or two branches), and how many of these 17,392 events hold most of the failures of a day? An estimator that draws the initiating event from its own distribution and splits the forecast errors into nested levels can lower only the rest of the variance. Second, the 24 verifications of `verified_actions_random_accurate_runs.py` declared that at most χ = 10% of the failures lie below the level of the score. How large a share would they tolerate?

**Order of the steps.** Both questions, the quantities, and the values of χ were set before the script was written. The results of all earlier scripts for the two days had been read, but no part of a variance between events, no number of events that hold the failures of a day, and no test with another χ had been computed. The script was tested on synthetic populations and stored before its first run on the stored failures. It makes no run of the AC model. No rule for the outcome was set. Nothing in the design was changed afterwards, and a stage that was added after the results had been read is described below.

**Setup.**
- The direct runs are those of days 3 and 4 without action (1,000,000 at each hour), with the threshold of the hour whose risk is nearest to 1e-4. As in the sections above, 7 h of day 3 is left out.
- Let p_f be the probability of a failure given event f, μ_f the probability of f, and R = Σ μ_f p_f the risk. The relative variance of one direct run is (1 − R)/R, and its part between events is Σ μ_f p_f²/R² − 1. The sum over f has the unbiased estimate Σ N_f(N_f − 1)/(n(n − 1)μ_f), with N_f the number of the n runs that start with f and fail. The share of a day is the sum of these parts over the hours divided by the sum of the totals.
- For the two multifidelity estimators of `random_accurate_runs_gains.py`, the total follows from the mean of 1/r over the direct failures. The intervals come from 4,000 resamples of the runs.
- The tests with other values of χ are the synthetic ones of the stage `repeat` of `verified_actions_random_accurate_runs.py`, 2,000 at each hour, in which the 2,333 direct failures with the actions stand for the failures of the model (level 0.025/24, at most 30,000,000 inputs). Only χ changes.

**Result on the initiating events.** About 40% of the variance of a direct estimate lies between the initiating events. At single hours, this share lies between 1% and 87%.

| Sum over the hours, risks near 1e-4 [95% interval] | Day 3 (23 hours) | Day 4 (24 hours) | Both days |
|---|---|---|---|
| Share between events, direct Monte Carlo, as set in advance (intervals too narrow, see below) | 36.7% [33.0, 38.9] | 40.5% [36.6, 43.0] | 38.7% [35.7, 40.0] |
| The same without the bias of the estimate (stage added later) | 37.4% [34.2, 40.1] | 41.4% [37.6, 44.4] | 39.5% [36.9, 41.4] |
| Multifidelity estimator without a level, as set in advance, and without the bias | 9.4%, 9.6% [8.1, 11.0] | 9.3%, 9.5% [7.8, 11.3] | 9.3%, 9.5% [8.4, 10.6] |
| Multifidelity estimator with one level of the score, in the same way | 11.4%, 11.6% [10.1, 13.1] | 12.0%, 12.3% [10.3, 14.3] | 11.7%, 12.0% [10.7, 13.1] |
| Direct Monte Carlo at single hours, as set in advance (median) | 11.7% (9 h) to 69.0% (6 h) (31.5%) | 1.3% (13 h) to 86.6% (6 h) (37.3%) | |
| Part between events for a mixture from the failures of the other day, relative to the variance of a direct run | 0.84% [0.46, 1.33] | 0.79% [0.47, 1.19] | 0.81% [0.54, 1.12] |
| Failures that start with one line outage | 295 of 2,938, 10.0% [9.0, 11.2] | 236 of 2,728, 8.7% [7.6, 9.8] | |
| Failures that start with two line outages | 2,643 of 2,938, 90.0% [88.8, 91.0] | 2,492 of 2,728, 91.3% [90.2, 92.4] | |
| Events with a failure | 380 | 344 | |
| Events that hold half of the failures (a count that is too low, one that is too high) | 22, 23 | 22, 23 | |
| Events that hold 90% of the failures (in the same way) | 146, 261 | 139, 234 | |

- The meaning of the share is the following. Suppose that an estimator draws an event f from a mixture q and estimates p_f without bias by nested levels of the forecast errors. The variance of one draw is the variance of (μ_f/q_f)p_f between the events plus the mean variance within them. Nested levels lower only the second part, and the first one vanishes only if q is proportional to μ_f p_f. If the events are drawn from their own distribution (q = μ), the number of event draws can therefore be smaller than the number of direct runs by at most a factor of 1/share, however many levels and samples are used within an event. Without the bias, this factor is 2.5 [2.4, 2.7] for both days. By the estimates set in advance, a 10% CoV at each hour would need at least 8.0 and 9.8 million event draws on the two days, against 21.9 and 24.1 million direct runs.
- The part between events must be lowered by the choice of q. As an example, the mixture of the table takes half of μ and half of the shares of the events in the failures of the other test day. It leaves 2.1% [1.4, 3.0] of the part that q = μ has. It rests on 23 and 24 million direct runs of the other day, so it shows that such a mixture exists and not that a few allocation runs would find it.
- The share of an hour is close to the mean of p_f over its failures. It is high where a few pairs of outages mostly lead to the loss. At 6 h of both days, all failures come from 10 events. It is below 15% at five hours, which have thresholds of 3,750 or 4,000 MWh. There, 26% to 39% of the failures start with one outage, which is far more probable than a given pair and leads to a failure in at most 7% of its runs. At 9 h of day 4, the threshold is also 4,000 MWh, but all failures start with two outages, and the share is 58%.
- The random choice of AC runs adds variance within the events, so the part between them is a smaller share of the variance of the multifidelity estimators. A stratification by event in proportion to μ would lower their runs by a factor of only about 1.1 (1.6 for direct Monte Carlo).
- The first count of the events that hold the failures of a day is too low, since the same failures rank the events. The second one is too high, since it ranks them by one random half of the runs and counts the failures of the other half (median of 1,000 splits). In 31% (day 3) and 15% (day 4) of the splits, the events with a failure in one half do not hold 90% of the failures of the other half at all. Events with a single failure hold 6.0% and 5.1% of the failures, so about this share of new failures would start with an event that has none so far. Hours with a larger risk at their threshold have a larger weight in these counts, such as 9 h of day 3 with 547 of the 2,938 failures.

**Result on the share of missed failures.** With a declared share of 20% instead of 10%, 23 of the 24 hours would still be accepted with a probability of at least 90%, for 1.5 times the AC runs. With 30% these are 21 hours and 2.7 times the runs, and with 40% only 10 hours.

| Declared share χ | Hours accepted with a probability of at least 90% | Expected number of accepted hours [range of 95% of the resamples] | Probability that all 24 hours are accepted | Expected AC runs of the day |
|---|---|---|---|---|
| 0.05 | 23 | 23.89 [23.02, 24.00] | 0.89 | 165,435 |
| 0.10 (declared) | 23 | 23.59 [22.99, 24.00] | 0.59 | 202,523 |
| 0.20 | 23 | 22.97 [21.85, 23.63] | 0.02 | 302,896 |
| 0.30 | 21 | 21.75 [18.25, 22.23] | 0.00 | 550,676 |
| 0.40 | 10 | 13.40 [10.96, 16.54] | 0.00 | 1,128,189 |
| 0.50 | 5 | 6.24 [5.02, 8.81] | 0.00 | 1,477,798 |
| 0.60 | 2 | 2.88 [1.77, 4.54] | 0.00 | 1,651,375 |

- The exception is 14 h, whose direct estimate (7.5e-5, standard error 0.6e-5) lies nearest to the limit. It is accepted in 89%, 59%, and 2% of the tests for χ = 0.05, 0.10, and 0.20. The next one is 3 h, with 95% for χ = 0.20 and 20% for χ = 0.30.
- This exception rests on the largest of 24 uncertain estimates. The test of `verified_actions_random_accurate_runs.py` gave 6.5e-5 (0.4e-5) at 14 h, and new runs of the AC model in a second calculation with separate code gave 5.95e-5 (0.16e-5). With the failures of these new runs, all 24 hours are accepted in at least 99% of the tests for χ = 0.10 and 0.20.
- The number of 23 hours for χ = 0.20 holds for the direct estimates themselves. In 150 resamples of the failures, its median is 22 and the middle 95% of its values lie between 21 and 23.
- The test needs no bound on a variance, since every weight lies in [0, 10], so χ is the only quantity that it declares. The row for χ = 0.10 repeats the numbers of `verified_actions_random_accurate_runs.py` (203,238 AC runs, 14 h accepted in 60% of the tests) with new random numbers.
- The 2,000,000 direct runs of each accepted dispatch give a second answer. The largest χ for which the exact upper limit of the risk (one-sided, level 0.025/24), divided by 1 − χ, stays at or below 1e-4 has a median of 0.32 over the hours. Its minimum is 0.04 at 14 h, followed by 0.20 at 3 and 7 h, and its largest value is 0.61 at 8 h. It is at least 0.20 at 23 hours and at least 0.30 at 15. At 14 h it lies below the declared 10%. The direct runs count all failures and need no declared share, and their upper limits lie below 1e-4 at all 24 hours (the largest is 9.58e-5 at 14 h). The largest χ is thus only the margin that would remain if failures were hidden.

**Stage added after the results had been read** (`--stage unbiased`). This stage was stored only after its run. Its test of the intervals uses the populations that led to the change and is therefore no new evidence for it. The test of the intervals, which was set in advance, takes the failures of a day as a population with a known share. In 300 new sets of runs, the estimated share of a day was 1.0 (day 3) and 1.1 (day 4) percentage points too low on average, and its 95% interval contained the known share in only 84% and 82% of them (95% on average at single hours). The cause is the bias of the square and of the inverse of the estimated risk, which has the same sign at all hours. With estimates without this bias, the shares are those of the second row of the table, and their intervals contain the known share in 94% (day 3) and 96% (day 4) of the new sets. The shares change by less than one percentage point, but the intervals of the second row are the better ones. At single hours, the shares without the bias lie between 1.4% and 89.2% (1.3% and 86.6% as set in advance). In the second calculation, the known share lay within the interval set in advance in 84% and 79% of 200 new sets, and within the one of this stage in 98% and 97%. For the multifidelity estimators, the intervals without the bias contain the known share in 92% to 97%.

**Computation.** The run took 170 s with 5 processes and the added stage 52 s with 4. A second call gave the same numbers. Another calculation with separate code gave the same shares, the same numbers of events, and the same largest values of χ, and its own 300 tests at each hour gave 23.5, 21.8, and 6.2 expected accepted hours for χ = 0.10, 0.30, and 0.50. With the actual number of runs of every event in place of its mean nμ_f, the shares between events would be 36.4% (day 3), 41.3% (day 4), and 39.0% (both days).

**Limits.**
- The share between events holds for risks near 1e-4 in this model, in which all branches have the same outage probability, and all pairs as well. Other outage probabilities, thresholds, or networks would change it.
- The factor 1/share counts event draws and not AC runs. A draw with nested levels takes several runs, so the factor in AC runs is smaller unless a fast model replaces some of them. The variance within the events was not estimated for nested levels or for the mixture.
- An hour has 57 to 547 failures, and only events with two or more failures at the same hour (6 to 96 events) add to the estimate of the part between events. The interval of a single hour can extend beyond 100% (6 h of day 4, 59.6% to 115.1%), since the number of runs that start with an event is not held fixed.
- The synthetic tests take the direct estimates of the risks as the true ones. The ranges in the table show how the expected numbers change if the failures are resampled, and they are no confidence intervals.
- No direct failure with the actions lies below the level. The second part therefore tells how large a share could be declared and not whether a declared share is right.
- The two days share the network, the outage model, and the trip thresholds. Both models are preliminary and have not been validated against observed cascades, and half of their inputs start with an outage, so every number is one within this model.

The log is `logs/ac_model_studies/risk_estimation/variance_and_missed_share.log`, and the table by day and hour is `tables/ac_model_studies/day_ac_parts_and_share.dat`, whose rows with h = 24 hold the sums over the hours.

### One joint calibration for all generations of the AC cascades (`ac_model_studies/error_bounds/joint_calibration_ac.py`)

**Question.** With synthetic errors, one calibration over all generations of a cascade allows each generation a larger error than a union bound over the generations (`joint_calibration.py`). Does one joint calibration cover every generation of AC cascades, whose depth is random, and does it give smaller predicted sets than a union bound?

**Order of the steps.** The scale rule was chosen on 12,754 cascades of day 2. The script was then stored before its first run on days 3 and 4, and nothing in this design was changed afterwards. The results of all earlier scripts for the two days had been read, but no trips by generation had been compared with a DC cascade. A second form of the predicted sets and a repetition with new inputs were added after the results had been read and are described below. The choice on day 2 used the same comparison as the rule for the outcome. The chosen rule gave sets 26.6% smaller than those of the union bound there, against 0.8% with the 90% quantile of the scores, and both values were known before the script was stored. Further scale rules had been tried on day 2 that the script does not name (the 80% and 95% quantiles, the search at 0.9α, and one common scale). The archived log of day 2 was written after the main results, from cascades that had been stored before the script.

**Setup.**
- Population. 1,350,000 inputs were drawn from the model's own distribution, with the hour drawn uniformly from the 24 hours of days 3 and 4 (AC model, least-cost dispatch, stricter rule). The loss exceeds 100 MWh in 16,302 of them, and in 11,086 of these at least one branch trips after the initiating outage. These 11,086 cascades are the population (about 12,000 had been expected). Their depth K, the number of generations of trips, is 1 in 2,694 cascades, 2 in 1,742, 3 in 3,533, 4 in 754, 5 in 719, 6 in 682, 7 in 749, 8 in 152, and 9 to 11 in 61 (mean 3.11).
- Prediction. For the same input, dispatch, and initiating outage, the DC cascade runs with all trip thresholds multiplied by 1 − s. The lines predicted by generation k are those that have tripped in its first k generations. The score e_k is the smallest s on the grid 0, 0.025, ..., 0.9 at and beyond which they include F_k, the set of branches that trip in generation k of the AC cascade. If there is none, e_k = 1, and the set holds all lines in service after the initiating outage.
- Joint calibration. The cascades are split at random into thirds (scale, calibration, test), 200 times. The scales σ_k are the shares s with the smallest mean set that leave at most the share α of the cascades of the first third with a generation not covered. The factor q is the ⌈(n + 1)(1 − α)⌉-th smallest value of max e_k/σ_k over the generations of each of the n calibration cascades, and the set of generation k is the one at s = qσ_k.
- Union bound. Every generation up to K_max, the smallest depth that at most 1% of the cascades of the first third exceed (8 in all splits), has the quantile of its own scores at the level 1 − α/K_max. Later generations (9 to 11, in 61 of the 11,086 cascades) have no set, so the sets are compared up to K_max.
- Rule set in advance, for α = 0.10. The joint calibration holds if it covers at least 89.5% of the test cascades on average and its mean set is at least 5% smaller than that of the union bound, and it holds partly if only the coverage is met. A separate statement is whether the mean error allowance of a generation at depth 4 is at least 1.25 times α/4.

**Result.** By the preset rule, the joint calibration holds. At α = 0.10 it covers every generation in 93.3% of the test cascades, and its mean set is 30.8% smaller than that of the union bound. The result has two restrictions. From generation 3 on, both methods give the set of all lines, and a union bound whose levels are chosen on the scale third gives sets of the same mean size. The second statement fails, since the mean error allowance at depth 4 is 0.91 times α/4.

The main comparison is also not one of like with like, since the joint calibration chooses its scales for the smallest mean set, while the union bound has equal levels. With scales that split the allowed error equally, the mean set of the joint calibration would be only 1.1% smaller (from 4.0% smaller to 4.1% larger, from the second calculations described below). The 30.8% therefore come from the choice of the levels and not from the joint calibration.

Means over the 200 splits, with the middle 95% of the splits in brackets. The share of covered cascades refers to the generations up to K_max for the union bounds and to all generations for the other rows.

| Method | Cascades covered, α = 0.10 | Mean set, lines | Against the union bound | Cascades covered, α = 0.02 | Mean set, lines | Against the union bound |
|---|---|---|---|---|---|---|
| Joint calibration | 93.3% [92.2, 94.4] | 85.1 [83.3, 87.6] | 30.8% smaller [28.5, 33.1] | 98.4% [97.7, 99.0] | 120.2 [118.6, 121.6] | 4.5% smaller [4.0, 5.3] |
| Union bound, equal levels α/K_max | 98.7% [97.9, 99.3] | 123.1 [119.8, 126.4] | | 99.8% [99.5, 99.9] | 125.8 [125.0, 126.8] | |
| Union bound, levels α/E[K] | 96.4% [95.3, 97.1] | 118.8 [117.3, 120.0] | 3.4% smaller [1.2, 6.0] | 99.5% [99.1, 99.7] | 125.5 [124.7, 126.5] | 0.2% smaller [0.1, 0.5] |
| Union bound, chosen levels | 93.4% [92.4, 94.5] | 85.1 [83.2, 88.2] | 30.8% smaller [28.4, 33.1] | 98.5% [97.8, 99.1] | 120.6 [118.7, 125.5] | 4.2% smaller [0.3, 5.2] |
| No calibration, s = 0 | 38.1% [36.9, 39.5] | 4.3 [4.1, 4.4] | | 38.1% | 4.3 | |

The next table gives the values by generation at α = 0.10.

| Generation k | Cascades that reach it | Branches in F_k, mean | Share with e_k = 1 | Covered without calibration | Mean set, joint calibration | Mean set, union bound | Mean set without calibration |
|---|---|---|---|---|---|---|---|
| 1 | 11,086 | 1.4 | 0.0% | 69.9% | 2.1 | 1.8 | 1.1 |
| 2 | 8,392 | 2.0 | 1.2% | 54.9% | 18.4 | 174.4 | 2.6 |
| 3 | 6,650 | 3.7 | 13.0% | 37.3% | 184.3 (all) | 184.3 (all) | 4.7 |
| 4 | 3,117 | 4.0 | 20.8% | 32.4% | 184.2 (all) | 184.2 (all) | 8.3 |
| 5 | 2,363 | 2.6 | 15.9% | 31.3% | 184.2 (all) | 184.2 (all) | 9.8 |
| 6 | 1,644 | 2.7 | 25.2% | 37.4% | 184.2 (all) | 184.2 (all) | 11.0 |
| 7 | 962 | 2.9 | 33.8% | 44.5% | 184.3 (all) | 184.3 (all) | 13.3 |
| 8 | 213 | 3.0 | 29.6% | 30.5% | 184.2 (all) | 184.2 (all) | 14.2 |

- The two methods differ in generation 2 alone (18 against 174 lines). The sets of generations 3 and later, 43% of all sets of the joint calibration and about 80 of the 85 lines of its mean set, hold all lines. Their coverage is trivial, and they say nothing about the course of the cascade. The DC cascade leaves out a branch of F_k at the lowest thresholds of the grid (e_k = 1) in 8.2% of all generations, and this happens at some generation in 18.5% of the cascades.
- The gain comes from the free choice of the levels and not from errors that the generations share. Equal levels give six of the eight shares α/8 to generations 3 to 8, whose sets hold all lines anyway. The joint calibration uses most of the allowed error at generation 2, and so does a union bound with chosen levels.
- At depth 4 (754 cascades, calibrated alone), the errors of the four generations are 0.35, 3.29, 0, and 0 times α/4 at α = 0.10, with the mean 0.91 [0.48, 1.47]. At α = 0.02 the mean is 0.72. The rank correlation of the scores of two generations lies between −0.14 and 0.23 there, whereas the benchmark of `joint_calibration.py` assumed correlations of 0.5 and 0.8. The weak correlation does not explain the missing gain of this form of the sets. In a later calculation, the stored scores were rearranged so that the errors of the generations had the strongest possible dependence within each depth. The mean set of the joint calibration was then 0.4% smaller [2.0% smaller, 1.2% larger] than that of the union bound with chosen levels, against no difference with the scores as stored. For the sets that grow with s (below), it would be 47% smaller [41%, 54%] instead of 10% [from 20% smaller to 11% larger], all over 200 random splits.
- Against the union bound with levels α/E[K], which is also valid for a random depth, the mean set of the joint calibration is 28.3% smaller [26.7, 29.6].
- The gain depends on the scale rule. With the 50% and 75% quantiles of e_k as scales, the mean set is 30.3% and 30.7% smaller than that of the union bound, but with the 90% quantile only 2.1% (from 5.2% smaller to 3.9% larger). The outcome would then be "partly".
- At α = 0.02 the sets of the joint calibration are 4.5% smaller, less than the 5% that the rule asks for at α = 0.10.
- The coverage holds on average over the population and not at every depth. At α = 0.10 the joint calibration covers 100% of the cascades of depth 1, 77% of those of depth 2, and 90% to 97% of those of depths 3 to 7.
- The average coverage follows from the exchangeability of the cascades, so its test is mainly one of the code. The share of the test cascades with e_k ≤ qσ_k at every generation, to which this argument applies, is 90.5% [89.3, 91.7]. The sets cover more cascades, since the set at one s can include F_k although a set at a larger s does not.

**Sets that grow with s** (`--stage nested`, added after the results above had been read, no new run of a cascade model). At low thresholds many lines trip at once and the network falls apart, so the lines predicted at s are not contained in those at a larger s. In this stage the set of generation k at s holds every line that trips in the first k generations of the DC cascade at any share up to s. The scale rule, the calibrations, the comparisons, and the splits are unchanged. The form was chosen on day 2, and the stage was stored before its first run on the cascades of days 3 and 4.

| Method | Cascades covered, α = 0.10 | Mean set, lines | Against the union bound | Cascades covered, α = 0.02 | Mean set, lines | Against the union bound |
|---|---|---|---|---|---|---|
| Joint calibration | 90.4% [89.1, 91.6] | 17.9 [16.6, 20.9] | 75.0% smaller [70.5, 77.7] | 98.1% [97.4, 98.6] | 73.3 [64.8, 112.1] | 40.0% smaller [8.8, 46.9] |
| Union bound, equal levels α/K_max | 97.1% [96.3, 97.7] | 72.1 [63.7, 80.9] | | 99.7% [99.3, 99.9] | 122.1 [118.6, 125.0] | |
| Union bound, levels α/E[K] | 93.1% [91.7, 94.2] | 27.6 [25.6, 29.3] | 61.5% smaller [58.0, 65.4] | 98.7% [98.1, 99.2] | 111.3 [95.0, 117.0] | 8.9% smaller [3.9, 21.2] |
| Union bound, chosen levels | 92.2% [90.9, 93.4] | 20.2 [18.5, 22.9] | 72.0% smaller [68.8, 75.3] | 98.3% [97.7, 98.9] | 77.8 [69.8, 107.9] | 36.3% smaller [12.5, 43.3] |

- The form of the sets matters most. The mean set of the joint calibration falls from 85.1 to 17.9 lines at α = 0.10, and e_k = 1 remains at some generation in only 0.7% of the cascades. By generation, the sets have 2, 8, 41, 28, 36, 27, and 32 lines (generations 1 to 7). On average, 6.2 branches of the AC cascade have tripped by the generation of a set.
- The mean set of the joint calibration is 11% smaller than that of the union bound with chosen levels (17.9 against 20.2 lines). The ranges of the two over the splits overlap.
- The mean error allowance at depth 4 is 1.04 [0.56, 1.79] times α/4, again below 1.25, with rank correlations of 0.10 to 0.51.
- Deep cascades are covered less often. At α = 0.10 the joint calibration covers 100% of the cascades of depth 1, 91% and 93% at depths 2 and 3, and 56% to 84% at depths of 4 and more.

**Repetition with new inputs** (`--repeat`, added after the results above had been read and stored before its run). Both forms of the sets were repeated with 1,350,000 new inputs of the two days, new splits, and the same settings. The population then has 11,042 cascades, and no outcome changes.
- Main case, α = 0.10. The joint calibration covers 93.3% [92.5, 94.1] of the test cascades. Its mean set of 85.5 lines is 31.7% [29.0, 33.1] smaller than that of the union bound and as large as that of the union bound with chosen levels. The mean error allowance at depth 4 is 0.88 [0.48, 1.36] times α/4. With the 90% quantile as the scale, the mean set is only 2.5% [0.1, 5.2] smaller than that of the union bound.
- Main case, α = 0.02. The mean set is 3.4% [0.3, 4.5] smaller than that of the union bound.
- Sets that grow with s, α = 0.10. The joint calibration covers 90.4% [89.2, 91.7] of the test cascades. Its mean set of 18.6 lines is 72.6% [63.8, 81.1] smaller than that of the union bound (69.6 lines). Against the union bound with chosen levels (21.1 lines), it is 11.6% smaller on average, with a range over the splits from 23.4% smaller to 7.5% larger. The mean error allowance at depth 4 is 1.00 [0.56, 1.52] times α/4.

**Second calculations** (with separate code that is not part of this repository). One calculation from the stored runs, also those of the repetition, gave the same coverage and mean sets for the union bound with equal levels and for the joint calibration with the 75% quantiles as scales, for both forms of the sets. With a full search for the scales in place of the stepwise one, the joint calibration of the main case had the same mean set of 85.1 lines. 600 of the stored cascades were repeated with the functions of the two models, stopped after each generation. The trips of every AC generation and the numbers of lines lost after every DC generation, at four of the 37 thresholds, were the same. Another calculation, made after all results had been read, reproduced every main number from the stored runs. Its 1,350,000 new inputs, drawn with other random numbers, gave 11,040 cascades and the same outcome for both statements.

**Computation.** The AC runs took 1,392 s of processor time (1.03 ms for each input) and the DC cascades at 37 thresholds 569 s (51 ms for each cascade). The archived run took 5.5 min with 9 processes on a shared machine. The last version of the script reproduces the archived logs of both stages from the stored runs, apart from the times.

**Limits.**
- The statement is conditional. It concerns cascades that lose more than 100 MWh and have at least one further trip, and this is known only after the cascade. Cascades below this loss were not studied.
- The coverage is an average over the two days and their hours. It is not guaranteed for a single hour, outage, or depth, nor for another day or another dispatch.
- The prediction uses the forecast errors of the run as known inputs. The DC cascade leaves out voltages and reactive flows, and another fast model would give other sets.
- All splits use the same 11,086 cascades, so the ranges in brackets describe one split and not the error of the mean. The repetition shows how far the means change with new inputs.
- Branches that the milder rule opens do not count as trips (1.6% of the cascades have such branches).
- One system and two days were studied. The models are preliminary and have not been validated against observed cascades.

The logs are `logs/ac_model_studies/error_bounds/joint_calibration_ac.log`, `logs/ac_model_studies/error_bounds/joint_calibration_ac_nested.log`, `logs/ac_model_studies/error_bounds/joint_calibration_ac_repeat.log`, and, for the choice of the scale rule on day 2, `logs/ac_model_studies/error_bounds/joint_calibration_ac_day2.log`. The values by generation are in `tables/ac_model_studies/day_ac_joint_calibration.dat` and `tables/ac_model_studies/day_ac_joint_calibration_nested.dat`.

### Actions that meet the limit also with trip thresholds 10% lower (`ac_model_studies/preventive_actions/trip_thresholds.py`)

**Question.** The actions of `verified_actions.py` were verified for the trip thresholds that the model assumes. With all thresholds 10% lower, the same dispatches exceed the limit at 16 of 24 hours. Can an action be verified at every hour of the test day that meets Pr(ENS > 500 MWh) ≤ 1e-4 at both levels of the thresholds, and what does it cost?

**Order of the steps.** The script was stored before its first run on day 3 and was not changed afterwards. The results for day 3 in the sections above had been read by then, among them the risk of the earlier actions at the lower thresholds by hour. The first setting at each hour comes from them, so the choice of the settings is informed by day 3, while the search and the verification use new samples only. Before the script was stored, the code was tested on three hours of day 2 with other seeds, and the chain was compared with the one of `verified_actions.py` on simulated failures (the same decisions in 200 of 200 cases). These tests changed no setting.

**Setup.**
- Day, model, least-cost dispatch, limit, search, verification, levels, and the confidence of 97.5% over the 24 hours are those of `verified_actions.py`.
- An input (initiating outages, loads, and solar output) counts as a failure if its loss exceeds 500 MWh at the trip thresholds of the model or at thresholds 10% lower for every branch, under either collapse rule. The probability of this failure is at least the risk at each of the two levels, so a verified limit holds at both.
- The post-outage limits extend from 1.00 down to 0.55 times the trip thresholds of the model in steps of 0.05, with reserves of 10% to 30%. Each hour starts with the setting that `verified_actions.py` accepted there, and the other settings that it had not searched follow in the order of their cost. At each hour, up to four settings are verified.
- Every accepted dispatch then has new direct runs at both levels of the thresholds and with each collapse rule. They are estimates beside the verified statement.
- The outcome was defined before the run as "met at most hours" with a verified action at 20 or more of the 24 hours, "met at some hours" at 1 to 19, and otherwise "not met". An hour that is not finished at the time limit of the run counts as without a verified action. This limit on the computing time was set when the run was started. Its value stands neither in the script nor in its log.

**Result.**
- An action was verified at 20 of 24 hours, jointly with a confidence of at least 97.5%. By the rule set in advance, the limit at both levels is met at most hours, and 20 is the smallest number of hours for this outcome. The hours were worked off in the order of their earlier risk, the lowest first, and the twentieth action (20 h) was accepted 77 s before the time limit. With slower computation or another order, the outcome could have been "met at some hours". One verification was enough at 8 hours, two were needed at 8, and three at 4.
- At 10 h, none of the four verifications reached a decision. Their estimates lie between 6.10e-5 and 7.86e-5 (59 to 71 failures in 903,000 to 980,000 runs), below the limit but too close to it for the test. This hour has no verified action, and the runs do not show a risk above the limit either.
- At 2, 5, and 7 h, the chain was not finished when the time limit ended it after 55 minutes, so these hours count as without a verified action. The limit was set with the command that started the run (`--procs 21`, with the option `--chain-until` for the chain and the option `--until` for the direct runs). The reason is the computing time. At 2 h, one verification had ended without a decision (66 failures in 951,000 runs) and the search was running again, and at 5 and 7 h the first verification was still running.
- The action of `verified_actions.py` was not accepted again at any of the 20 hours. The accepted limits after an outage lie at 0.55 to 0.80 times the trip thresholds, against 0.75 to 0.90 before. Only at 16 h did the limit stay the same, at 0.75, with a reserve of 30% instead of 10%.
- Over these 20 hours, the energy cost is 3.597% higher than that of the least-cost dispatch, against 1.706% for the actions of `verified_actions.py`. The limit at both levels thus about doubles the added cost. The N-1 dispatch costs 4.168% more at the same hours.
- The comparison with the N-1 dispatch differs by hour. At 17 of the 20 hours, the action costs less (2.897% against 4.157% over these hours). At 11 to 13 h it costs more, 8.0% against 4.2%, since only a setting with limits at 0.55 was accepted there. The two dispatches do not give the same service. The action was not tested for the N-1 criterion, and the N-1 dispatch has a risk above the limit at 16 hours already at the thresholds of the model.
- More units run. The 20 hours have 579 unit-hours, against 345 without action, 495 with the earlier actions, and 468 with the N-1 dispatch. With the assumed 250 dollars for each added unit-hour, the added cost is 6.227%, against 3.392% for the earlier actions and 5.551% for the N-1 dispatch, so the actions here then cost more than the N-1 dispatch.
- New direct runs of the accepted dispatches, 100,000 at 12 hours and 200,000 at 8, agree with the verified statements. The estimated risk of a failure at either level lies between 3.00e-5 (14 and 16 h) and 1.00e-4 (4 and 23 h) and is above the limit at no hour. Its mean is 5.60e-5. At 4 and 23 h the estimate equals the limit (10 failures in 100,000 runs, interval 4.80e-5 to 1.84e-4). With so few runs, the whole 95% interval lies below the limit at only 7 of the 20 hours, so these runs alone would not show that the limit is met. That statement rests on the verification.
- At the thresholds of the model alone, the mean risk is 1.90e-5, and at thresholds 10% lower it is 4.45e-5. With the milder rule alone, the risk is at most 2.00e-5 (0 h) at each of the two levels.
- Of the 153 failures in these 2,800,000 runs, 98 occur only at the lower thresholds, 33 only at those of the model, and 22 at both. A dispatch that is verified at the lower thresholds alone would therefore not be verified at those of the model without further runs. 150 of the failures start with two outages and 3 with one.

| Hour | Earlier action (reserve, limit), cost | Action here (reserve, limit), cost | Cost of the N-1 dispatch | Units without action, earlier, here | Risk at either level [95% interval] | Risk at the thresholds of the model | Risk at thresholds 10% lower |
|---|---|---|---|---|---|---|---|
| 0 | 30%, 0.80, 1.01% | 10%, 0.65, 1.88% | 3.58% | 12, 18, 22 | 6.50e-5 [3.46e-5, 1.11e-4] | 5.50e-5 [2.75e-5, 9.84e-5] | 3.50e-5 [1.41e-5, 7.21e-5] |
| 1 | 25%, 0.85, 0.61% | 15%, 0.70, 1.26% | 3.46% | 11, 13, 18 | 7.00e-5 [2.81e-5, 1.44e-4] | 1.00e-5 [2.53e-7, 5.57e-5] | 7.00e-5 [2.81e-5, 1.44e-4] |
| 2 | 20%, 0.90, 0.34% | not finished | 2.67% | 10, 12, none |  |  |  |
| 3 | 15%, 0.90, 0.21% | 15%, 0.65, 1.42% | 2.71% | 10, 11, 18 | 7.00e-5 [2.81e-5, 1.44e-4] | 2.00e-5 [2.42e-6, 7.22e-5] | 7.00e-5 [2.81e-5, 1.44e-4] |
| 4 | 10%, 0.85, 0.32% | 25%, 0.80, 0.66% | 2.71% | 10, 12, 13 | 1.00e-4 [4.80e-5, 1.84e-4] | 2.00e-5 [2.42e-6, 7.22e-5] | 9.00e-5 [4.12e-5, 1.71e-4] |
| 5 | 20%, 0.90, 0.34% | not finished | 2.67% | 10, 12, none |  |  |  |
| 6 | 25%, 0.80, 0.88% | 25%, 0.65, 2.01% | 3.44% | 12, 17, 23 | 5.50e-5 [2.75e-5, 9.84e-5] | 3.00e-5 [1.10e-5, 6.53e-5] | 5.00e-5 [2.40e-5, 9.19e-5] |
| 7 | 30%, 0.85, 1.04% | not finished | 3.73% | 15, 20, none |  |  |  |
| 8 | 25%, 0.75, 1.82% | 30%, 0.70, 2.63% | 4.29% | 16, 28, 31 | 4.00e-5 [1.73e-5, 7.88e-5] | 0 [0, 1.84e-5] | 4.00e-5 [1.73e-5, 7.88e-5] |
| 9 | 25%, 0.75, 2.00% | 25%, 0.70, 2.90% | 4.46% | 17, 28, 32 | 5.00e-5 [1.62e-5, 1.17e-4] | 1.00e-5 [2.53e-7, 5.57e-5] | 4.00e-5 [1.09e-5, 1.02e-4] |
| 10 | 25%, 0.75, 2.15% | none verified | 4.69% | 18, 27, none |  |  |  |
| 11 | 15%, 0.75, 1.91% | 15%, 0.55, 8.03% | 4.28% | 18, 25, 30 | 5.00e-5 [1.62e-5, 1.17e-4] | 0 [0, 3.69e-5] | 5.00e-5 [1.62e-5, 1.17e-4] |
| 12 | 10%, 0.75, 1.74% | 15%, 0.55, 7.99% | 4.15% | 16, 23, 29 | 4.00e-5 [1.09e-5, 1.02e-4] | 0 [0, 3.69e-5] | 4.00e-5 [1.09e-5, 1.02e-4] |
| 13 | 10%, 0.75, 1.84% | 15%, 0.55, 8.03% | 4.28% | 18, 25, 30 | 6.00e-5 [2.20e-5, 1.31e-4] | 0 [0, 3.69e-5] | 6.00e-5 [2.20e-5, 1.31e-4] |
| 14 | 10%, 0.75, 1.96% | 20%, 0.65, 4.65% | 4.89% | 18, 25, 33 | 3.00e-5 [6.19e-6, 8.77e-5] | 1.00e-5 [2.53e-7, 5.57e-5] | 2.00e-5 [2.42e-6, 7.22e-5] |
| 15 | 25%, 0.75, 2.24% | 20%, 0.70, 3.01% | 4.68% | 18, 31, 32 | 6.00e-5 [3.10e-5, 1.05e-4] | 3.00e-5 [1.10e-5, 6.53e-5] | 4.00e-5 [1.73e-5, 7.88e-5] |
| 16 | 10%, 0.75, 2.11% | 30%, 0.75, 2.68% | 4.55% | 21, 31, 33 | 3.00e-5 [6.19e-6, 8.77e-5] | 1.00e-5 [2.53e-7, 5.57e-5] | 2.00e-5 [2.42e-6, 7.22e-5] |
| 17 | 20%, 0.75, 2.55% | 30%, 0.70, 3.79% | 4.56% | 22, 32, 36 | 4.00e-5 [1.73e-5, 7.88e-5] | 1.00e-5 [1.21e-6, 3.61e-5] | 4.00e-5 [1.73e-5, 7.88e-5] |
| 18 | 20%, 0.80, 1.95% | 30%, 0.70, 3.71% | 4.51% | 23, 31, 36 | 7.50e-5 [4.20e-5, 1.24e-4] | 1.50e-5 [3.09e-6, 4.38e-5] | 6.00e-5 [3.10e-5, 1.05e-4] |
| 19 | 25%, 0.80, 2.12% | 15%, 0.65, 4.01% | 4.46% | 23, 32, 36 | 4.00e-5 [1.73e-5, 7.88e-5] | 2.00e-5 [5.45e-6, 5.12e-5] | 2.00e-5 [5.45e-6, 5.12e-5] |
| 20 | 30%, 0.85, 1.83% | 15%, 0.65, 4.01% | 4.46% | 23, 31, 36 | 6.00e-5 [2.20e-5, 1.31e-4] | 3.00e-5 [6.19e-6, 8.77e-5] | 3.00e-5 [6.19e-6, 8.77e-5] |
| 21 | 20%, 0.80, 1.97% | 30%, 0.70, 3.73% | 4.53% | 23, 31, 36 | 3.50e-5 [1.41e-5, 7.21e-5] | 1.00e-5 [1.21e-6, 3.61e-5] | 2.50e-5 [8.12e-6, 5.83e-5] |
| 22 | 30%, 0.80, 2.05% | 25%, 0.75, 2.44% | 4.23% | 20, 31, 31 | 5.00e-5 [1.62e-5, 1.17e-4] | 2.00e-5 [2.42e-6, 7.22e-5] | 3.00e-5 [6.19e-6, 8.77e-5] |
| 23 | 30%, 0.85, 1.11% | 30%, 0.75, 1.68% | 3.41% | 14, 20, 24 | 1.00e-4 [4.80e-5, 1.84e-4] | 8.00e-5 [3.45e-5, 1.58e-4] | 6.00e-5 [2.20e-5, 1.31e-4] |

| Cost over the 20 hours with a verified action, against the least-cost dispatch (2,223,828 $) | Earlier actions (thresholds of the model) | Actions here (both levels) | N-1 dispatch |
|---|---|---|---|
| Added energy cost | 1.706% | 3.597% | 4.168% |
| Unit-hours in operation, added to 345 | 150 | 234 | 123 |
| Added cost with 250 $ for each added unit-hour | 3.392% | 6.227% | 5.551% |

Start-ups follow only from all 24 hours. The following values are no cost of a day with verified actions. With the setting of the last attempt at the four hours without a verified action, which is not verified and at 2 h had already ended without a decision, the energy cost of the day is 3.392% higher than without action, 668 units run (270 more, summed over the hours), and 52 units start within the day (35 more). With both assumed values, 250 dollars for each added unit-hour and 1,000 dollars for each added start-up, the added cost is 7.331%, against 3.994% for the earlier actions and 5.777% for the N-1 dispatch.

**Why tighter limits do not always help.** At 11 to 13 h, the search passed over nearly all settings with limits from 0.75 to 0.60. At 12 h, the settings with limits at 0.70 had 42 failures in 300,000 runs of the search, those at 0.65 had 43 in 120,000, and those at 0.60 had 37 in 140,000. These shares are too high, since a search ends at many failures, but they show no decrease. With limits at 0.65 and 0.60, 25 of the 80 failures start with one outage or none, against 5 of 42 at 0.70. Not all of these limits can be met at these hours. The accepted dispatches at 11 to 13 h exceed seven of them, one by 51 to 52 MW and the others by up to 13 MW (from the second calculation described below), and at 17 of the 20 hours at least one post-outage limit is exceeded. The values 0.55 to 0.80 are therefore settings of a dispatch with a penalty, not limits that the accepted dispatches keep, and the stated costs leave out this penalty. The order of the cost is therefore no order of the risk.

**Computation.** The chain took 51.7 million inputs (19.7 million in the search of 316 settings and 32.0 million in 43 verifications), 12.5 core-hours, and 55 minutes with 21 processes on a computer in use by other runs. The direct runs took 2.8 million inputs and 7 minutes. Up to 500,000 runs at each hour were planned, and a second time limit, which was also set when the run was started, ended them. Besides the second calculation below, another calculation from the stored stages, without the functions of the script, gave the same costs, counts, and intervals. After the run, the evaluation that leaves out unneeded runs and all four runs of each input (two levels, two collapse rules) gave the same result for 60,000 further inputs with two outages at the 20 accepted dispatches, 16 of them failures.

**Limits.**
- The statement covers two levels of the trip thresholds that are common to all branches. It covers no level between or below them, and no errors that differ among branches. Since 33 of the failures occur only at the higher thresholds, the loss does not always rise as the thresholds fall, and the risk between the two levels is not bounded by the risks at them.
- The time limit decided three hours. With more computing time, the number of verified hours could be higher, and it cannot be lower (the next section gives the three hours without the limit). At 10 h, more than four attempts or longer verifications would be needed.
- The accepted setting is the first one in the order of cost that passed the search and the verification, and not the least costly one that meets the limit. At 11 of the 20 hours, a setting of lower cost had an estimate below the limit, but its verification ended without a decision. Part of the added cost is thus the price of the verification.
- The first settings come from results for the same day, so the number of verified hours is no forecast for other days. The statement has its own error probability of 2.5%, beside that of `verified_actions.py`.
- Energy costs are linear. The assumed no-load and start-up costs are not from the case file.
- The verification holds for the two collapse rules and for the outage probabilities of the model, which are far above real ones. Each hour is dispatched alone, without ramp limits or minimum run times. One day and one test system were used, and the AC model is preliminary and has not been validated against observed cascades.

**Second calculation with separate code** (after all results had been read; it is not part of the repository).
- Separate code for the sampling, the evaluation, and the test repeated six accepted verifications (8, 9, 11, 15, 19, and 20 h, 1,640,000 inputs) and all 11 searches at 9 and 15 h from the stored seeds. It gave the same numbers of runs and failures in every case.
- New random numbers at the 20 accepted dispatches (at each hour 200,250 inputs with two outages, which stand for about 801,000 direct runs, and 20,000 to 120,000 with one) gave a mean risk of 5.08e-5 for a failure at either level, between 2.2e-5 (19 h) and 8.0e-5 (23 h), and no hour above the limit. At the thresholds of the model the mean is 1.85e-5, and at thresholds 10% lower 4.02e-5.
- New runs of the last settings at the four other hours gave estimates below the limit (5.9e-5 at 2 h, 9.5e-5 at 5 h, 6.2e-5 at 7 h, and 6.5e-5 at 10 h). They are no verified statements.
- The dispatch was solved again at eight hours and gave the same costs and outputs. The costs, unit-hours, and intervals of this section were confirmed.
- With thresholds 5% lower, 27 further inputs with two outages failed that fail at neither of the two levels, against 217 that fail at one of them.

The log is `logs/ac_model_studies/preventive_actions/trip_thresholds.log`, and the values by hour are in `tables/ac_model_studies/day_ac_thresholds.dat`.

### The three hours left open and all planned direct runs (`ac_model_studies/preventive_actions/trip_thresholds_rest.py`)

**Question.** Limits on the computing time ended `trip_thresholds.py` before 2, 5, and 7 h were finished and before each accepted dispatch had its planned 500,000 direct runs. What does the same design give without these limits?

**Order of the steps.** The script was stored before its first run. The results of the previous section and those of its second calculation had been read by then. Nothing in the design was changed. Every hour has random numbers of its own, so its result does not depend on the order of the hours or on the time, and the three chains were made from their first run to their end with the same settings, order, rules, levels, and random numbers. They repeat the stored part of the earlier chains exactly. The joint confidence of at least 97.5% is therefore that of the design. The outcome "met at most hours" had been reached before and does not depend on this script. By the rule of the first script, the three hours count as without a verified action, so 20 hours is its result within the time limit and 23 hours that of the complete design. The completion was decided after the first result was known and could only add hours.

**Result.**
- An action was verified at each of the three hours, so the limit at both levels of the thresholds is verified at 23 of 24 hours. 10 h keeps no verified action, since all four verifications of the design had ended there without a decision. One verification was enough at 8 hours, two were needed at 10, and three at 5.
- Over the 23 hours, the energy cost is 3.371% higher than that of the least-cost dispatch, against 1.588% for the actions of `verified_actions.py` and 4.050% for the N-1 dispatch. The actions here cost less than the N-1 dispatch at 20 of these hours (2.727% against 4.024% over them) and more at 11 to 13 h (8.020% against 4.240%). They were not tested for the N-1 criterion.
- The 23 hours have 642 unit-hours, against 380 without action, 539 with the earlier actions, and 513 with the N-1 dispatch. With the assumed 250 dollars for each added unit-hour, the added cost is 5.998%, against 3.181% for the earlier actions and 5.384% for the N-1 dispatch, so the actions here then cost more than the N-1 dispatch.
- With 500,000 direct runs for each accepted dispatch, the estimated risk of a failure at either level lies between 2.00e-5 (20 h) and 7.80e-5 (5 h) and above the limit at no hour. Its mean is 4.89e-5. The whole 95% interval lies below the limit at 20 of the 23 hours. At 2, 4, and 5 h its upper end is 1.0e-4 to 1.1e-4.
- At the thresholds of the model alone the mean risk is 1.69e-5 and the largest 4.00e-5 (23 h). At thresholds 10% lower the mean is 3.86e-5 and the largest 6.20e-5 (2 and 4 h). At each of the two levels, the whole interval lies below the limit at all 23 hours.
- Of the 562 failures in these 11,500,000 runs, 368 occur only at the lower thresholds, 118 only at those of the model, and 76 at both. 541 of them start with two outages, 20 with one, and one with none.

| Hour | Verifications (failures in runs) | Accepted action (reserve, limit), cost | Earlier action, cost | Cost of the N-1 dispatch | Units without action, earlier, here | Risk at either level [95% interval] |
|---|---|---|---|---|---|---|
| 2 | 66 in 951,000 and 62 in 966,000 without a decision, 22 in 511,000 accepted | 30%, 0.70, 1.29% | 20%, 0.90, 0.34% | 2.67% | 10, 12, 20 | 7.60e-5 [5.4e-5, 1.0e-4] |
| 5 | 80 in 902,000 without a decision, 31 in 631,000 accepted | 25%, 0.75, 0.93% | 20%, 0.90, 0.34% | 2.67% | 10, 12, 16 | 7.80e-5 [5.5e-5, 1.1e-4] |
| 7 | 62 in 979,000 without a decision, 14 in 376,000 accepted | 30%, 0.70, 2.16% | 30%, 0.85, 1.04% | 3.73% | 15, 20, 27 | 4.00e-5 [2.4e-5, 6.2e-5] |

The values of the whole day still contain the setting of the last attempt at 10 h, which is not verified. With it, the energy cost of the day is 3.427% higher than without action, and with both assumed values, for added unit-hours and start-ups, the added cost is 7.317%, against 3.994% for the earlier actions.

**Computation.** The three chains took 10 minutes and the 8.7 million further direct runs 12 minutes with 16 processes on a computer in use by other runs. All chains of the 24 hours together took 56.1 million inputs (326 settings searched, 47 verifications) and 13.3 core-hours.

**Limits.** Those of the previous section. The number of verified hours still depends on the samples, since at 10 h all estimates lie below the limit, and with longer verifications or more than four attempts this hour might have been verified, too.

**Second calculation with separate code** (after all results had been read; it is not part of the repository).
- Separate code for the sampling, the evaluation, and the test repeated the three accepted verifications from the stored seeds and gave the same numbers of runs and failures. The four verifications at these hours that ended without a decision and most of the search were not repeated.
- The 1,500,000 direct runs at 2, 5, and 7 h were repeated with identical losses.
- New random numbers at these hours (900,000 inputs with two outages, 100,000 with one, and 20,000 with none at each hour) gave a risk at either level of 4.64e-5 (2 h), 5.86e-5 (5 h), and 2.78e-5 (7 h), all below the limit. The direct runs lie 2.3, 1.5, and 1.3 standard errors higher. Since the repeated runs are identical, this difference is attributed to chance.
- The dispatch at the three hours was solved again and gave the same costs and outputs. The costs over the 23 hours, the unit-hours, the intervals, and the sum of the error levels (0.0234 planned for four attempts at 24 hours, 0.0175 used) were confirmed.
- With the assumed 250 dollars for each added unit-hour, the actions here cost less than the N-1 dispatch at 11 of the 23 hours.

The log is `logs/ac_model_studies/preventive_actions/trip_thresholds_rest.log`, and the values by hour are in `tables/ac_model_studies/day_ac_thresholds_full.dat`.

### Trip thresholds 10% lower for the dispatches with N-1 constraints (`ac_model_studies/preventive_actions/threshold_sensitivity_n1.py`)

**Question.** The actions of `n1_dispatch_with_risk_limit.py` and the dispatch with limits for harmful double outages of `n1_dispatch_double_outages.py`, screened at the forecast (F) or at three levels of the net load (S), meet Pr(ENS > 500 MWh) ≤ 1e-4 for the stricter rule at 45 to 47 of the 48 hours of days 3 and 4. Their flow limits use the trip thresholds of the model, which are assumed. At how many hours do the same dispatches stay below the limit if all thresholds are 10% lower, and which of them is the least sensitive?

**Order of the steps.** The script was stored with its hash before its first run. All results of the three dispatch scripts at the assumed thresholds were known then, and so was the result that the actions of `verified_actions.py` exceed the limit at 16 of 24 hours of day 3 with thresholds 10% lower. No run of these dispatches with other thresholds had been made, apart from a test of the code with 5,000 runs an hour on day 3. The results of a first start were lost in a crash on December 14, 2026. The archived run is a new start of the same stored script, whose hash was checked before it began.

**Design.**
- 500,000 new direct runs for every hour and dispatch with all trip thresholds multiplied by 0.9, for the N-1 dispatch, the verified actions, F, and S. The dispatches do not change. A run fails if its loss under the stricter rule exceeds 500 MWh. The outage probabilities are those of the model, and the limit is 1e-4 an hour.
- The outcome was set in advance: for every dispatch and day, the numbers of hours with the estimate above 1e-4, with the whole exact 95% interval above 1e-4, and with the whole interval below 1e-4, and the mean risk. The verified actions and S are compared by their mean risk over the 48 hours, with a 95% interval for the ratio from 2,000 resamples of the numbers of failures.
- Nothing is verified here. The runs are no sequential test, and each interval holds for one hour alone, without a joint confidence over the hours.

**Result.** The table gives numbers of hours out of 24 on each day.

| Dispatch | Day | Above 1e-4 by the estimate | Whole interval above | Whole interval below | Mean risk | Largest risk (hour) | Failures |
|---|---|---|---|---|---|---|---|
| N-1 dispatch | 3 | 24 | 22 | 0 | 7.54e-4 | 1.86e-3 (8 h) | 9,042 |
| N-1 dispatch | 4 | 24 | 24 | 0 | 1.07e-3 | 3.46e-3 (19 h) | 12,882 |
| Verified actions | 3 | 8 | 5 | 14 | 1.04e-4 | 5.24e-4 (12 h) | 1,248 |
| Verified actions | 4 | 2 | 0 | 20 | 5.41e-5 | 1.22e-4 (11 h) | 649 |
| F | 3 | 14 | 11 | 7 | 3.16e-4 | 1.73e-3 (8 h) | 3,794 |
| F | 4 | 9 | 6 | 12 | 2.76e-4 | 2.09e-3 (18 h) | 3,318 |
| S | 3 | 7 | 4 | 14 | 8.54e-5 | 4.34e-4 (15 h) | 1,025 |
| S | 4 | 4 | 3 | 20 | 1.54e-4 | 2.13e-3 (18 h) | 1,850 |

- The whole interval lies below 1e-4 at 34 of 48 hours for the verified actions and for S, at 19 for F, and at none for the N-1 dispatch, which lies above the limit at every hour by the estimate. These are intervals of single hours and no verification.
- By the estimate, the verified actions lie above the limit at 10 hours (3, 5, 11 to 13, 18, 19, and 22 h of day 3, and 10 and 11 h of day 4) and S at 11 (9 to 15 h of day 3, and 11, 14, 15, and 18 h of day 4). The mean risk of the verified actions on day 3, 1.04e-4, lies above the limit.
- The mean risk of the verified actions over the 48 hours is 0.66 [0.62, 0.70] times that of S. The mean risks of F and of the N-1 dispatch are higher than those of both on each day. S has larger risks than the verified actions at single hours of day 4, up to 2.13e-3 at 18 h.
- With the milder rule alone (the separation rule of the log), the N-1 dispatch lies above the limit by the estimate at 1 hour of day 3 and 2 of day 4, and the other dispatches at none.

**Second calculation with separate code** (not part of this repository; it uses the same cascade model and the stored runs).
- Its first version ended with 9 of 99 comparisons outside. Both causes were errors of the second calculation and not of the study. Its exact interval had a wrong lower end for 800 or more failures, and its worker processes did not set the load profile of day 4 (a load of 4,199.6 MW instead of 4,072.3 MW at 18 h), so its repeated tasks of day 4 missed 2,968 of 2,970 losses. Tests that use none of the numbers of the study showed both causes.
- A second version, written after this disagreement was seen, found all printed numbers again and ended with 0 of 99 comparisons outside. It followed 32 tasks on each day again from their seeds and found all 1,944 and 2,560 losses above 100 MWh again. It made 40,000 new runs at each of 16 pairs of hour and dispatch. Their smallest p-value against the stored runs is 0.010 (S at 15 h of day 3, 7 failures in 40,000 new runs against 217 in 500,000 stored ones).

**Limits, and what the results do not show.**
- One change of one assumption: all thresholds 10% lower at once, for every branch. The dispatches were not made for lower thresholds, so an hour above the limit does not show that no action would meet it.
- The counts of hours rest on intervals of single hours. They are no verified hours in the sense of the other sections, and they hold jointly with no stated confidence.
- The outage probabilities of the model are far above real ones, and the results hold within the cascade model.

**Computation.** The runs took 4,697 s (2,389 s for day 3 and 2,308 s for day 4) with 24 processes on a shared machine. The log is `logs/ac_model_studies/preventive_actions/threshold_sensitivity_n1.log`. The script prints its results and writes no table.

### The extra cost of a verified limit with a second-order term, tested on a new day (`ac_model_studies/preventive_actions/guarantee_cost_day4.py`)

**Question.** On day 3, a first-order formula for the extra cost of a verified limit was too low by a factor of 1.5 to 1.8 (`guarantee_cost.py`), mostly since the cost curve is convex. The formula now has a second term. Let c\*(q) be the least cost of an action that meets the limit q on the risk. With the slope λ = −c\*′(L) and the margin D = W + 2s as before, the predicted extra cost is λD + ½ c\*″(L) D². Does this complete formula predict the extra cost on a new day, from data that are independent of the observed extra cost?

**Order of the steps.**
- The family of settings, the sizes, the seeds, and the rule for the outcome were stored before the first run of this family on day 4. The script had been tested on two hours of day 2 with 200,000 inputs. All results for day 3 were known by then, and for day 4 those for the least-cost dispatch and those of `n1_dispatch_with_risk_limit.py`.
- While the runs of day 4 were made, the form of the comparison was set on the stored runs of day 3. It was stored before any result of this script for day 4 was computed. A stage with direct runs, which test the estimator, was added later, also before any of these results.
- Nothing in the design was changed afterwards. After the results had been read, the stage `parts` was added. It describes the parts of the deviation from the stored runs and has no influence on the outcome.

**Design.**
- Day 4, its inputs, the AC model, the trip thresholds, and the stricter rule are those of the earlier sections. The hours are 0, 2, ..., 22, the reserve is 10%, and the post-outage limits run from m = 1.00 (no action) to 0.64 times the trip thresholds.
- One condition is new. The units in operation at an hour are preset and are the same for all settings, as in a day-ahead commitment. They are all units that run in at least one of the 37 dispatches of the hour without this condition, and each of them produces at least 1 MW in every setting. This gives 22 to 39 units, against 10 to 24 without the condition at m = 1.00, where it raises the energy cost by 0.05% to 0.10%.
- Each hour has 2,000,000 inputs, shared by the ten settings with AC runs, and the estimator is that of the earlier study.
- Prediction. The inputs of an hour are divided at random into two halves. Half 1 gives the prediction, as a planner would make it, from a monotone quadratic fit of log q(m) over the settings with a risk between L/5 and 5L, a quadratic fit of the exact energy cost near the limit, and the margin D.
- Observation. Half 2 gives the truth of the simulation. The procedure of the earlier study (search sample, choice with margin, verification on an independent new sample, up to four attempts) is simulated 4,000 times at each hour. The observed extra cost is the mean cost of the returned setting minus the cost at the limit.
- Fit of the truth. A half has a standard error of 10% to 20% at a setting near the limit, against 5% for the search sample of the procedure. With curves that follow every estimate, as in the earlier study, the extra costs of two halves of day 3 differ by more than a factor of 1.5 at 62% of the hours (mean of 20 divisions), although the same model made both. The truth is therefore the same quadratic fit, made on half 2, and the weights of the stored failures are changed so that the risks lie on it. The share is then 18%. The result without this step is also given.
- Main case. The limit L is 1e-4 on Pr(ENS > 500 MWh), and the half-width W is 20% of it, so D is 29.5% of L. An hour belongs to the case if the risk lies above L at m = 1.00 and below L/2 at m = 0.64 on the curves of both halves.
- Preset rule. The complete formula holds if the ratio of the observed to the predicted extra cost lies within [1/1.5, 1.5] at 80% of the hours or more and for the sum over the hours. It holds partly if only one of the two is true.

**Result.** By the preset rule, the complete formula holds partly on day 4. The sum over the hours lies within the factor (3,864 dollars an hour predicted and 4,464 observed, ratio 1.16), but only 7 of the 11 hours of the case do. The first-order term alone also holds partly, with the same number of hours and a ratio of the sums of 1.43.

| Comparison | Day 4, ratio of observed to predicted extra cost by hour (median) | Hours within a factor of 1.5 | Ratio of the sums | By the preset rule | Day 3, for description (used for the development) |
|---|---|---|---|---|---|
| **Prediction from half 1, observed on half 2 (main comparison), complete formula** | 0.64 to 2.00 (1.10) | 7 of 11 | 1.16 | **partly** | 10 of 12, 1.03, holds |
| The same, first-order term alone | 0.82 to 2.30 (1.37) | 7 of 11 | 1.43 | partly | 9 of 12, 1.29, partly |
| The same, D read along the fitted curve | 0.59 to 1.92 (1.04) | 6 of 11 | 1.07 | partly | 10 of 12, 0.95, holds |
| Curves of half 2 for both sides, complete formula | 0.83 to 1.47 (1.07) | 11 of 11 | 1.16 | holds | 12 of 12, 1.11, holds |
| The same, first-order term alone | 1.15 to 1.76 (1.34) | 8 of 11 | 1.42 | partly | 7 of 12, 1.39, partly |
| The same, D read along the fitted curve | 0.75 to 1.39 (0.98) | 11 of 11 | 1.09 | holds | 12 of 12, 1.04, holds |
| Prediction from half 1, observed on half 2 without the fit of the truth, complete formula | 0.32 to 2.58 (0.89) | 5 of 11 | 0.94 | partly | 4 of 11, 1.22, partly |
| The same, first-order term alone | 0.41 to 3.13 (1.16) | 5 of 11 | 1.16 | partly | 5 of 11, 1.54, does not hold |

- The four hours outside the factor are 10 h (1.74), 16 h (2.00), 20 h (0.64), and 22 h (1.63). The ratio at an hour is the product of the ratio on the curves of half 2 for both sides, where all 11 hours lie within the factor, and of the change of the prediction from half 1 to half 2, which is sampling error. At 10, 16, and 22 h, both parts contribute about equally (1.36 and 1.28, 1.47 and 1.36, 1.32 and 1.24). At 20 h, the sampling error alone causes the miss (1.15 and 0.56). These parts refer to the fitted curves. At 16 h, the fit itself produces the miss (see the second calculation below).
- On the same fitted curves, the second-order term lowers the ratio of the sums from 1.42 to 1.16 (1.11 on day 3). This does not show that the second-order term improves the prediction for the model itself, since the gain vanishes without the fit (see the second calculation below). Without sampling noise, the margin D costs 1.07 times the prediction if it is read along the curves. With the margin that each setting has, this value is 0.98, on the grid of 0.01 it is 1.08, and noise and repeated attempts raise it to 1.16.
- The outcome depends on the division of the inputs. In 200 further random divisions of the same inputs, which were set in advance as a description, the complete formula holds in 78% and holds partly in 22%. The first-order term alone holds in 24%, holds partly in 64%, and does not hold in 12%. The main division is an unfavorable one, since only 9 of the 200 have 7 or fewer hours within the factor. With the curves of half 2 for both sides, the complete formula holds in all 200 and the first-order term alone in 66%. These divisions are no independent tests, and they do not change the outcome above, which comes from the one division set in advance.
- If the truth follows every estimate of half 2, the complete formula also holds partly (5 of 11 hours, ratio of the sums 0.94), as it does in all 200 further divisions.
- The comparison of the earlier study, with such curves of half 2 on both sides, gives the same picture as on day 3. The first-order term does not hold (6 of 11 hours, ratio of the sums 1.58), and the margin D read along the curve holds (9 of 11 hours, 1.06).
- The observed extra cost is 0.35% of the dispatch cost of the 11 hours (0.08% to 0.69% by hour), in addition to the action that meets the limit without a margin, which costs 0.99%.
- Hour 4 was left out by the preset rule, since the fitted risk without action is only 0.85 of the limit there. The other 11 hours belong to the case, so the family was not extended below m = 0.64.
- The procedure returned an action in all repetitions, after 1.01 to 1.13 attempts on average, and no returned action exceeded the limit on the curves.

| Hour | Risk without action | m at the limit, half 1 / half 2 | Cost of the action at the limit | Predicted, first-order term, $/h | Predicted, complete formula, $/h | Observed extra cost, $/h (share of the dispatch cost) | Ratio, complete formula | The same with the curves of half 2 for both sides |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.21e-04 | 0.896 / 0.895 | 0.26% | 133 | 191 | 149 (0.16%) | 0.78 | 0.91 |
| 2 | 1.60e-04 | 0.953 / 0.966 | 0.05% | 54 | 70 | 66 (0.08%) | 0.93 | 0.83 |
| 6 | 3.54e-04 | 0.844 / 0.853 | 0.50% | 308 | 376 | 327 (0.32%) | 0.87 | 1.05 |
| 8 | 3.55e-03 | 0.784 / 0.800 | 1.49% | 418 | 496 | 534 (0.41%) | 1.08 | 1.10 |
| 10 | 8.54e-04 | 0.792 / 0.775 | 1.69% | 402 | 479 | 832 (0.69%) | 1.74 | 1.36 |
| 12 | 1.37e-03 | 0.835 / 0.810 | 0.78% | 186 | 229 | 273 (0.27%) | 1.19 | 0.90 |
| 14 | 7.44e-04 | 0.837 / 0.829 | 0.60% | 176 | 223 | 267 (0.25%) | 1.20 | 1.07 |
| 16 | 1.69e-03 | 0.816 / 0.808 | 1.15% | 295 | 339 | 677 (0.56%) | 2.00 | 1.47 |
| 18 | 3.28e-03 | 0.828 / 0.821 | 1.56% | 452 | 565 | 620 (0.44%) | 1.10 | 1.04 |
| 20 | 3.32e-03 | 0.810 / 0.840 | 1.37% | 584 | 750 | 480 (0.34%) | 0.64 | 1.15 |
| 22 | 1.24e-03 | 0.882 / 0.876 | 0.58% | 121 | 147 | 239 (0.20%) | 1.63 | 1.32 |

**Test of the estimator.** The preset units change the dispatch without action, so new direct runs were made, 250,000 at each of the 12 hours and at each of two settings. In the sum over the hours, the estimates from the stored runs are 1.024 times the direct ones at m = 1.00 (4,119 direct failures, standard error 0.017) and 0.938 times at m = 0.84 (332 failures, standard error 0.057). The largest deviation at one hour is 2.1 standard errors.

**Fit of the risk.** At the 11 hours of the case, the estimates deviate from the fits by 0.8 to 2.3 standard errors (root mean square by hour and half). The deviation is largest at 16 h (2.3 and 2.2), where the risk falls from 1.2 to 0.3 times the limit between m = 0.80 and 0.76. In 8 of the 11 fits of each half, the slope at one end lies at its lower bound, which is half of the slope at the other end. The second derivative therefore rests partly on this bound, which was set on day 3. The data reject the smooth form. The weighted sum of the squared deviations over the 11 hours is 330, against at most 60 in 300 resamples in which the form is exactly true, and the form is rejected at the 5% level at 10 of the 11 hours (249 against at most 63 on day 3).

**Computation.** 2.4e8 scored inputs and 760,361 AC runs took 6.9 core-hours and 36 min with 20 processes on a shared machine, and the 6,000,000 direct runs took another 8 min. The analysis of both days took 30 s, and a second call reproduced that of day 4 line by line. Another calculation of the main comparison with separate code, which is not part of the repository, gave the same predictions within 0.1%, and its simulated costs agree within 1.7 standard errors at every hour.

**Second calculation with separate code** (after all results had been read; it is not part of the repository). It reproduced the main numbers, and the outcome by the preset rule is the same (partly for both formulas). It also showed how far the numbers reach.
- The observed extra cost is the cost on a curve that was smoothed with the same form as the prediction, and not on the risks that the model gives. With 2,000,000 inputs an hour that are independent of the prediction (half 2 and 1,000,000 new inputs) and without the fit, the ratio of the sums is 0.84 for the complete formula (5% to 95% of the resamples, 0.75 to 0.98) and 1.04 for the first-order term alone (0.92 to 1.21), with 7 and 8 of the 11 hours within the factor. Both hold partly. An improvement by the second-order term is therefore not shown.
- At 16 h, every sample gives an extra cost of 212 to 244 $/h without the fit, against 677 with the fit and 339 predicted. The fit produces this miss, and the formula is too high there, not too low.
- The outcome depends on which half predicts. With the two halves exchanged, the complete formula holds (10 of 11 hours, ratio of the sums 1.06), and so does the first-order term alone (9 of 11 hours, 1.30). One division of one day cannot separate the two formulas.
- The margin D is a constant set in advance (29.5% of the limit) and no prediction from data. The study tests only the cost as a function of the risk.
- The settings with AC runs are 0.04 apart in m, while D corresponds to 0.01 to 0.07, so the cost of the margin rests on interpolation. Runs at steps of 0.01 near the limit, made after the outcome was known, point to a smaller extra cost (about 2,530 $/h over 10 hours, against 4,304 here). A stronger test would use more inputs at such steps in place of a fit of the truth.

**Limits.**
- The test is one day with one division of the inputs, and the noise of the halves limits what the rule can show. Even on day 3, where the form of the comparison was set, the rule gives "holds" in only 78% of the 200 further divisions.
- Prediction and truth use the same form of the fit, so the test does not show an error of this form. The comparison without the fit of the truth contains such an error, but also the noise of every single estimate.
- The fit of the truth is a decision of this study, taken on day 3 before any result of this script for day 4 was computed. The outcome is "partly" with and without it, but the number of hours within the factor depends on it.
- Both sides use the same AC model and the same exact dispatch costs. An error of the model would change both sides.
- Days 3 and 4 differ in the load profile and in the treatment of the units, so the effect of the preset units was not separated.
- At 7 of the 11 hours (8 to 20 h), no dispatch meets all post-outage limits at the setting on the limit. The largest excess is 12 to 29 MW, and its penalty is not part of the cost. The cost has no start-up and no-load costs, so the cost of keeping the preset units in operation is not complete.
- One family of actions with one parameter, one system, and one level of the risk were studied. The half-widths are normal approximations, and no allowance is made for failures below the level of the score.
- The models are preliminary and have not been validated against observed cascades, and half of their inputs start with an outage, so every risk is one within this model.

The log is `logs/ac_model_studies/preventive_actions/guarantee_cost_day4.log`, with the four stages one after the other, and the values by day and hour are in `tables/ac_model_studies/day_ac_cost_day4.dat`.

### A dispatch matched to the net load observed before a contingency (`ac_model_studies/preventive_actions/net_load_rule.py`), not lower by the rule set in advance

**Question.** The units in operation are preset a day ahead, and before any contingency the operator observes the total net load of the hour (realized zonal loads minus solar output). Does a simple rule that matches the dispatch to this observed state, without learning, lower the preventive cost at the same limit on the cascade risk, compared with the best single dispatch?

**Order of the steps.** The question, the rule with two dispatches, the family of dispatches, the choice on one half of the inputs, and the rule for the outcome were set before the study. All results for days 1 to 3 had been read, and for day 4 those of the least-cost dispatch, but no cost, unit, or run of the family with preset units. The code was written and tested on the stored runs of `guarantee_cost.py` for day 3. There, a rule with a state drawn at random, which has no information, also had a preventive cost 8.5% below that of the single dispatch. The comparison at the same risk, the mean over 200 random divisions, and this control were therefore added before the script was stored, and the script states that a lower cost counts as an effect of the observed state only if it is at least 10% at the same risk as well. The script was stored before its first run on day 4. The runs of day 4 were made by `guarantee_cost_day4.py`. Nothing in the design was changed afterwards, and two stages that were added after the results had been read are described below.

**Design.**
- Model, inputs, and family. Day 4, hours 0, 2, ..., 22, with the AC model and the stricter rule as in `verified_actions.py`. The reserve is 10%, and the post-outage limits tighten from m = 1.00 (no action) to 0.64, with energy costs at steps of 0.01 and AC runs at steps of 0.04. All settings of an hour have the same units in operation. The ten settings with runs share 2,000,000 inputs an hour, and the net load of every input follows from its number and the seed.
- Rule. Two dispatches A and B of the family, A with the lower cost, and a threshold. B applies if the observed net load relative to its forecast exceeds the threshold, and A applies otherwise. The cost and the risk of the rule follow from the stored runs, since the settings share the inputs.
- Choice. The inputs of an hour are divided into two halves of 1,000,000. Their numbers follow the families of initial outages, so the halves are blocks of a random order and not blocks of consecutive numbers. On the first half, each choice is the least-cost one that meets estimate + 2 standard errors + 0.2L ≤ L, with L = 1e-4 on Pr(ENS > 500 MWh). The single dispatch is chosen at steps of 0.01 on the fitted curve of `guarantee_cost.py`. The rule is chosen among the pairs of settings with runs and eleven quantiles of the net load (505 candidates, with the ten single settings). The grid of the single dispatch is finer, which does not favor the rule. The larger number of candidates does favor it, and the control measures this effect.
- Test. On the second half, the risks of both choices are estimated, and the limit is tested at every hour with the betting test of `verified_actions_random_accurate_runs.py` at the level 0.025/24. The single dispatch is tested at the nearest setting with runs that has at least its cost.
- Preset rule for the outcome. The preventive cost is the energy cost above that of m = 1.00 with the same units. "Lower cost" if its sum over the hours is at least 10% below that of the best single dispatch and the limit is verified for the rule at no fewer hours than for the single dispatch, "no clear difference" if the reduction is between 0 and 10%, and otherwise "not lower".

**Result.** By the preset rule, the cost is not lower. The preventive cost of the rule is 12.5% below that of the best single dispatch (16,226 against 18,534 $/h, ratio 0.875 [0.781, 0.948]), but the limit was verified on the second half at none of the 12 hours for the rule and at two hours (0 and 20) for the single dispatch. On 6,000,000 new inputs an hour, it was verified at 11 hours for the rule and at all 12 for the single dispatch. The reduction of 12.5% also overstates the effect of the observed net load. The mean risk of the rule on the new inputs is 8% higher than that of the single dispatch, and in the mean over 200 divisions the rule costs 10.4% less than the single dispatch, while the same rule with a random state costs 9.1% less. The observed net load has a small effect. At the same cost it lowers the risk by about 5%, and at the same risk the rule costs about 6.5% less than a single dispatch, by the last stage below.

| Relative to the best single dispatch, sums over the 12 hours | Observed net load | Random state (control) | Net load observed with an error of 1% of the load | Two state variables |
|---|---|---|---|---|
| Preventive cost, main division | 0.875 [0.781, 0.948] | | 0.891 | 0.846 |
| Preventive cost, mean over 200 divisions | 0.896 [0.836, 0.925] | 0.909 | 0.897 | 0.857 [0.785, 0.880] |
| Risk on the half without part in the choice, mean over the divisions (single dispatch 5.64e-5) | 6.18e-5 | 6.18e-5 | 6.22e-5 | 6.61e-5 |
| Preventive cost at the same risk, mean over the divisions | 0.881 [0.845, 0.962] | 0.890 | 0.886 | 0.877 [0.838, 0.972] |
| Risk at the same preventive cost, mean over the divisions | 0.942 [0.909, 1.003] | 0.980 | 0.944 | 0.946 [0.922, 1.008] |

- At the same risk, the reduction is 11.9%, above the 10% that the script requires for an effect of the state. The control, which has no information, reaches 11.0%. This condition therefore does not separate the effect of the state from that of the choice among many candidates, as the design had assumed. The rule and the control differ by about one percentage point in both comparisons. The last stage below avoids this problem.
- The reduction of the main division rests on one hour. At 20 h, the rule saves 1,278 $/h (55% of the sum), but its risk is 2.3 times that of the single dispatch on the second half and 1.2 times on the new inputs. Without this hour, the rule costs 7.3% less.
- The net load tells little about a failure. The half of the time with the larger net load holds 59% of the risk without action and 56% of that with the single dispatch, and the tenth of the time with the largest net load holds 12% and 14%.
- The rule applies the dispatch B for half of the time on average. At 18 h, a single setting was the best choice.
- An error of 1% of the load in the observation changes the result by at most one percentage point in the means over the divisions. A second state variable (the net load of one of the six zones) lowers the cost further, but at the same risk the ratio is nearly the same (0.877 against 0.881). No control was run for this rule here (see the second calculation below).

| Hour | Single dispatch, m | Cost, $/h (share of the dispatch cost) | Risk on the second half, on new inputs | Rule, m of A and B | Share of time with B | Cost, $/h | Ratio of the costs | Risk on the second half, on new inputs |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.75 | 869 (0.96%) | 3.80e-5, 5.22e-5 | 0.80, 0.72 | 0.20 | 661 | 0.76 | 4.07e-5, 4.80e-5 |
| 2 | 0.86 | 276 (0.32%) | 4.52e-5, 5.97e-5 | 0.92, 0.84 | 0.50 | 227 | 0.82 | 4.04e-5, 5.87e-5 |
| 4 | 0.96 | 59 (0.07%) | 4.89e-5, 5.73e-5 | 1.00, 0.96 | 0.70 | 41 | 0.70 | 4.51e-5, 6.59e-5 |
| 6 | 0.78 | 1,042 (1.00%) | 5.96e-5, 6.78e-5 | 0.84, 0.76 | 0.50 | 897 | 0.86 | 7.92e-5, 6.88e-5 |
| 8 | 0.76 | 2,556 (1.98%) | 5.24e-5, 4.96e-5 | 0.80, 0.76 | 0.80 | 2,428 | 0.95 | 5.51e-5, 6.01e-5 |
| 10 | 0.76 | 2,328 (1.93%) | 8.96e-5, 7.77e-5 | 0.84, 0.76 | 0.90 | 2,199 | 0.94 | 9.89e-5, 8.84e-5 |
| 12 | 0.82 | 735 (0.72%) | 8.64e-5, 6.27e-5 | 0.84, 0.80 | 0.20 | 665 | 0.90 | 1.09e-4, 7.42e-5 |
| 14 | 0.78 | 987 (0.94%) | 6.31e-5, 6.26e-5 | 0.84, 0.76 | 0.60 | 917 | 0.93 | 6.44e-5, 7.52e-5 |
| 16 | 0.78 | 1,809 (1.49%) | 5.81e-5, 6.01e-5 | 0.88, 0.76 | 0.70 | 1,691 | 0.93 | 5.83e-5, 5.69e-5 |
| 18 | 0.80 | 2,558 (1.80%) | 5.38e-5, 5.62e-5 | 0.80 at all times | 0.00 | 2,558 | 1.00 | 4.16e-5, 5.62e-5 |
| 20 | 0.71 | 4,354 (3.06%) | 2.14e-5, 3.51e-5 | 0.80, 0.68 | 0.20 | 3,076 | 0.71 | 4.97e-5, 4.23e-5 |
| 22 | 0.84 | 961 (0.82%) | 6.35e-5, 6.93e-5 | 0.88, 0.84 | 0.70 | 866 | 0.90 | 7.21e-5, 7.36e-5 |

In the column for the second half, the risk of the single dispatch is read on the fitted curve, since most of its settings have no runs, and the risk of the rule is the estimate itself. At 18 h, both choices are the same setting, and the two values differ only for this reason.

**Tests on new inputs** (`--stage new`, set in advance). The test on the second half has little power, since the stake reaches 960 only if the estimated risk lies below about 2e-5. At 0 and 20 h, this happened for the single dispatch, which was tested there at the settings m = 0.72 and 0.68 with costs of 1,063 and 5,063 $/h in place of 869 and 4,354. Both choices were therefore tested again on 6,000,000 new inputs an hour, the same for both, and the single dispatch at its own m.
- The limit is verified at all 12 hours for the single dispatch and at 11 hours for the rule. At 10 h, the test of the rule gives no decision (risk 8.84e-5, standard error 0.47e-5). All 24 estimates lie below the limit.
- The mean risk is 6.40e-5 with the rule and 5.92e-5 with the single dispatch, a ratio of 1.08 (standard error 0.02). A part of the lower cost of the rule is thus paid for with a higher risk below the limit.
- With these numbers of hours in place of those of the second half, the preset rule gives "not lower" as well.
- The preset outcome itself rests on the second half. There, the single dispatch was verified only at the two hours where it was tested at a more expensive setting than the chosen one, and at none of the five hours where it was tested at its own setting. The clause on the verified hours thus compares unequal dispatches. "Not lower" is right by the letter of the rule but says little about the cost.
- These tests make no allowance for failures below the level of the score. With the allowance of 10% of `verified_actions_random_accurate_runs.py`, the same inputs would verify the limit at 11 hours for the single dispatch and at 8 for the rule.

**First stage added after the results had been read** (`--stage value`, no run of a cascade model). It separates the effect of the state from that of the larger choice.
- The same two dispatches with the same shares of the time, but at random times, cost as much as the rule. Compared with them, the observed net load lowers the risk by 5.3% [2.2, 8.9] in the mean over the divisions (the ratio by hour lies between 0.80 at 16 h and 1.05 at 0 h). For the random state, this value is 0.4% [-2.2, 1.8].
- Relative to the control, the cost of the rule is 0.987 [0.953, 1.018], and at the same risk it is 0.993 [0.928, 1.047]. The stored runs therefore do not resolve an effect of the state on the cost.
- The comparison at the same risk favors every rule with two dispatches. The fitted curve joins neighboring settings whose estimates do not fall, so the estimate of a setting can lie below the curve, and the curve reaches this risk only at a much higher cost. At 18 h of the main division, where both choices are the same setting, the ratio at the same risk is 0.50. With the plain estimates of the ten settings next to the curve, the ratio at the same risk is 0.963 [0.935, 1.037] for the rule and 0.970 [0.950, 1.040] for the random state.

**Second stage added after the results had been read** (`--stage cost`). The comparison at the same risk depends on the fitted curve. This stage therefore compares the risks at the same cost, on the new inputs of the tests above. At every hour, one single dispatch costs as much as the rule (it changes at random times between two neighboring settings at steps of 0.01), and the two dispatches of the rule are also applied at random times for the same shares of the time. No rule for an outcome was set.

| 12 hours, 6,000,000 new inputs an hour | Preventive cost, $/h | Mean risk | Risk of the rule relative to it (standard error) |
|---|---|---|---|
| Rule on the observed net load | 16,226 | 6.40e-5 | |
| Best single dispatch | 18,534 | 5.92e-5 | 1.082 (0.018) |
| Single dispatch with the cost of the rule | 16,226 | 6.87e-5 | 0.932 (0.015) |
| The two dispatches of the rule at random times | 16,226 | 6.75e-5 | 0.948 (0.013) |

- At the same cost, the observed net load lowers the risk by 5.2% (standard error 1.3%), in agreement with the 5.3% of the stage above. The hour 16 gives 45% of this difference. Two dispatches at random times show no clear advantage over one (risk ratio 0.983, standard error 0.017).
- At the same risk, the rule costs about 6.5% less than a single dispatch (standard error 1.2%), which is below the 10% set in advance. For this value, the cost at which a single dispatch has the summed risk of the rule (17,356 $/h) is read linearly between the two single dispatches of the table. It holds for the risk summed over the hours, so a lower risk at one hour can offset a higher one at another.
- At the same cost, the rule has a lower risk than the single dispatch at seven hours and a higher one at four (8, 10, 12, and 14 h).

**Separate calculation** (not part of the repository). Separate code gave, for all 12 hours, the same thresholds, choices, risks, and largest stakes on the second half, the same costs within 0.001 $/h, the same decisions and risks on the new inputs, and the same ratios in the last stage, with standard errors of 0.014 to 0.018 from 40 groups of inputs. With 600 other random divisions, the ratio of the costs was 0.897 for the rule and 0.910 for the random state (standard error 0.002), at the same risk 0.885 and 0.895, and the risk relative to random times 0.945 and 1.001.

**Second calculation with separate code** (after all results had been read; it is not part of the repository). It reproduced the choices, the costs, the risks, and the tests, and 5,000,000 other new inputs an hour gave the same picture (risk of the rule 1.080 times that of the single dispatch, standard error 0.017, and the limit verified at 11 and 12 hours).
- On these inputs, the observed net load lowered the risk by 4.0% (standard error 1.0%) at the same cost, and by 4.4% (0.8%) with both samples together. Nearly all of this effect comes from 16 and 22 h. Without these two hours, it is 2.1% on the inputs above and 0.4% on the new ones.
- With the same risk at every hour in place of the same summed risk, the rule costs 4.8% [2.9, 7.0] less than a single dispatch.
- The outcome is not stable. Of 200 other random divisions of the stored inputs, 13% give "lower cost", 48% "no clear difference", and 39% "not lower", always since the limit was verified at fewer hours.
- A control with random states for the rule with two state variables gave a cost ratio of 0.869, against 0.856 with the observed states, so these states also add only about one percentage point.

**Computation.** The first stage makes no AC run and took 28 s with 10 processes, and the stage `value` took 40 s. The tests on new inputs took 377,595 AC runs, 1.9 core-hours, and 16 min with 10 processes on a shared machine. The last stage took 389,644 AC runs, 2.3 core-hours, and 19 min.

**Limits.**
- One family of actions with one parameter, two dispatches with one threshold, one day, one system, and one level of the risk were studied. The dispatches are those for the forecast. The rule chooses between two of them and does not adapt the outputs of the units to the observed loads, so the study says nothing on such an adaptation.
- The state is the net load of the hour. The initiating outages are drawn independently of it. If their probabilities depended on the observed state, for example through the weather, the state could tell more about a failure than it does here.
- The main quantity comes from one random division and depends on one hour (20 h). The means over the divisions and the new inputs are the better basis for a statement. The new inputs compare the rule and the single dispatch that were chosen at each hour in the main division, and other choices would give other values.
- The time and the ramps for a change between the dispatches are not modeled. They could only raise the cost of the rule.
- The rule with two state variables has more candidates and no control in this script, so its lower cost in the main quantity is no sign of an effect of the second variable.
- The intervals describe the sampling error of the runs for this day and not other days. No allowance is made for failures below the level of the score.
- The cost is energy cost, without start-up and no-load costs. The models are preliminary and have not been validated against observed cascades, and half of their inputs start with an outage, so every risk is one within this model.

The log is `logs/ac_model_studies/preventive_actions/net_load_rule.log`, and the values by hour are in `tables/ac_model_studies/day_ac_state_rule.dat`.

## Benchmarks with known answers

The answers of these benchmarks are known, so they test the methods. They are not power-grid results.

### Warm starts across hours (`method_benchmarks/warm_start.py`)

**Setup.** 10-dimensional benchmark with a linear and a four-branch limit state that move from hour to hour; defensive share c0 = 0.1; preliminary batch of 200 samples; at most 4 mixture components; standard deviations widened 1.5 times. Cost is the number of evaluations for a 10% CoV, and the comparison is SuS run independently at each hour.

**At a drift of 0.3σ an hour:**
- the 24-hour sweep is 9.06 times less costly than independent SuS (four-branch), or 14.33 times (linear);
- the relative error is −0.75% (standard error 0.47%) over 681 estimates (four-branch);
- sweeps returned to SuS in 9 of 690 hours (1.3%, four-branch).

**Faster drift:**
- at 0.6σ an hour, the sweep is 4.99 times less costly (four-branch) and 16.88 times less costly (linear);
- at 1.2σ an hour, the gain reverses, with ratios of 0.13 (four-branch) and 0.05 (linear).

### Surrogate bias and random accurate runs (`method_benchmarks/surrogate_bias_and_cost.py`, panel (c))

**Setup.** Four-branch benchmark with p_F = 4.49e-3; 400 repetitions of 2e4 samples.

| Estimator | Mean relative error | Share on the accurate model |
|---|---|---|
| Surrogate only | −57.8% | 0% |
| Accurate runs within a preset margin alone | −29.2% | 0.4% |
| Random accurate runs | −1.4% (sd 19.8%) | 10.3% |
| Direct Monte Carlo | −0.6% | 100% |

This benchmark counts only the share of evaluations on the accurate model. The test with the power-grid model above also counts the cost of the fast model, and there random accurate runs do not reduce the work.

### False acceptances under adaptive stopping (`method_benchmarks/early_stopping.py`, panel (e))

**Setup.** Known p_F = 1e-4; relative variance v = 0.0953; 2,000 sequences; nominal level 2.5%. A sequence counts as a false acceptance by n if its upper bound falls below p_F at some repetition up to n.

| Upper bound | False acceptances by n = 400 |
|---|---|
| Anytime-valid sequence | 2.2% |
| Fixed-sample bound with known v | 21.9% |
| Student-t bound | 29.9% |

The median width ratio (sequence over fixed-sample bound) at n = 100 is 1.40. Panel (e) draws the Student-t bound of this table.

### Declared relative variance (`method_benchmarks/declared_variance.py`)

The anytime-valid sequence needs a declared value of its relative variance v. This computation declares v from the inflated estimate of a preliminary sample, and it also under-declares v twofold. Panel (e) does not draw these curves.

**Setup.** The 2,000 sequences of 400 repetitions are those of `early_stopping.py` (seed 20261018), unchanged.
- **Repetitions.** Each repetition is the mean of 50 importance-sampling draws for a linear limit state in standard Gaussian space with p_F = 1e-4 (β_r = 3.7190). The draws come independently from the defensive mixture 0.1 φ + 0.9 φ(· − β_r), so the weights are at most 10 and v = 0.0953.
- **Sequence.** The sequence is that of `early_stopping.py` (Catoni tests with bets tuned to 100 repetitions, δ = 0.05, nominal level 2.5%) with a declared v_d in place of v.
- **Preliminary sample.** For the preliminary sample, v_d = k v_hat, where v_hat is the squared sample coefficient of variation of 20 further repetitions for each sequence (seed 45001). The inflation factor k = 1.878 is the 95th percentile of v/v_hat over 100,000 preliminary samples of 20 repetitions (seed 45002). The repetitions of the preliminary sample are not counted in n.
- **Half-widths and intervals.** Half-widths are (upper end − lower end)/(2 p_F) of the set retained at n = 400, with the ends found by bisection. Intervals are 95% Clopper-Pearson intervals.

| Declared v_d | False acceptances by n = 10 | By n = 100 | By n = 400 (95% interval) | Mean relative half-width at n = 400 |
|---|---|---|---|---|
| v | 0.00% | 1.25% | 2.20%, 44 of 2,000 (1.60 to 2.94%) | 5.39% |
| 1.878 v_hat (preliminary sample) | 0.00% | 0.40% | 0.70%, 14 of 2,000 (0.38 to 1.17%) | 7.22% |
| v/2 | 0.05% | 8.55% | 13.90%, 278 of 2,000 (12.41 to 15.49%) | 3.88% |

The curves for v and for the Student-t bound are byte-identical to `e_anytime_valid.dat` and `e_estimated_variance.dat`. The Student-t bound fell below p_F in 599 of the 2,000 sequences (29.95%, printed as 29.9%).

Over the 2,000 sequences, the v_d of the preliminary sample is 1.864 v on average (median 1.792 v; 5th to 95th percentile 1.009 v to 2.964 v). It lies below v in 94 sequences (4.7%; smallest 0.464 v), which hold 6 of its 14 false acceptances. The preliminary sample widens the set at n = 400 by about a third (ratio of the mean half-widths 1.338; median of the ratio for each sequence 1.329; 5th to 95th percentile of the half-width 5.39 to 9.23%, against 5.25 to 5.53% for v). With v/2, false acceptances first exceed 2.5% at n = 32.

**Other declared values.** The script prints these without writing tables.

| Declared v_d | By n = 10 | By n = 100 | By n = 400 (95% interval) | Sequences with v_d < v (false acceptances among them) |
|---|---|---|---|---|
| v_hat (k = 1) | 0.00% | 2.45% | 4.65%, 93 of 2,000 (3.77 to 5.67%) | 1,110 (87) |
| 1.5 v_hat | 0.00% | 0.95% | 1.45%, 29 of 2,000 (0.97 to 2.08%) | 289 (13) |
| v/5, a fivefold under-declaration | 1.45% | 31.40% | 45.00%, 900 of 2,000 (42.80 to 47.21%) | 2,000 (900) |

### Variance safeguard (`method_benchmarks/variance_safeguard.py`, panel (e))

**Setup.** The 2,000 sequences of 400 repetitions are those of the two sections above (v = 0.0953, p_F = 1e-4). The level δ = 0.05 is now split between two tests.
- **Anytime-valid sequence.** Its Catoni tests run at level δ/2, with the threshold log(4/δ), so each side has the level δ/4 = 1.25%.
- **Safeguard.** A betting e-process at level δ/2 runs on D_j = (Z_2j − Z_2j−1)²/2, half the squared difference of the two repetitions Z of pair j. It removes each p for which it rejects Var(Z) ≤ v p², with the declared v. If no p remains, the set is empty, which signals that the declared v is too small.
- **Stopping rule.** The last column of the table stops each sequence when its set first reaches a relative half-width of 20%.

At log(2/δ), with the true v and without the safeguard, the script reproduces `e_anytime_valid.dat` (2.20% at n = 400). The log is `logs/method_benchmarks/variance_safeguard.log` (runtime 109 s).

| Declared v | Safeguard | False acceptances by n = 400 (95% interval) | Emptied by n = 400 | False acceptances at the 20% half-width stop (median n) |
|---|---|---|---|---|
| v | no | 1.00% (0.61 to 1.54) | 0.00% | 0.05% (31) |
| v | yes | 1.00% (0.61 to 1.54) | 0.05% | 0.00% (31) |
| 1.878 v_hat (preliminary sample) | no | 0.40% (0.17 to 0.79) | 0.00% | 0.00% (45) |
| 1.878 v_hat (preliminary sample) | yes | 0.35% (0.14 to 0.72) | 0.90% | 0.00% (45) |
| v/2 | no | 9.45% (8.20 to 10.82) | 0.00% | 0.05% (21) |
| v/2 | yes | 5.90% (4.91 to 7.02); 2.15% by n = 40, 4.90% by n = 100 | 99.75% (29.05% by n = 100) | 0.05% (21) |
| v/5 | no | 38.65% | 0.00% | 1.35% (13) |
| v/5 | yes | 11.85% | 100% | 1.35% (13) |

The log does not print the 29.05%, which is in `e_g4_under2_empty.dat`. With an under-declared v, the safeguard lowers the share of false acceptances (from 9.45% to 5.90% for v/2 and from 38.65% to 11.85% for v/5), but that share stays above the nominal 1.25%.

The nonsequential Student-t bound, stopped at its own 20% half-width, has false acceptances in 7.65% of the sequences (6.52 to 8.90) at a median n of 10. Without that stopping rule, its curve in panel (e), `e_estimated_variance.dat`, reaches 29.95% at n = 400.

### Coverage when repetitions rarely reach a failure mode (`method_benchmarks/rare_failure_mode.py`)

**Question.** The test above under-declares the variance by a uniform factor. Here a preliminary sample under-declares it since the repetitions rarely reach one failure mode, so the estimate of the sequence and the variance of the preliminary sample are both too low for the same reason.

**Setup.** Mode A holds the share 1 − b of p_F = 1e-4, and every repetition estimates it. Mode B holds the share b, and a repetition reaches it with probability ρ. The declared variance is either the true one or 1.878 times the sample variance of a preliminary sample of 20 repetitions. The sequence, its safeguard, the level δ = 5% (1.25% for a false acceptance), and the stop at a 20% relative half-width are those of `variance_safeguard.py`. Each case has 2,000 sequences of 400 repetitions (seeds 49401 to 49403). The script first reproduces the stored tables of `variance_safeguard.py` byte for byte. In a review of the script, the eight cases were simulated with other seeds before the archived run, so approximate results were known; no setting was changed. The log is `logs/method_benchmarks/rare_failure_mode.log` (81 s).

Shares of the 2,000 sequences, all with the safeguard (95% intervals in the log):

| b | ρ | Preliminary samples that missed mode B | Variance of the preliminary sample: false bound at the stop | Variance of the preliminary sample: false bound by n = 400 | Variance of the preliminary sample: no stop by n = 400 | True variance: false bound by n = 400 | True variance: no stop by n = 400 | Student-t: false bound at its own stop |
|---|---|---|---|---|---|---|---|---|
| 0.25 | 0.3 | 0.00% | 0.00% | 0.05% | 0.00% | 0.65% | 0.00% | 9.35% |
| 0.25 | 0.1 | 11.45% | 0.55% | 3.00% | 51.00% | 0.25% | 0.00% | 35.90% |
| 0.25 | 0.03 | 55.65% | 16.00% | 44.85% | 44.35% | 0.00% | 99.80% | 65.25% |
| 0.25 | 0.01 | 81.35% | 49.75% | 80.10% | 18.65% | 0.00% | 100.00% | 79.65% |
| 0.1 | 0.3 | 0.05% | 0.05% | 0.20% | 0.00% | 0.65% | 0.00% | 8.00% |
| 0.1 | 0.1 | 13.00% | 0.00% | 0.30% | 0.00% | 0.45% | 0.00% | 10.80% |
| 0.1 | 0.03 | 53.85% | 0.05% | 6.45% | 18.80% | 0.00% | 0.00% | 20.25% |
| 0.1 | 0.01 | 80.90% | 0.25% | 34.60% | 19.10% | 0.00% | 3.40% | 23.30% |

**Conclusions.**
- With the true variance, false bounds stay at or below 0.65% in every case. The price is width. With b = 0.25 and ρ ≤ 0.03, almost no sequence reaches a 20% half-width within 400 repetitions.
- With the variance of a preliminary sample, the bound fails when a mode with a quarter of the risk is reached by only a few percent of the repetitions, and the safeguard does not prevent it. While the mode is unseen, nothing in the data shows that it is missing.
- The Student-t interval fails more often at its own stop, but it stops after fewer repetitions. After the same number of repetitions, it fails about as often as the sequence at ρ ≤ 0.03 (14.30% against 16.00%, and 52.55% against 49.75%, for b = 0.25). The sequence therefore has no advantage there.
- A declared variance must allow for modes that a preliminary sample can miss. Otherwise a design is needed whose weights bound the variance, so that only the share of risk outside the screened families is declared (see `actions_day.py`).

### One calibration across cascade generations (`method_benchmarks/joint_calibration.py`, panel (b))

**Setup.** Copula benchmark with K = 4 generations; 1e5 calibration cascades; 20 seeds. The gain is the error that one joint calibration allows each generation, divided by the error α/K that the union bound allows.

| Copula | Correlation | Gain at α = 0.10 | Gain at α = 0.01 |
|---|---|---|---|
| Gaussian | 0.5 | 1.32 | 1.10 |
| Gaussian | 0.8 | 1.87 | 1.48 |
| t₃ (same rank correlation) | 0.5 | 1.60 | 1.51 |
| t₃ (same rank correlation) | 0.8 | 2.14 | 2.02 |

The largest gains are 2.14 at α = 0.10 and 2.02 at α = 0.01, so one calibration allows up to about twice the error of the union bound. At α = 0.01 the t₃ gain is about 1.4 times the Gaussian gain (ratios 1.37 and 1.36).

### Verified actions on a synthetic limit state (`method_benchmarks/synthetic_actions.py`)

**Setup.** The limit state is synthetic and Gaussian (X ~ N(0, 1); failure when X > β0 + a), with a continuous action a ≥ 0 at cost c(a) = a and risk limit ε = 1e-4.
- **Point-estimate action.** It is the least action whose failure count on a search sample of n is at most nε.
- **Verified action.** It comes from up to 8 checks, each on a new search sample of n and n new verification samples. Check j searches with a margin of 2 + (j − 1) standard errors, so each rejection adds one. It accepts if the one-sided Clopper-Pearson bound at level 0.05 × 2^−j is at most ε (the levels sum to 0.0498, within δ = 0.05). Both actions use the search sample of the first check.
- **Scope.** The verification uses an exact binomial bound at a fixed n and a limit on an exceedance probability. It does not use the anytime-valid sequence or a limit on the conditional value at risk (CVaR). The same holds for the section on `action_one_hour.py`.
- **Elasticity.** The least action that meets the limit is a_min = 1.263111, and the multiplier of the limit is 1/φ(z_ε), with φ the standard normal density and z_ε its 1 − ε quantile. The elasticity of the least cost, ε/(φ(z_ε) a_min), is 0.200000, so a 1% stricter limit raises the least cost by 0.2%.
- **Replications.** There are 2,000 replications for each n from 1e5 to 1e7 (seeds 46001 to 46007) and 20,000 at n = 1e6 (seed 46101). Violation intervals are Clopper-Pearson. The values marked "exact" are computed without sampling, the point-estimate share from the binomial law and the other values by quadrature.

**Run of 20,000 replications at n = 1e6:**

| Quantity | Value |
|---|---|
| Point-estimate actions above the limit | 10,574 of 20,000, 52.87% [52.18, 53.56] (exact 52.66%) |
| Verified actions above the limit | 5 of 20,000, 0.025% [0.008, 0.058]; every replication returns an action |
| Mean extra cost of verified over point-estimate actions, paired by replication | 7.180% [7.131, 7.229] (exact 7.180%) |
| Relative half-width at n = 1e6, 1.96 (ε(1 − ε)/n)^(1/2)/ε | 19.60% |

**Curves over n** (2,000 replications for each n):
- point-estimate actions exceed the limit in 49.30% to 57.00% of replications (exact 50.84% to 58.30%);
- verified actions exceed it in at most 1 of 2,000 replications (at n = 5e5; largest upper 95% limit 0.278%);
- 73 of 2,000 replications return no action at n = 1e5, 1 at n = 2e5, and none at larger n;
- the mean extra cost falls from 40.69% at n = 1e5 to 1.98% at n = 1e7, and is 7.21% at n = 1e6.

**Check of the sampler** (`synthetic_actions_test.py`). The check draws normal samples by brute force, with 5,000 replications at n = 1e5 and 1,000 at n = 1e6 (seeds 46201 and 46202). Every test it prints (Kolmogorov-Smirnov, chi-square, Spearman, and tests of the violation and no-action counts) gives p ≥ 0.077. The brute-force mean costs lie 1.74 to 1.94 standard errors below the exact values, inside the 95% limits.

With the argument `large` (`python3 -I method_benchmarks/synthetic_actions_test.py large`), the check uses 40,000 replications at n = 1e5 and 10,000 at n = 1e6 (seeds 46211 and 46212). Its mean costs lie within 0.31 standard errors of the exact values (z = +0.05 for the paired extra cost and +0.31 for the cost over a_min at n = 1e5, −0.20 and −0.23 at n = 1e6), so the deviations of the default run are consistent with chance. The smallest p of the large run is 0.037, for the 10 × 10 chi-square test of the joint law at n = 1e5.

## Arithmetic

The numbers of this part are projections from stated assumptions, not measurements.

### Computing cost (`method_benchmarks/surrogate_bias_and_cost.py`)

**Assumptions.** The target is a 10% CoV at p_F = 1e-4. Each evaluation of the accurate model takes 11 s, and the last row of the table sends 5% of the evaluations to that model and the rest to a surrogate that takes 0.01 s. These values are assumptions, not measurements. The test of random accurate runs with the DC model above (`random_accurate_runs_one_hour.py`) does not support the 5% share for a fast model as crude as a truncated cascade.

Single-core time for each hour by estimator:

| Estimator | Single-core time | Formula or assumption |
|---|---|---|
| Direct Monte Carlo | 127.3 days | N = (1 − p)/(p CoV²) |
| Subset simulation | 4.24 days | p0 = 0.1; chain-correlation factor 2 on levels ≥ 2 |
| Multifidelity subset simulation | 5.18 hours | 5% of evaluations on the 11-s model, the rest on a 0.01-s surrogate |

A sweep of 24 hours and 4 seasons by direct Monte Carlo therefore takes about 96 × 127.3 days, or 33 single-core years.

For the 24 hourly risk curves of one day, the last row gives 24 × 5.18 h / 11 s = 11.3 core-hours for each second that an accurate run takes.

### Verification counts (`method_benchmarks/numbers_of_runs.py`)

These counts hold for the verification of one action at p = 1e-4 and rest on the assumptions of the section above. The log is `logs/method_benchmarks/numbers_of_runs.log`.
- By the projection for multifidelity SuS, 1,650 accurate runs give a 10% CoV at 1e-4. This number is 5% of about 3.3e4 evaluations.
- A 20% anytime-valid relative half-width at δ = 0.05 needs log(4/δ)/2 = 2.191 times as many, 3,615 runs. They take 11.0 core-hours at 11 s for each run, or 1.00 core-hour for each action and each second that an accurate run takes.
- The factor log(4/δ) leaves half of δ to the variance safeguard. With log(2/δ), that is, without the safeguard, the count is about 3e3 runs (the script prints 3,043). At 3e3 runs, this is 3e3/3,600 = 0.83 core-hours for each second that a run takes.
- Without structure, an upper bound of 1e-4 needs at least log(1/δ)/p = 29,957 runs, even if none of them fails.
- A CVaR limit that is checked at J thresholds, each at level δ/J, needs log(4J/δ)/log(4/δ) times the runs if the relative variances at the thresholds are similar (1.32, 1.47, and 1.63 for J = 4, 8, and 16).

**Counts with missed failures (second part of the script, added on December 12, 2026).** The counts above assume that the fast model misses no failure. A share χ of the risk may lie where the fast model shows no sign of a failure, and only random checks by the accurate model find these failures. With n accurate runs spent on such checks, their relative variance is χ/(n p), as in direct Monte Carlo. The gain over direct Monte Carlo in accurate runs is therefore below 1/χ for every split of the runs. The table gives the split with the fewest accurate runs.

| Missed share χ | Accurate runs for a 10% CoV at 1e-4 | Times the runs without missed failures | Gain over direct Monte Carlo (1e6 runs) | Upper limit 1/χ |
|---|---|---|---|---|
| 0 | 1,650 | 1.00 | 606 | none |
| 1e-4 | 2,562 | 1.55 | 390 | 10,000 |
| 4e-4 | 3,675 | 2.23 | 272 | 2,500 |
| 1e-3 | 5,219 | 3.16 | 192 | 1,000 |
| 3.5e-3 | 9,956 | 6.03 | 100 | 286 |
| 1.1e-2 | 21,171 | 12.83 | 47 | 91 |

- A check of one CVaR limit with J = 8 thresholds at δ = 0.05 and a 20% half-width takes 5,331 accurate runs without missed failures and 16,861 at χ = 1e-3, if the variance is known. Direct Monte Carlo with an exact bound 20% above a risk of 1e-4 takes 1.83e6 runs at the same level.
- A full day at χ = 1e-3 has 24 bounds that hold jointly (level 0.025/24 each, 20% half-width) and, at every hour, two checks of an action with 8 thresholds. With the variance of a preliminary sample of 20 repetitions raised 1.878 times, as in `stratified_sampling_day.py`, the bounds take 7.55e5 accurate runs and the checks 2.08e6, 2.83e6 in all. That is 3,149 core-hours at 4 s for each run and 8,660 core-hours at 11 s. Direct Monte Carlo with exact bounds of the same width and levels needs 2.77e8 runs, 98 times as many.
- The share χ = 1e-3 is about the smallest that 3e7 direct runs can confirm: they give about 3,000 failures at p = 1e-4, and if none of them is missed, the 95% upper limit is 1.0e-3. The test day gave a larger share, 1.1%, for screens with the DC model against the AC model (see the section on `verified_actions.py`).
- The 3.3e4 evaluations behind these counts are a projection. The preset design of `stratified_sampling_day.py` needs about 2.3e4 runs at a risk of 1e-4 in the DC model, but about 2.2e5 in the AC model with DC screens. The counts above therefore assume a fast model whose score separates the failures of the accurate model about as well as the DC screens do for the DC model.

**Counts with the gain of the multifidelity estimator in the AC model (third part of the script, added on December 12, 2026, after the results of `random_accurate_runs.py` were read).** The multifidelity estimator needs 3.353e5 AC runs for a 10% CoV at each of 23 hours, 14,580 an hour. With this number in place of the 1,650 runs above and no separate share of missed failures, the counts are as follows.
- The verification of one CVaR limit with 8 thresholds at δ = 0.05 and a 20% half-width takes 47,100 accurate runs at a known variance and 88,450 with the variance of a preliminary sample of 20 repetitions raised 1.878 times. Direct Monte Carlo with an exact bound takes 1.83e6.
- A full day (24 joint bounds and two verifications at every hour, as above) takes 1.02e7 accurate runs, or 31,100 core-hours at 11 s for each run. Direct Monte Carlo takes 2.77e8 runs.
- These counts hold if a more detailed accurate model gives the same gain, which has not been tested. They leave out the training runs, 163,822 on the test day.

## What was known when the scripts were stored

Except for `random_accurate_runs_adaptive.py`, `n1_dispatch_double_outages.py`, `missed_share_and_action_cost.py`, `risk_outside_secure_operation.py`, `all_outages_baseline.py`, `n1_dispatch_verified_hours.py`, `propagation_of_outages.py`, the seven scripts whose names begin with `nested_levels`, `random_accurate_runs_further_outages.py`, `random_accurate_runs_2000_bus.py`, `other_operating_points_2000_bus.py`, `random_accurate_runs_2000_bus_points.py`, `threshold_sensitivity_n1.py`, `double_outage_limits_utility_rates.py`, `no_outage_runs_double_limits.py`, `further_outages_as_in_records.py`, `no_outage_runs_further_outages.py`, and `stress_variables_new_seasons.py`, the scripts were developed before this repository was created, so its history does not show these steps. The history holds the first two of these scripts, with their methods and their rules for the outcome, as they were stored before their runs on the test days. The other ones were added together with their results, so the history does not show the versions of `risk_outside_secure_operation.py`, `all_outages_baseline.py`, `n1_dispatch_verified_hours.py`, `propagation_of_outages.py`, `nested_levels.py`, `nested_levels_supplement.py`, `nested_levels_screened.py`, `nested_levels_complete.py`, `threshold_sensitivity_n1.py`, `double_outage_limits_utility_rates.py`, `no_outage_runs_double_limits.py`, `further_outages_as_in_records.py`, and `no_outage_runs_further_outages.py` that were stored before their runs. `random_accurate_runs_further_outages.py` was also added together with its results, but it is the file that was stored before its runs, with the same SHA-256 hash, 02a050e92bb20228019811dd27b795040fdf302778eb74e1fc1aca36b0032ff2. The same holds for `stress_variables_new_seasons.py`, with the SHA-256 hash 01867f8ed6ad1a732e7fa10e01bc9c6074a8c2d0bdf903409dba8ea4aedbb5eb, which the second line of its log also gives. For `random_accurate_runs_2000_bus.py`, `other_operating_points_2000_bus.py`, and `random_accurate_runs_2000_bus_points.py`, the first line of each log gives the SHA-256 of the script that ran, and the files in this repository have the same SHA-256. The second column says whether a script was stored before its archived runs and what was known at that moment. Tests of the code, training runs, and runs on design days could come before, as the sections and the docstrings say. The entry "no" marks a script that was not stored before its runs.

The table leaves out the three exporters in `summary_figure/` and the scripts that were stored only after their runs. These are `hourly_risk.py`, `stratified_sampling_one_hour.py`, `action_one_hour.py`, `random_accurate_runs_one_hour.py`, `model_form.py`, and the scripts in `method_benchmarks/` except `rare_failure_mode.py`. Where the docstring of one of them says that its settings were preset, no stored version from before its runs shows this.

| Script | Stored before its runs | Later changes |
|---|---|---|
| `stratified_sampling_day.py` | yes, then twice more with changes after reviews, all before any result of day 3 was read | after the results of day 3 were read, printed tables only |
| `actions_day.py` | yes | after its run and before any value was read, tables only |
| `rare_failure_mode.py` | yes | none |
| `ac_model_tests.py`, with `ac_cascade_model.py` | yes | none |
| `action_cvar_one_hour.py` | yes | none |
| `n1_dispatch_day.py` | yes, after the results of `actions_day.py` were known | none |
| `verified_actions.py` | yes, after the results of the DC model for day 3 were known | none |
| `n1_dispatch.py` | yes, after the results of `verified_actions.py` for day 3 were known | none |
| `n1_dispatch_with_risk_limit.py` | yes, after the results of `verified_actions.py` and `n1_dispatch.py` for day 3 were known | none |
| `stress_variables_by_season.py` | yes | none |
| `stratified_design_parts.py` | no, written after the results of `verified_actions.py` were read | none |
| `random_accurate_runs.py`, with `trained_score.npz` | yes, after the results of `verified_actions.py` were known | none |
| `random_accurate_runs_missed.py` | no, written after the results of `random_accurate_runs.py` were read | divided into functions for the second test day, and run again for day 3 |
| `random_accurate_runs_day4.py` | yes, after the results of `random_accurate_runs.py` for day 3 were read and before the first run of any script on day 4 | none |
| `verified_actions_random_accurate_runs.py` | yes | comments and the stage `repeat`, both added after the results were read; this stage was run before this version was stored |
| `random_accurate_runs_level.py` | yes, after the results for day 3 were read and before any result of day 4 was read | two sentences of the description only |
| `random_accurate_runs_gains.py` | no, written after the second calculation of the intervals of both days | none |
| `failure_depth.py` | no, written after the results of `random_accurate_runs.py` were read | none |
| `verified_actions_counts.py` | no, written after the results of `verified_actions.py` were read | none |
| `cvar_limit.py` | yes, after the results of `verified_actions.py` were read and before the first run of any script on day 4 | none |
| `cvar_limit_day4.py` | yes, after all earlier results for day 4 were read and before any CVaR of day 4 was computed | none |
| `voltage_margin.py` | yes, after the direct risks and the results of `stress_variables_by_season.py` were read and before any margin of a test hour was computed | none |
| `bound_coverage.py` | yes, after the results of the multifidelity studies were read | a stage with the true variance and with the failures of the direct runs, added after the main results were read and before its run; then printed lines only |
| `guarantee_cost.py` | yes, after the results of `verified_actions.py` and of the later scripts for day 3 were read | the stage `resample`, added after the results were read and run before this version was stored |
| `guarantee_cost_day4.py` | yes, after all earlier results for days 3 and 4 were read and before the first run of these dispatches on day 4; then the form of the comparison, set on the runs of day 3, and later the direct runs, both before any of its results for day 4 | the stage `parts`, added after the results were read |
| `net_load_rule.py` | yes, before its first run on day 4 | the stages `value` and `cost`, added after the results were read and each before its run |
| `trip_thresholds.py` | yes, after the results of `verified_actions.py` and of its sensitivity to the trip thresholds were read | none |
| `trip_thresholds_rest.py` | yes, after the results of `trip_thresholds.py` and of its second calculation were read | none |
| `bound_coverage_floor.py` | yes, after the results of `bound_coverage.py` were read | none |
| `random_accurate_runs_small_set.py`, with `trained_score_small_set.npz` | yes, after all earlier results for days 1 to 4 were read and before the first run on day 5 or 6; the classifier shortly afterwards, also before this run | none |
| `variance_and_missed_share.py` | yes, after all earlier results for days 3 and 4 were read | the stage `unbiased`, added after the results were read and run before this version was stored |
| `joint_calibration_ac.py` | yes, after all earlier results for days 3 and 4 were read and after the choice of the scale rule on day 2 | the stage `nested`, added after the results were read and before its run; then the repetition with new inputs, before its run |
| `stratified_design.py` | yes, after all earlier results for days 1 to 3 were known, before any result of day 4 was read, and before this script made any dispatch, screen, or run of day 4 | none |
| `stratified_design_second_reference.py` | yes, after the results of `stratified_design.py` were read | after its run, printed output only |
| `warm_start_ac.py` | yes, after all earlier results for days 1 to 6 were read and its settings were chosen on day 3, and before any run or analysis of a warm start on days 4 to 6 | a paragraph of the description, after the second calculations |
| `utility_outage_rates.py` | yes, after all earlier results for days 3 and 4 were read, then again after the test of the code, with a corrected description, and before its full run | the stage `added`, written after the results were read and before its run; then the description only, after the second calculations |
| `random_accurate_runs_adaptive.py` | yes, after all earlier results for days 1 to 6 were read and its settings were chosen on days 3 to 6, and before any dispatch, run, or score of days 7 and 8 | none |
| `n1_dispatch_double_outages.py` | yes, after all earlier results for days 3 and 4 were read and its dispatch was designed on days 1 and 2, and before this dispatch was computed, screened, or run on days 3 and 4 | none |
| `missed_share_and_action_cost.py` | no, written after all earlier results for days 1 to 6 were read; it evaluates stored runs only | part 5 and the rounding of two lower limits, after its results and those of a second calculation were read |
| `risk_outside_secure_operation.py` | yes, after all earlier results for days 3 and 4 were read and after its trial on day 2, and before its first run on days 3 and 4 | the stages `repeat` and `added`, written after the results were read, the first before its run; then names and words of the output |
| `all_outages_baseline.py` | yes, in a first version without the baselines that learn, after all results of `random_accurate_runs_adaptive.py` were read and the numbers from the stored direct runs were calculated, then again after a first start of its new AC runs with a wrong load profile, and before these runs | the main form of the calculation, the intervals, the baselines that learn with their processor time, and the stricter count, after its results and those of the second calculation were read |
| `n1_dispatch_verified_hours.py` | yes, after all earlier results for days 3 and 4 were read and its counts for the limit of 1e-4 and for cascades that start with an outage were known from stored runs, and before any of its new runs | paths, options, names of the collapse rules, printed lists of hours and estimates at the hours with a failure, and further columns of the table, after the results were read |
| `propagation_of_outages.py` | yes, after all earlier results for days 3 and 4 and its own for the design days 1 and 2 were read and a review had added the two variants, and before its run on days 3 and 4 | paths, options, a shorter description and shorter code with the same numbers, and printed lines (the ranges over the variants in place of a sentence, the interpolated factors for the variants, and the share of five branches in generation 2), after the results were read |
| `nested_levels.py`, with `schedule_score_first.npz` and `schedule_score_second.npz` | yes, after all earlier results for days 1 to 4 were read and its method and scores were set on days 1 and 2, and before any score or estimate of the levels on days 3 and 4 | none in the method; the scores are read without scikit-learn, and a paragraph of the description says what was changed |
| `nested_levels_training.py` | no, written after the results of `nested_levels.py` were read; it joins the programs that had trained the scores before these runs | none |
| `nested_levels_supplement.py` | yes, during the run of `nested_levels.py`, after the estimates and the missed failures at 0 to 11 h of day 3 were read. This stored version, without part 5, printed `nested_levels_supplement_new_direct_runs.log` on December 15, 2026, after the new direct runs of `nested_levels_reference.py` | part 5, added after all results of `nested_levels.py` and those of its second calculation were read, together with its imports, constants, and seed and its lines in the description; also the paths, the command in the description, line breaks of long lines, and the order of the imports |
| `nested_levels_reference.py` | yes, ten minutes after the start of the run of `nested_levels.py` and before any of its results were read; its direct runs were made on December 14 and 15, 2026, after the run of `nested_levels.py` had ended, by another program with its function and seeds. The outcome of its rules was printed after these runs, on December 15 by the function `tables` of the stored version in a process of the second calculation, and again by the present version for its log | the paths, the default of `--models`, the reading of the scores, an import of `os` of its own, line breaks of long lines, and the description (the command, a paragraph on what it needs and stores, the sentence that the runs have not been made, ten minutes in place of six, and a sentence on the results that became known) |
| `random_accurate_runs_further_outages.py` | yes, on December 14, 2026, after all results of `random_accurate_runs_adaptive.py`, the propagation with further outages on days 1 and 2, a training at full size with other seeds, and a look at three hours of day 6 with further outages were known, and before any cascade with further outages on day 7 | none |
| `random_accurate_runs_2000_bus.py` | yes, in a separate folder and with its SHA-256 in the review, after all results of the 118-bus studies were read and its settings were chosen on design runs at the same operating point, and before any run of its test; it was committed to git only after the test | none |
| `other_operating_points_2000_bus.py` | no, but its only run, a reduced run that checks the code, used the present file; written after the results of `random_accurate_runs_2000_bus.py` were read and after one small estimate at each of its four points; its stage `test` has not been run | none |
| `random_accurate_runs_2000_bus_points.py`, with its score (not in this repository) and `random_accurate_runs_2000_bus.py` | yes, after all results of `random_accurate_runs_2000_bus.py`, of its second calculation, and of `other_operating_points_2000_bus.py` were read and after a review that added one rule for the classes, and before any run at the test points, which had been stored before its design began | none |
| `nested_levels_screened.py`, with `screened_score.npz` | yes, after the results of `nested_levels.py` for day 3 were read and its settings were chosen on day 3, and again after a second reading, both times before any of its runs on day 4. The results of `nested_levels.py` and of earlier studies for day 4 existed. By its description, none of them was read for it apart from ranges of the risks, and the second reader saw the mean stored direct risk of each dispatch on day 4 | the paths, the reading of the scores of the first version, and a paragraph of the description |
| `nested_levels_screened_training.py` | no, stored with `nested_levels_screened.py` after its only run; the stored score comes from earlier programs | the paths, the files of the training runs, the place of a new score, and a paragraph of the description |
| `nested_levels_complete.py` | yes, with its second calculation, after its settings were chosen on day 3 with the design results of `nested_levels_screened.py`, and before the run of `nested_levels_screened.py` on day 4 began. By its description, the direct runs and the results of `nested_levels.py` for day 4 were not opened for it | the paths and a paragraph of the description |
| `threshold_sensitivity_n1.py` | yes, after the results of `n1_dispatch.py`, `n1_dispatch_with_risk_limit.py`, and `n1_dispatch_double_outages.py` at the assumed trip thresholds and the sensitivity of `verified_actions.py` to these thresholds were known; the archived run is a second start of the stored script, after the results of the first were lost in a crash | paths, also where environment variables set them, and the command in the description, when it was added to this repository |
| `double_outage_limits_utility_rates.py` | yes, with its SHA-256, after all results of `utility_outage_rates.py` and `n1_dispatch_double_outages.py` were read, and before any run of S or F at the outage rates of the utilities; at 18 h of day 4, where S and F are the N-1 dispatch, the stored runs of `utility_outage_rates.py` already held their result | paths, also where environment variables set them, and the command in the description, when it was added to this repository |
| `no_outage_runs_double_limits.py` | yes, after the results of `utility_outage_rates.py` were known, and before any run of S or F at the outage rates of the utilities and before any of its own runs | paths, also where environment variables set them, the command in the description, and a sentence of the description with the folders that it reads and writes, when it was added to this repository |
| `further_outages_as_in_records.py` | yes, after the earlier results for days 3 and 4 that its docstring lists were known and p and the settings of the attempts were chosen on days 1 and 2, and before any cascade with further outages on days 3 and 4 | paths, options, the command in the description, and the calls of `propagation_of_outages.py` adapted to its present shorter version with the same functions and numbers, when it was added to this repository |
| `no_outage_runs_further_outages.py` | yes, in a first version before any cascade of `further_outages_as_in_records.py` on days 3 and 4, then again after changes of a review of the code, after that script had ended and before its results were read, except for one line on the propagation | paths, options, the command in the description, and the name of the file with the disclosure of that line, when it was added to this repository |
| `stress_variables_new_seasons.py` | yes, on December 14, 2026, with its second calculation and their SHA-256 values in a separate git history, after all results of `stress_variables_by_season.py` and `voltage_margin.py` and the counts of its own functions on the old hours were known, and after the dispatch, base cases, margins, and predictions of the new hours had been computed for both choices of the units out in late fall, and before any cascade run of a new hour | none |
