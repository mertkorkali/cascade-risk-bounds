"""hourly_risk.py studies the hourly cascade risk of the IEEE 118-bus system with the DC model (see docs/RESULTS.md).

Run from the repository folder:  python3 -I dc_model_studies/hourly_risk.py
It writes hourly_risk_results.json next to this script and hourly_risk.pdf and subset_simulation.pdf in the
repository folder, and it prints every key number. With --figs-only it draws the two figures from
hourly_risk_results.json. With --quick it runs a small test and overwrites hourly_risk_results.json, so use it only in
a copy of the repository.

Experiments
  1. Direct Monte Carlo, N = 1e5, hours 7, 12, 19, hourly copula C_h and annual copula C_ann:
     ENS exceedance curves R_h(l), copula-swap effect Delta_h(100 MWh), share of cascades with 2+ generations.
  2. 24-hour sweep, N = 2e4 for each hour and copula.
  3. Checks: forecast errors switched off; sensitivity to wider (planning-type) marginals.
  4. Fixed-level subset simulation (SuS) versus direct MC for P(ENS > 1000 MWh) at the peak-risk hour.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")          # multithreaded BLAS is 75x slower on these 117x117 solves
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import sys, json, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from dc_cascade_model import (Grid118, LOAD_PROFILE, SOLAR_SHAPE, LAMBDA_H, LAMBDA_ANN, SIG_LOAD, SIG_SOLAR,
                        RATING_MULT, RATING_FLOOR, RESERVE, P_NONE, P_ONE, MAX_GEN)

SEED = 20261021
rng = np.random.default_rng(SEED)
T_START = time.time()
QUICK = "--quick" in sys.argv                            # quick test with small sample sizes
FIGS_ONLY = "--figs-only" in sys.argv                    # rebuild the figures from hourly_risk_results.json
N_MAIN, N_SWEEP, N_SENS = (5_000, 1_000, 5_000) if QUICK else (100_000, 20_000, 100_000)
HOURS = (7, 12, 19)
L100 = 100.0
LGRID = np.concatenate([[0.0], np.logspace(0, np.log10(4000), 97)])   # thresholds for the curves (MWh)
LTAB = [0, 20, 50, 100, 200, 300, 500, 1000, 1500, 2000]
Z = 1.959964


def wilson(k, n):
    p = k / n
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    hw = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return float(max(c - hw, 0.0)), float(min(c + hw, 1.0))


def log_ratio(k1, n1, k2, n2):
    """Delta = log(k1/n1) - log(k2/n2) with the delta-method 95% interval (independent samples)."""
    if k1 == 0 or k2 == 0:
        return float("nan"), float("nan")
    d = np.log(k1 / n1) - np.log(k2 / n2)
    se = np.sqrt((1 - k1 / n1) / k1 + (1 - k2 / n2) / k2)
    return float(d), float(Z * se)


def summarize(r, n):
    e = r["ens"]
    out = dict(n=int(n), p_ens_pos=float(np.mean(e > 0)), mean_ens_mwh=float(e.mean()), max_ens_mwh=float(e.max()),
               p_gen1=float(np.mean(r["ngen"] >= 1)), p_gen2=float(np.mean(r["ngen"] >= 2)),
               p_gen3=float(np.mean(r["ngen"] >= 3)), max_gen=int(r["ngen"].max()), n_capped=int(r["capped"].sum()),
               max_lines_lost=int(r["nlost"].max()))
    out["counts"] = {str(l): int(np.sum(e > l)) for l in LTAB}
    out["R"] = {str(l): float(np.mean(e > l)) for l in LTAB}
    out["R_wilson"] = {str(l): wilson(int(np.sum(e > l)), n) for l in LTAB}
    m = e > L100
    out["ninit_share_given_ens_gt_100"] = (np.bincount(r["ninit"][m], minlength=3) / max(m.sum(), 1)).tolist()
    out["p_gen2_given_ens_gt_100"] = float(np.mean(r["ngen"][m] >= 2)) if m.any() else float("nan")
    out["curve"] = [float(np.mean(e > l)) for l in LGRID]
    return out


def run(g, h, lam, n, label, **kw):
    U = g.sample_u(rng, n)
    t0 = time.time()
    r = g.simulate(h, lam, U, **kw)
    dt = time.time() - t0
    s = summarize(r, n)
    s["runtime_s"] = round(dt, 1)
    print(f"  {label:34s} N={n:6d} {dt:6.1f}s | P(ENS>0)={s['p_ens_pos']:.4f} R(100)={s['R']['100']:.4f} "
          f"R(300)={s['R']['300']:.4f} R(1000)={s['R']['1000']:.5f} | P(2+ gen)={s['p_gen2']:.4f} "
          f"max gen {s['max_gen']} capped {s['n_capped']} | mean ENS {s['mean_ens_mwh']:.1f} MWh")
    return s, r


# ============================================================ grid and self-checks
if FIGS_ONLY:
    results = json.load(open(os.path.join(HERE, "dc_model_studies", "hourly_risk_results.json")))
    main, R_SUS, N_MAIN = results["main_mc"], results["sus"]["repetitions"], results["sus"]["mc_n"]
    ps, sus_mean, sus_ci = np.array(results["sus"]["sus_p"]), results["sus"]["sus_mean"], results["sus"]["sus_mean_ci95"]
    p_mc, mc_ci, cov_mc, sus_cov = results["sus"]["mc_p"], results["sus"]["mc_wilson95"], results["sus"]["mc_cov"], results["sus"]["sus_cov"]
    costs = np.array([results["sus"]["sus_runs_mean"]])
    L_STAR = results["sus"]["target_mwh"]
    print("figures only: hourly_risk_results.json loaded")
else:
  print("=" * 100)
  print("IEEE 118-bus DC cascade study  (seed %d)" % SEED)
  g = Grid118(os.path.join(HERE, "dl", "case118.m"))
  results = dict(seed=SEED, model=dict(
      rating_rule=f"rating_b = max({RATING_MULT} * max_h |F_b,h| over 24 hourly unconstrained-OPF base cases, {RATING_FLOOR} MW)",
      rating_mult=RATING_MULT, rating_floor_mw=RATING_FLOOR, n_lines_at_floor=int((g.rating == RATING_FLOOR).sum()),
      rating_min_med_max_mw=[float(g.rating.min()), float(np.median(g.rating)), float(g.rating.max())],
      load_profile=LOAD_PROFILE.tolist(), solar_shape=[round(float(x), 4) for x in SOLAR_SHAPE],
      lambda_h=LAMBDA_H.tolist(), lambda_ann=LAMBDA_ANN, sig_load=SIG_LOAD, sig_solar=SIG_SOLAR,
      reserve=RESERVE, p_none=P_NONE, p_one=P_ONE, p_two=1 - P_NONE - P_ONE, max_gen=MAX_GEN,
      nominal_load_mw=float(g.Pd.sum()), solar_buses=g.bus_id[g.solar_bus].tolist(),
      solar_installed_mw=float(g.solar_cap.sum()), error_dim=int(g.d), u_dim=int(g.udim),
      committed_units_by_hour=(g.Pg0 > 1e-6).sum(1).tolist(),
      committed_capacity_by_hour_mw=[float(g.Pmax[g.Pg0[h] > 1e-6].sum()) for h in range(24)],
      load_by_hour_mw=[float(g.Pload[h].sum()) for h in range(24)],
      solar_by_hour_mw=[float(g.Psol[h].sum()) for h in range(24)],
      base_max_loading=float((np.abs(g.F0) / g.rating).max()),
      dispatch_change_mw=float(g.dispatch_changed)))
  print(f"[grid] committed units by hour: {results['model']['committed_units_by_hour']}")
  print(f"[grid] load MW at 7/12/19 h: {[round(results['model']['load_by_hour_mw'][h]) for h in HOURS]}, "
        f"solar MW: {[round(results['model']['solar_by_hour_mw'][h]) for h in HOURS]}, "
        f"committed capacity MW: {[round(results['model']['committed_capacity_by_hour_mw'][h]) for h in HOURS]}")
  print(f"[grid] copula loadings: 7 h {LAMBDA_H[7]:.2f}, 12 h {LAMBDA_H[12]:.2f}, 19 h {LAMBDA_H[19]:.2f}, annual {LAMBDA_ANN:.4f}")
  # self-check 1: intact DC PF reproduces the OPF flows at the forecast
  U0 = np.zeros((1, g.udim)); U0[:, 0] = -10.0     # no outage, zero errors
  for h in HOURS:
      out, _ = g.initiating(U0)
      ins, labels, n_isl, keep, Binv = g.topology(out[0])
      Pinj = g.Pg0[h][None, :] @ g.Cg - g.Pload[h][None, :] + g.Psol[h][None, :]
      F = g.flows(ins, keep, Binv, Pinj)[0]
      assert np.abs(F - g.F0[h]).max() < 1e-6, "intact PF differs from OPF flows"
      r0 = g.simulate(h, LAMBDA_H[h], U0)
      assert r0["ens"][0] == 0 and r0["ngen"][0] == 0, "forecast base case must be stable"
  # self-check 2: island balance keeps units in [0, Pmax] and injections summing to zero
  Uc = g.sample_u(rng, 2000)
  r = g.simulate(19, LAMBDA_H[19], Uc)
  print("[check] intact PF = OPF flows; forecast base cases stable at 7/12/19 h; 2000-sample test run: "
        f"P(ENS>0)={np.mean(r['ens'] > 0):.3f}, max gen {r['ngen'].max()}")

  # ============================================================ 1. main Monte Carlo
  print("=" * 100)
  print(f"1. Direct Monte Carlo, N = {N_MAIN}, hours {HOURS}, copulas C_h and C_ann")
  main = {}
  ens_store = {}
  for h in HOURS:
      for cop, lam in (("C_h", LAMBDA_H[h]), ("C_ann", LAMBDA_ANN)):
          s, r = run(g, h, lam, N_MAIN, f"h={h:2d} {cop} (lam={lam:.3f})")
          main[f"{h}_{cop}"] = s
          ens_store[(h, cop)] = r["ens"]
  delta = {}
  for h in HOURS:
      a, b = main[f"{h}_C_h"], main[f"{h}_C_ann"]
      dd = {}
      for l in (100, 300, 1000):
          d, hw = log_ratio(a["counts"][str(l)], N_MAIN, b["counts"][str(l)], N_MAIN)
          dd[str(l)] = dict(delta=d, ci95_halfwidth=hw, factor=float(np.exp(d)) if np.isfinite(d) else None,
                            k_h=a["counts"][str(l)], k_ann=b["counts"][str(l)])
      delta[str(h)] = dd
      d, hw = dd["100"]["delta"], dd["100"]["ci95_halfwidth"]
      print(f"  Delta_{h}(100 MWh) = {d:+.3f} +/- {hw:.3f}  (factor {np.exp(d):.3f}; R_h = {a['R']['100']:.4f} "
            f"[{a['R_wilson']['100'][0]:.4f}, {a['R_wilson']['100'][1]:.4f}], R_ann = {b['R']['100']:.4f} "
            f"[{b['R_wilson']['100'][0]:.4f}, {b['R_wilson']['100'][1]:.4f}])   |log 2| = {np.log(2):.3f}")
      for l in (300, 1000):
          print(f"  Delta_{h}({l} MWh) = {dd[str(l)]['delta']:+.3f} +/- {dd[str(l)]['ci95_halfwidth']:.3f}  "
                f"(k = {dd[str(l)]['k_h']}, {dd[str(l)]['k_ann']})")
  results["main_mc"] = main
  results["delta_main"] = delta
  print(f"  hour ratio R_19(100)/R_7(100) under C_h: {main['19_C_h']['R']['100'] / main['7_C_h']['R']['100']:.2f}; "
        f"R_19/R_12: {main['19_C_h']['R']['100'] / main['12_C_h']['R']['100']:.2f}")
  print(f"  share of cascades with 2+ generations (all samples): " +
        ", ".join(f"{h} h {main[f'{h}_C_h']['p_gen2']:.4f}" for h in HOURS) +
        " | given ENS > 100: " + ", ".join(f"{h} h {main[f'{h}_C_h']['p_gen2_given_ens_gt_100']:.3f}" for h in HOURS))
  print(f"  elapsed {time.time() - T_START:.0f} s")

  # ============================================================ 2. 24-hour sweep
  print("=" * 100)
  print(f"2. 24-hour sweep, N = {N_SWEEP} for each hour and copula")
  sweep = {}
  for h in range(24):
      row = {}
      for cop, lam in (("C_h", LAMBDA_H[h]), ("C_ann", LAMBDA_ANN)):
          U = g.sample_u(rng, N_SWEEP)
          r = g.simulate(h, lam, U)
          e = r["ens"]
          row[cop] = dict(k100=int(np.sum(e > 100)), R100=float(np.mean(e > 100)), R100_wilson=wilson(int(np.sum(e > 100)), N_SWEEP),
                          p_ens_pos=float(np.mean(e > 0)), p_gen2=float(np.mean(r["ngen"] >= 2)), mean_ens=float(e.mean()),
                          k300=int(np.sum(e > 300)), k1000=int(np.sum(e > 1000)))
      d, hw = log_ratio(row["C_h"]["k100"], N_SWEEP, row["C_ann"]["k100"], N_SWEEP)
      row["delta100"], row["delta100_hw"] = d, hw
      sweep[str(h)] = row
      print(f"  h={h:2d} lam={LAMBDA_H[h]:.2f} load={g.Pload[h].sum():5.0f} solar={g.Psol[h].sum():4.0f} | "
            f"R_h(100)={row['C_h']['R100']:.4f} R_ann(100)={row['C_ann']['R100']:.4f} Delta={d:+.3f}+/-{hw:.3f} | "
            f"P(ENS>0)={row['C_h']['p_ens_pos']:.4f} P(2+ gen)={row['C_h']['p_gen2']:.4f} mean ENS {row['C_h']['mean_ens']:.1f}")
  results["sweep"] = sweep
  sweep_peak = int(max(range(24), key=lambda h: sweep[str(h)]["C_h"]["R100"]))
  peak_hour = int(max(HOURS, key=lambda h: main[f"{h}_C_h"]["R"]["100"]))
  print(f"  argmax of R_h(100 MWh) over the sweep: {sweep_peak} h; peak-risk hour among the pre-fixed hours {HOURS} "
        f"(N = {N_MAIN}): {peak_hour} h; elapsed {time.time() - T_START:.0f} s")
  results["sweep_peak_hour"], results["peak_hour"] = sweep_peak, peak_hour

  # ============================================================ 3. checks and sensitivity
  print("=" * 100)
  print("3a. Forecast errors switched off (initiating events only), N = %d" % N_MAIN)
  noerr = {}
  for h in HOURS:
      s, _ = run(g, h, LAMBDA_H[h], N_MAIN, f"h={h:2d} no errors", sig_load=0.0, sig_solar=0.0)
      noerr[str(h)] = s
  results["no_error_check"] = noerr
  print(f"3b. Sensitivity (not the base model): planning-type marginals, load sd 10%, solar sd 30%, N = {N_SENS}")
  sens = {}
  for h in HOURS:
      for cop, lam in (("C_h", LAMBDA_H[h]), ("C_ann", LAMBDA_ANN)):
          s, _ = run(g, h, lam, N_SENS, f"h={h:2d} {cop} wide marginals", sig_load=0.10, sig_solar=0.30)
          sens[f"{h}_{cop}"] = s
  delta_sens = {}
  for h in HOURS:
      a, b = sens[f"{h}_C_h"], sens[f"{h}_C_ann"]
      dd = {}
      for l in (100, 300, 1000):
          d, hw = log_ratio(a["counts"][str(l)], N_SENS, b["counts"][str(l)], N_SENS)
          dd[str(l)] = dict(delta=d, ci95_halfwidth=hw, k_h=a["counts"][str(l)], k_ann=b["counts"][str(l)])
      delta_sens[str(h)] = dd
      print(f"  wide marginals: Delta_{h}(100) = {dd['100']['delta']:+.3f} +/- {dd['100']['ci95_halfwidth']:.3f}, "
            f"Delta_{h}(300) = {dd['300']['delta']:+.3f} +/- {dd['300']['ci95_halfwidth']:.3f}, "
            f"Delta_{h}(1000) = {dd['1000']['delta']:+.3f} +/- {dd['1000']['ci95_halfwidth']:.3f}")
  results["sensitivity_wide_marginals"] = dict(sig_load=0.10, sig_solar=0.30, runs=sens, delta=delta_sens)
  print(f"  elapsed {time.time() - T_START:.0f} s")

  # ============================================================ 4. fixed-level SuS vs direct MC
  print("=" * 100)
  L_STAR = 1000.0
  h_sus, lam_sus = peak_hour, LAMBDA_H[peak_hour]
  e_ref = ens_store.get((peak_hour, "C_h"))
  if e_ref is None:   # peak hour outside the main hours: run a reference
      e_ref = g.simulate(h_sus, lam_sus, g.sample_u(rng, N_MAIN))["ens"]
  k_ref = int(np.sum(e_ref > L_STAR))
  p_mc = k_ref / N_MAIN
  mc_ci = wilson(k_ref, N_MAIN)
  print(f"4. Fixed-level SuS vs direct MC at {h_sus} h (C_h), target P(ENS > {L_STAR:.0f} MWh)")
  print(f"  direct MC: k = {k_ref} of {N_MAIN}: p = {p_mc:.3e}, Wilson 95% [{mc_ci[0]:.3e}, {mc_ci[1]:.3e}], CoV {np.sqrt((1 - p_mc) / max(k_ref, 1)):.3f}")
  # levels fixed from the direct-MC curve (pilot): successive conditional probabilities near 0.25, then the target
  levels = [0.0]
  while True:
      Rprev = np.mean(e_ref > levels[-1])
      cand = [l for l in LGRID if l > levels[-1] and np.mean(e_ref > l) <= 0.25 * Rprev]
      if not cand or np.mean(e_ref > cand[0]) <= 1.5 * p_mc or cand[0] >= L_STAR:
          break
      levels.append(float(round(cand[0] / 10.0) * 10.0))
  levels.append(L_STAR)
  print(f"  fixed levels (MWh): {levels}; MC conditional probabilities: " +
        ", ".join(f"{np.mean(e_ref > levels[j]) / (np.mean(e_ref > levels[j-1]) if j else 1):.3f}" for j in range(len(levels))))


  def sus_fixed(ns, rho=0.8, p_joint=0.25):
      """One fixed-level subset-simulation estimate. Returns p, conditional probabilities, cascade runs, acceptance.

      MCMC: conditional-sampling move u' = rho u + sqrt(1 - rho^2) xi, accepted iff ENS(u') > b_j (it leaves
      N(0, I) invariant). Two blocks: with probability p_joint all coordinates move (the initiating event changes);
      otherwise only the forecast-error coordinates (u_3, ...) move and the initiating event is kept."""
      U = g.sample_u(rng, ns)
      Y = g.simulate(h_sus, lam_sus, U)["ens"]
      cost, p, cond, acc = ns, 1.0, [], []
      for j, b in enumerate(levels):
          ok = Y > b
          pj = float(ok.mean())
          cond.append(pj)
          p *= pj
          if j == len(levels) - 1 or pj == 0.0:
              break
          cur, cury = U[ok].copy(), Y[ok].copy()
          nseed = len(cur)
          steps = int(np.ceil((ns - nseed) / nseed))
          Us, Ys, nacc, nprop = [cur.copy()], [cury.copy()], 0, 0
          for _ in range(steps):
              prop = rho * cur + np.sqrt(1 - rho * rho) * rng.standard_normal(cur.shape)
              keep_event = rng.random(len(cur)) >= p_joint
              prop[keep_event, :3] = cur[keep_event, :3]
              y = g.simulate(h_sus, lam_sus, prop)["ens"]
              cost += len(prop)
              a = y > b
              nacc += int(a.sum()); nprop += len(a)
              cur = np.where(a[:, None], prop, cur)
              cury = np.where(a, y, cury)
              Us.append(cur.copy()); Ys.append(cury.copy())
          acc.append(nacc / nprop)
          U, Y = np.concatenate(Us)[:ns], np.concatenate(Ys)[:ns]
      return p, cond, cost, acc


  NS, R_SUS = (500, 3) if QUICK else (3000, 40)
  t0 = time.time()
  sus_runs = []
  for rep in range(R_SUS):
      p, cond, cost, acc = sus_fixed(NS)
      sus_runs.append(dict(p=p, cond=cond, cost=cost, acc=acc))
  t_sus = time.time() - t0
  ps = np.array([x["p"] for x in sus_runs])
  costs = np.array([x["cost"] for x in sus_runs])
  sus_mean, sus_sd = ps.mean(), ps.std(ddof=1)
  sus_cov = sus_sd / sus_mean
  sus_ci = (sus_mean - Z * sus_sd / np.sqrt(R_SUS), sus_mean + Z * sus_sd / np.sqrt(R_SUS))
  cov_mc = np.sqrt((1 - p_mc) / max(k_ref, 1))
  # work-normalized variance ratio: runs x relative variance (lower is better); ratio > 1 favors SuS
  wn_mc = N_MAIN * cov_mc ** 2
  wn_sus = costs.mean() * sus_cov ** 2
  rel_diff = sus_mean / p_mc - 1
  rel_diff_hw = Z * np.sqrt((sus_sd / np.sqrt(R_SUS) / p_mc) ** 2 + (sus_mean / p_mc) ** 2 * cov_mc ** 2)
  print(f"  SuS: {R_SUS} repetitions, ns = {NS} per level, {len(levels)} levels, rho = 0.8, joint-move probability 0.25, {t_sus:.0f} s total")
  print(f"  SuS mean p = {sus_mean:.3e} (95% CI of the mean [{sus_ci[0]:.3e}, {sus_ci[1]:.3e}]), single-run CoV {sus_cov:.3f}, "
        f"min/max {ps.min():.2e}/{ps.max():.2e}")
  print(f"  mean cascade runs per SuS estimate: {costs.mean():.0f} (MC used {N_MAIN})")
  print(f"  mean conditional probabilities: {np.round(np.mean([x['cond'] for x in sus_runs], 0), 4).tolist()}; "
        f"mean MCMC acceptance by level: {np.round(np.mean([x['acc'] for x in sus_runs], 0), 3).tolist()}")
  print(f"  relative difference SuS/MC - 1 = {100 * rel_diff:+.1f}% +/- {100 * rel_diff_hw:.1f}%  "
        f"({'agree' if abs(rel_diff) <= rel_diff_hw else 'DISAGREE'} within 95% limits)")
  print(f"  work-normalized variance (runs x CoV^2): MC {wn_mc:.0f}, SuS {wn_sus:.0f}; ratio MC/SuS = {wn_mc / wn_sus:.1f}")
  print(f"  runs for a 10% CoV: MC {(1 - p_mc) / p_mc / 0.01:.3e}, SuS about {wn_sus / 0.01:.3e}")
  results["sus"] = dict(hour=h_sus, target_mwh=L_STAR, levels=levels, ns=NS, repetitions=R_SUS, rho=0.8, p_joint=0.25,
                        mc_k=k_ref, mc_n=N_MAIN, mc_p=p_mc, mc_wilson95=mc_ci, mc_cov=float(cov_mc),
                        sus_p=ps.tolist(), sus_mean=float(sus_mean), sus_sd=float(sus_sd), sus_cov=float(sus_cov),
                        sus_mean_ci95=[float(sus_ci[0]), float(sus_ci[1])], sus_runs_mean=float(costs.mean()),
                        rel_diff=float(rel_diff), rel_diff_hw95=float(rel_diff_hw),
                        work_normalized_variance=dict(mc=float(wn_mc), sus=float(wn_sus), ratio=float(wn_mc / wn_sus)),
                        runtime_s=round(t_sus, 1), cond_mean=np.mean([x["cond"] for x in sus_runs], 0).tolist(),
                        acc_mean=np.mean([x["acc"] for x in sus_runs], 0).tolist())
  results["runtime_total_s"] = round(time.time() - T_START, 1)
  with open(os.path.join(HERE, "dc_model_studies", "hourly_risk_results.json"), "w") as f:
      json.dump(results, f, indent=1)
  print(f"  hourly_risk_results.json written; total elapsed {results['runtime_total_s']:.0f} s")

# ============================================================ figures (style of surrogate_bias_and_cost.py)
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cc7"
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.6, "lines.linewidth": 1.4,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "pdf.fonttype": 42,
})
W, H = 2.12, 1.62
RECT = [0.235, 0.215, 0.725, 0.745]


def panel():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes(RECT)
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig, ax


fig, ax = panel()
lmask = LGRID >= 10
colors = {7: S1, 12: S2, 19: S3}
for h in HOURS:
    for cop, ls in (("C_h", "-"), ("C_ann", "--")):
        c = np.array(main[f"{h}_{cop}"]["curve"])
        keep = lmask & (c * N_MAIN >= 5)          # stop where fewer than 5 exceedances remain
        ax.plot(LGRID[keep], c[keep], ls, color=colors[h], lw=1.3 if ls == "-" else 1.0,
                label=f"{h} h" if cop == "C_h" else None)
ax.axvline(100, color=INK2, lw=0.6, ls=":", zorder=1)
ax.text(100 * 1.1, 0.27, "100 MWh", color=INK2, fontsize=6.3, ha="left", va="top")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(10, 4000)
ax.set_ylim(1.5e-5, 0.3)
ax.set_xticks([10, 100, 1000])
ax.set_xticklabels(["10", "100", "1000"])
ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1])
ax.set_xlabel(r"ENS threshold $\ell$ (MWh)", labelpad=1)
ax.set_ylabel(r"$\Pr(\mathrm{ENS}>\ell)$", labelpad=1)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 0.09), ncol=3, handlelength=1.2,
          columnspacing=0.7, handletextpad=0.4, borderaxespad=0.0)
ax.text(0.02, 0.02, "solid: $C_h$, dashed: $C_{\\mathrm{ann}}$", transform=ax.transAxes, fontsize=6.3, color=INK2,
        ha="left", va="bottom")
fig.savefig(os.path.join(HERE, "hourly_risk.pdf"))
plt.close(fig)

fig, ax = panel()
jit = rng.uniform(-0.16, 0.16, R_SUS)
ax.plot(1 + jit, ps, "o", ms=2.2, color=S2, alpha=0.55, mec="none", zorder=3)
ax.errorbar([1], [sus_mean], yerr=[[sus_mean - sus_ci[0]], [sus_ci[1] - sus_mean]], fmt="D", ms=3.4, color=INK,
            ecolor=INK, elinewidth=0.8, capsize=2.5, zorder=5)
ax.errorbar([2], [p_mc], yerr=[[p_mc - mc_ci[0]], [mc_ci[1] - p_mc]], fmt="o", ms=3.6, color=S1, ecolor=S1,
            elinewidth=0.8, capsize=2.5, zorder=5)
ax.axhline(p_mc, color=S1, lw=0.5, ls="--", zorder=1)
ax.set_xlim(0.45, 2.55)
ax.set_xticks([1, 2])
ax.set_xticklabels([f"Fixed-level SuS\n({R_SUS} runs)", "Direct MC"], fontsize=6.8)
ax.tick_params(axis="x", length=0, pad=1.5)
ax.set_yscale("log")
lo, hi = min(ps.min(), mc_ci[0]) / 1.5, max(ps.max(), mc_ci[1]) * 4.0
ax.set_ylim(lo, hi)
ax.set_ylabel(r"$\Pr(\mathrm{ENS}>%d\ \mathrm{MWh})$" % int(L_STAR), labelpad=1)
ax.text(1, hi / 1.12, f"{costs.mean() / 1e3:.1f}k runs each\nCoV {sus_cov:.2f}", ha="center", va="top", fontsize=6.3, color=INK2)
ax.text(2, hi / 1.12, f"{N_MAIN / 1e3:.0f}k runs\nCoV {cov_mc:.2f}", ha="center", va="top", fontsize=6.3, color=INK2)
fig.savefig(os.path.join(HERE, "subset_simulation.pdf"))
plt.close(fig)
print("figures written: hourly_risk.pdf, subset_simulation.pdf")
print(f"TOTAL wall time {time.time() - T_START:.0f} s")
