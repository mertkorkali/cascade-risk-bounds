#!/usr/bin/env python3
"""Model-form sensitivity of the DC cascade risk at 7 PM: how much P(ENS > l) moves when every line rating is 10% lower
or higher, or when propagation stops after three generations (common random numbers).

Run:   python3 -I dc_model_studies/model_form.py [--procs 8]
It needs dl/case118.m (see README). It writes tables/dc_model_studies/mf_ratios.dat and prints every number.
numpy and scipy only.

Preset on December 11, 2026, before any run of this script (a probe of the same day with its own seeds, not archived,
sized the run):
  Model. dc_cascade_model.py unchanged at hour h = 19 (7 PM), copula loading LAMBDA_H[19].
  Variants.
    base         ratings 2.5 times the largest base-case flow, floor 50 MW (those of dc_cascade_model.py); at most 20
                 generations of trips;
    ratings -10% every rating 10% lower (multiplier 2.25 and floor 45 MW, so each rating is exactly 0.9 times its
                 base value); the dispatch is re-solved with the new ratings, as the model always does;
    ratings +10% every rating 10% higher (2.75 and 55 MW, exactly 1.1 times);
    3 generations  base ratings, propagation stopped after three generations of trips (max_gen = 3).
  Runs. N = 10^7 for every variant, with common random numbers: run i uses the same standard Gaussian vector u_i for
  every variant. The u_i come in 100 chunks of 10^5 rows, chunk k from numpy
  default_rng(SeedSequence(20261212).spawn(100)[k]).
  Output. For l = 100, 500, 1,000, and 1,500 MWh: each variant's P(ENS > l), and its ratio to the base value with a 95%
  interval from 2,000 bootstrap resamples of the 100 chunks (paired, so the common random numbers are kept;
  numpy default_rng(20261213)).
"""
import argparse
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # root of the repository
sys.path.insert(0, HERE)
import folders                                                         # puts the folders with code on sys.path
import dc_cascade_model as c118  # noqa: E402

DATA = os.path.join(HERE, "tables", "dc_model_studies")
CASE = os.path.join(HERE, "dl", "case118.m")
H = 19
LAM = float(c118.LAMBDA_H[H])
THR = np.array([100.0, 500.0, 1000.0, 1500.0])
N_CHUNK, CHUNK = 100, 100_000
SEED, SEED_BOOT, B_BOOT = 20261212, 20261213, 2000
VARIANTS = {                      # name: (rating multiplier, rating floor, max generations)
    "base": (2.5, 50.0, c118.MAX_GEN),
    "ratings -10%": (2.25, 45.0, c118.MAX_GEN),
    "ratings +10%": (2.75, 55.0, c118.MAX_GEN),
    "3 generations": (2.5, 50.0, 3),
}
GRIDS = {}


def _init():
    for name, (m, f, _) in VARIANTS.items():
        GRIDS[name] = c118.Grid118(CASE, rating_mult=m, rating_floor=f, verbose=False)


def task(args):
    k, seed_seq = args
    U = np.random.default_rng(seed_seq).standard_normal((CHUNK, GRIDS["base"].udim))
    out = {}
    for name, (_, _, mg) in VARIANTS.items():
        ens = GRIDS[name].simulate(H, LAM, U, max_gen=mg)["ens"]
        out[name] = (ens[:, None] > THR[None, :]).sum(0)
    return k, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()
    if not os.path.isfile(CASE):
        sys.exit("dl/case118.m not found (see README)")
    t0 = time.time()
    _init()
    base = GRIDS["base"]
    for name, g in GRIDS.items():
        ratio = g.rating / base.rating
        print(f"{name:14s} ratings / base: min {ratio.min():.4f}, max {ratio.max():.4f}; max |dispatch change| at 19 h "
              f"{np.abs(g.Pg0[H] - base.Pg0[H]).max():.3f} MW")
    from multiprocessing import get_context
    children = np.random.SeedSequence(SEED).spawn(N_CHUNK)
    counts = {name: np.zeros((N_CHUNK, THR.size), dtype=np.int64) for name in VARIANTS}
    with get_context("fork").Pool(args.procs) as pool:
        for k, out in pool.imap_unordered(task, [(k, children[k]) for k in range(N_CHUNK)]):
            for name, c in out.items():
                counts[name][k] = c
    n = N_CHUNK * CHUNK
    rng = np.random.default_rng(SEED_BOOT)
    boot = rng.integers(0, N_CHUNK, size=(B_BOOT, N_CHUNK))
    print(f"\n{n:,} runs for each variant, common random numbers; wall {time.time() - t0:.0f} s")
    lines = []
    for j, l in enumerate(THR):
        b = counts["base"][:, j]
        print(f"l = {l:.0f} MWh: base P = {b.sum() / n:.4e} ({b.sum()} exceedances)")
        for name in VARIANTS:
            c = counts[name][:, j]
            if name == "base":
                continue
            ratio = c.sum() / b.sum()
            rb = c[boot].sum(1) / np.maximum(b[boot].sum(1), 1)
            lo, hi = np.quantile(rb, [0.025, 0.975])
            print(f"   {name:14s} P = {c.sum() / n:.4e} ({c.sum()}), ratio to base {ratio:.3f} [{lo:.3f}, {hi:.3f}]")
            lines.append(f"{l:.0f} {name.replace(' ', '_')} {c.sum() / n:.6e} {ratio:.4f} {lo:.4f} {hi:.4f}\n")
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, "mf_ratios.dat"), "w") as f:
        f.write("l variant p ratio lo hi\n" + "".join(lines))
    print(f"wrote tables/dc_model_studies/mf_ratios.dat; runtime {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
