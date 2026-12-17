"""dc_cascade_model.py: a transparent DC-based quasi-steady-state (QSS) cascade model on the IEEE 118-bus system.

It serves to study how the cascade risk changes with the hour and with the copula of the forecast errors (hourly
against annual copula). It was written from scratch and is NOT a validated cascade simulator.

Data: MATPOWER case118.m (official MATPOWER repository), parsed as text with regular expressions.
The file is never executed.

Model summary (the values of the parameters in capital letters are set below):
  * Hourly base case h = 0..23: all loads scaled by LOAD_PROFILE[h] (annual peak = nominal case load at h = 19);
    solar at 25 of the 99 load buses with the bell shape SOLAR_SHAPE[h] (noon solar = 25% of noon load);
    conventional units dispatched by a DC optimal power flow with linear costs (scipy linprog, HiGHS)
    subject to branch ratings, 0 <= Pg <= (1 - RESERVE) Pmax (10% of each committed unit kept as reserve).
  * Branch ratings: rating_b = max(RATING_MULT * max_h |F_b,h| over the 24 hourly base cases, RATING_FLOOR MW),
    where F_b,h is the base-case flow of an unconstrained dispatch (case118 gives no usable ratings: rateA = 0).
  * Uncertainty X_h: 6 zonal load forecast errors (lognormal, relative sd SIG_LOAD) and 6 zonal solar forecast
    errors (normal, sd SIG_SOLAR of the forecast output, truncated at zero), joined by a one-factor Gaussian
    copula with hourly loading LAMBDA_H[h] (pairwise correlation = loading squared). The annual copula uses
    the loading averaged over the 24 hours, LAMBDA_ANN.
  * Initiating events F0: with probability P_NONE no outage, P_ONE one branch, else two distinct branches,
    uniformly over the 186 branches.
  * Cascade loop: DC power flow on the current topology; every in-service branch with |flow| > rating trips
    (all simultaneously); islands recomputed; in each island the committed units rebalance in proportion to
    their headroom; if the island load exceeds the committed capacity the deficit is shed in proportion to
    bus load (ENS += shed MW x 1 h); if the island net load is negative, generation goes to Pmin = 0 and the
    surplus solar is curtailed; islands without a committed unit lose all load. Repeat until no trip, at most
    MAX_GEN generations. All units have Pmin = 0 in case118.
  * Everything is a deterministic function of the standard Gaussian vector u (dimension UDIM), which makes the
    same map usable by direct Monte Carlo and by subset simulation.
"""
import re
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import ndtr

# ------------------------------------------------------------------ profiles and parameters
# Diurnal load multiplier (fraction of the nominal case load; peak 1.0 at 19 h, morning rise from 5 to 9 h).
LOAD_PROFILE = np.array([0.68, 0.64, 0.61, 0.60, 0.60, 0.63, 0.70, 0.79, 0.85, 0.88, 0.89, 0.90,
                         0.90, 0.90, 0.90, 0.91, 0.93, 0.96, 0.99, 1.00, 0.97, 0.92, 0.84, 0.75])
# Solar bell shape: cos^2(pi (h - 12) / 13) clipped at zero (nonzero from 6 h to 18 h, 1.0 at noon).
SOLAR_SHAPE = np.clip(np.cos(np.pi * (np.arange(24) - 12) / 13.0), 0.0, None) ** 2
# One-factor Gaussian copula loading by hour (weak common factor at midday, strong in the evening).
LAMBDA_H = np.array([0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30,
                     0.30, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.80, 0.75, 0.70, 0.65])
LAMBDA_ANN = float(LAMBDA_H.mean())
SIG_LOAD, SIG_SOLAR = 0.03, 0.15      # relative sd of zonal load error (lognormal) and solar error (normal)
SOLAR_BUS_STEP = 4                    # every 4th load bus in bus order has solar (25 of 99 load buses)
SOLAR_NOON_SHARE = 0.25               # noon solar forecast = 25% of noon load
RESERVE = 0.10                        # each committed unit keeps 10% of Pmax as upward reserve in the dispatch
RATING_MULT, RATING_FLOOR = 2.5, 50.0 # rating rule (multiplier raised from 1.3 to 2.5)
P_NONE, P_ONE = 0.5, 0.25             # initiating-event mixture (remaining 0.25: two branches)
MAX_GEN = 20                          # cap on overload-trip generations
NZONE = 6                             # zones: buses 1-20, 21-40, 41-60, 61-80, 81-100, 101-118


def parse_matpower(path):
    """Parse the matrices of a MATPOWER case file as text. The file is never executed."""
    txt = open(path, encoding="utf-8", errors="replace").read()

    def block(name):
        m = re.search(r"mpc\.%s\s*=\s*\[(.*?)\];" % name, txt, re.S)
        rows = []
        for line in m.group(1).splitlines():
            line = line.split("%")[0].strip().rstrip(";").strip()
            if line:
                rows.append([float(v) for v in line.split()])
        return np.array(rows)

    base = float(re.search(r"mpc\.baseMVA\s*=\s*([\d.]+)", txt).group(1))
    return dict(baseMVA=base, bus=block("bus"), gen=block("gen"), branch=block("branch"), gencost=block("gencost"))


class Grid118:
    def __init__(self, path, rating_mult=RATING_MULT, rating_floor=RATING_FLOOR, verbose=True):
        mpc = parse_matpower(path)
        bus, gen, br, gc = mpc["bus"], mpc["gen"], mpc["branch"], mpc["gencost"]
        self.nb, self.nl, self.ng = len(bus), len(br), len(gen)
        self.bus_id = bus[:, 0].astype(int)
        idx = {b: i for i, b in enumerate(self.bus_id)}
        self.Pd = bus[:, 2].copy()                               # nominal load (MW)
        self.ref = int(np.flatnonzero(bus[:, 1] == 3)[0])        # bus 69
        self.f = np.array([idx[int(b)] for b in br[:, 0]])
        self.t = np.array([idx[int(b)] for b in br[:, 1]])
        tap = np.where(br[:, 8] == 0, 1.0, br[:, 8])
        self.b = 1.0 / (br[:, 3] * tap)                          # pu series susceptance (DC)
        self.gbus = np.array([idx[int(b)] for b in gen[:, 0]])
        self.Pmax, self.Pmin = gen[:, 8].copy(), gen[:, 9].copy()
        # linear cost: average cost per MW over [0, Pmax] of the case's quadratic cost, c1 + c2 Pmax,
        # ties broken by generator order (+0.001 $/MWh per index)
        self.cost = gc[:, 5] + gc[:, 4] * self.Pmax + 1e-3 * np.arange(self.ng)
        # zones by bus number
        self.zone = np.minimum((self.bus_id - 1) // 20, NZONE - 1)
        # solar buses: every SOLAR_BUS_STEP-th load bus in bus order
        load_buses = np.flatnonzero(self.Pd > 0)
        self.solar_bus = load_buses[::SOLAR_BUS_STEP]
        cap = np.zeros(self.nb)
        cap[self.solar_bus] = self.Pd[self.solar_bus]
        cap *= SOLAR_NOON_SHARE * LOAD_PROFILE[12] * self.Pd.sum() / (cap.sum() * SOLAR_SHAPE[12])
        self.solar_cap = cap
        self.solar_zones = np.unique(self.zone[self.solar_bus])  # zones with solar
        self.nzs = len(self.solar_zones)
        szi = np.full(self.nb, -1)
        for k, z in enumerate(self.solar_zones):
            szi[self.zone == z] = k
        self.solar_zone_index = szi
        self.d = NZONE + self.nzs                                 # error dimension
        self.udim = 3 + 1 + self.d                                # u0,u1,u2 (initiating), W, eps_1..eps_d
        # incidence, susceptance matrix, generator map
        A = np.zeros((self.nl, self.nb))
        A[np.arange(self.nl), self.f] = 1.0
        A[np.arange(self.nl), self.t] = -1.0
        self.A = A
        self.Bfull = A.T @ (self.b[:, None] * A)
        Cg = np.zeros((self.ng, self.nb))
        Cg[np.arange(self.ng), self.gbus] = 1.0
        self.Cg = Cg
        # hourly forecasts
        self.Pload = LOAD_PROFILE[:, None] * self.Pd[None, :]        # 24 x nb
        self.Psol = SOLAR_SHAPE[:, None] * self.solar_cap[None, :]   # 24 x nb
        # pass 1: unconstrained dispatch -> ratings; pass 2: constrained dispatch
        self.rating = np.full(self.nl, np.inf)
        Pg1, F1 = zip(*[self.dcopf(h) for h in range(24)])
        F1 = np.array(F1)
        self.rating = np.maximum(rating_mult * np.abs(F1).max(0), rating_floor)
        Pg2, F2 = zip(*[self.dcopf(h) for h in range(24)])
        self.Pg0, self.F0 = np.array(Pg2), np.array(F2)
        self.F_unconstrained = F1
        self.dispatch_changed = float(np.abs(self.Pg0 - np.array(Pg1)).max())
        self.topo_cache = {}
        if verbose:
            print(f"[grid] {self.nb} buses, {self.nl} branches, {self.ng} units; nominal load {self.Pd.sum():.0f} MW; "
                  f"solar buses {len(self.solar_bus)}, installed {self.solar_cap.sum():.0f} MW; error dim {self.d}, u dim {self.udim}")
            print(f"[grid] ratings: mult {rating_mult}, floor {rating_floor} MW; min/median/max {self.rating.min():.0f}/"
                  f"{np.median(self.rating):.0f}/{self.rating.max():.0f} MW; at the floor: {(self.rating == rating_floor).sum()}")
            print(f"[grid] max |dispatch change| between unconstrained and rating-constrained OPF: {self.dispatch_changed:.3f} MW")
            print(f"[grid] base-case max loading (|F|/rating): {(np.abs(self.F0) / self.rating).max():.3f}")

    # ---------------------------------------------------------------- dispatch
    def dcopf(self, h):
        """DC OPF with linear costs for hour h. Variables [Pg (ng), theta (nb-1, ref excluded)]."""
        net = self.Pload[h] - self.Psol[h]
        keep = np.array([i for i in range(self.nb) if i != self.ref])
        nv = self.ng + self.nb - 1
        c = np.concatenate([self.cost, np.zeros(self.nb - 1)])
        A_eq = np.zeros((self.nb, nv))
        A_eq[:, :self.ng] = self.Cg.T
        A_eq[:, self.ng:] = -self.Bfull[:, keep]
        bounds = [(0.0, (1 - RESERVE) * p) for p in self.Pmax] + [(None, None)] * (self.nb - 1)
        if np.isfinite(self.rating).any():
            Fmat = np.zeros((self.nl, nv))
            Fmat[:, self.ng:] = self.b[:, None] * self.A[:, keep]
            A_ub = np.vstack([Fmat, -Fmat])
            b_ub = np.concatenate([self.rating, self.rating])
        else:
            A_ub, b_ub = None, None
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=net, bounds=bounds, method="highs")
        if res.status != 0:
            raise RuntimeError(f"DC OPF failed at hour {h}: {res.message}")
        Pg = res.x[:self.ng]
        theta = np.zeros(self.nb)
        theta[keep] = res.x[self.ng:]
        F = self.b * (theta[self.f] - theta[self.t])
        return Pg, F

    # ---------------------------------------------------------------- input model
    def errors(self, U, lam, sig_load=SIG_LOAD, sig_solar=SIG_SOLAR):
        """Zonal multipliers from the Gaussian vector U (n x udim): load (lognormal) and solar (normal)."""
        Z = lam * U[:, 3:4] + np.sqrt(1.0 - lam * lam) * U[:, 4:4 + self.d]
        mL = np.exp(sig_load * Z[:, :NZONE] - 0.5 * sig_load ** 2)
        mS = np.clip(1.0 + sig_solar * Z[:, NZONE:], 0.0, None)
        return mL, mS

    def initiating(self, U):
        """Initiating outage set from (u0, u1, u2): n x nl boolean, plus the number of initiating outages."""
        n = U.shape[0]
        p = ndtr(U[:, 0])
        one = (p >= P_NONE) & (p < P_NONE + P_ONE)
        two = p >= P_NONE + P_ONE
        l1 = np.minimum((ndtr(U[:, 1]) * self.nl).astype(int), self.nl - 1)
        l2 = np.minimum((ndtr(U[:, 2]) * (self.nl - 1)).astype(int), self.nl - 2)
        l2 = l2 + (l2 >= l1)
        out = np.zeros((n, self.nl), dtype=bool)
        sel = one | two
        out[sel, l1[sel]] = True
        out[two, l2[two]] = True
        return out, one.astype(int) + 2 * two.astype(int)

    # ---------------------------------------------------------------- topology helpers
    def topology(self, out_row):
        """Island labels, reference buses, reduced susceptance matrix (dense) for one topology."""
        key = np.packbits(out_row).tobytes()
        hit = self.topo_cache.get(key)
        if hit is not None:
            return hit
        ins = ~out_row
        g = csr_matrix((np.ones(ins.sum()), (self.f[ins], self.t[ins])), shape=(self.nb, self.nb))
        n_isl, labels = connected_components(g, directed=False)
        refs = np.unique(labels, return_index=True)[1]
        keep = np.setdiff1d(np.arange(self.nb), refs)
        B = self.Bfull.copy()
        for l in np.flatnonzero(out_row):
            f, t, b = self.f[l], self.t[l], self.b[l]
            B[f, f] -= b; B[t, t] -= b; B[f, t] += b; B[t, f] += b
        Binv = np.linalg.inv(B[np.ix_(keep, keep)])
        entry = (ins, labels, n_isl, keep, Binv)
        if len(self.topo_cache) < 3000:
            self.topo_cache[key] = entry
        return entry

    def balance(self, labels, n_isl, Pg, Pl, Ps, comm):
        """Rebalance each island (in place). Returns shed load (MW) for each sample."""
        nb, ng = self.nb, self.ng
        M = np.zeros((nb, n_isl)); M[np.arange(nb), labels] = 1.0
        gl = labels[self.gbus]
        Mg = np.zeros((ng, n_isl)); Mg[np.arange(ng), gl] = 1.0
        Mgc = Mg * comm[:, None]
        cap = self.Pmax @ Mgc
        ncomm = comm.astype(float) @ Mg
        dead = ncomm == 0
        if dead.any():
            db = dead[labels]
            shed = Pl[:, db].sum(1)
            Pl[:, db] = 0.0
            Ps[:, db] = 0.0
            Pg[:, dead[gl]] = 0.0
        else:
            shed = np.zeros(Pg.shape[0])
        Lg, Sg = Pl @ M, Ps @ M
        G = Pg @ Mgc
        dP = (Lg - Sg) - G
        # upward: headroom-proportional, then shed
        need = np.clip(dP, 0.0, None)
        up = cap[None, :] - G
        feas = np.minimum(need, up)
        frac = np.divide(feas, up, out=np.zeros_like(feas), where=up > 1e-12)
        Pg += frac[:, gl] * (self.Pmax[None, :] - Pg) * comm[None, :]
        s = need - feas
        sf = np.divide(s, Lg, out=np.zeros_like(s), where=Lg > 1e-12)
        Pl *= (1.0 - sf[:, labels])
        shed = shed + s.sum(1)
        # downward: output-proportional, then curtail solar
        needd = np.clip(-dP, 0.0, None)
        feasd = np.minimum(needd, G)
        fracd = np.divide(feasd, G, out=np.zeros_like(feasd), where=G > 1e-12)
        Pg *= (1.0 - fracd[:, gl])
        c = needd - feasd
        cf = np.divide(c, Sg, out=np.zeros_like(c), where=Sg > 1e-12)
        Ps *= (1.0 - cf[:, labels])
        return shed

    def flows(self, ins, keep, Binv, Pinj):
        """DC flows (n x nl) for a group of samples sharing one topology."""
        th = Pinj[:, keep] @ Binv.T
        theta = np.zeros((Pinj.shape[0], self.nb))
        theta[:, keep] = th
        return self.b[None, :] * (theta[:, self.f] - theta[:, self.t]) * ins[None, :]

    # ---------------------------------------------------------------- cascade simulation
    def simulate(self, h, lam, U, max_gen=MAX_GEN, sig_load=SIG_LOAD, sig_solar=SIG_SOLAR):
        """Run the QSS cascade for each row of U at hour h with copula loading lam."""
        n = U.shape[0]
        Pg = np.tile(self.Pg0[h], (n, 1))
        comm = self.Pg0[h] > 1e-6
        mL, mS = self.errors(U, lam, sig_load, sig_solar)
        Pl = self.Pload[h][None, :] * mL[:, self.zone]
        Ps = self.Psol[h][None, :] * mS[:, np.maximum(self.solar_zone_index, 0)]
        out, ninit = self.initiating(U)
        ens = np.zeros(n)
        ngen = np.zeros(n, dtype=int)
        active = np.ones(n, dtype=bool)
        for gen in range(max_gen + 1):
            idx = np.flatnonzero(active)
            if idx.size == 0:
                break
            packed = np.packbits(out[idx], axis=1)
            uniq, inv = np.unique(packed, axis=0, return_inverse=True)
            order = np.argsort(inv, kind="stable")
            bnd = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
            for k in range(len(uniq)):
                sel = idx[order[bnd[k]:bnd[k + 1]]]
                ins, labels, n_isl, keep, Binv = self.topology(out[sel[0]])
                Pg_s, Pl_s, Ps_s = Pg[sel], Pl[sel], Ps[sel]
                shed = self.balance(labels, n_isl, Pg_s, Pl_s, Ps_s, comm)
                Pg[sel], Pl[sel], Ps[sel] = Pg_s, Pl_s, Ps_s
                ens[sel] += shed
                if gen == max_gen:
                    continue
                F = self.flows(ins, keep, Binv, Pg_s @ self.Cg - Pl_s + Ps_s)
                trips = np.abs(F) > self.rating[None, :]
                any_trip = trips.any(1)
                out[sel] |= trips
                ngen[sel] += any_trip
                active[sel[~any_trip]] = False
        capped = active.copy()   # tripped in every one of max_gen generations; further trips not checked
        return dict(ens=ens, ngen=ngen, nlost=out.sum(1), ninit=ninit, capped=capped)

    def sample_u(self, rng, n):
        return rng.standard_normal((n, self.udim))
