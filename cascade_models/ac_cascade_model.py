"""ac_cascade_model.py: a transparent AC quasi-steady-state (QSS) cascade model for MATPOWER case files.

Purpose. dc_cascade_model.py is a DC model with ratings of 2.5 times the largest base-case flow. This module adds what a DC
model cannot show (losses, voltages, reactive limits, undervoltage load shedding, and voltage collapse) and uses the
branch ratings of a published benchmark library. One code serves every case file, here the IEEE 118-bus system and the
2,000-bus synthetic Texas system (ACTIVSg2000). It is a prototype for measuring run time and for comparing hour-of-day
risk curves, and it has not been validated against real cascades.

Command. This file is a module without a command-line interface. Its driver, checks, and archived run are in
ac_model_tests.py: python3 -I ac_model_studies/model_tests/ac_model_tests.py all

Preset on December 12, 2026, before any archived run of this script. Values and rules that were chosen after a quick test
are marked (Q), and those that were added after a review of the code on the same day are marked (R), each with
the reason. The quick tests and the review also printed risk estimates (other seeds, at most 4,000 runs at each hour). No
(Q) value was chosen on their basis. The local collapse rule (R) was added with the knowledge that it gives a lower risk than
the uniform rule. Its purpose is to show how far the risk rests on an assumption, so the driver reports both rules.

Data. Case files are parsed as text by dc_cascade_model.parse_matpower and are never executed.
  case118.m                  MATPOWER data folder; IEEE 118-bus system (its branch ratings are zero, that is, absent)
                             sha256 bc2e6f22b4b9e776572885ee4b50e4f4ab2ee0c5577e9126e86d906f14c4b5f7
  pglib_opf_case118_ieee.m   PGLib-OPF v23.07; same buses and branches in the same order, with a rating rateA for each of
                             the 186 branches. The notes in the file say that the library assigned these ratings by a
                             statistical model, so they are benchmark values and not the ratings of real lines.
                             sha256 b1af0833849040c04babc3700631cff0d9afa66b79c5d3e13ae79bdf516cec78
  case_ACTIVSg2000.m         MATPOWER data folder; synthetic 2,000-bus Texas system with ratings
                             sha256 8d00618de8fd10bf35a599f59d2deebfecd0d86e28fcff73219ad7c4ebab860b

Model rules
  1. Network. Full AC branch model (series resistance and reactance, line charging, off-nominal taps, phase shifters)
     and bus shunts. Every in-service unit regulates the voltage of its bus at the set point of the case file, whether or
     not it is committed for active power, so a unit without scheduled output acts as a synchronous condenser. The
     reactive limits of the units at one bus are added. A bus whose units reach a limit is held at that limit (it
     becomes a PQ bus); it returns to voltage control when its voltage is above the set point at the upper limit, or below
     it at the lower limit, at most MAX_RETURN = 5 times in one power flow (Q: caps of 3 and 10 gave the same ENS in the
     test runs). Each island has one angle reference, the bus with the largest committed capacity, and no slack unit: the
     active-power slack is distributed (rule 3).
  2. Power flow. Newton-Raphson in polar form, unknowns the angles and the relative voltage changes, with a sparse
     Jacobian (scipy.sparse, splu). A solution has no mismatch above TOL = 1e-6 p.u. and no violated reactive limit. At most
     MAX_ITER = 20 iterations are allowed after the last change of bus types. The limits are tested at iterates whose largest
     mismatch is below Q_CHECK = 1e-4 p.u., with tolerance LIMIT_TOL = 1e-5 p.u. (Q: with 1e-2, 48 of 1,936 test
     solutions ended with a unit on the wrong side of its limit; with 1e-4, one did). The start is the previous solution of
     the same run (at the beginning, the base case of the hour); an island in which this fails restarts from a flat
     start (set-point voltages, 1 p.u. elsewhere, zero angles). If a solution reached from the previous one has a bus
     below V_UVLS, the flat start is tried too and the solution with the higher minimum voltage is kept, so that a
     low-voltage root of the equations does not trigger shedding (Q: 4 of 2,481 test solutions were such roots).
  3. Balance. After each change of topology, the committed units of each island move in proportion to their headroom (up)
     or their output (down), as in dc_cascade_model.balance, until generation covers load and losses. If the committed capacity
     cannot cover load and losses, the load of the island is shed uniformly, in proportion to bus load (underfrequency
     load shedding). If the units of an island reach zero output and a surplus remains, its solar output is curtailed
     in proportion. The slack of an island is one extra unknown of the Newton iteration, so these balances are exact and
     include losses. Minimum outputs are not enforced (they are zero in case118.m). An island without a committed unit
     loses all its load. Shed load keeps its power factor.
  4. Undervoltage load shedding. Load buses below V_UVLS = 0.90 p.u. in a converged solution shed UVLS_SHARE = 25% of their
     remaining load, and the power flow is solved again, at most UVLS_ROUNDS = 4 times; load buses that are still below
     0.90 p.u. then lose their remaining load.
  5. Voltage collapse. If the power flow of an island converges neither from the previous solution nor from a flat start, one
     of two collapse rules acts. Both are assumptions, and neither follows from the power-flow equations.
     Uniform rule (local=False, preset first): the load of the island is shed uniformly in steps of COLLAPSE_STEP = 5% of the
     remaining load, each step with a new power flow from a flat start (Q: in all of 36 test cases a start from the previous
     voltages converged at the same load levels, so it would only add time), until one converges. If none has converged when
     the next step would bring the load shed above COLLAPSE_MAX = 60%, the island loses all its load and stays without
     supply.
     Local rule (local=True; R: added since the uniform rule sheds the load of the whole island when a small area
     collapses): the weak corridor opens, and no load is shed over the island. All loads of the island are lowered together
     to 95%, 90%, ..., 5% of their value (steps of LOCAL_STEP = 5%), each time with a power flow from a flat start, until one
     converges. The branch of the island with the largest angle difference in this solution opens, the loads return to
     their value, and rules 3 to 5 are applied to the new topology in the same generation of trips. This branch stands for
     the corridor that has to deliver more power than it can and that distance or out-of-step protection would open. An
     island without a solution at any level, or without a branch, loses all its load. The local rule needs a solution at
     some load level. On the 118-bus system, every one of 295 test cases had one, and every lower level then had one too. On
     the 2,000-bus system, with 18,309 Mvar of shunts that stay connected at every load level, no power flow converged at 70%
     of the load or less in 14 test cases, and the rule often found no solution at any level. The driver therefore uses the
     local rule on the 118-bus system only.
     Check (R): in 653 test cases on the 118-bus system, continuation from low load found no solution at full load, so the
     rules acted where no solution is known and not through a failure of the starting points.
  6. Branch trips. After rules 3 to 5, every in-service branch whose apparent power at either end exceeds factor times its
     rating (rateA) trips, all at once, and the loop repeats, for at most MAX_GEN = 20 generations of trips; after the last
     one, rules 3 to 5 are applied once more and no further trip is checked, as in dc_cascade_model. The preset factor is
     TRIP_FACTOR = 1.5, the loadability criterion of NERC Reliability Standard PRC-023 (Requirement R1, criterion 1: relays
     must not operate at or below 150% of the highest seasonal rating). The standard gives the lowest permitted setting; that
     every branch trips as soon as it exceeds this setting is an assumption of the model. A branch with rateA = 0 has no
     limit.
  7. Energy not served (ENS) in MWh is the load shed in MW by all rules, held for one hour, as in dc_cascade_model.
  8. Counts of every run: power flows (pf; a flat restart belongs to the same power flow), Newton iterations (iter), flat
     starts (flat), low-voltage roots replaced (root), power flows that did not converge (nonconv), changes of bus types
     (switch), rounds of undervoltage shedding (uvls), islands in which the collapse rule acted (collapse) and that lost all
     load by it (blackout), branches opened by the local rule (open), generations of trips (ngen), and load shed by each rule
     (shed, in the order of RULES). Two runs that differ only in the collapse rule are identical until this rule acts, so the
     rule acts in both or in neither.

Limits of the model. It has no restoration, no protection other than rules 3 to 6, no overvoltage rule, and no transient or
small-signal stability. Shunts stay connected. Uniform shedding over an island (rules 3 and 5) overstates the load lost when a
collapse is local, in the 2,000-bus system and also in the 118-bus system (R). Example, with the schedule of the driver at
19 h and forecast load: after the loss of branch 8-5, branch 15-17 trips, and the power flow has no solution. The uniform
rule sheds 212 MW and rule 4 another 36 MW, two further branches trip, and all remaining load is lost, so that ENS is 4,242
MWh. The local rule opens three further branches, which separates 13 buses without a committed unit, and ENS is 430 MWh. In
the DC model, ENS is 543 MWh. The ENS of a run in which rule 5 acted therefore follows from an assumption and not from the AC
equations. Results for the 118-bus system are stated only as far as they hold under both rules, and ENS of the 2,000-bus
system is not read as a risk.

Numerical details. The admittance matrix and the Jacobian keep the sparsity pattern of the intact network, so an outage changes
values only, and one fill-reducing column order (COLAMD) is computed once. Islands are solved together as blocks of one
matrix and converge or fail separately. The slack of island k is eliminated with a second right-hand side of the same
factorization. EPS_DIAG = 1e-9 is added to the diagonal of the Jacobian so that a factorization does not meet an exact zero
pivot; it does not change a solution, only the path to it. Admittances and islands are cached by topology.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")            # one thread per process
import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, identity
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

# ------------------------------------------------------------------ preset rules (stated in the docstring)
TOL = 1e-6                                           # largest mismatch of a solution (p.u.)
MAX_ITER = 20                                        # Newton iterations after the last change of bus types
Q_CHECK, LIMIT_TOL, MAX_RETURN = 1e-4, 1e-5, 5       # tests of the reactive limits
V_UVLS, UVLS_SHARE, UVLS_ROUNDS = 0.90, 0.25, 4      # undervoltage load shedding
COLLAPSE_STEP, COLLAPSE_MAX = 0.05, 0.60             # voltage collapse, uniform rule
LOCAL_STEP = 0.05                                    # voltage collapse, local rule
TRIP_FACTOR, MAX_GEN = 1.5, 20                       # branch trips
EPS_DIAG = 1e-9
TINY = 1e-9                                          # totals of an island below this value (p.u.) count as zero
CACHE_SIZE = 3000                                    # topologies kept in memory
RULES = ("no_unit", "underfrequency", "undervoltage", "collapse")            # order of the load shed by rule
COUNTS = ("pf", "iter", "flat", "root", "nonconv", "switch", "uvls", "collapse", "blackout", "open")


class State:
    """State of one run: voltages V (p.u.) and th (rad), reactive-limit status q of each bus (0 off its limits, 1 at the
    upper, -1 at the lower), slack p of each island, unit outputs Pg with commitment comm, and the remaining loads Pl, Ql and
    solar output Ps of each bus (p.u.)."""
    __slots__ = ("V", "th", "q", "p", "Pg", "comm", "Pl", "Ql", "Ps")

    def __init__(self, **kw):
        for a in self.__slots__:
            v = kw.get(a)
            setattr(self, a, None if v is None else v.copy())

    def copy(self):
        return State(**{a: getattr(self, a) for a in self.__slots__})


class ACGrid:
    def __init__(self, mpc):
        bus, gen, br = mpc["bus"], mpc["gen"], mpc["branch"]
        base = self.base = float(mpc["baseMVA"])
        nb, nl, self.ng = len(bus), len(br), len(gen)
        self.nb, self.nl = nb, nl
        self.bus_id = bus[:, 0].astype(int)
        idx = {b: i for i, b in enumerate(self.bus_id)}
        self.f = np.array([idx[int(b)] for b in br[:, 0]])
        self.t = np.array([idx[int(b)] for b in br[:, 1]])
        self.gbus = np.array([idx[int(b)] for b in gen[:, 0]])
        self.ref = int(np.flatnonzero(bus[:, 1] == 3)[0])                    # reference bus of the case file
        self.Pd, self.Qd = bus[:, 2] / base, bus[:, 3] / base
        self.ysh = (bus[:, 4] + 1j * bus[:, 5]) / base
        self.Vm, self.Va = bus[:, 7].copy(), np.deg2rad(bus[:, 8])           # voltages stored in the case file
        self.status = br[:, 10] > 0
        self.rate = np.where(br[:, 5] > 0, br[:, 5], np.inf) / base
        # branches: series admittance, charging, and the off-nominal tap with phase shift at the from end
        ys = 1.0 / (br[:, 2] + 1j * br[:, 3])
        self.shift = np.deg2rad(br[:, 9])
        tap = np.where(br[:, 8] == 0, 1.0, br[:, 8]) * np.exp(1j * self.shift)
        self.ytt = ys + 0.5j * br[:, 4]
        self.yff = self.ytt / np.abs(tap) ** 2
        self.yft, self.ytf = -ys / np.conj(tap), -ys / tap
        # units: the in-service units of a bus regulate its voltage within the sum of their reactive limits
        on = self.unit_on = gen[:, 7] > 0
        self.Pg_case, self.Qg_case = np.where(on, gen[:, 1], 0.0) / base, np.where(on, gen[:, 2], 0.0) / base
        self.Pmax = gen[:, 8] / base
        self.Qmax = np.bincount(self.gbus[on], gen[on, 3] / base, nb)
        self.Qmin = np.bincount(self.gbus[on], gen[on, 4] / base, nb)
        self.isreg = np.bincount(self.gbus[on], minlength=nb) > 0
        self.Vset = np.ones(nb)
        self.Vset[self.gbus[on]] = gen[on, 5]
        self._patterns()
        self.cache = {}
        # set to [] to collect the islands in which the collapse rule acts: topology, state, island, lowest load level without a
        # solution, branch opened (None: uniform rule or no branch), and whether the island lost all its load
        self.failures = None

    def _patterns(self):
        """Fixed sparsity patterns: admittance matrix by rows, Jacobian by columns in a fill-reducing order."""
        nb, nl = self.nb, self.nl
        r = np.concatenate([np.arange(nb), self.f, self.t])
        c = np.concatenate([np.arange(nb), self.t, self.f])
        key, inv = np.unique(r * nb + c, return_inverse=True)
        nz = self.nz = key.size
        self.Yr, self.Yc, self.diag = key // nb, key % nb, inv[:nb]
        self.rowptr = np.searchsorted(self.Yr, np.arange(nb))
        self.ypos = np.stack([inv[self.f], inv[nb:nb + nl], inv[nb + nl:], inv[self.t]], 1)      # 4 entries of a branch
        self.yval = np.stack([self.yff, self.yft, self.ytf, self.ytt], 1)
        y = np.zeros(nz, complex)
        y[self.diag] = self.ysh
        np.add.at(y, self.ypos[self.status].ravel(), self.yval[self.status].ravel())
        self.yfull = y
        # Jacobian blocks dP/dth, dQ/dth, dP/dlnV, dQ/dlnV, each on the pattern of the admittance matrix
        Jr = np.concatenate([self.Yr, self.Yr + nb, self.Yr, self.Yr + nb])
        Jc = np.concatenate([self.Yc, self.Yc, self.Yc + nb, self.Yc + nb])
        pat = csc_matrix((np.ones(4 * nz), (Jr, Jc)), shape=(2 * nb, 2 * nb)) + 1e3 * identity(2 * nb, format="csc")
        self.perm = np.argsort(splu(csc_matrix(pat), permc_spec="COLAMD").perm_c)
        self.iperm = np.argsort(self.perm)
        pr, pc = self.iperm[Jr], self.iperm[Jc]
        self.order = np.lexsort((pr, pc))
        self.J = csc_matrix((np.ones(4 * nz), pr[self.order].astype(np.int32),
                             np.searchsorted(pc[self.order], np.arange(2 * nb + 1)).astype(np.int32)),
                            shape=(2 * nb, 2 * nb))

    # ---------------------------------------------------------------- topology
    def topology(self, ins):
        """Admittances, island labels, number of islands, and a copy of the in-service branches ins (cached)."""
        key = np.packbits(ins).tobytes()
        top = self.cache.get(key)
        if top is None:
            y = self.yfull.copy()
            off = np.flatnonzero(self.status & ~ins)
            np.subtract.at(y, self.ypos[off].ravel(), self.yval[off].ravel())
            g = csr_matrix((np.ones(int(ins.sum())), (self.f[ins], self.t[ins])), shape=(self.nb, self.nb))
            K, lab = connected_components(g, directed=False)
            top = (y, lab.astype(np.int64), K, ins.copy())
            if len(self.cache) >= CACHE_SIZE:
                self.cache.pop(next(iter(self.cache)))                        # drop the oldest entry
            self.cache[key] = top
        return top

    # ---------------------------------------------------------------- power flow
    def sums(self, lab, K, st):
        """Output and headroom of the committed units by bus, and output, headroom, load, and solar output by island."""
        Pg_b = np.bincount(self.gbus, st.Pg * st.comm, self.nb)
        Hd_b = np.bincount(self.gbus, (self.Pmax - st.Pg) * st.comm, self.nb)
        if K == 1:
            return Pg_b, Hd_b, *(np.array([a.sum()]) for a in (Pg_b, Hd_b, st.Pl, st.Ps))
        return Pg_b, Hd_b, *(np.bincount(lab, a, K) for a in (Pg_b, Hd_b, st.Pl, st.Ps))

    def flat(self, st, b):
        """Flat start at the buses b (boolean), with every unit off its reactive limits."""
        st.V[b] = np.where(self.isreg, self.Vset, 1.0)[b]
        st.th[b] = 0.0
        st.q[b] = 0

    def newton(self, top, st, act, n, limits=True, single_slack=False):
        """Newton-Raphson power flow of the islands flagged in act, from the voltages in st, which are overwritten.

        The slack p[k] of island k is the change of injection that covers load and losses. Upward it is shared in proportion
        to headroom up to the total headroom H, and beyond H it is load shed in proportion to load; downward it is shared in
        proportion to output up to the total output G, and beyond G it is solar output curtailed in proportion. The
        injection is piecewise linear in p[k]; its slope is that of the current piece. With single_slack, the reference bus of
        the case file takes the whole slack without limits. Returns the flags of convergence by island (an island that
        fails is left at a flat start) and stores the slacks in st.p; n counts iterations and changes of bus types."""
        y, lab, K, _ = top
        nb, nz, Yr, Yc, dg = self.nb, self.nz, self.Yr, self.Yc, self.diag
        V, th, q = st.V, st.th, st.q
        Pg_b, Hd_b, G, H, L, S = self.sums(lab, K, st)
        P0 = Pg_b + st.Ps - st.Pl
        if single_slack:
            ref = np.full(K, self.ref)
        else:
            cap = np.bincount(self.gbus, self.Pmax * st.comm, nb)
            o = np.lexsort((cap, lab))
            ref = o[np.searchsorted(lab[o], np.arange(K), side="right") - 1]
        run_k, ks = act.copy(), np.flatnonzero(act)                           # islands still iterating
        ok, p, reg = np.zeros(K, bool), np.zeros(K), [""] * K
        its, nret = np.zeros(K, int), np.zeros(nb, int)
        cP, BP, cQ, BQ = P0.copy(), np.zeros(nb), -st.Ql, np.zeros(nb)        # injections cP + BP p and cQ + BQ p
        data, rhs = np.empty(4 * nz), np.empty((2 * nb, 2))
        first = refresh = True
        while True:
            Vc = V * np.exp(1j * th)
            T = Vc[Yr] * np.conj(y * Vc[Yc])                                  # T_ij = V_i conj(Y_ij V_j)
            Sc = np.add.reduceat(T, self.rowptr)
            P, Q = Sc.real, Sc.imag
            if first:                                                         # total balance at the starting voltages
                p[ks] = np.bincount(lab, P - P0, K)[ks]
                first = False
            for k in ks:
                if single_slack:
                    r = "free"
                elif p[k] >= 0:
                    r = "up" if H[k] > TINY and (p[k] <= H[k] or L[k] <= TINY) else ("shed" if L[k] > TINY else "free")
                else:
                    r = "down" if G[k] > TINY and (p[k] >= -G[k] or S[k] <= TINY) else ("curtail" if S[k] > TINY else "free")
                if r != reg[k]:
                    reg[k] = r
                    m = slice(None) if K == 1 else np.flatnonzero(lab == k)
                    cP[m], cQ[m], BQ[m] = P0[m], -st.Ql[m], 0.0
                    if r == "up":
                        BP[m] = Hd_b[m] / H[k]
                    elif r == "down":
                        BP[m] = Pg_b[m] / G[k]
                    elif r == "shed":
                        BP[m], BQ[m] = st.Pl[m] / L[k], st.Ql[m] / L[k]
                        cP[m] += Hd_b[m] - BP[m] * H[k]
                        cQ[m] -= BQ[m] * H[k]
                    elif r == "curtail":
                        BP[m] = st.Ps[m] / S[k]
                        cP[m] += BP[m] * G[k] - Pg_b[m]
                    else:
                        BP[m] = 0.0
                        BP[ref[k]] = 1.0
            run = run_k[lab]
            mP = np.where(run, cP + BP * p[lab] - P, 0.0)
            dQ = cQ + BQ * p[lab] - Q                                         # minus the reactive output the units must give
            while True:
                pv = self.isreg & (q == 0)
                lim = np.where(q > 0, self.Qmax, np.where(q < 0, self.Qmin, 0.0))
                mQ = np.where(run, np.where(pv, (self.Vset - V) / V, dQ + lim), 0.0)
                e_b = np.maximum(np.abs(mP), np.abs(mQ))
                if K == 1:
                    e = np.array([e_b.max()])
                else:
                    e = np.zeros(K)
                    np.maximum.at(e, lab, e_b)
                near = run_k & (e < Q_CHECK)
                if not limits or not near.any():
                    break
                b = near[lab] & self.isreg
                hi = b & pv & (-dQ > self.Qmax + LIMIT_TOL)
                lo = b & pv & (-dQ < self.Qmin - LIMIT_TOL)
                back = b & (nret < MAX_RETURN) & (((q > 0) & (V > self.Vset + LIMIT_TOL)) |
                                                  ((q < 0) & (V < self.Vset - LIMIT_TOL)))
                sw = hi | lo | back
                if not sw.any():
                    break
                q[hi], q[lo], q[back] = 1, -1, 0
                nret[back] += 1
                its[lab[sw]] = 0
                n["switch"] += int(sw.sum())
                refresh = True
            done = run_k & (e < TOL)
            bad = run_k & ~done & (~np.isfinite(e) | (its >= MAX_ITER))
            if done.any() or bad.any():
                ok |= done
                run_k &= ~(done | bad)
                if bad.any():
                    self.flat(st, bad[lab])                                   # finite values for the other islands
                if not run_k.any():
                    break
                ks, run, refresh = np.flatnonzero(run_k), run_k[lab], True
                mP, mQ = np.where(run, mP, 0.0), np.where(run, mQ, 0.0)
            if refresh:                                                       # rows and columns that are replaced
                rQ, cT = run & ~pv, run.copy()
                cT[ref[ks]] = False                                           # this column holds the mismatch left over
                mask = np.concatenate([run[Yr] & cT[Yc], rQ[Yr] & cT[Yc], run[Yr] & run[Yc], rQ[Yr] & run[Yc]]).astype(float)
                ones = np.concatenate([dg[~cT], dg[~rQ] + 3 * nz])
                refresh = False
            data[:nz], data[nz:2 * nz], data[2 * nz:3 * nz], data[3 * nz:] = T.imag, -T.real, T.real, T.imag
            data[dg] += EPS_DIAG - Q
            data[nz + dg] += P
            data[2 * nz + dg] += P
            data[3 * nz + dg] += EPS_DIAG + Q
            data *= mask
            data[ones] = 1.0
            np.take(data, self.order, out=self.J.data)
            rhs[:nb, 0], rhs[nb:, 0], rhs[:nb, 1], rhs[nb:, 1] = mP, mQ, BP * run, BQ * rQ
            try:
                lu = splu(self.J, permc_spec="NATURAL", diag_pivot_thresh=0.01, options=dict(SymmetricMode=True, Equil=False))
            except RuntimeError:                                              # exactly singular
                if ks.size == 1:
                    self.flat(st, run)
                else:                                                         # solve the remaining islands one by one
                    ps = p.copy()
                    for k in ks:
                        one = self.newton(top, st, np.arange(K) == k, n, limits, single_slack)
                        ok |= one
                        ps[k] = st.p[k]
                    p = ps
                break
            x = lu.solve(rhs[self.perm])[self.iperm]
            n["iter"] += 1
            its[ks] += 1
            dp, rk = np.zeros(K), ref[ks]
            dp[ks] = -x[rk, 0] / x[rk, 1]                                     # leaves no mismatch at the reference buses
            p += dp
            dpb = dp[lab]
            dth = x[:nb, 0] + x[:nb, 1] * dpb
            dth[rk] = 0.0
            th += dth
            V *= 1.0 + x[nb:, 0] + x[nb:, 1] * dpb
        st.p = p
        return ok

    def widest(self, top, st, k):
        """In-service branch of island k with the largest angle difference, behind its phase shifter."""
        d = np.abs(np.angle(np.exp(1j * (st.th[self.f] - self.shift - st.th[self.t]))))
        return int(np.where(top[3] & (top[1][self.f] == k), d, -1.0).argmax())

    def corridor(self, top, st, k, n):
        """Local collapse rule for island k: the branch that opens (None if there is none) and the lowest load level without a
        solution. The state st stays as it is."""
        m, only = top[1] == k, np.arange(top[2]) == k
        if not (top[3] & m[self.f]).any():
            return None, 1.0
        for x in range(round(1 / LOCAL_STEP) - 1, 0, -1):
            t = st.copy()
            t.Pl[m] *= x * LOCAL_STEP
            t.Ql[m] *= x * LOCAL_STEP
            self.flat(t, m)
            n["pf"] += 1
            n["flat"] += 1
            if self.newton(top, t, only, n)[k]:
                return self.widest(top, t, k), (x + 1) * LOCAL_STEP
            n["nonconv"] += 1
        return None, LOCAL_STEP

    def solve(self, top, st, act, live, n, shed, opened):
        """Rules 2, 3, and 5 for the islands act: power flow, collapse rule, and the resulting outputs and loads. The uniform
        collapse rule acts if opened is None; otherwise opened is a list, to which the local rule adds the branches to open."""
        lab, K = top[1], top[2]
        todo, act, kept, p = act.copy(), act.copy(), np.ones(K), np.zeros(K)
        start = st.copy() if self.failures is not None else None
        n["pf"] += 1
        ok = self.newton(top, st, todo, n)                                    # from the previous solution
        p[ok] = st.p[ok]
        low = ok & (np.bincount(lab, st.V < V_UVLS, K) > 0)
        if low.any():                                                         # look for a solution with higher voltages
            n["flat"] += 1
            alt = st.copy()
            self.flat(alt, low[lab])
            for k in np.flatnonzero(self.newton(top, alt, low, n)):
                m = lab == k
                if alt.V[m].min() > st.V[m].min() + 1e-4:
                    st.V[m], st.th[m], st.q[m], p[k] = alt.V[m], alt.th[m], alt.q[m], alt.p[k]
                    n["root"] += 1
        todo &= ~ok
        while todo.any():
            n["flat"] += 1
            self.flat(st, todo[lab])
            ok = self.newton(top, st, todo, n)
            p[ok] = st.p[ok]
            if start is not None:
                for k in np.flatnonzero(ok & (kept < 1.0)):
                    self.failures.append((top, start, k, kept[k] / (1.0 - COLLAPSE_STEP), None, False))
            todo &= ~ok
            if not todo.any():
                break
            n["nonconv"] += 1                                                 # voltage collapse
            for k in np.flatnonzero(todo):
                m = lab == k
                n["collapse"] += kept[k] == 1.0
                if opened is None:                                            # uniform rule: shed and solve again
                    branch, level = None, kept[k]
                    lost = 1.0 - kept[k] * (1.0 - COLLAPSE_STEP) > COLLAPSE_MAX
                    if not lost:
                        kept[k] *= 1.0 - COLLAPSE_STEP
                        shed[3] += COLLAPSE_STEP * st.Pl[m].sum()
                        st.Pl[m] *= 1.0 - COLLAPSE_STEP
                        st.Ql[m] *= 1.0 - COLLAPSE_STEP
                else:                                                         # local rule: a branch opens, see run
                    branch, level = self.corridor(top, st, k, n)
                    lost = branch is None
                    if not lost:
                        opened.append(branch)
                        n["open"] += 1
                        act[k] = todo[k] = False
                if lost:
                    shed[3] += st.Pl[m].sum()
                    self.black(st, m)
                    live[k] = act[k] = todo[k] = False
                    n["blackout"] += 1
                if start is not None and (lost or branch is not None):
                    self.failures.append((top, start, k, level, branch, lost))
            n["pf"] += bool(todo.any())
        # outputs, underfrequency load shedding, and solar curtailment that the slack of each island stands for
        _, _, G, H, L, S = self.sums(lab, K, st)
        p = np.where(act, p, 0.0)

        def share(a, b):
            return np.divide(np.clip(a, 0.0, b), b, out=np.zeros(K), where=b > TINY)

        up, down, cut, cur = share(p, H), share(-p, G), share(p - H, L), share(-p - G, S)
        gl = lab[self.gbus]
        st.Pg += st.comm * (up[gl] * (self.Pmax - st.Pg) - down[gl] * st.Pg)
        if cut.any():
            shed[1] += (cut * L).sum()
            st.Pl *= 1.0 - cut[lab]
            st.Ql *= 1.0 - cut[lab]
        if cur.any():
            st.Ps *= 1.0 - cur[lab]

    def black(self, st, m):
        """De-energize the buses m: no load, no generation, no committed unit."""
        st.Pl[m] = st.Ql[m] = st.Ps[m] = 0.0
        u = m[self.gbus]
        st.Pg[u], st.comm[u] = 0.0, False
        self.flat(st, m)

    # ---------------------------------------------------------------- one generation and the cascade
    def settle(self, top, st, n, shed, opened):
        """Rules 3 to 5 for one topology. Returns the flags of the energized islands."""
        lab, K = top[1], top[2]
        live = np.bincount(lab[self.gbus], st.comm, K) > 0
        if not live.all():                                                    # islands without a committed unit
            m = ~live[lab]
            shed[0] += st.Pl[m].sum()
            self.black(st, m)
        self.solve(top, st, live, live, n, shed, opened)
        for r in range(UVLS_ROUNDS + 1):
            low = live[lab] & (st.V < V_UVLS) & (st.Pl > 0)
            if opened or not low.any():                                       # a branch opens first (local collapse rule)
                break
            s = UVLS_SHARE if r < UVLS_ROUNDS else 1.0
            shed[2] += s * st.Pl[low].sum()
            st.Pl[low] *= 1.0 - s
            st.Ql[low] *= 1.0 - s
            n["uvls"] += 1
            self.solve(top, st, np.bincount(lab, low, K) > 0, live, n, shed, opened)
        return live

    def flows(self, st, ins, on):
        """Complex power (p.u.) into every branch at its from and to ends; zero if out of service or not energized (on)."""
        Vc = np.where(on, st.V, 0.0) * np.exp(1j * st.th)
        Vf, Vt = Vc[self.f], Vc[self.t]
        return ins * Vf * np.conj(self.yff * Vf + self.yft * Vt), ins * Vt * np.conj(self.ytf * Vf + self.ytt * Vt)

    def run(self, start, Pl, Ql, Ps, out, factor=TRIP_FACTOR, max_gen=MAX_GEN, local=False, keep_state=False):
        """One cascade from the state start, with loads Pl, Ql and solar output Ps (p.u.) and the branches out on outage. The
        uniform collapse rule is used, or the local one if local is true.

        Returns the counts of rule 8, ens and shed (MWh, by rule), capped (trips in every one of max_gen generations), nlost
        (branches out at the end), and first (largest loading, as a multiple of the rating, at the first check for trips)."""
        st = start.copy()
        st.Pl, st.Ql, st.Ps = Pl.copy(), Ql.copy(), Ps.copy()
        ins = self.status.copy()
        ins[out] = False
        n, shed, ngen, first = dict.fromkeys(COUNTS, 0), np.zeros(len(RULES)), 0, 0.0
        with np.errstate(all="ignore"):                                       # diverging iterations may overflow
            while True:
                top, opened = self.topology(ins), [] if local else None
                live = self.settle(top, st, n, shed, opened)
                if opened:                                                    # local rule: rules 3 to 5 for the new topology
                    ins[opened] = False
                    continue
                if ngen == max_gen:
                    break
                Sf, St = self.flows(st, ins, live[top[1]])
                load = np.maximum(np.abs(Sf), np.abs(St)) / self.rate
                if ngen == 0:
                    first = float(load.max())
                trip = load > factor
                if not trip.any():
                    break
                ins &= ~trip
                ngen += 1
        res = dict(n, ens=shed.sum() * self.base, shed=shed * self.base, ngen=ngen, capped=ngen == max_gen,
                   nlost=int((self.status & ~ins).sum()), first=first)
        if keep_state:
            res.update(state=st, ins=ins, on=live[top[1]])
        return res

    def base_state(self, Pg, comm, Pl, Ql, Ps):
        """Base case of a schedule Pg (p.u.) without outages or trips, solved from a flat start.

        Returns the state from which runs start (solved voltages, scheduled outputs) and the record of the base case."""
        st = State(V=np.ones(self.nb), th=np.zeros(self.nb), q=np.zeros(self.nb, int), Pg=Pg, comm=comm)
        self.flat(st, np.ones(self.nb, bool))
        res = self.run(st, Pl, Ql, Ps, np.zeros(0, int), factor=np.inf, keep_state=True)
        start = res["state"].copy()
        start.Pg, start.comm = Pg.copy(), comm.copy()
        return start, res
