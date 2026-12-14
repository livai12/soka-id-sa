"""
ID-SA: System-Identification + Model-based Simulated Annealing + Evaluator-guided Local Search
==============================================================================================
Stages
  1. Prior      : E[true length | estimate] from a table fitted on the public instances.
  2. Identify   : "ballast" probes (a random task group alone on a slow VM makes that VM the
                  makespan-defining one). Per-task lengths are fitted by damped Gauss-Newton /
                  Bayesian ridge on the *exact* fitness formula (digital-twin replica).
  3. Optimise   : Simulated Annealing on the identified model (2-VM incremental simulator).
  4. Exploit    : evaluator-guided local search: neighbours screened on the model, top few sent to
                  the real evaluator; each answer is also an equation that refines the lengths.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"  # CPU time limit counts every thread; keep BLAS single-threaded

import math
import sys
import time
import bisect

import numpy as np
from soka_sdk import BudgetExhausted, run

LATE_TOL = 0.05

# E[true/est] and sd as function of log(est) (pooled public instances)
PX = [10.228, 10.439, 10.734, 10.933, 11.059, 11.129, 11.198, 11.254, 11.303, 11.356, 11.406, 11.454, 11.502,
      11.553, 11.606, 11.665, 11.757, 11.886, 12.111, 12.308, 12.673, 13.038, 13.271, 13.669, 14.289, 15.44,
      16.453, 17.164]
PRM = [0.906, 0.867, 0.878, 0.886, 0.98, 1.039, 1.058, 1.065, 1.1, 1.118, 1.108, 1.097, 1.075, 0.957, 0.916,
       0.821, 0.766, 0.648, 0.64, 0.754, 1.088, 1.219, 1.233, 1.164, 1.113, 1.289, 1.385, 1.507]
PRS = [0.089, 0.138, 0.162, 0.23, 0.313, 0.305, 0.283, 0.315, 0.33, 0.314, 0.298, 0.267, 0.292, 0.279, 0.259,
       0.244, 0.218, 0.263, 0.298, 0.439, 0.379, 0.335, 0.357, 0.29, 0.242, 0.218, 0.103, 0.065]


def log(*a):
    print(*a, file=sys.stderr)


# ----------------------------------------------------------------------------------------------
class Model:
    """Exact replica of the oracle formula as a function of the (unknown) length vector, with gradient."""

    def __init__(self, P):
        self.P = P
        n, m = P.n, P.m
        self.n, self.m = n, m
        self.ids = np.arange(n)
        self.mips = np.asarray(P.mips, float)
        self.pes = np.asarray(P.pes, np.int64)
        self.rate = np.asarray(P.rate, float)
        self.ram = np.asarray(P.ram, np.int64)
        self.ram_req = np.asarray(P.ram_req, np.int64)
        self.elig = self.ram_req[:, None] <= self.ram[None, :]
        self.elig_lists = [np.flatnonzero(self.elig[i]).tolist() for i in range(n)]
        self.dl = None if P.deadline is None else np.asarray(P.deadline, float)
        w = P.weights
        self.wM, self.wC, self.wI = float(w["makespan"]), float(w["cost"]), float(w["imbalance"])
        self.wS = float(w.get("sla", 0.0)) if self.dl is not None else 0.0
        self.wS_opt = self.wS * SLA_BOOST  # SLA weight used by the optimiser (compliance emphasis)
        self.wR = float(w.get("response", 0.0))
        self.lam = float(w.get("lambda", 3.0))
        self.Mn = float(P.bounds["makespan_norm"])
        self.Cn = float(P.bounds["cost_norm"])
        self.D = P.constraints.get("deadline_s")
        self.Cmax = P.constraints.get("cost_max")
        self.multi = bool(np.any(self.pes > 1))
        self.pes_gt1 = self.pes > 1

    def fg(self, L, a, p, grad=True):
        n, m = self.n, self.m
        order = np.lexsort((self.ids, p, a))
        a_s = a[order]
        et_s = L[order] / self.mips[a_s]
        ch = a_s * 2
        if self.multi:
            idx = np.flatnonzero(self.pes_gt1[a_s])
            if idx.size:
                f0 = [0.0] * m
                f1 = [0.0] * m
                for pos, j, e in zip(idx.tolist(), a_s[idx].tolist(), et_s[idx].tolist()):
                    if f0[j] <= f1[j]:
                        f0[j] += e
                    else:
                        f1[j] += e
                        ch[pos] += 1
        o2 = np.argsort(ch, kind="stable")
        ch2 = ch[o2]
        e2 = et_s[o2]
        tid = order[o2]
        a2 = a_s[o2]
        cs = np.cumsum(e2)
        newseg = np.empty(n, dtype=bool)
        newseg[0] = True
        newseg[1:] = ch2[1:] != ch2[:-1]
        starts = np.flatnonzero(newseg)
        seg = np.cumsum(newseg) - 1
        fin = cs - (cs[starts] - e2[starts])[seg]
        ends = np.r_[starts[1:], n] - 1
        last = fin[ends]
        crit = int(np.argmax(last))
        M = float(last[crit])
        rate_t = self.rate[a2]
        cost = float(np.dot(e2, rate_t))
        busy = np.bincount(a2, weights=e2, minlength=m)
        B = busy / self.pes
        meanB = float(B.mean())
        imax, imin = int(np.argmax(B)), int(np.argmin(B))
        DI = float((B[imax] - B[imin]) / meanB) if meanB > 0 else 0.0
        F = self.wM * M / self.Mn + self.wC * cost / self.Cn + self.wI * DI
        late_f = None
        if self.dl is not None and self.wS > 0:
            lat = fin - self.dl[tid]
            pos = lat > 0.0
            tard = float(lat[pos].sum()) / n
            late = float(np.count_nonzero(lat > LATE_TOL)) / n
            F += self.wS * (tard / self.Mn + late)
            late_f = pos.astype(float)
        pen_M = pen_C = 0.0
        if self.D:
            pen_M = max(0.0, M - self.D) / self.D
        if self.Cmax:
            pen_C = max(0.0, cost - self.Cmax) / self.Cmax
        F += self.lam * (pen_M + pen_C)
        if not grad:
            return F, None
        g = (self.wC / self.Cn + (self.lam / self.Cmax if (self.Cmax and cost > self.Cmax) else 0.0)) * rate_t
        crit_coef = self.wM / self.Mn + (self.lam / self.D if (self.D and M > self.D) else 0.0)
        g = g + np.where(seg == crit, crit_coef, 0.0)
        if meanB > 0 and self.wI > 0:
            cj = np.zeros(m)
            cj[imax] += 1.0
            cj[imin] -= 1.0
            cj = self.wI * (cj / meanB - DI / (m * meanB)) / self.pes
            g = g + cj[a2]
        if late_f is not None:
            csl = np.cumsum(late_f)
            end_cs = csl[ends]
            suf = end_cs[seg] - csl + late_f
            g = g + (self.wS / (n * self.Mn)) * suf
        gL = np.zeros(n)
        gL[tid] = g / self.mips[a2]
        return F, gL


# ----------------------------------------------------------------------------------------------
def rounding_sd(y):
    step = 10.0 ** (np.floor(np.log10(np.maximum(np.abs(y), 1e-12))) - 3.0)
    return step / math.sqrt(12.0) + 1e-7


def prior_lengths(est):
    x = np.log(est)
    r = np.interp(x, PX, PRM)
    s = np.interp(x, PX, PRS)
    return est * r, est * s


class Identifier:
    def __init__(self, md: Model, est):
        self.md = md
        self.mu, self.tau = prior_lengths(np.asarray(est, float))
        self.tau2 = self.tau ** 2
        self.L = self.mu.copy()
        self.obs = []  # (a, p, y)
        self.var = self.tau2.copy()
        self.lo = np.maximum(0.25 * self.mu, 1000.0)
        self.hi = 4.0 * self.mu

    def add(self, a, p, y):
        self.obs.append((np.asarray(a, np.int64), np.asarray(p, float), float(y)))
        return len(self.obs) - 1

    def add_record(self, k_prev, k_cur, i):
        """Chain step: observation k_cur differs from k_prev only by moving task i."""
        if not hasattr(self, "recs"):
            self.recs = []
        self.recs.append((k_prev, k_cur, i))

    def gs_solve_one(self, L, rec, newton_it=4):
        k0, k1, i = rec
        a0, p0, y0 = self.obs[k0]
        a1, p1, y1 = self.obs[k1]
        target = y1 - y0
        tol_r = float(rounding_sd(np.array([y1]))[0])
        x = L[i]
        lo, hi = self.lo[i], self.hi[i]
        md = self.md
        j = int(a1[i])
        d_exp = (md.wM / md.Mn + md.wC * md.rate[j] / md.Cn) / md.mips[j]
        for _ in range(newton_it):
            L[i] = x
            f1, g1 = self.md.fg(L, a1, p1)
            f0, g0 = self.md.fg(L, a0, p0)
            r = (f1 - f0) - target
            if abs(r) < 0.25 * tol_r:
                break
            d = max(g1[i] - g0[i], (0.7 if md.pes[j] == 1 else 0.05) * d_exp)
            if d <= 1e-15:
                break
            step = -r / d
            xn = min(hi, max(lo, x + step))
            if abs(xn - x) < 1e-4 * max(1.0, x):
                x = xn
                break
            x = xn
        L[i] = x
        return x

    def gs(self, sweeps=1, recs=None, deadline=None):
        recs = self.recs if recs is None else recs
        L = self.L.copy()
        for _ in range(sweeps):
            for c_, rec in enumerate(recs):
                if deadline is not None and (c_ & 15) == 0 and time.process_time() > deadline:
                    break
                self.gs_solve_one(L, rec)
        self.L = L
        # tasks identified through a chain step get small posterior variance
        for _, _, i in recs:
            self.var[i] = min(self.var[i], (0.01 * L[i]) ** 2)

    def _pred(self, obs, L):
        return np.array([self.md.fg(L, a, p, False)[0] for a, p, _ in obs])

    def fit(self, iters=3, max_obs=900, damp=1.0, deadline=None):
        obs = self.obs if len(self.obs) <= max_obs else (self.obs[:max_obs // 3] + self.obs[-(max_obs - max_obs // 3):])
        K = len(obs)
        if K == 0:
            return
        n = self.md.n
        L = self.L.copy()
        y = np.array([o[2] for o in obs])
        base_s = rounding_sd(y)  # rounding to 4 significant digits

        def objective(Lc, pred, wts):
            z = np.abs(y - pred) / base_s
            rho = np.where(z < 6.0, z * z, 12.0 * z - 36.0)
            return float(np.sum(rho)) + float(np.sum((Lc - self.mu) ** 2 / self.tau2))

        wts = np.ones(K)
        J = None
        pred = self._pred(obs, L)
        cur = objective(L, pred, wts)
        it_cost = 0.0
        for _ in range(iters):
            t_it = time.process_time()
            if deadline is not None and t_it + it_cost > deadline:
                break
            J = np.zeros((K, n))
            f = np.zeros(K)
            for k, (a, p, _) in enumerate(obs):
                f[k], J[k] = self.md.fg(L, a, p)
            res = y - f
            # Huber-type weights: outlying equations (e.g. late-count jumps) get less weight
            z = np.abs(res) / base_s
            wts = np.where(z > 6.0, 6.0 / np.maximum(z, 1e-12), 1.0)
            sig2 = base_s ** 2 / wts
            r = res + J @ (L - self.mu)
            Jt = J * self.tau2
            S = Jt @ J.T + np.diag(sig2)
            try:
                w = np.linalg.solve(S, r)
            except np.linalg.LinAlgError:
                break
            Ln = np.clip(self.mu + self.tau2 * (J.T @ w), self.lo, self.hi)
            cur = objective(L, f, wts)
            acc = False
            for t in (damp, 0.5, 0.25, 0.1):
                Lt = L + t * (Ln - L)
                pt = self._pred(obs, Lt)
                ot = objective(Lt, pt, wts)
                if ot < cur:
                    L, pred, cur, acc = Lt, pt, ot, True
                    break
            it_cost = time.process_time() - t_it
            if not acc:
                break
        self.L = L

        self.resid = float(np.sqrt(np.mean((y - pred) ** 2)))


# ----------------------------------------------------------------------------------------------
class SAState:
    """Incremental 2-VM simulator on a given length vector Lh (assignment + EDD-like priorities)."""

    def __init__(self, md: Model, Lh, assign, prio):
        self.md = md
        n, m = md.n, md.m
        self.n, self.m = n, m
        self.Lh = np.asarray(Lh, float)
        self.etc = [(self.Lh / md.mips[j]).tolist() for j in range(m)]
        self.pes = md.pes.tolist()
        self.rate = md.rate.tolist()
        self.dl = md.dl.tolist() if md.dl is not None else None
        self.p = [float(x) for x in prio]
        self.a = [int(x) for x in assign]
        self.tasks = [[] for _ in range(m)]
        for i, j in enumerate(self.a):
            self.tasks[j].append(i)
        self.keys = [[] for _ in range(m)]
        for j in range(m):
            self.tasks[j].sort(key=lambda i: (self.p[i], i))
            self.keys[j] = [(self.p[i], i) for i in self.tasks[j]]
        self.st = [self.vm_stats(j, self.tasks[j]) for j in range(m)]
        self._tot()

    def vm_stats(self, j, seq):
        if not seq:
            return (0.0, 0.0, 0.0, 0.0, 0)
        e = self.etc[j]
        pj = self.pes[j]
        dl = self.dl
        tard = 0.0
        late = 0
        busy = 0.0
        if pj == 1:
            t = 0.0
            if dl is None:
                for i in seq:
                    t += e[i]
                return (t, t, t * self.rate[j], 0.0, 0)
            for i in seq:
                t += e[i]
                x = t - dl[i]
                if x > 0.0:
                    tard += x
                    if x > LATE_TOL:
                        late += 1
            return (t, t, t * self.rate[j], tard, late)
        f = [0.0] * pj
        for i in seq:
            d = e[i]
            k = 0 if f[0] <= f[1] else 1
            f[k] += d
            busy += d
            if dl is not None:
                x = f[k] - dl[i]
                if x > 0.0:
                    tard += x
                    if x > LATE_TOL:
                        late += 1
        return (max(f), busy / pj, busy * self.rate[j], tard, late)

    def _tot(self):
        st = self.st
        self.C = [s[0] for s in st]
        self.B = [s[1] for s in st]
        self.cost = sum(s[2] for s in st)
        self.tard = sum(s[3] for s in st)
        self.late = sum(s[4] for s in st)
        self.F = self.compose(max(self.C), self.B, self.cost, self.tard, self.late)

    def compose(self, M, B, cost, tard, late):
        md = self.md
        m, n = self.m, self.n
        mb = sum(B) / m
        di = (max(B) - min(B)) / mb if mb > 0 else 0.0
        F = md.wM * M / md.Mn + md.wC * cost / md.Cn + md.wI * di
        if self.dl is not None and md.wS > 0:
            F += md.wS_opt * (tard / n / md.Mn + late / n)
        if md.D:
            F += md.lam * max(0.0, M - md.D) / md.D
        if md.Cmax:
            F += md.lam * max(0.0, cost - md.Cmax) / md.Cmax
        return F

    def _score(self, u, v, su, sv):
        ou, ov = self.st[u], self.st[v]
        Cu, Cv, Bu, Bv = self.C[u], self.C[v], self.B[u], self.B[v]
        self.C[u], self.C[v], self.B[u], self.B[v] = su[0], sv[0], su[1], sv[1]
        nf = self.compose(max(self.C), self.B,
                          self.cost - ou[2] - ov[2] + su[2] + sv[2],
                          self.tard - ou[3] - ov[3] + su[3] + sv[3],
                          self.late - ou[4] - ov[4] + su[4] + sv[4])
        self.C[u], self.C[v], self.B[u], self.B[v] = Cu, Cv, Bu, Bv
        return nf

    def try_reloc(self, i, v):
        u = self.a[i]
        if u == v:
            return None
        ku = self.keys[u]
        key = (self.p[i], i)
        ix = bisect.bisect_left(ku, key)
        tu = self.tasks[u][:ix] + self.tasks[u][ix + 1:]
        kv = self.keys[v]
        iv = bisect.bisect_left(kv, key)
        tv = self.tasks[v][:iv] + [i] + self.tasks[v][iv:]
        su, sv = self.vm_stats(u, tu), self.vm_stats(v, tv)
        nf = self._score(u, v, su, sv)
        return nf, ("r", i, v, u, ix, iv, su, sv)

    def try_swap(self, i, k):
        u, v = self.a[i], self.a[k]
        if u == v or not (self.md.elig[i, v] and self.md.elig[k, u]):
            return None
        ki, kk = (self.p[i], i), (self.p[k], k)
        ku, kv = self.keys[u], self.keys[v]
        ix = bisect.bisect_left(ku, ki)
        iy = bisect.bisect_left(kv, kk)
        tu = self.tasks[u][:ix] + self.tasks[u][ix + 1:]
        kuu = ku[:ix] + ku[ix + 1:]
        tv = self.tasks[v][:iy] + self.tasks[v][iy + 1:]
        kvv = kv[:iy] + kv[iy + 1:]
        jx = bisect.bisect_left(kuu, kk)
        tu.insert(jx, k)
        kuu.insert(jx, kk)
        jy = bisect.bisect_left(kvv, ki)
        tv.insert(jy, i)
        kvv.insert(jy, ki)
        su, sv = self.vm_stats(u, tu), self.vm_stats(v, tv)
        nf = self._score(u, v, su, sv)
        return nf, ("s", i, k, u, v, tu, kuu, tv, kvv, su, sv)

    def apply(self, nf, pack):
        if pack[0] == "r":
            _, i, v, u, ix, iv, su, sv = pack
            key = (self.p[i], i)
            del self.tasks[u][ix]
            del self.keys[u][ix]
            self.tasks[v].insert(iv, i)
            self.keys[v].insert(iv, key)
            self.a[i] = v
        else:
            _, i, k, u, v, tu, kuu, tv, kvv, su, sv = pack
            self.tasks[u], self.keys[u] = tu, kuu
            self.tasks[v], self.keys[v] = tv, kvv
            self.a[i], self.a[k] = v, u
        ou, ov = self.st[u], self.st[v]
        self.cost += su[2] + sv[2] - ou[2] - ov[2]
        self.tard += su[3] + sv[3] - ou[3] - ov[3]
        self.late += su[4] + sv[4] - ou[4] - ov[4]
        self.st[u], self.st[v] = su, sv
        self.C[u], self.C[v], self.B[u], self.B[v] = su[0], sv[0], su[1], sv[1]
        self.F = nf


def anneal(S: SAState, rng, cpu_deadline, T0=0.004, T1=0.00015, max_moves=10 ** 9):
    """Simulated annealing; temperature follows the elapsed share of the time slice."""
    md = S.md
    n, m = S.n, S.m
    t_start = time.process_time()
    span = max(1e-3, cpu_deadline - t_start)
    best_F = S.F
    best_a = S.a[:]
    T = T0
    moves = 0
    ela = md.elig_lists
    while moves < max_moves:
        if (moves & 63) == 0:
            now = time.process_time()
            if now >= cpu_deadline:
                break
            fr = (now - t_start) / span
            T = T0 * (T1 / T0) ** fr
        moves += 1
        r = rng.random()
        if r < 0.62:
            if rng.random() < 0.45:
                u = max(range(m), key=S.C.__getitem__) if rng.random() < 0.6 else rng.randrange(m)
                if not S.tasks[u]:
                    continue
                i = rng.choice(S.tasks[u])
            else:
                i = rng.randrange(n)
            ev = ela[i]
            if len(ev) <= 1:
                continue
            v = ev[rng.randrange(len(ev))]
            res = S.try_reloc(i, v)
        else:
            if rng.random() < 0.4:
                u = max(range(m), key=S.C.__getitem__)
                if not S.tasks[u]:
                    continue
                i = rng.choice(S.tasks[u])
            else:
                i = rng.randrange(n)
            k = rng.randrange(n)
            res = S.try_swap(i, k)
        if res is None:
            continue
        nf, pack = res
        d = nf - S.F
        if d <= 0.0 or rng.random() < math.exp(-d / T):
            S.apply(nf, pack)
            if S.F < best_F - 1e-12:
                best_F = S.F
                best_a = S.a[:]
    return best_a, best_F, moves


# ----------------------------------------------------------------------------------------------
def improve_prios(md: Model, Lh, assign, prio_edd):
    """Per-VM sequencing: Moore-Hodgson (min #late) variants vs EDD, accepted only if model F drops."""
    S = SAState(md, Lh, assign, prio_edd)
    if S.dl is None:
        return list(prio_edd), S.F
    dl = S.dl
    newp = [0.0] * md.n
    for j in range(md.m):
        seq = S.tasks[j]
        if len(seq) <= 1:
            for r_, i in enumerate(seq):
                newp[i] = float(r_)
            continue
        e = S.etc[j]
        speed = float(S.pes[j])
        cands = [seq]
        kept, late, t = [], [], 0.0
        for i in seq:
            kept.append(i)
            t += e[i] / speed
            if t > dl[i] + LATE_TOL:
                w = max(kept, key=lambda x: e[x])
                kept.remove(w)
                late.append(w)
                t -= e[w] / speed
        if late:
            cands.append(kept + sorted(late, key=lambda x: dl[x]))
            cands.append(kept + sorted(late, key=lambda x: e[x]))
        best_seq, best_f = seq, None
        old = S.st[j]
        for cs in cands:
            st = S.vm_stats(j, cs)
            Cj, Bj = S.C[j], S.B[j]
            S.C[j], S.B[j] = st[0], st[1]
            f = S.compose(max(S.C), S.B, S.cost - old[2] + st[2], S.tard - old[3] + st[3], S.late - old[4] + st[4])
            S.C[j], S.B[j] = Cj, Bj
            if best_f is None or f < best_f - 1e-12:
                best_f, best_seq = f, cs
        st = S.vm_stats(j, best_seq)
        S.cost += st[2] - old[2]
        S.tard += st[3] - old[3]
        S.late += st[4] - old[4]
        S.st[j] = st
        S.C[j], S.B[j] = st[0], st[1]
        for r_, i in enumerate(best_seq):
            newp[i] = float(r_)
    S.F = S.compose(max(S.C), S.B, S.cost, S.tard, S.late)
    return newp, S.F


# ----------------------------------------------------------------------------------------------
def greedy_init(md: Model, Lh, prio, cost_mult=1.0):
    """Longest-first earliest-finish list scheduling with a cost term (on length vector Lh)."""
    n, m = md.n, md.m
    order = np.argsort(-Lh).tolist()
    free = [[0.0] * int(md.pes[j]) for j in range(m)]
    vmin = [0.0] * m
    a = [0] * n
    Lh_l = Lh.tolist()
    mips = md.mips.tolist()
    rate = md.rate.tolist()
    Mcur = 0.0
    for i in order:
        best, bj = math.inf, 0
        for j in md.elig_lists[i]:
            dt = Lh_l[i] / mips[j]
            fin = vmin[j] + dt
            sc = md.wM * max(0.0, fin - Mcur) / md.Mn + 0.25 * md.wM * fin / md.Mn \
                + cost_mult * md.wC * dt * rate[j] / md.Cn * 1.0
            if sc < best:
                best, bj = sc, j
        a[i] = bj
        f = free[bj]
        k = f.index(min(f))
        f[k] += Lh_l[i] / mips[bj]
        vmin[bj] = min(f)
        Mcur = max(Mcur, f[k])
    return a


# ----------------------------------------------------------------------------------------------
def probe_vm_for(md: Model, i):
    """Slowest eligible VM type for task i (single-core preferred)."""
    ev = md.elig_lists[i]
    return min(ev, key=lambda j: (md.pes[j], md.mips[j], j))


def solve(problem, evaluate, rng):
    cpu0 = time.process_time()
    P = problem
    n, m = P.n, P.m
    md = Model(P)
    est = np.asarray(P.est_length, float)
    ident = Identifier(md, est)
    cpu_lim = float(P.cpu_limit_s)
    cpu_end = cpu0 + 0.80 * cpu_lim - 0.3
    prio = np.asarray(P.deadline, float) if P.deadline is not None else np.arange(n, dtype=float)
    prio_l = prio.tolist()
    budget = P.budget
    tight = budget <= 6 * n
    BIG = float(prio.max()) * 10.0 + 1e6

    best = {"F": math.inf, "a": None, "k": None, "p": prio_l}
    last_k = []

    def ev(cands, prios=None, is_cand=None):
        if is_cand is None:
            is_cand = prios is None
        k = max(0, evaluate.remaining)
        cands = cands[:k]
        if not cands:
            return []
        prios = prios[:k] if prios is not None else [prio] * len(cands)
        sols = [(list(map(int, a)), list(map(float, p))) for a, p in zip(cands, prios)]
        res = evaluate(sols)
        ys = []
        last_k.clear()
        for (al, pl), p, r in zip(sols, prios, res):
            if r.feasible and r.fitness is not None:
                k = ident.add(al, p, r.fitness)
                last_k.append(k)
                ys.append(r.fitness)
                if r.fitness < best["F"] and is_cand:
                    best["F"], best["a"], best["k"], best["p"] = r.fitness, al[:], k, pl[:]
            else:
                last_k.append(None)
                ys.append(math.inf)
        return ys

    def model_C(a, L):
        S = SAState(md, L, a, prio)
        return S.C

    def sa_and_eval(slice_s, T0=0.003, restarts=1):
        Lh = ident.L
        outs = []
        for r_ in range(restarts):
            S = SAState(md, Lh, best["a"], prio)
            ba, bf, mv = anneal(S, rng, min(cpu_end, time.process_time() + slice_s / restarts), T0=T0, T1=0.0001)
            outs.append((bf, ba, mv))
        outs.sort(key=lambda x: x[0])
        bf, ba, mv = outs[0]
        if USE_MH:
            mp, fm = improve_prios(md, Lh, ba, prio)
        else:
            mp, fm = prio_l, bf
        if ba == best["a"] and mp == best["p"]:
            return fm, None
        y = ev([ba], [np.asarray(mp)], is_cand=True)
        return fm, (y[0] if y else None)

    try:
        # ---- stage 0: heuristic on prior-mean lengths + short SA (cheap, gives early quality)
        a0 = greedy_init(md, ident.mu, prio, cost_mult=1.0)
        S0 = SAState(md, ident.mu, a0, prio)
        ba, bf, _ = anneal(S0, rng, time.process_time() + 0.04 * cpu_lim, T0=0.003, T1=0.0002)
        ev([a0, ba])
        log(f"[ID-SA] stage0 F={best['F']:.4f} cpu={time.process_time()-cpu0:.1f}")

        # ---- stage 1: ballast-chain identification
        queue = sorted(range(n), key=lambda i: -ident.tau[i])
        queue = [i for i in queue if ident.tau[i] > 1e-3 * ident.mu[i]]
        id_cap = int(min(len(queue) * 1.15 + 5, 0.40 * budget))
        id_cap = max(0, min(id_cap, evaluate.remaining - 5))
        used_id = 0
        done_set = set()
        mid_done = False
        vm_rr = {}
        fit_every = max(40, n // 6)
        last_fit = 0
        while queue and used_id < id_cap and time.process_time() < cpu0 + 0.45 * cpu_lim:
            base = list(best["a"])
            Lh = ident.L
            C = model_C(base, Lh)
            # pick next task & its probe VM type
            i0 = queue[0]
            j_type = probe_vm_for(md, i0)
            same = [j for j in range(m) if md.mips[j] == md.mips[j_type] and md.pes[j] == md.pes[j_type]
                    and md.ram[j] == md.ram[j_type]]
            r = vm_rr.get(j_type, 0)
            vm_rr[j_type] = r + 1
            j = same[r % len(same)]
            M0 = max(C)
            cap = 3.2 * M0
            a = base[:]
            p = prio.copy()
            cj = C[j]
            seq = 0
            # ballast: move tasks (highest uncertainty first, any) until VM j is clearly critical
            chain = []
            for i in queue:
                if a[i] == j or not md.elig[i, j]:
                    continue
                if md.pes[j] > 1 and md.pes[probe_vm_for(md, i)] == 1:
                    continue  # multi-core probe VMs only for tasks that cannot use a single-core VM
                chain.append(i)
            if not chain:
                if TRUE_L is not None: log(f'pop {queue[0]} j={j} ram={md.ram_req[queue[0]]} a={best["a"][queue[0]]}')
                queue.pop(0)
                continue
            probes_a, probes_p, members = [], [], []
            pes_j = int(md.pes[j])
            load = cj * pes_j
            # ballast preferably from already identified tasks (largest first), else from the queue tail
            bal_pool = sorted((i for i in done_set if a[i] != j and md.elig[i, j]), key=lambda i: -Lh[i])
            bal_pool += chain[::-1]
            ballast = []
            target = BAL * M0
            for pass_ in (0, 1):
                for i in bal_pool:
                    if load / pes_j >= target:
                        break
                    if a[i] == j or i in ballast:
                        continue
                    if pass_ == 0 and load / pes_j + Lh[i] / md.mips[j] / pes_j > 1.35 * target:
                        continue  # avoid overshooting the ballast target (keeps room for chain steps)
                    a[i] = j
                    seq += 1
                    p[i] = BIG + seq
                    load += Lh[i] / md.mips[j]
                    ballast.append(i)
            bset = set(ballast)
            chain = [i for i in chain if i not in bset]
            if pes_j > 1:
                # ascending lengths: each appended task lands on the lower core and becomes the new top
                chain = sorted(chain[:40], key=lambda i: Lh[i]) + chain[40:]
            k = 0
            probes_a.append(a[:])
            probes_p.append(p.copy())
            members.extend(ballast)
            hard_cap = M0 + max(0.5, 8.5 - best["F"]) * md.Mn / max(md.wM, 1e-6)  # probe fitness stays < 10
            skips = 0
            for i in chain:
                if used_id + len(probes_a) >= id_cap or skips > 25:
                    break
                nl = load / pes_j + Lh[i] / md.mips[j]
                if not (nl < cap or (len(probes_a) == 1 and nl < hard_cap)):
                    skips += 1
                    continue
                a[i] = j
                seq += 1
                p[i] = BIG + seq
                load += Lh[i] / md.mips[j]
                probes_a.append(a[:])
                probes_p.append(p.copy())
                members.append(i)
            if TRUE_L is not None and DBG and chain: log(f'  first nl={load / pes_j + Lh[chain[0]] / md.mips[j]:.0f} hard={M0 + max(0.5, 8.5 - best['F']) * md.Mn / max(md.wM, 1e-6):.0f} L0={Lh[chain[0]]:.0f} est0={est[chain[0]]:.0f}')
            if TRUE_L is not None and DBG: log(f'chain j={j} pes={pes_j} mips={md.mips[j]} bal={len(ballast)} steps={len(probes_a)-1} chain={len(chain)} M0={M0:.0f} cj={cj:.0f} load={load/pes_j:.0f} cap={cap:.0f}')
            base_k = best["k"]
            ev(probes_a, probes_p)
            used_id += len(probes_a)
            ks = last_k[:]
            n_bal = len(members) - (len(probes_a) - 1)
            new_recs = []

            for t_ in range(1, len(ks)):
                if ks[t_] is not None and ks[t_ - 1] is not None:
                    new_recs.append((ks[t_ - 1], ks[t_], members[n_bal + t_ - 1]))
            for r_ in new_recs:
                ident.add_record(*r_)
            ident.gs(sweeps=1, recs=new_recs)
            # ballast group (first probe) is only measured jointly: keep it queued unless it is a single task
            n_ballast = len(members) - (len(probes_a) - 1)
            for i in members[n_ballast:]:
                done_set.add(i)
            queue = [i for i in queue if i not in done_set]
            if used_id - last_fit >= fit_every or not queue or used_id >= id_cap:
                ident.resid = 0.0
                last_fit = used_id
                log(f"[ID-SA] id FE={evaluate.used} left={len(queue)} resid={ident.resid:.2e} cpu={time.process_time()-cpu0:.1f}")
            if not mid_done and (evaluate.used >= 0.08 * budget or len(queue) < 0.5 * n):
                mid_done = True
                if last_fit != used_id:
                    last_fit = used_id
                bf, y = sa_and_eval(0.06 * cpu_lim)
                log(f"[ID-SA] mid SA model={bf:.4f} true={y} best={best['F']:.4f}")
        t_gs = time.process_time()
        ident.gs(sweeps=1, deadline=cpu0 + 0.48 * cpu_lim)
        if time.process_time() + (time.process_time() - t_gs) < cpu0 + 0.48 * cpu_lim:
            ident.gs(sweeps=1, deadline=cpu0 + 0.48 * cpu_lim)
        t_fit = time.process_time()
        ident.fit(iters=4, max_obs=4 * n, deadline=cpu0 + 0.55 * cpu_lim)
        log(f"[ID-SA] gs {t_fit - t_gs:.1f}s fit {time.process_time() - t_fit:.1f}s")
        log(f"[ID-SA] id done left={len(queue)} used_id={used_id}/{id_cap} FE={evaluate.used} resid={ident.resid:.2e} cpu={time.process_time()-cpu0:.1f}")
        if TRUE_L is not None:
            import pickle; pickle.dump((ident.obs, getattr(ident,'recs',[])), open('obs_dump.pkl', 'wb'))
            yy = np.array([o[2] for o in ident.obs])
            pt = ident._pred(ident.obs, TRUE_L)
            ph = ident._pred(ident.obs, ident.L)
            rel = np.abs(yy - pt) / rounding_sd(yy)
            log(f"[ID-SA] resid@true max={np.max(np.abs(yy-pt)):.2e} n>2sig={int((rel>2).sum())}  resid@hat rms={np.sqrt(np.mean((yy-ph)**2)):.2e} "
                f"obj_true={np.sum(np.minimum(rel,1e9)**2):.0f} obj_hat={np.sum(((yy-ph)/rounding_sd(yy))**2):.0f} Fmax={yy.max():.3f}")
            err = np.abs(ident.L - TRUE_L) / TRUE_L
            log(f"[ID-SA] rel err median={np.median(err):.4f} p90={np.percentile(err,90):.4f} max={err.max():.3f}")
            for rq in sorted(set(md.ram_req.tolist())):
                s_ = md.ram_req == rq
                log(f"   ram {rq}: n={s_.sum()} med={np.median(err[s_]):.4f} p90={np.percentile(err[s_],90):.4f}")
            worst = np.argsort(-err)[:8]
            rec_set = {r[2] for r in getattr(ident, "recs", [])}
            msk = np.array([i in rec_set for i in range(n)])
            log(f"   with-record n={msk.sum()} med={np.median(err[msk]):.4f} p90={np.percentile(err[msk],90):.4f} | "
                f"without n={(~msk).sum()} med={np.median(err[~msk]) if (~msk).any() else 0:.4f}")
            for i in worst:
                log(f"   worst i={i} est={est[i]:.0f} true={TRUE_L[i]:.0f} hat={ident.L[i]:.0f} ram={md.ram_req[i]} "
                    f"probed={i in done_set} pvm={probe_vm_for(md, i)} final_vm={best['a'][i]}")

        # ---- stage 2/3: SA on identified model, verify, refit
        rounds = 0
        while evaluate.remaining > 0 and time.process_time() < cpu_end:
            rounds += 1
            left = cpu_end - time.process_time()
            sl = max(0.3, min(left, 0.35 * cpu_lim if rounds == 1 else 0.15 * cpu_lim))
            bf, y = sa_and_eval(sl, T0=0.003 if rounds == 1 else 0.0015)
            log(f"[ID-SA] round {rounds} model={bf:.5f} true={y} best={best['F']:.5f} FE={evaluate.used} cpu={time.process_time()-cpu0:.1f}")
            if y is not None and abs(y - bf) > 2e-4:
                ident.gs(sweeps=1, deadline=cpu_end - 0.25 * cpu_lim)
        log(f"[ID-SA] end FE={evaluate.used} best={best['F']:.4f} cpu={time.process_time()-cpu0:.1f}")
    except BudgetExhausted:
        pass
    if best["a"] is None:
        return greedy_init(md, ident.mu, prio), prio_l
    return best["a"], best["p"]


TRUE_L = None
BAL = float(os.environ.get('BAL', '1.08'))
USE_MH = os.environ.get('NOMH') is None
DBG = os.environ.get('DBG') is not None
SLA_BOOST = float(os.environ.get('SLAB', '3.0'))

if __name__ == "__main__":
    run(solve)


