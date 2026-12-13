"""Exact evaluation and optimization of control-limit policies (Sections 7.3 and 8.3).

A control-limit policy t in [0, psi]^m replaces the unit at an inspection in environment
state i if and only if its degradation x satisfies x >= t_i.  Its costs V^t(x, i) satisfy

    R^t_i    = c1 + lam * sum_j p_ij V^t(0, j),
    W^t_i(x) = lam * sum_j p_ij int_0^{psi-x} V^t(x+y, j) beta_i e^{-beta_i y} dy
               + lam * e^{-beta_i (psi-x)} (c2 + sum_j p_ij V^t(0, j)),
    V^t(x, i) = R^t_i if x >= t_i, and W^t_i(x) otherwise.

Proposition 4 of the paper: D^t = W^t - R^t solves the linear system

    D_i'(x) = beta_i [ D_i(x) + kappa_i - lam * sum_j p_ij 1{x < t_j} D_j(x) ],  D_i(psi-) = a,

with kappa = c1 * 1 + lam * P S D(0), S = diag(1{t_j > 0}).  Between consecutive distinct
limits the coefficients are constant, so the affine map kappa -> D(x) = F(x) kappa + g(x) is
propagated backward from psi with block matrix exponentials, and kappa follows from an m x m
linear system.  No root finding is involved.

``wait0`` optionally overrides S: wait0[j] = True together with t_j = 0 is the limit policy
t_j -> 0+ ("keep a new unit, replace at every x > 0"), the right-hand limit of control-limit
policies.  The cost is continuous in t for a fixed wait0 pattern but may jump at t_j = 0.
"""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import Bounds, LinearConstraint, minimize


def policy_cost(P, r, q, lam, c1, c2, psi, t, wait0=None, full=False):
    """Exact V^t(0, .) of the control-limit policy t (clipped to [0, psi]), Proposition 4."""
    P = np.asarray(P, float)
    r = np.asarray(r, float)
    m = r.size
    t = np.clip(np.asarray(t, float), 0.0, psi)
    beta = q / r
    a = lam * c2 - c1
    wait0 = (t > 0) if wait0 is None else np.asarray(wait0, bool)
    inner = np.unique(t[(t > 0) & (t < psi)])
    knots = np.concatenate(([0.0], inner, [psi]))
    I = np.eye(m)
    F = np.zeros((m, m))
    g = np.full(m, a, float)
    A = np.zeros((2 * m, 2 * m))
    for k in range(len(knots) - 1, 0, -1):          # backward from psi
        lo, hi = knots[k - 1], knots[k]
        h = hi - lo
        if h <= 0.0:
            continue
        act = t >= hi                                 # 1{x < t_j} on (lo, hi)
        M = beta[:, None] * (I - lam * P * act[None, :])
        A[:m, :m] = -M * h
        A[:m, m:] = -np.diag(beta) * h
        E = expm(A)                                   # [[e^{-Mh}, -int_0^h e^{-Mv} dv B], [0, I]]
        Phi, Gam = E[:m, :m], E[:m, m:]
        F = Phi @ F + Gam
        g = Phi @ g
    LPS = lam * P * wait0[None, :]
    kappa = np.linalg.solve(I - LPS @ F, c1 * np.ones(m) + LPS @ g)
    D0 = F @ kappa + g
    R = np.linalg.solve(I - lam * P, kappa)
    V0 = R + wait0 * D0
    if full:
        return dict(V0=V0, R=R, D0=D0, kappa=kappa, knots=knots)
    return V0


def average_cost(P, r, q, lam, c1, c2, psi, t, wait0=None):
    """J(t) = (1/m) sum_j V^t(0, j), the cost criterion of Section 8.3."""
    return float(np.mean(policy_cost(P, r, q, lam, c1, c2, psi, t, wait0=wait0)))


def isotonic_nonincreasing(y):
    """Unweighted least-squares projection of y onto {t_1 >= ... >= t_m} (pool adjacent violators)."""
    y = np.asarray(y, float)
    blocks = []                                       # [mean, count]
    for v in y:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v2, n2 = blocks.pop()
            v1, n1 = blocks.pop()
            blocks.append([(v1 * n1 + v2 * n2) / (n1 + n2), n1 + n2])
    return np.concatenate([np.full(n, v) for v, n in blocks])


def myopic_limits(r, q, lam, c1, c2, psi):
    """mu(i) = psi - (r_i/q) ln(lam c2 / c1): replace when lam c2 P(failure before the next inspection) >= c1.

    The myopic rule of Section 8.3 uses the control limits clip(mu, 0, psi).
    """
    r = np.asarray(r, float)
    return psi - (r / q) * np.log(lam * c2 / c1)


# ----------------------------------------------------------------------------------------------
# best monotone (nonincreasing) control limits
# ----------------------------------------------------------------------------------------------
def _t_from_v(v, psi, m, s):
    """sin^2 reparametrization onto {psi >= t_1 >= ... >= t_s >= 0}, t_{s+1..m} = 0 (smooth, onto)."""
    t = np.zeros(m)
    if s == 0:
        return t
    w = np.sin(np.asarray(v, float)) ** 2
    t[s - 1] = psi * w[s - 1]
    for k in range(s - 2, -1, -1):
        t[k] = t[k + 1] + (psi - t[k + 1]) * w[k]
    return t


def _v_from_t(t, psi, s):
    v = np.zeros(s)
    if s == 0:
        return v
    v[s - 1] = np.arcsin(np.sqrt(np.clip(t[s - 1] / psi, 0, 1)))
    for k in range(s - 2, -1, -1):
        den = psi - t[k + 1]
        frac = 0.0 if den <= 0 else (t[k] - t[k + 1]) / den
        v[k] = np.arcsin(np.sqrt(np.clip(frac, 0, 1)))
    return v


def _num_grad(f, t, psi, h=1e-7):
    g = np.zeros_like(t)
    for k in range(t.size):
        e = np.zeros_like(t)
        e[k] = h
        if t[k] - h >= 0 and t[k] + h <= psi:
            g[k] = (f(t + e) - f(t - e)) / (2 * h)
        elif t[k] - h < 0:
            g[k] = (-3 * f(t) + 4 * f(t + e) - f(t + 2 * e)) / (2 * h)
        else:
            g[k] = (3 * f(t) - 4 * f(t - e) + f(t - 2 * e)) / (2 * h)
    return g


def best_monotone(P, r, q, lam, c1, c2, psi, xi, n_random_starts=2, seed=0, nm_restarts=2):
    """Minimize J(t) over nonincreasing control limits t in [0, psi]^m.

    The cost is continuous in t only for a fixed 'keep a new unit' pattern, so the problem is
    split by s = number of states that keep a new unit; monotonicity forces this pattern to be
    (1, ..., 1, 0, ..., 0), and states s+1..m replace at every level (t = 0).  For every s
    and every starting point (isotonic projection of xi, largest nonincreasing minorant and
    smallest nonincreasing majorant of xi, and ``n_random_starts`` random points), two local
    optimizers are run: SLSQP on t (bounds and linear order constraints, finite-difference
    gradients) and Nelder-Mead on a smooth reparametrization.  Returns the best policy found
    and the best value of each optimizer.
    """
    P = np.asarray(P, float)
    r = np.asarray(r, float)
    xi = np.asarray(xi, float)
    m = r.size
    rng = np.random.default_rng(seed)
    iso = np.clip(isotonic_nonincreasing(xi), 0, psi)
    cmin = np.minimum.accumulate(xi)                          # largest nonincreasing minorant
    cmax = np.maximum.accumulate(xi[::-1])[::-1]              # smallest nonincreasing majorant
    results = []                                              # (J, t, wait0, optimizer, start, s)
    nev = [0]
    for s in range(m + 1):
        wait0 = np.arange(m) < s

        def Jt(t):
            nev[0] += 1
            return average_cost(P, r, q, lam, c1, c2, psi, t, wait0=wait0)

        if s == 0:
            t0 = np.zeros(m)
            results.append((Jt(t0), t0, wait0, "fixed", "all-replace", 0))
            continue
        starts = {"isotonic": iso, "cummin": cmin, "cummax": cmax}
        for k in range(n_random_starts):
            starts[f"random{k}"] = np.sort(rng.uniform(0, psi, m))[::-1]
        for name, st in starts.items():
            t0 = np.clip(np.asarray(st, float).copy(), 0, psi)
            t0[s:] = 0.0
            t0[:s] = np.minimum.accumulate(t0[:s])

            # SLSQP on t[:s]
            def fs(z):
                tt = np.zeros(m)
                tt[:s] = z
                return Jt(tt)

            def gs(z):
                return _num_grad(fs, np.asarray(z, float), psi)

            cons = []
            if s > 1:
                A = np.zeros((s - 1, s))
                for k in range(s - 1):
                    A[k, k] = 1.0
                    A[k, k + 1] = -1.0
                cons = [LinearConstraint(A, 0.0, np.inf)]
            try:
                res = minimize(fs, t0[:s], jac=gs, method="SLSQP", bounds=Bounds(0.0, psi),
                               constraints=cons, options=dict(ftol=1e-15, maxiter=300))
                z = np.clip(res.x, 0, psi)
                z = np.minimum.accumulate(z)
                tt = np.zeros(m)
                tt[:s] = z
                results.append((Jt(tt), tt, wait0, "SLSQP", name, s))
            except Exception:
                pass
            # Nelder-Mead on the reparametrization
            v = _v_from_t(t0, psi, s)
            fv = lambda vv: Jt(_t_from_v(vv, psi, m, s))
            try:
                best_v = v
                for _ in range(nm_restarts):
                    scale = max(abs(fv(best_v)), 1e-300)
                    res = minimize(fv, best_v, method="Nelder-Mead",
                                   options=dict(xatol=1e-10, fatol=1e-14 * scale, maxfev=3000 * s))
                    best_v = res.x
                tt = _t_from_v(best_v, psi, m, s)
                results.append((Jt(tt), tt, wait0, "Nelder-Mead", name, s))
            except Exception:
                pass
    results.sort(key=lambda z: z[0])
    best = results[0]

    def best_of(opt):                       # each optimizer also 'knows' the fixed all-replace candidate
        rr = [z for z in results if z[3] in (opt, "fixed")]
        return rr[0] if rr else None

    bs, bn = best_of("SLSQP"), best_of("Nelder-Mead")
    return dict(J=best[0], t=best[1], wait0=best[2], optimizer=best[3], start=best[4], s=best[5],
                J_slsqp=bs[0] if bs else np.nan, J_nm=bn[0] if bn else np.nan,
                t_slsqp=bs[1] if bs else None, t_nm=bn[1] if bn else None, n_eval=nev[0],
                limit_policy=bool(np.any(best[2] & (best[1] <= 0.0))))
