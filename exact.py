"""Exact computation of the optimal control limits (Section 7 of the paper, Algorithm 1).

Let phi(d) = min(d, 0).  The replacement advantage D_i(x) = W_i(x) - R_i solves the
piecewise-linear system of ordinary differential equations of Theorem 4,

    D_i'(x) = beta_i [ D_i(x) + kappa_i - lam * sum_j p_ij phi(D_j(x)) ],   0 <= x < psi,
    D_i(psi-) = a = lam * c2 - c1,

where beta_i = q / r_i and the renewal costs satisfy kappa = c1 * 1 + lam * P phi(D(0)).
For a trial value d of D(0), the system with kappa = c1 * 1 + lam * P phi(d) is integrated
backward from x = psi exactly, with matrix exponentials between the points at which a
component of D changes sign.  Algorithm 1 finds the fixed point d = D(0) by root finding.
The control limit of state i is xi(i) = inf{x : D_i(x) >= 0}, with xi(i) = 0 when D_i >= 0 on
[0, psi).  The optimal cost of a new unit is V(0, i) = R_i + phi(D_i(0)), where
R = (I - lam P)^{-1} kappa.
"""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq, root


def _phi(d):
    return np.minimum(d, 0.0)


def _segment_solver(M, b, E0):
    """Exact solution t -> E(t) of E' = M E + b, E(0) = E0 (eigendecomposition, expm fallback)."""
    m = len(E0)
    try:
        Einf = -np.linalg.solve(M, b)
        mu, Vv = np.linalg.eig(M)
        if np.linalg.cond(Vv) > 1e8:
            raise np.linalg.LinAlgError
        c = np.linalg.solve(Vv, (E0 - Einf).astype(complex))

        def E_at(t):
            t = np.atleast_1d(np.asarray(t, float))
            out = Einf[None, :] + (np.exp(np.outer(t, mu)) * c[None, :]) @ Vv.T
            out = out.real
            return out[0] if out.shape[0] == 1 else out

        return E_at
    except np.linalg.LinAlgError:
        A = np.zeros((m + 1, m + 1))
        A[:m, :m] = M
        A[:m, m] = b

        def E_at(t):
            t = np.atleast_1d(np.asarray(t, float))
            out = np.array([expm(A * tt)[:m, :m] @ E0 + expm(A * tt)[:m, m] for tt in t])
            return out[0] if out.shape[0] == 1 else out

        return E_at


def integrate_D(P, r, q, lam, c1, c2, psi, kappa, nsample=400, return_path=False):
    """Integrate the system for D backward from x = psi to x = 0 for given renewal costs kappa.

    In the backward variable s = psi - x the solution E(s) = D(psi - s) is piecewise the
    solution of a linear system with constant coefficients; a component switches from
    'replace' (E_i >= 0) to 'wait' (E_i < 0) where it crosses zero.  Crossings are bracketed
    on a grid of ``nsample`` points per segment and located with Brent's method.

    Returns (D(0), s_switch), where s_switch[i] = psi - xi(i) (NaN if E_i never becomes
    negative), and also the list of (s, E(s)) points if ``return_path`` is True.
    """
    P = np.asarray(P, float)
    r = np.asarray(r, float)
    m = len(r)
    beta = q / r
    a = lam * c2 - c1
    E = np.full(m, a, float)
    s = 0.0
    waiting = E < 0
    s_switch = np.where(waiting, 0.0, np.nan)
    path = [(0.0, E.copy())]
    while s < psi - 1e-15:
        PJ = P * waiting[None, :]
        M = -beta[:, None] * (np.eye(m) - lam * PJ)
        bvec = -beta * kappa
        E_at = _segment_solver(M, bvec, E.copy())
        T = psi - s
        ts = np.linspace(0.0, T, nsample + 1)
        vals = E_at(ts)
        cand = []
        for i in np.where(~waiting)[0]:
            neg = np.where(vals[:, i] < 0)[0]
            if len(neg):
                k = neg[0]
                lo, hi = ts[k - 1], ts[k]
                t_star = brentq(lambda t: E_at(t)[i], lo, hi, xtol=1e-15, rtol=1e-15)
                cand.append((t_star, i))
        if return_path:
            for t, v in zip(ts[1:], vals[1:]):
                if not cand or t < min(c[0] for c in cand):
                    path.append((s + t, v.copy()))
        if not cand:
            E = vals[-1]
            s = psi
            break
        t_star = min(c[0] for c in cand)
        E = E_at(t_star)
        for (t, i) in cand:
            if abs(t - t_star) <= 1e-13:
                waiting[i] = True
                s_switch[i] = s + t_star
                E[i] = min(E[i], 0.0)
        s = s + t_star
        if return_path:
            path.append((s, E.copy()))
    if return_path:
        return E, s_switch, path
    return E, s_switch


def _result(P, r, q, lam, c1, c2, psi, d0, resid, success, method, nsample=400):
    P = np.asarray(P, float)
    m = len(r)
    kappa = c1 + lam * P @ _phi(d0)
    D0, s_switch = integrate_D(P, r, q, lam, c1, c2, psi, kappa, nsample=nsample)
    R = np.linalg.solve(np.eye(m) - lam * P, kappa)
    xi = np.where(np.isnan(s_switch), 0.0, psi - s_switch)
    return dict(xi=xi, R=R, V0=R + _phi(D0), D0=D0, kappa=kappa, omega=np.maximum(-D0, 0.0),
                resid=resid, success=success, method=method)


def solve_exact(P, r, q, lam, c1, c2, psi, d0_guess=None, tol=1e-13):
    """Algorithm 1: optimal control limits by root finding on the fixed-point equation for d = D(0).

    Returns a dict with the control limits ``xi``, the renewal costs ``kappa``, the option values
    ``omega`` = -min(D(0), 0), ``D0`` = D(0), ``R``, the optimal costs ``V0`` = V(0, .), the
    fixed-point residual ``resid`` = max_i |D_i(0) - d_i| and the solver status.
    """
    P = np.asarray(P, float)
    r = np.asarray(r, float)
    m = len(r)

    def F(d0):
        kappa = c1 + lam * P @ _phi(d0)
        D0, _ = integrate_D(P, r, q, lam, c1, c2, psi, kappa)
        return D0 - d0

    if d0_guess is None:
        d0_guess = np.full(m, -0.5 * c1)
    sol = root(F, d0_guess, method="hybr", tol=tol)
    d0 = sol.x
    out = _result(P, r, q, lam, c1, c2, psi, d0, np.max(np.abs(F(d0))), sol.success,
                  f"hybr (initial guess {d0_guess[0] / c1:g} c1)")
    if lam * c2 - c1 <= 0:
        out["xi"] = np.full(m, psi)
    return out


def solve_exact_robust(P, r, q, lam, c1, c2, psi, tol=1e-10):
    """``solve_exact`` with several initial guesses and Levenberg-Marquardt / DF-SANE fallbacks.

    Returns the result of the first attempt that converges with residual below ``tol``, or
    else the attempt with the smallest fixed-point residual.
    """
    best = None
    for g in (-0.5, -0.9, -0.1, -0.99, 0.5):
        try:
            e = solve_exact(P, r, q, lam, c1, c2, psi, d0_guess=np.full(len(r), g * c1))
        except Exception:
            continue
        if best is None or e["resid"] < best["resid"]:
            best = e
        if e["success"] and e["resid"] < tol:
            return e
    P = np.asarray(P, float)
    r = np.asarray(r, float)
    m = len(r)

    def F(d0):
        kappa = c1 + lam * P @ _phi(d0)
        D0, _ = integrate_D(P, r, q, lam, c1, c2, psi, kappa, nsample=800)
        return D0 - d0

    for meth in ("lm", "df-sane", "hybr"):
        for g in (-0.5, -0.95, -0.2, -0.999):
            try:
                sol = root(F, np.full(m, g * c1), method=meth, tol=1e-14)
            except Exception:
                continue
            d0 = sol.x
            res = float(np.max(np.abs(F(d0))))
            if best is None or res < best["resid"]:
                best = _result(P, r, q, lam, c1, c2, psi, d0, res, res < tol,
                               f"{meth} (initial guess {g:g} c1)", nsample=800)
            if best["resid"] < tol:
                return best
    return best


def replacement_advantage_path(P, r, q, lam, c1, c2, psi, kappa, nsample=400):
    """D(x) on a fine set of points of [0, psi], for given renewal costs kappa.

    Returns (x, D) with x increasing and D of shape (m, len(x)); the points are those of the
    backward integration in ``integrate_D`` (nsample per segment plus the switching points).
    """
    _, _, path = integrate_D(P, r, q, lam, c1, c2, psi, np.asarray(kappa, float),
                             nsample=nsample, return_path=True)
    s = np.array([p[0] for p in path])
    E = np.array([p[1] for p in path]).T
    x = psi - s
    order = np.argsort(x, kind="stable")
    return x[order], E[:, order]
