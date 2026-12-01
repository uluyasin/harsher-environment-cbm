"""Per-item computations of the numerical study, run in parallel by the scripts.

They live in the package (rather than in the scripts) so that worker processes can import them.
"""
import time

import numpy as np
from scipy.optimize import minimize

from .exact import solve_exact, solve_exact_robust
from .policy import best_monotone, isotonic_nonincreasing, myopic_limits, policy_cost
from .simulation import simulate_policy


def _params(rec):
    return tuple(rec[k] for k in ("P", "r", "q", "lam", "c1", "c2", "psi"))


# ----------------------------------------------------------------------------------------------
# Sections 8.1-8.3: optimal limits, certificate, policy evaluation check, myopic rule
# ----------------------------------------------------------------------------------------------
def solve_random_instance(rec):
    """Solve one random instance with Algorithm 1 and evaluate xi and the myopic rule with Proposition 4."""
    t0 = time.perf_counter()
    P, r, q, lam, c1, c2, psi = _params(rec)
    sol = solve_exact_robust(P, r, q, lam, c1, c2, psi)
    xi = np.asarray(sol["xi"], float)
    V0 = np.asarray(sol["V0"], float)
    d = np.asarray(sol["D0"], float)
    V_eval = policy_cost(P, r, q, lam, c1, c2, psi, xi)
    mu = myopic_limits(r, q, lam, c1, c2, psi)
    t_my = np.clip(mu, 0.0, psi)
    V_my = policy_cost(P, r, q, lam, c1, c2, psi, t_my)
    return dict(seed=rec["seed"], m=rec["m"], rate_regime=rec["rate_regime"], xi=xi,
                kappa=np.asarray(sol["kappa"], float), omega=np.asarray(sol["omega"], float), d=d,
                R=np.asarray(sol["R"], float), V0=V0, resid=float(sol["resid"]), success=bool(sol["success"]),
                method=sol["method"], max_increase=float(np.max(np.diff(xi))), a=lam * c2 - c1,
                d_min=float(d.min()), d_max=float(d.max()), V_eval=V_eval,
                eval_max_abs_diff=float(np.max(np.abs(V_eval - V0))), mu=mu, t_myopic=t_my, V_myopic=V_my,
                time_s=time.perf_counter() - t0)


# ----------------------------------------------------------------------------------------------
# Section 8.3: best monotone control limits and isotonic pooling
# ----------------------------------------------------------------------------------------------
def best_monotone_task(job):
    """Best nonincreasing control limits and the isotonic projection of xi for one instance.

    ``job`` holds the instance data, the optimal limits ``xi``, the optimal costs ``V0`` and the
    seed ``bm_seed`` of the random starting points.
    """
    t0 = time.perf_counter()
    P, r, q, lam, c1, c2, psi = _params(job)
    xi = np.asarray(job["xi"], float)
    V0 = np.asarray(job["V0"], float)
    Jxi = float(np.mean(V0))
    bm = best_monotone(P, r, q, lam, c1, c2, psi, xi, seed=job["bm_seed"])
    Vm = policy_cost(P, r, q, lam, c1, c2, psi, bm["t"], wait0=bm["wait0"])
    iso = np.clip(isotonic_nonincreasing(xi), 0, psi)
    Vi = policy_cost(P, r, q, lam, c1, c2, psi, iso)
    return dict(label=job["label"], kind=job["kind"], seed=job["seed"], t_mono=np.asarray(bm["t"], float),
                wait0_mono=np.asarray(bm["wait0"], bool), s=int(bm["s"]), limit_policy=bool(bm["limit_policy"]),
                optimizer=bm["optimizer"], start=bm["start"], J_xi=Jxi, J_mono=float(np.mean(Vm)),
                J_slsqp=float(bm["J_slsqp"]), J_nelder_mead=float(bm["J_nm"]),
                rel_penalty=float(np.mean(Vm) / Jxi - 1), worst_state_penalty=float(np.max(Vm / V0 - 1)),
                V_mono=Vm, t_iso=iso, J_iso=float(np.mean(Vi)), iso_rel_penalty=float(np.mean(Vi) / Jxi - 1),
                iso_worst_state_penalty=float(np.max(Vi / V0 - 1)), n_eval=int(bm["n_eval"]),
                time_s=time.perf_counter() - t0)


# ----------------------------------------------------------------------------------------------
# Section 8.2: adversarial search over two-state instances
# ----------------------------------------------------------------------------------------------
def two_state_params(z):
    """Map z in R^6 to a two-state instance with r_1 = c1 = psi = 1.

    z = [ln q12, ln q21, ln(q/(q12+q21) - 1), ln(r2/r1 - 1), ln alpha, ln(c2 - 1.05)].
    """
    u, v = np.exp(z[0]), np.exp(z[1])
    q = (u + v) * (1 + np.exp(z[2]))
    eps = np.exp(z[3])
    alpha = np.exp(z[4])
    c2 = 1.05 + np.exp(z[5])
    P = np.array([[1 - u / q, u / q], [v / q, 1 - v / q]])
    r = np.array([1.0, 1.0 + eps])
    lam = q / (q + alpha)
    return P, r, q, lam, 1.0, c2, 1.0, eps


def two_state_objective(z, scaled):
    """-(xi(2) - xi(1)), or -(xi(2) - xi(1)) / (r2/r1 - 1) if ``scaled``; 1.0 where undefined."""
    try:
        P, r, q, lam, c1, c2, psi, eps = two_state_params(np.clip(z, -9, 9))
        if lam * c2 <= c1:
            return 1.0
        e = solve_exact(P, r, q, lam, c1, c2, psi)
        if not e["success"] or e["resid"] > 1e-9:
            return 1.0
        xi = e["xi"]
        if xi[0] <= 0 or xi[0] >= psi:          # the limit of state 1 must be interior
            return 1.0
        d = xi[1] - xi[0]
        return -(d / eps if scaled else d)
    except Exception:
        return 1.0


def two_state_search(args):
    """One Nelder-Mead search (at most 250 evaluations) from a random start; args = (start index, scaled)."""
    seed, scaled = args
    rng = np.random.default_rng(10_000 + seed)
    z0 = np.array([rng.uniform(-3, 2.3), rng.uniform(-3, 2.3), rng.uniform(-2, 3),
                   rng.uniform(-7, 1), rng.uniform(-4.5, 1), rng.uniform(-2, 5)])
    res = minimize(two_state_objective, z0, args=(scaled,), method="Nelder-Mead",
                   options=dict(maxfev=250, xatol=1e-4, fatol=1e-10))
    P, r, q, lam, c1, c2, psi, eps = two_state_params(np.clip(res.x, -9, 9))
    out = dict(start=seed, scaled=bool(scaled), best=float(-res.fun), nfev=int(res.nfev),
               q12=float(P[0, 1] * q), q21=float(P[1, 0] * q), q=float(q), r2_over_r1=float(1 + eps),
               alpha=float(q * (1 - lam) / lam), lam=float(lam), c2=float(c2), xi1=np.nan, xi2=np.nan)
    if lam * c2 > c1:
        e = solve_exact(P, r, q, lam, c1, c2, psi)
        out.update(xi1=float(e["xi"][0]), xi2=float(e["xi"][1]), resid=float(e["resid"]))
    return out


# ----------------------------------------------------------------------------------------------
# Section 8.1: Monte Carlo test of the policy evaluation
# ----------------------------------------------------------------------------------------------
def monte_carlo_task(job):
    """Simulate V^t(0, start) and compare it with the exact value of Proposition 4."""
    prm = _params(job)
    t = np.asarray(job["t"], float)
    wait0 = None if job["wait0"] is None else np.asarray(job["wait0"], bool)
    start = int(job["start"])
    exact = policy_cost(*prm, t, wait0=wait0)[start]
    t0 = time.perf_counter()
    s = simulate_policy(*prm, t, start, n_paths=job["n_paths"], seed=job["seed"], trunc=1e-9, wait0=wait0)
    return dict(instance=job["label"], m=len(job["r"]), lam=job["lam"], policy=job["policy"],
                t=";".join(f"{v:.6f}" for v in t), start_state=start + 1, exact=float(exact),
                mc_mean=s["mean"], mc_se=s["se"], ci_lo=s["lo"], ci_hi=s["hi"],
                z=(s["mean"] - exact) / s["se"], in_ci=bool(s["lo"] <= exact <= s["hi"]),
                rel_err=(s["mean"] - exact) / exact, n_paths=s["n_paths"], n_steps=s["n_steps"],
                trunc_bound=s["trunc_bound"], sim_time_s=time.perf_counter() - t0)
