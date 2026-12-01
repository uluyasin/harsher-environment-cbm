"""Monte Carlo simulation of control-limit policies (Section 8.1), independent of the ODE.

The unit is simulated from inspection to inspection.  At inspection n (discount lam^n), the
policy t replaces the unit if x >= t_i (cost c1), and the unit is new at the next inspection.
Otherwise the degradation grows by Y ~ Exp(q / r_i) and the environment moves according to P;
if the degradation reaches psi, the failure is found at inspection n + 1, where the cost c2 is
paid (discount lam^(n+1)) and a new unit is installed; the decision for the new unit is taken
at that same inspection.  The simulation is truncated once lam^n < trunc.
"""
import numpy as np


def simulate_policy(P, r, q, lam, c1, c2, psi, t, start, n_paths=100_000, seed=0, trunc=1e-9,
                    wait0=None):
    """Estimate V^t(0, start) with ``n_paths`` independent paths.

    Returns a dict with the sample mean, its standard error, the 95% confidence interval, the
    number of simulated inspections and an upper bound on the truncation error.
    """
    P = np.asarray(P, float)
    r = np.asarray(r, float)
    t = np.clip(np.asarray(t, float), 0.0, psi)
    wait0 = (t > 0) if wait0 is None else np.asarray(wait0, bool)
    beta = q / r
    cumP = np.cumsum(P, axis=1)
    cumP[:, -1] = 1.0
    rng = np.random.default_rng(seed)
    n_steps = int(np.ceil(np.log(trunc) / np.log(lam)))
    x = np.zeros(n_paths)
    env = np.full(n_paths, int(start))
    cost = np.zeros(n_paths)
    disc = 1.0
    for _ in range(n_steps):
        repl = np.where(x == 0.0, ~wait0[env], x >= t[env])
        cost += disc * c1 * repl
        u = rng.random(n_paths)
        newenv = (u[:, None] > cumP[env]).sum(axis=1)
        Y = rng.standard_exponential(n_paths) / beta[env]
        xn = np.where(repl, 0.0, x + Y)
        disc *= lam
        failed = (~repl) & (xn >= psi)
        cost += disc * c2 * failed
        xn[failed] = 0.0
        x, env = xn, newenv
    mean = cost.mean()
    se = cost.std(ddof=1) / np.sqrt(n_paths)
    return dict(mean=float(mean), se=float(se), lo=float(mean - 1.96 * se), hi=float(mean + 1.96 * se),
                n_paths=int(n_paths), n_steps=n_steps, trunc_bound=float(disc * max(c1, c2) / (1 - lam)))
