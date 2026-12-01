"""Bounds on the control limits and related closed-form quantities (Section 4 of the paper).

All bounds are values of the one-step look-ahead limit

    ell_i(k) = psi - (r_i / q) ln(1 + a / k),    a = lam c2 - c1,

at a renewal cost k: x >= ell_i(k) holds if and only if the probability
exp(-(q / r_i)(psi - x)) that the unit fails before the next inspection is at least the
critical ratio k / (k + a).  Theorem 1 and Corollary 1 give

    nu(i) <= xi_L(i)^+ <= xi(i) <= xi_U(i)^+ <= mu(i)^+,

with nu(i) = ell_i((1 - lam) c1), xi_L(i) = ell_i(kappa_i), xi_U(i) = ell_i(kappa_bar_i) and
mu(i) = ell_i(c1), where kappa_bar_i = c1 - lam p_ii omega_i and omega = -min(D(0), 0).
"""
import numpy as np


def lookahead_limit(r, q, psi, a, k):
    """One-step look-ahead limit ell_i(k) = psi - (r_i/q) ln(1 + a/k) (vectorized in r and k)."""
    r = np.asarray(r, float)
    return psi - (r / q) * np.log1p(a / np.asarray(k, float))


def critical_ratio(k, a):
    """Failure risk k / (k + a) at which a unit with renewal cost k is replaced."""
    return k / (k + a)


def failure_probability(x, r, q, psi):
    """Probability exp(-(q/r)(psi - x)) that a unit at degradation x fails before the next inspection."""
    return np.exp(-(q / np.asarray(r, float)) * (psi - np.asarray(x, float)))


def structural_quantities(P, r, q, lam, c1, c2, psi, sol):
    """Bounds of Theorem 1 and Corollary 1 for a solution ``sol`` of ``solve_exact``.

    Returns a dict with omega, kappa, kappa_bar and the limits nu, xi_L, xi_U, mu (not clipped
    at zero; the bounds of Theorem 1 are their positive parts).
    """
    P = np.asarray(P, float)
    r = np.asarray(r, float)
    a = lam * c2 - c1
    omega = np.maximum(-np.asarray(sol["D0"], float), 0.0)
    kappa = np.asarray(sol["kappa"], float)
    kappa_bar = c1 - lam * np.diag(P) * omega
    return dict(a=a, omega=omega, kappa=kappa, kappa_bar=kappa_bar,
                nu=lookahead_limit(r, q, psi, a, np.full(r.size, (1 - lam) * c1)),
                xi_L=lookahead_limit(r, q, psi, a, kappa),
                xi_U=lookahead_limit(r, q, psi, a, kappa_bar),
                mu=lookahead_limit(r, q, psi, a, np.full(r.size, c1)))


def rho_star(lam, c1, c2):
    """rho* = ln[lam (c2 - c1) / ((1 - lam) c1)] / ln[lam c2 / c1] of Corollary 2 (rate separation)."""
    return np.log(lam * (c2 - c1) / ((1 - lam) * c1)) / np.log(lam * c2 / c1)


def rate_bound_c1(q, psi, lam, c1, c2):
    """Right-hand side of condition (C1) of Theorem 2: r < q psi / ln[lam (c2 - c1) / ((1 - lam) c1)]."""
    return q * psi / np.log(lam * (c2 - c1) / ((1 - lam) * c1))


def rate_bound_c2(q, psi, lam, c1, c2):
    """Right-hand side of condition (C2) of Theorem 2: r_3 >= q psi / ln[lam c2 / c1]."""
    return q * psi / np.log(lam * c2 / c1)
