"""Model data (Section 3 of the paper).

A unit degrades in a random environment Z with finite state space {1, ..., m}.  The unit is
inspected at the epochs of a Poisson process with rate q, and the environment is observed at
inspections.  Between consecutive inspections the environment moves according to the
transition matrix P and, if the environment is in state i, the cumulative degradation grows by
an exponential amount with rate beta_i = q / r_i, where r_i is the degradation rate in state i.
The unit fails when its degradation reaches the failure level psi.  At an inspection the
decision maker either replaces the unit (cost c1) or keeps it; a failed unit is replaced at
the next inspection at cost c2 > c1.  Costs are discounted by the factor lam = q / (q + alpha)
per inspection interval, where alpha is the continuous-time discount rate.

Assumption 1 of the paper is a := lam * c2 - c1 > 0.
"""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Instance:
    """Data (P, r, q, lam, c1, c2, psi) of one problem instance.

    The solvers of this package take these seven values as positional arguments, in this
    order; ``Instance.args`` returns them as a tuple.
    """

    P: np.ndarray
    r: np.ndarray
    q: float
    lam: float
    c1: float
    c2: float
    psi: float = 1.0
    name: str = ""

    def __post_init__(self):
        P = np.array(self.P, dtype=float)
        r = np.array(self.r, dtype=float).ravel()
        if P.ndim != 2 or P.shape[0] != P.shape[1] or P.shape[0] != r.size:
            raise ValueError("P must be an m x m matrix and r a vector of length m")
        if np.any(P < -1e-12) or np.max(np.abs(P.sum(axis=1) - 1.0)) > 1e-9:
            raise ValueError("P must be a stochastic matrix")
        if np.any(r <= 0):
            raise ValueError("degradation rates must be positive")
        if not (0.0 < self.lam < 1.0):
            raise ValueError("the discount factor lam must lie in (0, 1)")
        object.__setattr__(self, "P", P)
        object.__setattr__(self, "r", r)

    @classmethod
    def from_generator(cls, Q, r, q, alpha, c1, c2, psi=1.0, name=""):
        """Instance with environment generator Q inspected at rate q (P = I + Q/q, lam = q/(q + alpha))."""
        Q = np.asarray(Q, dtype=float)
        if q < np.max(-np.diag(Q)) - 1e-12:
            raise ValueError("the inspection rate q must be at least max_i(-Q_ii)")
        P = np.eye(Q.shape[0]) + Q / q
        return cls(P, r, q, q / (q + alpha), c1, c2, psi, name)

    @property
    def args(self):
        """(P, r, q, lam, c1, c2, psi), the positional arguments of the solvers."""
        return (self.P, self.r, self.q, self.lam, self.c1, self.c2, self.psi)

    @property
    def m(self):
        return self.r.size

    @property
    def a(self):
        """a = lam * c2 - c1 (Assumption 1 requires a > 0)."""
        return self.lam * self.c2 - self.c1

    @property
    def beta(self):
        """Rates beta_i = q / r_i of the exponential degradation increments between inspections."""
        return self.q / self.r

    @property
    def alpha(self):
        """Continuous-time discount rate alpha = q (1 - lam) / lam."""
        return self.q * (1.0 - self.lam) / self.lam

    @property
    def generator(self):
        """Generator Q = q (P - I) of the environment."""
        return self.q * (self.P - np.eye(self.m))

    def replace(self, **changes):
        """Copy of the instance with some fields changed, e.g. ``inst.replace(r=[1, 1, 20])``."""
        return replace(self, **changes)


def tail_sums(P):
    """Matrix T with T[i, k] = sum_{j >= k} p_ij (0-based column index k)."""
    P = np.asarray(P, dtype=float)
    return np.cumsum(P[:, ::-1], axis=1)[:, ::-1]


def is_monotone(P, tol=1e-12):
    """True if P is monotone (stochastically increasing rows): every column of tail_sums(P) is nondecreasing."""
    return bool(np.all(np.diff(tail_sums(P), axis=0) >= -tol))


def is_irreducible(P):
    """True if the directed graph of the positive entries of P is strongly connected."""
    P = np.asarray(P, dtype=float)
    m = P.shape[0]
    A = (P > 0).astype(int) + np.eye(m, dtype=int)
    R = np.linalg.matrix_power(A, m - 1) if m > 1 else A
    return bool(np.all(R > 0))
