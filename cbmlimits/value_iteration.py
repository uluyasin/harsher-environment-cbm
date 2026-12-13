"""Value iteration on a uniform grid (the benchmark method of Section 8).

The optimality equation (1) of the paper is iterated on the grid x_k = k psi / N, k = 0..N.
Between grid points V(., j) is replaced by its piecewise-linear interpolant, and the integral
against the exponential density of the degradation increment is computed exactly for this
interpolant.  V[:, N] stores the left limit of V at psi.  The control limit of state i is
obtained by linear interpolation of D_i = W_i - R_i between the two grid points around its
zero crossing.
"""
import numpy as np
from scipy.signal import lfilter


def value_iteration(P, r, q, lam, c1, c2, psi, N=20000, tol=1e-12, maxit=500000):
    """Iterate the Bellman operator until the sup-norm change is below ``tol``.

    Returns a dict with the control limits ``xi``, ``R``, ``V0`` = V(0, .), the grid ``x``,
    the value function ``V`` and replacement advantage ``D`` on the grid (shape m x (N+1)),
    and the number of iterations ``iters``.
    """
    P = np.asarray(P, float)
    r = np.asarray(r, float)
    m = len(r)
    beta = q / r
    h = psi / N
    x = np.linspace(0.0, psi, N + 1)
    e = np.exp(-beta * h)
    w1 = (-h * e + (1 - e) / beta) / h
    V = np.zeros((m, N + 1))
    for it in range(maxit):
        V0 = V[:, 0].copy()
        R = c1 + lam * P @ V0
        U = P @ V
        tail = P @ (c2 + V0)
        W = np.empty_like(V)
        for i in range(m):
            w_int = U[i, :-1] * (1 - e[i]) + (U[i, 1:] - U[i, :-1]) * w1[i]
            y, _ = lfilter([1.0], [1.0, -e[i]], w_int[::-1], zi=[e[i] * tail[i]])
            G = np.concatenate([y[::-1], [tail[i]]])
            W[i] = lam * G
        Vn = np.minimum(W, R[:, None])
        diff = np.max(np.abs(Vn - V))
        V = Vn
        if diff < tol:
            break
    D = W - R[:, None]
    xi = np.empty(m)
    for i in range(m):
        pos = np.where(D[i] >= 0)[0]
        if len(pos) == 0:
            xi[i] = psi
        elif pos[0] == 0:
            xi[i] = 0.0
        else:
            k = pos[0]
            xi[i] = x[k - 1] + h * (-D[i, k - 1]) / (D[i, k] - D[i, k - 1])
    return dict(xi=xi, R=R, V0=V[:, 0], x=x, V=V, D=D, iters=it + 1)
