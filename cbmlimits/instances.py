"""Problem instances used in the paper.

* Example 1 of the paper (three environment states: calm, unsettled, storm).
* Examples 1, 3 and 4 of Ulukus, Kharoufeh and Maillart (2012), "Optimal replacement policies
  under environment-driven degradation", Probability in the Engineering and Informational
  Sciences 26(3), 405-424 (data as printed there).
* The random instances of Section 8.1, generated from integer seeds.
"""
import numpy as np
import pandas as pd

from .model import Instance

# ----------------------------------------------------------------------------------------------
# Example 1 of the paper
# ----------------------------------------------------------------------------------------------
P_EXAMPLE1 = np.array([[0.90, 0.10, 0.00],
                       [0.75, 0.05, 0.20],
                       [0.40, 0.30, 0.30]])


def example1(r2=1.0, r=None, P=None, name=None):
    """Example 1: q = 10, lam = 0.95 (alpha = 10/19), c1 = 1, c2 = 10, psi = 1, r = (1, r2, 20)."""
    r = np.array([1.0, r2, 20.0]) if r is None else np.asarray(r, float)
    P = P_EXAMPLE1 if P is None else np.asarray(P, float)
    if name is None:
        name = "Example 1, r = (" + ", ".join(f"{v:g}" for v in r) + ")"
    return Instance(P, r, q=10.0, lam=0.95, c1=1.0, c2=10.0, psi=1.0, name=name)


# ----------------------------------------------------------------------------------------------
# Ulukus, Kharoufeh and Maillart (2012)
# ----------------------------------------------------------------------------------------------
def ulukus2012_generators():
    """Generators Q of Examples 1 (monotone) and 3 (non-monotone) of Ulukus et al. (2012), m = 8."""
    Q1 = np.zeros((8, 8))
    Q1[0, 0], Q1[0, 1] = -5, 5
    for i in range(1, 7):
        Q1[i, i - 1], Q1[i, i], Q1[i, i + 1] = 2.5, -5, 2.5
    Q1[7, 6], Q1[7, 7] = 5, -5
    Q3 = np.zeros((8, 8))
    for i in range(5):
        Q3[i, i] = -6
        Q3[i, i + 1] = 3
        Q3[i, i + 2] = 2
        Q3[i, i + 3] = 1
    Q3[5, 5], Q3[5, 6] = -9.9, 9.9
    Q3[6, 6], Q3[6, 7] = -9.9, 9.9
    Q3[7, 7], Q3[7, 0] = -9.9, 9.9
    return Q1, Q3


def ulukus2012_example1():
    """Eight-state benchmark with a monotone environment: q = 10, lam = 0.99, c1 = 3, c2 = 10, r = 0.5 (1..8)."""
    Q1, _ = ulukus2012_generators()
    return Instance(np.eye(8) + Q1 / 10, 0.5 * np.arange(1, 9), q=10.0, lam=0.99, c1=3.0, c2=10.0,
                    psi=1.0, name="Ulukus et al. (2012), Example 1")


def ulukus2012_example3():
    """Eight-state benchmark with a non-monotone environment: q = 10, lam = 0.90, c1 = 5, c2 = 20, r = 0.1 (1..8)."""
    _, Q3 = ulukus2012_generators()
    return Instance(np.eye(8) + Q3 / 10, 0.1 * np.arange(1, 9), q=10.0, lam=0.90, c1=5.0, c2=20.0,
                    psi=1.0, name="Ulukus et al. (2012), Example 3")


def ulukus2012_example4():
    """Generator, rates and discount rate of Example 4 of Ulukus et al. (2012).

    The inspection rate q varies; lam = q / (q + alpha) with alpha = 0.5 / 0.95 (lam = 0.95 at
    q = 10).  The costs there are c1 = 3 and c2 = 10; Section 8.4 of the paper also uses
    c1 = 1 and c2 = 1.1.
    """
    Q4 = np.array([[-6.0, 1.0, 5.0], [3.0, -7.0, 4.0], [2.0, 6.0, -8.0]])
    return dict(Q=Q4, r=np.array([1.0, 1.5, 2.0]), alpha=0.5 / 0.95, c1=3.0, c2=10.0, psi=1.0)


# ----------------------------------------------------------------------------------------------
# random instances (Section 8.1)
# ----------------------------------------------------------------------------------------------
# (m, rate regime, first seed, number of seeds); seeds 0, ..., 7599
SEED_BLOCKS = [(2, "close", 0, 1500), (2, "wide", 1500, 1500),
               (3, "close", 3000, 1500), (3, "wide", 4500, 1500),
               (4, "close", 6000, 800), (4, "wide", 6800, 800)]


def random_monotone_P(rng, m):
    """Random monotone transition matrix: Dirichlet rows mixed with a random diagonal, row tail sums sorted across rows."""
    rows = rng.dirichlet(np.full(m, 0.6), size=m)
    rows = 0.5 * rows + 0.5 * np.diag(rng.uniform(0, 1, m)) + 1e-12
    rows = rows / rows.sum(1, keepdims=True)
    tails = np.cumsum(rows[:, ::-1], axis=1)[:, ::-1]
    tails = np.sort(tails, axis=0)
    tails[:, 0] = 1.0
    P = tails - np.concatenate([tails[:, 1:], np.zeros((m, 1))], axis=1)
    P = np.clip(P, 0, None)
    P = P / P.sum(1, keepdims=True)
    return P


def draw_random_instance(seed, m, regime):
    """Draw one random instance with numpy.random.default_rng(seed) (design of Section 8.1).

    m = 2:  q12, q21 log-uniform on [0.05, 10], q = (q12 + q21) U with ln U uniform on [0, ln 20],
            P = I + Q/q (monotone);
    m >= 3: P = random_monotone_P(rng, m), q log-uniform on [2, 100].
    r_1 log-uniform on [0.05, 5]; r_{i+1}/r_i - 1 log-uniform on [1e-3, 0.5] ('close') or
    [1e-3, 20] ('wide'); alpha log-uniform on [0.01, 3], lam = q/(q + alpha); c1 = 1;
    c2 log-uniform on [1.2, 200]; psi = 1.

    Returns a dict with the instance data and ``feasible`` = (lam c2 > c1).
    """
    rng = np.random.default_rng(seed)
    if m == 2:
        q12, q21 = np.exp(rng.uniform(np.log(0.05), np.log(10), 2))
        q = (q12 + q21) * np.exp(rng.uniform(0, np.log(20)))
        Q = np.array([[-q12, q12], [q21, -q21]])
        P = np.eye(2) + Q / q
    else:
        P = random_monotone_P(rng, m)
        q = float(np.exp(rng.uniform(np.log(2), np.log(100))))
    r1 = float(np.exp(rng.uniform(np.log(0.05), np.log(5))))
    if regime == "close":
        ratios = 1 + np.exp(rng.uniform(np.log(1e-3), np.log(0.5), m - 1))
    else:
        ratios = 1 + np.exp(rng.uniform(np.log(1e-3), np.log(20), m - 1))
    r = r1 * np.concatenate([[1.0], np.cumprod(ratios)])
    alpha = float(np.exp(rng.uniform(np.log(0.01), np.log(3))))
    lam = q / (q + alpha)
    c1 = 1.0
    c2 = float(np.exp(rng.uniform(np.log(1.2), np.log(200))))
    psi = 1.0
    return dict(seed=int(seed), m=int(m), rate_regime=regime, q=float(q), alpha=alpha, lam=float(lam),
                c1=c1, c2=c2, psi=psi, r=r, P=P, feasible=bool(lam * c2 > c1))


def generate_random_instances():
    """All 7,600 draws of SEED_BLOCKS (feasible and infeasible) in seed order."""
    out = []
    for m, regime, first, n in SEED_BLOCKS:
        for seed in range(first, first + n):
            out.append(draw_random_instance(seed, m, regime))
    return out


def _vec_to_str(v):
    return ";".join(repr(float(x)) for x in np.ravel(v))


def instances_to_frame(records):
    """DataFrame with one row per instance; r and P (row by row) are ';'-separated, full precision."""
    rows = []
    for o in records:
        rows.append(dict(seed=o["seed"], m=o["m"], rate_regime=o["rate_regime"], q=repr(float(o["q"])),
                         alpha=repr(float(o["alpha"])), lam=repr(float(o["lam"])), c1=repr(float(o["c1"])),
                         c2=repr(float(o["c2"])), psi=repr(float(o["psi"])), r=_vec_to_str(o["r"]),
                         P=_vec_to_str(o["P"])))
    return pd.DataFrame(rows)


def read_random_instances(path):
    """Read data/random_instances.csv; returns a list of dicts with numpy arrays r and P."""
    df = pd.read_csv(path, dtype=str)
    out = []
    for row in df.itertuples(index=False):
        m = int(row.m)
        out.append(dict(seed=int(row.seed), m=m, rate_regime=row.rate_regime, q=float(row.q),
                        alpha=float(row.alpha), lam=float(row.lam), c1=float(row.c1), c2=float(row.c2),
                        psi=float(row.psi), r=np.array([float(v) for v in row.r.split(";")]),
                        P=np.array([float(v) for v in row.P.split(";")]).reshape(m, m)))
    return out


def as_instance(rec):
    """Instance object for a record of ``read_random_instances``."""
    return Instance(rec["P"], rec["r"], rec["q"], rec["lam"], rec["c1"], rec["c2"], rec["psi"],
                    name=f"random instance, seed {rec['seed']}")
