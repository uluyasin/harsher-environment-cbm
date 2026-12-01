"""The role of inspection frequency (Section 8.4, data of Figure 3).

The generator Q, the rates r, the continuous-time discount rate alpha, the costs and psi are
fixed while the inspection rate q varies over 24 log-spaced values in [10, 3000];
P = I + Q/q and lam = q/(q + alpha).  Three cases:
  * Example 1 with r = (1, 1, 20) and with r = (1, 1.05, 20)  (Q = 10 (P - I), alpha = 10/19);
  * the eight-state benchmark of Ulukus et al. (2012) with a non-monotone environment (their
    Example 3; alpha = 10 (1 - 0.9)/0.9).
Also: the optimal cost V_q(0, 1) for the environment and rates of Example 4 of Ulukus et al.
(2012) with c1 = 1 and c2 = 1.1, for q = 8, 50 and 1000.

Outputs (results/inspection_rate/): sweeps.csv, example4_costs.csv, paper_numbers.csv
Usage: python scripts/09_inspection_rate.py
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse

import numpy as np
import pandas as pd

from cbmlimits import paths
from cbmlimits.exact import solve_exact
from cbmlimits.instances import P_EXAMPLE1, ulukus2012_example4, ulukus2012_generators
from cbmlimits.report import NumberReport

Q_GRID = np.unique(np.round(np.logspace(1, np.log10(3000), 24), 2))


def sweep(case, Q, r, alpha, c1, c2, psi):
    rows = []
    r = np.asarray(r, float)
    for q in Q_GRID:
        lam = q / (q + alpha)
        P = np.eye(len(r)) + Q / q
        e = solve_exact(P, r, q, lam, c1, c2, psi)
        if not (e["success"] and e["resid"] < 1e-9):
            for g in (-0.9, -0.2, -0.99):
                e = solve_exact(P, r, q, lam, c1, c2, psi, d0_guess=np.full(len(r), g * c1))
                if e["success"] and e["resid"] < 1e-9:
                    break
        rows.append(dict(case=case, q=q, lam=lam, max_adjacent_increase=float(np.max(np.diff(e["xi"]))),
                         gap_2_1=float(e["xi"][1] - e["xi"][0]), fixed_point_residual=float(e["resid"]),
                         xi=";".join(f"{x:.10f}" for x in e["xi"])))
    print(f"  {case}: done", flush=True)
    return rows


def restored(df, col):
    """(last q with a positive gap, first q from which the gap is negative)."""
    neg = np.where(df[col].values < 0)[0]
    k = neg[0]
    assert np.all(df[col].values[k:] < 0)
    return df.q.values[k - 1], df.q.values[k]


def main(argv=None):
    argparse.ArgumentParser(description="Inspection-rate sweeps (Section 8.4).").parse_args(argv)
    out = paths.results_dir("inspection_rate")
    Qn = 10 * (P_EXAMPLE1 - np.eye(3))
    alpha1 = 10 * (1 - 0.95) / 0.95
    _, Q3 = ulukus2012_generators()
    rows = []
    rows += sweep("Example 1, r = (1, 1, 20)", Qn, [1, 1, 20.0], alpha1, 1, 10, 1)
    rows += sweep("Example 1, r = (1, 1.05, 20)", Qn, [1, 1.05, 20.0], alpha1, 1, 10, 1)
    rows += sweep("benchmark, non-monotone environment", Q3, np.arange(1, 9) * 0.1, 10 * (1 - 0.9) / 0.9, 5, 20, 1)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "sweeps.csv"), index=False)

    e4 = ulukus2012_example4()
    costs = []
    for q in (8, 50, 1000):
        lam = q / (q + e4["alpha"])
        e = solve_exact(np.eye(3) + e4["Q"] / q, e4["r"], q, lam, 1.0, 1.1, e4["psi"])
        costs.append(dict(q=q, lam=lam, c1=1.0, c2=1.1, V0_state1=float(e["V0"][0]), fixed_point_residual=float(e["resid"])))
    c4 = pd.DataFrame(costs)
    c4.to_csv(os.path.join(out, "example4_costs.csv"), index=False)

    rep = NumberReport("Inspection frequency (Section 8.4)")
    S = "Section 8.4"
    tie = df[df.case == "Example 1, r = (1, 1, 20)"]
    strict = df[df.case == "Example 1, r = (1, 1.05, 20)"]
    bench = df[df.case == "benchmark, non-monotone environment"]
    lo, hi = restored(strict, "gap_2_1")
    rep.add(S, "Example 1, r = (1, 1.05, 20): limits become ordered between q =", lo, "153", ".0f")
    rep.add(S, "... and q =", hi, "196", ".0f")
    lo, hi = restored(bench, "max_adjacent_increase")
    rep.add(S, "eight-state benchmark (non-monotone environment): limits become ordered between q =", lo, "119", ".0f")
    rep.add(S, "... and q =", hi, "153", ".0f")
    rep.add(S, "r1 = r2: the reversal persists over the whole range of q", bool((tie.gap_2_1 > 0).all()), "true",
            check="true")
    qg = tie.q * tie.gap_2_1
    rep.add(S, "r1 = r2: largest value of q [xi_q(2) - xi_q(1)]", qg.max(), "0.84", ".2f")
    rep.add(S, "... attained at q =", tie.q.values[int(np.argmax(qg.values))], "44", ".0f")
    rep.add(S, "r1 = r2: q [xi_q(2) - xi_q(1)] at q = 3000", qg.values[-1], "0.039", ".3f")
    rep.add(S, "largest fixed-point residual in the sweeps", df.fixed_point_residual.max(), "1e-9", ".1e", check="le")
    for q, ptxt in ((8, "2.266"), (50, "2.470"), (1000, "2.414")):
        rep.add(S, f"Example 4 of Ulukus et al. (2012) with c1 = 1, c2 = 1.1: V_q(0,1) for q = {q}",
                c4[c4.q == q].V0_state1.iloc[0], ptxt, ".3f")
    rep.write(os.path.join(out, "paper_numbers.csv"))
    rep.show()


if __name__ == "__main__":
    main()
