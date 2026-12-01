"""Storm-probability sensitivity of Example 1 (Section 9).

The second row of P is replaced by (0.95 - p23, 0.05, p23) for p23 = 0.05, 0.10, ..., 0.30, with
r = (1, 1, 20).  For every p23 the script computes the control limits of the calm and unsettled
states and the break-even rate r2* (bisection on [1, 3], 45 halvings): the reversal
xi(2) > xi(1) persists for r = (1, r2, 20) with r2 < r2*.

Outputs (results/example1/): storm_sensitivity.csv, paper_numbers_storm.csv
Usage: python scripts/02_storm_sensitivity.py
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
from cbmlimits.exact import solve_exact_robust
from cbmlimits.instances import P_EXAMPLE1, example1
from cbmlimits.report import NumberReport


def solve(p23, r2):
    P = P_EXAMPLE1.copy()
    P[1] = [0.95 - p23, 0.05, p23]
    return solve_exact_robust(*example1(r2, P=P).args)


def break_even(p23, lo=1.0, hi=3.0, halvings=45):
    def gap(r2):
        xi = solve(p23, r2)["xi"]
        return xi[1] - xi[0]

    assert gap(lo) > 0 > gap(hi)
    for _ in range(halvings):
        mid = 0.5 * (lo + hi)
        if gap(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main(argv=None):
    argparse.ArgumentParser(description="Storm-probability sensitivity of Example 1.").parse_args(argv)
    out = paths.results_dir("example1")
    rows = []
    for p23 in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        o = solve(p23, 1.0)
        rb = break_even(p23)
        rows.append(dict(p23=p23, xi1=o["xi"][0], xi2=o["xi"][1], kappa1=o["kappa"][0], kappa2=o["kappa"][1],
                         fixed_point_residual=o["resid"], r2_break_even=rb, xi_gap=o["xi"][1] - o["xi"][0]))
        print(f"p23 = {p23:.2f}: xi(1) = {o['xi'][0]:.4f}, xi(2) = {o['xi'][1]:.4f}, r2* = {rb:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "storm_sensitivity.csv"), index=False)

    rep = NumberReport("Storm-probability sensitivity (Section 9)")
    S9 = "Section 9"
    rep.add(S9, "xi(2) for p23 = 0.05", df.xi2.iloc[0], "0.626", ".3f")
    rep.add(S9, "xi(2) for p23 = 0.30", df.xi2.iloc[-1], "0.692", ".3f")
    rep.add(S9, "xi(2) increases with p23", bool(np.all(np.diff(df.xi2) > 0)), "true", check="true")
    rep.add(S9, "range of xi(1) over p23 ('stays near 0.604')", (df.xi1.min(), df.xi1.max()), "near 0.604",
            lambda v: f"{v[0]:.4f}-{v[1]:.4f}", check="info")
    rep.add(S9, "break-even r2* - 1 for p23 = 0.05", df.r2_break_even.iloc[0] - 1, "5.8%", ".1%")
    rep.add(S9, "break-even r2* - 1 for p23 = 0.30", df.r2_break_even.iloc[-1] - 1, "29.5%", ".1%")
    rep.add(S9, "break-even r2* for p23 = 0.20 (Example 1)", df.r2_break_even.iloc[3], "1.2078", ".4f")
    slope = np.polyfit(df.p23 * 100, (df.r2_break_even - 1) * 100, 1)[0]
    rep.add(S9, "percent of extra speed offset per percentage point of storm probability", slope, "about 1",
            ".2f", check="info")
    rep.write(os.path.join(out, "paper_numbers_storm.csv"))
    rep.show()


if __name__ == "__main__":
    main()
