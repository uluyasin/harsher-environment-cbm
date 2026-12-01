"""Adversarial search for a two-state violation of monotonicity (Section 8.2).

96 Nelder-Mead searches (48 random starts, each for two objectives) maximize xi(2) - xi(1), or
(xi(2) - xi(1)) / (r2/r1 - 1), over (q12, q21, q, r2/r1, alpha, c2) with r1 = c1 = psi = 1 and
P = I + Q/q (monotone).  Each search uses at most 250 objective evaluations; a positive value
would be a violation.

Outputs (results/two_state/): nelder_mead_searches.csv, paper_numbers.csv
Usage: python scripts/05_two_state_search.py [--jobs N]
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse

import pandas as pd

from cbmlimits import paths
from cbmlimits.parallel import default_jobs, run_tasks
from cbmlimits.report import NumberReport
from cbmlimits.tasks import two_state_search


def main(argv=None):
    ap = argparse.ArgumentParser(description="Nelder-Mead searches over two-state instances.")
    ap.add_argument("--jobs", type=int, default=default_jobs(), help="worker processes (default: all CPUs)")
    args = ap.parse_args(argv)
    out = paths.results_dir("two_state")
    jobs = [(s, scaled) for scaled in (False, True) for s in range(48)]
    res = run_tasks(two_state_search, jobs, jobs=args.jobs, label="Nelder-Mead searches", every=24)
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(out, "nelder_mead_searches.csv"), index=False)

    rep = NumberReport("Two-state searches (Section 8.2)")
    S = "Section 8.2"
    rep.add(S, "Nelder-Mead searches", len(df), "96", ",d")
    for scaled, label, ptxt in ((False, "xi(2) - xi(1)", "-1.2e-11"), (True, "(xi(2) - xi(1)) / (r2/r1 - 1)", "-2.7e-10")):
        g = df[df.scaled == scaled]
        b = g.loc[g.best.idxmax()]
        rep.add(S, f"largest value of {label} found", b.best, ptxt, ".1e")
        rep.add(S, f"control limits at that point (xi(1), xi(2))", (b.xi1, b.xi2), None,
                lambda v: f"({v[0]:.12g}, {v[1]:.12g})", check="info")
    rep.add(S, "no search found a violation (all values <= 0)", bool((df.best <= 0).all()), "true", check="true")
    rep.write(os.path.join(out, "paper_numbers.csv"))
    rep.show()


if __name__ == "__main__":
    main()
