"""Generate the input data of the numerical study (Section 8.1).

data/random_instances.csv   the 7,556 random instances, drawn with numpy.random.default_rng(seed)
                            for the seeds 0-7599 (six blocks of (m, rate regime), see
                            cbmlimits.instances.SEED_BLOCKS); the 44 draws with lam*c2 <= c1
                            violate Assumption 1 and are discarded.  r and P (row by row) are
                            stored as ';'-separated values with full double precision.
data/named_instances.csv    Example 1 of the paper and Examples 1, 3, 4 of Ulukus et al. (2012),
                            for reference (the scripts take these instances from cbmlimits.instances).

If data/random_instances.csv exists, the regenerated instances are compared with it and the
file is left unchanged (use --overwrite to rewrite it).

Usage: python scripts/00_generate_instances.py [--overwrite]
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse

import numpy as np
import pandas as pd

from cbmlimits import instances as ci
from cbmlimits import paths
from cbmlimits.report import NumberReport


def named_instances_frame():
    def mat(A):
        return ";".join(f"{v:.12g}" for v in np.round(np.asarray(A, float), 12).ravel())

    rows = []
    ex = ci.example1(1.0)
    rows.append(dict(name="Example 1 (this paper)", m=3, q="10", lam="0.95", alpha="10/19", c1="1", c2="10",
                     psi="1", r="1;r2;20 (r2 = 1, 1.05 or 1.1)", P=mat(ex.P), Q=mat(ex.generator)))
    for inst, nm, alpha in ((ci.ulukus2012_example1(), "Ulukus et al. (2012), Example 1 (monotone benchmark)",
                             "10(1-0.99)/0.99"),
                            (ci.ulukus2012_example3(), "Ulukus et al. (2012), Example 3 (non-monotone benchmark)",
                             "10(1-0.9)/0.9")):
        rows.append(dict(name=nm, m=8, q="10", lam=f"{inst.lam:g}", alpha=alpha, c1=f"{inst.c1:g}",
                         c2=f"{inst.c2:g}", psi="1", r=";".join(f"{v:g}" for v in inst.r), P=mat(inst.P),
                         Q=mat(inst.generator)))
    e4 = ci.ulukus2012_example4()
    rows.append(dict(name="Ulukus et al. (2012), Example 4 (inspection rate q varies)", m=3, q="varies",
                     lam="q/(q+alpha)", alpha="0.5/0.95", c1="3 (also 1 in Section 8.4)",
                     c2="10 (also 1.1 in Section 8.4)", psi="1", r=";".join(f"{v:g}" for v in e4["r"]),
                     P="I+Q/q", Q=";".join(f"{v:g}" for v in e4["Q"].ravel())))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate data/random_instances.csv and data/named_instances.csv.")
    ap.add_argument("--overwrite", action="store_true", help="rewrite data/random_instances.csv if it exists")
    args = ap.parse_args(argv)
    os.makedirs(paths.DATA, exist_ok=True)

    draws = ci.generate_random_instances()
    feasible = [d for d in draws if d["feasible"]]
    df = ci.instances_to_frame(feasible).astype(str)
    path = paths.RANDOM_INSTANCES
    if os.path.exists(path) and not args.overwrite:
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        same = old.shape == df.shape and bool((old.values == df.values).all())
        print(f"{os.path.relpath(path, paths.ROOT)} exists; regenerated instances identical: {same}")
        if not same:
            print("  the stored file differs from the regenerated instances; the stored file is used by the "
                  "other scripts (run with --overwrite to replace it)")
    else:
        df.to_csv(path, index=False)
        print(f"written {os.path.relpath(path, paths.ROOT)} ({len(df)} instances)")
    named_instances_frame().to_csv(os.path.join(paths.DATA, "named_instances.csv"), index=False)

    rep = NumberReport("Random instances (Section 8.1, Table 2)")
    rep.add("Section 8.1", "random draws", len(draws), "7,600", ",d")
    rep.add("Section 8.1", "draws discarded because lam c2 <= c1", len(draws) - len(feasible), "44", ",d")
    rep.add("Section 8.1", "instances", len(feasible), "7,556", ",d")
    for m, ptxt in ((2, "2,970"), (3, "2,990"), (4, "1,596")):
        rep.add("Section 8.1", f"instances with m = {m}", sum(d["m"] == m for d in feasible), ptxt, ",d")
    paper_counts = {(2, "close"): "1,485", (2, "wide"): "1,485", (3, "close"): "1,496", (3, "wide"): "1,494",
                    (4, "close"): "799", (4, "wide"): "797"}
    for m, regime, first, n in ci.SEED_BLOCKS:
        cnt = sum(d["m"] == m and d["rate_regime"] == regime for d in feasible)
        rep.add("Table 2", f"instances, m = {m}, {regime} rates (seeds {first}-{first + n - 1})", cnt,
                paper_counts[(m, regime)], ",d")
    rep.write(os.path.join(paths.results_dir("instances"), "paper_numbers.csv"))
    rep.show()


if __name__ == "__main__":
    main()
