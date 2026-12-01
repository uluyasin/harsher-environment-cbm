"""Reproduce all numerical results of the paper.

Runs the scripts in scripts/ in order, each in its own Python process, and collects every
reproduced number, next to the value printed in the paper, in results/paper_numbers.csv.

Usage:
    python reproduce_all.py                    # everything (about 6 CPU hours; see README)
    python reproduce_all.py --jobs 16          # number of worker processes for the parallel steps
    python reproduce_all.py --skip-timing      # skip the run-time benchmarks (scripts/11)
    python reproduce_all.py --only 01 03       # selected steps
    python reproduce_all.py --collect-only     # only rebuild results/paper_numbers.csv
"""
import argparse
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

STEPS = [  # (script, accepts --jobs)
    ("00_generate_instances.py", False),
    ("01_example1.py", False),
    ("02_storm_sensitivity.py", False),
    ("03_figure1.py", False),
    ("04_random_instances.py", True),
    ("05_two_state_search.py", True),
    ("06_policy_penalties.py", True),
    ("07_table2.py", False),
    ("08_validation.py", True),
    ("09_inspection_rate.py", False),
    ("10_figure3.py", False),
    ("11_computation.py", False),
    ("12_figure2.py", False),
]


def collect():
    import pandas as pd
    files = sorted(glob.glob(os.path.join(ROOT, "results", "*", "paper_numbers*.csv")))
    frames = []
    for f in files:
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        d.insert(0, "file", os.path.relpath(f, ROOT).replace(os.sep, "/"))
        frames.append(d)
    if not frames:
        print("no results found")
        return 1
    allr = pd.concat(frames, ignore_index=True)
    allr.to_csv(os.path.join(ROOT, "results", "paper_numbers.csv"), index=False)
    counts = allr.status.value_counts().to_dict()
    print(f"\nresults/paper_numbers.csv: {len(allr)} numbers; " +
          ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    bad = allr[allr.status == "MISMATCH"]
    for r in bad.itertuples():
        print(f"  MISMATCH  {r.where}: {r.quantity}: reproduced {r.reproduced}, paper {r.paper}")
    return 0 if bad.empty else 2


def main():
    ap = argparse.ArgumentParser(description="Reproduce all numerical results of the paper.")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="worker processes for the parallel steps")
    ap.add_argument("--skip-timing", action="store_true", help="skip the run-time benchmarks (scripts/11)")
    ap.add_argument("--pin-cpu", type=int, default=None, help="logical processor for the timed runs of scripts/11")
    ap.add_argument("--only", nargs="*", default=None, help="run only these steps (e.g. 01 03)")
    ap.add_argument("--collect-only", action="store_true", help="only rebuild results/paper_numbers.csv")
    args = ap.parse_args()
    if not args.collect_only:
        for script, parallel in STEPS:
            step = script[:2]
            if args.only and step not in args.only:
                continue
            if args.skip_timing and step == "11":
                continue
            cmd = [sys.executable, os.path.join(ROOT, "scripts", script)]
            if parallel:
                cmd += ["--jobs", str(args.jobs)]
            if step == "11" and args.pin_cpu is not None:
                cmd += ["--pin-cpu", str(args.pin_cpu)]
            print(f"\n=== {script} ===", flush=True)
            t0 = time.time()
            subprocess.run(cmd, check=True, cwd=ROOT)
            print(f"=== {script} finished in {time.time() - t0:.0f} s ===", flush=True)
    return collect()


if __name__ == "__main__":
    sys.exit(main())
