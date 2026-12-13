"""Independent checks of the exact algorithm and of the policy evaluation (Section 8.1).

(1) Value iteration on a uniform grid of N = 20,000 points versus the exact algorithm for
    Example 1 (r2 = 1, 1.05, 1.1) and the two eight-state benchmarks of Ulukus et al. (2012)
    (their Examples 1 and 3).
(2) Monte Carlo: 1e5 simulated paths per estimate, five policies (optimal, best monotone,
    isotonic projection, myopic, a random control-limit vector), two instances (Example 1 with
    r = (1, 1.05, 20), and the four-state random instance with 0.85 <= lam <= 0.97 whose best
    monotone policy has the largest relative cost increase) and all starting states: 35 estimates
    with 95% confidence intervals, compared with the exact costs of Proposition 4.
    Requires results/random/solutions.csv and results/random/monotone_penalty.csv.

Outputs (results/validation/): value_iteration_check.csv, monte_carlo.csv, paper_numbers.csv
Usage: python scripts/08_validation.py [--jobs N] [--grid 20000] [--paths 100000]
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
from cbmlimits.instances import example1, read_random_instances, ulukus2012_example1, ulukus2012_example3
from cbmlimits.parallel import default_jobs, run_tasks
from cbmlimits.paths import unvec
from cbmlimits.policy import myopic_limits
from cbmlimits.report import NumberReport
from cbmlimits.tasks import monte_carlo_task
from cbmlimits.value_iteration import value_iteration


def vi_check(grid):
    rows = []
    for inst in (example1(1.0), example1(1.05), example1(1.1), ulukus2012_example1(), ulukus2012_example3()):
        e = solve_exact(*inst.args)
        v = value_iteration(*inst.args, N=grid, tol=1e-12)
        rows.append(dict(instance=inst.name, m=inst.m, grid=grid, max_abs_xi_error=float(np.max(np.abs(v["xi"] - e["xi"]))),
                         max_rel_V0_error=float(np.max(np.abs(v["V0"] - e["V0"]) / np.abs(e["V0"]))),
                         xi_exact=";".join(f"{x:.10f}" for x in e["xi"]), xi_vi=";".join(f"{x:.10f}" for x in v["xi"])))
        print(f"  {inst.name}: max |xi_VI - xi| = {rows[-1]['max_abs_xi_error']:.1e}", flush=True)
    return pd.DataFrame(rows)


def monte_carlo_jobs(n_paths):
    mono = pd.read_csv(os.path.join(paths.results_dir("random"), "monotone_penalty.csv"))
    sol = pd.read_csv(os.path.join(paths.results_dir("random"), "solutions.csv")).set_index("seed")
    # instance A: Example 1 with r = (1, 1.05, 20)
    instA = example1(1.05)
    eA = solve_exact(*instA.args)
    rowA = mono[mono.label == "Example 1, r2 = 1.05"].iloc[0]
    P, r, q, lam, c1, c2, psi = instA.args
    A = dict(label="Example 1, r = (1, 1.05, 20)", P=P, r=r, q=q, lam=lam, c1=c1, c2=c2, psi=psi, xi=eA["xi"],
             t_mono=unvec(rowA.t_mono), wait0_mono=[bool(int(v)) for v in str(rowA.wait0_mono).split(";")],
             t_iso=unvec(rowA.t_iso), t_myopic=np.clip(myopic_limits(r, q, lam, c1, c2, psi), 0, psi))
    # instance B: four-state random instance, 0.85 <= lam <= 0.97, largest penalty of the best monotone policy
    cand = mono[(mono.kind == "random") & (mono.m == 4) & (mono.lam >= 0.85) & (mono.lam <= 0.97)]
    rowB = cand.loc[cand.rel_penalty.idxmax()]
    seedB = int(rowB.seed)
    rec = [o for o in read_random_instances(paths.RANDOM_INSTANCES) if o["seed"] == seedB][0]
    B = dict(label=f"random instance, seed {seedB}", P=rec["P"], r=rec["r"], q=rec["q"], lam=rec["lam"],
             c1=rec["c1"], c2=rec["c2"], psi=rec["psi"], xi=unvec(sol.loc[seedB, "xi"]), t_mono=unvec(rowB.t_mono),
             wait0_mono=[bool(int(v)) for v in str(rowB.wait0_mono).split(";")], t_iso=unvec(rowB.t_iso),
             t_myopic=unvec(sol.loc[seedB, "t_myopic"]))
    rng = np.random.default_rng(20261201)
    jobs = []
    for inst in (A, B):
        m = len(inst["r"])
        t_rand = rng.uniform(0, inst["psi"], m)
        policies = {"optimal": (inst["xi"], None), "best monotone": (inst["t_mono"], inst["wait0_mono"]),
                    "isotonic projection": (inst["t_iso"], None), "myopic": (inst["t_myopic"], None),
                    "random control limits": (t_rand, None)}
        for pname, (t, w0) in policies.items():
            for j in range(m):
                jobs.append(dict(label=inst["label"], policy=pname, P=inst["P"], r=inst["r"], q=inst["q"],
                                 lam=inst["lam"], c1=inst["c1"], c2=inst["c2"], psi=inst["psi"], t=np.asarray(t, float),
                                 wait0=w0, start=j, seed=int(rng.integers(2 ** 31)), n_paths=n_paths))
    return jobs, seedB


def main(argv=None):
    ap = argparse.ArgumentParser(description="Value-iteration and Monte Carlo checks (Section 8.1).")
    ap.add_argument("--jobs", type=int, default=default_jobs(), help="worker processes (default: all CPUs)")
    ap.add_argument("--grid", type=int, default=20000, help="grid size of value iteration")
    ap.add_argument("--paths", type=int, default=100_000, help="simulated paths per Monte Carlo estimate")
    args = ap.parse_args(argv)
    out = paths.results_dir("validation")
    rep = NumberReport("Validation (Section 8.1)")
    S = "Section 8.1"

    vi = vi_check(args.grid)
    vi.to_csv(os.path.join(out, "value_iteration_check.csv"), index=False)
    rep.add(S, f"value iteration (N = {args.grid:,}) vs exact limits, Example 1 and the two benchmarks: max error",
            vi.max_abs_xi_error.max(), "6.6e-09", ".1e")

    jobs, seedB = monte_carlo_jobs(args.paths)
    res = run_tasks(monte_carlo_task, jobs, jobs=args.jobs, label="Monte Carlo estimates", every=5)
    mc = pd.DataFrame(res)
    mc.to_csv(os.path.join(out, "monte_carlo.csv"), index=False)
    rep.add(S, "Monte Carlo: random instance used (largest best-monotone penalty, m = 4, 0.85 <= lam <= 0.97)",
            seedB, None, "d", check="info")
    rep.add(S, "Monte Carlo: simulated paths per estimate", args.paths, "1e+05", ".0e")
    rep.add(S, "Monte Carlo: estimates (5 policies, 2 instances, all starting states)", len(mc), "35", ",d")
    rep.add(S, "Monte Carlo: 95% confidence intervals containing the exact cost", int(mc.in_ci.sum()), "33", ",d")
    rep.add(S, "Monte Carlo: largest |z| score", float(mc.z.abs().max()), None, ".2f", check="info")
    rep.write(os.path.join(out, "paper_numbers.csv"))
    rep.show()


if __name__ == "__main__":
    main()
