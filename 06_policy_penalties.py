"""Cost of monotone control limits (Section 8.3, Table 2, Figure 2(a)).

For the 729 random instances with non-monotone optimal limits (from results/random/solutions.csv)
and for Example 1 with r2 = 1, 1.05, 1.1, the script computes the best nonincreasing control
limits (cbmlimits.policy.best_monotone: several starting points, SLSQP and Nelder-Mead) and the
isotonic projection of the optimal limits, both evaluated exactly with Proposition 4.
Penalties are relative to J(xi) = (1/m) sum_j V(0, j).

This is the most expensive step (about 5 CPU hours); run it with as many --jobs as possible.

Outputs (results/random/): monotone_penalty.csv, paper_numbers_monotone.csv
Usage: python scripts/06_policy_penalties.py [--jobs N]
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, theilslopes

from cbmlimits import paths
from cbmlimits.exact import solve_exact
from cbmlimits.instances import example1, read_random_instances
from cbmlimits.parallel import default_jobs, run_tasks
from cbmlimits.paths import unvec, vec
from cbmlimits.report import NumberReport
from cbmlimits.tasks import best_monotone_task


def build_jobs():
    jobs = []
    for r2 in (1.0, 1.05, 1.1):
        inst = example1(r2)
        sol = solve_exact(*inst.args)
        P, r, q, lam, c1, c2, psi = inst.args
        jobs.append(dict(label=f"Example 1, r2 = {r2:g}", kind="example", seed=-1, bm_seed=0, m=3,
                         rate_regime="", P=P, r=r, q=q, lam=lam, c1=c1, c2=c2, psi=psi, xi=sol["xi"], V0=sol["V0"],
                         max_increase=float(np.max(np.diff(sol["xi"])))))
    sol_df = pd.read_csv(os.path.join(paths.results_dir("random"), "solutions.csv"))
    viol = sol_df[sol_df.violation].set_index("seed")
    for rec in read_random_instances(paths.RANDOM_INSTANCES):
        if rec["seed"] not in viol.index:
            continue
        row = viol.loc[rec["seed"]]
        jobs.append(dict(label=f"seed {rec['seed']}", kind="random", seed=rec["seed"], bm_seed=rec["seed"],
                         m=rec["m"], rate_regime=rec["rate_regime"], P=rec["P"], r=rec["r"], q=rec["q"],
                         lam=rec["lam"], c1=rec["c1"], c2=rec["c2"], psi=rec["psi"], xi=unvec(row.xi),
                         V0=unvec(row.V0), max_increase=float(row.max_increase)))
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser(description="Best monotone control limits for the violating instances.")
    ap.add_argument("--jobs", type=int, default=default_jobs(), help="worker processes (default: all CPUs)")
    args = ap.parse_args(argv)
    out = paths.results_dir("random")
    jobs = build_jobs()
    # slow (four-state) jobs first for a better load balance
    order = sorted(range(len(jobs)), key=lambda k: -jobs[k]["m"])
    res_sorted = run_tasks(best_monotone_task, [jobs[k] for k in order], jobs=args.jobs,
                           label="best monotone control limits", every=50)
    res = [None] * len(jobs)
    for k, o in zip(order, res_sorted):
        res[k] = o

    rows = []
    for job, o in zip(jobs, res):
        rows.append(dict(label=job["label"], kind=job["kind"], seed=job["seed"], m=job["m"],
                         rate_regime=job["rate_regime"], lam=job["lam"], max_increase=job["max_increase"],
                         xi=vec(job["xi"]), J_xi=o["J_xi"], t_mono=vec(o["t_mono"]),
                         wait0_mono=";".join(str(int(v)) for v in o["wait0_mono"]), s=o["s"],
                         limit_policy=o["limit_policy"], J_mono=o["J_mono"], rel_penalty=o["rel_penalty"],
                         worst_state_penalty=o["worst_state_penalty"], t_iso=vec(o["t_iso"]), J_iso=o["J_iso"],
                         iso_rel_penalty=o["iso_rel_penalty"], iso_worst_state_penalty=o["iso_worst_state_penalty"],
                         J_slsqp=o["J_slsqp"], J_nelder_mead=o["J_nelder_mead"],
                         optimizer_rel_disagreement=abs(o["J_slsqp"] - o["J_nelder_mead"]) / o["J_mono"],
                         best_optimizer=o["optimizer"], best_start=o["start"], n_eval=o["n_eval"],
                         time_s=o["time_s"]))
    dm = pd.DataFrame(rows)
    dm.to_csv(os.path.join(out, "monotone_penalty.csv"), index=False)

    dr = dm[dm.kind == "random"]
    ex = dm[dm.kind == "example"].set_index("label")
    rep = NumberReport("Best monotone control limits (Section 8.3)")
    S = "Section 8.3"
    rep.add(S, "instances with non-monotone optimal limits", len(dr), "729", ",d")
    rep.add(S, "largest relative disagreement of the two optimizers", dm.optimizer_rel_disagreement.max(), "2e-12",
            ".1e", check="le")
    rep.add(S, "best monotone policy: median relative cost increase", dr.rel_penalty.median(), "2.9e-06", ".1e")
    rep.add(S + ", 9, 10, abstract", "best monotone policy: largest relative cost increase", dr.rel_penalty.max(),
            "0.55%", ".2%")
    rep.add(S, "best monotone policy: largest increase for a single starting state", dr.worst_state_penalty.max(),
            "0.56%", ".2%")
    for r2, ptxt in (("1", "0.24%"), ("1.05", "0.15%"), ("1.1", "0.07%")):
        rep.add(S, f"Example 1 with r2 = {r2}: cost increase", ex.loc[f"Example 1, r2 = {r2}", "rel_penalty"], ptxt,
                ".2%")
    rep.add(S, "Spearman rank correlation of the cost increase with the reversal size",
            spearmanr(dr.max_increase, dr.rel_penalty)[0], "0.89", ".2f")
    pos = dr[(dr.rel_penalty > 0) & (dr.max_increase > 0)]
    slope = theilslopes(np.log10(pos.rel_penalty), np.log10(pos.max_increase))[0]
    rep.add(S, "log-log slope of the cost increase against the reversal size (Theil-Sen)", slope, "1.58", ".2f")
    t1 = unvec(ex.loc["Example 1, r2 = 1", "t_mono"])
    rep.add(S, "Example 1, r2 = 1: best monotone limit in state 1", t1[0], "0.611", ".3f")
    rep.add(S, "Example 1, r2 = 1: best monotone limit in state 2", t1[1], "0.611", ".3f")
    rep.add(S, "Example 1, r2 = 1: states 1 and 2 share a common limit", abs(t1[0] - t1[1]) < 1e-9, "true",
            check="true")
    rep.add(S + ", 9", "isotonic pooling of the optimal limits: largest cost increase", dr.iso_rel_penalty.max(),
            "0.74%", ".2%")
    rep.write(os.path.join(out, "paper_numbers_monotone.csv"))
    rep.show()


if __name__ == "__main__":
    main()
