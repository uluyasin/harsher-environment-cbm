"""Solve the 7,556 random instances (Sections 6.2, 8.1, 8.2 and the myopic rule of Section 8.3).

For every instance of data/random_instances.csv:
  * optimal control limits with Algorithm 1 (solve_exact_robust), fixed-point residual and the
    certificate of Section 8.1 (every fixed point d satisfies d_j > -c2, indeed d in [-c1, a]^m);
  * exact cost of the optimal policy by Proposition 4, compared with the optimal cost V(0, .);
  * exact cost of the myopic rule clip(mu, 0, psi).
Summaries: prevalence of non-monotone limits (Section 8.2, Table 2), the two-state statistics
of Section 6.2 and the cost of the myopic rule (Section 8.3).

Outputs (results/random/): solutions.csv, paper_numbers_solutions.csv
Usage: python scripts/04_random_instances.py [--jobs N]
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
from cbmlimits.instances import read_random_instances
from cbmlimits.parallel import default_jobs, run_tasks
from cbmlimits.paths import vec
from cbmlimits.report import NumberReport
from cbmlimits.tasks import solve_random_instance

VIOLATION_TOL = 1e-6     # an instance violates monotonicity if max_i [xi(i+1) - xi(i)] > 1e-6
DEGENERATE_COST = 1e-6   # penalties are not defined when J(xi) <= 1e-6 (failures practically never occur)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Solve the random instances of Section 8.")
    ap.add_argument("--jobs", type=int, default=default_jobs(), help="worker processes (default: all CPUs)")
    args = ap.parse_args(argv)
    out = paths.results_dir("random")
    recs = read_random_instances(paths.RANDOM_INSTANCES)
    res = run_tasks(solve_random_instance, recs, jobs=args.jobs, label="Algorithm 1 on random instances")

    rows = []
    for rec, o in zip(recs, res):
        J_xi = float(np.mean(o["V0"]))
        J_my = float(np.mean(o["V_myopic"]))
        deg = J_xi <= DEGENERATE_COST
        rows.append(dict(seed=rec["seed"], m=rec["m"], rate_regime=rec["rate_regime"], q=rec["q"], lam=rec["lam"],
                         c2=rec["c2"], p12=rec["P"][0, 1], p22=rec["P"][1, 1] if rec["m"] > 1 else np.nan,
                         xi=vec(o["xi"]), kappa=vec(o["kappa"]), omega=vec(o["omega"]), d=vec(o["d"]),
                         V0=vec(o["V0"]), fixed_point_residual=o["resid"], solver_converged=o["success"],
                         solver=o["method"], max_increase=o["max_increase"],
                         violation=o["max_increase"] > VIOLATION_TOL, a=o["a"], d_min=o["d_min"], d_max=o["d_max"],
                         policy_eval_max_abs_diff=o["eval_max_abs_diff"], J_xi=J_xi, mu=vec(o["mu"]),
                         t_myopic=vec(o["t_myopic"]), J_myopic=J_my,
                         myopic_rel_penalty=np.nan if deg else J_my / J_xi - 1,
                         myopic_worst_state_penalty=np.nan if deg else float(np.max(o["V_myopic"] / o["V0"] - 1)),
                         time_s=o["time_s"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "solutions.csv"), index=False)

    rep = NumberReport("Random instances: optimal limits (Sections 6.2, 8.1-8.3)")
    S81, S82, S83, S62 = "Section 8.1", "Section 8.2", "Section 8.3", "Section 6.2"
    rep.add(S81, "instances solved", len(df), "7,556", ",d")
    rep.add(S81, "largest fixed-point residual", df.fixed_point_residual.max(), "4.1e-13", ".2e", check="le")
    rep.add(S81, "every fixed point satisfies d_j > -c2", bool((df.d_min + df.c2 > 0).all()), "true", check="true")
    box = np.maximum(np.maximum(-1.0 - df.d_min, df.d_max - df.a), 0.0).max()
    rep.add(S81, "largest violation of d in [-c1, a]^m ('rounding errors of order 1e-15')", box, "1e-14", ".1e",
            check="le")
    rep.add(S81, "policy evaluation (Proposition 4) vs optimal cost, max abs. difference",
            df.policy_eval_max_abs_diff.max(), "1.1e-9", ".2e", check="le")
    rep.add(S81, "instances solved by the first root-finding attempt", int((df.solver == "hybr (initial guess -0.5 c1)").sum()),
            None, ",d", check="info")

    viol = df[df.violation]
    rep.add(S82, "violations among the two-state instances", int(viol[viol.m == 2].shape[0]), "0", ",d")
    for m, p1, p0 in ((3, "12.4%", "12%"), (4, "22.4%", "22%")):
        share = float(df[df.m == m].violation.mean())
        rep.add(S82, f"share of instances with non-monotone limits, m = {m}", share, p1, ".1%")
        rep.add("Section 1, abstract", f"share of instances with non-monotone limits, m = {m}", share, p0, ".0%")
    rep.add(S82, "largest increase of a control limit from one state to the next", df.max_increase.max(), "0.134",
            ".3f")
    rep.add(S82, "largest increase as a share of the failure level psi = 1", df.max_increase.max(), "13%", ".0%")
    rep.add(S83, "instances with non-monotone optimal limits", len(viol), "729", ",d")

    # two-state statistics (Section 6.2)
    two = df[df.m == 2].copy()
    xi2 = np.vstack([np.array([float(v) for v in s.split(";")]) for s in two.xi])
    om2 = np.vstack([np.array([float(v) for v in s.split(";")]) for s in two.omega])
    ka2 = np.vstack([np.array([float(v) for v in s.split(";")]) for s in two.kappa])
    both = (xi2[:, 0] > 0) & (xi2[:, 1] > 0)
    separated = both & (om2[:, 1] < om2[:, 0]) & (ka2[:, 1] > ka2[:, 0])
    rest = both & ~separated
    rep.add(S62, "two-state instances", len(two), "2,970", ",d")
    rep.add(S62, "two-state instances in which both states keep new units (xi(1), xi(2) > 0)", int(both.sum()),
            "2,389", ",d")
    rep.add(S62, "instances among these without omega_2 < omega_1 and kappa_2 > kappa_1", int(rest.sum()), "13", ",d")
    rep.add(S62, "largest |omega_1 - omega_2| in these remaining instances",
            float(np.max(np.abs(om2[rest, 0] - om2[rest, 1]))) if rest.any() else 0.0, "1e-14", ".1e", check="le")
    rep.add(S62, "p22 > p12 in all two-state instances (monotone P, strict)", bool((two.p22 > two.p12).all()), "true",
            check="true")
    rep.add(S62, "xi(1) >= xi(2) in all two-state instances", bool((xi2[:, 0] >= xi2[:, 1] - VIOLATION_TOL).all()),
            "true", check="true")

    # myopic rule (Section 8.3)
    nd = df[df.J_xi > DEGENERATE_COST].copy()
    pen = nd.myopic_rel_penalty
    rep.add(S83, "instances with J(xi) > 1e-6 (myopic rule evaluated)", len(nd), "7,388", ",d")
    rep.add(S83 + ", 9, 10, abstract", "myopic rule: median relative cost increase", float(pen.median()), "29%", ".0%")
    rep.add(S83, "myopic rule: 90th percentile", float(pen.quantile(0.9)), "80%", ".0%")
    rep.add(S83, "myopic rule: share of instances within 1% of the optimal cost", float((pen <= 0.01).mean()), "21%",
            ".0%")
    nd["lam_quartile"] = pd.qcut(nd.lam, 4, labels=False)
    med = nd.groupby("lam_quartile").myopic_rel_penalty.median()
    rep.add(S83, "myopic rule: median loss in the lowest quartile of lam", float(med.iloc[0]), "3.1%", ".1%")
    rep.add(S83, "myopic rule: median loss in the highest quartile of lam", float(med.iloc[-1]), "57%", ".0%")
    rep.add(S83, "optimal limits never exceed the clipped myopic limits (Corollary 1)",
            bool(all((np.array([float(v) for v in a.split(';')]) <= np.array([float(v) for v in b.split(';')]) + 1e-9).all()
                     for a, b in zip(df.xi, df.t_myopic))), "true", check="true")
    rep.write(os.path.join(out, "paper_numbers_solutions.csv"))
    rep.show()


if __name__ == "__main__":
    main()
