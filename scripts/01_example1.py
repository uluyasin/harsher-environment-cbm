"""Example 1, Table 1 and the closed-form quantities of Sections 3-5 and 9.

Reproduces
  * Table 1: control limits, bounds [xi_L(i)^+, xi_U(i)^+] and renewal costs for r = (1, r2, 20),
    r2 = 1, 1.05, 1.1 (exact algorithm; value iteration with N = 20,000 as a check);
  * Example 1 (Section 5): a = 8.5, conditions (C1)-(C3), the four steps of the proof of
    Theorem 2 traced numerically, and the break-even rate r2* = 1.2078 below which the
    reversal xi(2) > xi(1) persists;
  * Section 5: V(x,2) - V(x,1) > 0.07 for all x; the variant with second row (0.5, 0.3, 0.2);
    the variants r = (1, 1, 1.5) and r = (1, 1, 3), for which (C2) fails;
  * Section 3: the control limits under exact discounting;
  * Section 4.4: rho* for two parameter sets (Corollary 2);
  * Sections 5 and 9: the failure risks tolerated by the optimal policy and by the myopic rule,
    and the ranges [nu, mu] and [xi_L, xi_U] for the two mild states.

Outputs (results/example1/): table1.csv, table1.tex, example1_variants.csv, paper_numbers.csv
Usage: python scripts/01_example1.py [--grid 20000]
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from cbmlimits import paths
from cbmlimits.bounds import (critical_ratio, failure_probability, rate_bound_c1, rate_bound_c2, rho_star,
                              structural_quantities)
from cbmlimits.exact import replacement_advantage_path, solve_exact
from cbmlimits.instances import P_EXAMPLE1, example1
from cbmlimits.model import is_irreducible, is_monotone, tail_sums
from cbmlimits.report import NumberReport, ceil_to, floor_to, tuple_fmt
from cbmlimits.value_iteration import value_iteration

TABLE1_PAPER = {  # xi(1), xi_L(1)+, xi_U(1)+, xi(2), xi_L(2)+, xi_U(2)+, kappa_1, kappa_2
    1.00: ("0.6038", "0.6010", "0.6430", "0.6710", "0.6710", "0.7709", "0.1602", "0.3288"),
    1.05: ("0.6034", "0.6016", "0.6431", "0.6547", "0.6547", "0.7595", "0.1612", "0.3295"),
    1.10: ("0.6031", "0.6022", "0.6433", "0.6385", "0.6385", "0.7481", "0.1622", "0.3301"),
}
TABLE1_KEYS = ("xi1", "xiL1", "xiU1", "xi2", "xiL2", "xiU2", "kappa1", "kappa2")
TABLE1_LABELS = ("xi(1)", "lower bound xi_L(1)^+", "upper bound xi_U(1)^+", "xi(2)", "lower bound xi_L(2)^+",
                 "upper bound xi_U(2)^+", "kappa_1", "kappa_2")


def break_even_rate():
    """Largest r2 with xi(2) > xi(1) in Example 1 (bracketing on a grid, then Brent's method)."""
    def gap(r2):
        xi = solve_exact(*example1(r2).args)["xi"]
        return xi[1] - xi[0]

    grid = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0]
    gaps = [gap(g) for g in grid]
    lo = max(g for g, v in zip(grid, gaps) if v > 0)
    hi = min(g for g, v in zip(grid, gaps) if v < 0)
    return brentq(gap, lo, hi, xtol=1e-10)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Example 1, Table 1 and closed-form quantities.")
    ap.add_argument("--grid", type=int, default=20000, help="grid size N of the value-iteration checks")
    args = ap.parse_args(argv)
    out = paths.results_dir("example1")
    rep = NumberReport("Example 1 (Sections 3-5 and 9, Table 1)")

    base = example1(1.0)
    P, q, lam, c1, c2, psi = base.P, base.q, base.lam, base.c1, base.c2, base.psi
    a = base.a

    # ---------------- Example 1: data and conditions (C1)-(C3) of Theorem 2 ----------------
    S5 = "Section 5, Example 1"
    rep.add(S5, "a = lam c2 - c1", a, "8.5", ".1f")
    rep.add(S5, "(C1) requires r < q psi / ln[lam (c2 - c1) / ((1 - lam) c1)] (rounded down)",
            rate_bound_c1(q, psi, lam, c1, c2), "1.9448", floor_to(4))
    rep.add(S5, "(C2) requires r3 >= q psi / ln[lam c2 / c1] (rounded up)", rate_bound_c2(q, psi, lam, c1, c2),
            "4.4419", ceil_to(4))
    T = tail_sums(P)
    rep.add(S5, "row tail sums of P, k = 2", T[:, 1], "(0.10,0.25,0.60)", tuple_fmt(".2f"))
    rep.add(S5, "row tail sums of P, k = 3", T[:, 2], "(0,0.20,0.30)", tuple_fmt(".2f"))
    rep.add(S5, "(C3) P is monotone", is_monotone(P), "true", check="true")
    rep.add(S5, "(C3) P is irreducible", is_irreducible(P), "true", check="true")
    rep.add(S5, "(C3) p22 <= p12 (0.05 <= 0.10)", P[1, 1] <= P[0, 1], "true", check="true")
    rep.add(S5, "(C3) p23 > p13 (0.20 > 0)", P[1, 2] > P[0, 2], "true", check="true")

    # ---------------- Corollary 2 ----------------
    S44 = "Section 4.4, Corollary 2"
    rep.add(S44, "rho* for lam = 0.99, c1 = 3, c2 = 10", rho_star(0.99, 3.0, 10.0), "4.56", ".2f")
    rep.add(S44, "rho* for lam = 0.95, c1 = 1, c2 = 10", rho_star(0.95, 1.0, 10.0), "2.28", ".2f")

    # ---------------- Table 1 ----------------
    rows, sols = [], {}
    for r2 in (1.0, 1.05, 1.1):
        inst = example1(r2)
        sol = solve_exact(*inst.args)
        sq = structural_quantities(*inst.args, sol)
        vi = value_iteration(*inst.args, N=args.grid, tol=1e-12)
        sols[r2] = (inst, sol, sq, vi)
        xL, xU = np.maximum(sq["xi_L"], 0.0), np.maximum(sq["xi_U"], 0.0)
        row = dict(r2=r2, xi1=sol["xi"][0], xiL1=xL[0], xiU1=xU[0], xi2=sol["xi"][1], xiL2=xL[1], xiU2=xU[1],
                   xi3=sol["xi"][2], kappa1=sol["kappa"][0], kappa2=sol["kappa"][1], kappa3=sol["kappa"][2],
                   omega1=sq["omega"][0], omega2=sq["omega"][1], fixed_point_residual=sol["resid"],
                   vi_grid=args.grid, vi_max_abs_xi_error=float(np.max(np.abs(vi["xi"] - sol["xi"]))))
        rows.append(row)
        where = f"Table 1, r2 = {r2:.2f}"
        for key, label, ptxt in zip(TABLE1_KEYS, TABLE1_LABELS, TABLE1_PAPER[round(r2, 2)]):
            rep.add(where, label, row[key], ptxt, ".4f")
        rep.add(where, "xi(3) = 0", sol["xi"][2] == 0.0, "true", check="true")
        rep.add(where, f"value iteration (N = {args.grid:,}) agrees with the exact limits", row["vi_max_abs_xi_error"],
                "1e-6", ".1e", check="le")
    t1 = pd.DataFrame(rows)
    t1.to_csv(os.path.join(out, "table1.csv"), index=False)
    with open(os.path.join(out, "table1.tex"), "w", encoding="utf-8") as fh:
        for rw in rows:
            fh.write(f"{rw['r2']:.2f} & {rw['xi1']:.4f} & $[{rw['xiL1']:.4f},\\,{rw['xiU1']:.4f}]$ & {rw['xi2']:.4f} & "
                     f"$[{rw['xiL2']:.4f},\\,{rw['xiU2']:.4f}]$ & {rw['kappa1']:.4f} & {rw['kappa2']:.4f} \\\\\n")

    # ---------------- Example 1 with r2 = 1: the proof of Theorem 2 step by step ----------------
    inst, sol, sq, vi = sols[1.0]
    rep.add(S5, "control limits for r2 = 1", sol["xi"], "(0.6038,0.6710,0)", tuple_fmt(".4f"))
    rep.add(S5, "Step 1: mu(3) = 1 - 2 ln 9.5", sq["mu"][2], "-3.50", ".2f")
    rep.add(S5, "Step 2: nu(1) = 1 - 0.1 ln 171", sq["nu"][0], "0.486", ".3f")
    rep.add(S5, "Step 2: nu(2) = nu(1)", sq["nu"][1] == sq["nu"][0], "true", check="true")
    rep.add(S5, "Step 2: option values (omega_1, omega_2)", sq["omega"][:2], "(0.8817,0.9046)", tuple_fmt(".4f"))
    rep.add(S5, "Step 3: kappa_2", sol["kappa"][1], "0.3288", ".4f")
    rep.add(S5, "Step 3: kappa_1", sol["kappa"][0], "0.1602", ".4f")
    rep.add(S5, "Step 3: kappa_2 / kappa_1 ('about twice')", sol["kappa"][1] / sol["kappa"][0], None, ".2f", check="info")
    rep.add(S5, "Step 4: xi_L(1)", sq["xi_L"][0], "0.6010", ".4f")
    rep.add(S5, "Step 4: xi_L(2)", sq["xi_L"][1], "0.6710", ".4f")
    rep.add(S5, "Step 4: xi(2) equals its lower bound xi_L(2)", abs(sol["xi"][1] - sq["xi_L"][1]) < 1e-9, "true",
            check="true")
    r2s = break_even_rate()
    rep.add(S5, "reversal xi(2) > xi(1) persists for all r2 < r2*", r2s, "1.2078", ".4f")
    rep.add("Section 5", "degradation-rate advantage outweighed by anticipation, r2* - 1", r2s - 1, "about 20%",
            ".1%", check="info")

    # failure risks (Sections 5 and 9)
    S59 = "Sections 5 and 9"
    rep.add(S59, "failure risk before the next inspection at xi(1) (state 1)",
            failure_probability(sol["xi"][0], inst.r[0], q, psi), "1.9%", ".1%")
    rep.add(S59, "failure risk at xi(2) (state 2) = kappa_2 / (kappa_2 + a)", critical_ratio(sol["kappa"][1], a),
            "3.7%", ".1%")
    rep.add(S59, "failure risk at xi(2), computed directly", failure_probability(sol["xi"][1], inst.r[1], q, psi),
            "3.7%", ".1%")
    rep.add(S59, "failure risk accepted by the myopic rule, c1 / (lam c2)", c1 / (lam * c2), "10.5%", ".1%")

    # V(x,2) - V(x,1) > 0.07 for every x (value function monotone in the environment)
    x_ex, D_ex = replacement_advantage_path(*inst.args, sol["kappa"], nsample=2000)
    V_ex = sol["R"][:, None] + np.minimum(D_ex, 0.0)
    rep.add("Section 5", "min over x of V(x,2) - V(x,1), r2 = 1 (exact)", float(np.min(V_ex[1] - V_ex[0])), "0.07",
            ".4f", check="ge")
    rep.add("Section 5", f"min over x of V(x,2) - V(x,1), r2 = 1 (value iteration, N = {args.grid:,})",
            float(np.min(vi["V"][1] - vi["V"][0])), "0.07", ".4f", check="ge")

    # Figure 1 caption: for r = (1, 1.05, 20), D(x, 3) > 0 for all x (state 3 replaces at every level)
    inst105, sol105 = sols[1.05][0], sols[1.05][1]
    _, D105 = replacement_advantage_path(*inst105.args, sol105["kappa"], nsample=2000)
    rep.add("Figure 1 caption", "r = (1, 1.05, 20): min over x of D(x, 3)", float(np.min(D105[2])), "0", ".4f",
            check="ge")

    # ---------------- variants ----------------
    variants = []
    P_alt = P_EXAMPLE1.copy()
    P_alt[1] = [0.5, 0.3, 0.2]
    s_alt = solve_exact(*example1(1.05, P=P_alt).args)
    rep.add("Section 5", "limits with second row (0.5, 0.3, 0.2), r = (1, 1.05, 20)", s_alt["xi"],
            "(0.6025,0.6526,0)", tuple_fmt(".4f"))
    variants.append(dict(variant="second row (0.5, 0.3, 0.2)", r="1;1.05;20", xi=s_alt["xi"], resid=s_alt["resid"],
                         vi_max_abs_xi_error=np.nan))
    for r, ptxt in (((1.0, 1.0, 1.5), "(0.6058,0.6142,0.4657)"), ((1.0, 1.0, 3.0), "(0.6053,0.6487,0.1633)")):
        inst_r = example1(r=r)
        s_r = solve_exact(*inst_r.args)
        v_r = value_iteration(*inst_r.args, N=args.grid, tol=1e-12)
        err = float(np.max(np.abs(v_r["xi"] - s_r["xi"])))
        rtxt = "(" + ", ".join(f"{v:g}" for v in r) + ")"
        rep.add("Section 5", f"limits for r = {rtxt}, (C2) fails", s_r["xi"], ptxt, tuple_fmt(".4f"))
        rep.add("Section 5", f"value iteration (N = {args.grid:,}) confirms the limits for r = {rtxt}", err, "1e-6",
                ".1e", check="le")
        variants.append(dict(variant=f"r = {rtxt}", r=";".join(f"{v:g}" for v in r), xi=s_r["xi"],
                             resid=s_r["resid"], vi_max_abs_xi_error=err))
    # exact discounting: increments Exp((q + alpha)/r_i), i.e. rates r_i q / (q + alpha)
    r_ed = np.array([1.0, 1.0, 20.0]) * q / (q + base.alpha)
    s_ed = solve_exact(*example1(r=r_ed).args)
    rep.add("Section 3", "limits of Example 1 (r2 = 1) under exact discounting", s_ed["xi"], "(0.6187,0.6854,0)",
            tuple_fmt(".4f"))
    variants.append(dict(variant="exact discounting, r2 = 1", r=";".join(repr(v) for v in r_ed), xi=s_ed["xi"],
                         resid=s_ed["resid"], vi_max_abs_xi_error=np.nan))
    for v in variants:
        v["xi"] = ";".join(f"{x:.10f}" for x in v["xi"])
    pd.DataFrame(variants).to_csv(os.path.join(out, "example1_variants.csv"), index=False)

    # ---------------- Section 9: ranges for the two mild states ----------------
    S9 = "Section 9"
    rep.add(S9, "range [nu, mu] for the mild states: nu", sq["nu"][0], "0.486", ".3f")
    rep.add(S9, "range [nu, mu] for the mild states: mu", sq["mu"][0], "0.775", ".3f")
    rep.add(S9, "mu(2) = mu(1)", sq["mu"][1] == sq["mu"][0], "true", check="true")
    rep.add(S9, "calm state: xi_L(1)", sq["xi_L"][0], "0.601", ".3f")
    rep.add(S9, "calm state: xi_U(1)", sq["xi_U"][0], "0.643", ".3f")
    rep.add(S9, "unsettled state: xi_L(2)", sq["xi_L"][1], "0.671", ".3f")
    rep.add(S9, "unsettled state: xi_U(2)", sq["xi_U"][1], "0.771", ".3f")

    rep.write(os.path.join(out, "paper_numbers.csv"))
    rep.show()


if __name__ == "__main__":
    main()
