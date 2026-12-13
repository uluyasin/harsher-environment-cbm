"""Figure 1: the counterexample (Example 1 with r = (1, 1.05, 20)).

(a) Optimal policy: grey bars mark waiting, coloured bars replacement; the brackets are the
    bounds [xi_L(i)^+, xi_U(i)^+] of Theorem 1 (exact algorithm).
(b) Replacement advantage D(x, i) near the control limits (value iteration, N = 20,000).

Output: results/figures/fig1_counterexample.png
Usage: python scripts/03_figure1.py
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cbmlimits import paths
from cbmlimits.bounds import structural_quantities
from cbmlimits.exact import solve_exact
from cbmlimits.instances import example1
from cbmlimits.plotting import apply_style, panel_letter
from cbmlimits.value_iteration import value_iteration


def main(argv=None):
    ap = argparse.ArgumentParser(description="Figure 1 (counterexample).")
    ap.add_argument("--grid", type=int, default=20000, help="grid size of value iteration for panel (b)")
    args = ap.parse_args(argv)
    apply_style()
    inst = example1(1.05)
    sol = solve_exact(*inst.args)
    sq = structural_quantities(*inst.args, sol)
    xi, xiL, xiU = sol["xi"], sq["xi_L"], sq["xi_U"]
    vi = value_iteration(*inst.args, N=args.grid, tol=1e-12)
    x, D = vi["x"], vi["D"]
    C = {1: "#2166ac", 2: "#d6604d", 3: "#4d4d4d"}
    GREY = "#d9d9d9"

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    fig.subplots_adjust(wspace=0.38, left=0.10, right=0.98, top=0.86, bottom=0.17)
    ax = axs[0]
    for i in (1, 2, 3):
        ax.barh(i, xi[i - 1], left=0, height=0.5, color=GREY, edgecolor="none")
        ax.barh(i, 1 - xi[i - 1], left=xi[i - 1], height=0.5, color=C[i], edgecolor="none")
        if 0 < xi[i - 1] < 1:
            ax.text(xi[i - 1], i + 0.30, f"ξ({i}) = {xi[i - 1]:.3f}", ha="center", va="bottom", fontsize=7, color=C[i])
            lo, hi = max(xiL[i - 1], 0), min(xiU[i - 1], 1)
            ax.plot([lo, hi], [i, i], color="black", lw=0.8)
            for e_ in (lo, hi):
                ax.plot([e_, e_], [i - 0.12, i + 0.12], color="black", lw=0.8)
    ax.text(0.22, 0.62, "wait", ha="center", va="center", fontsize=7)
    ax.text(0.86, 0.62, "replace", ha="center", va="center", fontsize=7, color=C[1])
    ax.text(0.50, 3, "replace at every level", ha="center", va="center", fontsize=7, color="white")
    ax.text(0.0, 0.15, r"|—|  bounds $\xi_{\mathrm{L}}(i)^{+}$, $\xi_{\mathrm{U}}(i)^{+}$", fontsize=6.5, va="center")
    ax.set_yticks([1, 2, 3])
    ax.set_yticklabels(["state 1\nr = 1", "state 2\nr = 1.05", "state 3\nr = 20"])
    ax.set_ylim(-0.05, 3.62)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Cumulative degradation x")
    ax.set_title("State 2 degrades faster yet waits longer", loc="left")
    panel_letter(ax, "a")

    ax = axs[1]
    for i in (1, 2):
        ax.plot(x, D[i - 1], color=C[i], lw=1.4)
    ax.axhline(0, color="black", lw=0.6)
    ax.axvspan(xi[0], xi[1], color="#fee8c8", zorder=0)
    ax.set_xlim(0.45, 0.80)
    ax.set_ylim(-0.45, 0.75)
    k1 = np.searchsorted(x, 0.70)
    k2 = np.searchsorted(x, 0.74)
    ax.text(0.695, D[0, k1] + 0.05, "state 1", color=C[1], ha="right", fontsize=7)
    ax.text(0.745, D[1, k2] - 0.08, "state 2", color=C[2], ha="left", fontsize=7)
    ax.text(0.5 * (xi[0] + xi[1]), -0.40, "1 replaces,\n2 waits", ha="center", fontsize=6.5)
    ax.set_xlabel("Cumulative degradation x")
    ax.set_ylabel("Replacement advantage D(x, i)")
    ax.set_title("Optimal actions disagree between thresholds", loc="left")
    panel_letter(ax, "b")

    path = os.path.join(paths.results_dir("figures"), "fig1_counterexample.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("written", os.path.relpath(path, paths.ROOT))


if __name__ == "__main__":
    main()
