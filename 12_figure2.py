"""Figure 2: (a) cost of the best monotone control limits; (b) accuracy versus time of value iteration.

Reads results/random/monotone_penalty.csv (scripts/06) and run times of the exact algorithm and of
value iteration.  By default panel (b) uses the measurements reported in the paper
(results/computation/reference_measurements/exact_vs_vi.csv); to plot the run times measured
on your computer by scripts/11_computation.py, use

    python scripts/12_figure2.py --benchmark results/computation/exact_vs_vi.csv

Output: results/figures/fig2_cost_and_speed.png
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator
from scipy.stats import theilslopes

from cbmlimits import paths
from cbmlimits.plotting import apply_style

C_M3, C_M4, C_EX = "#3b6fb6", "#e08a2c", "#111111"
C_B1, C_B3 = "#2a9d5c", "#8e5bb5"


def _pow10(v, _):
    if v <= 0:
        return ""
    e = int(np.round(np.log10(v)))
    if abs(np.log10(v) - e) > 1e-6:
        return ""
    return {0: "1", 1: "10"}.get(e, r"$10^{%d}$" % e)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Figure 2 (cost of monotone limits, speed of value iteration).")
    ap.add_argument("--benchmark",
                    default=os.path.join(paths.RESULTS, "computation", "reference_measurements", "exact_vs_vi.csv"),
                    help="run times (CSV in the format of part a of scripts/11_computation.py); default: the "
                         "measurements reported in the paper")
    args = ap.parse_args(argv)
    print("run times from", os.path.relpath(os.path.abspath(args.benchmark), paths.ROOT))
    apply_style(sizes=(8, 7, 6))
    dm = pd.read_csv(os.path.join(paths.results_dir("random"), "monotone_penalty.csv"))
    ca = pd.read_csv(args.benchmark)
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(wspace=0.38))
    fig.subplots_adjust(bottom=0.17, top=0.88, left=0.11, right=0.93)

    # (a) cost of the best monotone control limits
    dr = dm[dm.kind == "random"]
    ex = dm[dm.kind == "example"]
    for m, col in ((3, C_M3), (4, C_M4)):
        g = dr[dr.m == m]
        axa.scatter(g.max_increase, g.rel_penalty, s=7, color=col, alpha=0.55, lw=0,
                    label=f"random, {m} states (n = {len(g)})", zorder=2)
    pos = dr[(dr.rel_penalty > 0) & (dr.max_increase > 0)]
    slope = theilslopes(np.log10(pos.rel_penalty), np.log10(pos.max_increase))[0]
    xs = np.logspace(np.log10(dr.max_increase.min()), np.log10(dr.max_increase.max()), 50)
    icpt = np.median(np.log10(pos.rel_penalty) - slope * np.log10(pos.max_increase))
    axa.plot(xs, 10 ** (icpt + slope * np.log10(xs)), ls="--", color="0.45", lw=0.9, zorder=3,
             label=f"median trend, slope {slope:.2f}")
    axa.scatter(ex.max_increase, ex.rel_penalty, marker="*", s=60, color=C_EX, zorder=4,
                label="three-state example (3 values of $r_2$)")
    worst_pen = float(dm.rel_penalty.max())
    axa.axhspan(1e-14, 1e-11, color="0.92", lw=0, zorder=0)
    axa.text(2.2e-6, 2.5e-12, "round-off level", fontsize=6.3, color="0.4", va="center")
    axa.set_xscale("log")
    axa.set_yscale("log")
    axa.set_ylim(2e-14, 0.3)
    axa.set_xlabel(r"Size of threshold reversal, $\mathrm{max}_i\,[\xi(i{+}1)-\xi(i)]$", labelpad=5)
    axa.set_ylabel("Relative cost increase of best\nmonotone control limits, $J(t^{mono})/J(\\xi)-1$")
    axa.set_title(f"Forcing monotone control limits costs at most {100 * worst_pen:.2f}%", loc="left")
    for axis in (axa.xaxis, axa.yaxis):
        axis.set_major_locator(LogLocator(base=10, numticks=20))
        axis.set_major_formatter(FuncFormatter(_pow10))
    axa.legend(loc="upper left", frameon=False, fontsize=6.3, handletextpad=0.3, borderaxespad=0.2)
    axa.set_xlim(dr.max_increase.min() / 1.6, dr.max_increase.max() * 1.6)

    # (b) accuracy versus time of value iteration
    cases = [("Benchmark, monotone environment (m = 8)", "benchmark, monotone environment", C_B1),
             ("Benchmark, non-monotone environment (m = 8)", "benchmark, non-monotone environment", C_B3),
             ("Example 1, r2 = 1.05 (m = 3)", "three-state example", C_EX)]
    ratios = []
    for key, lab, col in cases:
        g = ca[(ca.case == key) & (ca.method == "value iteration")].sort_values("N")
        e = ca[(ca.case == key) & (ca.method != "value iteration")].iloc[0]
        axb.plot(g.median_time_s, g.max_abs_xi_err, "-o", color=col, ms=3.2, lw=1.1, label=lab, zorder=3)
        axb.axvline(e.median_time_s, color=col, ls=":", lw=1.0, zorder=1)
        acc = g[g.max_abs_xi_err <= 1e-8]
        if len(acc):
            ratios.append(float(acc.median_time_s.iloc[0]) / float(e.median_time_s))
        if key.startswith("Benchmark, monotone"):
            for N, xx, yy in zip(g.N, g.median_time_s, g.max_abs_xi_err):
                if N in (500, 20000):
                    off, ha = ((4, 3), "left") if N == 500 else ((-5, -9), "right")
                    axb.annotate(f"N = {int(N):,}", (xx, yy), xytext=off, textcoords="offset points", fontsize=6.3,
                                 color=col, ha=ha)
    axb.set_xscale("log")
    axb.set_yscale("log")
    axb.set_xlabel("Median wall time per solve (s)", labelpad=5)
    axb.set_ylabel("Threshold error of value iteration\n" + r"$\mathrm{max}_i\,|\xi_{VI}(i)-\xi(i)|$")
    axb.set_title(f"Value iteration is {min(ratios):.0f}–{max(ratios):.0f}× slower at $10^{{-8}}$ accuracy", loc="left")
    for axis in (axb.xaxis, axb.yaxis):
        axis.set_major_locator(LogLocator(base=10, numticks=20))
        axis.set_major_formatter(FuncFormatter(_pow10))
    handles, labels = axb.get_legend_handles_labels()
    handles += [Line2D([], [], color="0.3", ls="-", marker="o", ms=3), Line2D([], [], color="0.3", ls=":")]
    labels += ["value iteration, N = 500 to 20,000", "exact algorithm (time)"]
    axb.legend(handles, labels, loc="upper right", frameon=True, framealpha=1.0, facecolor="white", edgecolor="none",
               fontsize=6.3, handletextpad=0.4, borderaxespad=0.2)
    axb.margins(0.06)
    lo, hi = axb.get_ylim()
    axb.set_ylim(lo / 3, hi * 30)
    for ax, letter in ((axa, "a"), (axb, "b")):
        ax.text(-0.2, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    path = os.path.join(paths.results_dir("figures"), "fig2_cost_and_speed.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("written", os.path.relpath(path, paths.ROOT))


if __name__ == "__main__":
    main()
