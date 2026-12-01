"""Figure 3: inspection rate q times the gap between control limits, as a function of q.

Reads results/inspection_rate/sweeps.csv (scripts/09_inspection_rate.py).
Output: results/figures/fig3_inspection_rate.png
Usage: python scripts/10_figure3.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from cbmlimits import paths
from cbmlimits.plotting import apply_style


def main(argv=None):
    argparse.ArgumentParser(description="Figure 3 (inspection rate).").parse_args(argv)
    apply_style()
    sw = pd.read_csv(os.path.join(paths.results_dir("inspection_rate"), "sweeps.csv"))
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.88, bottom=0.17)
    for case, col, ls, key in (("Example 1, r = (1, 1, 20)", "#4d4d4d", "-", "gap_2_1"),
                               ("Example 1, r = (1, 1.05, 20)", "#d6604d", "-", "gap_2_1"),
                               ("benchmark, non-monotone environment", "#7b3294", "--", "max_adjacent_increase")):
        s = sw[sw.case == case]
        ax.plot(s.q, s.q * s[key], color=col, ls=ls, lw=1.3, marker="o", ms=2.2)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks([10, 30, 100, 300, 1000, 3000])
    ax.set_xticklabels(["10", "30", "100", "300", "1k", "3k"])
    ax.set_xlabel("Inspection rate q  (α fixed)")
    ax.set_ylabel("q × gap between control limits", labelpad=2)
    ax.text(3000, 0.92, "above 0: monotonicity violated", fontsize=6.5, va="top", ha="right")
    ax.text(1400, 0.14, "rates (1, 1, 20)", color="#4d4d4d", fontsize=7, ha="center")
    ax.text(1300, -0.12, "rates (1, 1.05, 20)", color="#d6604d", fontsize=7, ha="center")
    ax.text(420, -0.72, "eight-state benchmark", color="#7b3294", fontsize=7, ha="center")
    ax.set_ylim(-0.95, 0.95)
    ax.set_title("Frequent inspection restores order unless rates tie", loc="left")
    path = os.path.join(paths.results_dir("figures"), "fig3_inspection_rate.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("written", os.path.relpath(path, paths.ROOT))


if __name__ == "__main__":
    main()
