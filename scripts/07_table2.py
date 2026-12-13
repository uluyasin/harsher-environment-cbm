"""Table 2: random instances with monotone environments.

Combines results/random/solutions.csv (scripts/04) and results/random/monotone_penalty.csv
(scripts/06).  A violation is an instance with max_i [xi(i+1) - xi(i)] > 1e-6.  The penalty of a
policy t is J(t)/J(xi) - 1; for the best monotone policy it is reported over the violating
instances, and for the myopic rule over all instances with J(xi) > 1e-6.

Outputs (results/random/): table2.csv, table2.tex, paper_numbers_table2.csv
Usage: python scripts/07_table2.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse

import pandas as pd

from cbmlimits import paths
from cbmlimits.instances import SEED_BLOCKS
from cbmlimits.report import NumberReport

PAPER = {  # instances, violations, max. increase, median and max. penalty (best monotone), median penalty (myopic)
    (2, "close"): ("1,485", "0 (0.0%)", "---", "---", "---", "37.7%"),
    (2, "wide"): ("1,485", "0 (0.0%)", "---", "---", "---", "22.6%"),
    (3, "close"): ("1,496", "136 (9.1%)", "0.055", "6.0e-07", "0.45%", "42.7%"),
    (3, "wide"): ("1,494", "236 (15.8%)", "0.134", "7.0e-06", "0.21%", "20.0%"),
    (4, "close"): ("799", "125 (15.6%)", "0.041", "1.4e-06", "0.041%", "39.8%"),
    (4, "wide"): ("797", "232 (29.1%)", "0.095", "6.2e-06", "0.55%", "8.7%"),
}


def pct2(v):
    """Percentage with two significant digits, as in Table 2 (e.g. 0.45%, 0.041%)."""
    return f"{100 * v:.2g}%"


def main(argv=None):
    argparse.ArgumentParser(description="Assemble Table 2.").parse_args(argv)
    out = paths.results_dir("random")
    sol = pd.read_csv(os.path.join(out, "solutions.csv"))
    mono = pd.read_csv(os.path.join(out, "monotone_penalty.csv"))
    mono = mono[mono.kind == "random"]
    rep = NumberReport("Table 2")
    rows, tex = [], []
    for m, regime, _, _ in SEED_BLOCKS:
        g = sol[(sol.m == m) & (sol.rate_regime == regime)]
        v = g[g.violation]
        mo = mono[(mono.m == m) & (mono.rate_regime == regime)]
        my = g.myopic_rel_penalty.dropna()
        row = dict(m=m, rates=regime, instances=len(g), violations=len(v), violation_share=len(v) / len(g),
                   max_increase=v.max_increase.max() if len(v) else float("nan"),
                   mono_median=mo.rel_penalty.median() if len(mo) else float("nan"),
                   mono_max=mo.rel_penalty.max() if len(mo) else float("nan"),
                   myopic_median=my.median(), myopic_n=len(my))
        rows.append(row)
        cells = (f"{row['instances']:,}", f"{row['violations']} ({100 * row['violation_share']:.1f}%)",
                 "---" if not len(v) else f"{row['max_increase']:.3f}",
                 "---" if not len(mo) else f"{row['mono_median']:.1e}",
                 "---" if not len(mo) else pct2(row["mono_max"]), f"{100 * row['myopic_median']:.1f}%")
        names = ("instances", "violations", "max. increase", "penalty, best monotone: median",
                 "penalty, best monotone: max.", "penalty, myopic: median")
        for name, cell, ptxt in zip(names, cells, PAPER[(m, regime)]):
            rep.add(f"Table 2, m = {m}, {regime} rates", name, cell, ptxt, lambda s: s)
        tex_cells = [c.replace("%", "\\%").replace(",", "{,}") for c in cells]
        if len(mo):
            mant, ex = f"{row['mono_median']:.1e}".split("e")
            tex_cells[3] = f"${mant}\\times10^{{{int(ex)}}}$"
        tex.append(f"{m} & {regime} & " + " & ".join(tex_cells) + " \\\\")
    pd.DataFrame(rows).to_csv(os.path.join(out, "table2.csv"), index=False)
    with open(os.path.join(out, "table2.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex) + "\n")
    n_my = int(sum(r["myopic_n"] for r in rows))
    rep.add("Table 2 caption", "instances with J(xi) > 1e-6 (myopic rule)", n_my, "7,388", ",d")
    rep.write(os.path.join(out, "paper_numbers_table2.csv"))
    rep.show()


if __name__ == "__main__":
    main()
