"""Side-by-side record of reproduced numbers and the values printed in the paper.

Every script adds the numbers it reproduces to a ``NumberReport`` and writes the report to
``results/<topic>/paper_numbers.csv``.  The column ``check`` says how a number is compared:

  round    the reproduced value, rounded as in the paper, equals the printed value
  le / ge  the reproduced value is at most / at least the printed bound
  true     the stated property holds
  info     context only (no printed value to compare)
  machine  run times, which depend on the computer
"""
import csv
import math


def fmt_value(value, fmt):
    if callable(fmt):
        return fmt(value)
    if fmt is None:
        return str(value)
    return format(value, fmt)


def floor_to(digits):
    """Formatter that rounds down to ``digits`` decimals (bounds 'rounded inward')."""
    return lambda v: f"{math.floor(v * 10 ** digits) / 10 ** digits:.{digits}f}"


def ceil_to(digits):
    """Formatter that rounds up to ``digits`` decimals."""
    return lambda v: f"{math.ceil(v * 10 ** digits) / 10 ** digits:.{digits}f}"


def tuple_fmt(spec, zero="0"):
    """Formatter for vectors as '(v1,v2,...)'; exact zeros are written as ``zero``."""
    return lambda v: "(" + ",".join(zero if float(x) == 0.0 else format(float(x), spec) for x in v) + ")"


class NumberReport:
    def __init__(self, title):
        self.title = title
        self.rows = []

    def add(self, where, quantity, value, paper=None, fmt=None, check="round"):
        if check == "true":
            reproduced = "true" if bool(value) else "false"
        else:
            reproduced = fmt_value(value, fmt)
        if check == "round":
            ok = reproduced == paper
        elif check == "le":
            ok = float(value) <= float(paper)
        elif check == "ge":
            ok = float(value) >= float(paper)
        elif check == "true":
            ok = bool(value)
        else:
            ok = None
        status = {True: "ok", False: "MISMATCH"}.get(ok, "machine-dependent" if check == "machine" else "info")
        self.rows.append(dict(where=where, quantity=quantity, reproduced=reproduced,
                              paper="" if paper is None else str(paper), check=check, status=status))
        return value

    @property
    def n_mismatch(self):
        return sum(r["status"] == "MISMATCH" for r in self.rows)

    def write(self, path):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["where", "quantity", "reproduced", "paper", "check", "status"])
            w.writeheader()
            w.writerows(self.rows)

    def show(self):
        print(f"\n{self.title}")
        widths = [max(len(r[k]) for r in self.rows + [dict(where='where', quantity='quantity', reproduced='reproduced', paper='paper', status='status')])
                  for k in ("where", "quantity", "reproduced", "paper", "status")]
        widths = [min(w, 60) for w in widths]
        head = ("where", "quantity", "reproduced", "paper", "status")
        print("  " + "  ".join(h.ljust(w) for h, w in zip(head, widths)))
        for r in self.rows:
            print("  " + "  ".join(str(r[k])[:w].ljust(w) for k, w in zip(head, widths)))
        n_ok = sum(r["status"] == "ok" for r in self.rows)
        n_chk = sum(r["status"] in ("ok", "MISMATCH") for r in self.rows)
        print(f"  {n_ok} of {n_chk} checked numbers agree with the paper.")
