"""Accuracy and speed of the exact algorithm (Section 8.5, Table S1, data of Figure 2(b)).

Part a: the exact algorithm versus value iteration with N = 500, ..., 20,000 grid points on
        Example 1 with r = (1, 1.05, 20) and the two eight-state benchmarks of Ulukus et al.
        (2012); median wall time of five runs, error max_i |xi_VI(i) - xi(i)|.
Part b: run time of the exact algorithm for random monotone environments with
        m = 2, 4, 8, 16, 32, 64 states (10 instances each, 'close' rates).

Run times depend on the computer.  The paper reports times measured with a single thread on one
performance core of an Intel Core i9-13900HX (part a pinned with --pin-cpu 4, part b not
pinned); those measurements are in results/computation/reference_measurements/.  The errors
of value iteration do not depend on the computer.

Outputs (results/computation/):
  part a: exact_vs_vi.csv, speed_summary.csv, table_s1.csv, table_s1.tex, machine_part_a.txt,
          paper_numbers_vi.csv
  part b: scaling.csv, machine_part_b.txt, paper_numbers_scaling.csv
Usage: python scripts/11_computation.py [--part a|b|all] [--pin-cpu K] [--reps 5]
       (the paper: --part a --pin-cpu 4, then --part b without pinning)
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import platform
import time

import numpy as np
import pandas as pd

from cbmlimits import paths
from cbmlimits.exact import solve_exact, solve_exact_robust
from cbmlimits.instances import example1, random_monotone_P, ulukus2012_example1, ulukus2012_example3
from cbmlimits.report import NumberReport
from cbmlimits.value_iteration import value_iteration

CASES = (("Benchmark, monotone environment (m = 8)", ulukus2012_example1),
         ("Benchmark, non-monotone environment (m = 8)", ulukus2012_example3),
         ("Example 1, r2 = 1.05 (m = 3)", lambda: example1(1.05)))
GRIDS = (500, 1000, 2000, 5000, 10000, 20000)
TABLE_S1_ERRORS = {  # paper, Table S1: errors of value iteration for N = 500 ... 20,000
    "Example 1, r2 = 1.05 (m = 3)": ("4.3e-06", "9.4e-07", "2.9e-07", "4.3e-08", "8.5e-09", "2.9e-09"),
    "Benchmark, monotone environment (m = 8)": ("2.5e-06", "1.0e-06", "3.3e-07", "4.5e-08", "1.2e-08", "2.5e-09"),
    "Benchmark, non-monotone environment (m = 8)": ("1.9e-05", "7.4e-06", "1.7e-06", "2.3e-07", "8.0e-08", "6.6e-09"),
}
TABLE_S1_EXACT_TIMES = {"Example 1, r2 = 1.05 (m = 3)": "0.0390", "Benchmark, monotone environment (m = 8)": "0.0622",
                        "Benchmark, non-monotone environment (m = 8)": "0.170"}


def pin_to_cpu(k):
    """Restrict the process to logical processor k (Windows or Linux)."""
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {k})
        return f"logical processor {k} (os.sched_setaffinity)"
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = wintypes.BOOL
        ok = k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 1 << k)
        return f"logical processor {k} (SetProcessAffinityMask ok={bool(ok)})"
    return "pinning not supported on this platform"


def machine_info(affinity):
    cpu = platform.processor()
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    elif os.path.exists("/proc/cpuinfo"):
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return dict(cpu=cpu, logical_cpus=os.cpu_count(), platform=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, scipy=__import__("scipy").__version__, affinity=affinity,
                threads={v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})


def part_a(reps):
    rows = []
    for name, make in CASES:
        inst = make()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            e = solve_exact(*inst.args)
            ts.append(time.perf_counter() - t0)
        rows.append(dict(case=name, m=inst.m, method="exact algorithm", N=np.nan, runs=reps,
                         median_time_s=float(np.median(ts)), min_time_s=float(np.min(ts)), max_time_s=float(np.max(ts)),
                         iterations=np.nan, max_abs_xi_err=0.0, max_rel_V0_err=0.0, resid=float(e["resid"])))
        print(f"  {name}: exact algorithm {np.median(ts) * 1e3:.1f} ms", flush=True)
        for N in GRIDS:
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                v = value_iteration(*inst.args, N=N, tol=1e-12)
                ts.append(time.perf_counter() - t0)
            rows.append(dict(case=name, m=inst.m, method="value iteration", N=N, runs=reps,
                             median_time_s=float(np.median(ts)), min_time_s=float(np.min(ts)),
                             max_time_s=float(np.max(ts)), iterations=int(v["iters"]),
                             max_abs_xi_err=float(np.max(np.abs(v["xi"] - e["xi"]))),
                             max_rel_V0_err=float(np.max(np.abs(v["V0"] - e["V0"]) / np.abs(e["V0"]))), resid=np.nan))
            print(f"  {name}: value iteration N = {N}: {np.median(ts):.3f} s, error {rows[-1]['max_abs_xi_err']:.1e}",
                  flush=True)
    return pd.DataFrame(rows)


def scaling_instance(seed, m):
    """Random instance with m states drawn as the m >= 3 instances of Section 8.1 ('close' rates)."""
    rng = np.random.default_rng(seed)
    P = random_monotone_P(rng, m)
    q = float(np.exp(rng.uniform(np.log(2), np.log(100))))
    r1 = float(np.exp(rng.uniform(np.log(0.05), np.log(5))))
    ratios = 1 + np.exp(rng.uniform(np.log(1e-3), np.log(0.5), m - 1))
    r = r1 * np.concatenate([[1.0], np.cumprod(ratios)])
    alpha = float(np.exp(rng.uniform(np.log(0.01), np.log(3))))
    lam = q / (q + alpha)
    c1, c2, psi = 1.0, float(np.exp(rng.uniform(np.log(1.2), np.log(200)))), 1.0
    if lam * c2 <= c1:
        return None
    return (P, r, q, lam, c1, c2, psi)


def part_b(ms, n_inst):
    rows = []
    for m in ms:
        k, seed = 0, 700_000 + 1000 * m
        while k < n_inst:
            prm = scaling_instance(seed, m)
            seed += 1
            if prm is None:
                continue
            t0 = time.perf_counter()
            e = solve_exact(*prm)
            t_exact = time.perf_counter() - t0
            robust, t_rob = False, 0.0
            if (not e["success"]) or e["resid"] > 1e-9:
                robust = True
                t0 = time.perf_counter()
                e = solve_exact_robust(*prm)
                t_rob = time.perf_counter() - t0
            rows.append(dict(m=m, instance=k, seed=seed - 1, time_s=t_exact + t_rob, used_fallback=robust,
                             fixed_point_residual=float(e["resid"])))
            print(f"  m = {m}, instance {k}: {t_exact + t_rob:.3f} s", flush=True)
            k += 1
    return pd.DataFrame(rows)


def write_table_s1(a, out):
    rows, tex = [], []
    order = ["Example 1, r2 = 1.05 (m = 3)", "Benchmark, monotone environment (m = 8)",
             "Benchmark, non-monotone environment (m = 8)"]
    ex = a[a.method == "exact algorithm"].set_index("case")
    rows.append(dict(method="Exact algorithm", **{f"{c} time_s": ex.loc[c, "median_time_s"] for c in order}))
    tex.append("Exact algorithm & " + " & ".join(f"{ex.loc[c, 'median_time_s']:#.3g} & --" for c in order) + " \\\\")
    for N in GRIDS:
        g = a[(a.method == "value iteration") & (a.N == N)].set_index("case")
        d = dict(method=f"VI, N={N}")
        cells = []
        for c in order:
            d[f"{c} time_s"] = g.loc[c, "median_time_s"]
            d[f"{c} error"] = g.loc[c, "max_abs_xi_err"]
            mant, e_ = f"{g.loc[c, 'max_abs_xi_err']:.1e}".split("e")
            cells.append(f"{g.loc[c, 'median_time_s']:#.3g} & ${mant}\\times10^{{{int(e_)}}}$")
        rows.append(d)
        tex.append(f"VI, $N={N:,}$ & ".replace(",", "{,}") + " & ".join(cells) + " \\\\")
    pd.DataFrame(rows).to_csv(os.path.join(out, "table_s1.csv"), index=False)
    with open(os.path.join(out, "table_s1.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex) + "\n")


def speed_summary(a):
    out = []
    for case, g in a.groupby("case"):
        ex_t = float(g[g.method == "exact algorithm"].median_time_s.iloc[0])
        vi = g[g.method == "value iteration"].sort_values("N")
        acc = vi[vi.max_abs_xi_err <= 1e-8]
        faster = vi[vi.median_time_s < ex_t]
        n_acc = int(acc.N.min())
        out.append(dict(case=case, exact_time_s=ex_t, smallest_N_error_le_1e_8=n_acc,
                        vi_time_at_that_N_s=float(acc.median_time_s.iloc[0]),
                        ratio=float(acc.median_time_s.iloc[0]) / ex_t,
                        grids_where_vi_faster=";".join(str(int(n)) for n in faster.N),
                        smallest_error_among_faster_grids=float(faster.max_abs_xi_err.min()) if len(faster) else np.nan))
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run times of the exact algorithm and of value iteration.")
    ap.add_argument("--part", choices=("a", "b", "all"), default="all")
    ap.add_argument("--pin-cpu", type=int, default=None, help="pin the process to this logical processor")
    ap.add_argument("--reps", type=int, default=5, help="timed runs per method in part a")
    ap.add_argument("--ms", default="2,4,8,16,32,64", help="numbers of states in part b")
    ap.add_argument("--n-scaling", type=int, default=10, help="instances per m in part b")
    args = ap.parse_args(argv)
    out = paths.results_dir("computation")
    affinity = pin_to_cpu(args.pin_cpu) if args.pin_cpu is not None else "not pinned"
    info = machine_info(affinity)
    print(json.dumps(info), flush=True)
    S = "Section 8.5"

    if args.part in ("a", "all"):
        with open(os.path.join(out, "machine_part_a.txt"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(info, indent=1) + "\n")
        rep = NumberReport("Accuracy and speed of the exact algorithm (Section 8.5, Table S1)")
        a = part_a(args.reps)
        a.to_csv(os.path.join(out, "exact_vs_vi.csv"), index=False)
        write_table_s1(a, out)
        sp = speed_summary(a)
        sp.to_csv(os.path.join(out, "speed_summary.csv"), index=False)
        for case, errs in TABLE_S1_ERRORS.items():
            g = a[(a.case == case) & (a.method == "value iteration")].set_index("N")
            for N, ptxt in zip(GRIDS, errs):
                rep.add("Table S1", f"{case}: error of value iteration, N = {N:,}", g.loc[N, "max_abs_xi_err"], ptxt,
                        ".1e")
        ex = a[a.method == "exact algorithm"].set_index("case")
        for case, ptxt in TABLE_S1_EXACT_TIMES.items():
            rep.add("Table S1", f"{case}: time of the exact algorithm (s)", ex.loc[case, "median_time_s"], ptxt, "#.3g",
                    check="machine")
        rep.add(S, "exact algorithm: shortest time (ms)", 1e3 * ex.median_time_s.min(), "39", ".0f", check="machine")
        rep.add(S, "exact algorithm: longest time (ms)", 1e3 * ex.median_time_s.max(), "170", ".0f", check="machine")
        rep.add(S, "value iteration: smallest grid reaching error 1e-8, smallest over the cases",
                sp.smallest_N_error_le_1e_8.min(), "10,000", ",d")
        rep.add(S, "value iteration: smallest grid reaching error 1e-8, largest over the cases",
                sp.smallest_N_error_le_1e_8.max(), "20,000", ",d")
        rep.add(S, "value iteration at that grid: times slower than the exact algorithm (min)", sp.ratio.min(), "7",
                ".0f", check="machine")
        rep.add(S, "value iteration at that grid: times slower than the exact algorithm (max)", sp.ratio.max(), "273",
                ".0f", check="machine")
        fast = sp[sp.grids_where_vi_faster.astype(str).str.len() > 0]
        rep.add(S, "cases and grids where value iteration is faster",
                "; ".join(f"{r.case}: N = {r.grids_where_vi_faster}" for r in fast.itertuples()) or "none",
                "non-monotone benchmark, N <= 2,000", lambda s: s, check="machine")
        bench3 = sp[sp.case == "Benchmark, non-monotone environment (m = 8)"].iloc[0]
        g3 = a[(a.case == bench3.case) & (a.method == "value iteration") & (a.N <= 2000)]
        rep.add(S, "non-monotone benchmark: smallest error of value iteration with N <= 2,000",
                g3.max_abs_xi_err.min(), "1.7e-06", ".1e")
        rep.write(os.path.join(out, "paper_numbers_vi.csv"))
        rep.show()

    if args.part in ("b", "all"):
        with open(os.path.join(out, "machine_part_b.txt"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(info, indent=1) + "\n")
        rep = NumberReport("Run time of the exact algorithm for m = 2, ..., 64 (Section 8.5)")
        b = part_b([int(v) for v in args.ms.split(",")], args.n_scaling)
        b.to_csv(os.path.join(out, "scaling.csv"), index=False)
        med = b.groupby("m").time_s.median()
        if len(med) >= 3:
            slope = np.polyfit(np.log(med.index.values.astype(float)), np.log(med.values), 1)[0]
            rep.add(S, "run time of the exact algorithm grows like m^k: k", slope, "2.7", ".1f", check="machine")
        if 2 in med.index:
            rep.add(S, "median run time for m = 2 (ms; 'a few milliseconds')", 1e3 * med.loc[2], "a few", ".1f",
                    check="machine")
        if 64 in med.index:
            rep.add(S, "median run time for m = 64 (s; 'about 40 seconds')", med.loc[64], "about 40", ".0f",
                    check="machine")
        rep.write(os.path.join(out, "paper_numbers_scaling.csv"))
        rep.show()


if __name__ == "__main__":
    main()
