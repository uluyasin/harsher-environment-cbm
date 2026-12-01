# Control limits for condition-based maintenance under Markov-modulated degradation

Code and data for the paper

> **When does a harsher environment call for earlier replacement? Control limits for condition-based maintenance under Markov-modulated degradation**

The repository contains a Python implementation of the exact algorithm of the paper (Algorithm 1), value iteration, the exact evaluation of control-limit policies (Proposition 4), a Monte Carlo simulator, the input data of the numerical study, and one script for each group of results. Running the scripts reproduces every table, figure and number reported in the paper and in its Online Supplement. Each script also writes a file `paper_numbers*.csv` that lists the reproduced values next to the values printed in the paper; `reproduce_all.py` collects them in `results/paper_numbers.csv`.

## Repository layout

| Path | Contents |
|---|---|
| `cbmlimits/` | Python package: model, exact algorithm, value iteration, policy evaluation, bounds, instances, simulation |
| `scripts/` | one script per group of results, numbered in the order in which they are run |
| `data/random_instances.csv` | the 7,556 random instances of Section 8.1 |
| `data/named_instances.csv` | Example 1 of the paper and the instances of Ulukus et al. (2012), for reference |
| `results/` | outputs of a complete run: tables, figures, per-instance results and `paper_numbers.csv` |
| `reproduce_all.py` | runs all scripts and collects `results/paper_numbers.csv` |

## Installation

Python 3.10 or later with NumPy, SciPy, pandas and Matplotlib:

```
pip install -r requirements.txt
```

The scripts can be run from the repository folder without installing the package. To use the package elsewhere, install it with `pip install -e .`.

The results in `results/` were computed with Python 3.11.17, NumPy 2.4.6, SciPy 1.17.1, pandas 2.3.3 and Matplotlib 3.11.2 on a laptop with an Intel Core i9-13900HX processor (32 logical processors) running Windows.

## Reproducing the paper

```
python reproduce_all.py --jobs 8
```

runs all steps in order, each in its own Python process, and prints a summary of `results/paper_numbers.csv`. `--jobs` sets the number of worker processes of the parallel steps (default: all logical processors). The whole run takes about six CPU hours, almost all of it in step 06; with 30 worker processes it takes about 30 minutes. Steps can also be run one at a time, for example `python scripts/01_example1.py`; every script accepts `--help`.

| Step | Script | Reproduces | Wall time (30 processes) |
|---|---|---|---|
| 00 | `00_generate_instances.py` | random instances (Section 8.1), instance counts in Table 2 | 20 s |
| 01 | `01_example1.py` | Table 1, Example 1 and the numbers of Sections 3, 4.4, 5 and 9 | 5 s |
| 02 | `02_storm_sensitivity.py` | storm-probability sensitivity (Section 9) | 10 s |
| 03 | `03_figure1.py` | Figure 1 | 5 s |
| 04 | `04_random_instances.py` | optimal limits of all random instances; Sections 6.2, 8.1, 8.2; myopic rule (Section 8.3) | 1 min (20 CPU minutes) |
| 05 | `05_two_state_search.py` | 96 Nelder-Mead searches over two-state instances (Section 8.2) | 2 min |
| 06 | `06_policy_penalties.py` | best monotone limits and isotonic pooling (Section 8.3) | 10 min (4.5 CPU hours) |
| 07 | `07_table2.py` | Table 2 | 2 s |
| 08 | `08_validation.py` | value-iteration check and Monte Carlo test (Section 8.1) | 1 min |
| 09 | `09_inspection_rate.py` | inspection-rate sweeps and the Example 4 variant (Section 8.4) | 12 s |
| 10 | `10_figure3.py` | Figure 3 | 2 s |
| 11 | `11_computation.py` | run times and accuracy (Section 8.5, Table S1) | 13 min (single thread) |
| 12 | `12_figure2.py` | Figure 2 | 5 s |

Step 06 uses the output of step 04; steps 07 and 08 use the outputs of steps 04 and 06; step 10 uses step 09, and step 12 uses step 06.

## From the paper to the code

| Paper | Script | Output (in `results/`) |
|---|---|---|
| Abstract, Sections 1, 9, 10: summary numbers (12% and 22% non-monotone; at most 0.55%; myopic rule 29%) | 04, 06 | `random/paper_numbers_*.csv` |
| Section 3: control limits under exact discounting | 01 | `example1/paper_numbers.csv` |
| Section 4.4, Corollary 2: rho* = 4.56 and 2.28 | 01 | `example1/paper_numbers.csv` |
| Section 5, Example 1: conditions (C1)-(C3), the steps of the proof of Theorem 2, r2* = 1.2078, failure risks, V(x,2) - V(x,1) > 0.07, variants of the example | 01 | `example1/paper_numbers.csv`, `example1/example1_variants.csv` |
| Table 1 | 01 | `example1/table1.csv`, `example1/table1.tex` |
| Figure 1 | 03 | `figures/fig1_counterexample.png` |
| Section 6.2: two-state instances (2,389 and 13) | 04 | `random/solutions.csv`, `random/paper_numbers_solutions.csv` |
| Section 8.1: design of the random instances | 00 | `instances/paper_numbers.csv` (the instances are in `data/random_instances.csv`) |
| Section 8.1: residuals, certificate d in [-c1, a]^m, check of Proposition 4 | 04 | `random/paper_numbers_solutions.csv` |
| Section 8.1: value iteration with N = 20,000, Monte Carlo test (33 of 35) | 08 | `validation/` |
| Section 8.2: prevalence of non-monotone limits; Table 2, columns 1-5 | 04, 07 | `random/solutions.csv`, `random/table2.csv` |
| Section 8.2: Nelder-Mead searches over two-state instances | 05 | `two_state/nelder_mead_searches.csv` |
| Section 8.3: best monotone limits, isotonic pooling | 06 | `random/monotone_penalty.csv` |
| Section 8.3: myopic rule | 04 | `random/solutions.csv` |
| Table 2 | 07 | `random/table2.csv`, `random/table2.tex` |
| Figure 2 | 12 (data from 06 and 11) | `figures/fig2_cost_and_speed.png` |
| Section 8.4: inspection rate, Example 4 of Ulukus et al. (2012) with c1 = 1, c2 = 1.1 | 09 | `inspection_rate/` |
| Figure 3 | 10 | `figures/fig3_inspection_rate.png` |
| Section 8.5, Online Supplement Table S1 | 11 | `computation/` |
| Section 9: failure risks and the ranges [nu, mu], [xi_L, xi_U] | 01 | `example1/paper_numbers.csv` |
| Section 9: storm-probability sensitivity | 02 | `example1/storm_sensitivity.csv` |

`results/paper_numbers.csv` has one row per reproduced number with the columns `where` (location in the paper), `quantity`, `reproduced`, `paper` (the printed value) and `check`: `round` (the reproduced value, rounded as in the paper, equals the printed value), `le`/`ge` (the printed value is a bound), `true` (a stated property), `info` (context, no printed value) or `machine` (run times, which depend on the computer). The column `status` is `ok` when the check passes.

## Input data

`data/random_instances.csv` contains the 7,556 random instances of Section 8.1, one per row:

| Column | Meaning |
|---|---|
| `seed` | seed of `numpy.random.default_rng` from which the instance was drawn |
| `m` | number of environment states |
| `rate_regime` | `close` (r_{i+1}/r_i - 1 log-uniform on [0.001, 0.5]) or `wide` (on [0.001, 20]) |
| `q` | inspection rate |
| `alpha`, `lam` | continuous-time discount rate and discount factor per inspection interval, lam = q/(q + alpha) |
| `c1`, `c2`, `psi` | costs of a scheduled and of a failure replacement, failure level |
| `r` | degradation rates r_1, ..., r_m, separated by `;` |
| `P` | transition matrix of the environment between inspections, row by row, separated by `;` |

All values are stored with full double precision. The seeds 0-7599 form six blocks (m = 2, 3, 4, each with close and wide rates; see `cbmlimits.instances.SEED_BLOCKS`), and `scripts/00_generate_instances.py` regenerates the instances from them and checks that they agree with the stored file; the 44 draws with lam c2 <= c1 violate Assumption 1 and are discarded.

The named instances are defined in `cbmlimits/instances.py`: Example 1 of the paper (`example1`) and Examples 1, 3 and 4 of Ulukus, Kharoufeh and Maillart (2012) (`ulukus2012_example1`, `ulukus2012_example3`, `ulukus2012_example4`), with the data printed in that paper. `data/named_instances.csv` lists them for reference.

## Using the package

```python
import cbmlimits as cl

inst = cl.example1(r2=1.0)                   # Example 1 of the paper, r = (1, 1, 20)
sol = cl.solve_exact(*inst.args)             # Algorithm 1
print(sol["xi"])                             # control limits: [0.60384198 0.67097732 0.        ]
print(sol["kappa"])                          # renewal costs:  [0.16022609 0.32883344 0.40715522]
b = cl.structural_quantities(*inst.args, sol)
print(b["xi_L"], b["xi_U"])                  # bounds of Theorem 1 (before taking positive parts)
print(cl.policy_cost(*inst.args, [0.611, 0.611, 0.0]))   # V^t(0, i) of any control-limit policy t
```

An instance is defined by the transition matrix `P` of the environment between inspections, the degradation rates `r`, the inspection rate `q`, the discount factor `lam` per inspection interval, the costs `c1 < c2` and the failure level `psi`; `cl.Instance.from_generator(Q, r, q, alpha, c1, c2, psi)` builds it from a generator `Q` and a continuous-time discount rate `alpha`. The main functions are

| Function | Purpose |
|---|---|
| `solve_exact`, `solve_exact_robust` | optimal control limits, renewal costs and optimal costs (Algorithm 1) |
| `value_iteration` | value iteration on a uniform grid |
| `policy_cost`, `average_cost` | exact cost of a control-limit policy (Proposition 4) and J(t) = (1/m) sum_j V^t(0, j) |
| `structural_quantities`, `lookahead_limit` | bounds nu, xi_L, xi_U, mu of Theorem 1 and Corollary 1 |
| `best_monotone`, `isotonic_nonincreasing`, `myopic_limits` | policies compared in Section 8.3 |
| `simulate_policy` | Monte Carlo estimate of the cost of a control-limit policy |

## Notes on reproducibility

* All computations are deterministic: the random instances, the starting points of the optimizers and the Monte Carlo paths are generated from fixed seeds, and the results do not depend on the number of worker processes.
* Run times depend on the computer. `results/computation/reference_measurements/` holds the run times reported in Table S1 and drawn in Figure 2(b); they were measured with a single thread, part a on one performance core of an Intel Core i9-13900HX (`python scripts/11_computation.py --part a --pin-cpu 4`) and part b without pinning (`--part b`). `scripts/12_figure2.py` draws Figure 2(b) from these measurements unless another file is given with `--benchmark`. The files directly in `results/computation/` come from a later run of step 11 on the same computer.
* With other versions of NumPy and SciPy, or on other processors, results can differ at the level of round-off errors. This can affect the last digit of the largest residuals and the classification of near-ties in Section 6.2 (two-state instances whose option values agree to within 1e-14); all other numbers are reported with far fewer digits than this.
* On Windows and macOS the parallel steps use the `spawn` start method; run the scripts from a terminal (`python scripts/...`), not by pasting them into an interactive session.

## Reference

The model and the eight-state benchmark instances are those of

M. Y. Ulukus, J. P. Kharoufeh and L. M. Maillart (2012). Optimal replacement policies under environment-driven degradation. *Probability in the Engineering and Informational Sciences* 26(3), 405-424. https://doi.org/10.1017/S0269964812000083
