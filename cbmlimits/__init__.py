"""Control limits for condition-based maintenance under Markov-modulated degradation.

Reference implementation for the paper "When does a harsher environment call for earlier
replacement? Control limits for condition-based maintenance under Markov-modulated
degradation".

Main entry points
-----------------
Instance                  model data (P, r, q, lam, c1, c2, psi)
solve_exact               Algorithm 1: exact optimal control limits via the ODE of Theorem 4
solve_exact_robust        the same with fallback initial guesses and root finders
value_iteration           value iteration on a uniform grid (benchmark)
policy_cost               exact cost of any control-limit policy (Proposition 4)
best_monotone             best nonincreasing control limits
structural_quantities     bounds of Theorem 1 and Corollary 1 (look-ahead limits)
simulate_policy           Monte Carlo estimate of the cost of a control-limit policy
"""
from .bounds import (critical_ratio, failure_probability, lookahead_limit, rate_bound_c1, rate_bound_c2,
                     rho_star, structural_quantities)
from .exact import integrate_D, replacement_advantage_path, solve_exact, solve_exact_robust
from .instances import (example1, ulukus2012_example1, ulukus2012_example3, ulukus2012_example4,
                        ulukus2012_generators)
from .model import Instance, is_irreducible, is_monotone, tail_sums
from .policy import average_cost, best_monotone, isotonic_nonincreasing, myopic_limits, policy_cost
from .simulation import simulate_policy
from .value_iteration import value_iteration

__version__ = "1.0.0"
