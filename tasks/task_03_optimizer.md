# Task 03: Dimensional optimizer

Implement `src/five_bar/optimizer.py`. This phase searches the design space and reports the result with the honesty caveats the proposal requires.

## Scope

| File | Action |
|------|--------|
| `src/five_bar/optimizer.py` | Replace every `raise NotImplementedError` with a working implementation. |
| `tests/test_optimizer.py` | New. One test per gate below. |

Tasks 01 and 02 must be complete and their tests green before this phase starts. Do not build the GUI yet.

Every number in this file was computed from the reference implementation.

## What to implement

`optimize_design(path, config, *, seeds=(0,), max_iterations=100, population_size=15, tolerance=1e-6, baseline=None)`:

1. Build the search space from `config.d_bounds`, `config.a_bounds`, and `config.b_bounds`, each a `(lo, hi)` pair in mm.
2. Run SciPy `differential_evolution` once per seed, with the given generation count, population size, and tolerance, and `polish=False`. The objective is a single scalar: a feasible candidate returns `2*a + 2*b`, an infeasible candidate returns `report.penalty`.
3. Call `evaluate_design` inside the objective and reuse the returned report for the best candidate, so the search does not re-evaluate the winner.
4. Track the best feasible design across all seeds.
5. When `baseline` is supplied, evaluate it with `evaluate_design`. Record `baseline_x`, `baseline_objective`, and `improvement = baseline_objective - objective`. A negative improvement means the optimizer did worse than the baseline and must be reported as such.
6. Verify the selected design with `verify_design` at `config.verify_density_factor` (5x) and store the result in `verified_report`.

### Two verdicts

A run reports two distinct states, both exposed on `OptimizationResult`:

- `found_feasible`: the design passed at the optimization sampling density.
- `verified_feasible`: the same design passed at the dense verification.

A design can pass the first and fail the second, which happens when the coarse grid misses a singular configuration. `success` is true only when both hold. Both reports are kept so the discrepancy stays visible.

### Failure results

When no seed finds a feasible design, the result keeps the lowest-penalty infeasible design and its full report. `x` holds that infeasible design rather than a NaN row, `found_feasible` is false, and the application can still export rejection reasons, violations, and sampled data.

### Reporting honesty

- `found_feasible` means a feasible design was found. It does not mean the design is optimal.
- `seed_feasible`, `seed_best_x`, and `seed_best_objective` record what each seed achieved, including the failures. A seed with no feasible design gets a NaN row.
- No global-optimality claim appears in any docstring, report field, or log line.

## Gates

Run: `python -m pytest tests/test_optimizer.py -v`

### Search behaviour

| Test | Assertion |
|------|-----------|
| `test_optimize_finds_a_feasible_design` | For the closed 12 mm square path with corners (54, -124), (66, -124), (66, -112), (54, -112) in mode (-1, +1), `result.success` is True, `result.found_feasible` is True, `result.objective` is finite, and `result.report.feasible` is True. The reference design (120, 90, 60) already satisfies this path with `obs_mu1_min` = 0.668509387 and `obs_mu2_min` = 0.684845509, so a feasible design exists in the search space. |
| `test_optimize_respects_bounds` | Every entry of `result.x` lies inside the matching `EvalConfig` bound, and the same holds for every row of `result.seed_best_x` that is not NaN. |
| `test_optimize_reports_every_seed` | `result.seeds` equals the requested seed tuple, and `len(result.seed_best_x) == len(seeds)`. `result.seed_feasible` has one bool per seed. |
| `test_optimize_is_reproducible_for_a_fixed_seed` | Two calls with `seeds=(7,)` and identical arguments return the same `result.x` to within 1e-9 and the same `result.objective` to within 1e-9. |
| `test_optimize_records_evaluation_count_and_runtime` | `result.n_evaluations > 0` and `result.runtime_s > 0`. |
| `test_optimize_reports_failure_when_no_design_is_feasible` | With a path from (400, -100) to (400, -130), `result.found_feasible` is False and `result.success` is False. Every row of `result.seed_best_x` is NaN. |
| `test_optimize_retains_the_best_infeasible_design` | For the same unreachable path, `result.x` holds a finite design vector, `result.report` is not None, and `result.report.rejection_reasons` is non-empty. The objective is the recorded penalty, which exceeds `config.l_max`. |
| `test_objective_never_beats_a_valid_design` | Across 30 random infeasible candidates the objective equals `report.penalty`, and no penalty is below the smallest feasible `2a + 2b` seen during the same run. |
| `test_found_feasible_and_verified_feasible_are_distinct` | A design feasible at the optimization density but failing the dense verification yields `found_feasible` True and `verified_feasible` False. Use the fixture from Task 02's `test_verify_design_can_fail_where_optimization_passed`. |

### Baseline comparison

| Test | Assertion |
|------|-----------|
| `test_baseline_is_evaluated_and_compared` | With a `baseline` design supplied, `result.baseline_x` equals the baseline vector, `result.baseline_objective` equals its `2a + 2b`, and `result.improvement` equals `baseline_objective - objective` to within 1e-9. |
| `test_baseline_is_evaluated_for_feasibility` | The baseline (120, 90, 60) is feasible against the 12 mm square path, so `baseline_objective` is 300.0. A baseline that fails to satisfy the path is reported with its penalty as the objective, so an improvement figure against it is not misleading. |
| `test_improvement_is_positive_for_a_poor_baseline` | A deliberately oversized baseline gives `result.improvement > 0`. |
| `test_improvement_can_be_negative_and_is_reported` | A baseline better than the optimizer's answer gives `result.improvement < 0`, and the negative value survives into the result rather than being clamped to zero. |
| `test_baseline_is_none_when_not_supplied` | Without a baseline, `result.baseline_x` is None, `result.baseline_objective` is None, and `result.improvement` is None. |

### Verification pass

| Test | Assertion |
|------|-----------|
| `test_selected_design_is_verified_at_denser_sampling` | `result.verified_report` is not None and its sample count is at least 4 times `len(result.report.q)`. |
| `test_verified_report_is_for_the_selected_design` | The verified report's `obs_mu1_min` and `obs_mu2_min` are no better than the optimization-time values, to within 1e-12. |
| `test_verification_can_flag_the_selected_design` | When the denser pass fails, `result.verified_report.feasible` is False while `result.report.feasible` is True, and the result still reports the design rather than hiding it. |

### Robustness

| Test | Assertion |
|------|-----------|
| `test_optimize_handles_a_degenerate_path` | A path of two identical points returns `found_feasible` False rather than raising. The reason recorded in the report is `degenerate`. |
| `test_optimize_does_not_mutate_the_config` | A deep copy of the `EvalConfig` taken before the call equals it afterwards, field for field. The copy must succeed, so the weights are a plain dict rather than a read-only proxy. |
| `test_deepcopy_of_the_config_succeeds` | `copy.deepcopy(EvalConfig())` returns a config whose `violation_weights` has the same keys and values. |

## Definition of done

- `python -m pytest tests/test_optimizer.py -v` exits 0 with all tests passing.
- `python -m pytest tests/ -v` exits 0, so tasks 01 and 02 stay green.
- No function in `optimizer.py` raises `NotImplementedError`.
- `optimizer.py` imports nothing from PySide6 or Qt.
- A run on the declared benchmark task finds a feasible design shorter than the declared baseline, or the absence of improvement is explained in the accompanying notes.
