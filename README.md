Here is a clean, report-ready `README.md` along with conventional commit messages for all of your project scripts so your GitHub repository is well-organized and easy to follow.

---

### `README.md`

```markdown
# Multi-Zone Smart Building HVAC Optimizer (DAA)

A Design and Analysis of Algorithms (DAA) benchmark suite for multi-room HVAC control balancing thermal comfort, indoor/outdoor air quality (PM2.5), and energy cost under a shared building power cap (`shared_power_cap_kw`, default `15.0 kW`).

## Problem Overview
Each room state (`RoomState`) is evaluated across `128` discrete `HVACAction` combinations (`4` compressor levels $\times$ `4` fan levels $\times$ `2` fresh-air vent states $\times$ `4` purifier levels), subject to safety shutdowns (`safety_hazard == 1`), feasibility constraints, temporal transition costs, and a building-wide power ceiling with zero cap violations (`Viol = 0`).

## Implemented Solvers & Pipelines
1. **`naive_solver.py` (`Naive_IF_Baseline`)**: Exhaustive nested `IF-ELSE` evaluation over all 128 candidate actions per room with post-hoc rebalancing (`rebalance_actions_to_cap`).
2. **`backtracking_solver.py` (`Backtracking_Solver`)**: Feasibility-pruned search eliminating invalid actuator states early.
3. **`branch_and_bound_solver.py` (`Branch_And_Bound`)**: Cost lower-bound pruning and cap cutoffs to trim suboptimal branches.
4. **`dp_solver.py` (`Dynamic_Programming`)**: Memoized per-room Pareto frontier (`0.05 kW` power buckets) paired with bottom-up knapsack DP across rooms.
5. **`entropy_solver.py` (`Entropy_Ordering`)**: Shannon information-gain branching order to minimize leaf evaluations.
6. **`horizon_dp_solver.py` (`Time_Horizon_DP`)**: Multi-step rolling lookahead dynamic programming across time steps.
7. **`astar_solver.py` (`AStar_Search`)**: Best-first search using $f(n) = g(n) + h(n)$ with state dominance pruning.
8. **`bdd_solver.py` (`BDD_Rule_Graph`)**: Compiled rule decision DAG evaluating core feasibility conditions once per room state to retrieve pre-compiled action sets.
9. **`hybrid_solver.py` (`Unified_Layered`)**: Two-layer composite solver combining `CompiledRuleGraph` feasibility lookup (Layer 1) with Pareto frontier filtering and knapsack DP (Layer 2).
10. **`original_four_pipeline.py` (`Original_Four_Pipeline`)**: Sequential 4-stage pipeline chaining baseline evaluation, backtracking, branch-and-bound candidate filtering, and knapsack DP.

## Project Structure
* `core.py` — Data structures (`RoomState`, `HVACAction`, `SystemConfig`), feasibility rules, cost model, power calculation, and cap rebalancing.
* `dataset_generator.py` — Deterministic multi-zone time-series snapshot generator (`generate_multi_zone_dataset`).
* `naive_solver.py` — `StepMetrics` definition and exhaustive `IF-ELSE` baseline solver.
* `backtracking_solver.py` — Backtracking solver.
* `branch_and_bound_solver.py` — Branch-and-bound solver.
* `dp_solver.py` — Pareto + knapsack dynamic programming solver.
* `entropy_solver.py` — Entropy-ordered search solver.
* `horizon_dp_solver.py` — Multi-step rolling horizon DP solver.
* `astar_solver.py` — A* search solver with dominance pruning.
* `bdd_solver.py` — Compiled rule DAG (`CompiledRuleGraph`) solver.
* `hybrid_solver.py` — `UnifiedLayeredSolver` two-layer pipeline.
* `original_four_pipeline.py` — `OriginalFourPipeline` four-stage sequential pipeline.
* `benchmark.py` — Multi-scale benchmark runner across 1, 5, and 10 rooms (`100` steps).
* `stress_test.py` — Edge-case verification (hazard override, boundary caps), power-cap contention sweep (`10.0`, `12.0`, `15.0 kW`), multi-seed checks, and 15-room scale test.
* `plot_results.py` — Generates visual comparison charts in `plots/`.

## Setup & Usage
Create and activate a virtual environment in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install matplotlib numpy

```

Run the benchmark, stress tests, and visualization scripts:

```powershell
python benchmark.py
python stress_test.py
python plot_results.py

```

## Key Benchmark Takeaways

* **Zero Cap Violations (`Viol = 0`):** All 10 solvers strictly enforce `shared_power_cap_kw` across 1, 5, 10, and 15 rooms, hazard overrides, and tight caps (`0.0 kW`, `2.5 kW`, `10.0 kW`, `12.0 kW`, `15.0 kW`).
* **Global Allocation Advantage:** Under contention on 10 rooms (`100` steps), global knapsack/search solvers (`Unified_Layered`, `Dynamic_Programming`, `Time_Horizon_DP`, `AStar_Search`) reduce average cost from `22.590` to `19.700` (`19.699` for `A*`) at `15.0 kW` (-12.8%), and from `31.429` to `22.582` at `10.0 kW` (-28.1%), with nearly identical average kW.
* **Best Overall Choice (`Unified_Layered`):** Matches global knapsack cost optimality while leveraging compiled rule lookups to reduce `IF Checks` and evaluations below standalone `Dynamic_Programming`.

```

---