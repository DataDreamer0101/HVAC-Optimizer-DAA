from typing import Callable, Dict, List, Optional
from astar_solver import solve_snapshot_astar
from backtracking_solver import solve_snapshot_backtracking
from bdd_solver import create_bdd_solver_fn
from branch_and_bound_solver import solve_snapshot_branch_and_bound
from core import HVACAction, RoomState, SystemConfig
from dataset_generator import generate_multi_zone_dataset
from dp_solver import create_dp_solver_fn
from entropy_solver import solve_snapshot_entropy
from horizon_dp_solver import create_horizon_dp_solver_fn
from hybrid_solver import create_hybrid_solver_fn
from naive_solver import StepMetrics, solve_snapshot_naive
from original_four_pipeline import create_original_four_pipeline_fn


def run_solver_benchmark(
    name: str,
    solver_fn: Callable[[List[RoomState], SystemConfig, Optional[List[HVACAction]]], StepMetrics],
    dataset: List[List[RoomState]],
    cfg: SystemConfig,
    track_prev_action: bool = True,
) -> Dict[str, float]:
    total_if = 0
    total_evals = 0
    total_pruned = 0
    total_cost = 0.0
    total_power = 0.0
    total_ms = 0.0
    max_power = 0.0
    cap_violations = 0

    prev_actions: Optional[List[HVACAction]] = None

    for snapshot in dataset:
        metrics = solver_fn(snapshot, cfg, prev_actions)
        total_if += metrics.if_checks
        total_evals += metrics.candidate_evals
        total_pruned += metrics.pruned_count
        total_cost += metrics.cost
        total_power += metrics.power_kw
        total_ms += metrics.elapsed_ms
        if metrics.power_kw > max_power:
            max_power = metrics.power_kw
        if metrics.power_kw > cfg.shared_power_cap_kw + 1e-9:
            cap_violations += 1

        if track_prev_action:
            prev_actions = metrics.actions

    n = max(1, len(dataset))
    return {
        "solver": name,
        "steps": float(len(dataset)),
        "total_if_checks": float(total_if),
        "total_evals": float(total_evals),
        "total_pruned": float(total_pruned),
        "avg_cost": total_cost / n,
        "avg_power_kw": total_power / n,
        "max_power_kw": max_power,
        "cap_violations": float(cap_violations),
        "total_ms": total_ms,
    }


def print_results_table(title: str, rows: List[Dict[str, float]]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Solver':<22} | {'IF Checks':>10} | {'Evals':>8} | {'Pruned':>8} | "
        f"{'Avg Cost':>9} | {'Avg kW':>7} | {'Max kW':>7} | {'Viol':>4} | {'Time(ms)':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['solver']:<22} | {int(r['total_if_checks']):>10} | {int(r['total_evals']):>8} | "
            f"{int(r['total_pruned']):>8} | {r['avg_cost']:>9.3f} | {r['avg_power_kw']:>7.2f} | "
            f"{r['max_power_kw']:>7.2f} | {int(r['cap_violations']):>4} | {r['total_ms']:>9.2f}"
        )


if __name__ == "__main__":
    cfg = SystemConfig(shared_power_cap_kw=15.0)
    for num_rooms in (1, 5, 10):
        data = generate_multi_zone_dataset(num_samples=100, num_rooms=num_rooms, seed=42)
        naive_row = run_solver_benchmark("Naive_IF_Baseline", solve_snapshot_naive, data, cfg)
        bt_row = run_solver_benchmark("Backtracking_Solver", solve_snapshot_backtracking, data, cfg)
        bnb_row = run_solver_benchmark("Branch_And_Bound", solve_snapshot_branch_and_bound, data, cfg)
        dp_row = run_solver_benchmark("Dynamic_Programming", create_dp_solver_fn(), data, cfg)
        ent_row = run_solver_benchmark("Entropy_Ordering", solve_snapshot_entropy, data, cfg)
        hdp_row = run_solver_benchmark(
            "Time_Horizon_DP", create_horizon_dp_solver_fn(data, horizon=3), data, cfg
        )
        astar_row = run_solver_benchmark("AStar_Search", solve_snapshot_astar, data, cfg)
        bdd_row = run_solver_benchmark("BDD_Rule_Graph", create_bdd_solver_fn(), data, cfg)
        hyb_row = run_solver_benchmark("Unified_Layered", create_hybrid_solver_fn(), data, cfg)
        orig4_row = run_solver_benchmark(
            "Original_Four_Pipeline", create_original_four_pipeline_fn(), data, cfg
        )
        print_results_table(
            f"{num_rooms}-Room Benchmark (100 steps, Cap={cfg.shared_power_cap_kw} kW)",
            [
                naive_row,
                bt_row,
                bnb_row,
                dp_row,
                ent_row,
                hdp_row,
                astar_row,
                bdd_row,
                hyb_row,
                orig4_row,
            ],
        )