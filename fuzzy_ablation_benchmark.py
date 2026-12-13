from typing import Callable, List, Optional, Tuple
from bdd_solver import create_bdd_solver_fn
from benchmark import run_solver_benchmark
from core import HVACAction, RoomState, SystemConfig
from dataset_generator import generate_multi_zone_dataset
from dp_solver import create_dp_solver_fn
from fuzzy_solvers import (
    create_fuzzy_fis_baseline_fn,
    create_reduced_fuzzy_knapsack_fn,
    create_reduced_fuzzy_rulebase_fn,
)
from hybrid_solver import create_hybrid_solver_fn
from naive_solver import StepMetrics

SolverEntry = Tuple[
    str,
    Callable[[], Callable[[List[RoomState], SystemConfig, Optional[List[HVACAction]]], StepMetrics]],
]


def _compute_par(avg_kw: float, max_kw: float) -> float:
    return (max_kw / avg_kw) if avg_kw > 1e-9 else 0.0


def run_cap_ablation(solvers: List[SolverEntry]) -> None:
    dataset = generate_multi_zone_dataset(num_samples=100, num_rooms=10, seed=42)
    caps = [15.0, 12.0, 10.0]

    for cap in caps:
        cfg = SystemConfig(shared_power_cap_kw=cap)
        print(f"\n=== Fuzzy Logic & DAA Reduction Ablation (10 Rooms, 100 Steps, Cap = {cap:.1f} kW) ===")
        header = (
            f"{'Solver':<24} | {'Avg Cost':>8} | {'IF Checks':>10} | {'Evals':>9} | "
            f"{'Pruned':>9} | {'Avg kW':>7} | {'Max kW':>7} | {'PAR':>5} | {'Viol':>4} | {'Time (ms)':>9}"
        )
        print(header)
        print("-" * len(header))

        results = []
        for name, factory in solvers:
            res = run_solver_benchmark(name, factory(), dataset, cfg)
            results.append(res)
            par = _compute_par(res["avg_power_kw"], res["max_power_kw"])
            print(
                f"{res['solver']:<24} | {res['avg_cost']:>8.3f} | {int(res['total_if_checks']):>10,} | "
                f"{int(res['total_evals']):>9,} | {int(res['total_pruned']):>9,} | "
                f"{res['avg_power_kw']:>7.2f} | {res['max_power_kw']:>7.2f} | "
                f"{par:>5.2f} | {int(res['cap_violations']):>4} | {res['total_ms']:>9.2f}"
            )

        base_fis = next(r for r in results if r["solver"] == "Fuzzy_FIS_Baseline")
        red_fis = next(r for r in results if r["solver"] == "Reduced_Fuzzy_RuleBase")
        red_knap = next(r for r in results if r["solver"] == "Reduced_Fuzzy_Knapsack")

        if_drop = (1.0 - red_fis["total_if_checks"] / max(1.0, base_fis["total_if_checks"])) * 100.0
        cost_gain = (1.0 - red_knap["avg_cost"] / max(1e-9, base_fis["avg_cost"])) * 100.0
        print(
            f"Summary @ {cap:.1f} kW: Rule-base + alpha-cut reduction cut IF checks by {if_drop:.1f}% "
            f"(Fuzzy_FIS_Baseline -> Reduced_Fuzzy_RuleBase); Pareto-Pruned Fuzzy Knapsack reduced cost by {cost_gain:.1f}%."
        )


def run_room_scaling_ablation(solvers: List[SolverEntry]) -> None:
    room_counts = [5, 10, 15]
    cfg = SystemConfig(shared_power_cap_kw=15.0)
    print("\n=== Multi-Room Scaling Ablation (50 Steps, Cap = 15.0 kW) ===")
    header = (
        f"{'Rooms':>5} | {'Solver':<24} | {'Avg Cost':>8} | {'IF Checks':>10} | "
        f"{'Evals':>9} | {'PAR':>5} | {'Viol':>4} | {'Time (ms)':>9}"
    )
    print(header)
    print("-" * len(header))

    for n_rooms in room_counts:
        ds = generate_multi_zone_dataset(num_samples=50, num_rooms=n_rooms, seed=42)
        for name, factory in solvers:
            res = run_solver_benchmark(name, factory(), ds, cfg)
            par = _compute_par(res["avg_power_kw"], res["max_power_kw"])
            print(
                f"{n_rooms:>5} | {res['solver']:<24} | {res['avg_cost']:>8.3f} | "
                f"{int(res['total_if_checks']):>10,} | {int(res['total_evals']):>9,} | "
                f"{par:>5.2f} | {int(res['cap_violations']):>4} | {res['total_ms']:>9.2f}"
            )
        print("-" * len(header))


def main() -> None:
    solvers: List[SolverEntry] = [
        ("Fuzzy_FIS_Baseline", create_fuzzy_fis_baseline_fn),
        ("Reduced_Fuzzy_RuleBase", lambda: create_reduced_fuzzy_rulebase_fn(alpha_cut=0.25)),
        ("Reduced_Fuzzy_Knapsack", lambda: create_reduced_fuzzy_knapsack_fn(alpha_cut=0.25, fuzzy_blend=0.15)),
        ("BDD_Rule_Graph", create_bdd_solver_fn),
        ("Dynamic_Programming", create_dp_solver_fn),
        ("Unified_Layered", create_hybrid_solver_fn),
    ]
    run_cap_ablation(solvers)
    run_room_scaling_ablation(solvers)


if __name__ == "__main__":
    main()