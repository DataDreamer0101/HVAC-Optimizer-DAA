from typing import Callable, Dict, List, Optional, Tuple
from astar_solver import solve_snapshot_astar
from backtracking_solver import solve_snapshot_backtracking
from bdd_solver import create_bdd_solver_fn
from benchmark import print_results_table, run_solver_benchmark
from branch_and_bound_solver import solve_snapshot_branch_and_bound
from core import HVACAction, RoomState, SHUTDOWN_ACTION, SystemConfig, snapshot_power_kw
from dataset_generator import generate_multi_zone_dataset
from dp_solver import create_dp_solver_fn
from entropy_solver import solve_snapshot_entropy
from horizon_dp_solver import create_horizon_dp_solver_fn
from hybrid_solver import create_hybrid_solver_fn
from naive_solver import StepMetrics, solve_snapshot_naive
from original_four_pipeline import create_original_four_pipeline_fn

SolverFactory = Callable[[List[List[RoomState]]], Callable[[List[RoomState], SystemConfig, Optional[List[HVACAction]]], StepMetrics]]


def get_all_solver_factories() -> List[Tuple[str, SolverFactory]]:
    return [
        ("Naive_IF_Baseline", lambda _data: solve_snapshot_naive),
        ("Backtracking_Solver", lambda _data: solve_snapshot_backtracking),
        ("Branch_And_Bound", lambda _data: solve_snapshot_branch_and_bound),
        ("Dynamic_Programming", lambda _data: create_dp_solver_fn()),
        ("Entropy_Ordering", lambda _data: solve_snapshot_entropy),
        ("Time_Horizon_DP", lambda data: create_horizon_dp_solver_fn(data, horizon=3)),
        ("AStar_Search", lambda _data: solve_snapshot_astar),
        ("BDD_Rule_Graph", lambda _data: create_bdd_solver_fn()),
        ("Unified_Layered", lambda _data: create_hybrid_solver_fn()),
        ("Original_Four_Pipeline", lambda _data: create_original_four_pipeline_fn()),
    ]


def test_safety_hazard_override() -> None:
    print("\n=== Edge Case 1: Safety Hazard Override Verification ===")
    cfg = SystemConfig(shared_power_cap_kw=15.0)
    # Mix of hazardous rooms (safety_hazard=1) and high-demand occupied rooms
    hazard_snapshot = [
        RoomState(indoor_temp=3, outdoor_temp=3, humidity=3, outdoor_pm25=2, occupancy=1, tariff_rate=0, safety_hazard=1),
        RoomState(indoor_temp=3, outdoor_temp=3, humidity=3, outdoor_pm25=2, occupancy=1, tariff_rate=0, safety_hazard=0),
        RoomState(indoor_temp=2, outdoor_temp=2, humidity=2, outdoor_pm25=1, occupancy=1, tariff_rate=1, safety_hazard=1),
        RoomState(indoor_temp=3, outdoor_temp=3, humidity=3, outdoor_pm25=3, occupancy=1, tariff_rate=2, safety_hazard=0),
    ]
    dataset = [hazard_snapshot]

    failures: List[str] = []
    for name, factory in get_all_solver_factories():
        solver_fn = factory(dataset)
        metrics = solver_fn(hazard_snapshot, cfg, None)
        for idx, st in enumerate(hazard_snapshot):
            if st.safety_hazard == 1 and metrics.actions[idx] != SHUTDOWN_ACTION:
                failures.append(f"{name} failed hazard shutdown on room {idx}: got {metrics.actions[idx]}")
        if metrics.power_kw > cfg.shared_power_cap_kw + 1e-9:
            failures.append(f"{name} exceeded cap during hazard test: {metrics.power_kw:.2f} kW")

    if failures:
        for f in failures:
            print("FAIL:", f)
        raise AssertionError("Safety hazard verification failed.")
    print("PASS: All 10 solvers enforced SHUTDOWN_ACTION on every hazardous room with 0 cap violations.")


def test_extreme_boundary_caps() -> None:
    print("\n=== Edge Case 2: Extreme Boundary States & Tight Caps (0.0 kW and 2.5 kW) ===")
    extreme_snapshot = [
        RoomState(indoor_temp=3, outdoor_temp=3, humidity=3, outdoor_pm25=3, occupancy=1, tariff_rate=2, safety_hazard=0),
        RoomState(indoor_temp=3, outdoor_temp=3, humidity=3, outdoor_pm25=3, occupancy=1, tariff_rate=2, safety_hazard=0),
        RoomState(indoor_temp=0, outdoor_temp=0, humidity=0, outdoor_pm25=0, occupancy=0, tariff_rate=0, safety_hazard=0),
        RoomState(indoor_temp=1, outdoor_temp=2, humidity=2, outdoor_pm25=2, occupancy=1, tariff_rate=1, safety_hazard=0),
    ]
    dataset = [extreme_snapshot]

    for cap in (0.0, 2.5):
        cfg = SystemConfig(shared_power_cap_kw=cap)
        for name, factory in get_all_solver_factories():
            solver_fn = factory(dataset)
            metrics = solver_fn(extreme_snapshot, cfg, None)
            actual_kw = snapshot_power_kw(metrics.actions)
            assert actual_kw <= cap + 1e-9, (
                f"{name} violated {cap} kW cap on extreme state: {actual_kw:.2f} kW"
            )
        print(f"PASS: All 10 solvers respected shared_power_cap_kw = {cap:.1f} kW on extreme boundary states.")


def run_power_cap_stress_sweep() -> None:
    data_10 = generate_multi_zone_dataset(num_samples=100, num_rooms=10, seed=42)
    for cap in (10.0, 12.0, 15.0):
        cfg = SystemConfig(shared_power_cap_kw=cap)
        rows: List[Dict[str, float]] = []
        for name, factory in get_all_solver_factories():
            rows.append(run_solver_benchmark(name, factory(data_10), data_10, cfg))
        print_results_table(
            f"Stress Test: 10-Room Power Cap Contention (Cap={cap:.1f} kW, 100 steps)",
            rows,
        )


def run_multi_seed_and_scale_check() -> None:
    cfg = SystemConfig(shared_power_cap_kw=15.0)
    print("\n=== Multi-Seed Consistency (10 Rooms, Cap=15.0 kW, Seeds: 7, 99, 2026) ===")
    summary_header = (
        f"{'Solver':<22} | {'Seed 7 Cost':>11} | {'Seed 99 Cost':>12} | "
        f"{'Seed 2026 Cost':>14} | {'Max Viol':>8}"
    )
    print(summary_header)
    print("-" * len(summary_header))

    seed_datasets = {
        s: generate_multi_zone_dataset(num_samples=100, num_rooms=10, seed=s)
        for s in (7, 99, 2026)
    }

    for name, factory in get_all_solver_factories():
        costs: Dict[int, float] = {}
        max_viol = 0
        for s, ds in seed_datasets.items():
            res = run_solver_benchmark(name, factory(ds), ds, cfg)
            costs[s] = res["avg_cost"]
            max_viol = max(max_viol, int(res["cap_violations"]))
        print(
            f"{name:<22} | {costs[7]:>11.3f} | {costs[99]:>12.3f} | "
            f"{costs[2026]:>14.3f} | {max_viol:>8}"
        )

    # 15-room scalability check (fast solvers + global DP/Unified)
    data_15 = generate_multi_zone_dataset(num_samples=50, num_rooms=15, seed=42)
    scale_rows: List[Dict[str, float]] = []
    for name, factory in get_all_solver_factories():
        if name in ("AStar_Search", "Time_Horizon_DP"):
            continue
        scale_rows.append(run_solver_benchmark(name, factory(data_15), data_15, cfg))
    print_results_table("Scale Stress Test: 15 Rooms (50 steps, Cap=15.0 kW)", scale_rows)


if __name__ == "__main__":
    test_safety_hazard_override()
    test_extreme_boundary_caps()
    run_power_cap_stress_sweep()
    run_multi_seed_and_scale_check()