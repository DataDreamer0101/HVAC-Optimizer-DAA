from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import plotly.graph_objects as go
from astar_solver import solve_snapshot_astar
from backtracking_solver import solve_snapshot_backtracking
from bdd_solver import create_bdd_solver_fn
from benchmark import run_solver_benchmark
from branch_and_bound_solver import solve_snapshot_branch_and_bound
from core import HVACAction, RoomState, SystemConfig
from dataset_generator import generate_multi_zone_dataset
from dp_solver import create_dp_solver_fn
from entropy_solver import solve_snapshot_entropy
from horizon_dp_solver import create_horizon_dp_solver_fn
from hybrid_solver import create_hybrid_solver_fn
from naive_solver import StepMetrics, solve_snapshot_naive
from original_four_pipeline import create_original_four_pipeline_fn

SolverFactory = Callable[
    [List[List[RoomState]]],
    Callable[[List[RoomState], SystemConfig, Optional[List[HVACAction]]], StepMetrics],
]

SOLVER_SPECS: List[Tuple[str, str, SolverFactory]] = [
    ("Naive_IF_Baseline", "Baseline / Local Rebalance", lambda _d: solve_snapshot_naive),
    ("Backtracking_Solver", "Constraint Search / Local Rebalance", lambda _d: solve_snapshot_backtracking),
    ("Branch_And_Bound", "Bound Search / Partial Allocation", lambda _d: solve_snapshot_branch_and_bound),
    ("Dynamic_Programming", "Exact DP / Knapsack", lambda _d: create_dp_solver_fn()),
    ("Entropy_Ordering", "Information-Theoretic Search / Local Rebalance", lambda _d: solve_snapshot_entropy),
    ("Time_Horizon_DP", "Multi-Step DP / Knapsack", lambda d: create_horizon_dp_solver_fn(d, horizon=3)),
    ("AStar_Search", "Heuristic State Search", lambda _d: solve_snapshot_astar),
    ("BDD_Rule_Graph", "Compiled Rule DAG / Local Rebalance", lambda _d: create_bdd_solver_fn()),
    ("Unified_Layered", "Composite (Rule DAG + Knapsack DP)", lambda _d: create_hybrid_solver_fn()),
    ("Original_Four_Pipeline", "Composite (4-Stage Sequential Pipeline)", lambda _d: create_original_four_pipeline_fn()),
]


def gather_benchmark_data() -> Tuple[Dict[int, List[Dict[str, float]]], Dict[float, List[Dict[str, float]]]]:
    cfg_15 = SystemConfig(shared_power_cap_kw=15.0)
    by_rooms: Dict[int, List[Dict[str, float]]] = {}
    for rooms in (1, 5, 10):
        data = generate_multi_zone_dataset(num_samples=100, num_rooms=rooms, seed=42)
        by_rooms[rooms] = [
            run_solver_benchmark(name, factory(data), data, cfg_15)
            for name, _, factory in SOLVER_SPECS
        ]

    data_10 = generate_multi_zone_dataset(num_samples=100, num_rooms=10, seed=42)
    by_cap: Dict[float, List[Dict[str, float]]] = {}
    for cap in (10.0, 12.0, 15.0):
        cfg_cap = SystemConfig(shared_power_cap_kw=cap)
        by_cap[cap] = [
            run_solver_benchmark(name, factory(data_10), data_10, cfg_cap)
            for name, _, factory in SOLVER_SPECS
        ]

    return by_rooms, by_cap


def build_cap_gap_chart(by_cap: Dict[float, List[Dict[str, float]]], out_dir: Path) -> None:
    caps = [10.0, 12.0, 15.0]
    fig = go.Figure()

    # Slight deterministic horizontal display offset per solver to prevent identical-point occlusion
    n_solvers = len(SOLVER_SPECS)
    offsets = [-0.18 + i * (0.36 / max(1, n_solvers - 1)) for i in range(n_solvers)]

    for idx, (name, paradigm, _) in enumerate(SOLVER_SPECS):
        x_vals: List[float] = []
        gap_pcts: List[float] = []
        hover_texts: List[str] = []

        for cap in caps:
            rows = by_cap[cap]
            min_cost = min(r["avg_cost"] for r in rows)
            row = next(r for r in rows if r["solver"] == name)
            gap_pct = ((row["avg_cost"] - min_cost) / min_cost) * 100.0 if min_cost > 0 else 0.0

            x_vals.append(cap + offsets[idx])
            gap_pcts.append(gap_pct)
            hover_texts.append(
                f"<b>{name}</b> ({paradigm})<br>"
                f"Power Cap: {cap:.1f} kW<br>"
                f"Avg Cost: {row['avg_cost']:.3f} (Best: {min_cost:.3f}, +{gap_pct:.2f}%)<br>"
                f"Avg / Max Power: {row['avg_power_kw']:.2f} / {row['max_power_kw']:.2f} kW<br>"
                f"Cap Violations: {int(row['cap_violations'])} | Time: {row['total_ms']:.2f} ms"
            )

        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=gap_pcts,
                mode="lines+markers",
                name=name,
                hovertext=hover_texts,
                hoverinfo="text",
                marker=dict(size=8),
            )
        )

    fig.update_layout(
        title="10-Room Optimality Gap (% Above Best Cost) Across Shared Power Caps",
        xaxis=dict(
            title="Shared Power Cap (kW) [markers slightly offset horizontally for visibility]",
            tickvals=caps,
            ticktext=[f"{c:.1f} kW" for c in caps],
        ),
        yaxis=dict(title="Cost Gap Above Best Solver (%)"),
        template="plotly_white",
        legend=dict(orientation="v"),
    )
    fig.write_html(out_dir / "01_cap_contention_cost_delta.html", include_plotlyjs="cdn")


def build_pruning_eval_chart(rows_10: List[Dict[str, float]], out_dir: Path) -> None:
    fig = go.Figure()

    for name, paradigm, _ in SOLVER_SPECS:
        row = next(r for r in rows_10 if r["solver"] == name)
        evals = max(1.0, row["total_evals"])
        if_checks = max(1.0, row["total_if_checks"])
        pruned = max(0.0, row["total_pruned"])
        # Scale marker radius smoothly while keeping zero-prune solvers visible
        marker_size = 10.0 + 26.0 * ((pruned / 3_500_000.0) ** 0.45)

        hover = (
            f"<b>{name}</b> ({paradigm})<br>"
            f"Candidate Evals: {int(row['total_evals']):,}<br>"
            f"IF Checks: {int(row['total_if_checks']):,}<br>"
            f"Pruned: {int(row['total_pruned']):,}<br>"
            f"Avg Cost: {row['avg_cost']:.3f} | Time: {row['total_ms']:.2f} ms"
        )

        fig.add_trace(
            go.Scatter(
                x=[evals],
                y=[if_checks],
                mode="markers+text",
                name=name,
                text=[name.replace("_Solver", "").replace("_Baseline", "")],
                textposition="top center",
                hovertext=[hover],
                hoverinfo="text",
                marker=dict(size=marker_size, opacity=0.82, line=dict(width=1.2, color="#1f2937")),
            )
        )

    fig.update_layout(
        title="Search Effort Space: Candidate Evaluations vs. IF Checks (10 Rooms, 15.0 kW; Bubble = Pruned)",
        xaxis=dict(title="Candidate Evaluations (Log Scale)", type="log"),
        yaxis=dict(title="IF / Rule Checks (Log Scale)", type="log"),
        template="plotly_white",
    )
    fig.write_html(out_dir / "02_pruning_vs_eval_efficiency.html", include_plotlyjs="cdn")


def build_cost_latency_frontier(rows_10: List[Dict[str, float]], out_dir: Path) -> None:
    fig = go.Figure()

    for name, paradigm, _ in SOLVER_SPECS:
        row = next(r for r in rows_10 if r["solver"] == name)
        hover = (
            f"<b>{name}</b> ({paradigm})<br>"
            f"Avg Cost: {row['avg_cost']:.3f}<br>"
            f"Total Runtime: {row['total_ms']:.2f} ms (100 steps)<br>"
            f"Avg Power: {row['avg_power_kw']:.2f} kW | Violations: {int(row['cap_violations'])}<br>"
            f"Evals: {int(row['total_evals']):,} | IF Checks: {int(row['total_if_checks']):,}"
        )

        fig.add_trace(
            go.Scatter(
                x=[row["total_ms"]],
                y=[row["avg_cost"]],
                mode="markers+text",
                name=name,
                text=[name],
                textposition="top right",
                hovertext=[hover],
                hoverinfo="text",
                marker=dict(size=11),
            )
        )

    fig.update_layout(
        title="Empirical Cost vs. Wall-Clock Latency (10 Rooms, 100 Steps, Cap = 15.0 kW)",
        xaxis=dict(title="Total Wall-Clock Runtime (ms, Log Scale; includes Python/caching overhead)", type="log"),
        yaxis=dict(title="Average Objective Cost (Lower is Better)"),
        template="plotly_white",
    )
    fig.write_html(out_dir / "03_cost_vs_latency_tradeoff.html", include_plotlyjs="cdn")


def build_room_scale_trajectories(by_rooms: Dict[int, List[Dict[str, float]]], out_dir: Path) -> None:
    rooms_list = [1, 5, 10]
    fig = go.Figure()

    for name, paradigm, _ in SOLVER_SPECS:
        costs = [
            next(r["avg_cost"] for r in by_rooms[rm] if r["solver"] == name)
            for rm in rooms_list
        ]
        hover = [
            f"<b>{name}</b> ({paradigm})<br>"
            f"Rooms: {rm} | Avg Cost: {c:.3f} (Cap = 15.0 kW)"
            for rm, c in zip(rooms_list, costs)
        ]
        fig.add_trace(
            go.Scatter(
                x=[f"{rm} Room{'s' if rm > 1 else ''}" for rm in rooms_list],
                y=costs,
                mode="lines+markers",
                name=name,
                hovertext=hover,
                hoverinfo="text",
                marker=dict(size=9),
            )
        )

    fig.update_layout(
        title="Average Cost Scaling Across Zone Counts (Cap = 15.0 kW, 100 Steps)",
        xaxis=dict(title="Number of Rooms"),
        yaxis=dict(title="Average Objective Cost"),
        template="plotly_white",
    )
    fig.write_html(out_dir / "04_room_scale_cost_profiles.html", include_plotlyjs="cdn")


def main() -> None:
    out_dir = Path("plots_interactive")
    out_dir.mkdir(exist_ok=True)

    by_rooms, by_cap = gather_benchmark_data()
    build_cap_gap_chart(by_cap, out_dir)
    build_pruning_eval_chart(by_rooms[10], out_dir)
    build_cost_latency_frontier(by_rooms[10], out_dir)
    build_room_scale_trajectories(by_rooms, out_dir)

    print(f"Saved 4 interactive HTML charts to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()