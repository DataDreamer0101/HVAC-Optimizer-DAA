from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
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

SOLVER_ORDER: List[Tuple[str, SolverFactory]] = [
    ("Naive_IF_Baseline", lambda _d: solve_snapshot_naive),
    ("Backtracking_Solver", lambda _d: solve_snapshot_backtracking),
    ("Branch_And_Bound", lambda _d: solve_snapshot_branch_and_bound),
    ("Dynamic_Programming", lambda _d: create_dp_solver_fn()),
    ("Entropy_Ordering", lambda _d: solve_snapshot_entropy),
    ("Time_Horizon_DP", lambda d: create_horizon_dp_solver_fn(d, horizon=3)),
    ("AStar_Search", lambda _d: solve_snapshot_astar),
    ("BDD_Rule_Graph", lambda _d: create_bdd_solver_fn()),
    ("Unified_Layered", lambda _d: create_hybrid_solver_fn()),
    ("Original_Four_Pipeline", lambda _d: create_original_four_pipeline_fn()),
]

SHORT_LABELS: Dict[str, str] = {
    "Naive_IF_Baseline": "Naive IF",
    "Backtracking_Solver": "Backtrack",
    "Branch_And_Bound": "B&B",
    "Dynamic_Programming": "DP",
    "Entropy_Ordering": "Entropy",
    "Time_Horizon_DP": "Horizon DP",
    "AStar_Search": "A*",
    "BDD_Rule_Graph": "BDD Rules",
    "Unified_Layered": "Unified",
    "Original_Four_Pipeline": "4-Stage Pipe",
}


def collect_all_metrics() -> Tuple[Dict[int, List[Dict[str, float]]], Dict[float, List[Dict[str, float]]]]:
    cfg_15 = SystemConfig(shared_power_cap_kw=15.0)
    by_rooms: Dict[int, List[Dict[str, float]]] = {}
    for rooms in (1, 5, 10):
        data = generate_multi_zone_dataset(num_samples=100, num_rooms=rooms, seed=42)
        by_rooms[rooms] = [
            run_solver_benchmark(name, factory(data), data, cfg_15)
            for name, factory in SOLVER_ORDER
        ]

    data_10 = generate_multi_zone_dataset(num_samples=100, num_rooms=10, seed=42)
    by_cap: Dict[float, List[Dict[str, float]]] = {}
    for cap in (10.0, 12.0, 15.0):
        cfg_cap = SystemConfig(shared_power_cap_kw=cap)
        by_cap[cap] = [
            run_solver_benchmark(name, factory(data_10), data_10, cfg_cap)
            for name, factory in SOLVER_ORDER
        ]

    return by_rooms, by_cap


def save_cost_vs_cap_chart(by_cap: Dict[float, List[Dict[str, float]]], out_dir: Path) -> None:
    caps = [10.0, 12.0, 15.0]
    fig, ax = plt.subplots(figsize=(10, 5.5))

    for name, _ in SOLVER_ORDER:
        costs = [
            next(r["avg_cost"] for r in by_cap[c] if r["solver"] == name)
            for c in caps
        ]
        lw = 2.6 if name in ("Unified_Layered", "Dynamic_Programming", "AStar_Search", "BDD_Rule_Graph") else 1.5
        marker = "o" if name in ("Unified_Layered", "Dynamic_Programming", "BDD_Rule_Graph") else "s"
        ax.plot(caps, costs, marker=marker, linewidth=lw, label=SHORT_LABELS[name])

    ax.set_title("10-Room Average Cost vs. Shared Power Cap (100 Steps)")
    ax.set_xlabel("Shared Power Cap (kW)")
    ax.set_ylabel("Average Cost (Lower is Better)")
    ax.set_xticks(caps)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "01_cost_vs_power_cap.png", dpi=200)
    plt.close(fig)


def save_complexity_and_latency_charts(
    rows_10: List[Dict[str, float]], out_dir: Path
) -> None:
    names = [SHORT_LABELS[r["solver"]] for r in rows_10]
    if_checks = [r["total_if_checks"] for r in rows_10]
    evals = [r["total_evals"] for r in rows_10]
    times = [r["total_ms"] for r in rows_10]

    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].bar(x, if_checks, color="#2563eb")
    axes[0].set_yscale("log")
    axes[0].set_title("IF Checks (Log Scale, 10 Rooms)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=35, ha="right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(x, evals, color="#0d9488")
    axes[1].set_yscale("log")
    axes[1].set_title("Candidate Evals (Log Scale, 10 Rooms)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=35, ha="right")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    axes[2].bar(x, times, color="#d97706")
    axes[2].set_yscale("log")
    axes[2].set_title("Total Runtime ms (Log Scale, 10 Rooms)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=35, ha="right")
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_dir / "02_complexity_and_runtime.png", dpi=200)
    plt.close(fig)


def save_pareto_scatter(rows_10: List[Dict[str, float]], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for r in rows_10:
        solver = r["solver"]
        label = SHORT_LABELS[solver]
        x_val = r["total_ms"]
        y_val = r["avg_cost"]
        ax.scatter(x_val, y_val, s=90)
        ax.annotate(
            f"{label} ({y_val:.2f})",
            (x_val, y_val),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
        )

    ax.set_xscale("log")
    ax.set_title("Cost vs. Runtime Trade-Off (10 Rooms, Cap = 15.0 kW)")
    ax.set_xlabel("Total Runtime (ms, Log Scale — Left is Faster)")
    ax.set_ylabel("Average Cost (Lower is Better)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "03_cost_vs_runtime_pareto.png", dpi=200)
    plt.close(fig)


def save_scaling_heatmap(
    by_rooms: Dict[int, List[Dict[str, float]]], out_dir: Path
) -> None:
    room_counts = [1, 5, 10]
    solver_names = [name for name, _ in SOLVER_ORDER]
    matrix = np.zeros((len(solver_names), len(room_counts)))

    for i, name in enumerate(solver_names):
        for j, r_cnt in enumerate(room_counts):
            row = next(r for r in by_rooms[r_cnt] if r["solver"] == name)
            matrix[i, j] = row["avg_cost"]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(matrix, cmap="YlGnBu_r", aspect="auto")

    ax.set_xticks(np.arange(len(room_counts)))
    ax.set_xticklabels([f"{r} Room{'s' if r > 1 else ''}" for r in room_counts])
    ax.set_yticks(np.arange(len(solver_names)))
    ax.set_yticklabels([SHORT_LABELS[n] for n in solver_names])
    ax.set_title("Average Cost Across Room Scales (Cap = 15.0 kW)")

    for i in range(len(solver_names)):
        for j in range(len(room_counts)):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", color="black", fontsize=8.5)

    fig.colorbar(im, ax=ax, label="Average Cost")
    fig.tight_layout()
    fig.savefig(out_dir / "04_cost_scaling_heatmap.png", dpi=200)
    plt.close(fig)


def main() -> None:
    out_dir = Path("plots")
    out_dir.mkdir(exist_ok=True)

    by_rooms, by_cap = collect_all_metrics()
    save_cost_vs_cap_chart(by_cap, out_dir)
    save_complexity_and_latency_charts(by_rooms[10], out_dir)
    save_pareto_scatter(by_rooms[10], out_dir)
    save_scaling_heatmap(by_rooms, out_dir)

    print(f"Saved 4 charts to: {out_dir.resolve()}")
    print("  - 01_cost_vs_power_cap.png")
    print("  - 02_complexity_and_runtime.png")
    print("  - 03_cost_vs_runtime_pareto.png")
    print("  - 04_cost_scaling_heatmap.png")


if __name__ == "__main__":
    main()