from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from astar_solver import solve_snapshot_astar
from backtracking_solver import solve_snapshot_backtracking
from bdd_solver import create_bdd_solver_fn
from branch_and_bound_solver import solve_snapshot_branch_and_bound
from core import (
    HVACAction,
    RoomState,
    SystemConfig,
    action_power_kw,
    room_action_cost,
)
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

SOLVERS: List[Tuple[str, SolverFactory]] = [
    ("Naive_IF_Baseline", lambda _d: solve_snapshot_naive),
    ("Backtracking_Solver", lambda _d: solve_snapshot_backtracking),
    ("Branch_And_Bound", lambda _d: solve_snapshot_branch_and_bound),
    ("Dynamic_Programming", lambda _d: create_dp_solver_fn()),
    ("Entropy_Ordering", lambda _d: solve_snapshot_entropy),
    ("Time_Horizon_DP", lambda d: create_horizon_dp_solver_fn(d, horizon=1)),
    ("AStar_Search", lambda _d: solve_snapshot_astar),
    ("BDD_Rule_Graph", lambda _d: create_bdd_solver_fn()),
    ("Unified_Layered", lambda _d: create_hybrid_solver_fn()),
    ("Original_Four_Pipeline", lambda _d: create_original_four_pipeline_fn()),
]


def fmt_action(act: HVACAction) -> str:
    vent = "Open" if act.fresh_air_open else "Shut"
    return f"C{act.compressor}/F{act.fan}/V:{vent}/P{act.purifier}"


def build_scenarios() -> List[Tuple[str, str, SystemConfig, List[RoomState]]]:
    cfg_tight = SystemConfig(shared_power_cap_kw=8.0)

    # Scenario A: 4 hot, occupied, smoggy zones + 1 unoccupied room under 8.0 kW cap
    scen_a = [
        RoomState(indoor_temp=3, outdoor_temp=3, humidity=3, outdoor_pm25=3, occupancy=1, tariff_rate=2, safety_hazard=0),
        RoomState(indoor_temp=3, outdoor_temp=3, humidity=2, outdoor_pm25=3, occupancy=1, tariff_rate=2, safety_hazard=0),
        RoomState(indoor_temp=2, outdoor_temp=3, humidity=2, outdoor_pm25=2, occupancy=1, tariff_rate=2, safety_hazard=0),
        RoomState(indoor_temp=3, outdoor_temp=3, humidity=3, outdoor_pm25=3, occupancy=0, tariff_rate=2, safety_hazard=0),
        RoomState(indoor_temp=2, outdoor_temp=2, humidity=2, outdoor_pm25=2, occupancy=1, tariff_rate=1, safety_hazard=0),
    ]

    # Scenario B: Safety hazard in Room 1 + high thermal/PM2.5 demand in remaining rooms
    scen_b = [
        RoomState(indoor_temp=3, outdoor_temp=3, humidity=3, outdoor_pm25=2, occupancy=1, tariff_rate=1, safety_hazard=0),
        RoomState(indoor_temp=3, outdoor_temp=3, humidity=3, outdoor_pm25=3, occupancy=1, tariff_rate=1, safety_hazard=1),
        RoomState(indoor_temp=3, outdoor_temp=3, humidity=2, outdoor_pm25=2, occupancy=1, tariff_rate=1, safety_hazard=0),
        RoomState(indoor_temp=2, outdoor_temp=3, humidity=2, outdoor_pm25=2, occupancy=1, tariff_rate=1, safety_hazard=0),
        RoomState(indoor_temp=3, outdoor_temp=2, humidity=2, outdoor_pm25=1, occupancy=1, tariff_rate=1, safety_hazard=0),
    ]

    # Scenario C: Mixed outdoor micro-conditions (free-cooling potential vs. toxic outdoor air)
    scen_c = [
        RoomState(indoor_temp=3, outdoor_temp=1, humidity=1, outdoor_pm25=0, occupancy=1, tariff_rate=2, safety_hazard=0),
        RoomState(indoor_temp=3, outdoor_temp=3, humidity=3, outdoor_pm25=3, occupancy=1, tariff_rate=2, safety_hazard=0),
        RoomState(indoor_temp=1, outdoor_temp=1, humidity=1, outdoor_pm25=0, occupancy=1, tariff_rate=1, safety_hazard=0),
        RoomState(indoor_temp=2, outdoor_temp=3, humidity=2, outdoor_pm25=3, occupancy=1, tariff_rate=2, safety_hazard=0),
        RoomState(indoor_temp=2, outdoor_temp=2, humidity=1, outdoor_pm25=1, occupancy=0, tariff_rate=1, safety_hazard=0),
    ]

    return [
        (
            "Scenario A: Heatwave + Smog Contention",
            "4 occupied high-load zones + 1 unoccupied zone competing for 8.0 kW",
            cfg_tight,
            scen_a,
        ),
        (
            "Scenario B: Safety Hazard Override",
            "Room 1 has safety_hazard=1 (must shut down); remaining 4 zones share 8.0 kW",
            cfg_tight,
            scen_b,
        ),
        (
            "Scenario C: Free-Cooling vs. Polluted Peak Tariff",
            "Room 0 has cool/clean outdoor air (T_out=1, PM2.5=0); Rooms 1 & 3 face hot smog",
            cfg_tight,
            scen_c,
        ),
    ]


def run_walkthrough() -> None:
    scenarios = build_scenarios()
    all_results: Dict[str, List[Tuple[str, StepMetrics]]] = {}

    for title, desc, cfg, states in scenarios:
        print(f"\n{'=' * 112}")
        print(f"{title} | Cap = {cfg.shared_power_cap_kw:.1f} kW")
        print(f"Context: {desc}")
        print(f"{'-' * 112}")
        for idx, st in enumerate(states):
            print(
                f"  Room {idx}: T_in={st.indoor_temp}, T_out={st.outdoor_temp}, Hum={st.humidity}, "
                f"PM2.5={st.outdoor_pm25}, Occ={st.occupancy}, Tariff={st.tariff_rate}, Hazard={st.safety_hazard}"
            )
        print(f"{'-' * 112}")

        header = (
            f"{'Solver':<22} | {'Room 0':<15} | {'Room 1':<15} | {'Room 2':<15} | "
            f"{'Room 3':<15} | {'Room 4':<15} | {'Total kW':>8} | {'Cost':>7}"
        )
        print(header)
        print("-" * len(header))

        dataset = [states]
        scen_rows: List[Tuple[str, StepMetrics]] = []

        for name, factory in SOLVERS:
            solver_fn = factory(dataset)
            metrics = solver_fn(states, cfg, None)
            scen_rows.append((name, metrics))
            cells = [
                f"{fmt_action(metrics.actions[i])} ({action_power_kw(metrics.actions[i]):.2f})"
                for i in range(len(states))
            ]
            # Compact cell display: action string; power shown in chart & totals
            act_cells = [f"{fmt_action(metrics.actions[i]):<15}" for i in range(len(states))]
            print(
                f"{name:<22} | {act_cells[0]} | {act_cells[1]} | {act_cells[2]} | "
                f"{act_cells[3]} | {act_cells[4]} | {metrics.power_kw:>8.2f} | {metrics.cost:>7.3f}"
            )

        all_results[title] = scen_rows

    save_allocation_figure(scenarios, all_results)


def save_allocation_figure(
    scenarios: List[Tuple[str, str, SystemConfig, List[RoomState]]],
    all_results: Dict[str, List[Tuple[str, StepMetrics]]],
) -> None:
    out_dir = Path("plots_interactive")
    out_dir.mkdir(exist_ok=True)

    fig = make_subplots(
        rows=len(scenarios),
        cols=1,
        subplot_titles=[f"{t} (Cap = {cfg.shared_power_cap_kw:.1f} kW)" for t, _, cfg, _ in scenarios],
        vertical_spacing=0.10,
    )

    room_colors = ["#1d4ed8", "#dc2626", "#059669", "#d97706", "#7c3aed"]
    solver_names = [name for name, _ in SOLVERS]

    for row_idx, (title, _, cfg, states) in enumerate(scenarios, start=1):
        scen_rows = all_results[title]

        for r_i in range(len(states)):
            kw_vals = [action_power_kw(m.actions[r_i]) for _, m in scen_rows]
            hover_texts = [
                f"<b>{s_name}</b><br>"
                f"Room {r_i} Action: {fmt_action(m.actions[r_i])}<br>"
                f"Room {r_i} Power: {action_power_kw(m.actions[r_i]):.2f} kW<br>"
                f"Room {r_i} Cost: {room_action_cost(states[r_i], m.actions[r_i], cfg, None):.3f}<br>"
                f"Snapshot Total: {m.power_kw:.2f} kW | Cost: {m.cost:.3f}"
                for s_name, m in scen_rows
            ]

            fig.add_trace(
                go.Bar(
                    x=solver_names,
                    y=kw_vals,
                    name=f"Room {r_i}",
                    legendgroup=f"Room {r_i}",
                    showlegend=(row_idx == 1),
                    marker_color=room_colors[r_i],
                    hovertext=hover_texts,
                    hoverinfo="text",
                ),
                row=row_idx,
                col=1,
            )

        fig.add_hline(
            y=cfg.shared_power_cap_kw,
            line_dash="dash",
            line_color="#111827",
            annotation_text=f"Power Cap ({cfg.shared_power_cap_kw:.1f} kW)",
            annotation_position="top right",
            row=row_idx,
            col=1,
        )
        fig.update_yaxes(title_text="Allocated Power (kW)", range=[0, cfg.shared_power_cap_kw + 1.2], row=row_idx, col=1)

    fig.update_layout(
        barmode="stack",
        height=1050,
        title="Per-Room Power & Actuator Allocation Across Solvers (Hover Bars for Exact Actuator States)",
        template="plotly_white",
    )
    out_path = out_dir / "05_scenario_power_allocation.html"
    fig.write_html(out_path, include_plotlyjs="cdn")
    print(f"\nSaved interactive room-by-room actuator & power walkthrough chart to: {out_path.resolve()}")


if __name__ == "__main__":
    run_walkthrough()