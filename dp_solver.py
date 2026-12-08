import time
from typing import Dict, List, Optional, Tuple
from core import (
    HVACAction,
    RoomState,
    SHUTDOWN_ACTION,
    SystemConfig,
    action_power_kw,
    room_action_cost,
    snapshot_power_kw,
)
from naive_solver import StepMetrics

POWER_UNIT_KW = 0.05  # GCD of all actuator kW values (0.10, 0.15, 0.25, 0.30, 0.45, 0.50, 1.2, 2.5, 4.0)

# Frontier entry: (power_units, cost, action)
FrontierEntry = Tuple[int, float, HVACAction]


def _to_power_units(kw: float) -> int:
    return int(round(kw / POWER_UNIT_KW))


def _compute_room_pareto_frontier(
    state: RoomState,
    cfg: SystemConfig,
    prev_action: Optional[HVACAction],
) -> Tuple[List[FrontierEntry], int, int, int]:
    """
    Computes the Pareto-optimal (power_units, cost, action) frontier for a single room.
    Dominated actions (higher power AND higher/equal cost) are pruned immediately.
    Returns (frontier, if_checks, candidate_evals, pruned_count).
    """
    if_checks = 0
    candidate_evals = 0
    pruned_count = 0

    if_checks += 1
    if state.safety_hazard == 1:
        candidate_evals += 1
        pruned_count += 127
        cost = room_action_cost(state, SHUTDOWN_ACTION, cfg, prev_action)
        return [(0, cost, SHUTDOWN_ACTION)], if_checks, candidate_evals, pruned_count

    if_checks += 1
    compressor_blocked = (state.occupancy == 0) or (state.indoor_temp <= 1)

    if_checks += 1
    fresh_air_blocked = (state.outdoor_pm25 >= 2) or (state.outdoor_temp >= state.indoor_temp)

    best_by_units: Dict[int, Tuple[float, HVACAction]] = {}

    for c in (0, 1, 2, 3):
        if c > 0:
            if_checks += 1
            if compressor_blocked:
                pruned_count += 32
                continue

        for f in (0, 1, 2, 3):
            for open_damper in (False, True):
                if open_damper:
                    if_checks += 1
                    if fresh_air_blocked:
                        pruned_count += 4
                        continue

                for p in (0, 1, 2, 3):
                    act = HVACAction(
                        compressor=c,
                        fan=f,
                        fresh_air_open=open_damper,
                        purifier=p,
                    )
                    candidate_evals += 1
                    cost = room_action_cost(state, act, cfg, prev_action)
                    units = _to_power_units(action_power_kw(act))

                    if_checks += 1
                    existing = best_by_units.get(units)
                    if existing is None or cost < existing[0]:
                        best_by_units[units] = (cost, act)
                    else:
                        pruned_count += 1

    # Filter out Pareto-dominated power levels (where more power gives no lower cost)
    frontier: List[FrontierEntry] = []
    running_min_cost = float("inf")
    for units in sorted(best_by_units.keys()):
        cost, act = best_by_units[units]
        if_checks += 1
        if cost < running_min_cost - 1e-12:
            frontier.append((units, cost, act))
            running_min_cost = cost
        else:
            pruned_count += 1

    if not frontier:
        cost = room_action_cost(state, SHUTDOWN_ACTION, cfg, prev_action)
        frontier.append((0, cost, SHUTDOWN_ACTION))

    return frontier, if_checks, candidate_evals, pruned_count


class DynamicProgrammingSolver:
    """
    Stateful DP solver with memoization across snapshots + multi-room knapsack DP
    over discretized power capacity (0.05 kW units).
    """

    def __init__(self) -> None:
        self.memo: Dict[Tuple[RoomState, Optional[HVACAction]], List[FrontierEntry]] = {}

    def clear_cache(self) -> None:
        self.memo.clear()

    def solve_snapshot(
        self,
        states: List[RoomState],
        cfg: SystemConfig,
        prev_actions: Optional[List[HVACAction]] = None,
    ) -> StepMetrics:
        start = time.perf_counter()

        if_checks = 0
        candidate_evals = 0
        pruned_count = 0

        num_rooms = len(states)
        cap_units = _to_power_units(cfg.shared_power_cap_kw)

        # Stage 1: Retrieve or compute Pareto frontier for each room
        frontiers: List[List[FrontierEntry]] = []
        for idx, st in enumerate(states):
            prev = prev_actions[idx] if prev_actions and idx < len(prev_actions) else None
            key = (st, prev)

            if_checks += 1
            cached = self.memo.get(key)
            if cached is not None:
                frontiers.append(cached)
                pruned_count += 128  # Full 128-action room search avoided via memo hit
            else:
                frontier, r_if, r_evals, r_pruned = _compute_room_pareto_frontier(st, cfg, prev)
                self.memo[key] = frontier
                frontiers.append(frontier)
                if_checks += r_if
                candidate_evals += r_evals
                pruned_count += r_pruned

        # Fast path for single room: pick lowest-cost frontier entry within cap
        if num_rooms == 1:
            best_act = SHUTDOWN_ACTION
            best_cost = float("inf")
            for units, cost, act in frontiers[0]:
                if_checks += 1
                if units <= cap_units and cost < best_cost:
                    best_cost = cost
                    best_act = act
            chosen_actions = [best_act]
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return StepMetrics(
                actions=chosen_actions,
                cost=best_cost,
                power_kw=snapshot_power_kw(chosen_actions),
                if_checks=if_checks,
                candidate_evals=candidate_evals,
                pruned_count=pruned_count,
                elapsed_ms=elapsed_ms,
            )

        # Stage 2: Bottom-up Knapsack DP across rooms under shared power cap
        INF = float("inf")
        dp: List[List[float]] = [[INF] * (cap_units + 1) for _ in range(num_rooms + 1)]
        parent_units: List[List[int]] = [[-1] * (cap_units + 1) for _ in range(num_rooms + 1)]
        parent_action: List[List[Optional[HVACAction]]] = [
            [None] * (cap_units + 1) for _ in range(num_rooms + 1)
        ]
        dp[0][0] = 0.0

        for r in range(num_rooms):
            prev_row = dp[r]
            curr_row = dp[r + 1]
            p_units_row = parent_units[r + 1]
            p_act_row = parent_action[r + 1]
            room_frontier = frontiers[r]

            for used_u in range(cap_units + 1):
                base_cost = prev_row[used_u]
                if base_cost == INF:
                    continue

                for act_u, act_cost, act in room_frontier:
                    new_u = used_u + act_u
                    if new_u > cap_units:
                        break  # Frontier is sorted by power_units ascending
                    candidate_evals += 1
                    new_cost = base_cost + act_cost
                    if_checks += 1
                    if new_cost < curr_row[new_u]:
                        curr_row[new_u] = new_cost
                        p_units_row[new_u] = used_u
                        p_act_row[new_u] = act

        # Find best total power bucket <= cap_units
        best_total_cost = INF
        best_final_u = 0
        last_row = dp[num_rooms]
        for u in range(cap_units + 1):
            if_checks += 1
            if last_row[u] < best_total_cost:
                best_total_cost = last_row[u]
                best_final_u = u

        # Backtrack to reconstruct globally optimal per-room actions
        chosen_actions = [SHUTDOWN_ACTION] * num_rooms
        curr_u = best_final_u
        for r in range(num_rooms, 0, -1):
            act = parent_action[r][curr_u]
            chosen_actions[r - 1] = act if act is not None else SHUTDOWN_ACTION
            curr_u = parent_units[r][curr_u]

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return StepMetrics(
            actions=chosen_actions,
            cost=best_total_cost,
            power_kw=snapshot_power_kw(chosen_actions),
            if_checks=if_checks,
            candidate_evals=candidate_evals,
            pruned_count=pruned_count,
            elapsed_ms=elapsed_ms,
        )


def create_dp_solver_fn():
    """Factory returning a fresh memoized DP solver callable per benchmark run."""
    solver = DynamicProgrammingSolver()
    return solver.solve_snapshot