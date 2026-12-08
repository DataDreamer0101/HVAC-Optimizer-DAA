import time
from typing import Dict, List, Optional, Tuple
from bdd_solver import CompiledRuleGraph
from core import (
    HVACAction,
    RoomState,
    SHUTDOWN_ACTION,
    SystemConfig,
    action_power_kw,
    room_action_cost,
    snapshot_power_kw,
)
from dp_solver import _to_power_units
from naive_solver import StepMetrics

FrontierEntry = Tuple[int, float, HVACAction]


class UnifiedLayeredSolver:
    """
    Two-layer DAA solver:
      Layer 1: CompiledRuleGraph filters feasible actions via 3 rule decision nodes.
      Layer 2: Per-room Pareto frontier + bottom-up knapsack DP enforces the shared kW cap
               and minimizes total multi-room cost globally.
    """

    def __init__(self) -> None:
        self.rule_graph = CompiledRuleGraph()
        self.frontier_cache: Dict[Tuple[RoomState, Optional[HVACAction]], List[FrontierEntry]] = {}

    def _get_pareto_frontier(
        self,
        state: RoomState,
        cfg: SystemConfig,
        prev_action: Optional[HVACAction],
    ) -> Tuple[List[FrontierEntry], int, int, int]:
        if_checks = 0
        candidate_evals = 0
        pruned_count = 0

        key = (state, prev_action)
        if_checks += 1
        cached = self.frontier_cache.get(key)
        if cached is not None:
            pruned_count += 128
            return cached, if_checks, candidate_evals, pruned_count

        # Layer 1: Rule graph lookup
        if_checks += 1
        hazard = state.safety_hazard == 1
        if_checks += 1
        comp_blocked = (state.occupancy == 0) or (state.indoor_temp <= 1)
        if_checks += 1
        fresh_air_blocked = (state.outdoor_pm25 >= 2) or (state.outdoor_temp >= state.indoor_temp)

        dag_key = (hazard, comp_blocked, fresh_air_blocked)
        if_checks += 1
        feasible_actions = self.rule_graph._terminal_sets.get(dag_key)
        if feasible_actions is None:
            feasible_actions = self.rule_graph._compile_leaf(
                hazard, comp_blocked, fresh_air_blocked
            )
            self.rule_graph._terminal_sets[dag_key] = feasible_actions

        pruned_count += max(0, 128 - len(feasible_actions))

        # Layer 2a: Best action per discretized power bucket
        best_by_units: Dict[int, Tuple[float, HVACAction]] = {}
        for act in feasible_actions:
            candidate_evals += 1
            cost = room_action_cost(state, act, cfg, prev_action)
            units = _to_power_units(action_power_kw(act))

            if_checks += 1
            existing = best_by_units.get(units)
            if existing is None or cost < existing[0]:
                best_by_units[units] = (cost, act)
            else:
                pruned_count += 1

        # Layer 2b: Pareto-optimal frontier (strictly lower cost as power increases)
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

        self.frontier_cache[key] = frontier
        return frontier, if_checks, candidate_evals, pruned_count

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

        frontiers: List[List[FrontierEntry]] = []
        for idx, st in enumerate(states):
            prev = prev_actions[idx] if prev_actions and idx < len(prev_actions) else None
            frontier, r_if, r_evals, r_pruned = self._get_pareto_frontier(st, cfg, prev)
            frontiers.append(frontier)
            if_checks += r_if
            candidate_evals += r_evals
            pruned_count += r_pruned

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

        # Layer 2c: Bottom-up knapsack DP across rooms under shared power cap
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
            p_u_row = parent_units[r + 1]
            p_a_row = parent_action[r + 1]
            room_frontier = frontiers[r]

            for used_u in range(cap_units + 1):
                base_cost = prev_row[used_u]
                if base_cost == INF:
                    continue

                for act_u, act_cost, act in room_frontier:
                    new_u = used_u + act_u
                    if new_u > cap_units:
                        break
                    candidate_evals += 1
                    new_cost = base_cost + act_cost
                    if_checks += 1
                    if new_cost < curr_row[new_u]:
                        curr_row[new_u] = new_cost
                        p_u_row[new_u] = used_u
                        p_a_row[new_u] = act

        best_total_cost = INF
        best_final_u = 0
        last_row = dp[num_rooms]
        for u in range(cap_units + 1):
            if_checks += 1
            if last_row[u] < best_total_cost:
                best_total_cost = last_row[u]
                best_final_u = u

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


def create_hybrid_solver_fn():
    solver = UnifiedLayeredSolver()
    return solver.solve_snapshot