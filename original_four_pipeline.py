import time
from typing import Dict, List, Optional, Tuple
from backtracking_solver import solve_room_backtracking
from branch_and_bound_solver import solve_room_branch_and_bound
from core import (
    HVACAction,
    RoomState,
    SHUTDOWN_ACTION,
    SystemConfig,
    action_power_kw,
    is_action_feasible,
    room_action_cost,
    snapshot_power_kw,
)
from dp_solver import _to_power_units
from entropy_solver import ALL_ACTIONS
from naive_solver import StepMetrics, solve_room_naive_if

FrontierEntry = Tuple[int, float, HVACAction]


class OriginalFourPipeline:
    """
    Sequential 4-stage pipeline built from the original four DAA approaches:
      Stage 1: Naive IF checks / baseline action evaluation (`solve_room_naive_if`)
      Stage 2: Backtracking feasibility pruning (`solve_room_backtracking`)
      Stage 3: Branch & Bound cost lower-bound filtering (`solve_room_branch_and_bound`)
      Stage 4: Pareto frontier + Knapsack DP under the shared kW cap
    """

    def __init__(self) -> None:
        self.frontier_cache: Dict[Tuple[RoomState, Optional[HVACAction]], List[FrontierEntry]] = {}

    def _stage1_to_3_candidates(
        self,
        state: RoomState,
        cfg: SystemConfig,
        prev_action: Optional[HVACAction],
    ) -> Tuple[List[HVACAction], int, int, int]:
        if_checks = 0
        evals = 0
        pruned = 0

        # Stage 1: Naive baseline pass
        _, _, n_if, n_evals, n_pruned = solve_room_naive_if(state, cfg, prev_action)
        if_checks += n_if
        evals += n_evals
        pruned += n_pruned

        # Stage 2: Backtracking feasibility pass
        _, _, b_if, b_evals, b_pruned = solve_room_backtracking(state, cfg, prev_action)
        if_checks += b_if
        evals += b_evals
        pruned += b_pruned

        # Stage 3: Branch & Bound pass to get tight cost bound + feasible actions
        bnb_action, bnb_cost, bb_if, bb_evals, bb_pruned = solve_room_branch_and_bound(
            state, cfg, prev_action
        )
        if_checks += bb_if
        evals += bb_evals
        pruned += bb_pruned

        if_checks += 1
        if state.safety_hazard == 1:
            return [SHUTDOWN_ACTION], if_checks, evals, pruned

        bound_cutoff = bnb_cost * 1.35 + 0.25
        surviving: List[HVACAction] = []
        for act in ALL_ACTIONS:
            if_checks += 1
            ok, _ = is_action_feasible(state, act)
            if not ok:
                pruned += 1
                continue
            evals += 1
            c = room_action_cost(state, act, cfg, prev_action)
            if_checks += 1
            if act == bnb_action or c <= bound_cutoff:
                surviving.append(act)
            else:
                pruned += 1

        if not surviving:
            surviving = [bnb_action]

        return surviving, if_checks, evals, pruned

    def _get_room_frontier(
        self,
        state: RoomState,
        cfg: SystemConfig,
        prev_action: Optional[HVACAction],
    ) -> Tuple[List[FrontierEntry], int, int, int]:
        key = (state, prev_action)
        cached = self.frontier_cache.get(key)
        if cached is not None:
            return cached, 1, 0, 128

        candidates, if_checks, evals, pruned = self._stage1_to_3_candidates(state, cfg, prev_action)

        best_by_units: Dict[int, Tuple[float, HVACAction]] = {}
        for act in candidates:
            evals += 1
            cost = room_action_cost(state, act, cfg, prev_action)
            units = _to_power_units(action_power_kw(act))
            if_checks += 1
            existing = best_by_units.get(units)
            if existing is None or cost < existing[0]:
                best_by_units[units] = (cost, act)
            else:
                pruned += 1

        frontier: List[FrontierEntry] = []
        running_min_cost = float("inf")
        for units in sorted(best_by_units.keys()):
            cost, act = best_by_units[units]
            if_checks += 1
            if cost < running_min_cost - 1e-12:
                frontier.append((units, cost, act))
                running_min_cost = cost
            else:
                pruned += 1

        if not frontier:
            cost = room_action_cost(state, SHUTDOWN_ACTION, cfg, prev_action)
            frontier.append((0, cost, SHUTDOWN_ACTION))

        self.frontier_cache[key] = frontier
        return frontier, if_checks, evals, pruned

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
            frontier, r_if, r_evals, r_pruned = self._get_room_frontier(st, cfg, prev)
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
            total_cost = room_action_cost(
                states[0],
                chosen_actions[0],
                cfg,
                prev_actions[0] if prev_actions and len(prev_actions) > 0 else None,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return StepMetrics(
                actions=chosen_actions,
                cost=total_cost,
                power_kw=snapshot_power_kw(chosen_actions),
                if_checks=if_checks,
                candidate_evals=candidate_evals,
                pruned_count=pruned_count,
                elapsed_ms=elapsed_ms,
            )

        # Stage 4: Knapsack DP across rooms under shared power cap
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

        total_cost = sum(
            room_action_cost(
                states[i],
                chosen_actions[i],
                cfg,
                prev_actions[i] if prev_actions and i < len(prev_actions) else None,
            )
            for i in range(num_rooms)
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return StepMetrics(
            actions=chosen_actions,
            cost=total_cost,
            power_kw=snapshot_power_kw(chosen_actions),
            if_checks=if_checks,
            candidate_evals=candidate_evals,
            pruned_count=pruned_count,
            elapsed_ms=elapsed_ms,
        )


def create_original_four_pipeline_fn():
    pipeline = OriginalFourPipeline()
    return pipeline.solve_snapshot