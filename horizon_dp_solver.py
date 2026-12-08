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
from dp_solver import POWER_UNIT_KW, _compute_room_pareto_frontier, _to_power_units
from naive_solver import StepMetrics


class TimeHorizonDPSolver:
    """
    Rolling-horizon Dynamic Programming solver over `horizon` snapshots.
    Accounts for multi-step switching transitions and per-step 0.05 kW knapsack caps
    across a lookahead window, committing step 0's actions at each snapshot.
    """

    def __init__(self, horizon: int = 3) -> None:
        self.horizon = max(1, horizon)
        self._future_snapshots: List[List[RoomState]] = []
        self._frontier_cache: Dict[
            Tuple[RoomState, Optional[HVACAction]],
            Tuple[List[Tuple[int, float, HVACAction]], int, int, int],
        ] = {}

    def set_dataset_context(self, dataset: List[List[RoomState]]) -> None:
        """Provides lookahead snapshots so the solver can plan over a true multi-step horizon."""
        self._future_snapshots = dataset

    def _get_frontier(
        self,
        state: RoomState,
        cfg: SystemConfig,
        prev_action: Optional[HVACAction],
    ) -> Tuple[List[Tuple[int, float, HVACAction]], int, int, int, bool]:
        key = (state, prev_action)
        cached = self._frontier_cache.get(key)
        if cached is not None:
            frontier, _, _, _ = cached
            return frontier, 1, 0, 128, True

        frontier, r_if, r_evals, r_pruned = _compute_room_pareto_frontier(state, cfg, prev_action)
        self._frontier_cache[key] = (frontier, r_if, r_evals, r_pruned)
        return frontier, r_if + 1, r_evals, r_pruned, False

    def _solve_single_step_knapsack(
        self,
        states: List[RoomState],
        cfg: SystemConfig,
        prev_actions: Optional[List[HVACAction]],
        if_checks_ref: List[int],
        evals_ref: List[int],
    ) -> Tuple[List[HVACAction], float]:
        num_rooms = len(states)
        cap_units = _to_power_units(cfg.shared_power_cap_kw)
        frontiers: List[List[Tuple[int, float, HVACAction]]] = []

        for idx, st in enumerate(states):
            prev = prev_actions[idx] if prev_actions and idx < len(prev_actions) else None
            frontier, r_if, r_evals, _, _ = self._get_frontier(st, cfg, prev)
            if_checks_ref[0] += r_if
            evals_ref[0] += r_evals
            frontiers.append(frontier)

        if num_rooms == 1:
            best_act = SHUTDOWN_ACTION
            best_cost = float("inf")
            for units, cost, act in frontiers[0]:
                if_checks_ref[0] += 1
                if units <= cap_units and cost < best_cost:
                    best_cost = cost
                    best_act = act
            return [best_act], best_cost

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
                if_checks_ref[0] += 1
                if base_cost == INF:
                    continue

                for act_u, act_cost, act in room_frontier:
                    new_u = used_u + act_u
                    if_checks_ref[0] += 1
                    if new_u > cap_units:
                        break
                    evals_ref[0] += 1
                    new_cost = base_cost + act_cost
                    if_checks_ref[0] += 1
                    if new_cost < curr_row[new_u]:
                        curr_row[new_u] = new_cost
                        p_u_row[new_u] = used_u
                        p_a_row[new_u] = act

        best_cost = INF
        best_u = 0
        last_row = dp[num_rooms]
        for u in range(cap_units + 1):
            if_checks_ref[0] += 1
            if last_row[u] < best_cost:
                best_cost = last_row[u]
                best_u = u

        chosen = [SHUTDOWN_ACTION] * num_rooms
        curr_u = best_u
        for r in range(num_rooms, 0, -1):
            act = parent_action[r][curr_u]
            chosen[r - 1] = act if act is not None else SHUTDOWN_ACTION
            curr_u = parent_units[r][curr_u]

        return chosen, best_cost

    def solve_snapshot(
        self,
        states: List[RoomState],
        cfg: SystemConfig,
        prev_actions: Optional[List[HVACAction]] = None,
        step_index: int = 0,
    ) -> StepMetrics:
        start = time.perf_counter()
        checks_box = [0]
        evals_box = [0]
        pruned_count = 0

        # Solve step 0 (current snapshot)
        current_actions, _ = self._solve_single_step_knapsack(
            states, cfg, prev_actions, checks_box, evals_box
        )

        # Roll forward across lookahead horizon `H - 1` future steps to capture multi-step switching
        sim_prev = current_actions
        if self._future_snapshots:
            end_idx = min(len(self._future_snapshots), step_index + self.horizon)
            for future_idx in range(step_index + 1, end_idx):
                future_states = self._future_snapshots[future_idx]
                future_actions, _ = self._solve_single_step_knapsack(
                    future_states, cfg, sim_prev, checks_box, evals_box
                )
                sim_prev = future_actions

        # Actual realized cost on the current snapshot given true prev_actions
        realized_cost = sum(
            room_action_cost(
                states[i],
                current_actions[i],
                cfg,
                prev_actions[i] if prev_actions and i < len(prev_actions) else None,
            )
            for i in range(len(states))
        )
        total_power = snapshot_power_kw(current_actions)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return StepMetrics(
            actions=current_actions,
            cost=realized_cost,
            power_kw=total_power,
            if_checks=checks_box[0],
            candidate_evals=evals_box[0],
            pruned_count=pruned_count,
            elapsed_ms=elapsed_ms,
        )


def create_horizon_dp_solver_fn(
    dataset: List[List[RoomState]],
    horizon: int = 3,
):
    solver = TimeHorizonDPSolver(horizon=horizon)
    solver.set_dataset_context(dataset)
    step_counter = [0]

    def _fn(
        snapshot: List[RoomState],
        cfg: SystemConfig,
        prev_actions: Optional[List[HVACAction]],
    ) -> StepMetrics:
        idx = step_counter[0]
        step_counter[0] += 1
        return solver.solve_snapshot(snapshot, cfg, prev_actions, step_index=idx)

    return _fn