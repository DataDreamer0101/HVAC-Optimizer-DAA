import time
from typing import List, Optional, Tuple
from core import (
    HVACAction,
    RoomState,
    SHUTDOWN_ACTION,
    SystemConfig,
    rebalance_actions_to_cap,
    room_action_cost,
    snapshot_power_kw,
)
from naive_solver import StepMetrics


def solve_room_backtracking(
    state: RoomState,
    cfg: SystemConfig,
    prev_action: Optional[HVACAction] = None,
) -> Tuple[HVACAction, float, int, int, int]:
    """
    Returns (best_action, best_cost, if_checks, candidate_evals, pruned_count)
    by building HVACAction incrementally and pruning invalid branches early.
    """
    if_checks = 0
    candidate_evals = 0
    pruned_count = 0

    best_action: Optional[HVACAction] = None
    best_cost = float("inf")

    # Early safety-hazard pruning: only SHUTDOWN_ACTION is valid
    if_checks += 1
    if state.safety_hazard == 1:
        candidate_evals += 1
        pruned_count += 127  # 128 total actions minus the 1 shutdown action
        cost = room_action_cost(state, SHUTDOWN_ACTION, cfg, prev_action)
        return SHUTDOWN_ACTION, cost, if_checks, candidate_evals, pruned_count

    # Pre-check whether compressor cooling is allowed for this state
    if_checks += 1
    compressor_blocked = (state.occupancy == 0) or (state.indoor_temp <= 1)

    # Pre-check whether opening the fresh-air damper is allowed for this state
    if_checks += 1
    fresh_air_blocked = (state.outdoor_pm25 >= 2) or (state.outdoor_temp >= state.indoor_temp)

    def backtrack(
        comp: Optional[int],
        fan: Optional[int],
        fresh_air: Optional[bool],
        purifier: Optional[int],
    ) -> None:
        nonlocal if_checks, candidate_evals, pruned_count, best_action, best_cost

        # Stage 1: Choose compressor (0..3)
        if comp is None:
            for c in (0, 1, 2, 3):
                if c > 0:
                    if_checks += 1
                    if compressor_blocked:
                        # Prunes all 32 leaf actions (4 fans * 2 damper * 4 purifiers) for this c
                        pruned_count += 32
                        continue
                backtrack(c, None, None, None)
            return

        # Stage 2: Choose fan (0..3)
        if fan is None:
            for f in (0, 1, 2, 3):
                backtrack(comp, f, None, None)
            return

        # Stage 3: Choose fresh_air_open (False, True)
        if fresh_air is None:
            for open_damper in (False, True):
                if open_damper:
                    if_checks += 1
                    if fresh_air_blocked:
                        # Prunes all 4 purifier leaf actions for this damper setting
                        pruned_count += 4
                        continue
                backtrack(comp, fan, open_damper, None)
            return

        # Stage 4: Choose purifier (0..3) and evaluate leaf action
        if purifier is None:
            for p in (0, 1, 2, 3):
                candidate_evals += 1
                act = HVACAction(
                    compressor=comp,
                    fan=fan,
                    fresh_air_open=fresh_air,
                    purifier=p,
                )
                cost = room_action_cost(state, act, cfg, prev_action)
                if_checks += 1
                if cost < best_cost:
                    best_cost = cost
                    best_action = act
            return

    backtrack(None, None, None, None)

    if best_action is None:
        best_action = SHUTDOWN_ACTION
        best_cost = room_action_cost(state, SHUTDOWN_ACTION, cfg, prev_action)

    return best_action, best_cost, if_checks, candidate_evals, pruned_count


def solve_snapshot_backtracking(
    states: List[RoomState],
    cfg: SystemConfig,
    prev_actions: Optional[List[HVACAction]] = None,
) -> StepMetrics:
    start = time.perf_counter()

    if_checks = 0
    candidate_evals = 0
    pruned_count = 0
    chosen_actions: List[HVACAction] = []

    for idx, st in enumerate(states):
        prev = prev_actions[idx] if prev_actions and idx < len(prev_actions) else None
        act, _, r_if, r_evals, r_pruned = solve_room_backtracking(st, cfg, prev)
        if_checks += r_if
        candidate_evals += r_evals
        pruned_count += r_pruned
        chosen_actions.append(act)

    adjusted_actions, rebal_checks, _ = rebalance_actions_to_cap(
        states, chosen_actions, cfg, prev_actions
    )
    if_checks += rebal_checks

    total_cost = sum(
        room_action_cost(
            states[i],
            adjusted_actions[i],
            cfg,
            prev_actions[i] if prev_actions and i < len(prev_actions) else None,
        )
        for i in range(len(states))
    )
    total_power = snapshot_power_kw(adjusted_actions)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return StepMetrics(
        actions=adjusted_actions,
        cost=total_cost,
        power_kw=total_power,
        if_checks=if_checks,
        candidate_evals=candidate_evals,
        pruned_count=pruned_count,
        elapsed_ms=elapsed_ms,
    )