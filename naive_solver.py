from dataclasses import dataclass
import time
from typing import List, Optional
from core import (
    HVACAction,
    RoomState,
    SHUTDOWN_ACTION,
    SystemConfig,
    action_power_kw,
    is_action_feasible,
    rebalance_actions_to_cap,
    room_action_cost,
    snapshot_power_kw,
)


@dataclass
class StepMetrics:
    actions: List[HVACAction]
    cost: float
    power_kw: float
    if_checks: int
    candidate_evals: int
    pruned_count: int
    elapsed_ms: float


def _all_candidate_actions() -> List[HVACAction]:
    """All 4 * 4 * 2 * 4 = 128 possible HVACAction combinations per room."""
    actions: List[HVACAction] = []
    for comp in range(4):
        for fan in range(4):
            for vent_open in (False, True):
                for purifier in range(4):
                    actions.append(
                        HVACAction(
                            compressor=comp,
                            fan=fan,
                            fresh_air_open=vent_open,
                            purifier=purifier,
                        )
                    )
    return actions


CANDIDATE_ACTIONS = _all_candidate_actions()


def solve_room_naive_if(
    state: RoomState,
    cfg: SystemConfig,
    prev_action: Optional[HVACAction] = None,
) -> tuple[HVACAction, float, int, int, int]:
    """
    Single-room explicit nested IF-ELSE baseline over all 128 candidate actions.
    Returns (best_action, best_cost, if_checks, candidate_evals, pruned_count).
    """
    if_checks = 0
    candidate_evals = 0
    pruned_count = 0
    best_action: Optional[HVACAction] = None
    best_cost = float("inf")

    for action in CANDIDATE_ACTIONS:
        candidate_evals += 1

        if_checks += 1
        if state.safety_hazard == 1:
            if_checks += 1
            if action == SHUTDOWN_ACTION:
                if_checks += 1
                c = room_action_cost(state, action, cfg, prev_action)
                if c < best_cost:
                    best_cost = c
                    best_action = action
            else:
                pruned_count += 1
        else:
            if_checks += 1
            if state.occupancy == 0:
                if_checks += 1
                if action.compressor > 0:
                    pruned_count += 1
                else:
                    if_checks += 1
                    if action.fresh_air_open and (
                        state.outdoor_pm25 >= 2 or state.outdoor_temp >= state.indoor_temp
                    ):
                        pruned_count += 1
                    else:
                        if_checks += 1
                        ok, _ = is_action_feasible(state, action)
                        if ok:
                            c = room_action_cost(state, action, cfg, prev_action)
                            if c < best_cost:
                                best_cost = c
                                best_action = action
                        else:
                            pruned_count += 1
            else:
                if_checks += 1
                if state.indoor_temp <= 1 and action.compressor > 0:
                    pruned_count += 1
                else:
                    if_checks += 1
                    if action.fresh_air_open and (
                        state.outdoor_pm25 >= 2 or state.outdoor_temp >= state.indoor_temp
                    ):
                        pruned_count += 1
                    else:
                        if_checks += 1
                        ok, _ = is_action_feasible(state, action)
                        if ok:
                            c = room_action_cost(state, action, cfg, prev_action)
                            if c < best_cost:
                                best_cost = c
                                best_action = action
                        else:
                            pruned_count += 1

    if best_action is None:
        best_action = SHUTDOWN_ACTION
        best_cost = room_action_cost(state, SHUTDOWN_ACTION, cfg, prev_action)

    return best_action, best_cost, if_checks, candidate_evals, pruned_count


def solve_snapshot_naive(
    states: List[RoomState],
    cfg: SystemConfig,
    prev_actions: Optional[List[HVACAction]] = None,
) -> StepMetrics:
    """Solve all rooms in a snapshot using naive IF-ELSE, then enforce shared_power_cap_kw."""
    start = time.perf_counter()

    chosen_actions: List[HVACAction] = []
    total_if = 0
    total_evals = 0
    total_pruned = 0

    for idx, st in enumerate(states):
        prev = prev_actions[idx] if prev_actions and idx < len(prev_actions) else None
        act, _, if_c, ev_c, pr_c = solve_room_naive_if(st, cfg, prev)
        chosen_actions.append(act)
        total_if += if_c
        total_evals += ev_c
        total_pruned += pr_c

    final_actions, rebal_checks, trimmed_steps = rebalance_actions_to_cap(
        states, chosen_actions, cfg, prev_actions
    )
    total_if += rebal_checks
    total_pruned += trimmed_steps

    total_cost = sum(
        room_action_cost(
            states[i],
            final_actions[i],
            cfg,
            prev_actions[i] if prev_actions and i < len(prev_actions) else None,
        )
        for i in range(len(states))
    )
    total_power = snapshot_power_kw(final_actions)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return StepMetrics(
        actions=final_actions,
        cost=total_cost,
        power_kw=total_power,
        if_checks=total_if,
        candidate_evals=total_evals,
        pruned_count=total_pruned,
        elapsed_ms=elapsed_ms,
    )


if __name__ == "__main__":
    cfg = SystemConfig()
    sample = [
        RoomState(0, 3, 3, 3, 2, 3, 2),
        RoomState(0, 2, 2, 1, 1, 0, 1),
    ]
    res = solve_snapshot_naive(sample, cfg)
    print("Actions:", res.actions)
    print(
        f"Cost: {res.cost:.4f} | Power: {res.power_kw:.2f} kW | "
        f"IFs: {res.if_checks} | Evals: {res.candidate_evals} | "
        f"Pruned: {res.pruned_count} | Time: {res.elapsed_ms:.3f} ms"
    )