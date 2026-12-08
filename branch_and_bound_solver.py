import time
from typing import List, Optional, Tuple
from core import (
    COMPRESSOR_KW,
    FAN_KW,
    PURIFIER_KW,
    SHUTDOWN_ACTION,
    TARIFF_PRICE_PER_KWH,
    HVACAction,
    RoomState,
    SystemConfig,
    action_power_kw,
    rebalance_actions_to_cap,
    room_action_cost,
    room_urgency_score,
    snapshot_power_kw,
    switching_penalty,
)
from naive_solver import StepMetrics


def _partial_lower_bound(
    state: RoomState,
    cfg: SystemConfig,
    prev_action: Optional[HVACAction],
    comp: int,
    fan: Optional[int],
    fresh_air: Optional[bool],
    purifier: Optional[int],
) -> float:
    """
    Admissible lower bound on total room_action_cost for any completion of
    (comp, fan, fresh_air, purifier). Never overestimates the true leaf cost.
    """
    max_fan = 3 if fan is None else fan
    max_pur = 3 if purifier is None else purifier
    min_fan = 0 if fan is None else fan
    min_pur = 0 if purifier is None else purifier

    if fresh_air is None:
        min_damper = 0
        max_damper = 1
    else:
        min_damper = 1 if fresh_air else 0
        max_damper = 1 if fresh_air else 0

    # Minimum possible power & energy cost over remaining choices
    min_kw = COMPRESSOR_KW[comp] + FAN_KW[min_fan] + PURIFIER_KW[min_pur]
    price = TARIFF_PRICE_PER_KWH[state.tariff_rate]
    min_energy = cfg.w_energy * (min_kw * cfg.dt_hours * price)

    # Minimum possible switching penalty over fixed dimensions
    sw_changes = abs(comp - (prev_action.compressor if prev_action else 0))
    if fan is not None:
        sw_changes += abs(fan - (prev_action.fan if prev_action else 0))
    if fresh_air is not None:
        prev_fa = prev_action.fresh_air_open if prev_action else False
        sw_changes += 1 if fresh_air != prev_fa else 0
    if purifier is not None:
        sw_changes += abs(purifier - (prev_action.purifier if prev_action else 0))
    min_sw = cfg.w_switching * 0.1 * sw_changes

    # Maximum possible cooling & air-purifier relief gives minimum possible discomfort/air cost
    occ_factor = 1.0 if state.occupancy > 0 else 0.25
    comfort_gap = abs(state.indoor_temp - 1)
    max_cooling_relief = 0.85 * comp + 0.25 * max_fan
    humidity_penalty = 0.35 * max(0, state.humidity - 1)
    min_discomfort = cfg.w_discomfort * occ_factor * (
        max(0.0, comfort_gap - max_cooling_relief) + humidity_penalty
    )

    # Best-case smog exposure among allowed damper states, best-case purifier offset
    best_smog = min(
        max(0, state.outdoor_pm25 - 1) * (1.8 if d else 0.9)
        for d in range(min_damper, max_damper + 1)
    )
    max_air_relief = 0.65 * max_pur
    min_air = cfg.w_air_quality * occ_factor * max(0.0, best_smog - max_air_relief)

    return min_energy + min_sw + min_discomfort + min_air


def solve_room_branch_and_bound(
    state: RoomState,
    cfg: SystemConfig,
    prev_action: Optional[HVACAction] = None,
    max_allowed_kw: Optional[float] = None,
) -> Tuple[HVACAction, float, int, int, int]:
    """
    Returns (best_action, best_cost, if_checks, candidate_evals, pruned_count)
    using feasibility pruning + admissible cost lower-bound pruning + power-cap pruning.
    """
    if_checks = 0
    candidate_evals = 0
    pruned_count = 0

    best_action: Optional[HVACAction] = None
    best_cost = float("inf")

    if_checks += 1
    if state.safety_hazard == 1:
        candidate_evals += 1
        pruned_count += 127
        cost = room_action_cost(state, SHUTDOWN_ACTION, cfg, prev_action)
        return SHUTDOWN_ACTION, cost, if_checks, candidate_evals, pruned_count

    if_checks += 1
    compressor_blocked = (state.occupancy == 0) or (state.indoor_temp <= 1)

    if_checks += 1
    fresh_air_blocked = (state.outdoor_pm25 >= 2) or (state.outdoor_temp >= state.indoor_temp)

    # Order compressors so lower-power options are explored first to tighten best_cost early
    for c in (0, 1, 2, 3):
        if c > 0:
            if_checks += 1
            if compressor_blocked:
                pruned_count += 32
                continue

        if_checks += 1
        if max_allowed_kw is not None and COMPRESSOR_KW[c] > max_allowed_kw + 1e-9:
            pruned_count += 32
            continue

        lb_c = _partial_lower_bound(state, cfg, prev_action, c, None, None, None)
        if_checks += 1
        if lb_c >= best_cost:
            pruned_count += 32
            continue

        for f in (0, 1, 2, 3):
            if_checks += 1
            if max_allowed_kw is not None and (COMPRESSOR_KW[c] + FAN_KW[f]) > max_allowed_kw + 1e-9:
                pruned_count += 8
                continue

            lb_f = _partial_lower_bound(state, cfg, prev_action, c, f, None, None)
            if_checks += 1
            if lb_f >= best_cost:
                pruned_count += 8
                continue

            for open_damper in (False, True):
                if open_damper:
                    if_checks += 1
                    if fresh_air_blocked:
                        pruned_count += 4
                        continue

                lb_d = _partial_lower_bound(state, cfg, prev_action, c, f, open_damper, None)
                if_checks += 1
                if lb_d >= best_cost:
                    pruned_count += 4
                    continue

                for p in (0, 1, 2, 3):
                    act = HVACAction(
                        compressor=c,
                        fan=f,
                        fresh_air_open=open_damper,
                        purifier=p,
                    )
                    if_checks += 1
                    if max_allowed_kw is not None and action_power_kw(act) > max_allowed_kw + 1e-9:
                        pruned_count += 1
                        continue

                    candidate_evals += 1
                    cost = room_action_cost(state, act, cfg, prev_action)
                    if_checks += 1
                    if cost < best_cost:
                        best_cost = cost
                        best_action = act

    if best_action is None:
        best_action = SHUTDOWN_ACTION
        best_cost = room_action_cost(state, SHUTDOWN_ACTION, cfg, prev_action)

    return best_action, best_cost, if_checks, candidate_evals, pruned_count


def solve_snapshot_branch_and_bound(
    states: List[RoomState],
    cfg: SystemConfig,
    prev_actions: Optional[List[HVACAction]] = None,
) -> StepMetrics:
    start = time.perf_counter()

    if_checks = 0
    candidate_evals = 0
    pruned_count = 0
    chosen_actions: List[HVACAction] = [SHUTDOWN_ACTION] * len(states)

    used_kw = 0.0
    urgency_order = sorted(
        range(len(states)),
        key=lambda idx: room_urgency_score(states[idx]),
        reverse=True,
    )

    for idx in urgency_order:
        st = states[idx]
        prev = prev_actions[idx] if prev_actions and idx < len(prev_actions) else None
        remaining_kw = max(0.0, cfg.shared_power_cap_kw - used_kw)

        act, _, r_if, r_evals, r_pruned = solve_room_branch_and_bound(
            st, cfg, prev, max_allowed_kw=remaining_kw
        )
        if_checks += r_if
        candidate_evals += r_evals
        pruned_count += r_pruned
        chosen_actions[idx] = act
        used_kw += action_power_kw(act)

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