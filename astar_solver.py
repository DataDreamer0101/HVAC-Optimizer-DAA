import heapq
import time
from typing import Dict, List, Optional, Tuple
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
from entropy_solver import ALL_ACTIONS
from naive_solver import StepMetrics


def _room_feasible_options(
    state: RoomState,
    cfg: SystemConfig,
    prev_action: Optional[HVACAction],
    checks_ref: List[int],
    evals_ref: List[int],
    pruned_ref: List[int],
) -> List[Tuple[float, float, HVACAction]]:
    """
    Returns feasible (cost, kw, action) options sorted by cost ascending for a single room.
    """
    checks_ref[0] += 1
    if state.safety_hazard == 1:
        evals_ref[0] += 1
        pruned_ref[0] += 127
        c = room_action_cost(state, SHUTDOWN_ACTION, cfg, prev_action)
        return [(c, 0.0, SHUTDOWN_ACTION)]

    options: List[Tuple[float, float, HVACAction]] = []
    for act in ALL_ACTIONS:
        checks_ref[0] += 1
        ok, _ = is_action_feasible(state, act)
        if not ok:
            pruned_ref[0] += 1
            continue
        evals_ref[0] += 1
        c = room_action_cost(state, act, cfg, prev_action)
        kw = action_power_kw(act)
        options.append((c, kw, act))

    if not options:
        c = room_action_cost(state, SHUTDOWN_ACTION, cfg, prev_action)
        options.append((c, 0.0, SHUTDOWN_ACTION))

    options.sort(key=lambda item: item[0])
    return options


def solve_snapshot_astar(
    states: List[RoomState],
    cfg: SystemConfig,
    prev_actions: Optional[List[HVACAction]] = None,
    max_expansions: int = 25000,
) -> StepMetrics:
    start = time.perf_counter()

    checks_box = [0]
    evals_box = [0]
    pruned_box = [0]

    num_rooms = len(states)
    room_options: List[List[Tuple[float, float, HVACAction]]] = []
    for idx, st in enumerate(states):
        prev = prev_actions[idx] if prev_actions and idx < len(prev_actions) else None
        room_options.append(
            _room_feasible_options(st, cfg, prev, checks_box, evals_box, pruned_box)
        )

    # Suffix heuristic h[idx] = sum of minimum costs for rooms idx .. num_rooms - 1
    suffix_h: List[float] = [0.0] * (num_rooms + 1)
    for idx in range(num_rooms - 1, -1, -1):
        suffix_h[idx] = suffix_h[idx + 1] + room_options[idx][0][0]

    # Node table: (parent_idx, action) to avoid copying full action lists per heap item
    nodes: List[Tuple[int, Optional[HVACAction]]] = [(-1, None)]

    # Priority queue entries: (f_score, counter, room_idx, g_cost, used_kw, node_id)
    pq: List[Tuple[float, int, int, float, float, int]] = []
    counter = 0
    heapq.heappush(pq, (suffix_h[0], counter, 0, 0.0, 0.0, 0))

    # Best g_cost seen for (room_idx, power_bucket_0_05kw) to prune dominated states
    best_g_for_state: Dict[Tuple[int, int], float] = {}

    best_goal_cost = float("inf")
    best_goal_node = -1
    expansions = 0

    while pq:
        f_score, _, idx, g_cost, used_kw, node_id = heapq.heappop(pq)

        checks_box[0] += 1
        if f_score >= best_goal_cost:
            pruned_box[0] += 1
            continue

        checks_box[0] += 1
        if idx == num_rooms:
            checks_box[0] += 1
            if g_cost < best_goal_cost:
                best_goal_cost = g_cost
                best_goal_node = node_id
            continue

        checks_box[0] += 1
        if expansions >= max_expansions:
            pruned_box[0] += 1
            continue

        p_bucket = int(round(used_kw / 0.05))
        state_key = (idx, p_bucket)
        prev_best_g = best_g_for_state.get(state_key)
        checks_box[0] += 1
        if prev_best_g is not None and g_cost >= prev_best_g - 1e-12:
            pruned_box[0] += 1
            continue
        best_g_for_state[state_key] = g_cost

        expansions += 1
        rem_h = suffix_h[idx + 1]

        for opt_cost, opt_kw, opt_act in room_options[idx]:
            new_kw = used_kw + opt_kw
            checks_box[0] += 1
            if new_kw > cfg.shared_power_cap_kw + 1e-9:
                pruned_box[0] += 1
                continue

            new_g = g_cost + opt_cost
            new_f = new_g + rem_h
            checks_box[0] += 1
            if new_f >= best_goal_cost:
                pruned_box[0] += 1
                continue

            child_node_id = len(nodes)
            nodes.append((node_id, opt_act))
            counter += 1
            heapq.heappush(pq, (new_f, counter, idx + 1, new_g, new_kw, child_node_id))

    if best_goal_node != -1:
        reconstructed: List[HVACAction] = []
        curr = best_goal_node
        while curr > 0:
            parent_id, act = nodes[curr]
            if act is not None:
                reconstructed.append(act)
            curr = parent_id
        reconstructed.reverse()
        chosen_actions = reconstructed
    else:
        fallback = [opts[0][2] for opts in room_options]
        chosen_actions, rebal_checks, _ = rebalance_actions_to_cap(
            states, fallback, cfg, prev_actions
        )
        checks_box[0] += rebal_checks

    total_cost = sum(
        room_action_cost(
            states[i],
            chosen_actions[i],
            cfg,
            prev_actions[i] if prev_actions and i < len(prev_actions) else None,
        )
        for i in range(num_rooms)
    )
    total_power = snapshot_power_kw(chosen_actions)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return StepMetrics(
        actions=chosen_actions,
        cost=total_cost,
        power_kw=total_power,
        if_checks=checks_box[0],
        candidate_evals=evals_box[0],
        pruned_count=pruned_box[0],
        elapsed_ms=elapsed_ms,
    )