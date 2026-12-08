import math
import time
from typing import Dict, List, Optional, Tuple
from core import (
    HVACAction,
    RoomState,
    SHUTDOWN_ACTION,
    SystemConfig,
    is_action_feasible,
    rebalance_actions_to_cap,
    room_action_cost,
    snapshot_power_kw,
)
from naive_solver import StepMetrics

ALL_ACTIONS: List[HVACAction] = [
    HVACAction(compressor=c, fan=f, fresh_air_open=fa, purifier=p)
    for c in (0, 1, 2, 3)
    for f in (0, 1, 2, 3)
    for fa in (False, True)
    for p in (0, 1, 2, 3)
]

ACTUATOR_KEYS = ("compressor", "fan", "fresh_air_open", "purifier")


def _shannon_entropy(counts: List[int], total: int) -> float:
    if total <= 0:
        return 0.0
    ent = 0.0
    for cnt in counts:
        if cnt > 0:
            p = cnt / total
            ent -= p * math.log2(p)
    return ent


def _information_gain(
    candidates: List[HVACAction],
    attr: str,
    if_checks_ref: List[int],
) -> float:
    """
    Computes information gain of splitting `candidates` by `attr`.
    Higher IG means splitting on `attr` reduces uncertainty across remaining candidates more sharply.
    """
    n = len(candidates)
    if n <= 1:
        return 0.0

    buckets: Dict[object, List[HVACAction]] = {}
    for act in candidates:
        if_checks_ref[0] += 1
        val = getattr(act, attr)
        buckets.setdefault(val, []).append(act)

    if len(buckets) <= 1:
        return 0.0

    base_ent = _shannon_entropy([len(b) for b in buckets.values()], n)
    weighted_child_ent = 0.0
    for subset in buckets.values():
        m = len(subset)
        # Sub-entropy measured over remaining undecided attributes on this subset
        sub_gains = []
        for sub_attr in ACTUATOR_KEYS:
            if sub_attr == attr:
                continue
            sub_counts: Dict[object, int] = {}
            for s_act in subset:
                if_checks_ref[0] += 1
                s_val = getattr(s_act, sub_attr)
                sub_counts[s_val] = sub_counts.get(s_val, 0) + 1
            if len(sub_counts) > 1:
                sub_gains.append(_shannon_entropy(list(sub_counts.values()), m))
        avg_sub_ent = (sum(sub_gains) / len(sub_gains)) if sub_gains else 0.0
        weighted_child_ent += (m / n) * avg_sub_ent

    return base_ent - weighted_child_ent


def solve_room_entropy(
    state: RoomState,
    cfg: SystemConfig,
    prev_action: Optional[HVACAction] = None,
) -> Tuple[HVACAction, float, int, int, int]:
    """
    Returns (best_action, best_cost, if_checks, candidate_evals, pruned_count)
    using maximum information-gain variable ordering over feasible candidates.
    """
    checks_box = [0]
    candidate_evals = 0
    pruned_count = 0

    checks_box[0] += 1
    if state.safety_hazard == 1:
        candidate_evals += 1
        pruned_count += 127
        cost = room_action_cost(state, SHUTDOWN_ACTION, cfg, prev_action)
        return SHUTDOWN_ACTION, cost, checks_box[0], candidate_evals, pruned_count

    feasible_pool: List[HVACAction] = []
    for act in ALL_ACTIONS:
        checks_box[0] += 1
        ok, _ = is_action_feasible(state, act)
        if ok:
            feasible_pool.append(act)
        else:
            pruned_count += 1

    if not feasible_pool:
        cost = room_action_cost(state, SHUTDOWN_ACTION, cfg, prev_action)
        return SHUTDOWN_ACTION, cost, checks_box[0], candidate_evals, pruned_count

    best_action: Optional[HVACAction] = None
    best_cost = float("inf")

    def search(pool: List[HVACAction], remaining_vars: Tuple[str, ...]) -> None:
        nonlocal candidate_evals, pruned_count, best_action, best_cost

        checks_box[0] += 1
        if not pool:
            return

        # Base case: all actuator dimensions assigned
        checks_box[0] += 1
        if not remaining_vars:
            for act in pool:
                candidate_evals += 1
                cost = room_action_cost(state, act, cfg, prev_action)
                checks_box[0] += 1
                if cost < best_cost:
                    best_cost = cost
                    best_action = act
            return

        # Pick remaining variable with highest information gain
        best_var = remaining_vars[0]
        best_ig = -1.0
        for var in remaining_vars:
            ig = _information_gain(pool, var, checks_box)
            checks_box[0] += 1
            if ig > best_ig:
                best_ig = ig
                best_var = var

        next_vars = tuple(v for v in remaining_vars if v != best_var)
        groups: Dict[object, List[HVACAction]] = {}
        for act in pool:
            checks_box[0] += 1
            val = getattr(act, best_var)
            groups.setdefault(val, []).append(act)

        # Visit smaller groups first to establish a tight best_cost bound early
        ordered_vals = sorted(groups.keys(), key=lambda k: len(groups[k]))
        for val in ordered_vals:
            sub_pool = groups[val]
            # Lower bound on switching + energy for this subset's cheapest possible cost
            min_possible = min(room_action_cost(state, a, cfg, prev_action) for a in sub_pool)
            checks_box[0] += 1
            if min_possible >= best_cost and best_action is not None:
                pruned_count += len(sub_pool)
                continue
            search(sub_pool, next_vars)

    search(feasible_pool, ACTUATOR_KEYS)

    if best_action is None:
        best_action = feasible_pool[0]
        best_cost = room_action_cost(state, best_action, cfg, prev_action)

    return best_action, best_cost, checks_box[0], candidate_evals, pruned_count


def solve_snapshot_entropy(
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
        act, _, r_if, r_evals, r_pruned = solve_room_entropy(st, cfg, prev)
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