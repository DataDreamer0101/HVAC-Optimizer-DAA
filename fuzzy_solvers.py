import time
from typing import Callable, Dict, List, Optional, Tuple
from core import (
    HVACAction,
    RoomState,
    SHUTDOWN_ACTION,
    SystemConfig,
    action_power_kw,
    rebalance_actions_to_cap,
    room_action_cost,
    snapshot_power_kw,
)
from fuzzy_fis import (
    FuzzyRule,
    FuzzyTargets,
    build_combinatorial_rule_base,
    fuzzy_action_alignment_penalty,
    infer_fuzzy_targets,
    reduce_fuzzy_rule_base,
    select_feasible_candidates,
)
from naive_solver import StepMetrics

POWER_STEP_KW = 0.05


def _to_units(power_kw: float) -> int:
    return int(round(power_kw / POWER_STEP_KW))


def _prune_dominated_dp_states(
    layer_dp: Dict[int, float],
    layer_parent: Dict[int, Tuple[int, HVACAction]],
) -> Tuple[Dict[int, float], Dict[int, Tuple[int, HVACAction]], int, int]:
    """
    Removes Pareto-dominated DP states: if state A uses <= power of state B
    and already achieves <= objective, state B cannot lead to a better global solution.
    Returns (pruned_dp, pruned_parent, checks_performed, pruned_count).
    """
    if len(layer_dp) <= 1:
        return layer_dp, layer_parent, 0, 0

    pruned_dp: Dict[int, float] = {}
    pruned_parent: Dict[int, Tuple[int, HVACAction]] = {}
    best_obj_so_far = float("inf")
    checks = 0
    pruned = 0

    for u in sorted(layer_dp.keys()):
        checks += 1
        obj = layer_dp[u]
        if obj < best_obj_so_far - 1e-9:
            best_obj_so_far = obj
            pruned_dp[u] = obj
            pruned_parent[u] = layer_parent[u]
        else:
            pruned += 1

    return pruned_dp, pruned_parent, checks, pruned


def create_fuzzy_fis_baseline_fn() -> Callable[[List[RoomState], SystemConfig, Optional[List[HVACAction]]], StepMetrics]:
    """Full combinatorial FIS rule evaluation + local selection + post-hoc cap rebalancing."""
    full_rules: List[FuzzyRule] = build_combinatorial_rule_base()

    def solve(
        states: List[RoomState],
        cfg: SystemConfig,
        prev_actions: Optional[List[HVACAction]] = None,
    ) -> StepMetrics:
        t0 = time.perf_counter()
        if_checks = 0
        evals = 0
        pruned = 0
        chosen: List[HVACAction] = []

        for idx, state in enumerate(states):
            prev_act = prev_actions[idx] if prev_actions is not None else None
            targets = infer_fuzzy_targets(state, full_rules, alpha_cut=0.0)
            if_checks += targets.if_checks
            pruned += targets.pruned_rules

            candidates, f_checks, f_pruned = select_feasible_candidates(state)
            if_checks += f_checks
            pruned += f_pruned

            best_act = SHUTDOWN_ACTION
            best_score = float("inf")
            for act in candidates:
                evals += 1
                base_cost = room_action_cost(state, act, cfg, prev_act)
                f_pen = fuzzy_action_alignment_penalty(act, targets)
                score = base_cost + 0.50 * f_pen
                if score < best_score:
                    best_score = score
                    best_act = act

            chosen.append(best_act)

        final_actions, rb_checks, rb_trimmed = rebalance_actions_to_cap(states, chosen, cfg, prev_actions)
        if_checks += rb_checks
        pruned += rb_trimmed

        total_cost = sum(
            room_action_cost(states[i], final_actions[i], cfg, prev_actions[i] if prev_actions else None)
            for i in range(len(states))
        )
        total_kw = snapshot_power_kw(final_actions)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return StepMetrics(
            actions=final_actions,
            cost=total_cost,
            power_kw=total_kw,
            if_checks=if_checks,
            candidate_evals=evals,
            pruned_count=pruned,
            elapsed_ms=elapsed_ms,
        )

    return solve


def create_reduced_fuzzy_rulebase_fn(
    alpha_cut: float = 0.25,
) -> Callable[[List[RoomState], SystemConfig, Optional[List[HVACAction]]], StepMetrics]:
    """
    Applies DAA rule-base deduplication + alpha-cut pruning + state memoization
    (low-footprint IoT-OS optimization) with post-hoc cap rebalancing.
    """
    reduced_rules: List[FuzzyRule] = reduce_fuzzy_rule_base(build_combinatorial_rule_base())
    target_cache: Dict[RoomState, FuzzyTargets] = {}

    def solve(
        states: List[RoomState],
        cfg: SystemConfig,
        prev_actions: Optional[List[HVACAction]] = None,
    ) -> StepMetrics:
        t0 = time.perf_counter()
        if_checks = 0
        evals = 0
        pruned = 0
        chosen: List[HVACAction] = []

        for idx, state in enumerate(states):
            prev_act = prev_actions[idx] if prev_actions is not None else None
            if_checks += 1
            if state in target_cache:
                targets = target_cache[state]
                pruned += len(reduced_rules)
            else:
                targets = infer_fuzzy_targets(state, reduced_rules, alpha_cut=alpha_cut)
                target_cache[state] = targets
                if_checks += targets.if_checks
                pruned += targets.pruned_rules

            candidates, f_checks, f_pruned = select_feasible_candidates(state)
            if_checks += f_checks
            pruned += f_pruned

            best_act = SHUTDOWN_ACTION
            best_score = float("inf")
            for act in candidates:
                evals += 1
                base_cost = room_action_cost(state, act, cfg, prev_act)
                f_pen = fuzzy_action_alignment_penalty(act, targets)
                score = base_cost + 0.50 * f_pen
                if score < best_score:
                    best_score = score
                    best_act = act

            chosen.append(best_act)

        final_actions, rb_checks, rb_trimmed = rebalance_actions_to_cap(states, chosen, cfg, prev_actions)
        if_checks += rb_checks
        pruned += rb_trimmed

        total_cost = sum(
            room_action_cost(states[i], final_actions[i], cfg, prev_actions[i] if prev_actions else None)
            for i in range(len(states))
        )
        total_kw = snapshot_power_kw(final_actions)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return StepMetrics(
            actions=final_actions,
            cost=total_cost,
            power_kw=total_kw,
            if_checks=if_checks,
            candidate_evals=evals,
            pruned_count=pruned,
            elapsed_ms=elapsed_ms,
        )

    return solve


def create_reduced_fuzzy_knapsack_fn(
    alpha_cut: float = 0.25,
    fuzzy_blend: float = 0.15,
) -> Callable[[List[RoomState], SystemConfig, Optional[List[HVACAction]]], StepMetrics]:
    """
    Hybrid IoT-FIS + Pareto-Pruned Knapsack DP:
    Layer 1: Reduced fuzzy rule base + alpha-cut pruning + per-room Pareto frontier.
    Layer 2: Pareto-pruned knapsack DP across rooms under shared_power_cap_kw (Viol = 0).
    """
    reduced_rules: List[FuzzyRule] = reduce_fuzzy_rule_base(build_combinatorial_rule_base())
    target_cache: Dict[RoomState, FuzzyTargets] = {}

    def solve(
        states: List[RoomState],
        cfg: SystemConfig,
        prev_actions: Optional[List[HVACAction]] = None,
    ) -> StepMetrics:
        t0 = time.perf_counter()
        if_checks = 0
        evals = 0
        pruned = 0
        cap_units = max(0, _to_units(cfg.shared_power_cap_kw))

        room_frontiers: List[List[Tuple[int, float, HVACAction]]] = []

        for idx, state in enumerate(states):
            prev_act = prev_actions[idx] if prev_actions is not None else None
            if_checks += 1
            if state in target_cache:
                targets = target_cache[state]
                pruned += len(reduced_rules)
            else:
                targets = infer_fuzzy_targets(state, reduced_rules, alpha_cut=alpha_cut)
                target_cache[state] = targets
                if_checks += targets.if_checks
                pruned += targets.pruned_rules

            candidates, f_checks, f_pruned = select_feasible_candidates(state)
            if_checks += f_checks
            pruned += f_pruned

            bucket_best: Dict[int, Tuple[float, HVACAction]] = {}
            for act in candidates:
                evals += 1
                p_u = _to_units(action_power_kw(act))
                if_checks += 1
                if p_u > cap_units:
                    pruned += 1
                    continue

                base_cost = room_action_cost(state, act, cfg, prev_act)
                f_pen = fuzzy_action_alignment_penalty(act, targets)
                blended_obj = base_cost + fuzzy_blend * f_pen

                if p_u not in bucket_best or blended_obj < bucket_best[p_u][0]:
                    if p_u in bucket_best:
                        pruned += 1
                    bucket_best[p_u] = (blended_obj, act)
                else:
                    pruned += 1

            if not bucket_best:
                bucket_best[0] = (room_action_cost(state, SHUTDOWN_ACTION, cfg, prev_act), SHUTDOWN_ACTION)

            # Per-room Pareto pruning
            sorted_buckets = sorted(bucket_best.items(), key=lambda kv: kv[0])
            frontier: List[Tuple[int, float, HVACAction]] = []
            best_so_far = float("inf")
            for p_u, (obj_val, act) in sorted_buckets:
                if_checks += 1
                if obj_val < best_so_far - 1e-9:
                    best_so_far = obj_val
                    frontier.append((p_u, obj_val, act))
                else:
                    pruned += 1

            room_frontiers.append(frontier)

        # Pareto-pruned Knapsack DP across rooms
        num_rooms = len(states)
        dp: List[Dict[int, float]] = [{} for _ in range(num_rooms + 1)]
        parent: List[Dict[int, Tuple[int, HVACAction]]] = [{} for _ in range(num_rooms + 1)]
        dp[0][0] = 0.0

        for r_idx in range(num_rooms):
            next_dp: Dict[int, float] = {}
            next_parent: Dict[int, Tuple[int, HVACAction]] = {}
            for used_u, acc_obj in dp[r_idx].items():
                for act_u, act_obj, act in room_frontiers[r_idx]:
                    evals += 1
                    next_u = used_u + act_u
                    if_checks += 1
                    if next_u > cap_units:
                        pruned += 1
                        continue
                    cand_obj = acc_obj + act_obj
                    if next_u not in next_dp or cand_obj < next_dp[next_u]:
                        if next_u in next_dp:
                            pruned += 1
                        next_dp[next_u] = cand_obj
                        next_parent[next_u] = (used_u, act)
                    else:
                        pruned += 1

            # Prune dominated intermediate DP states before moving to the next room
            dp[r_idx + 1], parent[r_idx + 1], p_checks, p_dropped = _prune_dominated_dp_states(
                next_dp, next_parent
            )
            if_checks += p_checks
            pruned += p_dropped

        if dp[num_rooms]:
            best_final_u = min(dp[num_rooms], key=lambda u: dp[num_rooms][u])
            chosen_rev: List[HVACAction] = []
            cur_u = best_final_u
            for r_idx in range(num_rooms, 0, -1):
                prev_u, act = parent[r_idx][cur_u]
                chosen_rev.append(act)
                cur_u = prev_u
            final_actions = list(reversed(chosen_rev))
        else:
            final_actions = [SHUTDOWN_ACTION for _ in states]

        total_cost = sum(
            room_action_cost(states[i], final_actions[i], cfg, prev_actions[i] if prev_actions else None)
            for i in range(num_rooms)
        )
        total_kw = snapshot_power_kw(final_actions)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return StepMetrics(
            actions=final_actions,
            cost=total_cost,
            power_kw=total_kw,
            if_checks=if_checks,
            candidate_evals=evals,
            pruned_count=pruned,
            elapsed_ms=elapsed_ms,
        )

    return solve