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
from entropy_solver import ALL_ACTIONS
from naive_solver import StepMetrics


class CompiledRuleGraph:
    """
    Compiles room feasibility and hazard rules into a shared decision DAG / lookup table
    keyed by decision-node outcomes: (hazard, comp_blocked, fresh_air_blocked).
    """

    def __init__(self) -> None:
        # Maps (hazard, comp_blocked, fresh_air_blocked) -> feasible HVACAction tuple
        self._terminal_sets: Dict[Tuple[bool, bool, bool], Tuple[HVACAction, ...]] = {}

    def _compile_leaf(
        self,
        hazard: bool,
        comp_blocked: bool,
        fresh_air_blocked: bool,
    ) -> Tuple[HVACAction, ...]:
        if hazard:
            return (SHUTDOWN_ACTION,)

        # Representative state matching the boolean decision variables
        probe_state = RoomState(
            indoor_temp=1 if comp_blocked else 3,
            outdoor_temp=3 if fresh_air_blocked else 1,
            humidity=1,
            outdoor_pm25=2 if fresh_air_blocked else 0,
            occupancy=0 if comp_blocked else 1,
            tariff_rate=0,
            safety_hazard=0,
        )
        feasible: List[HVACAction] = []
        for act in ALL_ACTIONS:
            ok, _ = is_action_feasible(probe_state, act)
            if ok:
                feasible.append(act)
        return tuple(feasible) if feasible else (SHUTDOWN_ACTION,)

    def evaluate_room(
        self,
        state: RoomState,
        cfg: SystemConfig,
        prev_action: Optional[HVACAction] = None,
    ) -> Tuple[HVACAction, float, int, int, int]:
        """
        Traverses the decision graph (3 rule decision nodes per room) to retrieve
        pre-compiled feasible actions, then scores them to find the lowest-cost action.
        Returns (best_action, best_cost, if_checks, candidate_evals, pruned_count).
        """
        if_checks = 0
        candidate_evals = 0
        pruned_count = 0

        # Decision node 1: safety_hazard
        if_checks += 1
        hazard = state.safety_hazard == 1

        # Decision node 2: compressor block condition
        if_checks += 1
        comp_blocked = (state.occupancy == 0) or (state.indoor_temp <= 1)

        # Decision node 3: fresh-air damper block condition
        if_checks += 1
        fresh_air_blocked = (state.outdoor_pm25 >= 2) or (state.outdoor_temp >= state.indoor_temp)

        dag_key = (hazard, comp_blocked, fresh_air_blocked)
        if_checks += 1
        feasible_actions = self._terminal_sets.get(dag_key)
        if feasible_actions is None:
            feasible_actions = self._compile_leaf(hazard, comp_blocked, fresh_air_blocked)
            self._terminal_sets[dag_key] = feasible_actions

        pruned_count += max(0, len(ALL_ACTIONS) - len(feasible_actions))

        best_action: Optional[HVACAction] = None
        best_cost = float("inf")
        for act in feasible_actions:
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


def create_bdd_solver_fn():
    """Factory returning a solver callable backed by a compiled rule decision graph."""
    rule_graph = CompiledRuleGraph()

    def _solve_snapshot_bdd(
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
            act, _, r_if, r_evals, r_pruned = rule_graph.evaluate_room(st, cfg, prev)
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

    return _solve_snapshot_bdd