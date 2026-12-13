from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Tuple
from core import HVACAction, RoomState, SHUTDOWN_ACTION, is_action_feasible


def _all_hvac_actions() -> List[HVACAction]:
    """Generates all 4 x 4 x 2 x 4 = 128 HVACAction combinations."""
    actions: List[HVACAction] = []
    for comp in range(4):
        for fan in range(4):
            for vent in (False, True):
                for pur in range(4):
                    actions.append(
                        HVACAction(
                            compressor=comp,
                            fan=fan,
                            fresh_air_open=vent,
                            purifier=pur,
                        )
                    )
    return actions


ALL_HVAC_ACTIONS: List[HVACAction] = _all_hvac_actions()


def _tri_mf(x: float, a: float, b: float, c: float) -> float:
    """Triangular membership function with flat shoulder support when a==b or b==c."""
    if x <= a and a == b:
        return 1.0
    if x >= c and b == c:
        return 1.0
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


@dataclass(frozen=True)
class FuzzyRule:
    temp_term: str
    hum_term: str
    pm_term: str
    occ_term: str
    tariff_term: str
    target_comp: float
    target_fan: float
    target_vent: float
    target_purifier: float


@dataclass(frozen=True)
class FuzzyTargets:
    comp: float
    fan: float
    vent: float
    purifier: float
    active_rules: int
    if_checks: int
    pruned_rules: int


def fuzzify_room_state(state: RoomState) -> Dict[str, Dict[str, float]]:
    """Fuzzifies discrete RoomState inputs into linguistic membership degrees."""
    t_in = float(state.indoor_temp)
    hum = float(state.humidity)
    pm = float(state.outdoor_pm25)
    occ = float(state.occupancy)
    tar = float(state.tariff_rate)

    return {
        "temp": {
            "cool": _tri_mf(t_in, 0.0, 0.0, 1.5),
            "comfort": _tri_mf(t_in, 0.8, 1.8, 2.6),
            "hot": _tri_mf(t_in, 1.8, 3.0, 3.0),
        },
        "hum": {
            "dry": _tri_mf(hum, 0.0, 0.0, 1.5),
            "normal": _tri_mf(hum, 0.8, 1.8, 2.6),
            "humid": _tri_mf(hum, 1.8, 3.0, 3.0),
        },
        "pm": {
            "clean": _tri_mf(pm, 0.0, 0.0, 1.2),
            "moderate": _tri_mf(pm, 0.6, 1.5, 2.4),
            "polluted": _tri_mf(pm, 1.6, 3.0, 3.0),
        },
        "occ": {
            "empty": 1.0 if occ <= 0.0 else 0.0,
            "occupied": 1.0 if occ >= 1.0 else 0.0,
        },
        "tariff": {
            "low": _tri_mf(tar, 0.0, 0.0, 1.0),
            "mid": _tri_mf(tar, 0.2, 1.0, 1.8),
            "peak": _tri_mf(tar, 1.0, 2.0, 2.0),
        },
    }


def build_combinatorial_rule_base() -> List[FuzzyRule]:
    """Builds the full combinatorial FIS rule base (3x3x3x2x3 = 162 rules)."""
    temp_terms = ("cool", "comfort", "hot")
    hum_terms = ("dry", "normal", "humid")
    pm_terms = ("clean", "moderate", "polluted")
    occ_terms = ("empty", "occupied")
    tariff_terms = ("low", "mid", "peak")

    rules: List[FuzzyRule] = []
    for t_term, h_term, p_term, o_term, r_term in product(
        temp_terms, hum_terms, pm_terms, occ_terms, tariff_terms
    ):
        if o_term == "empty":
            comp = 0.0
            fan = 1.0 if (t_term == "hot" and r_term == "low") else 0.0
            vent = 1.0 if (p_term == "clean" and t_term != "cool") else 0.0
            purifier = 1.0 if p_term == "polluted" else 0.0
        else:
            comp = {"cool": 0.0, "comfort": 1.2, "hot": 2.7}[t_term]
            if h_term == "humid" and t_term != "cool":
                comp += 0.4
            if r_term == "peak":
                comp *= 0.78
            elif r_term == "mid":
                comp *= 0.90

            fan = {"cool": 0.5, "comfort": 1.5, "hot": 2.6}[t_term]
            if h_term == "humid":
                fan += 0.3

            vent = 1.0 if (p_term == "clean" and t_term != "cool") else 0.0

            purifier = {"clean": 0.0, "moderate": 1.3, "polluted": 2.7}[p_term]
            if r_term == "peak":
                purifier *= 0.82

        rules.append(
            FuzzyRule(
                temp_term=t_term,
                hum_term=h_term,
                pm_term=p_term,
                occ_term=o_term,
                tariff_term=r_term,
                target_comp=min(3.0, max(0.0, comp)),
                target_fan=min(3.0, max(0.0, fan)),
                target_vent=min(1.0, max(0.0, vent)),
                target_purifier=min(3.0, max(0.0, purifier)),
            )
        )
    return rules


def reduce_fuzzy_rule_base(rules: List[FuzzyRule]) -> List[FuzzyRule]:
    """Applies DAA rule-base deduplication over canonical empty and cool states."""
    reduced: List[FuzzyRule] = []
    seen_signatures = set()

    for rule in rules:
        if rule.occ_term == "empty":
            sig = (
                "empty",
                rule.temp_term,
                rule.pm_term,
                round(rule.target_vent, 1),
                round(rule.target_purifier, 1),
            )
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
        elif rule.temp_term == "cool" and rule.hum_term in ("dry", "normal"):
            sig = ("cool_base", rule.hum_term == "humid", rule.pm_term, rule.tariff_term)
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)

        reduced.append(rule)

    return reduced


def infer_fuzzy_targets(
    state: RoomState,
    rules: List[FuzzyRule],
    alpha_cut: float = 0.0,
) -> FuzzyTargets:
    """Evaluates rules using min firing strength and weighted average defuzzification."""
    if state.safety_hazard == 1:
        return FuzzyTargets(0.0, 0.0, 0.0, 0.0, active_rules=0, if_checks=1, pruned_rules=len(rules))

    mfs = fuzzify_room_state(state)
    if_checks = 1
    pruned = 0
    active = 0

    w_sum = 0.0
    c_acc = 0.0
    f_acc = 0.0
    v_acc = 0.0
    p_acc = 0.0

    for rule in rules:
        if_checks += 1
        mu_occ = mfs["occ"][rule.occ_term]
        if mu_occ <= alpha_cut:
            pruned += 1
            continue

        mu_t = mfs["temp"][rule.temp_term]
        if mu_t <= alpha_cut:
            pruned += 1
            continue

        mu_p = mfs["pm"][rule.pm_term]
        if mu_p <= alpha_cut:
            pruned += 1
            continue

        mu_h = mfs["hum"][rule.hum_term]
        mu_r = mfs["tariff"][rule.tariff_term]
        weight = min(mu_occ, mu_t, mu_h, mu_p, mu_r)

        if weight <= alpha_cut:
            pruned += 1
            continue

        active += 1
        w_sum += weight
        c_acc += weight * rule.target_comp
        f_acc += weight * rule.target_fan
        v_acc += weight * rule.target_vent
        p_acc += weight * rule.target_purifier

    if w_sum <= 1e-9:
        return FuzzyTargets(0.0, 0.0, 0.0, 0.0, active_rules=active, if_checks=if_checks, pruned_rules=pruned)

    vent_val = v_acc / w_sum
    if state.outdoor_temp >= state.indoor_temp:
        vent_val *= 0.25

    return FuzzyTargets(
        comp=c_acc / w_sum,
        fan=f_acc / w_sum,
        vent=vent_val,
        purifier=p_acc / w_sum,
        active_rules=active,
        if_checks=if_checks,
        pruned_rules=pruned,
    )


def fuzzy_action_alignment_penalty(action: HVACAction, targets: FuzzyTargets) -> float:
    """Measures squared deviation between discrete HVACAction and defuzzified FIS targets."""
    vent_num = 1.0 if action.fresh_air_open else 0.0
    return (
        0.45 * ((action.compressor - targets.comp) ** 2)
        + 0.20 * ((action.fan - targets.fan) ** 2)
        + 0.35 * ((vent_num - targets.vent) ** 2)
        + 0.35 * ((action.purifier - targets.purifier) ** 2)
    )


def select_feasible_candidates(state: RoomState) -> Tuple[List[HVACAction], int, int]:
    """Returns feasible actions for RoomState along with (if_checks, pruned_count)."""
    if state.safety_hazard == 1:
        return [SHUTDOWN_ACTION], 1, len(ALL_HVAC_ACTIONS) - 1

    feasible: List[HVACAction] = []
    if_checks = 0
    pruned = 0
    for act in ALL_HVAC_ACTIONS:
        if_checks += 1
        if is_action_feasible(state, act):
            feasible.append(act)
        else:
            pruned += 1

    if not feasible:
        feasible = [SHUTDOWN_ACTION]
    return feasible, if_checks, pruned