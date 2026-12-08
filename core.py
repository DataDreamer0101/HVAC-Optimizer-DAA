from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class RoomState:
    """Discrete sensor states (0..3 for 4-level sensors, 0..1 for safety_hazard)."""
    safety_hazard: int   # 0 = Normal, 1 = Fire / Power Cut
    occupancy: int       # 0 = Empty, 1 = Low, 2 = Moderate, 3 = High
    indoor_temp: int     # 0 = Cold (<20C), 1 = Comfortable (20-25C), 2 = Warm (25-29C), 3 = Hot (>29C)
    outdoor_temp: int    # 0 = Cool (<18C), 1 = Mild (18-26C), 2 = Warm (26-34C), 3 = Hot (>34C)
    humidity: int        # 0 = Dry (<30%), 1 = Normal (30-60%), 2 = Humid (60-75%), 3 = Muggy (>75%)
    outdoor_pm25: int    # 0 = Good (<=35), 1 = Moderate (35-100), 2 = Unhealthy (100-200), 3 = Hazardous (>200)
    tariff_rate: int     # 0 = Off-Peak, 1 = Shoulder, 2 = Peak, 3 = Super-Peak


@dataclass(frozen=True)
class HVACAction:
    compressor: int      # 0 = Off, 1 = Low, 2 = Medium, 3 = High
    fan: int             # 0 = Off, 1 = Low, 2 = Medium, 3 = High
    fresh_air_open: bool # False = Closed/Recirculate, True = Open Damper
    purifier: int        # 0 = Off, 1 = Low, 2 = Medium, 3 = High


@dataclass(frozen=True)
class SystemConfig:
    shared_power_cap_kw: float = 15.0
    dt_hours: float = 0.25
    w_energy: float = 0.8
    w_discomfort: float = 3.5
    w_air_quality: float = 3.0
    w_switching: float = 0.25


COMPRESSOR_KW: Dict[int, float] = {0: 0.0, 1: 1.2, 2: 2.5, 3: 4.0}
FAN_KW: Dict[int, float] = {0: 0.0, 1: 0.15, 2: 0.30, 3: 0.50}
PURIFIER_KW: Dict[int, float] = {0: 0.0, 1: 0.10, 2: 0.25, 3: 0.45}

# Balanced unit tariff weights so occupied hot/smoggy rooms cool/purify instead of shutting off
TARIFF_PRICE_PER_KWH: Dict[int, float] = {0: 1.0, 1: 1.8, 2: 3.0, 3: 4.5}

SHUTDOWN_ACTION = HVACAction(compressor=0, fan=0, fresh_air_open=False, purifier=0)


def action_power_kw(action: HVACAction) -> float:
    return (
        COMPRESSOR_KW[action.compressor]
        + FAN_KW[action.fan]
        + PURIFIER_KW[action.purifier]
    )


def snapshot_power_kw(actions: List[HVACAction]) -> float:
    return sum(action_power_kw(a) for a in actions)


def is_action_feasible(state: RoomState, action: HVACAction) -> Tuple[bool, str]:
    # Rule 1: Safety hazard forces complete shutdown
    if state.safety_hazard == 1:
        is_off = action == SHUTDOWN_ACTION
        return (is_off, "Safety hazard shutdown required")

    # Rule 2: Empty room cannot run compressor cooling (Eco mode)
    if state.occupancy == 0 and action.compressor > 0:
        return (False, "Empty room Eco mode: compressor disallowed")

    # Rule 3: No active compressor cooling when indoor temperature is already Cold or Comfortable
    if state.indoor_temp <= 1 and action.compressor > 0:
        return (False, "Indoor temperature already comfortable/cold: compressor blocked")

    # Rule 4: Fresh-air damper requires safe PM2.5 (<2) and cooler outdoor air than indoor
    if action.fresh_air_open:
        if state.outdoor_pm25 >= 2:
            return (False, "High PM2.5 smog: fresh-air damper blocked")
        if state.outdoor_temp >= state.indoor_temp:
            return (False, "Outdoor air not cooler than indoor air: damper blocked")

    return (True, "OK")


def switching_penalty(prev_action: Optional[HVACAction], action: HVACAction, cfg: SystemConfig) -> float:
    if prev_action is None:
        return 0.0
    changes = (
        abs(action.compressor - prev_action.compressor)
        + abs(action.fan - prev_action.fan)
        + (1 if action.fresh_air_open != prev_action.fresh_air_open else 0)
        + abs(action.purifier - prev_action.purifier)
    )
    return cfg.w_switching * 0.1 * changes


def room_action_cost(
    state: RoomState,
    action: HVACAction,
    cfg: SystemConfig,
    prev_action: Optional[HVACAction] = None,
) -> float:
    power_kw = action_power_kw(action)
    price = TARIFF_PRICE_PER_KWH[state.tariff_rate]
    energy_cost = power_kw * cfg.dt_hours * price

    # Occupied rooms weigh discomfort more strongly than empty rooms
    occ_factor = 1.0 if state.occupancy > 0 else 0.25
    comfort_gap = abs(state.indoor_temp - 1)
    cooling_relief = 0.85 * action.compressor + 0.25 * action.fan
    humidity_penalty = 0.35 * max(0, state.humidity - 1)
    discomfort = occ_factor * (max(0.0, comfort_gap - cooling_relief) + humidity_penalty)

    # Air quality penalty rises sharply if PM2.5 is unhealthy/hazardous; purifier offsets it
    smog_exposure = max(0, state.outdoor_pm25 - 1) * (1.8 if action.fresh_air_open else 0.9)
    air_penalty = occ_factor * max(0.0, smog_exposure - 0.65 * action.purifier)

    return (
        cfg.w_energy * energy_cost
        + cfg.w_discomfort * discomfort
        + cfg.w_air_quality * air_penalty
        + switching_penalty(prev_action, action, cfg)
    )


def room_urgency_score(state: RoomState) -> float:
    """Higher urgency means the room needs power/comfort protection more when the cap is tight."""
    if state.safety_hazard == 1:
        return -1.0
    heat_need = max(0, state.indoor_temp - 1) * 2.0 + max(0, state.humidity - 1) * 0.8
    air_need = max(0, state.outdoor_pm25 - 1) * 1.6
    occ_boost = 1.0 + 0.6 * state.occupancy
    return (heat_need + air_need) * occ_boost


def rebalance_actions_to_cap(
    states: List[RoomState],
    actions: List[HVACAction],
    cfg: SystemConfig,
    prev_actions: Optional[List[HVACAction]] = None,
) -> Tuple[List[HVACAction], int, int]:
    """
    When total power exceeds shared_power_cap_kw, trim flexible actuators on lower-urgency rooms
    (purifier -> fan -> fresh_air -> compressor) while keeping every room feasible.
    Returns (adjusted_actions, rebalance_checks, trimmed_steps).
    """
    adjusted = list(actions)
    checks = 0
    trimmed = 0

    checks += 1
    if snapshot_power_kw(adjusted) <= cfg.shared_power_cap_kw:
        return adjusted, checks, trimmed

    # Order room indices from lowest urgency to highest urgency so needy rooms keep power
    order_lowest_first = sorted(range(len(states)), key=lambda idx: room_urgency_score(states[idx]))

    while snapshot_power_kw(adjusted) > cfg.shared_power_cap_kw:
        made_change = False
        for idx in order_lowest_first:
            st = states[idx]
            act = adjusted[idx]
            prev = prev_actions[idx] if prev_actions and idx < len(prev_actions) else None

            if st.safety_hazard == 1:
                checks += 1
                continue

            candidates: List[HVACAction] = []
            # 1. Trim purifier first
            if act.purifier > 0:
                candidates.append(
                    HVACAction(act.compressor, act.fan, act.fresh_air_open, act.purifier - 1)
                )
            # 2. Trim fan second
            if act.fan > 0:
                candidates.append(
                    HVACAction(act.compressor, act.fan - 1, act.fresh_air_open, act.purifier)
                )
            # 3. Close fresh-air damper third if open
            if act.fresh_air_open:
                candidates.append(
                    HVACAction(act.compressor, act.fan, False, act.purifier)
                )
            # 4. Step down compressor last
            if act.compressor > 0:
                candidates.append(
                    HVACAction(act.compressor - 1, act.fan, act.fresh_air_open, act.purifier)
                )

            best_step: Optional[HVACAction] = None
            best_step_cost = float("inf")
            for cand in candidates:
                checks += 1
                ok, _ = is_action_feasible(st, cand)
                if ok and action_power_kw(cand) < action_power_kw(act):
                    c = room_action_cost(st, cand, cfg, prev)
                    if c < best_step_cost:
                        best_step_cost = c
                        best_step = cand

            if best_step is not None:
                adjusted[idx] = best_step
                trimmed += 1
                made_change = True
                break

        if not made_change:
            break

    return adjusted, checks, trimmed