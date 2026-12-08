import random
from typing import List, Optional
from core import RoomState


def _clamp(val: int, lo: int = 0, hi: int = 3) -> int:
    return max(lo, min(hi, val))


def generate_room_state(
    rng: random.Random,
    step_index: int = 0,
    room_index: int = 0,
    repeat_pool: Optional[List[RoomState]] = None,
    repeat_prob: float = 0.20,
) -> RoomState:
    """
    Generate realistic time-of-day (24h cycle) sensor states with occasional repeated states
    so memoization/DP can be evaluated alongside multi-zone load scenarios.
    """
    if repeat_pool and rng.random() < repeat_prob:
        return rng.choice(repeat_pool)

    # Map step_index into a 24-hour cycle (0..23)
    hour = (step_index + room_index) % 24
    is_daytime = 7 <= hour <= 19
    is_peak_tariff = hour in (18, 19, 20, 21)
    is_super_peak = hour in (19, 20)
    is_smog_window = hour in (6, 7, 8, 18, 19, 20, 21, 22)

    safety_hazard = 1 if rng.random() < 0.02 else 0

    if is_daytime:
        occupancy = _clamp(rng.choice([1, 2, 2, 3, 3]) + rng.choice([-1, 0, 0, 1]))
        outdoor_temp = _clamp(rng.choice([2, 2, 3, 3]) + rng.choice([-1, 0, 1]))
        indoor_temp = _clamp(outdoor_temp + rng.choice([-1, 0, 0, 1]))
    else:
        occupancy = _clamp(rng.choice([0, 0, 1, 1, 2]) + rng.choice([-1, 0, 1]))
        outdoor_temp = _clamp(rng.choice([0, 1, 1, 2]) + rng.choice([-1, 0, 1]))
        indoor_temp = _clamp(rng.choice([1, 1, 2, 2]) + rng.choice([-1, 0, 1]))

    humidity = _clamp(rng.choice([1, 2, 2, 3]) + rng.choice([-1, 0, 1]))

    if is_smog_window:
        outdoor_pm25 = _clamp(rng.choice([1, 2, 2, 3, 3]) + rng.choice([-1, 0, 1]))
    else:
        outdoor_pm25 = _clamp(rng.choice([0, 1, 1, 2]) + rng.choice([-1, 0, 1]))

    if is_super_peak:
        tariff_rate = 3
    elif is_peak_tariff:
        tariff_rate = 2
    elif is_daytime:
        tariff_rate = 1
    else:
        tariff_rate = 0

    state = RoomState(
        safety_hazard=safety_hazard,
        occupancy=occupancy,
        indoor_temp=indoor_temp,
        outdoor_temp=outdoor_temp,
        humidity=humidity,
        outdoor_pm25=outdoor_pm25,
        tariff_rate=tariff_rate,
    )

    if repeat_pool is not None and len(repeat_pool) < 60:
        repeat_pool.append(state)

    return state


def generate_multi_zone_dataset(
    num_samples: int = 200,
    num_rooms: int = 1,
    seed: int = 42,
    repeat_prob: float = 0.20,
) -> List[List[RoomState]]:
    """Return `num_samples` snapshots, each containing `num_rooms` RoomState items."""
    rng = random.Random(seed)
    repeat_pool: List[RoomState] = []
    dataset: List[List[RoomState]] = []

    for step_idx in range(num_samples):
        snapshot = [
            generate_room_state(
                rng=rng,
                step_index=step_idx,
                room_index=r_idx,
                repeat_pool=repeat_pool,
                repeat_prob=repeat_prob,
            )
            for r_idx in range(num_rooms)
        ]
        dataset.append(snapshot)

    return dataset


if __name__ == "__main__":
    snap_5 = generate_multi_zone_dataset(num_samples=2, num_rooms=5, seed=42)[0]
    for i, st in enumerate(snap_5, start=1):
        print(f"Room {i}: {st}")