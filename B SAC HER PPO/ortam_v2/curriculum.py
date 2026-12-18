"""Difficulty levels. Select with ParkingEnv(level=k) or env.set_level(k).

v2: 8 levels. Extra steps between L0 and L1 (slot and start pose are randomised one at a time)
and a gentler ramp in the number of parked cars (2 -> 4 -> 7 -> 10).
NOTE: indices changed (0..7), the old L4 (12 cars) is now L7 with 10 cars.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Level:
    name: str
    random_slot: bool    # False -> fixed, near target slot
    random_start: bool   # False -> start close to the slot, roughly facing it
    n_parked: int        # number of parked cars (out of 15 non-target slots)


LEVELS = [
    Level("L0_empty_near",          False, False, 0),    # 0
    Level("L1a_fixed_slot_rand_start", False, True, 0),  # 1  (new)
    Level("L1b_rand_slot_near_start",  True,  False, 0), # 2  (new)
    Level("L1_empty_random",        True,  True,  0),    # 3
    Level("L2a_2_cars",             True,  True,  2),    # 4  (new)
    Level("L2b_4_cars",             True,  True,  4),    # 5  (new, replaces old 3-car level)
    Level("L3_many_cars",           True,  True,  7),    # 6
    Level("L4_crowded_10cars",      True,  True,  10),   # 7  (was 12 cars)
]
FIXED_SLOT = 3   # top row, near the lot center (used by L0 and L1a)
