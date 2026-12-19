"""Difficulty levels. Select with ParkingEnv(level=k) or env.set_level(k).

v3: 9 levels. Extra steps between L0 and L1 (slot and start pose are randomised one at a time),
a gentler ramp in the number of parked cars (2 -> 4 -> 7 -> 10) and a final "realistic" level where
the car arrives from outside through the entrance gate into an almost empty lot.
NOTE: indices changed (0..8), the old L4 (12 cars) is now index 7 with 10 cars.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Level:
    name: str
    random_slot: bool    # False -> fixed, near target slot
    random_start: bool   # False -> start close to the slot, roughly facing it
    n_parked: int        # number of parked cars (out of 15 non-target slots)
    start_outside: bool = False   # True -> car spawns on the access road outside the gate, facing the lot
    max_steps: int = 0            # 0 -> use the environment default (300)


LEVELS = [
    Level("L0_empty_near",             False, False, 0),    # 0
    Level("L1a_fixed_slot_rand_start", False, True,  0),    # 1  (new)
    Level("L1b_rand_slot_near_start",  True,  False, 0),    # 2  (new)
    Level("L1_empty_random",           True,  True,  0),    # 3
    Level("L2a_2_cars",                True,  True,  2),    # 4  (new)
    Level("L2b_4_cars",                True,  True,  4),    # 5  (new, replaces old 3-car level)
    Level("L3_many_cars",              True,  True,  7),    # 6
    Level("L4_crowded_10cars",         True,  True,  10),   # 7  (was 12 cars)
    Level("L5_arrive_from_outside",    True,  False, 3, start_outside=True, max_steps=600),   # 8  (new, final)
]
FIXED_SLOT = 3   # top row, near the lot center (used by L0 and L1a)
