"""Reward variants (for ablation).

shaped          : potential-based progress on (distance + angle near goal) + terminal rewards + time penalty
dist_only       : same, but potential uses distance only
sparse          : terminal rewards + time penalty only (no progress term)
no_time_penalty : shaped without the per-step time penalty
positive_only   : NON-potential: reward = max(0, distance decrease). Exploitable by circling;
                  kept as a reward-hacking demonstration/ablation.

Anti reward-hacking: progress = Phi(s') - Phi(s) (potential-based, gamma=1), so any closed
loop around the goal sums to ~0 and only the time penalty remains. Phi at a terminal state
is the real state's Phi (not 0), so ending an episode early is never rewarded by shaping.
"""
import numpy as np

VARIANTS = ("shaped", "dist_only", "sparse", "no_time_penalty", "positive_only")

# ---- ORTAK ODUL AGIRLIKLARI (tek kaynak; A, B, C herkes bunu kullanir. Degisirse REWARD_VERSION artar) ----
REWARD_VERSION = "v1"
R_SUCCESS = 30.0
R_COLLISION = -20.0
R_TIME = -0.06       # adim cezasi (0.02: L1'de %19, 0.05: %81 basari -> PPO denemeleri)
W_JERK = 0.01        # direksiyon/gaz degisim cezasi katsayisi (kunye 4.3); ParkingEnv(jerk_penalty=None) bunu kullanir
ANGLE_WEIGHT = 2.0     # meters-equivalent per radian of angle error (only near the goal)
ANGLE_RADIUS = 6.0     # angle term fades in inside this distance (m)


def potential(variant: str, dist: float, ang: float) -> float:
    if variant == "dist_only":
        return -dist
    w = float(np.clip(1.0 - dist / ANGLE_RADIUS, 0.0, 1.0))
    return -(dist + ANGLE_WEIGHT * abs(ang) * w)


def step_reward(variant, prev, cur, success, collision):
    """prev/cur = (dist, angle_err). Returns scalar reward."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown reward variant {variant!r}; choose from {VARIANTS}")
    r = 0.0
    if variant == "positive_only":
        r += max(0.0, prev[0] - cur[0])
    elif variant != "sparse":
        r += potential(variant, *cur) - potential(variant, *prev)
    if variant != "no_time_penalty":
        r += R_TIME
    if success:
        r += R_SUCCESS
    if collision:
        r += R_COLLISION
    return float(r)
