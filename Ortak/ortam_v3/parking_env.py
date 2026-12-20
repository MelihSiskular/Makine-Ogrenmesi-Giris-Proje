"""Gymnasium parking environment (PyBullet scene + kinematic bicycle model)."""
import math
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding

from .vehicle import BicycleModel, VehicleParams
from .scene import ParkingScene, SLOTS, N_SLOTS, CAR_L, CAR_W, LOT_HALF_X, ENTRY_START_X
from .curriculum import LEVELS, FIXED_SLOT
from . import rewards

# success thresholds
POS_TOL = 0.5                  # m, car center to slot center
ANG_TOL = math.radians(10.0)   # rad
SPEED_TOL = 0.3                # m/s
MAX_RAY = 15.0                 # m
GOAL_NORM = 20.0               # m, normalization of relative goal position


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def slot_angle_error(yaw, slot_yaw):
    """Signed error to the slot axis, symmetric (nose-in or nose-out both OK) -> [-pi/2, pi/2]."""
    return (yaw - slot_yaw + math.pi / 2) % math.pi - math.pi / 2


class ParkingEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, level=0, reward_variant="shaped", n_rays=16,
                 render_mode=None, max_steps=300, seed=None, render_size=(640, 480),
                 obs_steer=False, jerk_penalty=0.0, obs_noise_std=0.0, pos_noise_std=0.0):
        """Kunye (Sinek Surucu) ile uyum icin secenekler, hepsi varsayilan KAPALI (eski davranis ayni):
        obs_steer      : True -> gozleme son direksiyon komutu eklenir (kunye 4.1), obs 22 -> 23 boyut.
        jerk_penalty   : >0 -> her adim -jerk_penalty*(|d_steer|+|d_throttle|) (kunye 4.3, asiri direksiyon/gaz degisimi).
        obs_noise_std  : S5 sensor gurultusu. Gozlem bilesenlerine (normalize birimde) N(0, std) eklenir.
        pos_noise_std  : S5 konum belirsizligi (metre). Algilanan hedef-goreli konuma N(0, std) eklenir;
                         yonelim hatasina std/2 rad degil, std*0.1 rad eklenir. info['est_pose'] gurultulu (x,y,yaw) verir.
        Gurultu kendi rastgele uretecini kullanir: ayni seed ayni senaryoyu verir (gurultulu/gurultusuz kiyaslanabilir)."""
        super().__init__()
        assert render_mode in (None, "human", "rgb_array")
        if reward_variant not in rewards.VARIANTS:
            raise ValueError(f"reward_variant must be one of {rewards.VARIANTS}")
        self.level = int(level)
        self.mix_max = None          # karisik seviye ornekleme kapali (set_level_mix ile acilir)
        self.reward_variant = reward_variant
        self.obs_steer = bool(obs_steer)
        self.jerk_penalty = float(jerk_penalty)
        self.obs_noise_std = float(obs_noise_std)
        self.pos_noise_std = float(pos_noise_std)
        self._noise_rng = np.random.default_rng()
        self.last_action = np.zeros(2, np.float32)
        self.n_rays = n_rays
        self.render_mode = render_mode
        self.render_size = render_size
        self.max_steps = max_steps
        self._max_steps = max_steps          # per-level override, set in reset()
        if seed is not None:
            self._np_random, _ = seeding.np_random(seed)

        self.veh = BicycleModel(VehicleParams())
        self.scene = ParkingScene(gui=(render_mode == "human"))

        # ray geometry: angles in the car frame + distance from center to hull along each ray
        self.ray_angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
        c, s = np.abs(np.cos(self.ray_angles)), np.abs(np.sin(self.ray_angles))
        self.hull_r = 1.0 / np.maximum(c / (CAR_L / 2), s / (CAR_W / 2))

        self.observation_space = spaces.Box(-1.0, 1.0, (n_rays + 6 + int(self.obs_steer),), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)   # [steer, throttle/brake]

        self.goal_slot = FIXED_SLOT
        self.steps = 0
        self.prev_err = (0.0, 0.0)

    # ---------- public helpers ----------
    def set_level(self, level: int):
        self.level = int(np.clip(level, 0, len(LEVELS) - 1))
        self.mix_max = None

    def set_level_mix(self, level: int, p_current: float = 0.6):
        """Egitim icin: her bolumde p_current olasilikla `level`, aksi halde 0..level-1 arasi rastgele seviye.
        (Onceki seviyelerin unutulmasini onler.) set_level() bunu kapatir."""
        self.level = int(np.clip(level, 0, len(LEVELS) - 1))
        self.mix_max, self.p_current = self.level, float(p_current)

    # ---------- gym API ----------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        if self.mix_max is not None and self.mix_max > 0:
            self.level = self.mix_max if rng.random() < self.p_current else int(rng.integers(0, self.mix_max))
        lv = LEVELS[self.level]

        # target slot
        self.goal_slot = int(options.get("slot", rng.integers(N_SLOTS) if lv.random_slot else FIXED_SLOT))
        # parked cars
        n_parked = int(options.get("n_parked", lv.n_parked))
        others = [i for i in range(N_SLOTS) if i != self.goal_slot]
        occupied = set(rng.choice(others, size=min(n_parked, len(others)), replace=False).tolist())
        self.scene.set_layout(self.goal_slot, occupied)
        self.occupied = occupied

        # start pose
        if "start" in options:
            x, y, yaw = options["start"]
        elif lv.start_outside:   # arrive from outside: on the access road, facing the gate (west)
            x, y, yaw = rng.uniform(*ENTRY_START_X), rng.uniform(-0.8, 0.8), math.pi + rng.uniform(-0.2, 0.2)
        elif lv.random_start:
            x, y, yaw = rng.uniform(-12, 12), rng.uniform(-3, 3), rng.uniform(-math.pi, math.pi)
        else:   # L0: close to the (fixed) slot, roughly facing it
            sx, sy, syaw = SLOTS[self.goal_slot]
            x = sx + rng.uniform(-1.5, 1.5)
            y = -1.0 * np.sign(sy) * rng.uniform(0.0, 1.0) + 0.0
            yaw = syaw + rng.uniform(-0.26, 0.26)
        self._max_steps = lv.max_steps or self.max_steps
        self.veh.reset(x, y, yaw, 0.0)
        self.scene.set_ego_pose(x, y, yaw)
        self.steps = 0
        self.last_action = np.zeros(2, np.float32)
        self._noise_rng = np.random.default_rng(None if seed is None else int(seed) + 7919)
        self.prev_err = self._goal_errors()
        return self._get_obs(), {"goal_slot": self.goal_slot, "n_parked": len(occupied)}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.veh.step(float(a[0]), float(a[1]))
        self.scene.set_ego_pose(self.veh.x, self.veh.y, self.veh.yaw)
        self.steps += 1

        collision = self.scene.in_collision()
        err = self._goal_errors()
        success = (not collision and err[0] < POS_TOL and abs(err[1]) < ANG_TOL
                   and abs(self.veh.v) < SPEED_TOL)
        jerk = self.jerk_penalty * float(np.abs(a - self.last_action).sum()) if self.jerk_penalty else 0.0
        reward = rewards.step_reward(self.reward_variant, self.prev_err, err, success, collision) - jerk
        self.last_action = a.copy()
        self.prev_err = err

        terminated = bool(success or collision)
        truncated = bool(not terminated and self.steps >= self._max_steps)
        info = {"is_success": bool(success), "collision": bool(collision),
                "timeout": truncated, "dist_err": err[0], "angle_err": abs(err[1]),
                "speed": abs(self.veh.v), "steps": self.steps,
                "est_pose": self._est_pose()}
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self.scene.render_rgb(*self.render_size)
        if self.render_mode == "human":
            time.sleep(self.veh.p.dt)      # real-time playback
        return None

    def close(self):
        self.scene.close()

    # ---------- internals ----------
    def _goal_errors(self):
        gx, gy, gyaw = SLOTS[self.goal_slot]
        dist = math.hypot(gx - self.veh.x, gy - self.veh.y)
        return dist, slot_angle_error(self.veh.yaw, gyaw)

    def _get_obs(self):
        v = self.veh
        rays = self.scene.cast_rays(v.x, v.y, v.yaw, self.ray_angles, self.hull_r, MAX_RAY) / MAX_RAY
        gx, gy, gyaw = SLOTS[self.goal_slot]
        dx, dy = gx - v.x, gy - v.y
        c, s = math.cos(v.yaw), math.sin(v.yaw)
        rel = np.array([c * dx + s * dy, -s * dx + c * dy])                      # goal in car frame (m)
        ang = slot_angle_error(v.yaw, gyaw)
        if self.pos_noise_std > 0:       # S5 konum belirsizligi: algilanan hedef konumu/yonelimi hatali
            rel = rel + self._noise_rng.normal(0.0, self.pos_noise_std, 2)
            ang = ang + self._noise_rng.normal(0.0, 0.1 * self.pos_noise_std)
        parts = [rays, [v.v / v.p.v_max, s, c], np.clip(rel / GOAL_NORM, -1, 1), [ang / (math.pi / 2)]]
        if self.obs_steer:
            parts.append([self.last_action[0]])       # son direksiyon komutu (= direksiyon acisi / max_steer)
        obs = np.concatenate(parts)
        if self.obs_noise_std > 0:       # S5 sensor gurultusu
            obs = obs + self._noise_rng.normal(0.0, self.obs_noise_std, obs.shape)
        return np.clip(obs, -1.0, 1.0).astype(np.float32)

    def _est_pose(self):
        """Gurultulu arac konumu tahmini (x, y, yaw): gozlem kullanmayan klasik yontem (A) icin (S5)."""
        v = self.veh
        if self.pos_noise_std <= 0:
            return (v.x, v.y, v.yaw)
        n = self._noise_rng.normal(0.0, self.pos_noise_std, 2)
        return (v.x + float(n[0]), v.y + float(n[1]), v.yaw + float(self._noise_rng.normal(0.0, 0.1 * self.pos_noise_std)))

