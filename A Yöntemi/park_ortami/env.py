"""PyBullet park ortamı (Gymnasium arayüzü).

Aksiyon: [ivme, direksiyon] ∈ [-1, 1]². Gözlem: goal-conditioned sözlük (observation / achieved_goal /
desired_goal). Araç, teker-zemin sürtünmesi olan bir rijit gövde. Gözlem ve compute_reward biçimi
sayesinde SB3'teki SAC+HER gibi goal-conditioned RL kodları değişmeden çalışır.

Konum referansı: gözlemdeki (x, y) aracın GÖVDE MERKEZİ.
"""
from __future__ import annotations

import math
import os
import tempfile

import gymnasium as gym
import numpy as np
import pybullet as p
from gymnasium import spaces
from pybullet_utils import bullet_client

from . import config as C

# ---------------------------------------------------------------------------
# Araç URDF'i (config değerlerinden üretilir, böylece geometri tek yerde tanımlı)
# ---------------------------------------------------------------------------
_URDF_PATH: str | None = None


def _box_inertia(m, x, y, z):
    return m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12


def _car_urdf() -> str:
    ixx, iyy, izz = _box_inertia(C.CAR_MASS, C.CAR_LENGTH, C.CAR_WIDTH, C.CAR_HEIGHT)
    r, w, mw = C.WHEEL_RADIUS, C.WHEEL_WIDTH, C.WHEEL_MASS
    w_ixx = mw * (3 * r * r + w * w) / 12   # teker silindiri (dönme ekseni y)
    w_iyy = mw * r * r / 2
    body_z = C.CAR_HEIGHT / 2 - r + 0.2     # gövde altı zeminden 0.2 m yukarıda

    def wheel(name):
        return f"""
  <link name="{name}">
    <inertial><mass value="{mw}"/>
      <inertia ixx="{w_ixx}" iyy="{w_iyy}" izz="{w_ixx}" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><origin rpy="1.5708 0 0"/><geometry><cylinder radius="{r}" length="{w}"/></geometry>
      <material name="lastik"><color rgba="0.1 0.1 0.1 1"/></material></visual>
    <collision><origin rpy="1.5708 0 0"/><geometry><cylinder radius="{r}" length="{w}"/></geometry></collision>
  </link>"""

    def steer_link(name):
        return f"""
  <link name="{name}">
    <inertial><mass value="2"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>"""

    hx, ht = C.LR, C.TRACK / 2
    parts = [f"""<?xml version="1.0"?>
<robot name="araba">
  <link name="govde">
    <inertial><mass value="{C.CAR_MASS}"/>
      <inertia ixx="{ixx}" iyy="{iyy}" izz="{izz}" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><origin xyz="0 0 {body_z}"/><geometry><box size="{C.CAR_LENGTH} {C.CAR_WIDTH} {C.CAR_HEIGHT}"/></geometry>
      <material name="mavi"><color rgba="0.15 0.35 0.8 1"/></material></visual>
    <visual><origin xyz="{C.CAR_LENGTH / 2 - 0.4} 0 {body_z + C.CAR_HEIGHT / 2}"/><geometry><box size="0.6 {C.CAR_WIDTH * 0.8} 0.02"/></geometry>
      <material name="on"><color rgba="1 1 0.3 1"/></material></visual>
    <collision><origin xyz="0 0 {body_z}"/><geometry><box size="{C.CAR_LENGTH} {C.CAR_WIDTH} {C.CAR_HEIGHT}"/></geometry></collision>
  </link>"""]
    for side, y in (("sol", ht), ("sag", -ht)):
        parts.append(wheel(f"arka_{side}_teker"))
        parts.append(f"""
  <joint name="arka_{side}" type="continuous"><parent link="govde"/><child link="arka_{side}_teker"/>
    <origin xyz="{-hx} {y} 0"/><axis xyz="0 1 0"/></joint>""")
        parts.append(steer_link(f"on_{side}_mafsal"))
        parts.append(f"""
  <joint name="direksiyon_{side}" type="revolute"><parent link="govde"/><child link="on_{side}_mafsal"/>
    <origin xyz="{hx} {y} 0"/><axis xyz="0 0 1"/><limit lower="-1.0" upper="1.0" effort="{1e5}" velocity="10"/></joint>""")
        parts.append(wheel(f"on_{side}_teker"))
        parts.append(f"""
  <joint name="on_{side}" type="continuous"><parent link="on_{side}_mafsal"/><child link="on_{side}_teker"/>
    <origin xyz="0 0 0"/><axis xyz="0 1 0"/></joint>""")
    parts.append("\n</robot>\n")
    return "".join(parts)


def car_urdf_path() -> str:
    global _URDF_PATH
    if _URDF_PATH is None or not os.path.exists(_URDF_PATH):
        fd, path = tempfile.mkstemp(prefix="araba_", suffix=".urdf")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(_car_urdf())
        _URDF_PATH = path
    return _URDF_PATH


# ---------------------------------------------------------------------------
# Otopark yerleşimi
# ---------------------------------------------------------------------------
def parking_spots() -> list[tuple[float, float, float]]:
    """Tüm park yerleri: (merkez_x, merkez_y, hedef_yön).
    Üst sıra +y'ye (π/2), alt sıra -y'ye (-π/2) bakar."""
    spots = []
    yc = C.SPOT_Y_OFFSET + C.SPOT_LENGTH / 2
    for k in range(C.N_SPOTS):
        x = (k + 1 - C.N_SPOTS // 2) * C.SPOT_WIDTH - C.SPOT_WIDTH / 2
        spots.append((x, yc, math.pi / 2))
        spots.append((x, -yc, -math.pi / 2))
    return spots


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------------------
# Ortam
# ---------------------------------------------------------------------------
class ParkingBulletEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": C.POLICY_FREQ}

    def __init__(self, config: dict | None = None, render_mode: str | None = None):
        self.config = {**C.DEFAULT_CONFIG, **(config or {})}
        self.render_mode = render_mode
        self.action_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        n = len(self.config["features"])
        box = spaces.Box(-np.inf, np.inf, (n,), dtype=np.float64)
        self.observation_space = spaces.Dict(
            {"observation": box, "achieved_goal": box, "desired_goal": box})

        self._bc = None
        self.car = None
        self.goal: tuple[float, float, float] | None = None
        self.time = 0.0
        self.steps = 0
        self.crashed = False
        self._v_cmd = 0.0
        self._walls: list[int] = []
        self._parked: list[int] = []
        self._parked_poses: list[tuple[float, float, float]] = []
        self._goal_marker = None

    # --- dünya kurulumu -----------------------------------------------------
    def _connect(self):
        mode = p.GUI if self.render_mode == "human" else p.DIRECT
        self._bc = bullet_client.BulletClient(connection_mode=mode)
        if mode == p.GUI:
            self._bc.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            self._bc.resetDebugVisualizerCamera(45, 0, -70, [0, 0, 0])

    def _build_world(self):
        """Dünya her reset'te sıfırdan kurulur. Sadece aracı başa taşımak PyBullet'in iç durumunu
        (temas önbelleği, çözücü ön değerleri) temizlemiyor; o zaman aynı seed ve aynı aksiyonlar
        farklı sonuç veriyor. Karşılaştırmada tekrarlanabilirlik şart olduğu için tam sıfırlama yapılıyor."""
        bc = self._bc
        bc.resetSimulation()
        self._walls, self._parked, self._parked_poses = [], [], []
        bc.setGravity(0, 0, -9.81)
        bc.setTimeStep(C.SIM_DT)

        # Zemin
        ground = bc.createCollisionShape(p.GEOM_PLANE)
        ground_vis = bc.createVisualShape(p.GEOM_BOX, halfExtents=[C.LOT_WIDTH / 2 + 5, C.LOT_HEIGHT / 2 + 5, 0.01],
                                          rgbaColor=[0.35, 0.35, 0.37, 1])
        self._ground = bc.createMultiBody(0, ground, ground_vis, [0, 0, 0])
        bc.changeDynamics(self._ground, -1, lateralFriction=self.config["lateral_friction"])

        # Park çizgileri (sadece görsel)
        line = bc.createVisualShape(p.GEOM_BOX, halfExtents=[0.05, C.SPOT_LENGTH / 2, 0.012],
                                    rgbaColor=[0.95, 0.95, 0.95, 1])
        xs = [(k + 1 - C.N_SPOTS // 2) * C.SPOT_WIDTH - C.SPOT_WIDTH for k in range(C.N_SPOTS + 1)]
        yc = C.SPOT_Y_OFFSET + C.SPOT_LENGTH / 2
        for x in xs:
            for y in (yc, -yc):
                bc.createMultiBody(0, -1, line, [x, y, 0])

        # Duvarlar
        if self.config["add_walls"]:
            t, h = C.WALL_THICKNESS, C.WALL_HEIGHT
            for (cx, cy, hx, hy) in (
                (0, C.LOT_HEIGHT / 2, C.LOT_WIDTH / 2, t / 2),
                (0, -C.LOT_HEIGHT / 2, C.LOT_WIDTH / 2, t / 2),
                (C.LOT_WIDTH / 2, 0, t / 2, C.LOT_HEIGHT / 2),
                (-C.LOT_WIDTH / 2, 0, t / 2, C.LOT_HEIGHT / 2),
            ):
                col = bc.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, h / 2])
                vis = bc.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, h / 2], rgbaColor=[0.6, 0.6, 0.6, 1])
                self._walls.append(bc.createMultiBody(0, col, vis, [cx, cy, h / 2]))

        # Hedef işareti (sadece görsel)
        mark = bc.createVisualShape(p.GEOM_BOX, halfExtents=[C.SPOT_LENGTH / 2 - 0.2, C.SPOT_WIDTH / 2 - 0.2, 0.015],  # x: hedef yön boyunca
                                    rgbaColor=[0.2, 0.85, 0.3, 0.6])
        self._goal_marker = bc.createMultiBody(0, -1, mark, [0, 0, -5])

        # Araç
        self.car = bc.loadURDF(car_urdf_path(), [0, 0, C.WHEEL_RADIUS])
        self._joints = {bc.getJointInfo(self.car, j)[1].decode(): j for j in range(bc.getNumJoints(self.car))}
        self._rear = [self._joints["arka_sol"], self._joints["arka_sag"]]
        self._front = [self._joints["on_sol"], self._joints["on_sag"]]
        self._steer = [self._joints["direksiyon_sol"], self._joints["direksiyon_sag"]]
        for j in self._rear + self._front:
            bc.changeDynamics(self.car, j, lateralFriction=self.config["lateral_friction"],
                              rollingFriction=0.0, spinningFriction=0.0)
        bc.changeDynamics(self.car, -1, linearDamping=0.0, angularDamping=0.0)
        for j in self._front:  # ön tekerler serbest döner (varsayılan motoru kapat)
            bc.setJointMotorControl2(self.car, j, p.VELOCITY_CONTROL, targetVelocity=0, force=0)

    # --- yardımcılar --------------------------------------------------------
    def car_pose(self) -> tuple[float, float, float]:
        """Gövde merkezinin (x, y) konumu ve yön açısı."""
        pos, orn = self._bc.getBasePositionAndOrientation(self.car)
        yaw = self._bc.getEulerFromQuaternion(orn)[2]
        return pos[0], pos[1], yaw

    def car_velocity(self) -> tuple[float, float]:
        """Gövde merkezinin dünya çerçevesindeki (vx, vy) hızı."""
        lin, _ = self._bc.getBaseVelocity(self.car)
        return lin[0], lin[1]

    def car_speed(self) -> float:
        """İşaretli boylamsal hız (ileri +). Rijit gövdede bu, arka aksın hızına eşittir."""
        x, y, yaw = self.car_pose()
        vx, vy = self.car_velocity()
        return vx * math.cos(yaw) + vy * math.sin(yaw)

    def obstacles(self) -> list[tuple[float, float, float, float, float]]:
        """Çarpışma kontrolü için engeller: (merkez_x, merkez_y, yön, uzunluk, genişlik)."""
        obs = []
        if self.config["add_walls"]:
            w, h, t = C.LOT_WIDTH, C.LOT_HEIGHT, C.WALL_THICKNESS
            obs += [(0, h / 2, 0, w, t), (0, -h / 2, 0, w, t), (w / 2, 0, 0, t, h), (-w / 2, 0, 0, t, h)]
        obs += [(x, y, yaw, C.CAR_LENGTH, C.CAR_WIDTH) for x, y, yaw in self._parked_poses]
        return obs

    def _state_vector(self, x, y, vx, vy, yaw) -> np.ndarray:
        vals = {"x": x, "y": y, "vx": vx, "vy": vy, "cos_h": math.cos(yaw), "sin_h": math.sin(yaw)}
        v = np.array([vals[f] for f in self.config["features"]], dtype=np.float64)
        return v / np.array(self.config["scales"])

    def _obs(self) -> dict:
        x, y, yaw = self.car_pose()
        vx, vy = self.car_velocity()
        achieved = self._state_vector(x, y, vx, vy, yaw)
        gx, gy, gyaw = self.goal
        desired = self._state_vector(gx, gy, 0.0, 0.0, gyaw)
        return {"observation": achieved.copy(), "achieved_goal": achieved, "desired_goal": desired}

    def compute_reward(self, achieved_goal, desired_goal, info, p: float = 0.5):
        """-(Σ w_i |a_i - d_i|)^p. Toplu (batch) girdiyi de destekler (HER için)."""
        return -np.power(np.dot(np.abs(achieved_goal - desired_goal),
                                np.array(self.config["reward_weights"])), p)

    def _is_success(self, achieved_goal, desired_goal) -> bool:
        return bool(self.compute_reward(achieved_goal, desired_goal, {}) > -self.config["success_goal_reward"])

    def _check_collision(self) -> bool:
        for b in self._walls + self._parked:
            if self._bc.getContactPoints(self.car, b):
                return True
        return False

    def _ackermann(self, delta: float) -> tuple[float, float]:
        """Bisiklet modeli açısından sol/sağ ön teker açıları."""
        t = math.tan(delta)
        L, h = C.WHEELBASE, C.TRACK / 2
        return math.atan(L * t / (L - h * t)), math.atan(L * t / (L + h * t))

    # --- Gymnasium arayüzü --------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self._bc is None:
            self._connect()
        self._build_world()
        bc = self._bc

        spots = parking_spots()
        idx = list(self.np_random.permutation(len(spots)))
        self.goal = spots[idx[0]]
        heading = 2.0 * math.pi * self.np_random.uniform()

        # Araç: merkez (0, 0), rastgele yön, duruyor
        bc.resetBasePositionAndOrientation(self.car, [0, 0, C.WHEEL_RADIUS],
                                           bc.getQuaternionFromEuler([0, 0, heading]))
        bc.resetBaseVelocity(self.car, [0, 0, 0], [0, 0, 0])
        for j in self._joints.values():
            bc.resetJointState(self.car, j, 0.0, 0.0)
        self._v_cmd = 0.0

        # Hedef işareti
        gx, gy, gyaw = self.goal
        bc.resetBasePositionAndOrientation(self._goal_marker, [gx, gy, 0.0], bc.getQuaternionFromEuler([0, 0, gyaw]))

        # Park etmiş araçlar (sabit kutular)
        n_parked = min(self.config["vehicles_count"], len(spots) - 1)
        if n_parked:
            col = bc.createCollisionShape(p.GEOM_BOX, halfExtents=[C.CAR_LENGTH / 2, C.CAR_WIDTH / 2, 0.75])
            vis = bc.createVisualShape(p.GEOM_BOX, halfExtents=[C.CAR_LENGTH / 2, C.CAR_WIDTH / 2, 0.75],
                                       rgbaColor=[0.75, 0.75, 0.2, 1])
            for k in idx[1:1 + n_parked]:
                x, y, yaw = spots[k]
                self._parked.append(bc.createMultiBody(0, col, vis, [x, y, 0.75],
                                                       bc.getQuaternionFromEuler([0, 0, yaw])))
                self._parked_poses.append((x, y, yaw))

        # Tekerler zemine otursun
        self._apply_controls(0.0, 0.0)
        for _ in range(10):
            bc.stepSimulation()
        bc.resetBaseVelocity(self.car, [0, 0, 0], [0, 0, 0])

        self.time, self.steps, self.crashed = 0.0, 0, False
        obs = self._obs()
        return obs, self._info(obs)

    def _apply_controls(self, v_cmd: float, delta: float):
        bc = self._bc
        dl, dr = self._ackermann(delta)
        bc.setJointMotorControl2(self.car, self._steer[0], p.POSITION_CONTROL, targetPosition=dl,
                                 force=self.config["steer_force"])
        bc.setJointMotorControl2(self.car, self._steer[1], p.POSITION_CONTROL, targetPosition=dr,
                                 force=self.config["steer_force"])
        # Elektronik diferansiyel: virajda iç teker yavaş, dış teker hızlı döner. İkisi aynı hızda
        # dönerse biri kayar ve aracı frenler (arka aks hızı komutun gerisinde kalır).
        k = (C.TRACK / 2) * math.tan(delta) / C.WHEELBASE
        for j, side in zip(self._rear, (-1.0, 1.0)):  # sol: (1 - k), sağ: (1 + k)
            bc.setJointMotorControl2(self.car, j, p.VELOCITY_CONTROL,
                                     targetVelocity=v_cmd * (1.0 + side * k) / C.WHEEL_RADIUS,
                                     force=self.config["drive_force"])

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        accel, delta = a[0] * C.A_MAX, a[1] * C.DELTA_MAX
        for _ in range(C.SUBSTEPS):
            # İvme komutu hedef hıza entegre edilir; arka tekerler bu hızda döndürülür.
            self._v_cmd = float(np.clip(self._v_cmd + accel * C.SIM_DT, -C.V_MAX, C.V_MAX))
            self._apply_controls(self._v_cmd, delta)
            self._bc.stepSimulation()
            if self._check_collision():
                self.crashed = True
                break
        self.time += C.POLICY_DT
        self.steps += 1

        obs = self._obs()
        info = self._info(obs)
        reward = float(self.compute_reward(obs["achieved_goal"], obs["desired_goal"], info))
        if self.crashed:
            reward += self.config["collision_reward"]
        terminated = self.crashed or info["is_success"]
        truncated = self.time >= self.config["duration"] - 1e-9
        return obs, reward, terminated, truncated, info

    def _info(self, obs) -> dict:
        return {"is_success": self._is_success(obs["achieved_goal"], obs["desired_goal"]),
                "crashed": self.crashed, "speed": self.car_speed(), "time": self.time}

    # --- görüntü -------------------------------------------------------------
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        w, h = 960, 600
        view = self._bc.computeViewMatrix([0, -28, 52], [0, 0, 0], [0, 0, 1])
        proj = self._bc.computeProjectionMatrixFOV(50, w / h, 1, 200)
        img = self._bc.getCameraImage(w, h, view, proj, renderer=p.ER_TINY_RENDERER)[2]
        return np.reshape(np.asarray(img, dtype=np.uint8), (h, w, 4))[:, :, :3]

    def close(self):
        if self._bc is not None:
            self._bc.disconnect()
            self._bc = None
