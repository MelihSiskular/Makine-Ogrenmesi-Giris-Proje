"""PyBullet 3D scene: lot, walls, parked cars (static boxes), goal marker, ego car.

The ego car is moved kinematically (resetBasePositionAndOrientation); PyBullet is used only for
collision detection (contact points), ray sensors (rayTestBatch) and rendering.
Ego has mass 1 only so Bullet does not skip static-vs-static pairs; stepSimulation is never called.
"""
import math
import numpy as np
import pybullet as p

LOT_HALF_X, LOT_HALF_Y = 15.0, 10.0      # lot 30 x 20 m
SLOT_W, SLOT_D = 2.5, 5.0                # slot 2.5 x 5 m
N_PER_ROW = 8
CAR_L, CAR_W = 4.0, 1.8
RAY_Z = 0.5
RAY_START_EPS = 0.02
FAR = 1000.0                             # where unused parked-car bodies are parked

# ---- look (VISUAL ONLY: none of this has a collision shape, rays/collisions/obs are unchanged) ----
ASPHALT = [0.30, 0.31, 0.34, 1]
GRASS = [0.36, 0.62, 0.34, 1]
CURB = [0.80, 0.79, 0.74, 1]
WALL = [0.84, 0.82, 0.77, 1]
LINE = [0.97, 0.97, 0.97, 1]
CENTER_LINE = [0.96, 0.80, 0.22, 1]
GOAL_FILL = [0.12, 0.85, 0.35, 1]
GOAL_EDGE = [0.80, 1.00, 0.85, 1]
EGO_BLUE = [0.10, 0.38, 0.98, 1]
CAR_PALETTE = [[0.86, 0.15, 0.15, 1], [0.94, 0.94, 0.94, 1], [0.62, 0.65, 0.70, 1],
               [0.88, 0.80, 0.62, 1], [0.97, 0.76, 0.12, 1], [0.12, 0.55, 0.50, 1],
               [0.90, 0.45, 0.10, 1], [0.45, 0.20, 0.60, 1]]


def _make_slots():
    poses = []
    for y, yaw in ((7.5, math.pi / 2), (-7.5, -math.pi / 2)):   # nose toward the wall
        for i in range(N_PER_ROW):
            poses.append((-8.75 + SLOT_W * i, y, yaw))
    return np.array(poses)


SLOTS = _make_slots()                    # (16, 3): x, y, yaw
N_SLOTS = len(SLOTS)


def _quat(yaw):
    return p.getQuaternionFromEuler([0, 0, yaw])


class ParkingScene:
    def __init__(self, gui=False):
        self.gui = gui
        self.c = p.connect(p.GUI if gui else p.DIRECT)
        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.c)
            p.resetDebugVisualizerCamera(26, 0, -65, [0, 0, 0], physicsClientId=self.c)
        self._build()

    # ---------- construction ----------
    def _box_col(self, hx, hy, hz):
        return p.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], physicsClientId=self.c)

    def _box_vis(self, hx, hy, hz, rgba):
        return p.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], rgbaColor=rgba,
                                   physicsClientId=self.c)

    def _car_visual(self, body_rgba, stripe=False):
        """Car-like visual: body, glass cabin, roof, 4 wheels, head/tail lights (11 shapes, visual only).
        Frame: base origin = center of the collision box (z=0.7 above ground), +x = front."""
        g = -0.7                                   # ground level in the base frame
        wheel_q = p.getQuaternionFromEuler([math.pi / 2, 0, 0])   # cylinder axis -> y
        S = []                                     # (type, half_extents/size, pos, orient, rgba)
        B, ID = body_rgba, [0, 0, 0, 1]
        S.append((p.GEOM_BOX, [2.0, 0.9, 0.27], [0, 0, g + 0.5], ID, B))                    # lower body
        S.append((p.GEOM_BOX, [1.0, 0.8, 0.27], [-0.25, 0, g + 1.04], ID, [0.08, 0.1, 0.14, 1]))   # glass cabin
        S.append((p.GEOM_BOX, [0.6, 0.74, 0.03], [-0.25, 0, g + 1.34], ID, B))              # roof
        S.append((p.GEOM_BOX, [2.25, 1.05, 0.004], [0, 0, g + 0.012], ID, [0.14, 0.15, 0.17, 1]))   # shadow
        if stripe:                                 # white racing stripe so the ego car is easy to spot
            S.append((p.GEOM_BOX, [1.95, 0.12, 0.012], [0, 0, g + 0.78], ID, [0.97, 0.97, 0.97, 1]))
        for sx in (1.25, -1.25):
            for sy in (0.82, -0.82):
                S.append((p.GEOM_CYLINDER, None, [sx, sy, g + 0.33], wheel_q, [0.05, 0.05, 0.05, 1]))
        for sy in (0.6, -0.6):
            S.append((p.GEOM_BOX, [0.03, 0.14, 0.06], [2.0, sy, g + 0.6], ID, [1.0, 1.0, 0.75, 1]))    # headlights
        S.append((p.GEOM_BOX, [0.03, 0.7, 0.05], [-2.0, 0, g + 0.62], ID, [0.85, 0.05, 0.05, 1]))     # tail light bar
        kw = dict(shapeTypes=[s[0] for s in S],
                  halfExtents=[s[1] or [0, 0, 0] for s in S],
                  radii=[0.33] * len(S), lengths=[0.25] * len(S),
                  visualFramePositions=[s[2] for s in S],
                  visualFrameOrientations=[s[3] for s in S],
                  rgbaColors=[s[4] for s in S], physicsClientId=self.c)
        return p.createVisualShapeArray(**kw)

    def _build(self):
        c = self.c
        # ground + slot lines (visual only). createVisualShapeArray crashes with >~16 shapes -> chunk it.
        shapes = [([90.0, 60.0, 0.1], [0, 0, -0.2], GRASS),                                  # grass all around
                  ([LOT_HALF_X + 2.6, LOT_HALF_Y + 2.6, 0.04], [0, 0, -0.07], CURB),         # sidewalk ring
                  ([LOT_HALF_X, LOT_HALF_Y, 0.05], [0, 0, -0.05], ASPHALT)]
        for y0 in (7.5, -7.5):
            for i in range(N_PER_ROW + 1):
                shapes.append(([0.06, SLOT_D / 2, 0.005], [-10.0 + SLOT_W * i, y0, 0.006], LINE))
        for k in range(12):                                                                 # dashed aisle line
            shapes.append(([0.6, 0.06, 0.005], [-13.2 + 2.4 * k, 0.0, 0.006], CENTER_LINE))
        for k in range(0, len(shapes), 8):
            chunk = shapes[k:k + 8]
            vis = p.createVisualShapeArray(
                shapeTypes=[p.GEOM_BOX] * len(chunk), halfExtents=[s[0] for s in chunk],
                visualFramePositions=[s[1] for s in chunk], rgbaColors=[s[2] for s in chunk],
                physicsClientId=c)
            p.createMultiBody(0, -1, vis, [0, 0, 0], physicsClientId=c)

        # decoration outside the lot: bushes along the back (visual only)
        bush = []
        for k in range(-7, 8):
            bush.append((p.GEOM_SPHERE, [0, 0, 0], [2.1 * k, LOT_HALF_Y + 4.6, 0.55],
                         [0.16 + 0.05 * ((k * 7) % 3), 0.45 + 0.06 * ((k * 5) % 3), 0.18, 1]))
        for k in range(0, len(bush), 8):
            chunk = bush[k:k + 8]
            vis = p.createVisualShapeArray(
                shapeTypes=[b[0] for b in chunk], halfExtents=[b[1] for b in chunk],
                radii=[0.9] * len(chunk), visualFramePositions=[b[2] for b in chunk],
                rgbaColors=[b[3] for b in chunk], physicsClientId=c)
            p.createMultiBody(0, -1, vis, [0, 0, 0], physicsClientId=c)

        # walls (collision + visual)
        t, h = 0.25, 1.0
        for (cx, cy, hx, hy) in [(LOT_HALF_X + t, 0, t, LOT_HALF_Y + 2 * t),
                                 (-LOT_HALF_X - t, 0, t, LOT_HALF_Y + 2 * t),
                                 (0, LOT_HALF_Y + t, LOT_HALF_X + 2 * t, t),
                                 (0, -LOT_HALF_Y - t, LOT_HALF_X + 2 * t, t)]:
            p.createMultiBody(0, self._box_col(hx, hy, h), self._box_vis(hx, hy, h, WALL),
                              [cx, cy, h], physicsClientId=c)

        # pool of parked cars (one per slot); unused ones are parked far away
        self.parked = []
        rng = np.random.RandomState(0)
        for _ in range(N_SLOTS):
            color = CAR_PALETTE[int(rng.randint(len(CAR_PALETTE)))]
            body = p.createMultiBody(0, self._box_col(CAR_L / 2, CAR_W / 2, 0.7),
                                     self._car_visual(color),
                                     [FAR, FAR, 0.7], physicsClientId=c)
            self.parked.append(body)

        # goal marker (visual only, no collision): green fill + light border
        gx_, gy_ = SLOT_D / 2 - 0.05, SLOT_W / 2 - 0.05
        gs = [([gx_, gy_, 0.01], [0, 0, 0], GOAL_FILL),
              ([gx_, 0.07, 0.012], [0, gy_ - 0.07, 0.004], GOAL_EDGE),
              ([gx_, 0.07, 0.012], [0, -gy_ + 0.07, 0.004], GOAL_EDGE),
              ([0.07, gy_, 0.012], [gx_ - 0.07, 0, 0.004], GOAL_EDGE),
              ([0.07, gy_, 0.012], [-gx_ + 0.07, 0, 0.004], GOAL_EDGE)]
        gvis = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_BOX] * len(gs), halfExtents=[q[0] for q in gs],
            visualFramePositions=[q[1] for q in gs], rgbaColors=[q[2] for q in gs], physicsClientId=c)
        self.goal = p.createMultiBody(0, -1, gvis, [FAR, FAR, 0.02], physicsClientId=c)

        # ego car: collision box + car visual (blue)
        col = self._box_col(CAR_L / 2, CAR_W / 2, 0.7)
        vis = self._car_visual(EGO_BLUE, stripe=True)
        self.ego = p.createMultiBody(1.0, col, vis, [0, 0, 0.7], physicsClientId=c)

    # ---------- per-episode setup ----------
    def set_layout(self, goal_slot, occupied):
        c = self.c
        for i, body in enumerate(self.parked):
            if i in occupied:
                x, y, yaw = SLOTS[i]
                p.resetBasePositionAndOrientation(body, [x, y, 0.7], _quat(yaw), physicsClientId=c)
            else:
                p.resetBasePositionAndOrientation(body, [FAR + 10 * i, FAR, 0.7], [0, 0, 0, 1], physicsClientId=c)
        x, y, yaw = SLOTS[goal_slot]
        p.resetBasePositionAndOrientation(self.goal, [x, y, 0.02], _quat(yaw), physicsClientId=c)

    def set_ego_pose(self, x, y, yaw):
        p.resetBasePositionAndOrientation(self.ego, [x, y, 0.7], _quat(yaw), physicsClientId=self.c)

    # ---------- sensing ----------
    def in_collision(self):
        p.performCollisionDetection(physicsClientId=self.c)
        for cp in p.getContactPoints(bodyA=self.ego, physicsClientId=self.c):
            if cp[8] < 0.0:                      # contactDistance < 0 -> penetrating
                return True
        return False

    def cast_rays(self, x, y, yaw, rel_angles, hull_r, max_range):
        """Distances from the car hull (not center) along rays; max_range if nothing hit."""
        a = yaw + rel_angles
        d = np.stack([np.cos(a), np.sin(a)], 1)
        s = np.array([x, y]) + d * (hull_r + RAY_START_EPS)[:, None]
        e = s + d * max_range
        frm = np.column_stack([s, np.full(len(a), RAY_Z)])
        to = np.column_stack([e, np.full(len(a), RAY_Z)])
        res = p.rayTestBatch(frm.tolist(), to.tolist(), physicsClientId=self.c)
        frac = np.fromiter((r[2] for r in res), dtype=float, count=len(res))
        return np.minimum(RAY_START_EPS + frac * max_range, max_range)

    # ---------- rendering ----------
    def render_rgb(self, width=640, height=480):
        view = p.computeViewMatrixFromYawPitchRoll([0, 0, 0], 26, 0, -65, 0, 2, physicsClientId=self.c)
        proj = p.computeProjectionMatrixFOV(60, width / height, 0.1, 100, physicsClientId=self.c)
        img = p.getCameraImage(width, height, view, proj, renderer=p.ER_TINY_RENDERER,
                               physicsClientId=self.c)
        return np.reshape(img[2], (height, width, 4))[:, :, :3].astype(np.uint8)

    def close(self):
        if p.isConnected(self.c):
            p.disconnect(self.c)
