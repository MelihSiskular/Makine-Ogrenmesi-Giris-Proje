"""PyBullet 3D scene: lot, walls, parked cars (static boxes), goal marker, ego car.

The ego car is moved kinematically (resetBasePositionAndOrientation); PyBullet is used only for
collision detection (contact points), ray sensors (rayTestBatch) and rendering.
Ego has mass 1 only so Bullet does not skip static-vs-static pairs; stepSimulation is never called.
"""
import math
import os
import numpy as np
import pybullet as p

LOT_HALF_X, LOT_HALF_Y = 15.0, 10.0      # lot 30 x 20 m
SLOT_W, SLOT_D = 2.5, 5.0                # slot 2.5 x 5 m
N_PER_ROW = 8
CAR_L, CAR_W = 4.0, 1.8
RAY_Z = 0.5
RAY_START_EPS = 0.02
FAR = 1000.0                             # where unused parked-car bodies are parked

# ---- entrance (v3): the lot is no longer closed. A gate in the east wall (aisle level) leads to an access road
GATE_HALF = 2.6                          # half width of gate / road (m)
ROAD_LEN = 16.0                          # access road outside the east wall (m), closed by a hedge at its end
ENTRY_START_X = (LOT_HALF_X + 7.0, LOT_HALF_X + 13.0)   # where the "arrive from outside" level spawns the car

# ---- look (VISUAL ONLY: none of this has a collision shape, rays/collisions/obs are unchanged) ----
ASPHALT = [0.30, 0.31, 0.34, 1]
GRASS = [0.36, 0.62, 0.34, 1]
CURB = [0.80, 0.79, 0.74, 1]
WALL = [0.84, 0.82, 0.77, 1]
LINE = [0.97, 0.97, 0.97, 1]
CENTER_LINE = [0.96, 0.80, 0.22, 1]
BARRIER = [0.80, 0.80, 0.77, 1]
HEDGE = [0.17, 0.44, 0.20, 1]
TRUNK = [0.36, 0.24, 0.14, 1]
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
    def __init__(self, gui=False, visible_walls=None):
        # visible_walls=False hides the lot walls in renders only (collision and rays unchanged).
        # Default: visible, unless the environment variable PARK_HIDE_WALLS=1 is set.
        self.visible_walls = (os.environ.get("PARK_HIDE_WALLS", "0") != "1") if visible_walls is None else bool(visible_walls)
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

    def _box_vis_off(self, hx, hy, hz, rgba, dz):
        """Box visual shifted by dz in the body frame (so a tall collision box can look like a low barrier)."""
        return p.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], rgbaColor=rgba,
                                   visualFramePosition=[0, 0, dz], physicsClientId=self.c)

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
        road_cx = LOT_HALF_X + ROAD_LEN / 2 - 0.5
        shapes.append(([ROAD_LEN / 2 + 0.5, GATE_HALF + 0.35, 0.05], [road_cx, 0, -0.05], ASPHALT))   # access road
        for k in range(6):                                                                  # road centre dashes
            shapes.append(([0.6, 0.06, 0.005], [LOT_HALF_X + 2.0 + 2.4 * k, 0.0, 0.006], CENTER_LINE))
        for k in range(0, len(shapes), 8):
            chunk = shapes[k:k + 8]
            vis = p.createVisualShapeArray(
                shapeTypes=[p.GEOM_BOX] * len(chunk), halfExtents=[s[0] for s in chunk],
                visualFramePositions=[s[1] for s in chunk], rgbaColors=[s[2] for s in chunk],
                physicsClientId=c)
            p.createMultiBody(0, -1, vis, [0, 0, 0], physicsClientId=c)

        # decoration outside the lot: trees all around + bushes along the back (visual only, no collision)
        deco = []   # (type, radius, length, pos, rgba)
        trng = np.random.RandomState(5)

        def tree(x, y, sc_=1.0):
            leaf = [0.12 + 0.10 * trng.rand(), 0.40 + 0.20 * trng.rand(), 0.14 + 0.08 * trng.rand(), 1]
            deco.append((p.GEOM_CYLINDER, 0.20 * sc_, 1.8 * sc_, [x, y, 0.9 * sc_], TRUNK))
            deco.append((p.GEOM_SPHERE, 1.55 * sc_, 0, [x, y, 2.7 * sc_], leaf))
            deco.append((p.GEOM_SPHERE, 1.05 * sc_, 0, [x + 0.1, y, 3.8 * sc_], [leaf[0] * 0.9, leaf[1] * 1.08, leaf[2], 1]))

        for x in np.arange(-27.0, 27.1, 4.2):                      # north and south rows (two depths)
            for y in (LOT_HALF_Y + 5.6, -LOT_HALF_Y - 5.6):
                tree(x + trng.uniform(-0.8, 0.8), y + trng.uniform(-0.8, 0.8), trng.uniform(0.85, 1.25))
        for x in np.arange(-24.0, 24.1, 6.5):
            tree(x + trng.uniform(-1, 1), LOT_HALF_Y + 10.5 + trng.uniform(-1, 1), trng.uniform(1.0, 1.4))
        for y in np.arange(-12.0, 12.1, 4.0):                      # west side
            tree(-LOT_HALF_X - 5.2 + trng.uniform(-0.8, 0.8), y + trng.uniform(-0.6, 0.6), trng.uniform(0.85, 1.25))
        for y in (-12.0, -8.5, 8.5, 12.0):                         # east side (leave the road corridor free)
            tree(LOT_HALF_X + 5.2 + trng.uniform(-0.8, 0.8), y + trng.uniform(-0.5, 0.5), trng.uniform(0.85, 1.25))
        for x in np.arange(LOT_HALF_X + 6.0, LOT_HALF_X + ROAD_LEN + 6.0, 4.5):   # along the access road
            for sy in (1, -1):
                tree(x + trng.uniform(-0.6, 0.6), sy * (GATE_HALF + 3.4 + trng.uniform(0, 0.8)), trng.uniform(0.8, 1.1))
        for k in range(-7, 8):                                     # bush row behind the back wall
            deco.append((p.GEOM_SPHERE, 0.9, 0, [2.1 * k, LOT_HALF_Y + 3.0, 0.55],
                         [0.16 + 0.05 * ((k * 7) % 3), 0.45 + 0.06 * ((k * 5) % 3), 0.18, 1]))
        for k in range(0, len(deco), 8):
            chunk = deco[k:k + 8]
            vis = p.createVisualShapeArray(
                shapeTypes=[d[0] for d in chunk], halfExtents=[[0, 0, 0]] * len(chunk),
                radii=[d[1] for d in chunk], lengths=[d[2] or 0.2 for d in chunk],
                visualFramePositions=[d[3] for d in chunk], rgbaColors=[d[4] for d in chunk],
                physicsClientId=c)
            p.createMultiBody(0, -1, vis, [0, 0, 0], physicsClientId=c)

        # walls (collision + visual); the east wall has a gate of width 2*GATE_HALF at aisle level
        t, h = 0.25, 1.0
        wy0, wy1 = GATE_HALF, LOT_HALF_Y + 2 * t
        for (cx, cy, hx, hy) in [(LOT_HALF_X + t, (wy0 + wy1) / 2, t, (wy1 - wy0) / 2),
                                 (LOT_HALF_X + t, -(wy0 + wy1) / 2, t, (wy1 - wy0) / 2),
                                 (-LOT_HALF_X - t, 0, t, LOT_HALF_Y + 2 * t),
                                 (0, LOT_HALF_Y + t, LOT_HALF_X + 2 * t, t),
                                 (0, -LOT_HALF_Y - t, LOT_HALF_X + 2 * t, t)]:
            vis = self._box_vis(hx, hy, h, WALL) if self.visible_walls else -1
            p.createMultiBody(0, self._box_col(hx, hy, h), vis, [cx, cy, h], physicsClientId=c)
        # access road: concrete barriers on both sides (collision box 1.2 m tall for the sensors, looks 0.55 m tall)
        rx0, rx1 = LOT_HALF_X + 2 * t, LOT_HALF_X + ROAD_LEN
        for sy in (1, -1):
            hx, hy = (rx1 - rx0) / 2, 0.2
            p.createMultiBody(0, self._box_col(hx, hy, 0.6), self._box_vis_off(hx, hy, 0.275, BARRIER, -0.325),
                              [(rx0 + rx1) / 2, sy * (GATE_HALF + 0.2), 0.6], physicsClientId=c)
        p.createMultiBody(0, self._box_col(t, GATE_HALF + 0.4, h), self._box_vis(t, GATE_HALF + 0.4, h, HEDGE),
                          [rx1 + t, 0, h], physicsClientId=c)                                    # hedge closes the road

        # gate frame, "P" sign, open boom barrier and a ticket booth (visual only)
        g = []   # (halfExtents, pos, rgba)
        gx = LOT_HALF_X + 0.9
        for sy in (1, -1):
            g.append(([0.22, 0.22, 1.7], [gx, sy * (GATE_HALF + 0.45), 1.7], [0.85, 0.84, 0.80, 1]))     # pillars
        g.append(([0.28, GATE_HALF + 0.7, 0.2], [gx, 0, 3.5], [0.85, 0.84, 0.80, 1]))                     # beam
        for sx_ in (-0.3, 0.3):                                                                             # sign, both faces
            g.append(([0.04, 1.0, 0.5], [gx + sx_, 0, 3.5], [0.10, 0.30, 0.80, 1]))
            q = 1 if sx_ > 0 else -1
            for (hy_, hz_, py_, pz_) in ((0.07, 0.30, -0.18 * q, 3.5), (0.28, 0.07, 0.04 * q, 3.72),
                                          (0.28, 0.07, 0.04 * q, 3.42), (0.07, 0.17, 0.28 * q, 3.57)):    # letter P
                g.append(([0.05, hy_, hz_], [gx + sx_ + (0.04 if q > 0 else -0.04), py_, pz_], [1, 1, 1, 1]))
        bx, by = LOT_HALF_X + 4.2, GATE_HALF + 1.6
        g.append(([0.15, 0.15, 0.55], [bx, by - 1.0, 0.55], [0.85, 0.12, 0.12, 1]))                      # boom post
        g.append(([0.05, 0.05, 1.0], [bx, by - 1.0, 1.7], [0.97, 0.97, 0.97, 1]))                        # boom (open)
        g.append(([1.0, 0.8, 1.15], [bx + 1.6, by + 0.3, 1.15], [0.93, 0.90, 0.82, 1]))                  # booth
        g.append(([0.55, 0.82, 0.30], [bx + 0.62, by + 0.3, 1.45], [0.10, 0.13, 0.18, 1]))               # booth window
        g.append(([1.35, 1.15, 0.08], [bx + 1.6, by + 0.3, 2.38], [0.82, 0.18, 0.16, 1]))                # booth roof
        for k in range(0, len(g), 8):
            chunk = g[k:k + 8]
            vis = p.createVisualShapeArray(
                shapeTypes=[p.GEOM_BOX] * len(chunk), halfExtents=[q[0] for q in chunk],
                visualFramePositions=[q[1] for q in chunk], rgbaColors=[q[2] for q in chunk], physicsClientId=c)
            p.createMultiBody(0, -1, vis, [0, 0, 0], physicsClientId=c)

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
