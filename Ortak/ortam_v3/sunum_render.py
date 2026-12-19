"""Sunum icin modern 3D goruntu uretici (yalnizca gorsel; ortamin gozlemlerini/odullerini etkilemez).

Kullanim:  python sunum_render.py            -> ana_gorsel.png, seviyeler.png
Gerekenler: pybullet, numpy, opencv-python ve env/scene.py (v2 gorunum) ile env/curriculum.py (v2 seviyeler).
"""
import math, os, sys, tempfile
import numpy as np
import cv2
import pybullet as p

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import carmesh
from env import scene as sc
from env.curriculum import LEVELS, FIXED_SLOT

MESH_DIR = carmesh.build(os.path.join(tempfile.gettempdir(), "car_meshes"))


def modern_car_visual(self, body_rgba, stripe=False):
    """Low-poly modern car: lofted body, tapered glass cabin, roof, wheels with rims, lights."""
    g = -0.7
    wheel_q = p.getQuaternionFromEuler([math.pi / 2, 0, 0])
    ID = [0, 0, 0, 1]
    B = list(body_rgba)
    S = []   # (type, file, half_extents, radius, length, pos, orient, rgba)
    S.append((p.GEOM_MESH, MESH_DIR + "/body.obj", None, 0, 0, [0, 0, g], ID, B))
    S.append((p.GEOM_MESH, MESH_DIR + "/glass.obj", None, 0, 0, [0, 0, g], ID, B))   # cabin in body colour (closed roof)
    D = [0.07, 0.09, 0.13, 1]
    eul = p.getQuaternionFromEuler
    # windows as thin dark panels on the cabin surface
    S.append((p.GEOM_BOX, None, [0.33, 0.60, 0.012], 0, 0, [0.60 + 0.011, 0, g + 1.14 + 0.011], eul([0, math.radians(43.8), 0]), D))        # windshield
    S.append((p.GEOM_BOX, None, [0.36, 0.60, 0.012], 0, 0, [-1.15 - 0.010, 0, g + 1.14 + 0.012], eul([0, math.radians(-38.7), 0]), D))      # rear window
    for sy_, ph in ((1, 0), (-1, 0)):
        S.append((p.GEOM_BOX, None, [0.60, 0.012, 0.16], 0, 0, [-0.30, sy_ * 0.742, g + 1.12], eul([math.radians(ph), 0, 0]), D))          # side windows
    for sx in (1.22, -1.22):
        for sy in (0.84, -0.84):
            S.append((p.GEOM_CYLINDER, None, None, 0.32, 0.20, [sx, sy, g + 0.32], wheel_q, [0.04, 0.04, 0.045, 1]))
            S.append((p.GEOM_CYLINDER, None, None, 0.19, 0.22, [sx, sy * 1.02, g + 0.32], wheel_q, [0.78, 0.8, 0.84, 1]))
    S.append((p.GEOM_BOX, None, [0.04, 0.72, 0.04], 0, 0, [-1.99, 0, g + 0.7], ID, [0.9, 0.05, 0.08, 1]))
    if stripe:
        S.append((p.GEOM_BOX, None, [0.62, 0.10, 0.012], 0, 0, [-0.25, 0, g + 1.402], ID, [0.97, 0.97, 0.97, 1]))
    kw = dict(shapeTypes=[s[0] for s in S],
              fileNames=[s[1] or "" for s in S],
              meshScales=[[1, 1, 1]] * len(S),
              halfExtents=[s[2] or [0, 0, 0] for s in S],
              radii=[s[3] or 0.3 for s in S], lengths=[s[4] or 0.2 for s in S],
              visualFramePositions=[s[5] for s in S], visualFrameOrientations=[s[6] for s in S],
              rgbaColors=[s[7] for s in S], physicsClientId=self.c)
    return p.createVisualShapeArray(**kw)


sc.ParkingScene._car_visual = modern_car_visual


def hide_wall(scene, side):
    """Sunum icin: kameraya yakin duvari goruntuden kaldir (stepSimulation calismadigi icin carpisma etkilenmez)."""
    for b in range(p.getNumBodies(physicsClientId=scene.c)):
        cs = p.getCollisionShapeData(b, -1, physicsClientId=scene.c)
        if not cs or cs[0][2] != p.GEOM_BOX:
            continue
        pos, _ = p.getBasePositionAndOrientation(b, physicsClientId=scene.c)
        if side == "south" and abs(pos[1] + sc.LOT_HALF_Y + 0.25) < 0.05 or side == "north" and abs(pos[1] - sc.LOT_HALF_Y - 0.25) < 0.05:
            p.resetBasePositionAndOrientation(b, [sc.FAR, sc.FAR, 1.0], [0, 0, 0, 1], physicsClientId=scene.c)


def hide_lot_walls(scene):
    """Sunum icin: otoparki cevreleyen tum duvarlari goruntuden kaldir (yol bariyerleri ve cali kalir)."""
    for b in range(p.getNumBodies(physicsClientId=scene.c)):
        cs = p.getCollisionShapeData(b, -1, physicsClientId=scene.c)
        if not cs or cs[0][2] != p.GEOM_BOX:
            continue
        pos, _ = p.getBasePositionAndOrientation(b, physicsClientId=scene.c)
        if abs(pos[2] - 1.0) < 0.01 and (abs(abs(pos[0]) - sc.LOT_HALF_X - 0.25) < 0.05 or abs(abs(pos[1]) - sc.LOT_HALF_Y - 0.25) < 0.05):
            p.resetBasePositionAndOrientation(b, [sc.FAR, sc.FAR, 1.0], [0, 0, 0, 1], physicsClientId=scene.c)


def sky(h, w, horizon):
    """Vertical gradient: deep blue on top -> pale at the horizon."""
    t = np.clip(np.linspace(0, 1, h)[:, None] / max(horizon, 1e-3), 0, 1)
    top = np.array([196, 120, 52], float)      # BGR (blue-ish)
    hor = np.array([250, 236, 222], float)
    col = top[None, :] * (1 - t) + hor[None, :] * t
    return np.repeat(col[:, None, :], w, axis=1)


def render(scene, w=1920, h=1080, ss=1.5, target=(0, -1.5, 0), dist=34, yaw=18, pitch=-38, fov=38,
           light=(-0.55, -0.35, 1.0)):
    W, H = int(w * ss), int(h * ss)
    view = p.computeViewMatrixFromYawPitchRoll(list(target), dist, yaw, pitch, 0, 2, physicsClientId=scene.c)
    proj = p.computeProjectionMatrixFOV(fov, W / H, 0.5, 400, physicsClientId=scene.c)
    img = p.getCameraImage(W, H, view, proj, shadow=1, lightDirection=list(light), lightColor=[1, 0.97, 0.92],
                           lightDistance=60, lightAmbientCoeff=0.55, lightDiffuseCoeff=0.55,
                           lightSpecularCoeff=0.25, renderer=p.ER_TINY_RENDERER, physicsClientId=scene.c)
    rgb = np.reshape(img[2], (H, W, 4))[:, :, :3].astype(np.float32)[:, :, ::-1]   # -> BGR
    seg = np.reshape(img[4], (H, W))
    bg = seg < 0
    rows = np.where(bg.any(axis=1))[0]
    horizon = (rows.max() + 1) / H if len(rows) else 0.0
    if horizon > 0:
        sk = sky(H, W, horizon)
        rgb[bg] = sk[bg]
    # gentle tone: contrast + vignette
    rgb = np.clip((rgb - 128) * 1.06 + 128 + 6, 0, 255)
    yy, xx = np.mgrid[0:H, 0:W]
    v = 1 - 0.20 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2
    rgb *= v[:, :, None]
    out = cv2.resize(rgb.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA)
    return out


def level_scene(scene, lv, rng):
    goal = int(rng.randint(sc.N_SLOTS)) if lv.random_slot else FIXED_SLOT
    others = [i for i in range(sc.N_SLOTS) if i != goal]
    occ = set(rng.choice(others, size=min(lv.n_parked, len(others)), replace=False).tolist())
    scene.set_layout(goal, occ)
    if lv.start_outside:
        x, y, yaw = rng.uniform(*sc.ENTRY_START_X), rng.uniform(-0.8, 0.8), math.pi + rng.uniform(-0.2, 0.2)
    elif lv.random_start:
        x, y, yaw = rng.uniform(-12, 12), rng.uniform(-3, 3), rng.uniform(-math.pi, math.pi)
    else:
        sx, sy, syaw = sc.SLOTS[goal]
        x = sx + rng.uniform(-1.5, 1.5); y = -1.0 * np.sign(sy) * rng.uniform(0, 1); yaw = syaw + rng.uniform(-0.26, 0.26)
    scene.set_ego_pose(x, y, yaw)


def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 46), (28, 28, 30), -1)
    cv2.putText(img, text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    return img


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    scene = sc.ParkingScene(gui=False)
    hide_lot_walls(scene)
    rng = np.random.RandomState(11)
    # ana gorsel: kalabalik otopark, ego hedefe yaklasirken
    scene.set_layout(3, {0, 1, 2, 5, 6, 9, 11, 12, 14})
    scene.set_ego_pose(-5.2, 1.6, 0.35)
    cv2.imwrite(os.path.join(out, "ana_gorsel.png"), render(scene, target=(3, 0, 0), dist=40, yaw=20, pitch=-41, fov=36))
    # giris sahnesi: disaridan gelen arac
    scene.set_layout(3, {1, 6, 12})
    scene.set_ego_pose(24.5, 0.3, math.pi + 0.04)
    cv2.imwrite(os.path.join(out, "giris_sahnesi.png"), render(scene, target=(12, -0.5, 0), dist=44, yaw=62, pitch=-30, fov=34))
    # seviyeler: 9 panel
    tiles = []
    for k, lv in enumerate(LEVELS):
        level_scene(scene, lv, rng)
        wide = lv.start_outside
        t = render(scene, 960, 540, ss=1.25, target=(6, -1, 0) if wide else (0, -1, 0), dist=40 if wide else 33,
                   yaw=0, pitch=-50, fov=40 if wide else 36)
        tiles.append(label(t, f"{k}: {lv.name}"))
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(os.path.join(out, "seviyeler.png"), grid)
    print("tamam")
