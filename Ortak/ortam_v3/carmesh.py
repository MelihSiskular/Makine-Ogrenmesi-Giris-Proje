"""Procedural low-poly modern car meshes (OBJ), visual only."""
import math, os
import numpy as np

def _write_obj(path, tris):
    """tris: list of (v0,v1,v2) each a 3-vector. Flat shaded, per-face normals."""
    V, N, F = [], [], []
    for a, b, c in tris:
        a, b, c = map(np.asarray, (a, b, c))
        b, c = c, b   # flip winding: faces must point outward (otherwise the car looks hollow)
        n = np.cross(b - a, c - a); l = np.linalg.norm(n)
        n = n / l if l > 1e-12 else np.array([0, 0, 1.0])
        base = len(V)
        V += [a, b, c]; N += [n, n, n]
        F.append((base + 1, base + 2, base + 3))
    with open(path, "w") as f:
        for v in V: f.write("v %.5f %.5f %.5f\n" % tuple(v))
        for n in N: f.write("vn %.5f %.5f %.5f\n" % tuple(n))
        for a, b, c in F: f.write("f %d//%d %d//%d %d//%d\n" % (a, a, b, b, c, c))

def _ring(x, hw, z0, z1, bevel):
    """Rounded-rect cross-section (octagon) at position x. y = half width, z from z0 to z1."""
    b = min(bevel, hw * 0.9, (z1 - z0) * 0.45)
    pts = [(-hw + b, z0), (hw - b, z0), (hw, z0 + b), (hw, z1 - b), (hw - b, z1), (-hw + b, z1), (-hw, z1 - b), (-hw, z0 + b)]
    return [np.array([x, y, z]) for y, z in pts]

def _loft(rings, cap=True):
    tris = []
    n = len(rings[0])
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            tris += [(r0[i], r1[i], r1[j]), (r0[i], r1[j], r0[j])]
    if cap:
        for ring, flip in ((rings[0], True), (rings[-1], False)):
            c = sum(ring) / len(ring)
            for i in range(n):
                j = (i + 1) % n
                tris.append((c, ring[j], ring[i]) if not flip else (c, ring[i], ring[j]))
    return tris

def _frustum(x0b, x1b, x0t, x1t, hwb, hwt, zb, zt):
    """Box that narrows towards the top (cabin / glass). x0=rear, x1=front."""
    B = [np.array(p) for p in ((x0b, -hwb, zb), (x1b, -hwb, zb), (x1b, hwb, zb), (x0b, hwb, zb))]
    T = [np.array(p) for p in ((x0t, -hwt, zt), (x1t, -hwt, zt), (x1t, hwt, zt), (x0t, hwt, zt))]
    return _loft([B, T], cap=True)

def build(outdir, kind="sedan"):
    os.makedirs(outdir, exist_ok=True)
    # side profile along x (rear -2.0 ... front +2.0): (x, half_width, z_bottom, z_top)
    prof = [(-2.0, 0.78, 0.28, 0.62), (-1.88, 0.86, 0.26, 0.82), (-1.4, 0.90, 0.25, 0.92),
            (-0.4, 0.90, 0.25, 0.94), (0.7, 0.90, 0.25, 0.94), (1.5, 0.88, 0.25, 0.86),
            (1.9, 0.82, 0.27, 0.74), (2.0, 0.74, 0.30, 0.60)]
    rings = [_ring(x, hw, zb, zt, 0.22) for x, hw, zb, zt in prof]
    _write_obj(os.path.join(outdir, "body.obj"), _loft(rings))
    # glass greenhouse (dark) and roof panel (body colour)
    _write_obj(os.path.join(outdir, "glass.obj"), _frustum(-1.45, 0.85, -0.85, 0.35, 0.80, 0.66, 0.90, 1.38))
    _write_obj(os.path.join(outdir, "roof.obj"), _frustum(-1.00, 0.48, -0.82, 0.31, 0.71, 0.64, 1.28, 1.43))
    return outdir

if __name__ == "__main__":
    build("/tmp/carmesh"); print("ok")
