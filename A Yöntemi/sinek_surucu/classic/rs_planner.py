"""
Reeds-Shepp yol planlayıcısı (araç merkezi referanslı).

Kaynak
------
Bu dosya PythonRobotics projesindeki
    PathPlanning/ReedsSheppPath/reeds_shepp_path_planning.py
dosyasından uyarlanmıştır:
    https://github.com/AtsushiSakai/PythonRobotics
Özgün yazar: Atsushi Sakai (@Atsushi_twi); eş yazar: Videh Patel (@videh25).
Yol tiplerinin (CSC, CCC, CCCC, CCSC, CSCC, CCSCC) formülleri özgün dosyadakiyle aynıdır.

Değişiklikler
-------------
- matplotlib, utils.angle ve sys.path bağımlılıkları kaldırıldı; çizim test_rs_planner.py'de.
- Girdi vehicle.State ve dönüş yarıçapı [m], çıktı RSPath (numpy dizileri).
- set_path'teki aynı yol kontrolüne eksik abs() eklendi (farklı adaylar eleniyordu).
- Step size çok büyükse tüm yollar yerine sadece o aday atlanıyor.
- Parça sınırındaki tekrar eden nokta bir kez tutuluyor.
- Eklenenler: kappa, n_cusps, split_by_direction, plan_best.

Özgün lisans (MIT)
------------------
The MIT License (MIT)

Copyright (c) 2016 - now Atsushi Sakai and other contributors:
https://github.com/AtsushiSakai/PythonRobotics/contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from . import vehicle as vh

# Takipçiye direksiyon payı kalsın diye R_MIN'den biraz büyük
TURN_RADIUS = 1.15 * vh.R_MIN
STEP_SIZE = 0.1  # yol örnekleme adımı [m]


@dataclass
class RSPath:
    """Bir Reeds-Shepp yolu. Tüm konumlar araç merkezine aittir."""

    ctypes: list[str]                 # parça tipleri: "L" sol, "R" sağ, "S" düz
    lengths: list[float]              # parça uzunlukları [m]; negatif = geri gidiş
    L: float                          # toplam uzunluk [m] (|lengths| toplamı)
    x: np.ndarray = field(default_factory=lambda: np.empty(0))
    y: np.ndarray = field(default_factory=lambda: np.empty(0))
    yaw: np.ndarray = field(default_factory=lambda: np.empty(0))
    directions: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))  # +1 ileri, -1 geri
    kappa: np.ndarray = field(default_factory=lambda: np.empty(0))  # eğrilik [1/m]; sol +, sağ -

    @property
    def n_cusps(self) -> int:
        """Vites (ileri/geri) değiştirme sayısı."""
        return int(np.count_nonzero(np.diff(self.directions)))

    def delta_ff(self) -> np.ndarray:
        """Eğriliğe karşılık gelen ileri besleme direksiyon açısı [rad]: delta = atan(L * kappa)."""
        return np.arctan(vh.L * self.kappa)

    def split_by_direction(self) -> list["RSPath"]:
        """Yolu ileri/geri parçalara böler; her parça öncekinin son noktasından başlar."""
        change = np.flatnonzero(np.diff(self.directions)) + 1
        bounds = [0, *change.tolist(), len(self.x)]
        pieces = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            start = max(a - 1, 0)
            sl = slice(start, b)
            d = int(self.directions[a])
            seg_len = float(np.sum(np.hypot(np.diff(self.x[sl]), np.diff(self.y[sl]))))
            pieces.append(RSPath(
                ctypes=[], lengths=[d * seg_len], L=seg_len,
                x=self.x[sl], y=self.y[sl], yaw=self.yaw[sl],
                directions=np.full(b - start, d, dtype=int), kappa=self.kappa[sl],
            ))
        return pieces


def mod2pi(x):
    # C++'taki fmod ile tutarlı olacak şekilde.
    v = np.mod(x, np.copysign(2.0 * math.pi, x))
    if v < -math.pi:
        v += 2.0 * math.pi
    else:
        if v > math.pi:
            v -= 2.0 * math.pi
    return v


def polar(x, y):
    r = math.hypot(x, y)
    theta = math.atan2(y, x)
    return r, theta


def left_straight_left(x, y, phi):
    u, t = polar(x - math.sin(phi), y - 1.0 + math.cos(phi))
    if 0.0 <= t <= math.pi:
        v = mod2pi(phi - t)
        if 0.0 <= v <= math.pi:
            return True, [t, u, v], ['L', 'S', 'L']

    return False, [], []


def left_straight_right(x, y, phi):
    u1, t1 = polar(x + math.sin(phi), y - 1.0 - math.cos(phi))
    u1 = u1 ** 2
    if u1 >= 4.0:
        u = math.sqrt(u1 - 4.0)
        theta = math.atan2(2.0, u)
        t = mod2pi(t1 + theta)
        v = mod2pi(t - phi)

        if (t >= 0.0) and (v >= 0.0):
            return True, [t, u, v], ['L', 'S', 'R']

    return False, [], []


def left_x_right_x_left(x, y, phi):
    zeta = x - math.sin(phi)
    eeta = y - 1 + math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 <= 4.0:
        A = math.acos(0.25 * u1)
        t = mod2pi(A + theta + math.pi/2)
        u = mod2pi(math.pi - 2 * A)
        v = mod2pi(phi - t - u)
        return True, [t, -u, v], ['L', 'R', 'L']

    return False, [], []


def left_x_right_left(x, y, phi):
    zeta = x - math.sin(phi)
    eeta = y - 1 + math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 <= 4.0:
        A = math.acos(0.25 * u1)
        t = mod2pi(A + theta + math.pi/2)
        u = mod2pi(math.pi - 2*A)
        v = mod2pi(-phi + t + u)
        return True, [t, -u, -v], ['L', 'R', 'L']

    return False, [], []


def left_right_x_left(x, y, phi):
    zeta = x - math.sin(phi)
    eeta = y - 1 + math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 <= 4.0:
        u = math.acos(1 - u1**2 * 0.125)
        A = math.asin(2 * math.sin(u) / u1)
        t = mod2pi(-A + theta + math.pi/2)
        v = mod2pi(t - u - phi)
        return True, [t, u, -v], ['L', 'R', 'L']

    return False, [], []


def left_right_x_left_right(x, y, phi):
    zeta = x + math.sin(phi)
    eeta = y - 1 - math.cos(phi)
    u1, theta = polar(zeta, eeta)

    # Makalede (2 < u1 <= 4) çözümleri optimal değil kabul ediliyor; u1 > 4 için çözüm yok.
    if u1 <= 2:
        A = math.acos((u1 + 2) * 0.25)
        t = mod2pi(theta + A + math.pi/2)
        u = mod2pi(A)
        v = mod2pi(phi - t + 2*u)
        if ((t >= 0) and (u >= 0) and (v >= 0)):
            return True, [t, u, -u, -v], ['L', 'R', 'L', 'R']

    return False, [], []


def left_x_right_left_x_right(x, y, phi):
    zeta = x + math.sin(phi)
    eeta = y - 1 - math.cos(phi)
    u1, theta = polar(zeta, eeta)
    u2 = (20 - u1**2) / 16

    if (0 <= u2 <= 1):
        u = math.acos(u2)
        A = math.asin(2 * math.sin(u) / u1)
        t = mod2pi(theta + A + math.pi/2)
        v = mod2pi(t - phi)
        if (t >= 0) and (v >= 0):
            return True, [t, -u, -u, v], ['L', 'R', 'L', 'R']

    return False, [], []


def left_x_right90_straight_left(x, y, phi):
    zeta = x - math.sin(phi)
    eeta = y - 1 + math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 >= 2.0:
        u = math.sqrt(u1**2 - 4) - 2
        A = math.atan2(2, math.sqrt(u1**2 - 4))
        t = mod2pi(theta + A + math.pi/2)
        v = mod2pi(t - phi + math.pi/2)
        if (t >= 0) and (v >= 0):
            return True, [t, -math.pi/2, -u, -v], ['L', 'R', 'S', 'L']

    return False, [], []


def left_straight_right90_x_left(x, y, phi):
    zeta = x - math.sin(phi)
    eeta = y - 1 + math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 >= 2.0:
        u = math.sqrt(u1**2 - 4) - 2
        A = math.atan2(math.sqrt(u1**2 - 4), 2)
        t = mod2pi(theta - A + math.pi/2)
        v = mod2pi(t - phi - math.pi/2)
        if (t >= 0) and (v >= 0):
            return True, [t, u, math.pi/2, -v], ['L', 'S', 'R', 'L']

    return False, [], []


def left_x_right90_straight_right(x, y, phi):
    zeta = x + math.sin(phi)
    eeta = y - 1 - math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 >= 2.0:
        t = mod2pi(theta + math.pi/2)
        u = u1 - 2
        v = mod2pi(phi - t - math.pi/2)
        if (t >= 0) and (v >= 0):
            return True, [t, -math.pi/2, -u, -v], ['L', 'R', 'S', 'R']

    return False, [], []


def left_straight_left90_x_right(x, y, phi):
    zeta = x + math.sin(phi)
    eeta = y - 1 - math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 >= 2.0:
        t = mod2pi(theta)
        u = u1 - 2
        v = mod2pi(phi - t - math.pi/2)
        if (t >= 0) and (v >= 0):
            return True, [t, u, math.pi/2, -v], ['L', 'S', 'L', 'R']

    return False, [], []


def left_x_right90_straight_left90_x_right(x, y, phi):
    zeta = x + math.sin(phi)
    eeta = y - 1 - math.cos(phi)
    u1, theta = polar(zeta, eeta)

    if u1 >= 4.0:
        u = math.sqrt(u1**2 - 4) - 4
        A = math.atan2(2, math.sqrt(u1**2 - 4))
        t = mod2pi(theta + A + math.pi/2)
        v = mod2pi(t - phi)
        if (t >= 0) and (v >= 0):
            return True, [t, -math.pi/2, -u, -math.pi/2, v], ['L', 'R', 'S', 'L', 'R']

    return False, [], []


PATH_FUNCTIONS = [
    left_straight_left, left_straight_right,                                # CSC
    left_x_right_x_left, left_x_right_left, left_right_x_left,              # CCC
    left_right_x_left_right, left_x_right_left_x_right,                     # CCCC
    left_x_right90_straight_left, left_x_right90_straight_right,            # CCSC
    left_straight_right90_x_left, left_straight_left90_x_right,             # CSCC
    left_x_right90_straight_left90_x_right,                                 # CCSCC
]


def timeflip(travel_distances):
    return [-x for x in travel_distances]


def reflect(steering_directions):
    swap = {'L': 'R', 'R': 'L', 'S': 'S'}
    return [swap[d] for d in steering_directions]


def _add_path(paths, lengths, ctypes, step_size):
    """Özgün `set_path`. Uzunluklar normalize (birim yarıçap)."""
    total = sum(abs(l) for l in lengths)

    # Aynı yol zaten varsa ekleme
    for p_ctypes, p_lengths, p_total in paths:
        if p_ctypes == ctypes and abs(p_total - total) <= step_size:
            return

    # Örnekleme adımından kısa yolları ekleme
    if total <= step_size:
        return

    paths.append((ctypes, lengths, total))


def _step_too_large(lengths, step_size) -> bool:
    total = sum(abs(d) for d in lengths)
    return any(0.1 * total < abs(d) < step_size for d in lengths)


def _generate_paths(q0, q1, max_curvature, step_size):
    """Özgün generate_path: her yol tipini dört simetrisiyle dener."""
    dx = q1[0] - q0[0]
    dy = q1[1] - q0[1]
    dth = q1[2] - q0[2]
    c = math.cos(q0[2])
    s = math.sin(q0[2])
    x = (c * dx + s * dy) * max_curvature
    y = (-s * dx + c * dy) * max_curvature
    step_size *= max_curvature

    paths = []
    for path_func in PATH_FUNCTIONS:
        for sx, sy, sphi, flip_time, flip_side in (
            (x, y, dth, False, False),
            (-x, y, -dth, True, False),
            (x, -y, -dth, False, True),
            (-x, -y, dth, True, True),
        ):
            ok, lengths, ctypes = path_func(sx, sy, sphi)
            if not ok:
                continue
            if _step_too_large(lengths, step_size):
                continue
            if flip_time:
                lengths = timeflip(lengths)
            if flip_side:
                ctypes = reflect(ctypes)
            _add_path(paths, lengths, ctypes, step_size)

    return paths


def _interpolate(dist, length, mode, max_curvature, origin_x, origin_y, origin_yaw):
    if mode == "S":
        x = origin_x + dist / max_curvature * math.cos(origin_yaw)
        y = origin_y + dist / max_curvature * math.sin(origin_yaw)
        yaw = origin_yaw
    else:
        ldx = math.sin(dist) / max_curvature
        if mode == "L":
            ldy = (1.0 - math.cos(dist)) / max_curvature
            yaw = origin_yaw + dist
        else:  # "R"
            ldy = (1.0 - math.cos(dist)) / -max_curvature
            yaw = origin_yaw - dist
        gdx = math.cos(-origin_yaw) * ldx + math.sin(-origin_yaw) * ldy
        gdy = -math.sin(-origin_yaw) * ldx + math.cos(-origin_yaw) * ldy
        x = origin_x + gdx
        y = origin_y + gdy

    return x, y, yaw, 1 if length > 0.0 else -1


def _local_course(lengths, modes, max_curvature, step_size):
    """Yolu başlangıcın yerel çerçevesinde örnekler. `lengths` normalize."""
    d = step_size * max_curvature
    xs, ys, yaws, dirs, kap = [0.0], [0.0], [0.0], [], []
    ox, oy, oyaw = 0.0, 0.0, 0.0
    k_of = {"L": max_curvature, "R": -max_curvature, "S": 0.0}

    for length, mode in zip(lengths, modes):
        step = d if length >= 0.0 else -d
        dists = np.append(np.arange(0.0, length, step), length)[1:]  # 0 noktası = önceki parçanın sonu
        for dist in dists:
            x, y, yaw, direction = _interpolate(dist, length, mode, max_curvature, ox, oy, oyaw)
            xs.append(x)
            ys.append(y)
            yaws.append(yaw)
            dirs.append(direction)
            kap.append(k_of[mode])
        ox, oy, oyaw = xs[-1], ys[-1], yaws[-1]

    dirs.insert(0, dirs[0])
    kap.insert(0, kap[0])
    return xs, ys, yaws, dirs, kap


def plan_all(start: vh.State, goal: vh.State,
             turning_radius: float = TURN_RADIUS,
             step_size: float = STEP_SIZE) -> list[RSPath]:
    """Tüm Reeds-Shepp aday yolları, kısadan uzuna sıralı."""
    maxc = 1.0 / turning_radius
    q0 = (start.x, start.y, start.yaw)
    q1 = (goal.x, goal.y, goal.yaw)

    result = []
    for ctypes, lengths, total in _generate_paths(q0, q1, maxc, step_size):
        xs, ys, yaws, dirs, kap = _local_course(lengths, ctypes, maxc, step_size)
        xs, ys = np.asarray(xs), np.asarray(ys)

        # Yerel çerçeveden dünya çerçevesine
        c, s = math.cos(q0[2]), math.sin(q0[2])
        result.append(RSPath(
            ctypes=list(ctypes),
            lengths=[float(l) / maxc for l in lengths],
            L=float(total) / maxc,
            x=c * xs - s * ys + q0[0],
            y=s * xs + c * ys + q0[1],
            yaw=np.array([vh.wrap_angle(a + q0[2]) for a in yaws]),
            directions=np.asarray(dirs, dtype=int),
            kappa=np.asarray(kap),
        ))

    result.sort(key=lambda p: p.L)
    return result


def plan(start: vh.State, goal: vh.State,
         turning_radius: float = TURN_RADIUS,
         step_size: float = STEP_SIZE) -> RSPath | None:
    """En kısa Reeds-Shepp yolu; bulunamazsa None."""
    paths = plan_all(start, goal, turning_radius, step_size)
    return paths[0] if paths else None


def plan_best(start: vh.State, goals: list[vh.State],
              turning_radius: float = TURN_RADIUS,
              step_size: float = STEP_SIZE,
              cusp_cost: float = 0.0,
              is_free=None) -> RSPath | None:
    """Hedef pozların tüm adayları içinden uzunluk + cusp_cost * vites değişimi en küçük olan.
    is_free verilirse çarpışan yollar elenir."""
    cands = [p for g in goals for p in plan_all(start, g, turning_radius, step_size)]
    if is_free is not None:
        cands = [p for p in cands if is_free(p)]
    return min(cands, key=lambda p: p.L + cusp_cost * p.n_cusps) if cands else None


def concat(a: RSPath, b: RSPath) -> RSPath:
    """İki yolu uç uca ekler (b, a'nın bittiği pozdan başlamalı)."""
    return RSPath(ctypes=a.ctypes + b.ctypes, lengths=a.lengths + b.lengths, L=a.L + b.L,
                  x=np.concatenate([a.x, b.x[1:]]), y=np.concatenate([a.y, b.y[1:]]),
                  yaw=np.concatenate([a.yaw, b.yaw[1:]]),
                  directions=np.concatenate([a.directions, b.directions[1:]]),
                  kappa=np.concatenate([a.kappa, b.kappa[1:]]))


def plan_via(start: vh.State, waypoints: list[vh.State], goals: list[vh.State],
             turning_radius: float = TURN_RADIUS, step_size: float = STEP_SIZE,
             cusp_cost: float = 0.0, is_free=None) -> RSPath | None:
    """Doğrudan yol yoksa: başlangıç -> ara poz -> hedef. Ara pozlar içinden toplam maliyeti en küçük olanı seçer."""
    best, best_cost = None, float("inf")
    for w in waypoints:
        a = plan_best(start, [w], turning_radius, step_size, cusp_cost, is_free)
        if a is None:
            continue
        b = plan_best(w, goals, turning_radius, step_size, cusp_cost, is_free)
        if b is None:
            continue
        p = concat(a, b)
        cost = p.L + cusp_cost * p.n_cusps
        if cost < best_cost:
            best, best_cost = p, cost
    return best
