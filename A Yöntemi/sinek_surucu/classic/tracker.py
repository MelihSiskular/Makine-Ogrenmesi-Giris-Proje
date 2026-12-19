"""Yol takipçisi: Stanley (direksiyon) + PID (hız) + segment durum makinesi.

Geri vites: ortamın modelinde geri gitmek, yönü θ+π olan ve direksiyonu ters çevrilmiş ileri
gidişle aynı denklemleri veriyor. Bu yüzden Stanley iki yönde de aynı hesaplanıyor: referans nokta
hareket yönünde merkezin L önü, geri giderken δ'nın işareti çevriliyor.
"""
from dataclasses import dataclass
import math

import numpy as np

from . import vehicle as vh


@dataclass
class TrackerParams:
    k: float = 1.0            # Stanley kazancı
    k_s: float = 0.5          # düşük hızda paydayı korur
    v_cruise: float = 1.5     # seyir hızı [m/s]
    v_min: float = 0.3        # segment sonuna yaklaşırken en düşük hız
    ramp: float = 2.5         # segment sonundan bu kadar önce yavaşlamaya başla [m]
    kp: float = 1.5           # hız PID
    ki: float = 0.0
    kd: float = 0.0
    stop_eps: float = 0.05    # bu hızın altında durmuş sayılır [m/s]
    end_tol: float = 0.15     # segment sonuna bu mesafede segment biter [m]
    search: int = 40          # en yakın nokta arama penceresi (nokta sayısı)


class Segment:
    """Tek yönlü yol parçası ve Stanley'in takip ettiği referans yol."""

    def __init__(self, x, y, yaw, direction):
        self.d = int(direction)
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        mot = np.asarray(yaw, float) + (0.0 if self.d > 0 else math.pi)   # hareket yönü
        # referans yol: merkez yolunun hareket yönünde L ilerisi
        self.rx = self.x + vh.L * np.cos(mot)
        self.ry = self.y + vh.L * np.sin(mot)
        self.ryaw = np.arctan2(np.gradient(self.ry), np.gradient(self.rx))
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(self.x), np.diff(self.y)))])
        self.length = float(self.s[-1])
        self.end_dir = math.atan2(self.y[-1] - self.y[-2], self.x[-1] - self.x[-2])


class SegmentTracker:
    TRACK, STOP, DONE = "TAKİP", "DUR", "BİTTİ"

    def __init__(self, path, params: TrackerParams | None = None):
        self.p = params or TrackerParams()
        self.segments = [Segment(q.x, q.y, q.yaw, q.directions[0])
                         for q in path.split_by_direction() if q.L > 0.05 and len(q.x) > 2]
        self.i_seg = 0
        self.idx = 0
        self.state = self.TRACK if self.segments else self.DONE
        self.n_gear_changes = 0
        self.last_e = 0.0
        self._integ = 0.0
        self._prev_err = 0.0

    def done(self) -> bool:
        return self.state == self.DONE

    def _speed_cmd(self, v_ref: float, v: float) -> float:
        err = v_ref - v
        self._integ += err * vh.DT
        deriv = (err - self._prev_err) / vh.DT
        self._prev_err = err
        return self.p.kp * err + self.p.ki * self._integ + self.p.kd * deriv

    def _next_segment(self):
        prev = self.segments[self.i_seg]
        self.i_seg += 1
        if self.i_seg >= len(self.segments):
            self.state = self.DONE
            return
        if self.segments[self.i_seg].d != prev.d:
            self.n_gear_changes += 1
        self.idx = 0
        self._integ = self._prev_err = 0.0   # vites değişiminde integrali sıfırla
        self.state = self.TRACK

    def step(self, s: vh.State) -> tuple[float, float]:
        """Aracın durumundan (direksiyon açısı [rad], istenen ivme [m/s²])."""
        if self.state == self.STOP and abs(s.v) < self.p.stop_eps:
            self._next_segment()
        if self.state != self.TRACK:
            return 0.0, self._speed_cmd(0.0, s.v)

        seg, d = self.segments[self.i_seg], self.segments[self.i_seg].d
        phi = s.yaw if d > 0 else s.yaw + math.pi
        px, py = s.x + vh.L * math.cos(phi), s.y + vh.L * math.sin(phi)

        # en yakın nokta: sadece aktif segmentte, son indeksten ileri
        hi = min(self.idx + self.p.search, len(seg.x))
        self.idx += int(np.argmin(np.hypot(seg.x[self.idx:hi] - s.x, seg.y[self.idx:hi] - s.y)))
        lo, hi = max(self.idx - 5, 0), min(self.idx + self.p.search, len(seg.rx))
        j = lo + int(np.argmin(np.hypot(seg.rx[lo:hi] - px, seg.ry[lo:hi] - py)))

        # Stanley
        psi_e = vh.wrap_angle(seg.ryaw[j] - phi)
        e = (px - seg.rx[j]) * math.sin(seg.ryaw[j]) - (py - seg.ry[j]) * math.cos(seg.ryaw[j])  # +: yol solda
        self.last_e = e
        delta = psi_e + math.atan2(self.p.k * e, self.p.k_s + abs(s.v))
        delta = float(np.clip(d * delta, -vh.DELTA_MAX, vh.DELTA_MAX))

        # segment sonu: indeks sona yakın ve (son noktaya yakın veya son noktayı geçmiş)
        dist_end = math.hypot(seg.x[-1] - s.x, seg.y[-1] - s.y)
        along_end = (seg.x[-1] - s.x) * math.cos(seg.end_dir) + (seg.y[-1] - s.y) * math.sin(seg.end_dir)
        if self.idx >= len(seg.x) - 3 and (dist_end < self.p.end_tol or along_end < 0):
            self.state = self.STOP
            return delta, self._speed_cmd(0.0, s.v)

        # hız profili: son `ramp` metrede kalan mesafeyle orantılı yavaşla
        rem = max(seg.length - seg.s[self.idx], along_end)
        v_mag = min(self.p.v_cruise, max(self.p.v_min, self.p.v_cruise * rem / self.p.ramp))
        if d < 0:
            v_mag = min(v_mag, vh.V_REV_MAX)
        return delta, self._speed_cmd(d * v_mag, s.v)
