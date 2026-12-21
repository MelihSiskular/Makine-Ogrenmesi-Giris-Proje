"""ClassicAgent: Reeds-Shepp planlama + Stanley/PID takip.

SB3 modelleriyle aynı arayüz: action, _ = agent.predict(obs, deterministic=True).
B yönteminin değerlendirme döngüsüne (env.reset -> predict -> env.step) doğrudan konabilir.
Aracın pozunu (S5'te gürültülü, State.measured), hedefi ve engelleri ortamdan okuyor (bkz. KARSILASTIRMA_NOTLARI.md §4),
bu yüzden ortamı kurarken alıyor. Yeni bölüm ortamın adım sayacı 0'a dönünce anlaşılıp yeniden planlanıyor.
"""
import time

import numpy as np

from . import rs_planner as rs
from . import tracker as tr
from . import vehicle as vh


class ClassicAgent:
    def __init__(self, env, params: tr.TrackerParams | None = None,
                 margins=(0.15, 0.0), cusp_cost: float = 0.0):
        self.env = env
        self.params = params or tr.TrackerParams()
        self.margins = margins          # çarpışma kontrolü payları, sırayla denenir
        self.cusp_cost = cusp_cost      # vites değişimi başına ek maliyet [m]
        self.via_cusp_cost = 5.0        # ara pozlu yollarda ara pozdaki gereksiz manevrayı önler
        self.path = None
        self.tracker = None
        self.plan_time_ms = 0.0
        self._last_steps = -1

    def reset(self) -> bool:
        """Bölüm başında: pozları oku, RS planla, takipçiyi kur. Yol bulunamazsa False."""
        t0 = time.perf_counter()
        start, goals = vh.State.measured(self.env), vh.goal_candidates(self.env)
        self.path = None
        for m in self.margins:
            is_free = vh.collision_checker(self.env, margin=m)
            self.path = rs.plan_best(start, goals, cusp_cost=self.cusp_cost, is_free=is_free)
            if self.path is None:   # tek RS eğrisi yetmiyorsa (ör. dışarıdan geliş) koridorda bir ara pozdan geç
                self.path = rs.plan_via(start, vh.aisle_waypoints(), goals,
                                        cusp_cost=max(self.cusp_cost, self.via_cusp_cost), is_free=is_free)
            if self.path is not None:
                break
        self.tracker = tr.SegmentTracker(self.path, self.params) if self.path is not None else None
        self.plan_time_ms = (time.perf_counter() - t0) * 1000
        return self.path is not None

    @property
    def n_gear_changes(self) -> int:
        return self.tracker.n_gear_changes if self.tracker else 0

    def predict(self, obs=None, state=None, episode_start=None, deterministic=True):
        steps = self.env.unwrapped.steps
        if steps == 0 and self._last_steps != 0:
            self.reset()
        self._last_steps = steps
        s = vh.State.measured(self.env)
        if self.tracker is None:            # yol yok: dur
            return vh.to_action(0.0, -self.params.kp * s.v, s.v), state
        delta, accel = self.tracker.step(s)
        return vh.to_action(delta, accel, s.v), state
