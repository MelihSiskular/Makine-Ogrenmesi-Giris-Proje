"""Ortamın uzaylarını, araç ölçülerini ve bir bölümün başlangıç/hedefini yazdırır.
3B pencerede görmek için:  python deneme.py gui [seviye]
"""
import sys
import time

from sinek_surucu.classic import vehicle as vh
from Ortak.ortam_v3 import ParkingEnv
from Ortak.ortam_v3.curriculum import LEVELS

gui = len(sys.argv) > 1 and sys.argv[1] == "gui"
level = int(sys.argv[2]) if len(sys.argv) > 2 else 3
env = ParkingEnv(level=level, render_mode="human" if gui else None)
obs, info = env.reset(seed=0)
print("aksiyon:", env.action_space, "-> [direksiyon, gaz]")
print("gözlem:", env.observation_space, "-> 16 ışın, [v, sin, cos], hedef (araç çerçevesinde), açı hatası")
print("seviye:", LEVELS[level])
print("araç (merkez x, y, yön, hız):", vh.State.from_env(env))
print("hedef adayları:", vh.goal_candidates(env), "| info:", info)
print(f"L={vh.L} m, δ_max={vh.DELTA_MAX} rad, R_min={vh.R_MIN:.2f} m, dt={vh.DT} s")

if gui:
    for _ in range(40):
        env.step([0.6, 0.3])
    input("Kapatmak için Enter...")
env.close()
