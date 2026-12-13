"""Ortamı tanımak için: uzayları, ayarları ve seed=0 başlangıç/hedefini yazdırır.
3B pencerede görmek için:  python deneme.py gui
"""
import sys
import time

from park_ortami import make_env, config

gui = len(sys.argv) > 1 and sys.argv[1] == "gui"
env = make_env(render_mode="human" if gui else None)
obs, info = env.reset(seed=0)
print(env.action_space)
print(env.observation_space)
print(env.config)
print("araç (merkez x, y, yön):", env.car_pose(), "hız:", env.car_speed())
print("hedef (merkez x, y, yön):", env.goal)
print("adım başına fizik adımı:", config.SUBSTEPS, "| R_MIN:", round(config.R_MIN, 3))

if gui:
    for _ in range(25):            # 5 s yavaşça ileri, sola dönerek
        env.step([0.1, 0.6])
        time.sleep(config.POLICY_DT)
    input("Kapatmak için Enter...")
env.close()
