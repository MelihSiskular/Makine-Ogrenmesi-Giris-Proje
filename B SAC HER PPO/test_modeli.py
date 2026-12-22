"""Kaydedilmis bir modeli bolum bazli test eder (kunye: ayni test seed'leri, deterministik). A/C ile ayni sutunlar.
Ornekler (egitim reposunun kokunden):
  python test_modeli.py --algo sac --model runs/k_sac_s0/best_model.zip --out sonuc_k_sac_s0_best.csv
  python test_modeli.py --algo ppo --model runs/k_ppo_s0/best_model.zip --pos-noise 0.25 --obs-noise 0.05 --out sonuc_ppo_gurultu.csv
Cikti CSV sutunlari: model,algo,reward_version,env_version,level,seed,obs_noise,pos_noise,success,collision,timeout,dist_cm,angle_deg,steps,park_time_s,maneuvers
Test seed'leri: first_seed (100000) + 0..episodes-1  -> ortak_ayarlar.yaml test.first_seed. Dogrulama (model secimi) 200000+ ile yapildi, burada KULLANILMAZ."""
import argparse, csv, os, math
import numpy as np
from stable_baselines3 import SAC, PPO, HerReplayBuffer
from stable_baselines3.common.env_util import make_vec_env

from env.parking_env import ParkingEnv
from env import rewards

ENV_VERSION = "v3-kunye10"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["sac", "ppo"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--levels", default="0,1,4")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--first-seed", type=int, default=100000)
    ap.add_argument("--obs-noise", type=float, default=0.0)
    ap.add_argument("--pos-noise", type=float, default=0.0)
    ap.add_argument("--obs-steer", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()
    goal = a.algo == "sac"
    kw = dict(goal_env=goal, obs_steer=a.obs_steer, obs_noise_std=a.obs_noise, pos_noise_std=a.pos_noise)
    mk = lambda lv: ParkingEnv(level=lv, **kw)
    if goal:
        m = SAC.load(a.model, env=make_vec_env(lambda: mk(0), n_envs=1), device="cpu")
    else:
        m = PPO.load(a.model, device="cpu")
    new = not (a.append and os.path.exists(a.out))
    with open(a.out, "a" if a.append else "w", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model", "algo", "reward_version", "env_version", "level", "seed", "obs_noise", "pos_noise", "success",
                        "collision", "timeout", "dist_cm", "angle_deg", "steps", "park_time_s", "maneuvers"])
        for lv in [int(x) for x in a.levels.split(",")]:
            e = mk(lv); s = 0
            for i in range(a.episodes):
                sd = a.first_seed + i
                o, _ = e.reset(seed=sd); done = False
                while not done:
                    act, _ = m.predict(o, deterministic=True)
                    o, r, te, tr, inf = e.step(act); done = te or tr
                s += int(inf["is_success"])
                w.writerow([a.model, a.algo, rewards.REWARD_VERSION, ENV_VERSION, lv, sd, a.obs_noise, a.pos_noise,
                            int(inf["is_success"]), int(inf["collision"]), int(inf["timeout"]), round(100 * inf["dist_err"], 1),
                            round(math.degrees(inf["angle_err"]), 1), inf["steps"], round(inf["steps"] * 0.1, 1), inf["n_maneuvers"]])
            print(f"level {lv} gurultu(obs={a.obs_noise},pos={a.pos_noise}): basari {s / a.episodes:.3f}", flush=True)
            e.close()


if __name__ == "__main__":
    main()
