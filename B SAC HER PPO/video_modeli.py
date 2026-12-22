"""Kaydedilmis bir modelin park etme videosunu (mp4) uretir. Egitim reposunun kokunden calistirin.
Ornek:
  python video_modeli.py --algo sac --model runs/k_sac_s0/best_model.zip --levels 0,1,4 --episodes 3 --out video_sac_s0.mp4
Her seviye icin ilk --episodes bolum (test seed'leri 100000+) arka arkaya tek videoya yazilir; ust bantta seviye/seed/mesafe gorunur."""
import argparse
import imageio
import numpy as np
from PIL import Image, ImageDraw
from stable_baselines3 import SAC, PPO
from stable_baselines3.common.env_util import make_vec_env

from env.parking_env import ParkingEnv


def band(frame, text):
    im = Image.fromarray(frame); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 18], fill=(0, 0, 0)); d.text((6, 3), text, fill=(255, 255, 255))
    return np.array(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["sac", "ppo"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--levels", default="0,1,4")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--first-seed", type=int, default=100000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    goal = a.algo == "sac"
    mk = lambda lv: ParkingEnv(level=lv, goal_env=goal, render_mode="rgb_array")
    if goal:
        m = SAC.load(a.model, env=make_vec_env(lambda: ParkingEnv(level=0, goal_env=True), n_envs=1), device="cpu")
    else:
        m = PPO.load(a.model, device="cpu")
    frames = []
    for lv in [int(x) for x in a.levels.split(",")]:
        e = mk(lv)
        for i in range(a.episodes):
            sd = a.first_seed + i
            o, _ = e.reset(seed=sd); done = False
            while not done:
                act, _ = m.predict(o, deterministic=True)
                o, r, te, tr, inf = e.step(act); done = te or tr
                frames.append(band(e.render(), f"{a.algo.upper()}  seviye {lv}  seed {sd}  t={inf['steps']}  dist={inf['dist_err']:.2f} m"))
            sonuc = "BASARI" if inf["is_success"] else ("CARPISMA" if inf["collision"] else "ZAMAN ASIMI")
            frames += [band(frames[-1], f"{a.algo.upper()}  seviye {lv}  seed {sd}  {sonuc}")] * 10
            print(f"level {lv} seed {sd}: {sonuc}", flush=True)
        e.close()
    imageio.mimsave(a.out, frames, fps=10, macro_block_size=1)
    print("video ->", a.out)


if __name__ == "__main__":
    main()
