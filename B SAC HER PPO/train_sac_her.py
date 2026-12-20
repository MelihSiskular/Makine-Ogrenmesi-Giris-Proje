"""SAC + HER egitimi (kunye v10, yontem B ana algoritma). Egitim reposunun KOKUNE koy (train.py'nin yanina).
Gereken: env/parking_env.py son surum (goal_env destegi).

Ornek (PowerShell):
  & $py train_sac_her.py --level 0 --timesteps 500000 --run-name sac_her_L0_s0
Cikti: runs/<run-name>/{final.zip, best_model.zip, evaluations.npz, ckpt_*.zip}, sonda 100 bolumluk test ozeti.
"""
import argparse, os, time, json
import numpy as np
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from env.parking_env import ParkingEnv
from her_features import GoalRelExtractor
from env import rewards




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=1)
    ap.add_argument("--run-name", default="sac_her_L0_s0")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--obs-steer", action="store_true")
    ap.add_argument("--jerk", type=float, default=None, help="None -> rewards.W_JERK (ortak)")
    ap.add_argument("--goal-reward", default="sparse", choices=["sparse", "dense"])
    ap.add_argument("--goal-speed", action="store_true", help="hizi hedef vektorune kat (varsayilan: katma)")
    ap.add_argument("--n-sampled-goal", type=int, default=4)
    ap.add_argument("--eval-freq", type=int, default=25_000)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    print(f"odul surumu {rewards.REWARD_VERSION}: R_TIME={rewards.R_TIME} W_JERK={rewards.W_JERK if a.jerk is None else a.jerk} R_SUCCESS={rewards.R_SUCCESS} R_COLLISION={rewards.R_COLLISION}")
    out = os.path.join(a.runs_dir, a.run_name); os.makedirs(out, exist_ok=True)
    kw = dict(obs_steer=a.obs_steer, jerk_penalty=a.jerk, goal_reward=a.goal_reward, goal_speed=a.goal_speed)
    env = make_vec_env(lambda: Monitor(ParkingEnv(level=a.level, goal_env=True, **kw)), n_envs=a.n_envs, seed=a.seed)
    eval_env = make_vec_env(lambda: Monitor(ParkingEnv(level=a.level, goal_env=True, **kw)), n_envs=1, seed=a.seed + 1000)

    model = SAC("MultiInputPolicy", env,
                replay_buffer_class=HerReplayBuffer,
                replay_buffer_kwargs=dict(n_sampled_goal=a.n_sampled_goal, goal_selection_strategy="future"),
                learning_starts=2000, batch_size=256, buffer_size=1_000_000,
                gamma=0.98, tau=0.02, learning_rate=1e-3, train_freq=1, gradient_steps=1,
                policy_kwargs=dict(net_arch=[256, 256], features_extractor_class=GoalRelExtractor),
                verbose=1, seed=a.seed, device=a.device, tensorboard_log=None)
    cbs = [EvalCallback(eval_env, best_model_save_path=out, log_path=out, eval_freq=max(a.eval_freq // a.n_envs, 1),
                        n_eval_episodes=30, deterministic=True),
           CheckpointCallback(save_freq=max(100_000 // a.n_envs, 1), save_path=out, name_prefix="ckpt")]
    t0 = time.time()
    model.learn(a.timesteps, callback=cbs, log_interval=10)
    model.save(os.path.join(out, "final"))
    print(f"egitim suresi: {(time.time() - t0) / 60:.1f} dk")

    # son test: egitimde gorulmeyen seed'ler (100000+), 100 bolum
    res = dict(success=0, collision=0, timeout=0, dist=[], maneuvers=[])
    for fname in ("final", "best_model"):
        path = os.path.join(out, fname + ".zip")
        if not os.path.exists(path):
            continue
        m = SAC.load(path, env=eval_env, device=a.device)
        te = ParkingEnv(level=a.level, goal_env=True, **kw)
        s = c = to = 0; d = []; mn = []
        for i in range(100):
            o, _ = te.reset(seed=100000 + i); done = False
            while not done:
                act, _ = m.predict(o, deterministic=True)
                o, r, term, trunc, inf = te.step(act); done = term or trunc
            s += inf["is_success"]; c += inf["collision"]; to += inf["timeout"]
            d.append(inf["dist_err"]); mn.append(inf["n_maneuvers"])
        print(f"[{fname}] level {a.level}: success_rate {s/100:.2f} collision_rate {c/100:.2f} "
              f"timeout_rate {to/100:.2f} mean_final_dist {np.mean(d):.2f} mean_maneuvers {np.mean(mn):.2f}")
        te.close()


if __name__ == "__main__":
    main()
