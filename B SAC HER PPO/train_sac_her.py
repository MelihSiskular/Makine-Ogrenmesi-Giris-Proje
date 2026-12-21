"""SAC + HER egitimi (kunye v10, yontem B). Egitim reposunun KOKUNE koy. Gereken: env/ (ortam_v3), her_features.py, kademeli.py.
Ornek:  python train_sac_her.py --stages 0:0,150000:1,500000:4 --timesteps 1500000 --seed 0 --run-name sac_her_s0
--stages: 'baslangic_adimi:seviye,...' (S1=0, S2=1, S3=4). Tek seviye icin: --stages 0:0
Cikti: runs/<run>/{final.zip, best_model.zip, curve.csv, test_final.json, test_best.json}"""
import argparse, os, time
import numpy as np
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from env.parking_env import ParkingEnv
from env import rewards
from her_features import GoalRelExtractor
from kademeli import StageCallback, EvalLogCallback, final_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="0:0,150000:1,500000:4")
    ap.add_argument("--timesteps", type=int, default=1_500_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--run-name", default="sac_her_s0")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--jerk", type=float, default=None, help="None -> rewards.W_JERK (ortak)")
    ap.add_argument("--obs-steer", action="store_true")
    ap.add_argument("--goal-reward", default="sparse", choices=["sparse", "dense"])
    ap.add_argument("--n-sampled-goal", type=int, default=4)
    ap.add_argument("--eval-freq", type=int, default=100_000)
    ap.add_argument("--test-episodes", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    stages = [tuple(int(v) for v in s.split(":")) for s in a.stages.split(",")]
    print(f"odul surumu {rewards.REWARD_VERSION}: R_TIME={rewards.R_TIME} W_JERK={rewards.W_JERK if a.jerk is None else a.jerk} "
          f"R_SUCCESS={rewards.R_SUCCESS} R_COLLISION={rewards.R_COLLISION} lr={a.lr} asamalar={stages}", flush=True)
    out = os.path.join(a.runs_dir, a.run_name); os.makedirs(out, exist_ok=True)
    kw = dict(obs_steer=a.obs_steer, jerk_penalty=a.jerk, goal_reward=a.goal_reward)
    mk = lambda lv: ParkingEnv(level=lv, goal_env=True, **kw)
    env = make_vec_env(lambda: Monitor(mk(stages[0][1])), n_envs=1, seed=a.seed)
    model = SAC("MultiInputPolicy", env, replay_buffer_class=HerReplayBuffer,
                replay_buffer_kwargs=dict(n_sampled_goal=a.n_sampled_goal, goal_selection_strategy="future"),
                learning_starts=2000, batch_size=256, buffer_size=1_000_000, gamma=0.98, tau=0.02, learning_rate=a.lr,
                train_freq=1, gradient_steps=1,
                policy_kwargs=dict(net_arch=[256, 256], features_extractor_class=GoalRelExtractor),
                verbose=0, seed=a.seed, device=a.device)
    t0 = time.time()
    model.learn(a.timesteps, callback=[StageCallback(stages), EvalLogCallback(mk, out, a.eval_freq)])
    model.save(os.path.join(out, "final"))
    print(f"egitim suresi: {(time.time() - t0) / 60:.1f} dk", flush=True)
    for tag in ("final", "best_model"):
        p = os.path.join(out, tag + ".zip")
        if os.path.exists(p):
            def load(path):
                m = SAC.load(path, env=make_vec_env(lambda: mk(0), n_envs=1), device=a.device)
                return lambda o: m.predict(o, deterministic=True)[0]
            final_test(p, load, mk, out, tag.replace("_model", ""), a.test_episodes)


if __name__ == "__main__":
    main()
