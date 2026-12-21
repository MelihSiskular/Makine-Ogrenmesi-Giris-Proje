"""PPO (karsilastirma yontemi) - SAC+HER ile AYNI kademeli asama cizelgesi, AYNI ortak odul (v1), AYNI test.
Ornek:  python train_ppo_stages.py --stages 0:0,500000:1,1500000:4 --timesteps 5000000 --seed 0 --run-name ppo_s0
Gozlem: standart 22 boyut (hedefe-goreli bilesenler dahil). PPO hiperparametreleri SB3 varsayilani (n_envs=4)."""
import argparse, os, time
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from env.parking_env import ParkingEnv
from env import rewards
from kademeli import StageCallback, EvalLogCallback, final_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="0:0,500000:1,1500000:4")
    ap.add_argument("--timesteps", type=int, default=5_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--run-name", default="ppo_s0")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--jerk", type=float, default=None)
    ap.add_argument("--obs-steer", action="store_true")
    ap.add_argument("--eval-freq", type=int, default=250_000)
    ap.add_argument("--test-episodes", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    stages = [tuple(int(v) for v in s.split(":")) for s in a.stages.split(",")]
    print(f"odul surumu {rewards.REWARD_VERSION}: R_TIME={rewards.R_TIME} W_JERK={rewards.W_JERK if a.jerk is None else a.jerk} asamalar={stages}", flush=True)
    out = os.path.join(a.runs_dir, a.run_name); os.makedirs(out, exist_ok=True)
    kw = dict(obs_steer=a.obs_steer, jerk_penalty=a.jerk)
    mk = lambda lv: ParkingEnv(level=lv, **kw)
    env = make_vec_env(lambda: Monitor(mk(stages[0][1])), n_envs=a.n_envs, seed=a.seed)
    model = PPO("MlpPolicy", env, verbose=0, seed=a.seed, device=a.device)
    t0 = time.time()
    model.learn(a.timesteps, callback=[StageCallback(stages), EvalLogCallback(mk, out, a.eval_freq)])
    model.save(os.path.join(out, "final"))
    print(f"egitim suresi: {(time.time() - t0) / 60:.1f} dk", flush=True)
    for tag in ("final", "best_model"):
        p = os.path.join(out, tag + ".zip")
        if os.path.exists(p):
            def load(path):
                m = PPO.load(path, device=a.device)
                return lambda o: m.predict(o, deterministic=True)[0]
            final_test(p, load, mk, out, tag.replace("_model", ""), a.test_episodes)


if __name__ == "__main__":
    main()
