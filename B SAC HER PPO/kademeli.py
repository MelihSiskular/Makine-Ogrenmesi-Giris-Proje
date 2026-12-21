"""Kademeli (kunye 6.1: S1 -> S2 -> S3) egitim yardimcilari: SAC+HER ve PPO ayni kodu kullanir.
- StageCallback: adim cizelgesine gore seviye ilerletir (set_level_mix: guncel seviye %60, gerisi onceki seviyelerden).
- EvalLogCallback: her N adimda S1/S2/S3'te dogrulama (seed 200000+, test seed'lerinden bagimsiz), curve.csv yazar, en iyi modeli saklar.
- final_test: egitimde gorulmeyen seed'ler (100000+), 200 bolum, S1/S2/S3; cm hata, manevra; JSON yazar."""
import csv, json, os
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

LEVELS_EVAL = (0, 1, 4)          # S1, S2, S3 (ortak_ayarlar.yaml)


class StageCallback(BaseCallback):
    def __init__(self, stages):
        """stages: [(baslangic_adimi, seviye), ...] artan sirada."""
        super().__init__()
        self.stages, self.cur = stages, -1

    def _on_step(self):
        k = max(i for i, (t, _) in enumerate(self.stages) if self.num_timesteps >= t)
        if k != self.cur:
            self.cur = k
            self.training_env.env_method("set_level_mix", self.stages[k][1])
            print(f"[asama] adim {self.num_timesteps}: seviye {self.stages[k][1]} (karisik)", flush=True)
        return True

    def _on_training_start(self):
        self._on_step()


def run_episodes(predict, make_env, level, seeds):
    res = dict(success=0, collision=0, timeout=0, dist=[], maneuvers=[], steps=[])
    e = make_env(level)
    for sd in seeds:
        o, _ = e.reset(seed=sd); done = False
        while not done:
            o, r, te, tr, inf = e.step(predict(o)); done = te or tr
        res["success"] += int(inf["is_success"]); res["collision"] += int(inf["collision"]); res["timeout"] += int(inf["timeout"])
        res["dist"].append(inf["dist_err"]); res["maneuvers"].append(inf["n_maneuvers"]); res["steps"].append(inf["steps"])
    e.close(); n = len(seeds)
    return dict(success_rate=res["success"] / n, collision_rate=res["collision"] / n, timeout_rate=res["timeout"] / n,
                mean_final_dist_cm=100 * float(np.mean(res["dist"])), mean_maneuvers=float(np.mean(res["maneuvers"])),
                mean_steps=float(np.mean(res["steps"])), episodes=n)


class EvalLogCallback(BaseCallback):
    def __init__(self, make_env, out_dir, eval_freq=100_000, n_eval=30, min_best_step=0, save_best_from_level_index=0):
        super().__init__()
        self.make_env, self.out, self.freq, self.n = make_env, out_dir, eval_freq, n_eval
        self.best, self.next_eval = -1.0, eval_freq
        self.csv = os.path.join(out_dir, "curve.csv")
        with open(self.csv, "w", newline="") as f:
            csv.writer(f).writerow(["steps", "level", "success", "collision", "timeout", "dist_cm", "maneuvers"])

    def _on_step(self):
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.freq
        pred = lambda o: self.model.predict(o, deterministic=True)[0]
        scores = []
        with open(self.csv, "a", newline="") as f:
            w = csv.writer(f)
            for lv in LEVELS_EVAL:
                r = run_episodes(pred, self.make_env, lv, [200000 + i for i in range(self.n)])
                scores.append(r["success_rate"])
                w.writerow([self.num_timesteps, lv, r["success_rate"], r["collision_rate"], r["timeout_rate"],
                            round(r["mean_final_dist_cm"], 1), round(r["mean_maneuvers"], 2)])
        s = float(np.mean(scores))
        print(f"[dogrulama] adim {self.num_timesteps}: S1/S2/S3 basari {scores} ort {s:.2f}", flush=True)
        if s >= self.best:       # en iyi: S1-S3 ortalamasi (esitlikte sonraki, yani daha cok egitilmis)
            self.best = s
            self.model.save(os.path.join(self.out, "best_model"))
        return True


def final_test(model_path, load_fn, make_env, out_dir, tag, n=200):
    """load_fn(path) -> predict(o). Seed'ler 100000+ (egitimde kullanilmaz)."""
    pred = load_fn(model_path)
    out = {lv: run_episodes(pred, make_env, lv, [100000 + i for i in range(n)]) for lv in LEVELS_EVAL}
    for lv, r in out.items():
        print(f"[{tag}] level {lv}: success_rate {r['success_rate']:.3f} collision_rate {r['collision_rate']:.3f} "
              f"timeout_rate {r['timeout_rate']:.3f} dist_cm {r['mean_final_dist_cm']:.1f} maneuvers {r['mean_maneuvers']:.2f}", flush=True)
    with open(os.path.join(out_dir, f"test_{tag}.json"), "w") as f:
        json.dump({str(k): v for k, v in out.items()}, f, indent=1)
    return out
