# Ortak: Ortam v3 (giriş kapısı, ağaçlar, 9 seviye)

Tüm yöntemler (A, B, ...) için ortak klasör. Sunum görselleri: `../gorseller/`.

- `scene.py`: kapalı otopark yerine doğu duvarında **giriş kapısı** + dışarıda erişim yolu (beton bariyerli, sonu çalı duvarı), P tabelası, bariyer, kulübe, çevrede ağaçlar. Ağaçlar/kulübe/tabela yalnızca görsel; yolun bariyerleri ve çalı duvarı çarpışmalıdır. Kapıdan görünen alan sensörlere de yansır (kapı hizasında ışınlar artık ~26 m'ye kadar gidebilir).
- `curriculum.py`: 9 seviye. Yeni son seviye **L5_arrive_from_outside (indeks 8)**: araç dışarıdaki yolda doğar, kapıdan girer, 3 park araçlı neredeyse boş otoparkta rastgele slota park eder (`max_steps=600`).
- Duvarsız görünüm: `ParkingScene(visible_walls=False)` veya ortam değişkeni `PARK_HIDE_WALLS=1` (PowerShell: `$env:PARK_HIDE_WALLS="1"`). Yalnızca çizimi kaldırır; çarpışma ve ışın sensörü aynı kalır (300 rastgele konumda doğrulandı: ışın farkı 0, çarpışma farkı 0). Varsayılan: duvarlar görünür.
- `parking_env.py`: `set_level_mix(level, p_current=0.6)` ile karışık seviye örnekleme (unutmayı önler); `set_level()` bunu kapatır. Ayrıca 3 değişiklik (`ENTRY_START_X` import, `start_outside` doğuş dalı, seviye başına `max_steps`). `env/` altına kopyala.
- **Kunye uyumu (`jerk_penalty` ortak odulle ACIK=0.01; direksiyon gozlemi, gurultu, HER gozlemi KAPALI)** - `ParkingEnv(...)` argumanlari:
  - `obs_steer=True`: gozleme son direksiyon komutu eklenir (kunye 4.1); obs 22 -> 23 (eski modeller yuklenmez).
  - `jerk_penalty=w`: her adim `-w*(|d_direksiyon|+|d_gaz|)` (kunye 4.3). Agirlik grupta belirlenip tum yontemlerde ayni olmali.
  - `obs_noise_std=s` (S5 sensor gurultusu, normalize gozlem birimi) ve `pos_noise_std=m` (S5 konum belirsizligi, metre; algilanan hedef konumu/yonelimi). **Acik arayuz:** `env.est_pose()` ve `info["est_pose"]` (reset() ve her step() bilgisinde) gurultulu (x, y, yaw) verir; gozlem de ayni tahminden uretilir. Gozlem kullanmayan klasik yontem (A) bunu okur (adi sabit).
  - Gurultu ayri rastgele uretec kullanir: ayni seed ayni senaryoyu verir, gurultulu/gurultusuz kiyaslanabilir. Test: varsayilanlar eski ortamla birebir ayni (3 seviyede dogrulandi), `check_env` gecer.
  - `goal_env=True` (kunye v10, 4.1 + SAC+HER): Dict gozlem `{observation, achieved_goal, desired_goal}`; hedef = [x, y, cos2yaw, sin2yaw, hiz] (park ekseni simetrik, hedef hiz 0). `compute_reward` seyrek (R_TIME + basari + carpisma - jerk) ve HER yeniden etiketlemesine uygun. Kullanim: `SAC("MultiInputPolicy", env, replay_buffer_class=HerReplayBuffer, replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"))` (SB3 2.9.2'de 3000 adim calisti, `check_env` gecer). Hedefe-goreli bilesenler `observation`da YOK (yeniden etiketle tutarsiz olmasin).
  - `info["n_maneuvers"]` = ileri-geri vites gecis sayisi (kunye metrigi); `info["dist_err"]` metre (cm = x100).
  - Kunye v10 senaryo eslemesi (seviye sayisi/indeksi degismedi): S1 = 0, S2 = 1, S3 = 4 (iki yan arac) veya 5, S5 = S2 ve S3 uzerinde `obs_noise_std`/`pos_noise_std`; S4 (paralel, opsiyonel, yalniz A-B) yok.
  - Kurulum: yalnizca `parking_env.py` -> `env/` (rewards.py DEGISMEDI; egitim reposundaki `R_TIME=-0.06` ezilmez).
- `sunum_render.py` + `carmesh.py`: sunum görselleri (eğitimi etkilemez).

Kurulum (eğitim reposu kökünde): `scene.py`, `curriculum.py`, `parking_env.py` -> `env/`; `sunum_render.py`, `carmesh.py` -> kök.

UYARI: Geometri değiştiği için eski sonuçlar kapalı otoparka (v1/v2) aittir; v3 ile yeniden eğitim/değerlendirme gerekir.
Seviye indeksleri v2 ile aynı (0-7), yeni seviye 8.


## Ortak odul ve ayarlar (odul surumu v1)
`rewards.py` odulun TEK kaynagi: R_SUCCESS=30, R_COLLISION=-20, R_TIME=-0.06, W_JERK=0.01 (`jerk_penalty=None` -> W_JERK). Tum ortak kararlar `../ortak_ayarlar.yaml`'da (senaryo eslemesi, test seed/bolum sayisi, gurultu seviyeleri). Degisiklik yalnizca bu klasorde yapilir, `REWARD_VERSION` artar; rapor tablolarinda 'odul surumu v1' yazilir. Kurulum: `rewards.py` + `parking_env.py` -> `env/`.
