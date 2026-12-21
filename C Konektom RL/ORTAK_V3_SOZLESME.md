# Gerçek repo incelemesi: Ortak/ortam_v3 arayüzü (20.12.2026)

Kaynak: github.com/emircanpalaa/Makine-Ogrenmesi-Giris-Proje (main)

## Environment
- `Ortak/ortam_v3/parking_env.py`: `ParkingEnv(level=0, reward_variant="shaped", n_rays=16, render_mode=None, max_steps=300)`
- Observation: `spaces.Box(-1,1, shape=(n_rays + 6,), dtype=float32)`, varsayılan 22 özellik.
- Özellik sırası: 16 ray mesafesi; `v / v_max`; `sin(yaw)`; `cos(yaw)`; hedefin araç koordinatında iki bağıl pozisyon bileşeni; hedefe açı hatası.
- Action: `spaces.Box(-1,1, shape=(2,), dtype=float32)`. `action[0]=steer`, `action[1]=throttle` (eksi: frenleme / geri ivmelenme).
- `reset(seed,options)` => `(obs, info)`; `step(action)` => `(obs, reward, terminated, truncated, info)`.
- `info` içindeki `is_success`, `collision`, `timeout`, `dist_err`, `angle_err`, `speed`, `steps` alanları.
- 9 curriculum seviyesi: 0..8. İlk deneme L0 (0); L1a (1), L1b (2), L1 (3) ve engelli seviyelere geçiş.
- `Ortak/ortam_v3/rewards.py`: shaped / dist_only / sparse / no_time_penalty / positive_only; R_SUCCESS=30, R_COLLISION=-20, R_TIME=-0.02.
- `vehicle.py`: saf kinematik bisiklet modeli; PyBullet park sahnesi, çarpışma algısı, sensör ve render amaçlı, entegrasyon adımında aynı fizik olarak kullanılmalı.

## B durum uyarısı
- Mevcut repo `B SAC HER PPO/` içinde eğitim **kodunu değil** notları barındırıyor.
- `YAPILANLAR.md`: PPO 20M eğitimi (eski v1/v2 ortam), seviyeye göre 100 bölümlük sonuçlar; L0 100%, L1 76%, L2 56%, L3 53%, L4 35%.
- `Ortak/ortam_v3/README.md`: geometri değiştiğinden **v3 üzerinde tekrar eğitim ve değerlendirme gerekli**.
- B notlarının referans gösterdiği ayrı eğitim reposu, bağlantılı GitHub erişimiyle bulunamadı (404).

## C entegrasyonu: uygulanacaklar
1. Asıl FlyWire veri ve hücre türlerini doğrula, C grafı üret.
2. Her testte `observation_dim=22` kullan; ilk tanı testi `demo/check_shared_shape.py`.
3. İlk deney: PPO ve standart `Box` observation ile aynı `ParkingEnv` v3 ortamında C ve B'yi eğitmek (C actor'a özel graf encoder).
4. SAC (HER olmadan) `Box` ile denenebilir; **HER için** env'de `Dict(observation, achieved_goal, desired_goal)` ve `compute_reward` gerekli. Ortak arayüz kararı olmadan env'i değiştirme.
5. SAC actor Gaussian `mu`/`log_std` üretmeli; mevcut `FlyGraphPolicy` yalnızca `tanh` aksiyon üretir; doğrudan SB3 SAC aktörü değildir. GraphEncoder'a dönüştürüp sadece actor'u değiştirmek, critic'i aynı bırakmak gerekir.
6. Eğitim ve test seed'leri ortak, v3 sürüm aynı, eğitim bütçesi eşit; rastgele derece-koruyan graf en az üçüncü model.

**Kapsam:** Buradaki küçük test gerçek FlyWire veya öğrenilmiş park sonucu DEĞİLDİR.
