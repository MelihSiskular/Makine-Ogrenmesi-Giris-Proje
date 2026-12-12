# parking-v0 Ortam Notları (Klasik Yöntem İçin)

Kaynak: `deneme.py` çıktısı (`env.reset(seed=0)`) ve highway-env 1.12.2 kaynak kodu.
Birimler: metre, saniye, radyan.

## 1. Aksiyon (kontrol) — `tracker.py`, `agent.py`

- `env.action_space = Box(-1.0, 1.0, (2,), float32)` → aksiyon `[ivme, direksiyon]`, ikisi de [-1, 1] aralığında.
- Ortam bu değerleri doğrusal olarak gerçek birimlere çeviriyor:
  - `action[0]`: -1..1 → **-5..+5 m/s²** ivme (negatif değer frenler, sonra geri vitese geçer)
  - `action[1]`: -1..1 → **-π/4..+π/4 rad (±45°)** ön teker açısı (`steering_range = 0.785`)
- Dönüşüm formülleri:
  - `action[0] = ivme / 5.0`
  - `action[1] = delta / (pi/4)`
  - Göndermeden önce ikisini de `np.clip(..., -1, 1)` ile sınırla.

## 2. Araç modeli — `vehicle.py`, `rs_planner.py`

- Araç boyutu: uzunluk `LENGTH = 5.0`, genişlik `WIDTH = 2.0`. Hız sınırı ±40 m/s.
### 2.1 Ortamın kullandığı model (merkez referanslı)

highway-env, kinematik bisiklet modelinde aracın **merkezini** referans alıyor:
  - `beta = arctan(0.5 * tan(delta))`
  - `x_c' = v * cos(heading + beta)`
  - `y_c' = v * sin(heading + beta)`
  - `heading' = v * sin(beta) / (LENGTH / 2)`
- `v.position` merkez noktasının konumu, `v.speed` da merkezin hızı.
- Aks açıklığı `L = LENGTH = 5.0 m`. Merkezden arka aksa `lr = 2.5 m`, ön aksa `lf = 2.5 m` (merkez iki aksın tam ortasında).

### 2.2 Bizim kullandığımız model (arka aks referanslı, raporla uyumlu)

Planlama ve takip **arka aks** üzerinden yapılacak. Ortamdan okuduğumuz merkez değerlerini arka aksa çeviriyoruz:

**Merkez → arka aks (ortamdan okurken):**
```
x_r = x_c - lr * cos(heading)
y_r = y_c - lr * sin(heading)
heading_r = heading            # yön açısı aynı kalıyor
v_r = v * cos(beta)            # arka aksın hızı
```

**Arka aks → merkez (ortama geri verirken / başarıyı kontrol ederken):**
```
x_c = x_r + lr * cos(heading)
y_c = y_r + lr * sin(heading)
v   = v_r / cos(beta)
```

**Arka aks kinematiği** (raporumuzdaki standart form):
```
x_r'     = v_r * cos(heading)
y_r'     = v_r * sin(heading)
heading' = v_r * tan(delta) / L
```
Bu iki model aynı hareketi tarif ediyor:
`v_r * tan(delta) / L = v * cos(beta) * 2 * tan(beta) / L = v * sin(beta) / (L/2)`.
Yani arka aks üzerinden yaptığımız hesaplar ortamla birebir tutarlı.

Notlar:
- Arka aksta kayma açısı yok (`beta` yalnızca merkez için var). Bu yüzden arka aks her zaman aracın baktığı yönde ilerliyor. Reeds-Shepp eğrileri ve Pure Pursuit / Stanley gibi takip yöntemleri bu yüzden arka aks üzerinde doğrudan çalışıyor.
- Direksiyon açısı `delta` her iki modelde de aynı. Aksiyona çevirirken değişiklik yok: `action[1] = delta / (pi/4)`.
- İvme komutu ortamda **merkez hızına** uygulanıyor. Hız kontrolünde hedef arka aks hızı `v_r_ref` ise `v_ref = v_r_ref / cos(beta)` ile merkeze çevir. Düşük direksiyon açılarında `cos(beta) ≈ 1` olduğu için fark küçük.

### 2.3 Minimum dönüş yarıçapı (delta_max = 45°)

- **Arka aks için:** `R_min = L / tan(delta_max) = 5.0 / 1 = 5.0 m`
  → Reeds-Shepp planlayıcıda bunu (biraz pay bırakarak, ör. 5.5 m) kullan.
- Merkez için (sadece kontrol amaçlı): `sqrt(R_min² + lr²) = sqrt(25 + 6.25) ≈ 5.59 m`

## 3. Zamanlama — `tracker.py`, `tune.py`

- `simulation_frequency = 15` Hz: fizik adımı 1/15 s.
- `policy_frequency = 5` Hz: her `env.step()` **0.2 s** sürüyor (aksiyon 3 fizik adımı boyunca sabit kalıyor).
- `duration = 100` s: bölüm en fazla **500 adım** sürüyor, sonra `truncated = True` oluyor.

## 4. Başlangıç ve hedef (seed=0 örneği) — `agent.py`

Çıktı: `[0. 0.] 4.002 0.0 [26. 14.] 1.5708`

| Değer | Anlamı |
|---|---|
| `v.position = [0, 0]` | Araç her bölümde (0, 0)'dan başlıyor |
| `v.heading = 4.002` | Yön açısı ≈ 229°. **Her reset'te rastgele** (0–2π) seçiliyor |
| `v.speed = 0.0` | Araç duruyor |
| `v.goal.position = [26, 14]` | Hedef park yerinin merkezi. Rastgele bir boş yer seçiliyor |
| `v.goal.heading = π/2` | Hedef yön: +y yönüne bakmak |

- Değerleri sabit kodlama, her reset'ten sonra `env.unwrapped.vehicle` ve `vehicle.goal` üzerinden oku.
- **Arka aksa çevirme:** Ortamın verdiği konumlar aracın **merkezine** ait.
  - Başlangıç (seed=0): `x_r = 0 - 2.5*cos(4.002) ≈ 1.63`, `y_r = 0 - 2.5*sin(4.002) ≈ 1.90` → arka aks ≈ (1.63, 1.90).
  - Hedef: park yeri merkezi (26, 14), yön π/2 → arka aks hedefi `(26 - 2.5*cos(π/2), 14 - 2.5*sin(π/2)) = (26, 11.5)`.
  - Planlayıcıya başlangıç ve hedefi bu arka aks koordinatlarıyla ver.
- Ortam başarıyı **merkez** konumuna göre ölçüyor. Planlayıcı arka aksı (26, 11.5)'e götürdüğünde merkez kendiliğinden (26, 14)'e gelir.
- Hedef yön π/2 veya -π/2 olabilir (araç yerine iki yönde de park edebilir). Açı farkını her zaman [-π, π] aralığına sar.
- Not: highway-env'de ekranın y ekseni aşağı doğru bakıyor. Hesaplarda sadece sayısal koordinatları kullan.

## 5. Gözlem — `agent.py`

- `KinematicsGoal`, özellikler `['x', 'y', 'vx', 'vy', 'cos_h', 'sin_h']`.
- Gözlem, `observation`, `achieved_goal` ve `desired_goal` anahtarlarından oluşan bir sözlük.
- Değerler `scales = [100, 100, 5, 5, 1, 1]` ile **bölünmüş** durumda (yani x_gerçek = obs_x * 100).
- Klasik yöntemde ölçek hatasından kaçınmak için doğrudan `env.unwrapped.vehicle` kullanmak daha güvenli.

## 6. Başarı / ödül — `tune.py` (değerlendirme)

- Ödül: `-( Σ w_i * |achieved_i - desired_i| )^0.5`; burada fark ölçeklenmiş özellikler üzerinden hesaplanıyor.
  - `reward_weights = [1, 0.3, 0, 0, 0.02, 0.02]` → x hatası en önemli terim, y'nin ağırlığı 0.3. Hız terimleri hesaba katılmıyor, yön terimlerinin ağırlığı küçük.
- **Başarı:** `ödül > -0.12` (`success_goal_reward`). Bu olunca bölüm biter (`terminated`).
  - Örnek: sadece x hatası olsaydı `(|dx|/100)^0.5 < 0.12` → |dx| < 1.44 m. Gerçekte tüm hatalar birlikte bu sınırı paylaşıyor.
- Çarpışma: `collision_reward = -5`, bölüm biter.
- Engeller: `add_walls = True` → 70 × 42 m'lik bir alan, duvarlar x = ±35 ve y = ±21'de.
  `vehicles_count = 0` → park etmiş başka araç yok (sadece duvarlar).

## Bizi doğrudan ilgilendirmeyen ayarlar

`screen_width/height`, `scaling`, `centering_position`, `show_trajectories`, `render_agent`,
`offscreen_rendering`, `real_time_rendering`, `manual_control` → sadece görüntüleme ayarları.
`other_vehicles_type` (IDMVehicle), `neighbour_vehicles_connected_lanes` → `vehicles_count = 0` olduğu için etkisiz.
`controlled_vehicles = 1` → tek araç kontrol ediyoruz.
