# Kinematik Bisiklet Modeli — Uygulama ve Doğrulama Sonucu

Tarih: 12.12.2026
Dosyalar: `sinek_surucu/classic/vehicle.py` (model), `test_vehicle.py` (doğrulama)
İlgili not: `ORTAM_NOTLARI.md`

## 1. Ne yaptık?

highway-env (parking-v0) aracın **merkezini** referans alıyor. Raporumuzda **arka aks** referansı kullanıldığı için:

1. Ortamdan okunan merkez konumunu arka aksa çeviren fonksiyonları yazdık.
2. Arka aks referanslı kinematik bisiklet modelini kodladık.
3. Modeli, aynı aksiyon dizisini hem ortama hem modele vererek gerçek ortamla karşılaştırdık.

## 2. Model

Durum: `State(x, y, yaw, v)`. Burada `x`, `y` arka aksın konumu, `yaw` aracın yön açısı.
`v` alanında **merkez hızı** tutuluyor, çünkü ortam ivmeyi merkez hızına uyguluyor.
Arka aks hızı `v_r = v * cos(beta)` ile hesaplanıyor; `beta = arctan(0.5 * tan(delta))`.

Denklemler (Euler, `dt = 1/15 s`):
```
x_r'  = v_r * cos(yaw)
y_r'  = v_r * sin(yaw)
yaw'  = v_r * tan(delta) / L
v'    = a
```

Dönüşümler (`LR = 2.5 m`):
```
merkez -> arka aks:  x_r = x_c - LR*cos(yaw),  y_r = y_c - LR*sin(yaw)
arka aks -> merkez:  x_c = x_r + LR*cos(yaw),  y_c = y_r + LR*sin(yaw)
```

Sabitler: `L = 5.0 m`, `WIDTH = 2.0 m`, `DELTA_MAX = π/4`, `A_MAX = 5 m/s²`, `V_MAX = 40 m/s`,
`SIM_DT = 1/15 s`, `POLICY_DT = 0.2 s`, `R_MIN = L / tan(DELTA_MAX) = 5.0 m` (arka aks).

## 3. vehicle.py fonksiyonları

| Fonksiyon | Görevi |
|---|---|
| `State.from_env_vehicle(car)` | Ortamdaki aracı arka aks durumuna çevirir |
| `State.goal_from_env(car.goal)` | Hedef park yerini arka aks hedefine çevirir |
| `State.from_center(...)` / `State.center()` | Merkez ile arka aks arasında dönüşüm |
| `State.v_r(delta)` | Arka aks hızı |
| `step(s, accel, delta, dt)` | Modeli bir fizik adımı (1/15 s) ilerletir; sınırları uygular |
| `step_policy(s, accel, delta)` | Bir `env.step()` süresi (0.2 s = 3 fizik adımı) ilerletir |
| `to_action(accel, delta)` | Fiziksel komutu [-1, 1] aralığındaki ortam aksiyonuna çevirir |
| `from_action(action)` | Ortam aksiyonunu (ivme [m/s²], direksiyon [rad]) değerlerine çevirir |
| `wrap_angle(a)` | Açıyı [-π, π) aralığına sarar |
| `slip_angle(delta)` | Merkezdeki kayma açısı `beta` |

## 4. Doğrulama testi

**Kurulum:** `parking-v0`, `seed=0`, test sırasında duvarlar kapalı (`add_walls=False`).
Aynı aksiyon dizisi hem ortama hem modele verildi. Her adımda ortamdaki aracın konumu arka aksa çevrilip modelin tahminiyle karşılaştırıldı.

**Aksiyon dizisi** (toplam 60 adım = 12 s):

| Adımlar | Aksiyon `[ivme, direksiyon]` | Hareket |
|---|---|---|
| 1–15 | `[0.4, 0.8]` | ileri hızlanma, sola dönüş |
| 16–25 | `[0.0, 0.0]` | sabit hızla düz |
| 26–45 | `[-0.6, -1.0]` | yavaşlama, sonra geri vites, tam sağ direksiyon |
| 46–60 | `[0.5, 0.3]` | yeniden ileri, hafif sol |

**Sonuçlar:**

Başlangıç ve hedef (arka aks):
- Başlangıç: x = 1.63, y = 1.90, yaw = 4.002 rad (merkez: (0, 0))
- Hedef: x = 26.00, y = 11.50, yaw = 1.571 rad (park yeri merkezi: (26, 14))
- Arka akstan merkeze geri dönüşüm: (0.000, 0.000) — doğru.

| Adım | Konum hatası [m] | Yön hatası [°] | v_model [m/s] | v_env [m/s] |
|---|---|---|---|---|
| 10 | 0.0156 | 0.000 | 4.000 | 4.000 |
| 20 | 0.0515 | 0.000 | 6.000 | 6.000 |
| 30 | 0.1081 | 0.000 | 3.000 | 3.000 |
| 40 | 0.1222 | 0.000 | -3.000 | -3.000 |
| 50 | 0.1788 | 0.000 | -3.500 | -3.500 |
| 60 | 0.1800 | 0.000 | 1.500 | 1.500 |

**Maksimum konum hatası: 0.18 m (12 s sonunda)**

## 5. Yorum

- **Yön açısı ve hız ortamla birebir aynı.** Bu, arka aks modelinin yön denkleminin
  (`v_r * tan(delta) / L`) ortamın merkez denklemine (`v * sin(beta) / (L/2)`) eşit olduğunu doğruluyor.
- **Konumdaki küçük sapma** sayısal entegrasyondan kaynaklanıyor, modelin kendisinden değil. Ortam Euler adımını merkez üzerinden atıyor, biz arka aks üzerinden atıyoruz; iki yöntem her adımda çok küçük (dt² mertebesinde) farklı sonuç veriyor ve bu fark zamanla birikiyor.
- Testte araç 6 m/s'ye kadar hızlandı. Gerçek park manevraları çok daha yavaş olacağı için sapma daha da küçük kalır.
- Takip kodu (`tracker.py`) her adımda aracın gerçek konumunu ortamdan okuyacağı için bu fark kapalı çevrimde birikmez.
- **Sonuç:** Model, planlama (`rs_planner.py`) ve takip (`tracker.py`) için yeterince doğru.

## 6. Sonraki adım

`rs_planner.py`: Reeds-Shepp planlayıcısı. Girdi olarak `State.from_env_vehicle` ve `State.goal_from_env` ile alınan arka aks başlangıç ve hedefini, dönüş yarıçapı olarak da `R_MIN` (pay bırakarak ör. 5.5 m) kullanacak.
