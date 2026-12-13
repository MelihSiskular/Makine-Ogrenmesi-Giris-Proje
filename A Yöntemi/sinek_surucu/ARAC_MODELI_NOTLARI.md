# Kinematik Bisiklet Modeli: Uygulama ve PyBullet ile Doğrulama

Tarih: 13.12.2026
Dosyalar: `sinek_surucu/classic/vehicle.py` (model), `test_vehicle.py` (doğrulama)
İlgili not: `ORTAM_NOTLARI.md`

## 1. Ne yaptık?

Ortam (`park_ortami`) aracın gövde merkezini veriyor. Planlama ve takip arka aks üzerinden yapılıyor. `vehicle.py`:

1. Gözlemden okunan merkez konumunu arka aksa çeviriyor.
2. Arka aks referanslı kinematik bisiklet modelini içeriyor.
3. Bu model, aynı aksiyon dizisi verilerek PyBullet ortamıyla karşılaştırıldı.

## 2. Model

Durum: `State(x, y, yaw, v)`. `x`, `y` arka aksın konumu, `yaw` yön açısı, `v` işaretli boylamsal hız (ileri +).
Rijit gövdede boylamsal hız her noktada aynı,
bu yüzden gözlemden `v = vx*cos(yaw) + vy*sin(yaw)` ile doğrudan okunuyor.

Denklemler (Euler, `dt = 1/60 s`, bir `env.step()` = 12 model adımı):
```
x'   = v * cos(yaw)
y'   = v * sin(yaw)
yaw' = v * tan(delta) / L
v'   = a
```

Dönüşümler (`LR = 1.5 m`):
```
merkez -> arka aks:  x_r = x_c - LR*cos(yaw),  y_r = y_c - LR*sin(yaw)
arka aks -> merkez:  x_c = x_r + LR*cos(yaw),  y_c = y_r + LR*sin(yaw)
```

Sabitler `park_ortami/config.py`'den geliyor: `L = 3.0 m`, `WIDTH = 2.0 m`, `LENGTH = 5.0 m`, `DELTA_MAX = π/4`,
`A_MAX = 5 m/s²`, `V_MAX = 10 m/s`, `POLICY_DT = 0.2 s`, `R_MIN = 3.0 m`.

## 3. vehicle.py fonksiyonları

| Fonksiyon | Görevi |
|---|---|
| `State.from_obs(obs)` | Gözlemden aracın arka aks durumu (konum, yön, hız) |
| `State.goal_from_obs(obs)` | Gözlemden hedefin arka aks durumu |
| `State.from_center(...)` / `State.center()` | Merkez ile arka aks arasında dönüşüm |
| `step(s, accel, delta, dt)` | Modeli bir adım (1/60 s) ilerletir, sınırları uygular |
| `step_policy(s, accel, delta)` | Bir `env.step()` süresi (0.2 s) ilerletir |
| `to_action(accel, delta)` / `from_action(action)` | Fiziksel komut ile [-1, 1] aksiyon arasında dönüşüm |
| `wrap_angle(a)` | Açıyı [-π, π) aralığına sarar |

## 4. Doğrulama testi

Kurulum: `seed=0`, duvarlar kapalı. Aynı aksiyon dizisi hem ortama hem modele verildi.
Hızlar park hızlarında tutuldu (en fazla 2 m/s).

| Adımlar | Hareket |
|---|---|
| 1–10 | düz hızlanma, 0 → 2 m/s |
| 11–25 | 2 m/s, sola (direksiyon 0.8) |
| 26–30 | durma |
| 31–35 | geri hızlanma, 0 → -1.5 m/s, tam sağ |
| 36–50 | -1.5 m/s, tam sağ |
| 51–55 | durma |
| 56–70 | yeniden ileri, hafif sol |

Sonuçlar:

| Adım | Konum hatası [m] | Yön hatası [°] | v_model | v_env |
|---|---|---|---|---|
| 10 | 0.003 | 0.02 | 2.000 | 1.972 |
| 20 | 0.190 | 3.36 | 2.000 | 1.956 |
| 30 | 0.273 | 1.36 | 0.000 | 0.006 |
| 40 | 0.179 | 2.86 | -1.500 | -1.532 |
| 50 | 0.276 | 3.71 | -1.500 | -1.447 |
| 60 | 0.289 | 1.07 | 1.000 | 1.002 |
| 70 | 0.223 | 1.45 | 2.000 | 2.020 |

- Açık çevrimde (14 s, model hiç düzeltilmeden): en fazla 0.30 m konum, 3.7° yön hatası.
- Tek adım (0.2 s) tahmin hatası: ortalama 0.6 cm, en fazla 3.5 cm.

## 5. Yorum

- Sapmanın sebebi fizik: direksiyon anında dönmüyor, hız komutu birkaç yüzde geride kalıyor, lastik biraz kayıyor.
- Ölçülen yön değişim hızı, ölçülen hız için modelin verdiğiyle aynı. Yani model doğru; sapma hız takibinden geliyor.
- Yüksek hızda (4–5 m/s) tam direksiyonla yanal ivme ~4 m/s²'ye çıkıyor ve lastikler kayıyor.
  Orada model geçerli değil. Takipçi park hızlarında (≤ 2 m/s) çalışmalı.
- Takipçi (`tracker.py`) her adımda gerçek durumu gözlemden okuyacak. Önemli olan tek adımlık hata ve o 1 cm civarında.
- Sonuç: Model, planlama (`rs_planner.py`) ve takip (`tracker.py`) için yeterli.

## 6. Sonraki adım

`tracker.py`: Reeds-Shepp yolunu ileri/geri parçalara bölüp (`split_by_direction`) her parçayı
Pure Pursuit veya Stanley ile takip etmek. Hız profili park hızında kalmalı, vites değişim noktalarında araç durmalı.
