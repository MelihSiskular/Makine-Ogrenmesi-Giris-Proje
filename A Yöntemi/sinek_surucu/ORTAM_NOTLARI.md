# Ortak Ortam Notları (A Yöntemi Gözünden)

Ortam: `Ortak/ortam_v3/` (Emircan). Tüm yöntemler bu ortamı kullanıyor. Ortamın kendi açıklaması `Ortak/ortam_v3/README.md` içinde.
Burada A yöntemi için önemli olan değerler var. Birimler: metre, saniye, radyan.

## 0. Kullanım

```python
from sinek_surucu.classic import vehicle as vh   # repo kökünü import yoluna ekliyor
from Ortak.ortam_v3 import ParkingEnv
env = ParkingEnv(level=3)
obs, info = env.reset(seed=100)
```
Betikleri `A Yöntemi` klasörünün içinden çalıştırın. Ortamı görmek için: `python deneme.py gui [seviye]`.

`vehicle.py` ve `rewards.py` Emircan'ın eğitim reposundan (`emircanpalaa/Autonomous-parking-with-reinforcement-learning`, `env/`)
değiştirilmeden `Ortak/ortam_v3/` içine kopyalandı. Ortam bu repoda tek başına çalışsın diye.

## 1. Araç ve aksiyon

- PyBullet sadece sahne, çarpışma kontrolü ve ışın sensörü için. Araç kinematik bisiklet modeliyle hareket ediyor (`Ortak/ortam_v3/vehicle.py`).
- Referans noktası aracın **merkezi**. Bu modelde merkez kaymadan, baktığı yönde ilerliyor.
- Aksiyon `[direksiyon, gaz]`, ikisi de [-1, 1]:
  - direksiyon × 0.6 rad (~34°)
  - ivme = gaz × 4 m/s² − 0.5 × v (sürtünme: gaz bırakılınca araç yavaşlayıp duruyor). Negatif gaz önce fren, sonra geri.
- Hız sınırı: ileri 5 m/s, geri 2 m/s. Bir `env.step()` = 0.1 s.
- Araç 4.0 × 1.8 m, aks açıklığı 2.6 m. En küçük dönüş yarıçapı `2.6 / tan(0.6) ≈ 3.80 m`.

## 2. Otopark

- 30 × 20 m (duvarlar x = ±15, y = ±10). Doğu duvarında 5.2 m genişliğinde giriş kapısı ve dışarıda erişim yolu var.
- 16 park yeri, 2.5 × 5 m: üst sıra y = 7.5 (yön π/2), alt sıra y = −7.5 (yön −π/2), x = −8.75 ... 8.75.
- Koridor (iki sıra arası) 10 m genişliğinde. Planlama yarıçapı 4.37 m olduğu için dar sayılır.

## 3. Seviyeler (`curriculum.py`)

| # | Ad | Park yeri | Başlangıç | Park etmiş araç |
|---|---|---|---|---|
| 0 | L0_empty_near | sabit (3) | park yerine yakın | 0 |
| 1 | L1a_fixed_slot_rand_start | sabit | rastgele | 0 |
| 2 | L1b_rand_slot_near_start | rastgele | yakın | 0 |
| 3 | L1_empty_random | rastgele | rastgele | 0 |
| 4 | L2a_2_cars | rastgele | rastgele | 2 |
| 5 | L2b_4_cars | rastgele | rastgele | 4 |
| 6 | L3_many_cars | rastgele | rastgele | 7 |
| 7 | L4_crowded_10cars | rastgele | rastgele | 10 |
| 8 | L5_arrive_from_outside | rastgele | dışarıdaki yolda | 3 |

Rastgele başlangıç: x ∈ [−12, 12], y ∈ [−3, 3], yön rastgele. Bölüm 300 adım (30 s), seviye 8'de 600 adım.
`reset(options={"slot": k, "start": (x, y, yaw), "n_parked": n})` ile senaryo elle de verilebilir.

Künyedeki S1–S5 eşlemesi `Ortak/ortak_ayarlar.yaml`'da: S1 = 0, S2 = 1, S3 = 4, S5 = S2 ve S3 üzerinde gürültü, S4 (paralel park) yok. Seviye 8 sadece gösterim, karşılaştırmaya girmiyor.

## 4. Gözlem

22 boyutlu vektör, hepsi [−1, 1]: 16 ışın mesafesi (/15 m), hız (/5), sin(yön), cos(yön), hedefin araç çerçevesindeki konumu (/20 m), park yeri eksenine açı hatası (/(π/2)).
A yöntemi pozları doğrudan ortamdan okuyor: `State.measured(env)` (araç; S5'te `pos_noise_std` ile gürültülü), `goal_candidates(env)` (hedef).
Gürültü seçenekleri: `ParkingEnv(obs_noise_std=..., pos_noise_std=...)`. `obs_noise_std` sadece gözlemi bozduğu için A'yı etkilemiyor.

## 5. Başarı, çarpışma, ödül

- Başarı: merkez park yeri merkezine < 0.5 m, açı < 10°, hız < 0.3 m/s ve çarpışma yok. Bölüm biter.
- Açı hatası simetrik: araç park yerine **burun içeride veya burun dışarıda** girebilir, ikisi de başarı. `goal_candidates` bu yüzden iki hedef poz veriyor.
- Çarpışma: araç duvara, erişim yolunun bariyerlerine veya park etmiş araca değerse. Bölüm biter.
- Ödül (`rewards.py`, varsayılan `shaped`): hedefe ilerleme (potansiyel tabanlı) − 0.02/adım, başarıda +30, çarpışmada −20.
- `info`: `is_success`, `collision`, `timeout`, `dist_err`, `angle_err`, `speed`, `steps`.
- Aynı seed ve aynı aksiyonlar birebir aynı sonucu veriyor (test edildi). Bir adım ~0.07 ms.
