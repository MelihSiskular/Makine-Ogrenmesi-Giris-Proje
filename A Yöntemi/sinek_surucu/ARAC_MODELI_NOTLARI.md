# Araç Modeli ve Reeds-Shepp Planlayıcı: Ortak Ortama Uyarlama

Tarih: 19.12.2026
Dosyalar: `sinek_surucu/classic/vehicle.py`, `sinek_surucu/classic/rs_planner.py`, `test_vehicle.py`, `test_rs_planner.py`
İlgili not: `ORTAM_NOTLARI.md`

## 1. Araç modeli (`vehicle.py`)

Ortak ortam aracı kinematik bisiklet modeliyle sürüyor, referans noktası merkez. A yöntemi aynı modeli kullanıyor:
`vehicle.step` ortamın kendi `BicycleModel` sınıfını çağırıyor. Bu yüzden ayrı bir "modelimiz ortama uyuyor mu" sorusu kalmadı.

```
δ    = direksiyon × 0.6
a    = gaz × 4 − 0.5 × v          (v: ileri 5, geri 2 m/s ile sınırlı)
yaw' = v / 2.6 × tan(δ)
x'   = v cos(yaw),  y' = v sin(yaw)   (yaw adımın ortasında alınıyor), dt = 0.1 s
```

Merkez kaymadan baktığı yönde ilerlediği için Reeds-Shepp yolu doğrudan merkez üzerinde planlanıyor, arka aks dönüşümü yok.

| Fonksiyon | Görevi |
|---|---|
| `State.from_env(env)` | Aracın gerçek merkez pozu ve hızı (testler ve ölçüm için) |
| `State.measured(env)` | A'nın algıladığı poz: S5'te gürültülü (ortamın `est_pose`'u), gürültüsüzde gerçek pozla aynı |
| `goal_candidates(env)` | Hedef park yerinin iki kabul edilen pozu (burun içeride / dışarıda) |
| `step(s, steer, throttle)` | Modeli bir `env.step()` ilerletir |
| `to_action(delta, accel, v)` | İstenen direksiyon açısı ve ivmeyi aksiyona çevirir (sürtünmeyi telafi eder) |
| `from_action(action, v)` | Aksiyondan direksiyon açısı ve gerçekleşen ivme |
| `footprint(s, margin)` | Aracın ayak izi köşeleri (çarpışma kontrolü için) |

Sabitler: `L = 2.6`, `DELTA_MAX = 0.6`, `A_MAX = 4`, `DRAG = 0.5`, `V_MAX = 5`, `V_REV_MAX = 2`, `DT = 0.1`, `R_MIN ≈ 3.80`.

**Test (`test_vehicle.py`):** 10 bölümde 1000 rastgele aksiyon. Model ile ortam arasındaki konum, yön ve hız farkı 0.
`to_action` ile istenen ivme ortamda 5e-8 m/s² hatayla gerçekleşiyor.

## 2. Reeds-Shepp planlayıcı (`rs_planner.py`)

- Planlama yarıçapı `TURN_RADIUS = 1.15 × R_MIN ≈ 4.37 m` (yol haritası önerisi).
- Yeni: `plan_best(start, goals, cusp_cost=0, is_free=None)`. İki hedef pozun bütün adaylarını toplar,
  `uzunluk + cusp_cost × vites değişimi` en küçük olanı seçer. `is_free` verilirse çarpışan yolları eler.

**Test (`test_rs_planner.py`, seed 100–199, her seviyede 100 bölüm):**

| Seviye | Ort. uzunluk [m] | Ort. vites değişimi | En kısa yol çarpışmasız | Çarpışmasız aday var |
|---|---|---|---|---|
| 3 (boş) | 12.3 | 0.53 | 99 | 100 |
| 4 (2 araç) | 12.6 | 0.50 | 91 | 100 |
| 6 (7 araç) | 13.2 | 0.48 | 84 | 100 |
| 7 (10 araç) | 13.0 | 0.46 | 86 | 100 |
| 8 (dışarıdan) | 27.4 | 0.00 | 63 | 63 |

Çarpışma kontrolü ortamın kendisiyle yapıldı: araç yol üzerindeki pozlara konup `scene.in_collision()` soruldu.
Sabit park yerine 40 rastgele başlangıçtan yollar: `rs_yollar.png` (testi çalıştırınca oluşuyor).

## 3. Yorum

- Uç noktalar 100/100 doğru. Burun dışarıda park seçeneği sayesinde yolların yarısından fazlası tek hamlede (vites değiştirmeden) bitiyor.
- Park etmiş araç arttıkça en kısa yolun çarpma ihtimali artıyor (%9–16), ama 0–7. seviyelerde her bölümde çarpışmasız bir aday var.
  Yani çarpışma kontrolü (`is_free`) eklenince planlama tarafı bu seviyelerde yeterli.
- Seviye 8'de (dışarıdan geliş) bölümlerin %37'sinde hiçbir Reeds-Shepp adayı kapıdan geçemiyor. Tek RS eğrisi yetmiyor;
  kapının içinde bir ara poza planlayıp oradan park yerine ikinci bir plan yapmak gerekiyor. Bu eklendi (`plan_via`), sonuç `DEGISIKLIKLER.md` içinde.

## 4. Durum ve kalan işler

Yol haritasının 1–5. adımları tamam; ayrıntılar ve sonuçlar `DEGISIKLIKLER.md` içinde. Karar: künyede olmayan bir şey yapılmayacak
(Pure Pursuit, ızgara arama, yeniden planlama, filtre yok).

A yöntemi tamamlandı (21.12.2026): S1, S2, S3 ve S5 final test sonuçları, gürültü grafiği ve videolar `sonuclar/` altında,
özet tablolar `DEGISIKLIKLER.md` içinde.

Sadece şu durumlarda yeniden çalıştırma gerekir:
- yaml'daki gürültü seviyeleri değişirse: `python gurultu_a.py`
- ödül veya ortam sürümü değişirse: `python run_a.py --scenario S1 --video` (S2, S3, extra_demo için de) ve `python gurultu_a.py`
- Streamlit başka bir çıktı biçimi isterse: `run_a.py`'ye eklenir.

Grupla netleşecekler: yaml'daki gürültü seviyeleri (şu an öneri), Streamlit'in beklediği çıktı biçimi, A ile RL arasındaki istatistik testi
(bölüm bazında olmalı, bkz. `KARSILASTIRMA_NOTLARI.md` §5).

Raporda: A'da eğitim olmadığı için örnek verimliliği, eğitim maliyeti ve çoklu tohum uygulanmıyor.
