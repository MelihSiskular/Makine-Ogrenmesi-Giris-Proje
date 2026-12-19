# A Yöntemi: Değişiklik Notları

## 19.12.2026: Takipçi (yol haritası Adım 4)

`sinek_surucu/classic/tracker.py` yazıldı: Stanley (direksiyon), PID (hız) ve segment durum makinesi (TAKİP → DUR → sonraki segment / BİTTİ).

- Stanley: referans nokta hareket yönünde merkezin L önü. Geri giderken yön θ+π alınıp δ'nın işareti çevriliyor
  (bu modelde geri sürüş, direksiyonu ters ileri sürüşle aynı denklemler). Planlanan yolun L ilerisindeki "referans yol" takip ediliyor.
- En yakın nokta sadece aktif segmentte ve son indeksten ileri aranıyor.
- Hız: seyir 1.5 m/s, segmentin son 2.5 m'sinde kalan mesafeyle orantılı yavaşlama (en az 0.3 m/s). Vites değiştirmeden önce araç duruyor, PID integrali sıfırlanıyor.
- Segment sonu: indeks sona yakın ve (son noktaya < 0.15 m veya son noktayı geçmiş).
- Parametreler `TrackerParams` içinde (k = 1.0, k_s = 0.5, Kp = 1.5).

`vehicle.collision_checker` (testten taşındı): planlanan yolu ortamın çarpışma kontrolüyle sınıyor. Takip hatası için
yanlara 0.15 m kaydırılmış pozları da deniyor. Bu pay bazı dar girişlerde tüm yolları elediği için önce paylı,
yol yoksa paysız planlanıyor.

`test_tracker.py`: planla + takip et, seviye başına istatistik ve `takip_seviye<N>.png` çizimi.

| Seviye | Başarı (100 bölüm) | Ort. süre [s] | Konum hatası [m] | Açı hatası [°] | Vites değişimi |
|---|---|---|---|---|---|
| 0 | 100 | 7.0 | 0.06 | 1.3 | 0.00 |
| 1 | 100 | 10.9 | 0.07 | 1.4 | 0.40 |
| 2 | 100 | 7.0 | 0.07 | 1.3 | 0.00 |
| 3 | 100 | 10.9 | 0.08 | 1.4 | 0.43 |
| 4 | 100 | 11.1 | 0.08 | 1.4 | 0.32 |
| 5 | 100 | 12.0 | 0.07 | 1.3 | 0.50 |
| 6 | 100 | 12.2 | 0.07 | 1.3 | 0.40 |
| 7 | 100 | 12.1 | 0.07 | 1.3 | 0.39 |
| 8 | 63 | 22.0 | 0.07 | 1.1 | 0.00 |

Seviye 8'deki 37 başarısızlığın hepsi "yol yok" (kapıdan geçen RS yolu yok); takip hatası değil. Bu seed'ler (100–199) ayar kümesi, değerlendirme için değil.

Sıradaki: Adım 5 (`agent.py`, `run_a.py`, metriklerin CSV'ye yazılması) ve seviye 8 için ara poz.

## 19.12.2026: Ortak ortama geçiş

Grup kararıyla tüm yöntemler Emircan'ın ortamını (`Ortak/ortam_v3`) kullanacak. A yöntemi bu ortama uyarlandı,
kendi yazdığımız PyBullet ortamı (`park_ortami`) kaldırıldı.

### Ortak klasörüne eklenenler

- `Ortak/ortam_v3/vehicle.py` ve `rewards.py`: Ortam bu iki dosyayı import ediyor ama repoda yoktu.
  Emircan'ın eğitim reposundan (`emircanpalaa/Autonomous-parking-with-reinforcement-learning`, `env/`) değiştirilmeden kopyalandı.
  O repoda değişirse buraya da taşınmalı.
- `Ortak/ortam_v3/__init__.py`: Ortam her yerden `from Ortak.ortam_v3 import ParkingEnv` ile açılıyor.
- Ortamın mevcut dosyalarına dokunulmadı.

### A yöntemindeki değişiklikler

| Dosya | Değişiklik |
|---|---|
| `sinek_surucu/classic/vehicle.py` | Baştan yazıldı. Ortamın kendi `BicycleModel` sınıfını kullanıyor, referans noktası araç merkezi. Arka aks dönüşümü kalktı. Yeni: `State.from_env`, `goal_candidates` (burun içeride/dışarıda iki hedef poz), `to_action` (sürtünme telafili), `footprint`. |
| `sinek_surucu/classic/rs_planner.py` | Planlama yarıçapı 1.15 × R_min ≈ 4.37 m. Yeni `plan_best`: iki hedef pozun adaylarından en iyisini seçiyor, istenirse çarpışan yolları eliyor. Yorumlar sadeleştirildi, kaynak ve MIT lisans notu duruyor. |
| `test_vehicle.py` | Model ile ortamın aynı aksiyonlarla aynı sonucu verdiğini ve `to_action` ile istenen ivmenin oluştuğunu test ediyor. |
| `test_rs_planner.py` | Sabit park yerine 40 rastgele başlangıçtan yolları `rs_yollar.png` olarak çiziyor; seçilen seviyede uç nokta doğruluğu, vites değişimi ve çarpışma istatistiği veriyor. |
| `deneme.py` | Ortak ortamın bilgilerini yazdırıyor. 3B pencere: `python deneme.py gui [seviye]`. |
| `park_ortami/` | Silindi. |
| Notlar | `ORTAM_NOTLARI.md`, `ARAC_MODELI_NOTLARI.md`, `KARSILASTIRMA_NOTLARI.md` yeni ortama göre güncellendi. |

Repo kökünde ayrıca:
- `pyrefly.toml`: Editördeki Pyrefly denetleyicisi `Ortak` ve `sinek_surucu` import'larını bulsun diye. Kodun çalışmasını etkilemiyor.
- `.gitignore`: `A Yöntemi/*.png` eklendi (testlerin ürettiği resimler commit'e girmesin).

### Ortak ortamın A yöntemi için önemli değerleri

- Aksiyon `[direksiyon, gaz]`. Direksiyon × 0.6 rad, ivme = gaz × 4 − 0.5 × v. Hız +5 / −2 m/s, adım 0.1 s.
- Araç 4.0 × 1.8 m, aks açıklığı 2.6 m, en küçük dönüş yarıçapı ≈ 3.80 m.
- Başarı: merkez < 0.5 m, açı < 10°, hız < 0.3 m/s, çarpışma yok. Burun içeride veya dışarıda park ikisi de geçerli.

### Test sonuçları

- Model ile ortam: 1000 rastgele adımda konum, yön ve hız farkı 0.
- Planlayıcı (seed 100–199, seviye başına 100 bölüm):

| Seviye | En kısa yol çarpışmasız | Çarpışmasız aday var |
|---|---|---|
| 3 (boş) | 99 | 100 |
| 4 (2 araç) | 91 | 100 |
| 6 (7 araç) | 84 | 100 |
| 7 (10 araç) | 86 | 100 |
| 8 (dışarıdan geliş) | 63 | 63 |

Seviye 8'de bölümlerin %37'sinde hiçbir yol kapıdan geçemiyor; kapının içinde bir ara poza planlamak gerekecek.

### Sıradaki iş

- `tracker.py`: Stanley (direksiyon), PID (hız), vites değişimi için durum makinesi.
- Seviye 8 için ara poz.
- Ortamın künyeye göre eksikleri (HER gözlemi, gözlemde direksiyon açısı, S5 gürültüsü, ani hareket cezası, S1–S5 eşlemesi) grupla konuşulacak.
