# Yöntem Karşılaştırması İçin Ortak Kurallar

Tarih: 13.12.2026
İlgili notlar: `ORTAM_NOTLARI.md`, `ARAC_MODELI_NOTLARI.md`

Klasik yöntem (A: Reeds-Shepp + takip) diğer iki yöntemi karşılaştırırken ölçüt olarak kullanılacak.
Sonuçların karşılaştırılabilir olması için ortamın aynı olması yetmiyor. Aşağıdakilerin üç yöntemde de aynı olması lazım.

## 1. Ortam ayarları tek yerden gelsin

- Ortam PyBullet ile yazıldı: `park_ortami/` paketi (ayrıntılar `ORTAM_NOTLARI.md`). Üç yöntem de ortamı
  `from park_ortami import make_env` ile oluşturacak, kimse kendi kodunda config değiştirmeyecek.
  `make_env()` argümansız çağrılınca değerlendirme ayarlarını verir.
- Tüm sabitler `park_ortami/config.py` içinde. Değerlendirmede kullanılacak ayarlar:
  - `add_walls = True` (duvarlar x = ±35, y = ±21)
  - `vehicles_count = 0`
  - fizik 240 Hz, aksiyon 5 Hz (her `env.step()` 0.2 s)
  - `duration = 100` (en fazla 500 adım)
  - `success_goal_reward = 0.12`, `reward_weights = [1, 0.3, 0, 0, 0.02, 0.02]`
  - araç 5 × 2 m, aks açıklığı 3 m, en fazla direksiyon 45°, ivme ±5 m/s², hız ±10 m/s
- Kütüphane sürümlerini rapora yazın: pybullet 3.2.7, gymnasium 1.4.0, numpy 2.5.5, Python 3.12.
- `test_vehicle.py` duvarları kapatıyor. Bu sadece araç modelini test etmek için, değerlendirmede duvarlar açık.
- Rapordaki karşılaştırma sayılarının hepsi bu PyBullet ortamından gelecek.

## 2. Seed'ler ayrılsın

`env.reset(seed=...)` hem aracın başlangıç yönünü hem hedef park yerini belirliyor. Aynı seed her yöntemde aynı senaryoyu verir.
Ortam her reset'te PyBullet dünyasını sıfırdan kurduğu için aynı seed ve aynı aksiyonlar birebir aynı sonucu veriyor (test edildi).

| Küme | Seed'ler (öneri) | Kim kullanır |
|---|---|---|
| Eğitim | 10000 ve üstü (ya da seed vermeden rastgele) | RL eğitimi |
| Ayar (tuning) | 100 – 199 | `tune.py` ile klasik yöntemin parametreleri, RL hiperparametreleri |
| Değerlendirme | 1000 – 1199 | Sadece final sonuçlar. Hiçbir yöntem bu seed'lerle eğitilmez veya ayarlanmaz |

Klasik yöntemi değerlendirme seed'leri üzerinde ayarlarsak ölçüt haksız şekilde iyi çıkar. Bu yüzden `tune.py` sadece ayar kümesini kullanacak.

## 3. Aynı arayüz

- Her yöntem aracı sadece `env.step(action)` ile kontrol eder. Aksiyon `[ivme, direksiyon]`, ikisi de [-1, 1].
- Aksiyon sıklığı herkes için 5 Hz (her adım 0.2 s).
- PyBullet'te aracın konumunu, hızını veya eklemlerini doğrudan değiştirmek (`resetBasePositionAndOrientation` vb.) yasak.
  Okumak serbest (`env.car_pose()`, `env.car_speed()`).

## 4. Bilgi farkı raporda yazsın

- Klasik yöntem de RL yöntemleri gibi durumu gözlemden okuyor (`State.from_obs`, `State.goal_from_obs`). Bu konuda fark yok.
- Klasik yöntem duvarların ve park etmiş araçların yerini önceden biliyor (`env.obstacles()`), RL bunu deneyerek öğreniyor. Bu raporda belirtilmeli.

## 5. Ortak değerlendirme betiği

Tek bir `evaluate(agent, seeds)` fonksiyonu olsun. Her yöntem şu arayüzü sağlasın:

```python
class Agent:
    def reset(self, env, obs): ...   # bölüm başında (klasik yöntem burada planlar)
    def act(self, obs) -> np.ndarray: ...   # her adımda aksiyon
```

Betik her bölüm için CSV'ye bir satır yazsın:

| Sütun | Açıklama |
|---|---|
| `method`, `seed` | yöntem adı, senaryo |
| `success` | `info["is_success"]` |
| `crashed` | çarpışma oldu mu |
| `truncated` | süre doldu mu (500 adım) |
| `steps` | bölüm kaç adım sürdü |
| `path_length` | kat edilen yol [m] |
| `gear_changes` | ileri/geri değişim sayısı |
| `final_pos_err`, `final_yaw_err` | bitişte hedefe uzaklık [m] ve yön farkı [rad] |
| `step_time_ms` | adım başına ortalama hesaplama süresi |

Raporda başarı oranı, çarpışma oranı, süre aşımı oranı verilsin. Adım sayısı ve yol uzunluğu sadece başarılı bölümler üzerinden ortalansın.

RL için ayrıca:
- Eğitim süresi ve kullanılan örnek (adım) sayısı.
- En az 3 farklı eğitim seed'i; sonuçlar ortalama ± standart sapma.
- Değerlendirmede deterministik politika (`deterministic=True`).

## 6. Başarı ölçütü hakkında dikkat

Kaynak: `park_ortami/env.py`, `compute_reward` ve `_is_success`.

- Başarı: `sqrt(Σ w_i * |fark_i|) < 0.12`. Farklar ölçekli özellikler üzerinden.
- Hız ağırlıkları 0. Araç hedefe vardığı anda durmasa da başarılı sayılır ve bölüm biter.
- Araç park yerine ters yönde girerse başarılı sayılmaz. Yön farkı π olunca `|Δsin| = 2`, katkısı `0.02 * 2 = 0.04`, karekökü 0.2 > 0.12. Yani hedef yönü olduğu gibi kullanılmalı, 180° çevrilmiş hali kabul edilmez.
- Çarpışmada (duvar veya park etmiş araç) bölüm biter, ödüle -5 eklenir. `info["crashed"]` ile okunur.
- Gözlem sözlüğü ve `compute_reward` goal-conditioned biçimde. SB3'teki SAC+HER gibi goal-conditioned RL kodları değişmeden çalışır.
