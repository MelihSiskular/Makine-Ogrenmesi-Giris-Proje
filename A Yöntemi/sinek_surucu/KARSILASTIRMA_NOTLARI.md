# Yöntem Karşılaştırması İçin Ortak Kurallar

Tarih: 13.12.2026, güncelleme 19.12.2026 (ortak ortam Ortak/ortam_v3)
İlgili notlar: `ORTAM_NOTLARI.md`, `ARAC_MODELI_NOTLARI.md`

Klasik yöntem (A: Reeds-Shepp + takip) diğer iki yöntemi karşılaştırırken ölçüt olarak kullanılacak.
Sonuçların karşılaştırılabilir olması için ortamın aynı olması yetmiyor. Aşağıdakilerin üç yöntemde de aynı olması lazım.

## 1. Ortam tek yerden gelsin

- Ortak ortam: `Ortak/ortam_v3/` (ayrıntılar `ORTAM_NOTLARI.md` ve `Ortak/ortam_v3/README.md`).
  Üç yöntem de ortamı buradan import edecek: `from Ortak.ortam_v3 import ParkingEnv`. Kimse kendi kopyasında ortam kodunu değiştirmeyecek.
- Ortamda değişiklik gerekirse grup kararıyla `Ortak/` altında yapılacak; değişiklikten sonra eski sonuçlar yeniden alınacak.
- Değerlendirme ayarları: varsayılan ödül (`shaped`), 16 ışın, bölüm 300 adım (seviye 8'de 600), aksiyon 10 Hz (`dt = 0.1 s`).
- Kütüphane sürümlerini rapora yazın (pybullet, gymnasium, stable-baselines3, numpy, Python).
- Rapordaki karşılaştırma sayılarının hepsi bu ortamdan gelecek.

## 2. Seed'ler ayrılsın

`env.reset(seed=...)` seviyeye göre başlangıç pozunu, hedef park yerini ve park etmiş araçları belirliyor. Aynı seviye ve aynı seed her yöntemde aynı senaryoyu verir.
Aynı seed ve aynı aksiyonlar birebir aynı sonucu veriyor (test edildi).

| Küme | Seed'ler (öneri) | Kim kullanır |
|---|---|---|
| Eğitim | 10000 ve üstü (ya da seed vermeden rastgele) | RL eğitimi |
| Ayar (tuning) | 100 – 199 | `tune.py` ile klasik yöntemin parametreleri, RL hiperparametreleri |
| Değerlendirme | 1000 – 1199 | Sadece final sonuçlar. Hiçbir yöntem bu seed'lerle eğitilmez veya ayarlanmaz |

Klasik yöntemi değerlendirme seed'leri üzerinde ayarlarsak ölçüt haksız şekilde iyi çıkar. Bu yüzden `tune.py` sadece ayar kümesini kullanacak.

## 3. Aynı arayüz

- Her yöntem aracı sadece `env.step(action)` ile kontrol eder. Aksiyon `[direksiyon, gaz]`, ikisi de [-1, 1].
- Aksiyon sıklığı herkes için 10 Hz (her adım 0.1 s).
- Aracın pozunu doğrudan değiştirmek (`env.veh.reset`, `scene.set_ego_pose` vb.) değerlendirme sırasında yasak. Okumak serbest.

## 4. Bilgi farkı raporda yazsın

- RL yöntemleri 22 boyutlu gözlemi kullanıyor (16 ışın, hız, yön, hedefin araca göre konumu, açı hatası).
- Klasik yöntem aracın ve hedefin pozunu doğrudan ortamdan okuyor (`State.from_env`, `goal_candidates`).
  Ayrıca planlamada duvarların ve park etmiş araçların yerini biliyor (çarpışma kontrolü). RL bunu ışınlardan ve deneyerek öğreniyor.
  Bu fark raporda belirtilmeli.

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
| `crashed` | çarpışma oldu mu (`info["collision"]`) |
| `truncated` | süre doldu mu (`info["timeout"]`) |
| `steps` | bölüm kaç adım sürdü |
| `path_length` | kat edilen yol [m] |
| `gear_changes` | ileri/geri değişim sayısı |
| `final_pos_err`, `final_yaw_err` | bitişte `info["dist_err"]` [m] ve `info["angle_err"]` [rad] |
| `step_time_ms` | adım başına ortalama hesaplama süresi |

Raporda başarı oranı, çarpışma oranı, süre aşımı oranı verilsin. Adım sayısı ve yol uzunluğu sadece başarılı bölümler üzerinden ortalansın.

RL için ayrıca:
- Eğitim süresi ve kullanılan örnek (adım) sayısı.
- En az 3 farklı eğitim seed'i; sonuçlar ortalama ± standart sapma.
- Değerlendirmede deterministik politika (`deterministic=True`).

## 6. Başarı ölçütü

Kaynak: `Ortak/ortam_v3/parking_env.py`.

- Başarı: araç merkezi park yeri merkezine < 0.5 m, park yeri eksenine açı < 10°, hız < 0.3 m/s ve çarpışma yok. Bölüm biter.
- Araç park yerine burun içeride veya burun dışarıda girebilir; ikisi de başarı.
- Çarpışmada (duvar, bariyer, park etmiş araç) bölüm biter.
- Ortam henüz HER için `achieved_goal` / `desired_goal` sözlük gözlemi vermiyor (künye 4.1 istiyor). SAC+HER için eklenmesi gerekiyor.
