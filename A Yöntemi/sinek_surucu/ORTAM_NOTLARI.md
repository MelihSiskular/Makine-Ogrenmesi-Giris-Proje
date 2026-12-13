# PyBullet Park Ortamı Notları

Kod: `park_ortami/` (`config.py` sabitler, `env.py` ortam). Gymnasium adı: `ParkBullet-v0`.
Birimler: metre, saniye, radyan.

Araç kinematik bir model değil, tekerleri zemine sürtünen bir rijit gövde (PyBullet).
Bu yüzden virajda hızlı gidince lastik kayabiliyor.

## 0. Kurulum ve kullanım

```
pip install pybullet gymnasium numpy matplotlib
```
Windows + Python 3.12'de pybullet için hazır paket yok, pip kaynak koddan derliyor (birkaç dakika sürüyor,
Visual Studio Build Tools gerekiyor).

```python
from park_ortami import make_env
env = make_env()                        # 3B pencere için: make_env(render_mode="human")
obs, info = env.reset(seed=1000)
obs, reward, terminated, truncated, info = env.step([0.2, 0.0])
```
Betikleri `A Yöntemi` klasörünün içinden çalıştırın (importlar buna göre).
Ortamı görmek için: `python deneme.py gui`.

## 1. Aksiyon

- `action_space = Box(-1, 1, (2,), float32)`, aksiyon `[ivme, direksiyon]`.
  - `action[0] * 5` → ivme [m/s²]. Ortam bunu bir hedef hıza entegre ediyor (±10 m/s ile sınırlı),
    arka tekerler bu hızda döndürülüyor.
  - `action[1] * π/4` → bisiklet modeli direksiyon açısı (±45°). Ortam bunu Ackermann geometrisiyle
    sol ve sağ ön tekere ayrı açı olarak veriyor.
- Arka tekerlerde elektronik diferansiyel var: virajda iç teker yavaş, dış teker hızlı dönüyor.
  Bu olmadan iki teker aynı hızda dönüp kayıyor ve araç komut verilen hızın gerisinde kalıyordu.

## 2. Araç

| Değer | |
|---|---|
| Gövde | 5.0 × 2.0 × 1.0 m, 1500 kg |
| Aks açıklığı `L` | 3.0 m |
| Gövde merkezi → arka aks `LR` | 1.5 m |
| İz genişliği | 1.7 m |
| Teker yarıçapı | 0.35 m |
| En fazla direksiyon | 45° |
| Arka aks en küçük dönüş yarıçapı `R_MIN` | `L / tan(45°) = 3.0 m` (ölçülen: 3.06 m) |

Araç URDF'i `env.py` içinde config değerlerinden üretiliyor, ayrı bir dosya yok. Geometri değişecekse sadece `config.py` değişir.

## 3. Zamanlama

- Fizik adımı 1/240 s. `env.step()` 0.2 s sürüyor (5 Hz), yani bir adımda 48 fizik adımı.
- `duration = 100` s → en fazla 500 adım, sonra `truncated = True`.
- Bir `env.step()` bu bilgisayarda yaklaşık 4.5 ms sürüyor.

## 4. Başlangıç ve hedef

- Araç her bölümde merkezi (0, 0)'da, duruyor, yönü rastgele (0–2π).
- Hedef: 28 park yerinden biri rastgele. Park yerleri:
  x = -26, -22, ..., 26 (4 m aralık), üst sıra y = 14 (yön π/2), alt sıra y = -14 (yön -π/2). Park yeri 4 × 8 m.
- Örnek seed=0: araç yönü 0.178 rad, hedef (10, -14), yön -π/2.
- Aynı seed ve aynı aksiyonlar her zaman birebir aynı sonucu veriyor. Bunun için ortam her `reset`'te
  PyBullet dünyasını sıfırdan kuruyor (sadece aracı başa taşımak yetmiyordu).
- `vehicles_count` > 0 verilirse boş park yerlerine sabit araçlar (engel) konuyor. Varsayılan 0.

## 5. Gözlem

- Sözlük: `observation`, `achieved_goal`, `desired_goal`. Her biri 6 eleman: `[x, y, vx, vy, cos_h, sin_h]`.
- Konum aracın GÖVDE MERKEZİ. Değerler `[100, 100, 5, 5, 1, 1]` ile bölünmüş (x_gerçek = obs_x * 100).
- Klasik yöntem gözlemden okuyor: `State.from_obs(obs)` ve `State.goal_from_obs(obs)` merkezden arka aksa çeviriyor.
  Boylamsal hız `vx*cos_h + vy*sin_h`; rijit gövdede bu arka aksın hızına eşit.
- Ek yardımcılar (sadece okumak için): `env.car_pose()`, `env.car_speed()`, `env.goal`, `env.obstacles()`.

## 6. Ödül, başarı, çarpışma

- Ödül: `-( Σ w_i * |achieved_i - desired_i| )^0.5`, `w = [1, 0.3, 0, 0, 0.02, 0.02]`.
  `env.compute_reward` toplu girdi de kabul ediyor, HER ile kullanılabilir.
- Başarı: ödül > -0.12 → `info["is_success"] = True`, bölüm biter. Hız ağırlığı 0, durmak gerekmiyor.
- Ters yönde park başarılı sayılmıyor (yön katkısı 0.04, karekökü 0.2 > 0.12).
- Çarpışma: araç duvara veya park etmiş araca değerse `info["crashed"] = True`, ödüle -5 eklenir, bölüm biter.
  Her fizik adımında kontrol ediliyor.
- Duvarlar: 70 × 42 m, x = ±35 ve y = ±21'de, 1 m kalınlık.
