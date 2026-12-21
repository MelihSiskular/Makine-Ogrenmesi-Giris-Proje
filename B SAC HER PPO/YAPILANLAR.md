# B) SAC + HER + PPO: yapılanlar (güncel: 21 Aralık 2026)

Eğitim reposu: emircanpalaa/Autonomous-parking-with-reinforcement-learning (ev PC'sinde, PyBullet). Ortak ortam ve ayarlar bu repoda: `Ortak/ortam_v3/`, `Ortak/ortak_ayarlar.yaml`.

## Durum özeti
- Ortam künye v10'a uyduruldu (HER sözlük gözlemi, direksiyon gözlemi, ani değişim cezası, S5 gürültüsü, manevra sayısı). Seviye sayısı (0–8) değişmedi.
- **Ortak ödül v1 donduruldu:** `R_SUCCESS=30, R_COLLISION=-20, R_TIME=-0,06, W_JERK=0,01` (`rewards.py` tek kaynak).
- **SAC+HER seviye 0'da çalışıyor** (%100). Kademeli S1→S2→S3 koşuları (3 seed SAC+HER, 3 seed PPO) başlatıldı, sonuçlar bekleniyor.

## Künye v10 eşlemesi (seviye indeksi)
S1 = 0 (boş, sabit başlangıç) · S2 = 1 (rastgele başlangıç, sabit slot) · S3 = 4 (iki yan araç) · S4 yok (opsiyonel, paralel park) · S5 = S2 ve S3 üzerinde gürültü · seviye 8 (dışarıdan gelen araç) yalnızca demo.
Test: 200 bölüm, seed 100000'den, eğitimle çakışmaz. Doğrulama (en iyi model seçimi) seed 200000'den.

## Ortam geçmişi
- v1/v2: kapalı otopark, 5 seviye (L0–L4). v3: giriş kapısı, giriş yolu, ağaçlar, dışarıdan gelen araç seviyesi, toplam 9 seviye.
- Sunum görsellerinde araç modelleri düzeltildi (üçgen sarma yönü ters olduğundan araçlar içi boş görünüyordu).
- Seçenekler (varsayılan kapalı, ödül v1 hariç): `obs_steer`, `jerk_penalty` (varsayılan `W_JERK`), `obs_noise_std`, `pos_noise_std`, `goal_env` (HER), `goal_reward`, `goal_speed`; `info["n_maneuvers"]`.

## PPO bulguları (eski ödül/gözlem, karşılaştırmaya girmez, ders niteliğinde)
1. **Deney 1 (kapalı otopark, 20M curriculum):** L0 %100, L1 %76, L2 %56, L3 %53, L4 %35. Zaman aşımı her seviyede %17–20, çarpışma araç sayısıyla artıyor.
2. **R_TIME zayıftı:** `-0,02` ile L1'de %19, `-0,05` ile %81 başarı (araç hedefin yakınında bekliyordu, beklemek çarpmaktan ucuzdu). Sonra `-0,06` kullanıldı.
3. **Curriculum çöküşü (v3, 20M):** model seviye 4'te takılıp kalınca öncekileri unuttu (son model L0 %0). En iyi nokta ~6–7M adımdaydı. Çözüm: karışık seviye örneklemesi (`set_level_mix`: güncel seviye %60, kalanı önceki seviyelerden).
4. **Karışık örnekleme sonucu (v3, 20M, seed 1, 100 bölüm):**

| Seviye | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 |
|---|---|---|---|---|---|---|---|---|---|
| Başarı | 1,00 | 0,70 | 1,00 | 0,65 | 0,54 | 0,46 | 0,34 | 0,27 | 0,38 |
| Çarpışma | 0 | 0,18 | 0 | 0,17 | 0,29 | 0,42 | 0,44 | 0,49 | 0,61 |

Tek seed, birkaç puanlık farklar anlamlı değil. Zayıf nokta: rastgele başlangıç (L1/L3) ve araç sayısı arttıkça çarpışma.

## SAC+HER bulguları (seviye 0)
- Künyede HER ana algoritma (SAC+HER, PPO karşılaştırma). Ortamda `goal_env=True`: `observation`, `achieved_goal`, `desired_goal` sözlüğü; hedef = [x, y, cos2yaw, sin2yaw, hız].
- **İlk denemeler öğrenmedi** (350 bin adımda başarı 0): hız hedefin parçasıydı (yeniden etiketlenen hedeflerde pozitif ödül çok seyrek) ve ağ, hedefle araç farkını (0,5 m ≈ girdide 0,016) ayıramıyordu.
- **Düzeltmeler:** hız hedeften çıkarıldı (hız şartı `info["speed"]`'den), ağ girişine hedefe göreli konum/açı hesaplayan özel katman eklendi (`her_features.py`).
- **Seviye 0, 1M adım, 100 test bölümü (ortak ödül v1):**

| Koşu | Son model | En iyi model | Not |
|---|---|---|---|
| SAC+HER jerk 0,01 seed 0 | %100 | %100 | Eğitim boyunca %100 |
| SAC+HER jerk 0,01 seed 1 | %69 | %93 | Sonlara doğru düştü |
| SAC+HER jerk kapalı seed 0 | **%0** | %99 | 425 bin adımda %97, sonra çöktü (yerinde 18 manevra) |
| PPO, ortak ödül v1 | %100 | | Hata 0,11 m |

- Sonuç: jerk cezası (0,01) kararlılığı artırıyor, ortak ödülde kalıyor. Geç çöküş riski var, bu yüzden doğrulama seed'leriyle seçilen en iyi model ayrıca raporlanıyor. Öğrenme oranı 3e-4'e indirildi (1e-3 kontrol koşusu da var).

## Süren / sıradaki iş
- **Kademeli koşular** (`gece_kademeli.ps1`): SAC+HER (lr 3e-4) seed 0,1,2 + lr 1e-3 kontrol, PPO seed 0,1,2; aşamalar S1 → S2 → S3, 200 bölümlük S1/S2/S3 testi, `curve.csv` ile örnek verimliliği (%80'e kaç adım).
- `evaluate.py` hâlâ santimetre hata, manevra ve örnek verimliliği vermiyor (kademeli betikler bunları kendi hesaplıyor).
- S5 dayanıklılık testi (S2 ve S3, gürültü seviyeleri `ortak_ayarlar.yaml`'da).
- İstatistik: künyedeki Mann–Whitney U / Welch t testi, 3 seed.
- Açık: `random_agent_test.py`'de kapı nedeniyle 2 beklenen başarısızlık güncellenmedi; ortak kararlar (S3 = seviye 4 mü, gürültü büyüklükleri) grupta onaylanacak.

## Yapılan hatalar (kısa)
- Zaman cezası ilk başta zayıftı; curriculum seviyeleri izole eğitip öncekileri unutturdu; uzun koşudan önce 2–3M adımlık kısa test kuralı çiğnendi; çok şey aynı anda değiştirildi (eski sonuçlar kıyaslanamaz); yöntem B için zaman uzun süre yalnızca PPO'ya gitti, HER sonradan eklendi.
