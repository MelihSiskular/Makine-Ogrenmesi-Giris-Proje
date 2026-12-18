# B) SAC + HER + PPO: yapılanlar

Proje: Autonomous-parking-with-reinforcement-learning (PyBullet otopark ortamı, repo: emircanpalaa/Autonomous-parking-with-reinforcement-learning)

## Kurulum (yapıldı)
- Ortam: conda env `park` (Python 3.11, pybullet, gymnasium 1.4.0, stable-baselines3 2.9.2, torch 2.8.0 CPU).
- Ortam testi (`scripts/random_agent_test.py`): tüm kontroller geçti.
- Eğitim ev PC'sinde (Windows 11), uzaktan SSH ile yönetiliyor.

## Deney 1: PPO + curriculum, 20M adım (yapıldı)
- Komut: `python train.py --algo ppo --curriculum --timesteps 20000000 --run-name ppo_curr_20M`
- Süre: yaklaşık 3 saat (CPU, 4 işçi), çıktı: `runs/ppo_curr_20M/final.zip`
- Eğitim sonunda curriculum L3'te, eğitim içi başarı ~%50 (L4'e ulaşılmadı).

### Değerlendirme (her seviye, 100 bölüm)
| Seviye | Başarı | Çarpışma | Zaman aşımı | Son mesafe (m) |
|---|---|---|---|---|
| L0 | 1,00 | 0,00 | 0,00 | 0,17 |
| L1 | 0,76 | 0,07 | 0,17 | 1,41 |
| L2 | 0,56 | 0,24 | 0,20 | 2,87 |
| L3 | 0,53 | 0,28 | 0,19 | 3,77 |
| L4 | 0,35 | 0,48 | 0,17 | 4,52 |

L3 ek metrikleri: ortalama park süresi 7,4 sn, ortalama son açı hatası 20,6°.

### Gözlemler
- L0 → L1'de büyük düşüş (%100 → %76): rastgele başlangıç ve rastgele park yeri zayıf nokta.
- Zaman aşımı her seviyede ~%17-20, arabasız L1'de bile var.
- Çarpışma araç sayısıyla artıyor (%7 → %24 → %28 → %48).
- L3 videosunda (2 bölüm): biri çarpışma, diğerinde araç ~80 sn hareketsiz kaldı (hız 0, mesafe 13 m).

## SAC ve HER (yapılacak / yapılanlar buraya eklenecek)
- SAC: `python train.py --algo sac ...` (repo README'sinde var). Sonuçlar buraya.
- HER: repoda HER olduğu doğrulanmadı, eklenmesi gerekiyorsa buraya not düşülecek.
