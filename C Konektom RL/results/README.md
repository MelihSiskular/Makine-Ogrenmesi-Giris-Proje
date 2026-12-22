# Committed results (small files only)

| Dosya | İçerik |
|---|---|
| `c9_validation_all.csv` | 5 RL eğitim seed'i (43–47) × 2 mimari × 3 checkpoint = 30 satır; 50 doğrulama bölümü (20000–20049) |
| `c9_new_seeds_45_47.csv` | Kullanıcının orijinal C9 çıktısı (18 satır); 43–44 sonuçları önceden terminalde paylaşılmıştı |
| `c9_aggregate.csv` | Beş eğitim seed'inde checkpoint bazında başarı ortalaması ve örneklem std |
| `c10_test.csv` | 10 doğrulama-seçilmiş checkpoint, her biri 200 **bağımsız test başlangıcı** |
| `c10_summary.json` | Seed'ler arası başarı ort. ve std, collision ve final distance |
| `c10_selection.json` | C10 için dondurulmuş checkpoint seçimi, doğrulama başarıları |

CSV'ler küçük, git üzerinde versiyonlanabilir çıktılardır. `output/ppo_runs/**/model.zip` gibi büyük PyTorch checkpoint'leri git'e konmaz. Bu dosyalar paylaşılan kanıtları *özetler*; bunlarla yeniden eğitim yapılmaz. Yeniden eğitim için `src/*`, `train_c_ppo.py`, `c8_train_checkpoints.py`, gerçek veriyi oluşturma talimatları ve aynı `Ortak/ortam_v3` kodu gerekir.

**Veri ayrımı:** `seed=43` bir RL eğitim başlatıcısıdır; `seed-start=20000` çevre testlerinin başlayacağı RNG değeri. Bunlar aynı amaçla kullanılmaz.
