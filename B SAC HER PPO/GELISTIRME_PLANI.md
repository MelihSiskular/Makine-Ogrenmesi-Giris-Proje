# Başarı oranını artırma planı

Mevcut durum: PPO curriculum 20M modeli L3'te %53, L4'te %35 başarı. Ayrıntılı sonuçlar YAPILANLAR.md içinde.

## Teşhis
1. Asıl kırılma L0 → L1 (%100 → %76): araçsız ortamda bile %24 başarısızlık.
2. Zaman aşımı ~%17-20 her seviyede (arabasız L1'de de), yani sebep araba korkusu değil.
3. Çarpışma araç sayısıyla artıyor (L2 %24, L4 %48), ama temel (L1) sağlam değilken anlamlı değil.
4. Curriculum seviyeyi erken atlamış olabilir (L1 %76, L2 %56 iken yükselmiş). Eşik `train.py`'de, henüz kontrol edilmedi.

## Plan (sırayla)
1. **L1'i tek başına eğit:** `python train.py --algo ppo --level 1 --timesteps 3000000 --run-name ppo_L1_3M`. Hedef %95+. Başarısızsa sorun ödül/gözlem tasarımında.
2. **L1 zaman aşımlarını izle:** `evaluate.py ... --level 1 --episodes 10 --video seviye1.mp4`. Araç dönemiyor mu, geri manevra yapamıyor mu?
3. **Curriculum eşiğini yükselt** (seviye geçişi için ~%90 başarı). Önce kontrol: `Select-String -Pattern "promot|threshold|success" -Path train.py`
4. L1'den sonra L2 → L3 → L4'e sırayla ilerle, her seviyede başarı/çarpışma/zaman aşımı tablosu çıkar.
5. **Ödül ayarı (L1 sonucuna göre):** `env/rewards.py` içinde R_TIME=-0,02, R_COLLISION=-20, R_SUCCESS=30. 900 adımlık bölümde hareketsiz kalmanın maliyeti (~-18) çarpışmaya (-20) yakın. R_TIME'ı -0,06'ya çıkarmak bir seçenek. Tek değişiklik, yeni `--run-name`.
6. Hiperparametre: `ent_coef` (keşif), `gamma`, `n_steps`, `learning_rate` ikinci sırada.
7. Algoritma karşılaştırması: SAC (`--algo sac`) ve varsa HER ile aynı seviyelerde kıyas.

## Kurallar
- Her denemede **tek değişiklik**, farklı `--run-name`.
- En az 2-3 seed. Değerlendirme hep 100+ bölüm, aynı ayarlarla.
- Her seviyeyi (L0-L4) değerlendir, önceki seviyeler bozulmasın.
- Ödül değişince ortalama getiri kıyaslanamaz, başarı/çarpışma/zaman aşımı oranlarını kullan.
- Uzun eğitimden önce 2-3M adımlık kısa test (~20 dk).
- `evaluate.py` deterministik mi çalışıyor kontrol et: `Select-String "deterministic" evaluate.py`

## Doğrulanmamış varsayımlar
- Bölüm uzunluğu ~900 adım (video süresinden tahmin): `Select-String -Pattern "max_steps|timeout|MAX_" -Path env\parking_env.py`
- Mevcut modelden devam (ince ayar) seçeneği: `python train.py --help`
