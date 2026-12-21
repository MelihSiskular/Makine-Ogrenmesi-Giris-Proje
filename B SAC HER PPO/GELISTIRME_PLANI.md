# B yöntemi: geliştirme planı (güncel: 21 Aralık 2026)

Ayrıntılı sonuçlar `YAPILANLAR.md` içinde.

## Çözülenler
- L0→L1 düşüşü ve zaman aşımı: zaman cezası zayıftı (`R_TIME -0,02` → `-0,06`).
- Curriculum'da unutma: karışık seviye örneklemesi.
- HER ortamı yok: `goal_env` eklendi, HER+SAC seviye 0'da çalışıyor.
- Ortak ödül v1 donduruldu (`rewards.py`, `ortak_ayarlar.yaml`).

## Sıradaki işler (sırayla)
1. Kademeli koşular (S1→S2→S3; SAC+HER ve PPO, 3 seed) bitince: 200 bölümlük test, `curve.csv`'den örnek verimliliği, ortalama ± std tablosu.
2. Öğrenme oranı kontrolü (3e-4 vs 1e-3) sonucuna göre SAC+HER ayarını dondur.
3. S5 dayanıklılık testi: S2 ve S3 üzerinde `obs_noise_std` ve `pos_noise_std` seviyeleri.
4. Karşılaştırma tablosu (A, B, C): aynı ortam, aynı test seed'leri, aynı metrikler; Mann–Whitney U veya Welch t testi.
5. Zayıf noktalar: rastgele başlangıç (L1/L3) ve araç sayısıyla artan çarpışma. Gerekirse çarpışma cezası −20 → −30 ayrı deney olarak (ödül değişirse sürüm artar ve herkes yeniden koşar).
6. `evaluate.py`'ye santimetre hata, manevra sayısı, örnek verimliliği metrikleri.

## Kurallar
- Her denemede tek değişiklik, farklı `--run-name`; en az 3 seed; test 200 bölüm, seed 100000'den.
- Ödül veya gözlem değişirse eski sonuçlar geçersiz: ödül sürümü (`REWARD_VERSION`) artırılır, raporda sürüm yazılır.
- Her seviyeyi (S1–S3) raporla, önceki seviyeler bozulmasın.
- Uzun eğitimden önce kısa test (öğrenme eğrisi yükseliyor mu?).
- Değişiklik yalnızca `Ortak/ortam_v3/` içinde yapılır, herkes ortamı oradan alır.
