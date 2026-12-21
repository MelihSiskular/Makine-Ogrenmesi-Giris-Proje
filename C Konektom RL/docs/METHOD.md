# C yöntemi — Deney yöntemi ve karşılaştırmalar

## Araştırma soruları

1. Gerçek FlyWire sinaps topolojisinden oluşturulmuş sabit-topolojili bir PPO aktörü park davranışı öğrenebilir mi?
2. Aynı sinir sayısı, bağ sayısı, in/out derece dağılımı ve motor readout ile yeniden bağlanmış kontrollerden daha erken öğrenebilir mi?
3. Gözlenen farklar eğitim seed'leri ve bağımsız Random grafik örneklemleri arasında tekrarlanabilir mi?
4. Aynı ortam, veri, adım sayısı, PPO ve değerlendirmeyle **standart MLP** aktöre göre performansı nedir? (B yöntemindeki eski deneylerle doğrudan karşılaştırılmamalı.)

## Deney tasarımı

| Parametre | C9 ve C10 |
|---|---|
| Ortam | `Ortak/ortam_v3/ParkingEnv`, L0, `reward_variant='shaped'` |
| Gözlem / aksiyon | 22 / 2, sürekli kontrol |
| Eğitim algoritması | Stable-Baselines3 PPO, CPU |
| Toplam eğitim | 300.000 environment step (C8/C9 protokolü) |
| `n_steps` | 512 |
| `batch_size`, `n_epochs` | 64, 5 |
| `learning_rate` | 3e-4 |
| Graf yayılım adımı | 3 |
| Train RNG seed | 43,44,45,46,47 |
| Graf seed | Random: **42** (hepsinde aynı graf); FlyWire gerçek graf |
| Doğrulama | 20000–20049, her checkpoint için 50 bölüm |
| Checkpoint noktaları | yaklaşık 100k, 200k, 300k |
| Bağımsız test | 100000–100199, seçilmiş model başına 200 bölüm |
| Değerlendirme | `predict(..., deterministic=True)` |

*Not:* `CheckpointCallback` rollout sırasında kayıt aldığından ara checkpoint'i aynı adımla sınırlanmış ayrı bir final eğitim koşuluna tam eşdeğer saymayın. Kontrol noktalarını hangi dosyadan değerlendirdiğinizi belirtin.

## Biyolojik ağ hakkında doğru ifade

- Graf **bütün sinek beyni değil**, 256 nörona kadar budanmış, motor devreyi merkeze alan bir **alt graf**.
- Kenarlar yönlü; bağlantı topolojisi ve işaretleri sabit. Pozitif sinaps magnitüdleri optimize edilir.
- Aktivasyon girişleri motor nöronlara doğrudan verilmez. Motor nüfuslarının farklarından iki kontrol ortalaması üretilir.
- C5'te sadece motor çıkışlarını eşleyen 2 pozitif gain + 2 bias parametresi eklenmiştir.
- Critic dense bir MLP'dir. Sadece *aktörün* biyolojik topolojili olması iddiası doğrudur.
- `graph_steps=3` aynı sensör gözleminde içsel mesajlaşma döngüleridir; ortam zaman adımlarında saklanan sinir durumu yoktur.

## Kontrol deneylerinin rolü

- **C–Random:** Biyolojik bağlantıları topolojik olarak değiştirir, PPO/obs/act/motor arayüzü mümkün olduğunca aynı kalır. Bağımsız Random graf tekrarı C11'in önceliğidir.
- **B yöntemi:** Geleneksel MLP PPO ve başka RL algoritmalarıyla karşılaştırma. C–Random = B değildir.
- **Zero-mean Gaussian:** Eğitimli politika ile aynı std, fakat motor aksiyon ortalaması sıfırlanmış kontrol. Bu deney ağın öğrendiği ortalamaların önemini gösterir; bağımsız eğitilmemiş bir policy karşılığı değildir.

## Raporlama ilkeleri

- Seed sayısı = **bağımsız RL eğitimleri**. Bir seed içindeki 200 bölüm, 200 bağımsız eğitim tekrarı değildir.
- Random graf çeşitliliği = bağımsız graf tohumları. C9/C10'da tek Random graf kullanılmıştır.
- Başarı, çarpışma, zaman aşımı ve final mesafe/açı ayrı raporlanmalıdır.
- Kararlı politika ve erken öğrenme farklı sonuç ölçütleridir; en iyi checkpoint'in test başarısı sabit-100k bütçe sonucu gibi sunulmaz.
- Model seçimi doğrulama üzerinde yapılır. Nihai test seçimi bitmeden sabitlenir; test setine göre hiperparametre ayarlanmaz.
