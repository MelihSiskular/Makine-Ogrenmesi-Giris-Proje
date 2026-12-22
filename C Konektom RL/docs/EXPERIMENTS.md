# C1–C10 deney günlüğü

| Aşama | İş | Bulgular / kalıcı karar |
|---|---|---|
| C1 | FlyWire Codex FAFB v783 dışa aktarımlarını indirip motor-merkezli alt graf oluşturma | 256 nöron, 4.043 yönlü kenar, 10 motor nöron |
| C2 | PyTorch forward/backprop, işaret/topoloji kontrolü, derece koruyan Random oluşturma | Biyolojik ve Random ağlar testleri geçti; graf modeli eğitilebilir |
| C3 | `Ortak/ortam_v3` ortamı + Stable-Baselines3 PPO entegrasyonu | İlk 512 adımlık smoke test geçti; henüz başarı kanıtı değildi |
| C4 | İlk 100k model ve sürüş/aktivasyon teşhisi | Eğitim içi başarı ≠ deterministik test; test %0, gaz komutu sönmesi incelendi |
| C5 | Öğrenilebilir motor gain+bias | FlyWire seed 42, 100k, 50 bölümlük doğrulamada %26 başarı |
| C6 | İlk gerçek-vs-random karşılaştırmaları, 3 RL seed ve sigma taraması | Seed 42'de FlyWire %26 vs Random %2; seed 43/44 deterministik ikisi de %0; stokastik sonuçlar ayrıştı |
| C7 | Öğrenilmiş ortalamayı sıfırlayan Gaussian kontrol | Öğrenilmiş stokastik politikalar, sıfır-ortalama Gaussian'dan çok daha iyi; öğrenilmiş aksiyon ortalamaları önemli |
| C8 | 300k PPO, 50k ara checkpoint ile öğrenme davranışı | Eğitim sırasında başarının artıp tekrar düşebildiği gözlendi |
| C9 | Aynı deney 5 RL seed ile; 100k/200k/300k doğrulama | FlyWire ort. %13,2/%25,2/%13,6; Random %0,8/%13,6/%27,2 |
| C10 | Doğrulamada seçilen checkpoint'lerle bağımsız test | FlyWire %28,4±10,66 puan, Random %32,0±5,18 puan (seed std), ayrışma belirsiz |

## C9 sabit bütçeli öğrenme eğrisi (doğrulama)

| Eğitim checkpoint'i | FlyWire ort. başarı | Random ort. başarı |
|---|---:|---:|
| 100k | %13,2 | %0,8 |
| 200k | %25,2 | %13,6 |
| 300k | %13,6 | %27,2 |

Bu değerler aynı 50 doğrulama bölümüne göre alınmıştır; `results/c9_validation_all.csv` bireysel seed ve hata metriklerini içerir. 200k'da Random bazı seed'lerde başarı göstermiş ve diğerlerinde sıfır kalmıştır.

## C10 nihai bağımsız test (L0)

- 5 FlyWire ve 5 Random model; her model için 200 park başlangıcı (toplam 2.000 bölüm).
- Model seçimi: her eğitim seed'i için 100k, 200k, 300k doğrulama başarısından en iyisi (eşitlikte dondurulmuş seçim kaydı geçerli).
- FlyWire: ortalama %28,4 başarı, çarpışma %0, ortalama final mesafe 0,888 m.
- Random: ortalama %32,0 başarı, çarpışma %0,5, ortalama final mesafe 0,848 m.
- Model-bağımsız sonuç: biyolojik topoloji **park etmeyi öğrenebiliyor**, ama bu protokolde **genel başarı üstünlüğü kanıtlanmadı**.
- Kaynak: `results/c10_test.csv`, `results/c10_summary.json`.

## Neden en iyi checkpoint, 300k final ile aynı değil?

PPO eğitimi boyunca başarı her zaman monoton artmadı. Örneğin FlyWire seed 44 doğrulaması: 200k'da %32, 300k'da %0. Bu nedenle C10'da final modeli otomatik seçmek yerine, yalnızca doğrulama kümesinden seçilmiş checkpoint'leri kullandık.

## Sınırlamalar ve takip

1. Tek Random graf seed'i (42); C11'de farklı topolojilerle tekrarlanmalı.
2. 5 RL seed'i sınırlı: belirsizlik modeli birkaç bağımsız eğitimle genişletilmeli.
3. L0 basit görev; daha zor seviyelerde başarının korunması bilinmiyor.
4. B'nin eski PPO 20M/curriculum sonuçları farklı deney bütçesi/sürümü; buraya doğrudan karşılaştırma olarak taşınamaz.
5. Bazı önceki C4–C7 arıza teşhisleri rapora bilgi verir; **C9/C10 bağımsız testlerini değiştirmez**.
