# Sinek Sürücü — C yöntemini ortak projeye bağlama planı

## Gerçek durum
Bu klasör ilk commit'e uygun araştırma çekirdeğidir. PyTorch graph modeli + sentetik test çalışır. Gerçek FlyWire verileri, SAC/HER/PPO eğitimi ve park sonucu HENÜZ yoktur.

## A / B / Ortak klasörleri ile sözleşme
Arkadaşlarınızın kodu mevcut olduğundan ilk iş bu bilgileri B/Ortak kodundan çıkarmak:
1. Ortam fabrikası: `make_env(config, seed)` hangi modülde? `parking-v0` mü özel ortam mı?
2. Observation: `Dict[observation, achieved_goal, desired_goal]` mı? Tüm anahtarların shape, dtype, normalizasyonu, sırası.
3. Action: tam sıra (`steering`, `throttle`), aralıklar (`[-1,1]`), negatif gaz=geri mi?
4. Reward `compute_reward` ve `is_success`, `terminated/truncated` tanımı; B'nin kullandığı senaryo adları.
5. SAC policy kwargs, replay buffer, seed, train/test episode listeleri ve eğitim bütçesi.
6. B aktörün özellik çıkarıcısı, policy head ve critic kod yolu.

## Mimari ince nokta
SAC Gaussian actor iki bileşene ihtiyaç duyar: ortalama (`mu`) ve log standart sapma (`log_std`); bunlar action dağılımını tanımlar. `FlyGraphPolicy` şu anda `tanh` ile doğrudan iki eylem üretir; bu araştırma çekirdeği henüz doğrudan SAC actor yerine konulamaz.
SAC için önce grafın latent nöral temsilini döndüren bir `FlyGraphEncoder` ayrılmalı; ardından SAC'in aktör `mu`, `log_std` başlıklarına yalnız bu temsil verilmelidir. B ve C critic mimarisi ve diğer tüm hiperparametreler aynı kalmalıdır. `BaseFeaturesExtractor` kullanımı yanlış yapılırsa critic de değişebilir; bunun için B kodundan sonra entegrasyonu gerçekleştirin.

## Başlangıç kontrolü
`python demo/smoke_test.py` sentetik bağlantı grafiğinde forward/backprop + rastgele bağlantılı kontrol testidir. GERÇEK BİYOLOJİK VERİ DEĞİLDİR.

## İlk iki gerçek veri kilometre taşı
**M1:** Aynı resmi FlyWire sürümünden 3 csv.gz dosyasını indir, nöron isimlerini doğrula, nöron ve kenar sayısını say. `find_motor_cells` tüm grupları bulmazsa kod adlarını otomatik değiştirmeyin; veri setindeki isimleri inceleyin.
**M2:** M1 ağını ve derecesi korunmuş random control ağını doğrula (N/E, yön, işaret, seed), grafın küçük batch için PyTorch gradient testi.

## Adil kıyas
B vs C vs random: aynı gözlem, reward, train/test seed listeleri, SAC/HER, kritik ağ, toplam çevre adımı; kapasite farkları raporlanmalı. `N/E` eşitliği tam parametre ve hesap maliyeti eşitliği garantilemez. Çoklu seed ile %95 GA ve öğrenme eğrisi.

## D yöntemi
Orijinal DOCX künyesinde sinek gövdesiyle araç kontrolü ayrıca D uzatılmış hedefi olarak yer alıyor. 24 Kasım sunumu A/B/C'ye odaklanıyor. Önce C öğrenen policy sonra D gövde entegrasyonu.
