# C11 — Bağımsız rastgele topolojiler ve kontrollü öğrenme hızı karşılaştırması

## Amaç

C9/C10'daki Random sonuçları sadece **bir** yeniden bağlanmış grafa (`graph_seed=42`) ait. Bu graf tesadüfen kolay veya zor öğreniliyor olabilir. C11'de graf seed'ini **eğitim seed'inden ayrı bir deney faktörü** yapıyoruz.

## Önceden dondurulacak protokol (öneri)

- FlyWire: `output/flywire_graph.json` (aynı gerçek alt graf).
- Random: **3 farklı grafik seed'i** `101`, `102`, `103`. Her graf aynı nöron/kenar sayısını, nöron başına in/out derecelerini ve önceden belgelendiği şekilde sinaps işaret/güç özelliklerini korur.
- RL eğitim seed'leri **51, 52, 53**; her Random graf için üç RL seed. FlyWire için de aynı üç RL seed. Toplam **12** yeni 300k eğitim (3 FlyWire + 9 Random).
- PPO, motor readout, reward, L0, 22→2 gözlem/aksiyon, `n_steps=512`, `batch_size=64`, `n_epochs=5`, `lr=3e-4`, `graph_steps=3` aynı.
- Checkpoint: 100k, 200k, 300k; aynı çağrı/kaydetme biçimi.
- **Yeni doğrulama başlangıçları:** `30000–30099` (100 bölüm). Bu sette seçim dondurulacak.
- **Yeni, dokunulmamış test başlangıçları:** `200000–200199` (200 bölüm). Bu set, seçim tamamlanana kadar denenmeyecek.
- 2026 C10 test seed aralığı `100000–100199` artık geliştirme amacıyla kullanılmamalı.

## Önce üret ve doğrula

`C Konektom RL` klasöründen:

```bash
for GSEED in 101 102 103; do
  python src/make_random_control.py \
    --graph output/flywire_graph.json \
    --out "output/random_controls/graph_s${GSEED}.json" \
    --seed "$GSEED"
done
```

Her Random graf için şu özellikleri orijinalle sayısal olarak karşılaştır: nöron/kenar sayısı, in/out derece vektörleri, self-loop/duplicate olmaması, artı/eksi işaret ve sinaps sayısı dağılımı. Başlangıç grafiklerinin **birbirinden farklı** olduğunu da doğrula. Değerlendirme ve veri toplama için graf seed'i ile RL seed'i ayrı kolonlarda saklanmalı.

## Eğitim örneği

```bash
python c8_train_checkpoints.py \
  --graph output/random_controls/graph_s101.json \
  --seed 51 --timesteps 300000 --n-steps 512 \
  --run-name c11_random_g101_s51_300k
```

FlyWire karşılığı:

```bash
python c8_train_checkpoints.py \
  --graph output/flywire_graph.json \
  --seed 51 --timesteps 300000 --n-steps 512 \
  --run-name c11_flywire_s51_300k
```

İsim çakışması olmasın; dolu run klasörleri üzerine yazılmasın.

## Beklenen çıktı/analiz

1. Her graf×RL seed×checkpoint için `success_rate`, `collision_rate`, `timeout_rate`, `mean_final_dist_m`, `mean_final_angle_deg`, `mean_return` kaydı.
2. **Sabit bütçede** 100k/200k/300k başarı eğrisi, ortalama ve seed'ler arası varyasyon; erken öğrenme hipotezi.
3. **Doğrulamayla seçilmiş** checkpoint'in sabitlenmiş bağımsız test başarısı. Testte yeniden seçim YOK.
4. Graf seed'i ve RL seed'i ayrılarak varyans/kısıtların yorumlanması; aynı bölümlerde 200 değerlendirme, 200 bağımsız model olarak sayılmaz.
5. B'nin standart MLP PPO modeli aynı sürüm ortam, kontrol bütçesi ve değerlendirme üzerinden ayrıca koşturulmalı.

## Olası sonuçlar

- FlyWire çoğu Random graf karşısında **erken** avantajlıysa, topolojiye bağlı örnek verimliliği hipotezi güçlenir.
- Random graf sonuçları birbirinden çok farklıysa, tek grafa dayalı C9/C10 karşılaştırması temsilî değildir.
- Son başarı benzerse, topolojinin erken öğrenmeye etkisi ve nihai başarı ayrı raporlanır.

Bu bir **plan**dır; C11 deneylerinin sonuçları henüz mevcut değildir.
