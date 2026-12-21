# Sinek Sürücü — C: FlyWire Connectome RL

**Durum:** C1–C10 deneyleri tamamlandı; C11 çoklu rastgele grafik kontrolü planlanıyor.

Bu klasör, gerçek meyve sineği (FlyWire Codex FAFB v783) sinir bağlantılarından üretilen seyrek bir **aktör** ağını, ortak PyBullet/Gymnasium park simülasyonunda **PPO** ile eğitir. Araştırma sorumuz: *Biyolojik bağlantı topolojisi, eşleştirilmiş rastgele bağlantı düzenlerine ve standart öğrenme mimarilerine kıyasla örnek verimliliğini veya park performansını değiştiriyor mu?*

## Mimari

- 22 boyutlu gözlem (16 ışın mesafesi + 6 araç/hedef özelliği), iki boyutlu eylem (direksiyon, gaz/fren).
- 256 nöron, 4.043 yönlü sinaptik bağlantı; FlyWire verisinden seçilmiş **budanmış bir alt grafik** — sinek beyninin tamamı değil.
- 10 motor nöron (`DNa01`, `DNa02`, `DNp09`, `MDN`); gözlem doğrudan motor nöronlarına verilmez.
- Biyolojik grafın yön ve işaretleri sabittir; pozitif sinaptik büyüklükler, girdi dönüşümü ve **motor gain/bias** öğrenilir.
- Motor nöron ortalamaları direksiyon/gaz için Gaussian PPO eylem **ortalamalarını** üretir; PPO ayrıca eylem standart sapmasını öğrenir.
- Critic, biyolojik aktörden **ayrı bir MLP** ağdır. Graf içindeki 3 yayılım adımı, zaman içinde taşınan recurrent duruma eşdeğer değildir.
- Kontrol: aynı nöronlar, aynı bağlantı sayısı ve nöron başına giriş/çıkış derece sayıları korunarak yönlü kenar takasıyla yeniden bağlanmış **Random** grafik. Bu kontrol B yöntemindeki standart MLP ile aynı değildir.

## Kurulum

Repo kökünde `Ortak/ortam_v3` klasörü olmalıdır. `C Konektom RL` klasöründe sanal ortam kullanın:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Apple Silicon:** standart PyBullet derlemesi sorun çıkarırsa proje testlerindeki `pybullet-arm64==3.2.8` kurulumu kullanılmıştır. Platforma göre `pybullet`/`pybullet-arm64` kurulumunu ayrı yönetin; aynı bağımlılığı iki dağıtımdan birlikte kurmayın.

## Veriyi oluşturma (yeniden üretilebilir adımlar)

```bash
python src/download_data.py --out data/flywire
python src/build_connectome.py --data data/flywire --out output/flywire_graph.json --max-neurons 256
python src/make_random_control.py --graph output/flywire_graph.json --out output/flywire_random_control.json --seed 42
python demo/check_real_graph.py
python demo/check_c5_readout.py
```

FlyWire'dan indirilen büyük `CSV.gz` dosyaları Git'e eklenmez. Küçük, türetilmiş grafik JSON'larını repoya eklemeden önce veri kaynağı kullanım koşullarını gözden geçirin. Graf JSON'ları bulunmazsa yukarıdaki komutlarla üretin.

## Eğitim

**Kısa test:**

```bash
python train_c_ppo.py --graph output/flywire_graph.json --level 0 --timesteps 512 --n-steps 128 --run-name c_smoke
```

**C8/C9: bağımsız başlangıçtan 300k PPO + periyodik checkpoint:**

```bash
python c8_train_checkpoints.py --graph output/flywire_graph.json --level 0 --seed 43 --timesteps 300000 --n-steps 512 --run-name c8_flywire_s43_300k
python c8_train_checkpoints.py --graph output/flywire_random_control.json --level 0 --seed 43 --timesteps 300000 --n-steps 512 --run-name c8_random_s43_300k
```

Checkpoint'ler `output/ppo_runs/<run>/checkpoints/` altında; final model `output/ppo_runs/<run>/model.zip` altında bulunur. Bu çalışmalar **önceki checkpoint'ten devam etmez**; her koşul sıfırdan eğitilir. Aynı isimli run klasörü doluysa başka isim kullanın.

## Değerlendirme

```bash
python evaluate_c_ppo.py --model output/ppo_runs/c8_flywire_s43_300k/checkpoints/model_200000_steps.zip --episodes 50 --level 0 --seed-start 20000
```

C9 doğrulama: eğitim seed'leri **43–47**, checkpoint'ler yaklaşık **100k/200k/300k**, her model için aynı **50** park senaryosu (`20000–20049`). C10: aynı doğrulama sonuçlarıyla *dondurulan en iyi checkpoint* seçimi; daha önce kullanılmamış **200** park başlangıcı (`100000–100199`).

`c10_final_test.py` geçmiş deneyin **sabitlenmiş seçimlerini** taşır ve yalnızca kayıtlı checkpoint'ler yerelde varsa çalışır. Bu test seed'leri yeni C11 hiperparametre/model seçimi için tekrar kullanılmamalıdır.

## Ölçülmüş sonuçlar — C10 bağımsız test

| Metrik | FlyWire | Random (tek yeniden bağlanmış grafik) |
|---|---:|---:|
| Eğitim seed sayısı | 5 | 5 |
| Ortalama park başarısı | %28,4 | %32,0 |
| Seed'ler arası örneklem standart sapması | 10,66 puan | 5,18 puan |
| Çarpışma oranı | %0,0 | %0,5 |
| Ortalama final konum hatası | 0,888 m | 0,848 m |

**Yorum:** Her iki ağda da öğrenilmiş park davranışı görülmüştür. FlyWire C9'da 100k ve 200k sabit bütçelerinde daha yüksek ortalama başarı göstermiş, C10'daki seçilmiş checkpoint'lerin bağımsız testinde Random az farkla öne geçmiştir. **Biyolojik ağın genel üstünlüğü gösterilmemiştir.** Aynı Random grafı tüm eğitimlerde kullanıldığından, graf örneklemi belirsizliği ayrıca test edilmelidir.

## Nerede ne var?

- `src/`: veri indirimi, alt graf üretimi, random kenar takası, PyTorch bağlantı modeli, PPO policy.
- `train_c_ppo.py`, `evaluate_c_ppo.py`: standart eğitim / test arayüzü.
- `c8_train_checkpoints.py`: PPO eğitimi ve ara checkpoint'ler.
- `c10_final_test.py`: C10 için dondurulmuş en iyi-checkpoint seçimi ve bağımsız test.
- `demo/`: sentetik / gerçek grafik doğrulamaları.
- `results/`: C9–C10 özetleri (model checkpoint'leri değil).
- `docs/METHOD.md`, `docs/EXPERIMENTS.md`, `docs/C11_PLAN.md`: yöntem, deney geçmişi ve gelecek çalışma.

## Atıflar ve sınırlar

- FlyWire Codex FAFB v783 kaynak verisi: <https://codex.flywire.ai/>
- Dorkenwald et al. (2024), *Neuronal wiring diagram of an adult brain*, Nature, DOI: 10.1038/s41586-024-07558-y.
- Schlegel et al. (2024), *Whole-brain annotation and multi-connectome cell typing of Drosophila*, Nature, DOI: 10.1038/s41586-024-07686-5.

Bu alt ağ davranışsal veya biyolojik olarak doğrulanmış bir 'sinek sürüş politikası' değildir. Motor eşlemesi mühendislik tasarımıdır; işaretler veri tipinden türetilen varsayımlardır. Çalışma simülasyon tabanlı bir araştırma prototipidir.
