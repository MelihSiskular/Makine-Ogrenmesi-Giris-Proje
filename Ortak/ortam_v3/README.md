# Ortak: Ortam v3 (giriş kapısı, ağaçlar, 9 seviye)

Tüm yöntemler (A, B, ...) için ortak klasör. Sunum görselleri: `../gorseller/`.

- `scene.py`: kapalı otopark yerine doğu duvarında **giriş kapısı** + dışarıda erişim yolu (beton bariyerli, sonu çalı duvarı), P tabelası, bariyer, kulübe, çevrede ağaçlar. Ağaçlar/kulübe/tabela yalnızca görsel; yolun bariyerleri ve çalı duvarı çarpışmalıdır. Kapıdan görünen alan sensörlere de yansır (kapı hizasında ışınlar artık ~26 m'ye kadar gidebilir).
- `curriculum.py`: 9 seviye. Yeni son seviye **L5_arrive_from_outside (indeks 8)**: araç dışarıdaki yolda doğar, kapıdan girer, 3 park araçlı neredeyse boş otoparkta rastgele slota park eder (`max_steps=600`).
- Duvarsız görünüm: `ParkingScene(visible_walls=False)` veya ortam değişkeni `PARK_HIDE_WALLS=1` (PowerShell: `$env:PARK_HIDE_WALLS="1"`). Yalnızca çizimi kaldırır; çarpışma ve ışın sensörü aynı kalır (300 rastgele konumda doğrulandı: ışın farkı 0, çarpışma farkı 0). Varsayılan: duvarlar görünür.
- `parking_env.py`: `set_level_mix(level, p_current=0.6)` ile karışık seviye örnekleme (unutmayı önler); `set_level()` bunu kapatır. Ayrıca 3 değişiklik (`ENTRY_START_X` import, `start_outside` doğuş dalı, seviye başına `max_steps`). `env/` altına kopyala.
- `sunum_render.py` + `carmesh.py`: sunum görselleri (eğitimi etkilemez).

Kurulum (eğitim reposu kökünde): `scene.py`, `curriculum.py`, `parking_env.py` -> `env/`; `sunum_render.py`, `carmesh.py` -> kök.

UYARI: Geometri değiştiği için eski sonuçlar kapalı otoparka (v1/v2) aittir; v3 ile yeniden eğitim/değerlendirme gerekir.
Seviye indeksleri v2 ile aynı (0-7), yeni seviye 8.
