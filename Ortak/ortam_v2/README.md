# Ortak: Ortam v2 (görünüm + 8 seviye)

Tüm yöntemler (A, B, ...) için ortak klasör. Sunum görselleri: `../gorseller/`.

- `scene.py`: yeni görünüm (çim, kaldırım, orta çizgi, renk paleti, hedef çerçevesi). Yalnızca görsel; ışın sensörü ve çarpışma sonuçları eskisiyle birebir aynı (1000 rastgele konumda doğrulandı).
- `curriculum.py`: 8 seviye (L0, L1a, L1b, L1, L2a, L2b, L3, L4). Araç sayıları 2 -> 4 -> 7 -> 10.
- `sunum_render.py` + `carmesh.py`: sunum için gölgeli, modern 3D görüntü üretir (eğitimi etkilemez).

Kullanım (eğitim reposunun kök klasöründe): `scene.py` ve `curriculum.py` dosyalarını `env/` altına koy,
`sunum_render.py` ve `carmesh.py` dosyalarını kök klasöre koy, sonra `python sunum_render.py gorseller`.
Gerekenler: pybullet, numpy, opencv-python.

Seviye indeksleri değişti: eski L1 artık indeks 3, eski L3 indeks 6.
