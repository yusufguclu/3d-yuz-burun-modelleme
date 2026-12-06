# assets

Adım 0 dosyaları: herkesin başladığı ortak FLAME şablonu ve eşlemeler. Hepsi FLAME 2023 Open topolojisinde (5023 köşe, 9976 üçgen); birim metre; Y yukarı, Z ileri (yüzün baktığı yön), +X kişinin solu.

| Dosya | Kim kullanır | İçerik |
| --- | --- | --- |
| `flame_base.glb` | C (görüntüleyici), B | Ortalama kafa (β, ifade, poz = 0), UV'li (`TEXCOORD_0`), düz ten rengi malzeme. UV dikişlerinde köşe çoğaltılmış: 6384 GLB köşesi. Her GLB köşesinin FLAME köşe numarası `_FLAME_INDEX` özniteliğinde (Three.js: `geometry.attributes._flame_index`) |
| `flame_base.obj` | B, kontrol | Aynı model; `v` = 5023 FLAME köşesi (numaralar FLAME ile aynı), `vt` ayrı, yüzler `v/vt/vn` |
| `flame_uv.json` | B (doku önbelleği) | `vt` (6384×2, köken sol alt), `ft` (9976×3, FLAME yüz sırasında), `glb_to_flame` (GLB köşesi → FLAME köşesi) |
| `nose_mask.json` | A, B, C | Burun köşeleri (379), kenarda 0'a inen ağırlık (`weights`, 6 mm geçiş), ayna eşi (`mirror`, x → −x), burun ucu köşesi |
| `landmark_mapping.json` | A, D | MediaPipe nokta id → FLAME üçgeni + barisentrik. 202 nokta (105 resmi + 97 burun), 110'u burunda (`is_nose`) |

## UV düzeni

`--uv hybrid`: yüz (burun dahil, `face` maskesi) **tek ada**, LSCM ile açılır; atlasın %50'si, doğrusal yoğunluk kafanın geri kalanının 3 katı. Kafanın geri kalanı (kafa derisi, kulaklar, boyun, göz küreleri, burun deliği içi) xatlas. Atlas 2048 px, 8 px boşluk. Yüz adası dik: alın üstte, u kişinin soluna doğru artar.

2048 atlasta texel yoğunluğu (texel/mm, medyan): yüz 6,8, dış burun 4,9, kafanın geri kalanı 2,5. LSCM ağız köşelerinde 2 küçük üçgeni ters çeviriyor (etkisi ihmal edilebilir).

## Yeniden üretme

FLAME dosyaları `assets/flame/` altında olmalı (repoya girmez). Kanonik yüz ağı `assets/mediapipe/canonical_face_model.obj` ([MediaPipe](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj), Apache-2.0; repoya girmez).

```
python backend/tools/export_flame_base.py --uv hybrid
python backend/tools/make_nose_mask.py
python backend/tools/make_landmark_mapping.py
```

## Lisans ve atıf

Model, [FLAME 2023 Open](https://flame.is.tue.mpg.de/) (Max Planck Institute for Intelligent Systems) şablonundan türetildi; lisansı [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Değişiklik: `v_template` ortalama şablonu geometrisine dokunulmadan OBJ ve GLB biçimine çevrildi, köşe normalleri ve kendi UV açılımımız eklendi.

`nose_mask.json` "FLAME Vertex Masks" (FLAME_masks.pkl) dosyasından, `landmark_mapping.json` "FLAME Mediapipe Landmark Embedding" dosyasından ve MediaPipe kanonik yüz ağından (Apache-2.0) türetildi.

**Lisans notu (rapor 10.3):** `FLAME 2023 Open` (`flame2023_Open.pkl`) açık `CC-BY-4.0` lisanslıdır; ancak indirme portalındaki yardımcı **Vertex Masks** (`FLAME_masks.pkl`) ve **Mediapipe Landmark Embedding** (`mediapipe_landmark_embedding.npz`) dosyaları ayrı bir `CC-BY-4.0` beyanı taşımadığından **FLAME Ticari Olmayan Araştırma Lisansı (Non-Commercial Research)** kapsamında **ticari olmayan** bileşenler olarak işaretlenmiştir. Ticari kullanımda burun maskesi geometriden, eşleme yalnız `MediaPipe` (`Apache-2.0`) kanonik ağ bükmesiyle yeniden üretilmelidir.

T. Li, T. Bolkart, M. J. Black, H. Li, J. Romero. *Learning a model of facial shape and expression from 4D scans.* ACM Transactions on Graphics (SIGGRAPH Asia), 2017.
