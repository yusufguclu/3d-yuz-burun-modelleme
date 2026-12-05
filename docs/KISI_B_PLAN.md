# Kişi B (Yasin) — Doku ve Dışa Aktarma Planı

- **Branch:** `feat/texture-export`
- **Ana Referans:** [PLAN.md](../PLAN.md) (Bölüm 1, 4, 7, 11, 13)
- **Hedef Kriterler:** **A2 (Ten dokusu — 8 puan)**, **Hız Bonusu (+20 puan, D ile birlikte)** ve Test Günü Operatörlüğü

---

## 0. Ortak Sözleşme (Diğer Modüllerle Arayüz)

- **A'dan (Tuna — Geometri) Gelenler:**
  - Kişiye özel 5.023 köşeli FLAME mesh'i (metre birimi; `Y` yukarı, `Z` ileri, `+X` kişinin solu, `-X` kişinin sağı).
  - Görünüm başına kamera parametreleri (`R`, `t`, `f`) ve yeniden izdüşüm hatası (kötü görünümü dokudan çıkarmak için).
- **D'den (Yusuf — Girdi / API) Gelenler:**
  - EXIF düzeltilmiş doğrulanmış fotoğraflar (`front`, `right_45`, `left_45`, varsa `±90°`) + seçilmiş yan video kareleri.
  - MediaPipe segmentasyon (kişi / saç) maskeleri.
- **C'ye (Ayberk — Ön Yüz) Giden Çıktılar (`outputs/<id>/`):**
  - `model.glb`: Doku gömülü (JPEG), metre birimi, `roughnessFactor = 0.85`, `metallicFactor = 0.0`.
  - `model.obj`, `model.mtl`, `texture.png`: Ham üçlü çıktı.
  - `model.json`: Bölünmemiş FLAME köşe numaralarından (`assets/flame_anchors.json` ile uyumlu) hesaplanan çapa koordinatları, kamera matrisleri ve aşama süreleri.
  - > **Kritik kural:** GLB, UV dikişlerinde köşeleri çoğaltır. Çapa noktaları GLB köşe indeksinden değil, her zaman bölünmemiş 5.023'lük FLAME köşe indeksinden hesaplanıp koordinat olarak `model.json`'a yazılır.

---

## 1. Kurulum ve İlk 2 Saat (15:00–17:00 → G0)

- [x] `feat/texture-export` branch'ini aç ve `Python 3.11.9` + CUDA ortamını doğrula.
- [x] `.venv` sanal ortamını kur ve çekirdek paketleri doğrula (`mediapipe 1.3.0`, `opencv-contrib-python 5.1.0` — *not: `opencv-python` kaldırıldı çünkü `mediapipe` zaten `opencv-contrib-python` getirip aynı `cv2`'yi kullanıyor*, `numpy 2.4.6`, `scipy 1.17.1`, `fastapi 0.165.2`, `uvicorn 0.55.0`, `open3d 0.20.0`, `trimesh 5.2.2`, `pillow 13.0.0`, `pillow-heif 1.9.0`, `imageio-ffmpeg 0.8.2`, `xatlas 0.0.11`, `python-multipart`).
- [ ] `torch` (CUDA `cu124`, 2.5 GB — Tuna'nın Geometri entegrasyonu için gerekli; Doku/Export için bloklayıcı değil).
- [x] MediaPipe modellerini indir (yerel önbellek / repoya sokmadan — *not: `mediapipe 1.3.0`'da `mp.solutions` yok, yalnızca `mediapipe.tasks.python.vision.FaceLandmarker` ve `ImageSegmenter` kullanılır*):
  - `face_landmarker.task` (`backend/models/face_landmarker.task`)
  - `selfie_multiclass_256x256.tflite` (`backend/models/selfie_multiclass_256x256.tflite`)
- [x] **UV Şablonu Doğrulaması:** `assets/flame_uv.json` sözleşmesi (`vt`, `ft`, `glb_to_flame`, `5.189` UV köşesi) B'nin 4 adalı dikişsiz harmonik UV'si + ön yüz piksel yoğunlaştırması (`front_face_uv_area = 0.109`) ile güncellendi; `assets/flame_base.glb` (`_FLAME_INDEX` dahil) ve `assets/flame_base.obj` buna eşitlendi, `uv_cache.py` doğrudan `assets/flame_uv.json` okuyor.
- [x] **UV Rasterleştirme Önbelleği (`backend/pipeline/uv_cache.py`):** `2048×2048` için `texel → (üçgen indeksi, barisentrik ağırlıklar)` önbelleği (`2.730.356` texel) hazır.
- [x] **GLB Yazıcı (`backend/pipeline/export.py`):**
  - `trimesh` (`process=False`) ile gömülü JPEG dokulu (`404 KB`), metre birimli, `roughness=0.85`, `metallic=0.0` olarak `model.glb` + `model.obj/.mtl/texture.png` + `model.json` üretiliyor (`0.28 sn`).
  - UV `V`-ekseni uyumu doğrulandı (`max_err = 0.00e+00`).
- [x] **İlk Doku Denemesi:** Şablon mesh (`assets/flame_base.obj`) + `data/yuz-A` fotoğrafları + `cv2.solvePnP` ile çok açılı doku üretildi (`reproj_err = 6.2–8.5 px`, kapsama `%55.3`, toplam süre `5.86 sn`, kulak/faul korumalı 3-numara saçlı deri + pull-push boşluk doldurma).

---

## 2. Faz 1 — Uçtan Uca İskelet (17:00–19:30 → G1, v0.1)

- [x] **Çok Açılı Doku (`backend/pipeline/texture.py`):** `bake_texture(views, geometry, ctx)` giriş noktası eklendi; `geometry.cameras` öncelikli (`width/height` çözünürlük ölçeklemeli), kamera yoksa `qc["f35"]` + `solvePnP` yedekli, video `frame` (`roles` içinde `"texture"`) ve `safe_mode` destekli.
- [x] **Tam Çıktı Paketi (`outputs/<id>/`):** `model.glb`, `model.obj` + `model.mtl` + `texture.png` ve `model.json` üretiliyor.
- [x] **Entegrasyon:** `runner.py` / `context.py` veri sözleşmesi testi (`test_runner_texture_integration.py`) geçti; sıra gerçek `A` (`fit.py`) + `D` (`app.py`) uçtan uca testinde.

---

## 3. Faz 2 — Kaliteli, Dikişsiz Doku (20:00–01:00 → G2, v0.5)

- [ ] **Görünürlük & Maske Ağırlıklı İzdüşüm:**
  - Kişiye özgü `fitted_head` texel konumu ve normali → her görünüme perspektif izdüşüm.
  - Görünürlük testi (`Open3D RaycastingScene` veya hızlı Z-buffer — burnun arkasındaki yanağa burun basılmasın).
  - Toplam ağırlık: `görünür × kişi_maskesi × max(0, n·v)³ × yüz_ortasında_ön_görünüm_önceliği`.
- [ ] **Pozlama Eşitleme:** Her yan görünüm için ön görünüme göre ortak texel'ler üzerinden kanal kazancı (exposure/color gain) eşitlemesi yap.
- [ ] **Çok Bantlı Harmanlama (Multi-Band Blending):** `2048×2048` UV üzerinde **5 seviyeli Laplace piramidi** ile görünümleri birleştir; dikiş izi kalmasın.
- [ ] **Boşluk Doldurma & Gözler:**
  - Görülmeyen kafa derisi alanlarını saç rengiyle, yüz/boyun boşluklarını ortalama ten rengiyle yumuşak doldur.
  - UV adası kenarlarını `8 px` genişlet (dilation — kenarlarda siyah çizgi/sızma çıkmasın).
  - Göz kürelerini yalnızca ön görünümden al.
- [ ] **Video Kareleri:** D'nin seçtiği yan kareleri yanak ve kulak önü bölgeleri için ek doku kaynağı olarak ekle.

---

## 4. Faz 3 — Hız, Sağlamlık ve Test Günü Hazırlığı (01:00–06:00 → G3, v0.9)

- [ ] **Hız Optimizasyonu (< 4 sn Doku + GLB):**
  - Görünüm başına iş parçacığı / vektörize NumPy/PyTorch işlemleri, `2048 px` doku.
  - Sunucu açılışında UV önbelleği ve modellerin ısınma (warmup) çalıştırması.
  - Toplam uçtan uca süre GPU'lu makinede **20 sn altı**, CPU'da **40 sn altı** olmalı.
- [ ] **Kötü Görünümü Otomatik Çıkarma:** A'nın verdiği görünüm başına yeniden izdüşüm hatası eşiği aşarsa o görünümü dokuya katma.
- [ ] **4+ Kişide Uçtan Uca Test:** Dikiş, çift kenar (hayalet) ve renk sıçraması olmadığını doğrula.

---

## Dikkat Edilecek Tuzaklar

- **Kişi maskesi şart:** Kullanılmazsa arka plan duvar rengi burun ucuna/yanak kenarına boyanır.
- **Plastik parlama:** Fotoğraf ışığı zaten dokuda gömülü; materyalde `roughness = 0.85`, `metallic = 0.0` tutulmalı.
- **Renk uzayı:** Üçüncü parti görüntüleyicide/Three.js'te soluk görünmemesi için `texture.png` ve GLB `baseColorTexture` sRGB olmalı.
- **Gizlilik:** Hiçbir yüz fotoğrafı, video veya üretilen `.glb`/`.obj` repoya (`git`) eklenmez.
