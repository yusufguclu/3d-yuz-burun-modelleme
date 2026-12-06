# Fotoğraftan 3D Burun Simülasyonu

**Takım:** `Zordoru` — Tuna Parlak, Yusuf Güçlü, Yasin Durak, Ayberk Alkan

Ön (`0°`), sağ çapraz (`+45°`) ve sol çapraz (`-45°`) fotoğraflardan (isteğe bağlı olarak `±90°` profil, alt açı ve kısa video ile) kişiye özgü dokulu 3D kafa üreten ve burun üzerinde milimetrik düzenleme ile öncesi/sonrası karşılaştırması sunan yerel web uygulaması.

---

## Mimari

1. **Girdi, Kalite Kontrolü ve Kare Seçimi** ([backend/app.py](backend/app.py), `backend/pipeline/{io,qc,landmarks,pose,runner}.py`)
   - `HEIC`, `JPG`, `PNG` ve `MP4`/`MOV` formatlarını okur; EXIF yönünü düzeltir.
   - `MediaPipe Face Landmarker` (`478` 3B nokta, iris ve kafa pozu) ile `Pose Landmarker` (profil yan doğrulaması) kullanarak açı/yuva (`front`, `right_45`, `left_45`, `right_90`, `left_90`, `bottom`) ataması ve kalite kontrolü yapar.
   - Videolarda saniyede `3` kare taranarak açı kovalarındaki en keskin kareler seçilir ve seçilen kareler `2160 px` uzun kenara kadar orijinal çözünürlükte çıkarılır. Yalnızca video verildiğinde ön ve yan kareler doku ile göz kapağı oturtmaya dahil edilir.
2. **Kişiye Özgü 3D Kafa ve Burun İnce Ayarı** (`backend/pipeline/{fit,fitting,scale,silhouette,nose,nose_modes,nose_contour,nose_edges,nose_free}.py`)
   - Sabit topolojili **FLAME 2023 Open** (`5023` köşe, `9976` üçgen) şablonuna çok açılı perspektif oturtma, göz/iris tabanlı IPD ölçümü (varsayılan `BURUN_SCALE=flame` ortalama kafa ölçeği korunur) ve göz kapağı oturtma uygular.
   - Burna özel PCA şekil modları, profil silueti + burun altı ışınları ve `±45°` kenar konturları üzerinde Laplace-düzgünleştirilmiş serbest burun düzeltmesi (`nose_free`) çalıştırır.
3. **Çoklu Görünüm UV Doku ve Dışa Aktarma** (`backend/pipeline/{texture,nostrils,ears,export}.py`)
   - `2048×2048` hibrit `LSCM` + `xatlas` UV haritasına kamera görünürlüğü ve `selfie_multiclass_256x256.tflite` segmentasyon maskesi ağırlıklı izdüşüm, CUDA hızlandırmalı Jacobi harmonik yama tamamlama, burun deliği/kulak/çene altı tamamlama uygular.
   - Çıktılar: dokulu `model.glb`, `model.json` ve `OBJ + MTL + PNG`.
4. **3D Web Arayüzü** (`frontend/`)
   - `Three.js`, `Vite`, `Tailwind CSS`, `Alpine.js`, `jsPDF`.
   - `12` burun düzenleme aracı (`6` temel + `6` ek, `mm`/derece ölçekli, araç seçimine göre otomatik kamera açısı), `6` standart görünüm (`ön`, `±45°`, `±90°`, `alt`), yan yana ve kaydırmalı (perde) karşılaştırma, ölçüm çizgileri, `mm` fark haritası, geri al/sıfırla, tek sayfa PNG/PDF pafta ve yüklü modeller arşivi (`workspace/saved/`).

Ayrıntılı arka uç API notları [backend/README.md](backend/README.md), UV/şablon üretim adımları [assets/README.md](assets/README.md) içindedir.

---

## Donanım ve Çalışma Süresi

- **Test ve üretim donanımı:** NVIDIA GeForce RTX 3050 Laptop GPU (`4 GB VRAM`, CUDA `12.8`, `PyTorch 2.11.0+cu128`), Intel Core i5-12500H (`16` mantıksal çekirdek), `16 GB RAM`, Windows 11, Python `3.11.9`.
- **Çalışma süresi:** RTX 3050 üzerinde uçtan uca üretim yaklaşık **25–42 sn** sürer. Sürenin ana kısmı `texture` (~12–15 sn) ve `geometry / nose` (~6–15 sn) adımlarında harcanır. `backend/requirements-cpu.txt` ile yalnızca CPU üzerinde de çalışır.

---

## Kurulum ve Çalıştırma

### Önkoşullar

- Python `3.11`
- Node.js ve `npm`
- Yalnızca ilk kurulumda paket ve model ağırlıklarını indirmek için internet bağlantısı gerekir; çalışma sırasında ağ kullanılmaz.

### 1. Python Ortamı

```powershell
py -3.11 -m venv .venv

# CUDA 12.8 (RTX 3050)
.\.venv\Scripts\python -m pip install -r backend/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128

# Yalnızca CPU ortamı için:
# .\.venv\Scripts\python -m pip install -r backend/requirements-cpu.txt
```

### 2. Model Dosyaları

MediaPipe ağırlıklarını (`face_landmarker.task`, `pose_landmarker_full.task`, `selfie_multiclass_256x256.tflite`) `backend/models/` altına indirin:

```powershell
.\.venv\Scripts\python backend/scripts/download_models.py
```

[FLAME 2023 Open](https://flame.is.tue.mpg.de/) üzerinden indirilen `flame2023_Open.pkl` dosyasını `assets/flame/` dizinine yerleştirin. Türetilmiş şablon ve eşleme dosyaları (`assets/flame_base.glb`, `assets/flame_base.obj`, `assets/flame_uv.json`, `assets/nose_mask.json`, `assets/landmark_mapping.json`) repoda hazırdır.

### 3. Ön Yüz Derleme ve Başlatma

```powershell
npm --prefix frontend install
npm --prefix frontend run build
.\.venv\Scripts\python backend/app.py
```

- **Arayüz:** <http://127.0.0.1:8000/>
- **Sağlık kontrolü:** <http://127.0.0.1:8000/api/health>

---

## Modeller, Kütüphaneler ve Lisanslar

Ücretli veya kapalı 3D rekonstrüksiyon API'si kullanılmamıştır.

### Ticari Kullanım ve Copyleft Notları

| Bileşen | Kullanım | Lisans Durumu | Not |
| --- | --- | --- | --- |
| **FLAME Vertex Masks (`FLAME_masks.pkl`) & MediaPipe Landmark Embedding (`mediapipe_landmark_embedding.npz`)** | `assets/nose_mask.json` ve `assets/landmark_mapping.json` türetimi | **FLAME Ticari Olmayan Araştırma Lisansı** (Ticari kullanım: **Hayır**) | `FLAME 2023 Open` (`CC-BY-4.0`) dışında kalan MPI-IS yardımcı dosyaları standart FLAME akademik araştırma lisansına tabidir (`assets/README.md`). Ticari kullanımda burun maskesi geometriden, nokta eşlemesi `MediaPipe` (`Apache-2.0`) kanonik ağ bükmesinden yeniden üretilmelidir. |
| **`ffmpeg` (`imageio-ffmpeg` içindeki ikili)** | Video kare çözme | **LGPL / GPL** (Python paketi `BSD-2-Clause`) | Dağıtımda gömülü `ffmpeg` ikilisinin LGPL/GPL koşulları geçerlidir. |
| **`libheif` (`pillow_heif` alttaki kütüphane)** | `HEIC`/`HEIF` okuma | **LGPL** (Python paketi `BSD-3-Clause`) | Bağlayıcı `BSD-3-Clause`, alttaki `libheif` kütüphanesi `LGPL` lisanslıdır. |
| **NoW veri seti** | Yalnız burun hatası ölçümü (geliştirme değerlendirmesi) | **Ticari olmayan araştırma lisansı** | Modele ve repoya girmedi; yalnızca geliştirme aşamasında doğrulama ölçümü için kullanıldı. |

### Tüm Bileşenler

| Bileşen | Rol | Lisans |
| --- | --- | --- |
| **FLAME 2023 Open** (MPI-IS) | Kafa şablonu ve şekil/ifade uzayı | `CC-BY-4.0` (*Li et al., ACM TOG / SIGGRAPH Asia 2017*) |
| **MediaPipe (`face_landmarker.task`, `pose_landmarker_full.task`, `selfie_multiclass_256x256.tflite`)** | Yüz/iris noktaları, profil ve segmentasyon | `Apache-2.0` |
| **`mediapipe`, `opencv-contrib-python`, `python-multipart`** | Çıkarım, görüntü işleme, HTTP yükleme | `Apache-2.0` |
| **`torch`, `torchvision`, `numpy`, `scipy`, `uvicorn`** | Tensör/optimizasyon işlemleri ve ASGI sunucusu | `BSD-3-Clause` (`numpy`: BSD-3-Clause / 0BSD / MIT / Zlib / CC0-1.0) |
| **`pillow`** | Görüntü okuma ve yazma | `MIT-CMU` |
| **`fastapi`, `open3d`, `trimesh`, `xatlas`** | API, mesh işlemleri, UV açılımı, GLB | `MIT` |
| **`three`, `vite`, `tailwindcss`, `alpinejs`, `fflate`, `jspdf`** | WebGL görüntüleyici, arayüz ve PNG/PDF pafta | `MIT` |
| **Atkinson Hyperlegible Next & Public Sans** | Yerel yazı tipleri (`frontend/src/assets/fonts/`) | `SIL Open Font License 1.1` |

---

## Veri Gizliliği

- Yüklenen tüm fotoğraf, video ve üretilen 3D modeller yalnızca yerel makinede işlenir; harici sunucuya veya repoya gönderilmez.
- `data/`, `workspace/`, `outputs/` ile `*.jpg`, `*.jpeg`, `*.png`, `*.mp4`, `*.mov`, `*.heic`, `*.glb`, `*.obj`, `*.mtl`, `*.pkl`, `*.npz` uzantıları `.gitignore` içindedir (`assets/flame_base.glb` ve `assets/flame_base.obj` genel şablon istisnasıdır).
- Ham yükleme dosyaları istek bitiminde silinir; arayüzdeki **"Verileri sil"** (`POST /api/purge`) tüm yerel çıktıları (`outputs/`, `workspace/uploads/`, `workspace/saved/`) temizler.
