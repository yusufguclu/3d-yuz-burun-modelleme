# Kişi A (Tuna) — Geometri çalışma dosyası

Bu dosya A'nın tek çalışma kaynağıdır: PLAN.md'den A'yı ilgilendiren her şey ve diğer kişilerin işlerinden bize dokunan kısımlar burada. Plan değişirse yalnız ilgili bölüm buraya taşınır.

Son güncelleme: 2026-12-06 (saç hacmi varsayılan kapalı, `BURUN_HAIR=1`/`force` ile açılır: yuz-tuna'da kapıya takılıyor, zorla uygulanınca burun kötüleşiyor; bkz. Faz 3)

Dal: `feat/a-geometri`. PR: yusufguclu/3d-yuz-burun-modelleme#3 (#2, dal adı değişince kapandı).

---

## 1. Rol ve sorumluluk

A, fotoğraflardan **kişiye özgü FLAME kafasını gerçek ölçekte (metre)** çıkarır; profil siluetini ve ±45° burun konturunu çıkarıp **burnu bunlara oturtur**.

| Puan maddesi | Puan | A'nın katkısı |
| --- | --- | --- |
| A1 Genel benzerlik | 8 | Çok açılı oturtma (B ile birlikte; doku B'de) |
| A3 Profilde burun | 8 | Burun modları + profil siluetiyle burun düzeltme — **tamamen A** |
| A4 Önden ve alttan burun | 8 | Kanat genişliği, orta hat (doku B'de) |
| A5 Bütünlük | 8 | Sınırlı/düzgün düzeltme, boyun deliği, sivri/çatlak kontrolü — **tamamen A** |
| Video bonusu (+5) | | Videonun en çok dönmüş kareleri profil kaynağı (D kareleri seçer) |

Test günü görevi: **yedek GPU'lu makine ve hata ayıklama.** Ana makinede bir yüz hata verirse aynı sürümle bizim makinede çalıştırılır.

D işini bitirince siluet ve ±45° konturda bize katılır.

---

## 2. Durum (ne bitti, ne eksik)

- [x] FLAME 2023 Open indirildi, lisans CC-BY-4.0 (`assets/flame/`, repoya girmez)
- [x] `flame_base.obj` / `flame_base.glb` (β = 0, UV'siz) main'de
- [x] Python ortamı (`.venv`, 3.11.9) kuruldu ve doğrulandı → `backend/requirements.txt`
- [x] chumpy riski yok: `export_flame_base.py` içindeki `_Unpickler` stub'ı yeterli
- [x] **UV'li şablon** — `--uv hybrid`: yüz+burun tek ada (LSCM), geri kalan xatlas → `flame_base.glb/.obj`, `flame_uv.json`
- [x] **`nose_mask.json`** — 379 köşe, 6 mm kenar geçişi, ayna eşi
- [x] **Genişletilmiş MediaPipe → FLAME eşlemesi** — 202 nokta, 110'u burunda (`landmark_mapping.json`)
- [x] `face_landmarker.task` ve `canonical_face_model.obj` → `assets/mediapipe/` (repoya girmez)
- [x] FLAME sitesindeki resmi UV ("FLAME texture space") **yalnız ticari olmayan kullanım** → kullanılmıyor, hybrid UV kalıcı
- [x] `FLAME_masks` ve `mediapipe_landmark_embedding` lisansı kontrol edildi: indirme sayfasında **lisans belirtilmemiş**; model lisansındaki CC-BY yalnız FLAME 2023 Open için. Karar: `assets/README.md`'de "ticari izin belirsiz" olarak işaretlendi (rapor 10.3). D'nin README lisans tablosuna da girmeli.
- [ ] (İsteğe bağlı, Faz 3 vakit kalırsa) Tamamen temiz lisans için: burun maskesini geometriden seç, eşlemeyi elle seçilmiş ~10 çapa + kanonik ağ bükmesiyle üret (~30–45 dk)
- [x] Adım 0 dosyalarının main'e PR'ı (#3); B ve C'ye haber (Tuna)
- [x] **Faz 1 çekirdeği:** `backend/pipeline/flame.py` (FLAME katmanı), `backend/pipeline/fitting.py` (çok açılı oturtma + D adaptörü + ısınma)
- [x] `fit.py` → `fit_from_views` bağlandı; ısınma `fit.py` import edilirken arka plan iş parçacığında (D'nin `app.py`'sine dokunmadan); torch yoksa oturtma atlanır
- [x] Oturtulmuş kafa dokusuz `outputs/<id>/geometry.glb` olarak yazılıyor (UV + `_FLAME_INDEX`); B'nin dokusu yokken akış şablon yerine bunu sunuyor (`geometry_source: fit`)
- [x] Bozuk görünüm koruması: yüz < 40 px / NaN nokta / tutarsız solvePnP (> %15 yüz) → görünüm atlanır, `metrics.fit.skipped_views`; sonda NaN → hata (akış şablona düşer)
- [x] Bindirme görselleri kontrol edildi (Tuna): noktalar kaş, göz, burun, dudakta üst üste; mesh tepesi saçın içinde (beklenen)
- [ ] B: `texture.bake_texture(views, geometry, ctx)` (akış bunu arıyor, henüz yok) — `geometry.cameras` ile

**Uçtan uca (D'nin sunucusu, 127.0.0.1, 3 foto + video):** 12 görünüm (3 foto + 9 video karesi; 2 yüzsüz profil adayı oturtmaya girmiyor), burun hatası 0,74–1,3 mm, toplam **4,0–5,7 sn** (geometri 2,1–2,3 sn). torch 4 iş parçacığına sabit: 14 iş parçacığıyla sunucuda geometri 10,8 sn'ye çıkıyordu. GPU bu boyutta daha yavaş (4,3 sn, çağrı maliyeti).

**Dikkat:** D'nin sunucusu açılışta `outputs/`'u temizliyor; geliştirme araçlarının çıktıları bu yüzden artık `workspace/debug/<klasör>/` altında (gitignore'da, sunucu temizliği dokunmuyor). **Etkinlik sonunda `workspace/debug` elle silinmeli** (yüz görselleri içerir). D yuva adlarını `right_45` biçimine çevirdi (bizim kod etkilenmiyor).

Adım 0 çıktılarının ayrıntısı: `assets/README.md`.

### Ekiple açık konular (birleştirme öncesi)

- **`backend/requirements.txt` çakışması:** D'nin dalında da aynı dosya var (yalnız CPU paketleri). Birleştirmede tek dosya: D'ninkine `torch`, `scipy`, `open3d`, `trimesh`, `xatlas` eklenmeli; GPU makinede torch `+cu128` ile.
- **B'nin UV önbelleği** (`feat/texture-export`, `pipeline/uv_cache.py`) kendi xatlas açılımını üretiyor → bizim `assets/flame_uv.json`'u okumalı (`vt` = uvs, `ft` = uv_faces, `glb_to_flame` = vmapping). Aksi halde iki farklı UV olur ve burun yine parçalanır.
- **D'nin `View`'ında EXIF odak uzaklığı yok:** `qc["f35"]` (FocalLengthIn35mmFilm) eklenirse oturtma onu kullanır; yoksa 26 mm varsayılır ve optimize edilir. WhatsApp'tan gelen fotoğraflarda EXIF zaten silinmiş.
- **C'nin `assets/flame_anchors.json`'u** (`feat/web-3d-tools`) main'e girince çapalar otomatik dolar (14 çapa denendi).
- **D'nin `fit.py`'si (A'nın dosyası) birleşince şu olacak:**
  ```python
  from .fitting import fit_from_views
  def fit_geometry(views, ctx):
      return Geometry(**fit_from_views(views, safe_mode=ctx.safe_mode))
  ```
  ve sunucu açılışında `fitting.warmup()` (ilk oturtmadaki ~2,5 sn torch ısınmasını açılışa taşır).

---

## 3. Ortam ve makine

- **Makine:** RTX 3060 Laptop, 6 GB VRAM, Windows 11. torch CUDA çalışıyor.
- **venv:** `.venv` (Python 3.11.9). `py` komutu varsayılan olarak **3.14** açar; venv için `py -3.11` kullan.
- **Kurulum (yeni makine / yedek):**
  ```powershell
  py -3.11 -m venv .venv
  .venv\Scripts\python -m pip install -r backend/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
  ```
- **Önemli sürüm notları:**
  - `mediapipe 1.3.0` → **`mp.solutions` YOK.** Yalnız Tasks API: `mediapipe.tasks.python.vision.FaceLandmarker` + `face_landmarker.task` dosyası. İnternetteki `face_mesh` örnekleri çalışmaz.
  - `opencv-python` kurma; mediapipe `opencv-contrib-python` getiriyor (aynı `cv2`).
  - Konsolda Türkçe karakter hatası (cp1252): `PYTHONUTF8=1` ayarla ya da betikte `sys.stdout.reconfigure(encoding="utf-8")`.
  - ffmpeg sistemde yok, gerekmiyor: `imageio_ffmpeg.get_ffmpeg_exe()`.
- Paketler: torch 2.11+cu128, numpy 2.4.6, scipy 1.17, mediapipe 1.3, opencv-contrib 5.1, open3d 0.20, trimesh 5.2, xatlas 0.0.11, pillow 13, pillow-heif 1.9.

---

## 4. FLAME paketi — doğrulanmış bilgiler

Dosyalar (`assets/flame/`, gitignore'da):

| Dosya | İçerik |
| --- | --- |
| `flame2023_Open.pkl` | `v_template (5023,3)`, `f (9976,3)`, `shapedirs (5023,3,400)`, `posedirs (5023,3,36)`, `J_regressor` (sparse), `J (5,3)`, `weights (5023,5)`, `kintree_table (2,5)` |
| `FLAME_masks.pkl` | 14 bölge (köşe indeksleri): face 1787, **nose 379**, lips 254, forehead 133, scalp 489, neck 253, boundary 114, left/right_eyeball 546, left/right_ear 588, eye_region 751, left/right_eye_region 287 |
| `mediapipe_landmark_embedding.npz` | `lmk_face_idx (105,)`, `lmk_b_coords (105,3)`, `landmark_indices (105,)` — 105 MediaPipe noktası → FLAME üçgen + barisentrik |

- **shapedirs bölünmesi:** sütun **0–299 şekil (β)**, **300–399 ifade (ψ)** (metadata: `expr_components: last_100`, `n_expr: 100`, kaynak SUPR_head).
- **UV yok** (pkl'de `vt/ft` alanı yok) → kendi UV'miz (`--uv hybrid`).
  - Saf xatlas burnu 13–17 adaya bölüyordu (burun deliği içi yüzünden) → kullanılmıyor.
  - Hybrid: `face` maskesi (burun dış yüzeyi dahil, delik içi hariç) tek ada, LSCM; 4 sınır döngüsü (dış, ağız, 2 göz), cinsi 0.
  - 2048 atlasta texel/mm (medyan): yüz 6,8, dış burun 4,9 (yanlarda %5'lik dilim 2,7), geri kalan 2,5. Yüz adası atlasın %50'si.
  - GLB 6384 köşe; `_FLAME_INDEX` özniteliği → FLAME köşesi. Three.js GLTFLoader ile açıldığı doğrulandı.
- **Resmi eşlemenin burun kapsamı zayıftı:** 105 noktadan yalnız 8'i burun maskesine değiyor (4, 5, 6, 129, 168, 195, 197, 358). 2, 97, 98, 326, 327 (subnazale, kanat tabanı) eşlemede var ama maskenin hemen dışında.
- **Genişletilmiş eşleme:** kanonik ağ → FLAME benzerlik dönüşümü (çapa hatası ort. 2,9 mm) + ince plaka RBF bükmesi → yüzeye izdüşüm. Leave-one-out (13 resmi burun noktası): **ort. 0,77 mm, maks. 2,48 mm**. 97 burun noktası eklendi. `is_nose` = üçgeni maskeye değen + {2, 97, 98, 99, 326, 327, 328, 240, 460}.
- Sınırlayıcı kutu (m): min [−0.110, −0.187, −0.153], max [0.108, 0.132, 0.075]. Boyut ≈ 0.218 × 0.319 × 0.228 m.
- Mesh kapalı değil (boyun ve göz delikleri) → A5'te boyun kapatılacak.
- Eklemler 5 tane (global, neck, jaw, eye_l, eye_r); poz şimdilik sıfır.

---

## 5. Ortak sözleşmeler (herkesin uyduğu kurallar)

- **Birim:** dosya ve sahne **metre**; kaydırıcı/ölçüm/değişiklik JSON'u mm ve derece. C araçlarda mm × 0.001 uygular.
- **Eksenler:** **Y yukarı, Z ileri** (yüzün baktığı yön), X yanal; **+X kişinin solu** (assets/README.md'de yazılı). Herkes buna uyar.
- **Sabit topoloji:** FLAME köşe numaraları değişmez. Çapa noktaları bölünmemiş şablonda köşe numarasıyla seçilir; **koordinatları model.json'da biz veririz.** GLB UV dikişlerinde köşeleri çoğaltır → araçlar/ölçümler köşe numarasıyla değil koordinatla çalışır.
- **"Model" dosyası** her zaman düzenlenmemiş orijinal.
- **Kanonik poz:** baş dik, yüz +Z; mesh ve kameralar bu çerçevede B'ye gider.

---

## 6. Diğer kişilerle arayüzler (bizi ilgilendirenler)

### 6.1 Bizden çıkanlar

| Çıktı | Kime | İçerik / biçim | Ne zaman |
| --- | --- | --- | --- |
| `assets/flame_base.glb` (UV'li) | B, C | β = 0, metre, UV'li; C görüntüleyicide, B UV önbelleğinde kullanır | Adım 0 (hemen) |
| UV verisi (`vt`, `ft`) | B | B'nin texel → üçgen + barisentrik tablosu buna bağlı | Adım 0 |
| `nose_mask.json` | B, C | Burun köşeleri + kenarda 0'a düşen ağırlık | Adım 0 |
| Nokta eşlemesi | D (landmarks), biz | MediaPipe id → FLAME üçgen + barisentrik | Adım 0 |
| Kişiye özgü mesh | B | `vertices (5023,3)` metre, kanonik çerçeve, `faces` | G1 |
| Kameralar | B, C | Görünüm başına R, t, f_px, cx, cy (perspektif); C "Fotoğrafla örtüşme" görünümünde, B izdüşümde kullanır | G1 |
| Görünüm başına yeniden izdüşüm hatası | B | Eşiği aşan görünüm dokuya katılmaz | Faz 3 |
| Çapa koordinatları | B → model.json → C | Aşağıdaki çapa listesinin kişiye özgü 3D koordinatları | G1 |
| `silhouettes.json` | Biz (burun ayarı) | Aşağıda | G2 |
| Aşama süreleri, metrikler | D (API yanıtı) | fit, ölçek, burun süreleri; kontur sapması (mm) | G1+ |

**Çapa noktaları** (C köşe seçici sayfasında köşe numaralarını bize verir; arka uç koordinatlarını döner): glabella, nasion, rhinion, supratip, pronasale, kolumella, subnazale, labrale superius, alar crest sağ/sol, kanat tabanı sağ/sol, sırt sağ/sol, iç kantüs sağ/sol.

### 6.2 Bize gelenler

| Girdi | Kimden | İçerik |
| --- | --- | --- |
| EXIF'i düzeltilmiş görüntüler | D (io) | RGB, doğru yönde; EXIF odak uzaklığı (f35) varsa |
| MediaPipe noktaları | D (landmarks) — sahiplik D ile netleşmeli | Görüntü başına 478 nokta (+iris), ifade katsayıları, dönüşüm matrisi, yaw |
| Yuva atamaları | D (qc) | `front`, `right45`, `left45`, `right90`, `left90`, `video`; yaw eşikleri: ön < 15°, çapraz 25–60°, profil > 60°. **Pozitif yaw = kişinin kendi sağına dönmesi** (D: `config.YAW_SIGN = -1`, gerçek fotoğrafla doğrulandı) |
| Video kareleri | D | 15°'lik yaw kovalarında en keskin kare (−75…+75), ~8–16 kare; **uç kareler bize (siluet)** |
| Kişi/saç maskesi | B ya da D (MediaPipe selfie multiclass) | Profil siluetini maskelemek için |
| Profilde MediaPipe kaç dereceye kadar nokta buluyor | D | **Cevap geldi:** gerçek videoda yüz iki yanda da **~59°'de kayboluyor**; tam profilde (90°) nokta yok → profilde nokta oturtma çalışmaz, **siluet yolu şart** |
| Profil adayı kareler | D (`/api/reconstruct`) | Videoda yüzün kaybolduğu, hemen öncesinde \|yaw\| ≥ 50° olan en net kare, taraf başına bir tane: `kind: "frame"`, `roles: ["silhouette"]`, `slot: right90/left90`, `face_found: false`. \|yaw\| ≥ 60° yüzlü kareler `roles: ["landmarks", "silhouette"]`. Ayrıntı: D'nin `backend/README.md` → "Video kareleri" |
| Güvenli mod bayrağı | D (API) | Açıkken: siluet ve video kapalı, burun modları yalnız burun noktalarıyla |
| Cetvelle ölçülen göz bebeği mesafeleri | D (15:30 çekimi) | İris ölçeğini doğrulamak için |

### 6.3 Akıştaki yerimiz

```text
D: girdi + kalite + noktalar ──► A: oturtma → ölçek → burun ──► B: doku → dışa aktarma ──► outputs/<id>/
                                   (mesh, kameralar, çapalar)        (model.glb, model.obj, model.json)
```

Hedef süreler (GPU): girdi 1–2 sn, noktalar ~1 sn, **oturtma 2–5 sn**, **ölçek anında**, **burun 1–2 sn**, doku 3–8 sn, dışa aktarma ~1 sn. **Geometri toplamı < 10 sn.** Toplam 1 dk sınırı (hız bonusu +20).

### 6.4 `silhouettes.json` sözleşmesi

Her görünüm için:

```json
{"views": [{
  "view_id": "right_90",
  "image": "data/.../xxx.jpg",
  "yaw_deg": 88.0,
  "side": "right",
  "contour_px": [[x, y], "... 40 nokta: nasion → pronasale → subnazale"]
}]}
```

A üretir (D işini bitirince katılır); burun ince ayarı **yalnız bu dosyayı** okur.

### 6.5 C'nin araçları (çapalarımızı kullanır)

C'nin 12 aracı bizim çapa koordinatlarımızla deforme eder; çapalar yanlışsa araçlar yanlış bölgeyi oynatır. Bilgi için:

| Kimlik | Araç | Birim, aralık | Bölge |
| --- | --- | --- | --- |
| dorsal_hump | Sırt kemeri | mm −4/+2 | Sırt, Z |
| tip_projection | Uç çıkıklığı | mm ±4 | Uç löbülü, Z |
| tip_rotation | Uç kalkıklığı | ° ±15 | Subnazale pivotu, X ekseni |
| tip_width | Uç genişliği | mm −3/+1 | Uç, X ölçek |
| alar_base_width | Kanat tabanı | mm −4/+2 | Kanat tabanı, X ölçek |
| dorsal_width | Sırt genişliği | mm ±2 | Sırt yan duvarları |
| radix, nose_length, columella, alar_flare, deviation, supratip | Ek araçlar | | |

---

## 7. Görevler (ayrıntılı)

Önerilen modül yerleşimi (PLAN.md repo yapısına uygun):

```text
backend/pipeline/flame.py      FLAME katmanı (PyTorch), yükleme, maske/eşleme          ✅
backend/pipeline/fitting.py    çok açılı oturtma, kameralar, D adaptörü, ısınma          ✅
backend/pipeline/fit.py        D'nin dalında: A'nın giriş noktası, fitting'i çağırır (birleşince)
backend/pipeline/nose.py       D'nin dalında: burun modları, siluet/kontur, serbest düzeltme (Faz 2)
backend/tools/                 detect_landmarks.py, fit_folder.py (geliştirme), Adım 0 betikleri
backend/cache/                 flame_arrays.npz vb. (repoya girmez)
outputs/debug/<klasör>/        nokta önbelleği, bindirme görselleri, fit_*.obj (repoya girmez)
```

### Adım 0 — paylaşılan temel dosyalar ✅

- [x] **UV kararı:** hybrid yapıldı; resmi FLAME UV'si lisansı uygunsa karşılaştırılacak. FLAME sitesinde ayrı indirilen UV'li şablona (texture space / head template) bak; lisansını kontrol et. Köşe ve UV noktası sayısını not et (UV noktası > 5023 olacak; GLB dikişte köşe çoğaltır).
  - Lisans uygun değilse ya da yoksa: **xatlas** ile `v_template` üzerinden kendi UV'miz (göz küreleri ayrı ada olabilir). B'ye UV'nin parçalı olduğunu söyle.
- [x] `export_flame_base.py`'yi UV'li GLB/OBJ yazacak şekilde güncelle (`TEXCOORD_0`, dikişte köşe çoğaltma; çoğaltılmış köşe → FLAME köşe numarası eşlemesini de dışa ver). C görüntüleyicide açılıyor mu, kontrol et.
- [x] **`nose_mask.json`:** `FLAME_masks["nose"]` (379 köşe) + kenar ağırlığı: mesh komşuluğu üzerinden maske dışına hop mesafesi ile 1 → 0 smoothstep düşüş (~3–4 halka). Biçim önerisi: `{"vertices": [...], "weights": [...], "source": "FLAME_masks.pkl nose"}`.
- [x] **Nokta eşlemesi genişletme:**
  - Mevcut 105 noktayı al.
  - MediaPipe kanonik yüz ağını (478 nokta, Apache-2.0) ~10 çapa noktasıyla (göz köşeleri, burun ucu, ağız köşeleri, çene) FLAME'e benzerlik dönüşümüyle hizala.
  - Burun noktalarını ekle (aday id'ler: 1, 2, 4, 5, 6, 19, 45, 48, 64, 94, 97, 98, 115, 129, 168, 195, 197, 218, 220, 275, 278, 294, 326, 327, 344, 358, 438, 440 …); her noktaya en yakın FLAME yüzey noktası (üçgen + barisentrik).
  - Yüz ovali (kontur) noktalarını çıkar — görünüşe bağlı kayarlar.
  - Sonuç: toplam nokta sayısı ve burundaki sayı; bindirme render'ıyla kontrol.
- [x] Adım 0 dosyalarını PR ile main'e (#3). B ve C'ye haber ver.

### Ön hazırlık — tek görünümlü oturtma ✅

Geliştirme döngüsü (fotoğraflar `data/yuz-tuna/`: `front.jpg`, `left45.jpg`, `right45.jpg`, `video.mp4`):
```powershell
.venv\Scripts\python backend/tools/detect_landmarks.py data/yuz-tuna     # yaw, yuva, nokta önbelleği
.venv\Scripts\python backend/tools/fit_folder.py data/yuz-tuna           # tek + çok açılı oturtma, sayısal özet
```


- [x] **FLAME katmanı (PyTorch):** `v = v_template + shapedirs[..., :300]·β + shapedirs[..., 300:]·ψ`; global R, t. Poz şimdilik sıfır (çene/göz pozu gerekirse sonra LBS). Test: β = ψ = 0 → `v_template` ile birebir.
- [x] **MediaPipe Tasks ile nokta çıkarma** (`backend/tools/detect_landmarks.py`) (D'nin koduyla birleşene kadar kendi küçük sarmalayıcımız): `face_landmarker.task`, `output_face_blendshapes=True`, `output_facial_transformation_matrixes=True`. Normalize koordinatları piksel koordinatına çevir.
- [x] **Tek görünüm:** `cv2.solvePnP` (ortalama şablondaki eşleşmiş noktalarla) → R, t başlangıcı; sonra β + R, t optimize (Adam/LBFGS). Sonucu fotoğrafa bindir; **ortalama yeniden izdüşüm hatası (px)** yazdır. Multiview-3DMM-Fitting yalnız yapıya referans; kod bizim.

### Faz 1 (17:00–19:30) → G1 (v0.1, uçtan uca ilk sürüm) — çekirdek ✅, bağlantı bekliyor

**İlk sonuçlar (yuz-tuna, 3 fotoğraf, EXIF yok → f35 26 mm):**

| Görünüm | Görünür nokta | Hata ort. | Burun |
| --- | --- | --- | --- |
| front | 179/202 | 1,26 mm | 0,90 mm |
| left45 | 133/202 | 1,65 mm | 1,51 mm |
| right45 | 129/202 | 1,47 mm | 1,25 mm |

Süre: ısınmış ~1,1 sn (CPU), ısınma ~2,5 sn. Bölgeye göre en büyük hata kaşlarda (~2,7 mm; ifadeye bağlı). 300 şekil bileşeni burnu 1,35 → 1,22 mm iyileştirdi; ifade bileşeni sayısı (20 ↔ 50) etkisiz. Çapalardan: burun uzunluğu 51,7 mm, kanat tabanı 35,6 mm, uç çıkıklığı 13,5 mm.

- [x] **Çok açılı ortak oturtma**
  - Ortak β (100 → 300 bileşen, kademeli); görünüm başına R, t ve küçük ψ.
  - Perspektif kamera: `f_px = f35 / 36 × uzun_kenar_px` (EXIF yoksa f35 = 26 mm). Ortak f, hafif düzenlileştirmeyle optimize.
  - Kayıp: `Huber(yeniden izdüşüm) + λβ‖β‖² + λψ‖ψ‖²`.
  - |yaw| > 25° görünümde **uzak taraf noktalarının ağırlığı 0** (MediaPipe görünmeyen yanağı uydurur).
  - Burun noktaları ×2–3 ağırlık.
- [x] **Kanonik hizalama:** mesh FLAME çerçevesinde kalıyor (baş dik, yüz +Z); baş dönüşü görünüm başına kamerada.
- [x] **B'ye teslim arayüzü** — D'nin sözleşmesine uyuldu: `fit_from_views(views, safe_mode) -> dict` (`Geometry` alanları: vertices, faces, anchors, cameras, metrics, source). İlk taslak:
  ```python
  fit(views: list[View], safe_mode: bool) -> FitResult
  # View: image (H,W,3), landmarks_px (478,2), slot, yaw, f35|None
  # FitResult: vertices (5023,3) m, faces (9976,3), cameras {view_id: K, R, t},
  #            anchors {name: [x,y,z]}, per_view_error_px, timings
  ```
- [x] Çapa koordinatları: C'nin `assets/flame_anchors.json` köşe numaralarından (dosya main'e girince).
- **G1 kriteri:** fotoğraf → kişiye özgü mesh → B'nin dokusu → C'de kaydırıcı burnu oynatıyor.

### Faz 2 (20:00–01:00) → G2 (v0.5, zorunlular 4 yüzde, < 60 sn)

1. [x] **Ölçek (iris)** — `backend/pipeline/scale.py` (dal `feat/a-iris-olcek`, PR #8 birleşince açılacak)
   - Karşıdan görünümlerde (oturtulmuş kameradan ±20°; fotoğraf varsa yalnız fotoğraflar) `IPD_yakın = 11,7 × IPD_px / iris_yatay_çapı_px`; iki iris çapı %15'ten fazla farklıysa görünüm atlanır.
   - **Yakınsama düzeltmesi:** kişi yakındaki kameraya bakıyor, gözler içe dönük → `IPD_uzak = IPD_yakın + 2 · 11 mm · sin θ`, θ oturtulmuş kameranın göz uzaklığından (ölçekten bağımsız). FLAME'in gözleri paralel → uzak IPD ile karşılaştırılır.
   - Mesh ve kamera `t`'si s = IPD_uzak / IPD_model ile ölçeklenir; izdüşüm değişmez (0,0001 px). 54–74 mm dışında ölçek uygulanmaz + uyarı. `metrics.scale`'de görünüm başına ayrıntı.
   - Anahtar: **varsayılan `flame`** (ölçek uygulanmaz, yalnız ölçülür); `BURUN_SCALE=iris` → iris ölçeği uygulanır.
   - Göz bebeği köşeleri: FLAME 4051 (sol, +X), 4597 (sağ, −X). MediaPipe iris: 468–472 kişinin sağ gözü, 473–477 sol göz; yatay çap 469↔471 / 474↔476.
   - **yuz-tuna:** IPD yakın 58,0 mm → uzak **60,7 mm**; oturtulmuş FLAME IPD 63,35 mm → ölçek **0,9585** (−%4,2). Ölçekli: burun uzunluğu 49,6 mm, kanat tabanı 34,1 mm, kafa 21 × 31 × 22 cm.
   - [x] **Cetvel doğrulaması (yuz-tuna):** cetvel **64–65 mm**. FLAME 63,35 mm (−1,2), iris yatay çap 60,7 mm (−3,8), iris dikey çap 64,2 mm (−0,5). Plan kuralı gereği **varsayılan FLAME ölçeği**. Dikey çaplı tahmin cetvele en yakın ama tek kişi; göz kapağı dikey çapı kırpabilir, bu yüzden yalnız kaydediliyor (`ipd_far_mm_vertical`).
   - [ ] **Yöntemi veriyle seç:** diğer takım yüzlerinin cetvel IPD'si + `fit_folder.py` çıktısındaki yatay/dikey/FLAME değerleri. Hangisi ortalamada cetvele en yakınsa varsayılan o (2–3 kişi yeterli). Not: FLAME ölçeği şekil öncülü yüzünden nüfus ortalamasına (~63 mm) yakın kalır; ortalamadan uzak kişilerde iris yöntemi avantajlı olabilir.
   - Belirsizlik: iris çapı kişiden kişiye ±0,5 mm → ölçekte ±%4 (sunumda sınır olarak söylenecek).
2. [x] **Profil kaynağı** (dal `feat/a-profil-siluet`): `roles` içinde `silhouette` olan görünümler (±90° foto, videonun yüzsüz profil adayı, |yaw| ≥ 60° kare). `backend/pipeline/silhouette.py`:
   - Segmentasyon (selfie multiclass) → **yalnız baş sınıfları (yüz teni + saç)**: profilde gövde kameraya dönük kalıyor, omuz/giysi çene–ağız hizasında yüzün önüne taşıyor; tüm kişi maskesi konturu bozuyordu.
   - Bakış yönü: yüz teni merkezi saç merkezinin önünde. Ön kontur: satır başına yüz tarafındaki en uç piksel.
   - **Kadraj kontrolü:** yüz konturunun > %5'i kare kenarındaysa görünüm atlanır. yuz-tuna videosunda sağ profil karesi bu yüzden reddediliyor (%34; burun ucu kadraj dışında) — video çok yakından çekilmiş.
3. [x] **Profil kamerası:** başlangıç = fotoğrafta burun ucu (yüzün alt %70'inde en önde) + burun kökü (uç ile alın arasında en geri) ↔ modelin pronasale + nasion çapaları (2 nokta = tam 2B benzerlik). Sonra burun dışı konturda (kaş+5 mm … burun bandı üstü, burun bandı altı … çene) 2B benzerlik ICP'si. Perçem (kaş üstü) ve burun bandı katılmaz. Yan açı 55–105° / eğim ±20°, kabadan inceye (10° sonra 5°). Burun dışı hata > 2,5 mm ise görünüm atlanır.
   - yuz-tuna sol kare: 65° yan açı (yarım profil), burun dışı hata **≈1,0 mm** (ilk denemede perçem yüzünden 7,5 mm'ydi).
4. [x] **±45° burun konturu** — `backend/pipeline/nose_edges.py`. **Rapor yalnız 3 fotoğrafı (ön, ±45°) zorunlu tutuyor**; profil/video olmayabilir → bu yol zorunlu. Oturtma kamerası olan ve 25°–75° dönük her görünümde: model burun siluetı (burnun baktığı taraftaki en dış nokta, burun kökü–uç arası) izdüşürülür, fotoğrafta ± %4,5 yüz yüksekliği içinde en güçlü yatay kenar (bilateral + Scharr) aranır; komşudan sıçrayanlar atılır. Bulunanlar profil siluetıyla aynı biçimde modlara ve serbest düzeltmeye girer. Anahtar `BURUN_NOSE_EDGES=0`. Fikir ve başlangıç parametreleri Ayberk'in `feat/nose-refine` dalından (o dal bunun yerine birleştirilmedi; aynı dosyayı yazıyordu).
   - **Adil karşılaştırma** (elde tutulan sağ profil fotoğrafı, hakem kamerası düzeltilmemiş modelle bir kez bulunup sabit): burun bandı |fark|
     - yalnız 3 foto: düzeltme yok 2,87 mm (+1,40) · Ayberk 2,51 (+0,67) · **bizim 2,10 (+0,45)**
     - 3 foto + video: yok 2,49 (+1,34) · Ayberk 1,78 (−0,71) · **bizim 1,56 (+0,08)**
   - Akışta yalnız 3 foto: her çapraz fotoğrafta ~63 kenar noktası; kontur farkı 3,95 → 1,59 (modlar) → 1,32 mm (serbest); burun noktası 1,14 → 1,07 mm; toplam **7,9 sn** (doku CUDA 2,6 sn).
   - Not: hakemi her model için yeniden hizalamak yanıltıcıydı (burun değişince ICP başka yerel çözüme düşüyor) → sabit hakem kamerası.
5. [x] **Burun modları** — `backend/pipeline/nose_modes.py`, akışta `nose.py` (`refine_nose`). Şekil sütunları × burun kenar ağırlığı → SVD → 25 mod; deformasyon `w ⊙ (S_burun · v_k)` (burun dışı köşeler hiç oynamaz, ölçüldü 0,000 mm). α: profil siluetı (burun bandında foto–model siluet köşesi yatay farkı, mm) + 3 fotoğrafta burun noktaları (önden genişlik korunsun) + öncül λ‖α‖² (λ = 4), |α_k| ≤ 3. Gauss-Newton, siluet köşeleri her yinelemede yeniden seçilir. Düzeltme profil farkını azaltmazsa uygulanmaz. Anahtar `BURUN_NOSE=0`.
   - yuz-tuna (geliştirme, 3 foto): profil farkı 3,3 → **1,8 mm**, burun noktası 1,21 → 1,16 mm; uç çıkıklığı 13,5 → 14,8 mm, rhinion 1,7 mm öne (kemer yönünde), kanat tabanı 35,6 → 37,2 mm.
   - Akışta (12 görünüm): profil farkı 4,8 → **3,3 mm**, burun noktası 1,05 → 1,06 mm, en büyük yer değiştirme 2,2 mm. Toplam 21–24 sn (burun aşaması 6,4 sn — hızlandırılabilir; doku 12–13 sn).
   - Kalan ~3 mm → madde 6 (serbest düzeltme).
   - Geliştirme araçları: `profile_dev.py` (kontur), `profile_cam_dev.py` (kamera + burun farkı), `nose_dev.py` (modlar; `nose_fit_*.jpg`, `fit_nose.obj`).
6. [x] **Serbest burun düzeltmesi** — `backend/pipeline/nose_free.py`, `nose.py`'de modlardan sonra. Bilinmeyen: burun köşelerinin 3B yer değiştirmesi, uygulanan = kenar ağırlığı × δ (yanakla birleşimde basamak yok). Veri: profil siluetı + 3 fotoğrafta burun noktaları. Ceza: Laplace yumuşaklık (λ = 10), küçüklük, simetri (ayna köşeler, `nose_mask.json`). |Δ| ≤ 6 mm. 4 yineleme. Analitik izdüşüm türevleri.
   - **λ seçimi (ölçüldü):** 30 → profil 1,45 / düzgünlük 0,51 mm; **10 → 1,41 / 0,75**; 3 → 1,42 / 2,11; 1 → 1,21 ama düzgünlük 4,8 mm ve 6 mm sınırına dayanıyor (dikenli → A5 riski).
   - **Güvenlik:** profil iyileşmezse, burun noktaları > 0,3 mm kötüleşirse ya da düzgünlük > 1,5 mm ise uygulanmaz. Anahtar `BURUN_NOSE_FREE=0`.
   - yuz-tuna geliştirme (3 foto): modlar 3,3 → 1,79, serbest → **1,41 mm**; burun noktası 1,16 → 0,93 mm; uç çıkıklığı 14,8 → 15,6 mm.
   - **Akışta (12 görünüm):** 4,78 → modlar 3,32 → serbest **2,79 mm**; burun noktası 1,05 → **0,82 mm**; düzgünlük 1,08 mm; toplam yer değiştirme maks 3,4 mm. Toplam 24,6 sn (geometri 9,1, burun 7,9, doku 13,3).
   - [ ] Akıştaki başlangıç farkı (4,78) geliştirmedekinden (3,30) neden büyük: 12 görünümlü oturtma (video kareleri) burnu mu geri çekiyor, yoksa video karesinin odak uzaklığı mı? İncele.
   - Kalan sistematik sapma +0,6–0,8 mm (model hafif geride).

**Gerçek ±90° profil fotoğraflarıyla (yuz-tuna, 5 foto + video, 1200×1600):**
- Video karesi (65° yarım profil) kemeri göstermiyordu: karede kök–uç doğrusundan öne çıkma yalnız 1,75 mm; algoritma o kareye ±0,5 mm oturuyordu ama veride kemer yoktu.
- Profil fotoğrafında **saç perçemi** kaşın hemen üstünde 15–40 mm "alın" gibi görünüp hizalamayı bozuyordu → kontur noktasına sınıf etiketi (`skin`): hizalama ve burun ucu/kök tespiti yalnız **yüz teni** noktalarıyla; saç noktalarına 12 px'ten yakın ten noktaları ve çene altı (yüz maskesi altı + 15 mm) hariç; üst sınır burun kökü + 10 mm.
- Burun ucu+kökü ICP sabitlemesi denendi, zararlı (model burnu farklı) → kapalı. Hata iki yönlü ölçülüyor (model→foto, foto→model). 90° yuvasındaki fotoğrafa açı öncülü (90° ± 10°), eğim ±10°. Profil görüntüsü uzun kenar ≤ 1200 px'e küçültülür.
- Sağ profil fotoğrafı: 90°, hizalama **0,95 mm**; burun sırtında fark +4,5…+5,8 mm → serbest sonrası **+0,1…+1,6 mm** (sırt ~4–5 mm öne geldi). Sol profil fotoğrafı hizalanamadı (3–4 mm) → güvenlik eşiğiyle reddedildi.
- Akışta: profil farkı 4,4 → 2,73 (modlar) → 2,35 mm (serbest), burun noktası 1,15 → 0,96 mm, düzgünlük 1,46 mm, toplam yer değiştirme maks 5 mm; toplam 32,5 sn (burun 9,9, doku 17,5).
- Serbest adım düzgünlük sınırını aşarsa bir kez 3× yumuşaklıkla yeniden denenir.
- [ ] Sol profil fotoğrafı neden hizalanmıyor (3–4 mm): poz, sakal ya da kontur; incele.
7. [ ] **Önden düzeltme:** kanat tabanı genişliği ve burun orta hattının yanal sapması (ön fotoğraf noktalarından).
8. [ ] **Bütünlük:** boyun deliğini kapat (alttan bakınca kafanın içi görünmesin), göz kürelerini koru; sivri/basamak/çatlak kontrolü.

### Faz 3 (01:00–06:00) → G3 (v0.9, özellik dondurma) — isteğe bağlı

- [x] Saç hacmi (kapıya takılıyor): kafa derisini ön ve profil siluetine göre dışa şişir (aynı siluet kodu, sınırlı ve düzgün). Plan: [sac-plan.md](sac-plan.md) (Parça 2; Parça 1 B'nin dokusunda gerçek saç).
  - Yöntem: kafa derisi köşeleri normal boyunca, baş maskesi siluetine sınırlı en küçük kareler + Laplace yumuşatmayla itilir (`refine_hair`, fit sonrası). Pürüz kapısı (3,0 mm) tavana (35 mm) dayanan köşeleri ve 2 halka komşusunu saymaz. **Varsayılan kapalı** (karar 2026-12-06, aşağıdaki burun etkisi yüzünden): `BURUN_HAIR=1` açar, `BURUN_HAIR=force` kapıya takılan adayı yine uygular (görsel kontrol için). Kalıcı çözüm adayı: saç hacmini burun ince ayarından sonra çalıştırmak (`runner.py`, Yusuf'un dosyası). yuz-tuna (3 görünüm): `applied=false`, Laplace 3,14 mm > 3,0 (tavandan 8 halka uzakta, kulak hizasının hemen üstünde bir iç köşede; 2 köşe sınırı aşıyor), `capped=true` (köşelerin %1,5'i), IoU önce→sonra 0,16→0,91 / 0,26→0,87 / 0,21→0,87, max 35,0 mm, 0,47 sn; geometri aşaması 5,95 sn, `BURUN_HAIR=0` ile 5,52 sn (+0,43 sn); burun sayıları iki çalıştırmada aynı. `force` ile uygulanınca burun sayıları değişiyor (profil öncesi 1,96→4,18 mm, sonrası 0,95→1,06 mm, nokta hatası sonrası 1,41→1,79 mm): hacim uygulanmadan önce burun/profil tarafıyla birlikte incelenmeli.
- [ ] Daha pürüzsüz profil için bir kez alt bölme (UV yüz köşesi bazında bölünür).
- [ ] 4+ yüzde parametre ayarı; Frankfort düzlemine hizalama.
- [ ] B ile: görünüm başına hata eşiği (kötü görünüm dokudan çıkar).
- Uyku vardiyası: **A ve B 03:30–06:00.**

### Faz 4 (06:00–12:00) — yalnız hata düzeltme

- Yeni özellik yok. Provalar 08:00, 10:30, 11:45. Yedek makinede aynı sürüm hazır.

---

## 8. Bitti tanımı (A hedefleri)

- 4 takım yüzünde **oturtma < 5 sn**, **geometri toplamı (kontur + burun dahil) < 10 sn**.
- **Profil kontur sapması < 1,5 mm.**
- Hiçbir açıdan sivri, basamak ya da çatlak yok.
- Aynı girdi her seferinde aynı sonucu verir (deterministik; tohumlar sabit).
- Her riskli adımın kapatma anahtarı var (siluet, ±45° kontur, serbest düzeltme, burun modları).

---

## 9. Zaman çizelgesi ve kapılar

| Saat | Kapı | A için anlamı |
| --- | --- | --- |
| Cmt 16:30 | G0 | FLAME yükleniyor ✓; Adım 0 dosyaları (geç kaldı) |
| Cmt 19:30 | G1 (v0.1) | Çok açılı oturtma + kameralar + çapalar B'ye akıyor |
| Paz 01:00 | G2 (v0.5) | Ölçek, profil, kontur, burun modları, serbest düzeltme, bütünlük; 4 yüzde |
| Paz 06:00 | G3 (v0.9) | Özellik dondurma |
| Paz 11:30 / 12:00 | G4 | v1.0-rc, sert dondurma |
| Paz 12:30 | v1.0 | Test verisi; A yedek makinede |

Bir kapı tutmazsa yeni işe geçilmez; herkes o kapıya döner. Main'de her saat çalışan sürüm olmalı.

---

## 10. Tuzaklar

- **Ortografik kamera burnu büyütür:** telefon yakından çeker, perspektif şart.
- **MediaPipe ±45°'de görünmeyen yanak noktalarını uydurur:** ağırlığını sıfırla.
- **Fotoğraflar arası ifade farkı:** ψ görünüm başına, ama küçük tut.
- **Sağ-sol karışıklığı:** +X kişinin solu. Yaw işaretini kendi fotoğraflarımızla bir kez doğrula, D ile aynı tanımı kullan.
- GLB dikişte köşe çoğaltır: çapalar FLAME köşe numarasından hesaplanır, GLB numarasından değil.
- `numpy.core` DeprecationWarning (pkl açarken) zararsız.
- Siluet düzeltmesi bozulma yapabilir → sınır + Laplace + otomatik kapatma eşiği + güvenli mod.

---

## 11. Riskler ve B planları (A'nınkiler)

| Risk | Belirti | B planı |
| --- | --- | --- |
| UV'li şablon yok / lisans uygun değil | — | xatlas ile kendi UV'miz |
| Eşleme burunda zayıf | Burun oturmuyor | Kanonik ağ hizalamasıyla burun noktalarını genişlet (Adım 0) |
| MediaPipe profilde çalışmaz | ±90°'de nokta yok | Siluet hizalamasıyla profil kamerası; videonun 60–75° kareleri |
| Siluet düzeltmesi bozar (A5) | Sivri uç, basamak | Sınır + Laplace + otomatik kapatma; güvenli mod |
| Oturtma yavaş | > 5 sn | Daha az β bileşeni, daha az iterasyon, GPU, iyi başlangıç (solvePnP) |
| Ana makine çöker | Test günü | Bizim makine aynı v1.0 ile hazır, ısınma yapılmış |

---

## 12. Gizlilik (A için pratik kurallar)

- Test ve gönüllü fotoğrafları **hiçbir AI asistanına, buluta ve repoya girmez.** Kodlama asistanıyla hata ayıklarken yalnız **sayısal çıktı ve log** paylaşılır; debug görsellerine yalnız biz bakarız.
- Fotoğraflar `data/`, çıktılar `outputs/` altında (gitignore'da). Debug görselleri de bu klasörlerde tutulur.
- Sunucu test günü yalnız 127.0.0.1.

---

## 13. Jüri sorularında A'nın cevapları

- **Burun nasıl kişinin kendi burnu?** (1) ±45° fotoğraflar burnu derinlikte görür, burun noktaları ×2–3 ağırlık; (2) burna özel FLAME modları + profil/video siluetıyla şablon dışı düzeltme (kemer, uç çıkıklığı, nazolabial açı, kolumella); (3) önden kanat genişliği ve orta hat. Kanıt: "Fotoğrafla örtüşme" görünümü ve mm cinsinden profil sapması.
- **mm değerini nasıl doğruladınız?** Ölçek iris çapından (11,7 mm), çekimde cetvelle ölçülen göz bebeği mesafeleriyle karşılaştırıldı; belirsizlik ±%4.
- **Hazır modelin üstüne ne eklediniz?** Perspektif çok açılı oturtma, iris ile gerçek ölçek, burna özel FLAME modları, siluetle şablon dışı burun düzeltmesi.
- **Sınırlar:** saç gerçek geometri değil, burun deliği içi modellenmiyor, ölçekte ±%4 belirsizlik.

---

## 14. Uygunluk denetimi (2026-12-05 ~19:00)

Kaynak: yarışma raporu (13 sayfa) + ekip dalları (`feat/backend-api`, `feat/texture-export`, `feat/web-3d-tools`).

### Yarışma kurallarına göre (A'nın payı)

| Madde | Durum | Not |
| --- | --- | --- |
| F3 / A3–A4: burun kişiye özgü, ortalama değil | 🟡 kısmen | Çok açılı oturtma + 110 burun noktası ×2,5 ağırlık var; **profil siluetı ve burun modları yok** (Faz 2). Şu an burun yalnız noktalardan geliyor |
| 6.1: model baş dik, karşıya bakıyor | ✅ | Mesh FLAME kanonik çerçevesinde; baş dönüşü kameralarda |
| 6.3: kaydırıcıdaki mm modelde gerçek mm | 🟡 | Sahne metre, ama **gerçek ölçek (iris) yok** (Faz 2); şimdilik FLAME ortalama ölçeği |
| A5: delik, kırık, sivri çıkıntı yok | 🔴 | Boyun deliği açık (alttan görünümde kafa içi görünür), göz delikleri FLAME'de ayrı göz küresiyle kapalı. Faz 2 madde 8 |
| Hız < 1 dk (+20) | ✅ | Geometri 1–2 sn (CPU), ısınma açılışta 2,5 sn |
| Video bonusu (+5) | 🟡 | `fit_from_views` yüzlü video karelerini (`roles: landmarks`) zaten kullanıyor; profil siluetı Faz 2 |
| 10 dk kuralı / Kişi 1 | ✅ | Hata olursa D'nin akışı şablona düşer; güvenli modda video karesi kullanılmıyor |
| 10.3 lisans | ✅ | FLAME 2023 Open CC-BY; maske/eşleme "ticari izin belirsiz" işaretli (`assets/README.md`) → D'nin README tablosuna girmeli |
| 10.3 çekirdek akış etkinlikte yazıldı | ✅ | Oturtma, UV, eşleme kodu bizim |
| 10.4 gizlilik | ✅ | `data/`, `outputs/` gitignore'da; fotoğraflar asistana gitmedi. **Etkinlik sonunda `data/yuz-tuna` ve `outputs/debug` silinmeli** (D'nin `/api/purge`'ü `outputs/`'u siler, `data/`'yı silmez) |

### Ekip arayüzleri

| Konu | Durum | Yapılacak |
| --- | --- | --- |
| D: `fit_geometry(views, ctx)` / `Geometry` | ✅ hazır | D'nin dalı main'e girince `fit.py` → `fit_from_views`; açılışta `fitting.warmup()` |
| D: yaw işareti, yuva adları | ✅ aynı | Pozitif yaw = kişinin kendi sağı |
| D: video kareleri ≤ 1280 px, fotoğraflar tam çözünürlük | ✅ | Kamera her görünümün kendi `width/height`'ında |
| D: EXIF f35 | 🟡 | `View.qc["f35"]` yok → 26 mm varsayılıyor (B 28 mm varsayıyor!). D eklesin |
| B: kamera sözleşmesi (`R, t, f, cx, cy, width, height, reproj_error_px`) | ✅ uyduruldu | `f_px` → `f`, `view_id`, `reproj_error_px` eklendi. B görüntüyü 2048'e küçültüyor: `f, cx, cy × (yeni_genişlik / width)` |
| B: kameraları kendisi mi kestiriyor? | ✅ karar | B onayladı: akışta her zaman `geometry.cameras` kullanılacak; 12 noktalı `solvePnP` yalnız B'nin tek başına testi içindi |
| B: UV | ✅ karar | **Tek UV = B'nin harmonik UV'si** (6 ada, yüz+burun+yanak+çene+kulak+boyun önü tek ada). B yüz merkezini yoğunlaştıracak. Ölçüm (2048, texel/mm): B şu an yüz 2,8 / dış burun **2,1** / geri kalan 3,5, yüz adası atlasın %10'u; bizimki yüz 6,8 / burun **4,9** / geri kalan 2,5, %50. **Hedef: dış burun ≥ 4,5, yüz ≥ 6, yüz adası ~%50.** B bitirince: `export_flame_base.py --uv flame --uv-file backend/cache/uv_template_<sürüm>.npz` (B'nin biçimi ve ada sıralı üçgenler destekleniyor; denendi) → `flame_base.glb/.obj`, `flame_uv.json` B'nin UV'siyle |
| B → C: GLB köşe → FLAME eşlemesi | ✅ | C, `model.json` içindeki `vertex_map_url`'i bekliyor; B'nin `vmapping`'i bunu karşılar |
| C: `flame_anchors.json` | ✅ | 14 çapa bizim mesh'ten doluyor (C'nin dalı main'e girince) |
| `backend/requirements.txt` | 🔴 çakışma | D'nin dalında da var; birleştirmede tek dosya |
| İfade (ψ) | 🟡 | Mesh ifadesiz (düzenleme için doğru); fotoğraflardaki küçük ifade farkı dokuda hafif kaymaya yol açabilir → gerekirse görünüm başına ifadeli mesh de veririz |
