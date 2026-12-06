# Tüm saçı gösterme: uygulama planı

> **Ajanlar için:** Görevleri sırayla uygulamak için superpowers:subagent-driven-development (önerilen) ya da superpowers:executing-plans kullanılmalı. Adımlar onay kutusu (`- [ ]`) biçiminde.

**Amaç:** Kafa üstünde fotoğraftaki gerçek saç görünsün; şu an alın üstünde kısa bir şerit dışında her yer koyu düz renkle boyanıyor. İsteğe bağlı ikinci adımda kafa siluetini saçın hacmine kadar büyütmek.

**Mimari:** Parça 1 doku tarafında (`texture.py`): saç piksellerini kafa derisinde tutan ağırlık kuralı, sentetik boyayı yalnız hiçbir fotoğrafın görmediği texel'lere uygulayan doldurma. Parça 2 geometri tarafında (yeni `hair_volume.py`): kafa derisi köşelerini, oturtma kameralarındaki baş maskesine (saç + yüz teni) göre normal yönünde dışa iten sınırlı ve düzgün bir en küçük kareler çözümü. İki parça birbirinden bağımsız.

**Teknoloji:** Python 3.11 (`.venv`), numpy, OpenCV, scipy (`lsq_linear`, `dijkstra`), Open3D raycast, MediaPipe selfie multiclass, isteğe bağlı torch CUDA.

**Kaynak (spec):** Kullanıcı isteği (2026-12-06, ekran görüntüsü: "Öncesi" görünümünde tepe koyu) + PLAN.md Faz 3 "Saç hacmi (isteğe bağlı)" + PLAN.md B Faz 2 madde 4 "Boşluklar" + `docs/A-geometri.md` Faz 3 ilk madde + aşağıdaki "Kök neden".

---

## Kök neden (inceleme sonucu)

Ekrandaki siyahlık bir hata değil, bilerek açık bırakılmış **"buzzcut" (3 numara) kipi**. `bake_texture` bunu varsayılan olarak açıyor: `buzzcut_scalp = ctx.debug.get("buzzcut_scalp", True)` (`backend/pipeline/texture.py:1771`).

1. **Saç pikselleri ağırlıktan atılıyor.** `compute_person_and_hair_masks(exclude_hair_from_skin=True)` kişi maskesine saçı koymuyor (`texture.py:394-397`). Örnekleme ağırlığında saç yalnız "yüz çekirdeği"nde (kaş, sakal, favori) tutuluyor, dışında `m_drop = m_vis·(1−saç)` ile sıfırlanıyor (CPU `texture.py:529-542`, CUDA `texture.py:1185-1191`).
2. **Kafa derisinin üstü boyanıyor.** `_fill_unseen_and_dilate` içinde `_compute_smooth_scalp_weights` saç çizgisinin üstünü ve kafa arkasını a≈1 ağırlıkla `_synthesize_scalp_texture`'ın düz koyu "kısa saç" rengiyle **fotoğrafta görülen texel'lerin de üstüne** boyuyor (`texture.py:985-1010`). Ekranda gerçek saç yalnız a<1 olan alın üstü geçiş şeridinde kalıyor.
3. **Geometri kel kafa.** FLAME kafatası saçın hacmini taşımıyor; siluet saçın içinde kalıyor (A dosyası: "mesh tepesi saçın içinde (beklenen)"). Bu, dokuyu düzeltince "fotoğraftaki saç kafatasına boyanmış" görünümünü bırakır; hacim Parça 2'nin işi.

Ön yüz (C) bu konuda hiçbir şey yapmıyor; `frontend/` değişmeyecek.

## Main güncellemesi (2026-12-06, `127ff19`, PR #21 pipeline-v2)

- Değişen dosyalar yalnız burun tarafı: `nose.py`, `nose_contour.py`, `nose_free.py`, `nose_modes.py`, `silhouette.py`. `texture.py`, `fit.py`, `runner.py`, `context.py` değişmedi; bu plandaki satır numaraları geçerli.
- `silhouette.py`'ye `refine_nose_contour_rgb` eklendi, `fit_profile_camera`'ya burun ucu kayma koruması geldi. Planın kullandığı `categories`, `person_mask`, `render_mask`, `R_FRONT`, `_rot_y`, `available` aynı.
- Burun modları artık güncel köşelerden kuruluyor (`nose_modes.build(flame, v_ref=verts, ...)`), ama yalnız burun köşelerinde. Saç hacminin burundan önce çalışması güvenli; Görev 5 Adım 5'teki "burun sayıları ±0,05 mm" kontrolü yine yapılır.
- Main'e girmemiş dallar: `fix/goz-oturtma` (Ayberk) yalnız `fitting.py`'de göz bölgesini değiştiriyor; `fit.py` ve kafa derisiyle çakışmıyor. `feat/burun-v2` ve `fix/profil-sacsiz-kontur`'un `silhouette.py` değişiklikleri main'de zaten var ya da planın kullanmadığı fonksiyonlarda.

## Süre etkisi (ölçüldü, RTX 3060 dizüstü)

Güncel main, `data/yuz-tuna` (5 foto + video, 15 görünüm), ısınmış sunucu gibi ikinci çalıştırma: **toplam 12,2 sn**. Aşamalar: noktalar 0,6, geometri 6,2 (burun 4,6), doku 5,0, dışa aktarma 0,3 sn.

| Parça | Ek iş | Ölçüm | Ek süre |
| --- | --- | --- | --- |
| 1 (doku) | dolgu alfası + görülen saç medyanı | 49 ms | +0,05 sn |
| 1 (doku) | kafa derisi ağırlığı: bugün dolguda numpy ile 176 ms, CUDA'da 3 ms | −173 ms | −0,17 sn |
| 1 toplam | | | **≈ −0,1 sn** (CUDA'da biraz hızlanır; CPU yolunda +0,1 sn) |
| 2 (hacim) | segmentasyon, görünüm başına (modelin kendisi; 1000 px'te 134, 512 px'te 103 ms) | 3 × 103 ms | +0,31 sn |
| 2 (hacim) | 3 yineleme × (3 görünüm render 9 ms + normaller 1,5 + `lsq_linear` 2 ms), SDF 1,5 ms/görünüm | ≈ 95 ms | +0,10 sn |
| 2 toplam | 3 fotoğraf görünümüyle | | **≈ +0,4 sn** (6 görünümde ≈ +0,8) |

**Sonuç:** 12,2 sn → yaklaşık **12,5 sn (+%3)**. 60 sn sınırına ve geometri < 10 sn hedefine etkisi yok.

Bu ölçümlerden çıkan kararlar (görevlere işlendi):
- CUDA yolunda kafa derisi ağırlığı torch'ta hesaplanır ve numpy'a çevrilip dolguya da verilir. CPU yolunda bir kez hesaplanıp `_hair_keep_weight` ile dolgu arasında paylaşılır.
- Saç hacmi yalnız oturtma kamerası olan **fotoğrafları** kullanır (en çok 4); 2'den az fotoğraf varsa video kareleri eklenir. Segmentasyon görüntüsü uzun kenar **512 px** (model zaten 256×256 çalışıyor; 512 px'te kafa ≈ 0,7 mm/px, 35 mm tavana göre yeterli).
- İsteğe bağlı, Yasin'le: doku aşaması aynı fotoğrafları yeniden segmente ediyor. Sonucu paylaşmak ≈ 0,3 sn kazandırır, ama `texture.py` ve `View` sözleşmesine dokunduğu için bu plana alınmadı.

## Sahiplik ve sıra

| Parça | Dosyalar | Sahibi | Not |
| --- | --- | --- | --- |
| 1. Gerçek saç dokusu | `backend/pipeline/texture.py`, yeni `backend/tests/test_hair_texture.py` | **Yasin (B)** | Başlamadan Yasin'in onayı ya da işi Yasin'in yapması gerekiyor. Dal: `feat/sac-dokusu` |
| 2. Saç hacmi | yeni `backend/pipeline/hair_volume.py`, `backend/pipeline/fit.py`, yeni `backend/tests/test_hair_volume.py`, `docs/A-geometri.md` | **Tuna (A)** | A dosyasındaki açık Faz 3 maddesi. Dal: `feat/a-sac-hacmi` |

Önce Parça 1 (isteğin kendisi), sonra Parça 2. İkisi farklı dosyalara dokunuyor ve paralel yürüyebilir.

## Genel kurallar

- Birim metre; Y yukarı, +Z yüzün baktığı yön, +X kişinin solu.
- FLAME topolojisi sabit: 5023 köşe ve köşe numaraları değişmez, yalnız konumlar değişir. Çapalar (yüz) yerinden oynamaz.
- Gizlilik: yüz fotoğrafı, video ve üretilen model repoya, buluta ya da AI asistanına girmez. Testler yalnız sentetik veri kullanır. Gerçek veride asistan tarafında yalnız sayısal çıktı okunur, görsel kontrolü Tuna/Yasin yapar.
- Kapatma anahtarları: `BURUN_HAIR_TEXTURE=buzzcut` → eski doku davranışı (`ctx.debug["buzzcut_scalp"]` hâlâ önceliklidir); `BURUN_HAIR=0` → saç hacmi kapalı. **Uygulama sonrası karar (2026-12-06):** saç hacmi varsayılan kapalı, `BURUN_HAIR=1` ya da `force` ile açılır; yuz-tuna'da zorla uygulanınca burun ince ayarı kötüleşti (profil öncesi 1,96 → 4,18 mm, son 0,95 → 1,06 mm). Bu yüzden "Süre etkisi" tablosundaki Parça 2 maliyeti (+0,4 sn) varsayılan akışta yok.
- Güvenli modda saç hacmi çalışmaz.
- Süre (taban: güncel main 12,2 sn, bkz. "Süre etkisi"): saç hacmi < 500 ms, doku aşaması CUDA'da uzamaz (CPU yolunda en çok +0,15 sn), geometri toplamı < 10 sn.
- Testler betik biçiminde (pytest yok): `.venv\Scripts\python -m backend.tests.<ad>`. Her test dosyasında `main()` tüm `test_*` fonksiyonlarını çağırır ve `OK` yazar.
- Doku testleri hem CPU yolunda (`texture._HAS_CUDA = False`) hem de CUDA varsa CUDA yolunda geçmeli.
- Commit mesajlarında Claude atfı yok.
- `runner.py` (D), `frontend/` (C) değişmez. `texture.py` yalnız Yasin'in onayıyla değişir.

## İnceleme odağı

1. **Uzun saç omuza iniyor** (önden baş maskesi kulak altına kadar geniş) → hacim kulak/ense bölgesini şişirmez, tavan 35 mm aşılmaz. Test: Görev 4 `test_long_hair_capped`.
2. **Kel ya da çok kısa saç** → hacim ≈ 0; görülmeyen tepe saç rengiyle değil kafa derisinde görülen renkle (ten) dolar. Test: Görev 2 `test_bald_head_fills_with_skin`, Görev 4 `test_bald_no_change`.
3. **Saç kulağın üstüne düşüyor** → kulak kepçesine saç rengi sızmaz (kulak maskesi korunur). Test: Görev 1 `test_hair_keep_weight`.
4. **Perçem alnı kapatıyor** → alın, kaş ve yüz çekirdeği bugünkü gibi kalır, hacim alında 0. Test: Görev 1 `test_hair_keep_weight` (yüz çekirdeği), Görev 3 `test_scalp_weights` (alın/yüz köşesi yok).
5. **Tek görünüm ya da kamerasız şablon akışı** → doku yine çalışır; hacim farklı açıdan en az 2 görünüm yoksa uygulanmaz ve nedenini yazar. Test: Görev 2 sentetik testleri tek ön görünüm ve şablon köşeleriyle; Görev 4 `test_needs_two_views`.

---

## Parça 1: Doku (texture.py, Yasin'in onayıyla)

Ortak sentetik veri (`backend/tests/test_hair_texture.py`'nin başında, Görev 1 Adım 1'de yazılır):

- `V0, F = uv_cache.load_obj_geometry(uv_cache.DEFAULT_BASE_OBJ)` (şablon kafa).
- `_synthetic_front_view(hair: bool) -> CameraView`: görüntü 900×1200, `R = diag(1, −1, −1)`, `t = [0, −0.01, 0.6]`, `f = 1500`, `cx = 450`, `cy = 600`, `is_front=True`. Üçgenler kamera derinliğine göre uzaktan yakına `cv2.fillPoly` ile boyanır. Ağırlık merkezi `y > 0.082 − 1.15·x² − 0.16·clip(0.010 − z, 0, 0.08)` ise ve `hair=True` ise üçgen saç bölgesidir, değilse ten `(200, 160, 140)`. Saç bölgesindeki pikseller sütuna göre çizgili: `(x // 6)` çiftse `(40, 30, 25)`, tekse `(90, 70, 55)`. `person_mask` = baş render maskesi, `hair_mask` = saç bölgesi (ikisi de float32), `hair_color_rgb = (65, 50, 40)` (saçsızda `None`).
- Modül düzeyinde: `TPL = build_or_load_uv_template()`, `RC = build_or_load_uv_raster_cache(TPL, 2048)`, `POS, NRM = sample_texel_geometry(V0, TPL, RC)`.
- `_paths() -> list[bool]`: `[False]`, CUDA varsa `[False, True]`.
- `_front_scalp_sel(pos, nrm)`: `(_compute_smooth_scalp_weights(pos) > 0.5) & (nrm[:, 2] > 0.5) & (pos[:, 1] > 0.09)` (önden iyi görülen tepe önü).
- `_back_sel(pos)`: `(pos[:, 2] < −0.10) & (pos[:, 1] > 0.02)` (önden hiç görülmeyen kafa arkası).
- `_lum(rgb) = 0.299 R + 0.587 G + 0.114 B`.

### Görev 1: Kafa derisinde saçı tutan ağırlık kuralı

**Dosyalar:**
- Değişiklik: `backend/pipeline/texture.py:464-579` (`_sample_view_colors_and_weights`), `:1054-1212` (`_blend_multiview_cuda`), `:1356-1421` (`blend_multiview_texture` çağrıları)
- Test: `backend/tests/test_hair_texture.py` (yeni)

**Arayüzler:**
- Üretir: `_hair_keep_weight(pos: np.ndarray, ear_mask: np.ndarray | None, buzzcut_scalp: bool, scalp_w: np.ndarray | None = None) -> np.ndarray`, (N,) float32, [0, 1].
  - `buzzcut_scalp=True`: bugünkü `face_core_w` (kulak çarpanı dahil), sayısı sayısına aynı.
  - `False`: `max(face_core_w, scalp_w) × (1 − clip((ear − 0.35) / 0.55, 0, 1))`; `scalp_w` verilmezse `_compute_smooth_scalp_weights(pos, ear_mask)`.
- CPU yolu: `blend_multiview_texture` `scalp_w`'yi bir kez hesaplar, `_hair_keep_weight`'e ve dolguya (Görev 2) verir; `_sample_view_colors_and_weights(..., hair_keep: np.ndarray | None = None)` `face_core_w` yerine `hair_keep[vis_idx]` kullanır.
- CUDA yolu: `_blend_multiview_cuda(..., buzzcut_scalp: bool = True)` aynı formülü torch'ta hesaplar (bugünkü `face_core_w_all` gibi; `_compute_smooth_scalp_weights`'in torch karşılığı `_scalp_weights_torch(pos_t, ear_t)` olarak yanına yazılır) ve dönüşüne üçüncü değer olarak `scalp_w` numpy dizisini ekler: `-> tuple[np.ndarray, np.ndarray, np.ndarray]`. Dolgu bunu yeniden hesaplamaz (ölçüldü: numpy 176 ms, torch 3 ms).

- [ ] **Adım 1: Ortak sentetik veriyi ve eski davranışı sabitleyen testi yaz** (`texture.py`'ye dokunmadan)

```python
def test_buzzcut_output_unchanged():
    for cuda in _paths():                       # [False] + ([True] if torch.cuda.is_available())
        texture._HAS_CUDA = cuda
        tex, _ = blend_multiview_texture(V0, [_synthetic_front_view(hair=True)], buzzcut_scalp=True)
        gold = ROOT / "workspace" / "debug" / f"hair_golden_{'cuda' if cuda else 'cpu'}.npy"
        if not gold.exists():
            gold.parent.mkdir(parents=True, exist_ok=True); np.save(gold, tex); continue
        assert np.abs(tex.astype(int) - np.load(gold).astype(int)).max() <= 1
```

- [ ] **Adım 2: Değişmemiş kodda çalıştır, altın dosyaları oluştur**

Çalıştır: `.venv\Scripts\python -m backend.tests.test_hair_texture`
Beklenen: `OK`; `workspace\debug\hair_golden_cpu.npy` (ve CUDA varsa `_cuda`) oluştu. Sentetik veri, yüz içermez; klasör gitignore'da.

- [ ] **Adım 3: Ağırlık kuralı testini yaz**

```python
def test_hair_keep_weight():
    pos = np.array([[0.0, 0.13, -0.02],    # tepe
                    [0.0, 0.00, 0.09],     # yüz çekirdeği
                    [0.085, 0.0, -0.05]],  # kulak
                   np.float32)
    ear = np.array([0.0, 0.0, 1.0], np.float32)
    off = _hair_keep_weight(pos, ear, buzzcut_scalp=False)
    on = _hair_keep_weight(pos, ear, buzzcut_scalp=True)
    assert off[0] > 0.99 and on[0] < 0.01   # tepede saç: yeni kural tutar, eski atar
    assert off[1] > 0.99 and on[1] > 0.99   # yüz çekirdeği iki kipte korunur (odak 4)
    assert off[2] < 0.01 and on[2] < 0.01   # kulak kepçesine saç sızmaz (odak 3)

def test_scalp_weights_torch_matches_numpy():
    if not torch.cuda.is_available():
        return
    ear = texture._build_uv_ear_mask(TPL, RC, POS, 2048)
    ref = _compute_smooth_scalp_weights(POS, ear_mask=ear)
    got = _scalp_weights_torch(torch.from_numpy(POS).cuda(), torch.from_numpy(ear).cuda()).cpu().numpy()
    assert np.abs(got - ref).max() <= 1e-5
```

- [ ] **Adım 4: Çalıştır, başarısız olduğunu gör**

Beklenen: `ImportError: cannot import name '_hair_keep_weight'`.

- [ ] **Adım 5: `_hair_keep_weight`'i yaz, CPU ve CUDA yollarına bağla**

CPU'daki `face_core_w` hesabı (`texture.py:528-539`) bu fonksiyona taşınır. CUDA'da `face_core_w_all` (`:1076-1084`) yanına `_scalp_weights_torch` ve aynı birleştirme gelir; `scalp_w` bir kez `.cpu().numpy()` ile döner.

- [ ] **Adım 6: Çalıştır, geçtiğini gör**

Beklenen: `OK` (altın dosyayla en büyük fark ≤ 1, yani buzzcut kipi değişmedi).

- [ ] **Adım 7: Commit**

```powershell
git add backend/pipeline/texture.py backend/tests/test_hair_texture.py
git commit -m "B: saç ağırlık kuralı tek fonksiyonda (_hair_keep_weight), buzzcut kipi aynı"
```

### Görev 2: Sentetik boyayı yalnız görülmeyen yere uygula, varsayılanı gerçek saç yap

**Dosyalar:**
- Değişiklik: `backend/pipeline/texture.py:829-1027` (`_fill_unseen_and_dilate`), `:1356-1481` (`blend_multiview_texture`: varsayılan, istatistik), `:1750-1866` (`bake_texture`: varsayılan + ortam değişkeni)
- Test: `backend/tests/test_hair_texture.py`

**Arayüzler:**
- Tüketir: `_hair_keep_weight` (Görev 1).
- Üretir:
  - `_scalp_fill_alpha(a_tex: np.ndarray, seen_texels: np.ndarray, dist_px: np.ndarray, buzzcut_scalp: bool) -> np.ndarray`: buzzcut → `a_tex` (bugünkü). Gerçek saç → `a_tex × smoothstep(clip(dist_px / FILL_RAMP_PX, 0, 1))`, `FILL_RAMP_PX = 24`. Görülen texel'de `dist_px = 0`, yani α = 0: fotoğraf korunur. Görülen kenarın yakınında pull-push dolgusu kalır, uzaklaştıkça sentetik saç dokusu gelir.
  - `_fill_unseen_and_dilate(..., scalp_w: np.ndarray | None = None, stats: dict | None = None)`: `a_tex = scalp_w` (verilmezse bugünkü gibi hesaplanır); `stats["scalp_photo_pct"] = 100 × ortalama(α < 0.5)`, `a_tex > 0.5` texel'leri üzerinde.
  - Gerçek saç kipinde dolgu rengi: `a_tex > 0.5` olan görülen texel'lerin medyanı (en az 200 texel), yoksa `hair_color_rgb`, yoksa `(62, 48, 40)`. Böylece kel kafada tepe tenle dolar (odak 2). Buzzcut kipinde bugünkü renk mantığı aynen kalır.
  - `blend_multiview_texture(buzzcut_scalp: bool = False, ...)`, `stats["scalp_photo_pct"]` ve `stats["hair_mode"]` (`"photo"` ya da `"buzzcut"`) döner.
  - `bake_texture`: `buzzcut_scalp = bool(ctx.debug.get("buzzcut_scalp", os.environ.get("BURUN_HAIR_TEXTURE") == "buzzcut"))`.

- [ ] **Adım 1: Testleri yaz**

```python
def _at(tex, sel):
    return tex[RC.py[sel], RC.px[sel]].astype(np.float32)

def test_scalp_shows_photo_hair():
    sel = _front_scalp_sel(POS, NRM)
    for cuda in _paths():
        texture._HAS_CUDA = cuda
        t_off, s_off = blend_multiview_texture(V0, [_synthetic_front_view(True)], buzzcut_scalp=False)
        t_on, s_on = blend_multiview_texture(V0, [_synthetic_front_view(True)], buzzcut_scalp=True)
        assert s_on["scalp_photo_pct"] <= 1.0
        assert s_off["scalp_photo_pct"] >= s_on["scalp_photo_pct"] + 25.0
        assert _lum(_at(t_off, sel)).std() > 12.0   # çizgili gerçek saç
        assert _lum(_at(t_on, sel)).std() < 8.0     # eski kip: düz renk
        assert s_off["hair_mode"] == "photo"

def test_unseen_back_filled_with_hair_tone():
    for cuda in _paths():
        texture._HAS_CUDA = cuda
        t, _ = blend_multiview_texture(V0, [_synthetic_front_view(True)], buzzcut_scalp=False)
        assert 25.0 <= _lum(_at(t, _back_sel(POS))).mean() <= 90.0   # siyah değil, görülen saçın tonunda

def test_bald_head_fills_with_skin():
    for cuda in _paths():
        texture._HAS_CUDA = cuda
        t, _ = blend_multiview_texture(V0, [_synthetic_front_view(False)], buzzcut_scalp=False)
        assert _lum(_at(t, _back_sel(POS))).mean() >= 140.0
```

- [ ] **Adım 2: Çalıştır, başarısız olduğunu gör**

Beklenen: `KeyError: 'scalp_photo_pct'`.

- [ ] **Adım 3: `_scalp_fill_alpha`'yı yaz, `_fill_unseen_and_dilate`'in buzzcut bloğunu (`:985-1010`) ona göre düzenle, istatistikleri ve varsayılanları ekle**

Kişi maskesinde saç: `exclude_hair_from_skin=buzzcut_scalp` zaten iki çağrıda var (`:1392`, `:1845`); yalnız varsayılan değişiyor. `dist_px` için `_fill_unseen_and_dilate`'te hesaplanan `dist_full` kullanılır.

- [ ] **Adım 4: Çalıştır, geçtiğini gör**

Beklenen: `OK` (Görev 1 testleri de geçiyor).

- [ ] **Adım 5: Gerçek veride sayısal kontrol** (Tuna/Yasin kendi makinesinde, fotoğraflar asistana gitmez)

Çalıştır: `.venv\Scripts\python -m backend.tests.test_db_pipeline --input-dir data/yuz-tuna --out-dir workspace/debug/sac_photo`, sonra `$env:BURUN_HAIR_TEXTURE="buzzcut"` ile aynı komut `--out-dir workspace/debug/sac_buzz` ile.
Beklenen: `model.json` → `texture_stats.scalp_photo_pct` foto kipinde buzzcut kipinden en az 30 puan yüksek; `stage_times_ms.texture` main'deki 5,0 sn'den uzun değil (CUDA).

- [ ] **Adım 6: Görsel kontrol** (ön yüzde iki modeli "Öncesi" görünümünde aç)

Kontrol listesi: tepe önü gerçek saç; kulak kepçesinde saç lekesi yok; perçem/alın/kaş/favori eskisi gibi; tepe arkasında renk sıçraması ya da sert bant yok. Tepede sentetik alan hâlâ büyük görünürse tek ayar: kafa derisi texel'lerinde açı üssü 3 → 2 (yalnız `a_tex > 0.5` olan yerde). Ayar yapılırsa Adım 4 ve 5 yeniden çalıştırılır.

- [ ] **Adım 7: Commit**

```powershell
git add backend/pipeline/texture.py backend/tests/test_hair_texture.py
git commit -m "B: kafa derisinde fotoğraftaki saç; sentetik saç yalnız görülmeyen yerde (BURUN_HAIR_TEXTURE=buzzcut eski kip)"
```

---

## Parça 2: Saç hacmi (A)

Ortak sentetik veri (`backend/tests/test_hair_volume.py`):

- `V0, F` şablon; `N0 = uv_cache.compute_vertex_normals(V0, F)`.
- `_cam(yaw_deg) -> dict`: `R = silhouette.R_FRONT @ silhouette._rot_y(yaw_deg)`, `t = [0, −0.01, 0.6]`, `f = 1500`, `cx = 450`, `cy = 600`, `width = 900`, `height = 1200`.
- `_mask(V, cam) -> np.ndarray`: izdüşüm + `silhouette.render_mask`.
- `_obs(V, yaws) -> list[HeadObs]`: her açı için `HeadObs(view_id, _mask(V, cam), R, t, f, cx, cy)`.
- `_true_volume() -> (V_true, idx, w, δ)`: `idx, w = scalp_weights()`; `δ = 0.012 × smoothstep((V0[idx, 1] + 0.04) / 0.10)` m (tepede 12 mm); `V_true = V0` kopyası, `V_true[idx] += (w × δ)[:, None] × N0[idx]`.

### Görev 3: Kafa derisi ağırlığı ve baş gözlemi

**Dosyalar:**
- Yeni: `backend/pipeline/hair_volume.py`
- Test: `backend/tests/test_hair_volume.py` (yeni)

**Arayüzler:**
- Üretir:
  - `scalp_weights() -> tuple[np.ndarray, np.ndarray]` (`lru_cache`): `idx` (N,) int64, `w` (N,) float64. Taban: `FLAME_masks["scalp"]` ∩ (şablonda `y > SCALP_MIN_Y = −0.040`), eksi `face`, `forehead`, `left_ear`, `right_ear`, `neck` maskeleri. `w = smoothstep(d_mm / FALLOFF_MM)`, `FALLOFF_MM = 15`; `d_mm` şablon kenar grafiğinde tabanın dışındaki köşelerden Dijkstra mesafesi. `edge_graph` ve `smoothstep` `backend/tools/make_nose_mask.py:74-85`'ten kopyalanır (pipeline tools'u içe aktarmaz).
  - `@dataclass HeadObs: view_id: str; mask: np.ndarray (H, W) bool; R: np.ndarray; t: np.ndarray; f: float; cx: float; cy: float`.
  - `observe_head(view_id: str, rgb: np.ndarray, cam: dict, max_side: int = 512) -> HeadObs`: görüntü uzun kenarı `max_side`'a küçültülür (`cv2.INTER_AREA`), kamera `img_w / cam["width"]` ile ölçeklenir; maske `silhouette.person_mask(silhouette.categories(rgb), head_only=True)`. 512 px ölçüme dayanıyor: segmentasyon 103 ms (1000 px'te 134), render 9 ms, SDF 1,5 ms.

- [ ] **Adım 1: Testi yaz**

```python
def test_scalp_weights():
    idx, w = scalp_weights()
    m = pickle.load(open(ROOT / "assets/flame/FLAME_masks.pkl", "rb"), encoding="latin1")
    face_like = np.concatenate([m[k] for k in ("face", "forehead", "left_ear", "right_ear", "neck")])
    assert len(idx) > 300 and w.min() >= 0.0 and w.max() <= 1.0
    assert not np.isin(idx, face_like).any()              # alın/yüz/kulak oynamaz (odak 4)
    assert w[np.argmax(V0[idx, 1])] > 0.99                # tepe tam ağırlıklı
```

- [ ] **Adım 2: Çalıştır, başarısız olduğunu gör**

Çalıştır: `.venv\Scripts\python -m backend.tests.test_hair_volume`
Beklenen: `ModuleNotFoundError: backend.pipeline.hair_volume`.

- [ ] **Adım 3: `scalp_weights`, `HeadObs`, `observe_head`'i yaz**

`observe_head` segmentasyon istediği için sentetik testi yok; Görev 5'in gerçek veri adımında denenir.

- [ ] **Adım 4: Çalıştır, geçtiğini gör.** Beklenen: `OK`.

- [ ] **Adım 5: Commit**

```powershell
git add backend/pipeline/hair_volume.py backend/tests/test_hair_volume.py
git commit -m "A: saç hacmi için kafa derisi ağırlığı ve baş gözlemi"
```

### Görev 4: Kafa derisini siluete şişiren çözücü

**Dosyalar:**
- Değişiklik: `backend/pipeline/hair_volume.py`
- Test: `backend/tests/test_hair_volume.py`

**Arayüzler:**
- Tüketir: `scalp_weights`, `HeadObs` (Görev 3).
- Üretir: `inflate_scalp(verts: np.ndarray, faces: np.ndarray, obs: list[HeadObs]) -> tuple[np.ndarray, dict]`. Yeni köşeler (5023, 3) ve rapor: `{"applied": bool, "reason": str (uygulanmadıysa), "views": int, "iou_before": [float], "iou_after": [float], "max_mm": float, "mean_mm": float, "lap_mm": float}`.
- Sabitler: `MAX_MM = 35.0`, `TRIM_MM = 45.0`, `HAIR_DATA_MIN_Y = 0.02`, `LAMBDA_LAP = 10.0`, `MU = 0.01`, `ITERS = 3`, `SIL_NDOTV = 0.25`, `MIN_IOU_GAIN = 0.002`, `MAX_LAP_MM = 3.0`, `MIN_YAW_SPREAD = 25.0`.

Yöntem (imza bunu belirlemiyor):
1. Bilinmeyen: kafa derisi köşesi başına `δ_i ≥ 0` (saç kafatasını küçültmez). Uygulanan yer değiştirme `w_i δ_i n_i`; `n_i` güncel köşe normali (`uv_cache.compute_vertex_normals`).
2. Görüntü verisi: her görünümde `sdf = distanceTransform(~mask) − distanceTransform(mask)` (px, dışarısı +) ve `np.gradient(sdf)`.
3. Her yinelemede, her görünümde siluet köşeleri: `w > 0.05`, `|n·kameraya_yön| < SIL_NDOTV`, şablon `y > HAIR_DATA_MIN_Y` (kulak üstü; altta uzun saç verisi kullanılmaz, odak 1), izdüşümü model maskesinin kenarına 2 px'ten yakın.
4. Satır: `a = ∇sdf(p_i) · (∂p/∂X · w_i n_i)` (analitik perspektif türevi, `nose_free` ile aynı), `b = −sdf(p_i)`. İkisi de `mm_per_px_i = z_i / f · 1000` ile mm'ye çevrilir. `|b| > TRIM_MM` olan satır atılır (yanlış segmentasyon, at kuyruğu).
5. Yığın: veri satırları + `√LAMBDA_LAP · L` (kafa derisi köşelerinde düzgün Laplace; dış komşular 0; `nose_free._laplacian` kalıbı) + `√MU · I`. Çözüm `scipy.optimize.lsq_linear(A, b, bounds=(0, MAX_MM / 1000), method="trf", lsmr_tol="auto")`. Her yinelemede toplam δ yeniden doğrusallaştırılarak çözülür.
6. IoU yalnız alın üstü satırlarda (yüz maskesi köşelerinin izdüşümündeki en üst satırın üstü) ölçülür: uzun saç ve gövde ölçüye girmez.
7. Kapılar: yaw'ları en az `MIN_YAW_SPREAD` farklı en az 2 görünüm yoksa `applied=False, reason="en az iki farklı açıdan görünüm gerekli"`. Ortalama IoU kazancı `< MIN_IOU_GAIN` ya da `lap_mm > MAX_LAP_MM` ise uygulanmaz (`reason` yazılır, giriş köşeleri aynen döner).

- [ ] **Adım 1: Testleri yaz**

```python
def test_recovers_known_volume():
    V_true, idx, w, d_true = _true_volume()
    V, rep = inflate_scalp(V0, F, _obs(V_true, (0.0, 45.0, -45.0)))
    assert rep["applied"] and min(rep["iou_after"]) >= 0.98
    assert all(a >= b for a, b in zip(rep["iou_after"], rep["iou_before"]))
    d_est = np.einsum("ij,ij->i", V[idx] - V0[idx], N0[idx])
    strong = w > 0.5
    assert np.median(np.abs(d_est[strong] - (w * d_true)[strong])) <= 0.0025
    others = np.setdiff1d(np.arange(5023), idx)
    assert np.abs(V[others] - V0[others]).max() == 0.0

def test_bald_no_change():                                    # odak 2
    V, rep = inflate_scalp(V0, F, _obs(V0, (0.0, 45.0, -45.0)))
    assert (not rep["applied"]) or np.linalg.norm(V - V0, axis=1).max() <= 0.001

def test_long_hair_capped():                                  # odak 1
    V_true, idx, _, _ = _true_volume()
    obs = _obs(V_true, (0.0, 45.0, -45.0))
    for o in obs:  # kulak hizasından aşağı iki yanda 60 px saç perdesi
        _add_side_curtains(o, V0, width_px=60)
    V, rep = inflate_scalp(V0, F, obs)
    disp = np.linalg.norm(V - V0, axis=1)
    assert rep["max_mm"] <= 35.0
    assert disp[V0[:, 1] < -0.02].max() <= 0.005

def test_needs_two_views():                                   # odak 5
    V_true, *_ = _true_volume()
    V, rep = inflate_scalp(V0, F, _obs(V_true, (0.0,)))
    assert not rep["applied"] and "görünüm" in rep["reason"]
    assert np.array_equal(V, V0)
```

`_add_side_curtains(o, V0, width_px)`: şablonun kulak köşelerinin (`left_ear`/`right_ear`) o görünümdeki en üst satırından görüntü altına kadar, baş maskesinin sol ve sağ kenarına bitişik `width_px` genişliğinde dikdörtgenleri `o.mask`'e ekler.

- [ ] **Adım 2: Çalıştır, başarısız olduğunu gör.** Beklenen: `ImportError: cannot import name 'inflate_scalp'`.

- [ ] **Adım 3: `inflate_scalp`'ı yukarıdaki yöntemle yaz**

- [ ] **Adım 4: Çalıştır, geçtiğini gör**

Beklenen: `OK`; çağrı başına süre < 300 ms (`time.perf_counter` ile testte yazdırılır).

- [ ] **Adım 5: Commit**

```powershell
git add backend/pipeline/hair_volume.py backend/tests/test_hair_volume.py
git commit -m "A: kafa derisini baş siluetine şişiren sınırlı çözücü (inflate_scalp)"
```

### Görev 5: Akışa bağlama, anahtar ve doküman

**Dosyalar:**
- Değişiklik: `backend/pipeline/hair_volume.py`, `backend/pipeline/fit.py:55-73`, `docs/A-geometri.md` (Durum + Faz 3 ilk madde)
- Test: `backend/tests/test_hair_volume.py`

**Arayüzler:**
- Tüketir: `observe_head`, `inflate_scalp`.
- Üretir: `refine_hair(geometry: Geometry, views: list[View], ctx: Context) -> Geometry`.
  - Atlar (köşeler aynen, `metrics["hair"] = {"applied": False, "reason": ...}`): `BURUN_HAIR=0` → `"kapalı (BURUN_HAIR=0)"`; `ctx.safe_mode` → `"güvenli mod"`; `silhouette.available()` yanlış → `"segmentasyon modeli yok"`; kamera yok → `"kamera yok"`.
  - Görünümler: `geometry.cameras` içinde `view_index`'i görüntülü bir `View`'a denk gelenler. Yalnız `kind == "image"`, en çok `MAX_VIEWS = 4` (ön fotoğraf her zaman, sonra |yaw| büyükten küçüğe). 2'den az fotoğraf varsa en keskin video kareleriyle 3'e tamamlanır. Segmentasyon görünüm başına ~100 ms olduğu için sınır süreyi tutuyor.
  - `metrics["hair"]` = `inflate_scalp` raporu + `"ms"`. Her istisna yakalanır, oturtma asla düşmez.
  - `fit.fit_geometry` içinde `fit_from_views`'tan hemen sonra, `write_flame_glb`'den önce çağrılır: `geometry.glb` de hacimli olur. Burun ince ayarı (runner'da sonra) hacimli kafayla çalışır; kafa derisi ağırlığı alında 0 olduğu için burun bandı değişmez. `runner.py`'ye dokunulmaz.

- [ ] **Adım 1: Testleri yaz**

```python
def _ctx(safe: bool) -> Context:
    tmp = ROOT / "workspace" / "debug" / "hair_test"
    return Context("hair_test", out_dir=tmp, work_dir=tmp, safe_mode=safe)

def test_refine_hair_switches():
    g = Geometry(vertices=V0.copy(), faces=F, cameras=[], metrics={})
    os.environ["BURUN_HAIR"] = "0"
    assert np.array_equal(refine_hair(g, [], _ctx(False)).vertices, V0)
    assert g.metrics["hair"]["reason"] == "kapalı (BURUN_HAIR=0)"
    os.environ.pop("BURUN_HAIR")
    refine_hair(g, [], _ctx(True))
    assert g.metrics["hair"]["reason"] == "güvenli mod"
    refine_hair(g, [], _ctx(False))
    assert g.metrics["hair"]["reason"] == "kamera yok"
    assert np.array_equal(g.vertices, V0)
```

- [ ] **Adım 2: Çalıştır, başarısız olduğunu gör.** Beklenen: `ImportError: cannot import name 'refine_hair'`.

- [ ] **Adım 3: `refine_hair`'i yaz, `fit.fit_geometry`'ye bağla**

- [ ] **Adım 4: Çalıştır, geçtiğini gör.** Beklenen: `OK` (Görev 3–4 testleri de).

- [ ] **Adım 5: Gerçek veride sayısal kontrol** (Tuna, kendi makinesinde)

Sunucuyu ya da `test_db_pipeline`'ı `data/yuz-tuna` ile iki kez çalıştır: normal ve `$env:BURUN_HAIR="0"`.
Beklenen (`model.json` → `metrics`):
- `hair.applied = true`, `hair.iou_after` her görünümde `iou_before`'dan büyük, `hair.max_mm ≤ 35`, `hair.ms < 500`.
- `nose.*` sayıları (profil farkı, burun noktası hatası) iki çalıştırmada en çok 0,05 mm farklı.
- `stage_times_ms.geometry` artışı < 500 ms (main tabanı 6,2 sn; beklenen ≈ 6,6 sn).

- [ ] **Adım 6: Görsel kontrol** ("Öncesi", "Fotoğrafla örtüşme" ve alttan görünüm)

Kontrol listesi: tepe ve yan siluet fotoğraftaki saçla örtüşüyor; kulak, ense, alın yerinde; sivri uç, basamak ya da çatlak yok (A5). Sorun varsa yalnız sabitler (`MAX_MM`, `LAMBDA_LAP`, `HAIR_DATA_MIN_Y`) ayarlanır; Adım 4–5 yeniden.

- [ ] **Adım 7: `docs/A-geometri.md`'yi güncelle**

Faz 3 "Saç hacmi" maddesi `[x]` olur; altına bir satır: yöntem, anahtar `BURUN_HAIR=0`, yuz-tuna sayıları (IoU önce→sonra, max mm, ms). "Son güncelleme" satırı.

- [ ] **Adım 8: Commit**

```powershell
git add backend/pipeline/hair_volume.py backend/pipeline/fit.py backend/tests/test_hair_volume.py docs/A-geometri.md
git commit -m "A: saç hacmi akışta (fit sonrası, BURUN_HAIR=0 ile kapanır)"
```

---

## Bilinen sınırlar (sunumda söylenecek)

- Kafa arkasını hiçbir fotoğraf görmüyor: orası görülen saçın tonunda sentetik dokuyla dolar. Arkadan fotoğraf eklenmedikçe gerçek olamaz.
- Saç hacmi bir yüzey, tel tel saç değil. Uzun saçın omuza inen kısmı modellenmez, kafa derisi kulak hizasında biter.
- Segmentasyon 256×256 çözünürlükte çalışıyor: saç–arka plan sınırı birkaç piksel kaba.
