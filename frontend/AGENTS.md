# Ön yüz (Kişi C) — Codex için çalışma kuralları

Bu dosya ön yüz görevlerinin TEK bağlam kaynağıdır. PLAN.md'yi (563 satır) baştan okuma; yalnız prompt açıkça bir bölüm isterse o bölüme bak.

## Proje (3 satır)
Telefonla çekilmiş ön ve ±45° fotoğraflardan kişiye özgü, dokulu FLAME kafası üretilir (arka uç, Python). Ön yüz modeli gösterir, 12 burun aracıyla mm/derece düzenletir, öncesi/sonrası karşılaştırır ve dışa aktarır. 24 saatlik hackathon: çalışan ve sağlam MVP, gösteriş değil.

## Değişmez kurallar
- Düz JavaScript (ES modülleri). TypeScript, React, yeni npm bağımlılığı YOK. `three/addons/*` serbest. Kütüphaneler npm'den, CDN yok.
- Arayüz metinleri Türkçe, teknik olmayan dil. Büyük, net kontroller (hekim + hasta birlikte bakar).
- `data/`, `outputs/`, `workspace/saved/` (yüklü modeller) ve herhangi bir yüz fotoğrafı/videosu: ASLA açma, okuma, listeleme. Kişisel veri.
- Her görev sonunda `npm run build` hatasız olmalı. Değişiklikleri dosya dosya kısaca özetle.
- Motor (`src/engine/`) UI'dan bağımsız saf JS/Three.js kalır; UI (Alpine) motoru yalnız public metotlarla çağırır.
- Motora Alpine reaktif nesnesi verme: `Alpine.raw(...)` ile ham nesne ver.
- Bir public API'yi ya da JSON şemasını değiştirirsen bu dosyadaki ilgili satırı da güncelle.

## Koordinat ve birim sözleşmesi
- Sahne ve dosyalar METRE (glTF/FLAME). Kaydırıcı, ölçüm ve JSON: mm ve derece. 1 mm = 0.001.
- +Y yukarı, yüz +Z'ye bakar. +X = kişinin SOLU (`_l`), −X = kişinin SAĞI (`_r`).
- "Sağ profil (+90°)" kamerası kişinin sağında (−X) durur; burun ekranın sağına bakar.
- FLAME: 5023 vertex, sabit numaralar. Dokulu GLB'lerde UV dikişleri vertex'leri çoğaltabilir (>5023). Bu yüzden araçlar vertex numarasıyla değil ÇAPA KOORDİNATLARIYLA çalışır; aynı konumdaki kopyalar aynı hareketi alır.

## Dosya haritası
- `index.html` — tüm ekranlar (Alpine `x-data="app"`): yükleme ekranı, yüklü modeller (`screen === 'library'`) ve editör.
- `src/main.js` — Alpine `app`: ekran durumu, yükleme/kronometre, araç değerleri, geçmiş, dışa aktarma. `loadModelResult(result)` yeni taramayı ve kayıtlı modeli aynı yoldan yükler; `openSavedModel(entry)` kayıtlı ayarları uygular (geçmiş `[{}, kayıtlı]`); `persistNose()` geri al adımı yazılınca ve geri al/ileri al'da açık kayda yazar.
- `src/thumbnail.js` — `renderThumbnail(model, target)`: geçici sahnede öncesi modelin önden JPEG küçük resmi (Blob ya da null).
- `src/api.js` — arka uç istemcisi (`check`, `reconstruct`, `purge`, `outputPath`; yüklü modeller: `listModels`, `updateModel`, `uploadThumb`, `deleteModel`). Hata nesnesinde `status` (HTTP kodu) bulunur. Mock modu `?mock` (yüklü model listesi boş).
- `src/library.js` — yüklü modeller sayfasının saf yardımcıları: `formatSavedDate`, `changeLabel`, `savedResult`, `clearScenarioStorage`, `createSerialQueue`. Testi `src/library.test.js`: `TZ=Europe/Istanbul node --test src/library.test.js` (bağımlılık yok, derlemeye girmez).
- `src/config.js` — `MOCK_API`.
- `src/engine/scene.js` — `Viewer`: sahne, ışık, kamera, `loadGLB`, `loadPlaceholder`, `clearModel()`, `setView(name)`, `setLayout('split'|'curtain'|'single')`, `setCurtainPosition(fraction)`, `comparisonPasses()`, `setFraming(target, radius, view?, animate?)`, `setDifferenceMap(enabled)`, `setPhotoComparison(stage, calibration)`, `setPhotoWireframe(enabled)`, `clearPhotoComparison()`, `renderNextFrame()`, `info()`. `model` = sonrası, `beforeModel` = öncesi (asla deforme edilmez); `headMesh` ve `beforeHeadMesh` ana mesh'ler.
- `src/engine/photoCamera.js` — OpenCV kalibrasyonundan Three.js kamerası ve fotoğraf üzerinde 2B çapa izdüşümleri.
- `src/engine/differenceMap.js` — sonraki yüzey için orijinal normale izdüşürülen işaretli fark, ±4 mm.
- `src/engine/measurements.js` — `ModelMeasurements.read()`, en yakın çapa köşelerinden öncesi/sonrası ölçümleri. `src/engine/measurementGuides.js` çizgileri, `src/measurementLabels.js` panel başına etiketleri çizer.
- `src/engine/vertexPicker.js` — `VertexPicker`, karşılaştırma düzenine göre kafa mesh'inde köşe seçimi ve çapa ataması. `Viewer.onComparisonPass(pass)` ile çapa işaretleri yalnız Öncesi görünümünde çizilir. `src/pickerLabels.js` bunların HTML etiketlerini çizer.
- `src/modelExport.js` — GLB, OBJ/MTL/doku ZIP’i (`exportObjZip(model)`) ve değişiklik JSON’u dışa aktarma.
- `src/pafta.js` — bağımsız sahnede altı görünüm çifti, A4 yatay PNG/PDF pafta. `createPafta({ modelLabel, … })` üst bardaki model etiketini kullanır.
- `src/engine/noseTools.js` — `NoseDeformer(mesh, toolsConfig, vertexMap?, noseMask?, modelAnchors?, flameAnchors?)`: `apply(values)` (her seferinde orijinalden hesaplar), `reset()`, `getChanges()`, `verify()` (ölçüm ve korunan noktaların yanında `max_dönüş`, `ters_dönen`).
- `vite.config.js` — `publicDir: '../assets'`; `/api`, `/outputs` ve `/saved` → `VITE_API_TARGET` (varsayılan `http://127.0.0.1:8000`). `server.host` yalnız `VITE_HOST=1` ise açık.
- `../assets/` (ortak, repo kökünde):
  - `flame_base.glb` / `.obj` — FLAME ortalama kafası (UV ve doku yok).
  - `nose_tools.json` — araç tanımları (panel buradan üretilir). `direction_from` iki çapadan yönü, `region.ramp` çizgisel artışı ve `region.tube` sabit eksen ağırlığını tanımlar. `midline_from` yüz orta hattını, `centerline` düzeltilecek burun eksenini belirler.
  - `flame_anchors.json` — çapa noktaları: `vertex`, `template_m`, `offset_from_tip_mm`.

## Çapalar
İsimler: glabella, nasion, rhinion, supratip, pronasale, columella, subnasale, labrale_superius, dorsum_r/l, alar_crest_r/l, alar_base_r/l, endocanthion_r/l (son ikisi henüz seçilmedi).
Kaynak önceliği: (a) arka ucun `model.json` → `anchors` koordinatları; (b) mesh tam 5023 vertex ise `flame_anchors.json` vertex numaralarının güncel konumu; (c) `offset_from_tip_mm` + bulunan burun ucu.
Korunan noktalar: glabella ve labrale_superius hiçbir araçta 0.1 mm'den fazla hareket etmez.

## Deformasyon kuralları
- Ağırlık: d ≤ core → 1; core < d < R → (1 − t²)³, t = (d−core)/(R−core); d ≥ R → 0 (kompakt, basamaksız).
- Tipler: `translate` (yön × değer), `symmetric_x` (x' = midX + (x−midX)·(1 + v·w/W0), orta hatta süreksizlik yok), `rotate` (pivot çapası etrafında X ekseni; POZİTİF = burun ucu YUKARI), `straighten` (% ile orta hatta çek).
- Burun maskesi (`nose_mask.json`, köşeler `vertices` alanında, eski ad `vertex_ids` da okunur): ağırlık × maske; maskesi 0 olan köşe hiç hareket etmez. Çapası maskenin geçiş bandında kalan araçta (kanat tabanı ~0,56) maske o araç için `min(1, maske / çapa maskesi)` olur; böylece çapa tam hareket eder, kilitli bölge yine kilitli kalır.
- Kabul ölçütleri: iki uç değerde üçgen ters dönmesi yok. Başlangıçta öne bakan (normal.z > 0,2), alanı 0,5 mm² üzerindeki üçgenlerin normal dönüşü 35° altında kalır. Dönme aracının sınırı mutlak araç değeri + 20° olur. Çekirdek ölçüm hatası 0,05 mm / 0,5° altında kalır.

## Arka uç API (göreli adresler)
| Uç | Girdi | Çıktı |
|---|---|---|
| POST /api/check | tek dosya (`file`) | `{slot, yaw, warnings, face_found, preview?}` — `preview`: fotoğrafın EXIF'i düzeltilmiş JPEG kopyası (data URL, uzun kenar ≤ 1280). Tarayıcı açamazsa (Chrome/Edge'de HEIC) küçük resim ve fotoğraf karşılaştırması bunu kullanır |
| POST /api/reconstruct | `files` (herhangi sıra), ops. `manual_slots` JSON | `{model_id, model_url, model_json_url?, stage_times, warnings, anchors?, saved}` — `saved: true` ise model yüklü modellere kopyalandı (aynı `model_id`) |
| GET /outputs/{id}/… | — | model.glb, model.obj + .mtl + texture.png, model.json |
| GET /api/models | — | `{models: [{id, name, created_at, updated_at, nose_values, change_count, model_url, model_json_url, thumb_url}]}`, yeniden eskiye; `thumb_url` yoksa `null` |
| PUT /api/models/{id} | JSON `{name?, nose_values?}` | güncel kayıt (ad 1–60 karakter; sıfır değerler atılır) |
| PUT /api/models/{id}/thumb | `file` (JPEG, ≤ 300 KB) | `{ok: true}` |
| DELETE /api/models/{id} | — | `{ok: true}`; bilinmeyen ya da geçersiz kimlik 404 |
| GET /saved/{id}/… | — | model.glb, model.json, thumb.jpg (yüklü model) |
| POST /api/purge | — | tüm yüklenen/üretilen veriyi ve yüklü modelleri siler |
400 yanıtında `{"detail": "..."}` aynen kullanıcıya gösterilir. Yuvalar: front, right_45, left_45, right_90, left_90, video. Formatlar: jpg, jpeg, png, heic, heif, webp, mp4, mov.

`model.json` içindeki `cameras.<yuva>` kaydı `{R, t, f, cx, cy, width, height, reproj_error_px}` alanlarını içerir. Yuvalar `front`, `left_45`, `right_45` ve varsa `right_90`, `left_90` olur. Model koordinatları GLB'deki FLAME metre koordinatlarıdır. OpenCV uzayı `Xc = R·X + t` (3×3 `R`, üç bileşenli `t`), +X sağ, +Y aşağı, +Z ileri. Sol üst başlangıçlı piksel izdüşümü `u = f·Xc.x/Xc.z + cx`, `v = f·Xc.y/Xc.z + cy`. `width` ve `height`, EXIF yönü düzeltilmiş ve küçültülmüş fotoğrafın piksel boyutlarıdır. `reproj_error_px` ortalama yeniden izdüşüm hatasıdır.

## Kronometre (F18, hız bonusu)
"3D modeli oluştur"a basınca başlar (fotoğraf kontrolü sayılmaz), model ekranda ilk kez çizildikten sonra (`renderNextFrame`) durur. Üretim sırasında yükleme ekranında canlı sayaç; editör üst barında kalıcı "Model X sn'de hazır" rozeti; Teknik sekmesinde "Süreler" (düğmeden ekrana + arka ucun `stage_times` aşamaları). "Şablonla dene" sayılmaz.

## Üretim akışı
`reconstruct(files, manualSlots, { signal, onUploadProgress, onUploaded, timeoutMs })` XMLHttpRequest ile gönderir: etiketler "Dosyalar gönderiliyor (%N)" → "Yüz şekli ve doku hesaplanıyor" → "Model ve ölçümler yükleniyor" → "Model ekrana çiziliyor". İptal düğmesi isteği keser (sunucudaki iş sürer); `RECONSTRUCT_TIMEOUT_MS` (5 dk) sonunda zaman aşımı mesajı. Video sınırı 600 MB (arka uçla aynı).

## Kamera (F7)
Otomatik kamera varsayılan olarak açık ve yalnız araç değişiminde referans görünümüne döner. Aynı araçta elle ayarlanan açı ve Yüz/Burun seçimi korunur. Referans düğmeleri otomatik kamera kapalıyken de çalışır.

## Değişiklik JSON'u (F12)
```json
{"model_id":"yuz-1","app_version":"v1.0","units":{"length":"mm","angle":"deg"},
 "changes":[{"tool":"dorsal_hump","label":"Burun sırtı kemeri","value":-2.0,"unit":"mm"}],
 "measurements":{"before":{},"after":{}},"created_at":"2026-12-06T12:34:00+03:00"}
```
Birim "°" ise JSON'da "deg". `measurements.before` ve `measurements.after` ölçülebilen yedi değeri içerir. "Model" dosyası her zaman düzenlenmemiş orijinaldir; düzenlenmiş GLB ayrı.

## 12 araç (id · ad · birim/aralık · referans görünüm · seviye)
- dorsal_hump · Burun sırtı kemeri · mm −4/+2 · profil · temel
- tip_projection · Burun ucu çıkıklığı · mm ±4 · profil, alt · temel
- tip_rotation · Burun ucu kalkıklığı · ° ±15 · profil · temel (pivot subnasale)
- tip_width · Burun ucu genişliği · mm −3/+1 · ön, alt · temel
- alar_base_width · Kanat tabanı genişliği · mm −4/+2 · ön, alt · temel
- dorsal_width · Burun sırtı genişliği · mm ±2 · ön · temel
- radix · Burun kökü · mm ±3 · profil · ek (nasion çevresinde Z)
- nose_length · Burun uzunluğu · mm ±5 · profil · ek (uç nasion→uç ekseninde, sırt doğrusal gerilir)
- columella · Delikler arası köprü · mm ±3 · profil, alt · ek (pozitif değer −Y)
- alar_flare · Kanat açıklığı · mm ±2 · alt, ön · ek (kanat kenarı dışa)
- deviation · Eğrilik düzeltme · % 0–100 · ön · ek (asimetrik kısmı yüzde kadar siler)
- supratip · Uç üstü çukurluğu · mm ±2 · profil, çapraz · ek (pozitif değer −Z)


## Tasarım ("muayene odası")
- Renkler `src/style.css` başındaki CSS değişkenlerinde: --ink #1B2430, --muted #5F6B7A, --line #D9DFE6, --surface #FFFFFF, --ground #F4F6F9, --backdrop #DCE3EA (3D alan, klinik fotoğraf fonu), --marker #5A3FA0 (cerrahi kalem moru: seçili araç, ölçüm çizgileri, "Sonrası", aktif düğmeler). Tailwind mavisi kullanılmaz.
- Yazı: Atkinson Hyperlegible Next (metin) + rakamlar için Public Sans (Atkinson'un sıfırı eğik çizgili, Ø ile karışmasın). Dosyalar `src/assets/fonts/`, lisanslar OFL. Sayılar tabular. BÜYÜK HARFLİ etiket yok; ondalık ayırıcı virgül.
- Yerleşim: üst bar · sol ray (6 görünüm, 1–6) · ortada 3D alan (yüzen araç çubuğu, alt-solda değişiklik çipleri) · sağda sekmeli panel (Araçlar / Ölçümler / Senaryolar / Teknik; ?debug=picker'da Köşe). Mobilde (<900 px) sayfa kayar: alan, ray, panel alt alta.
- Tek cesur öğe "kalem izi": `src/engine/penTrace.js`. Seçili aracın bölge ağırlıkları sonrası mesh'te yarı saydam morla görünür, 1,2 sn sonra söner. Dışa aktarma ve pafta `stripOverlays` ile bu katmanı çıkarır.
- İşlevler: Tek görünümde Boşluk basılıyken öncesi; senaryolar (en fazla 3, localStorage, JSON'a ve paftaya adı yazılır); sunum modu (Esc ile çıkış, döner tabla ~20 sn/tur, reduced-motion'da kapalı); estetik oranlar (Goode 0,55–0,60, nazolabial 90–110°, nazofrontal 115–135°); slider'a çift tık o aracı sıfırlar. Geri al: fareyle sürükleme bırakınca bir adım; klavyeyle ardışık değişiklikler (aralarında < 1 sn) tek adım, kaydırıcıdan çıkınca ya da Geri al'a basınca hemen yazılır.

## Durum (güncel tut)
Bitti: sahne, 6 görünüm (1–6 kısayol), GLB yükleme + sürükle-bırak, yan yana/perde/tek karşılaştırma, yüz ve burun kadrajı, deformasyon motoru, 12 araç, çoklu referans görünüm, geri al/ileri al/sıfırla, verify(), ölçüm çizgileri (F15), fark haritası (F16), pafta PNG/PDF (F17), mobil düzen ve dokunma kontrolleri (F19), dışa aktarma, köşe seçici, yükleme ekranı + /api/check yerleşimi + kronometre + mock, purge, fotoğrafla örtüşme görünümü (kalibre kamera, saydamlık, kenar çizgileri ve 2B çapalar), yüklü modeller (kart sayfası, açma, ad değiştirme, silme, burun ayarlarının otomatik kaydı, küçük resim; kayıtlı modelde "Fotoğraf" görünümü yok çünkü fotoğraflar saklanmıyor).
Doğrulama bekliyor: gerçek model ve fotoğraflarla örtüşme kontrolü; yüklü modellerin gerçek taramayla uçtan uca denenmesi.
Kapılar: G1 19:30 uçtan uca · G2 01:00 F1–F12 tamam · G3 06:00 özellik dondurma.
