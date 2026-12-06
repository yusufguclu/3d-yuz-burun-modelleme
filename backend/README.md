# Arka uç (FastAPI) — Kişi D

Yerel API: fotoğraf/video alır, kalite kontrol ve yuva tahmini yapar, `outputs/{id}/model.glb` üretir.
Her şey bu makinede çalışır; internete veri gitmez.

## Kurulum (bir kez)

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-cpu.txt   # GPU makinede requirements.txt (dosya başına bakın)
.\.venv\Scripts\python scripts\download_models.py   # Face Landmarker (~3,7 MB) + Pose Landmarker full (~9,4 MB) -> models/
```

Model dosyası repoya girmez (`backend/.gitignore`). Yoksa sunucu yine açılır, ama yaw hesaplanmaz.

## Çalıştırma

```powershell
cd backend
.\.venv\Scripts\python app.py                 # 127.0.0.1:8000 (varsayılan; test günü BUNU kullanın)
.\.venv\Scripts\python -m uvicorn app:app     # aynısı
```

Sağlık kontrolü: <http://127.0.0.1:8000/api/health>. `frontend/dist/` varsa (C'nin `npm run build` çıktısı)
uygulama da aynı adresten açılır: <http://127.0.0.1:8000/>.

### Geliştirmede C'nin bağlanması (yalnız takım hotspot'u)

```powershell
ipconfig                                       # hotspot bağdaştırıcısındaki IPv4, örn. 172.20.10.3
.\.venv\Scripts\python app.py --host 172.20.10.3
# ya da: $env:BURUN_HOST = "172.20.10.3"; .\.venv\Scripts\python app.py
```

- Yalnız özel ağ IP'si kabul edilir; `0.0.0.0`, `::` ve genel IP'ler reddedilir. ngrok ya da başka tünel yok.
- Windows Güvenlik Duvarı ilk açılışta izin sorabilir; yalnız **Özel ağ** için izin verin. Hotspot ağı "Genel"
  görünüyorsa bağlantı engellenebilir; ayarı kendiniz değiştirin, test günü geri alın.
- C'nin tarayıcısı `http://<D'nin IP'si>:8000/api/...` adresini çağırır. CORS yalnız localhost ve özel ağ kökenlerine açık.

### Ayarlar

| Ortam değişkeni | Komut satırı | Anlamı |
| --- | --- | --- |
| `BURUN_HOST` | `--host` | Dinlenecek IP (varsayılan 127.0.0.1) |
| `BURUN_PORT` | `--port` | Port (varsayılan 8000) |
| `BURUN_SAFE_MODE=1` | `--safe-mode` | Güvenli mod: siluet ve video kapalı. İstek başına da `safe_mode=true` |
| `BURUN_LANDMARKER=0` | — | Yüz noktalarını kapat (kontrolsüz devam; acil durum anahtarı) |
| `BURUN_MAX_UPLOAD_MB` | — | Dosya başına üst sınır (varsayılan 600) |

## API

Hatalar her zaman `{"error": "<Türkçe mesaj>", "code": "<kod>"}` biçiminde döner.
Yuva kimlikleri: `front`, `right_45`, `left_45`, `right_90`, `left_90`, `video`.

| Uç | Girdi (multipart) | Çıktı |
| --- | --- | --- |
| `GET /api/health` | — | sürüm, güvenli mod, landmarker/şablon/dist durumu, yuva listesi |
| `POST /api/check` | `file`, isteğe bağlı `slot` (kullanıcının koyduğu yuva) | `slot` (= `slot_guess`), `yaw`/`pitch`/`roll`, `width`/`height`, `face_found`, `blocking`, `error`, `warnings[]`, `warning_details[]`, `metrics`, `video`, `timings_ms`, `preview` (yalnız fotoğraf: EXIF'i düzeltilmiş JPEG data URL, uzun kenar ≤ 1280; Chrome/Edge HEIC açamadığı için ön yüz bunu gösterir) |
| `POST /api/reconstruct` | `files` (birden çok, herhangi sırada), isteğe bağlı `manual_slots` (JSON nesne, anahtar = dosya sırası: `{"0": "front", "2": "left_45"}`; eski `slots` liste biçimi de olur), `safe_mode` | `model_id`, `model_url`, `model_json_url`, `geometry_source` (`fit`/`template`/`placeholder`), `stage_times` (saniye: check, landmarks, geometry, texture, export, total), `stage_times_ms`, `total_ms`, `warnings[]`, `warning_details[]`, `views[]`, `anchors`, `cameras`, `metrics` |
| `GET /outputs/{id}/model.glb`, `model.json` | — | Üretilen dosyalar. Klasör listelenmez |
| `GET /api/models` | — | `{"models": [...]}`: yüklü modeller, yeniden eskiye. Her kayıt `id`, `name`, `created_at`, `updated_at`, `nose_values`, `change_count`, `model_url`, `model_json_url`, `thumb_url` (yoksa `null`) |
| `PUT /api/models/{id}` | JSON `{name?, nose_values?}` | güncel kayıt. Ad 1–60 karakter; `nose_values` en çok 32 anahtar, sonlu sayı (sıfırlar atılır) |
| `PUT /api/models/{id}/thumb` | `file` (JPEG, ≤ 300 KB) | `{"ok": true}` |
| `DELETE /api/models/{id}` | — | `{"ok": true}` |
| `GET /saved/{id}/model.glb`, `model.json`, `thumb.jpg` | — | Yüklü modelin dosyaları. Klasör listelenmez |
| `POST /api/purge` | — | `outputs/`, `workspace/uploads/` ve `workspace/saved/` içindeki her şeyi siler |

- **Yüklü modeller:** `/api/reconstruct` başarılı olunca model `workspace/saved/<id>/` altına kopyalanır (yanıtta
  `saved: true`; yer tutucu kafa kaydedilmez). Yalnız `model.glb`, `model.json`, burun ayarları (`state.json`) ve
  küçük resim saklanır; fotoğraf saklanmaz. Kimlik 32 küçük onaltılık karakter değilse 404.

- Uyarılar `{"code", "message"}`; kullanıcı "Yine de devam et" diyebilir. **Tek engel:** ön fotoğrafta yüz yok.
  - `/api/check`: yalnız `slot=front` gönderildiyse ve yüz yoksa `blocking: true` + `error`. İpucusuz ya da başka
    yuvadaki dosyada yüz yoksa önce **Pose** denenir (aşağıda); profil değilse `no_face` uyarısı ve `slot_guess: null`.
  - `/api/reconstruct`: hiçbir fotoğraf yüzü bulunmuş "Ön" yuvasında değilse HTTP 400, `code: "no_front_face"`, `blocking: true`.
- Yaw eşikleri: ön < 15°, çapraz 25–60°, profil > 60°; 15–25° arası en yakın yuvaya atanır + uyarı.
- **Profil (Pose):** Yüz modeli baş ~60°'den fazla dönünce yüzü kaybediyor (gerçek videoda iki yanda ~59°).
  Yüz bulunamayan fotoğrafta MediaPipe Pose Landmarker burun ve kulakları bulur; burun kulak aralığının
  dışındaysa (oran ≥ 1,2) fotoğraf profildir ve taraf burnun yönünden çıkar (`YAW_SIGN` ile aynı "sağ" kuralı).
  Sonuç: `slot` = `right_90`/`left_90`, uyarı yok; yanıtta `pose` = `{side, ratio, nose_px, ear_px, visibility}`
  (piksel, A'nın siluet hizalaması için kaba başlangıç). Profil fotoğrafı "Ön" yerine konduysa engel.
  Videonun yüzsüz profil adaylarında da taraf Pose ile doğrulanır. Pose modeli yoksa eski davranış sürer.
- **Sağ-sol işareti** tek sabitte: `pipeline/config.py` → `YAW_SIGN = -1`. Pozitif yaw = kişinin kendi sağı
  (kamera sol yanağı görür); gerçek fotoğrafla doğrulandı. "Sağ"ın anlamı (kişinin sağı mı, görünen yanak mı)
  ekip kararı bekliyor; değişirse yalnız bu sabit +1 yapılır.
- Model şimdilik A'nın `assets/flame_base.glb` dosyası; o yoksa `outputs/{id}/` içine üretilen yer tutucu kafa
  (metre, Y yukarı, +Z yüz yönü). Yüklenen ham dosyalar istek bitince silinir; sunucu açılışında da temizlik yapılır
  (`outputs/` ve `workspace/uploads/`). Kayıtlı modeller (`workspace/saved/`) açılışta silinmez, yalnız `/api/purge` siler.

## Video kareleri

`/api/reconstruct` videoyu saniyede 3 kare örnekler (uzun kenar ≤ 1280), her karede yaw bulur ve
15°'lik kovalarda (−75…+75°) en keskin kareyi seçer (Laplace varyansı, yüz bölgesi). MediaPipe'ın yüzü
kaçırdığı ama hemen öncesinde |yaw| ≥ 50° olan kareler **profil adayı** olur (taraf başına en keskini,
`face: false`). Seçilen her kare akışa `kind: "frame"` görünümü olarak eklenir (`parent_index`, `t`,
yaw'dan yuva) ve `roles` ile yönlendirilir:

| Kare | roles |
| --- | --- |
| |yaw| < 15° | `landmarks` |
| 15° ≤ |yaw| < 60° | `landmarks`, `texture` (B) |
| |yaw| ≥ 60° | `landmarks`, `silhouette` (A) |
| Yüzsüz profil adayı | `silhouette` |

Fotoğraflar: `landmarks` (yüz varsa) + `texture`; profil yuvasındakiler ayrıca `silhouette`.
Güvenli modda video kullanılmaz. Ön fotoğraf yoksa videonun yüzlü ön karesi ön fotoğraf engelini kaldırır.

## A ve B için giriş noktaları

| Dosya | Sahibi | Fonksiyon |
| --- | --- | --- |
| `pipeline/fit.py` | A | `fit_geometry(views, ctx) -> Geometry \| None` |
| `pipeline/nose.py` | A | `refine_nose(geometry, views, ctx) -> Geometry` (güvenli modda çağrılmaz) |
| `pipeline/texture.py` | B | `blend_multiview_texture(...)` hazır; akışa bağlanması için `bake_texture(views, geometry, ctx) -> Texture` (`Texture.rgb`) eklenmeli |
| `pipeline/export.py` | B | `export_textured_model(...)`: geometri (`vertices`) ve doku (`rgb`) varsa akış bunu çağırır |
| `pipeline/fallback.py` | D | Şablon (`assets/flame_base.glb`) ya da yer tutucu GLB |

Veri tipleri `pipeline/context.py`'de. Her aşama `pipeline/runner.py` içinde süre ölçümü ve try/except ile sarılı:
bir aşama hata verirse uyarı eklenir ve akış geri düşüşle sürer. `pipeline/` içindeki dosyaları betik olarak
çalıştırmayın (`io.py` standart modülü gölgeler); araçlar `scripts/` altında.

## Kendi fotoğraflarınızla kontrol (yalnız sayısal çıktı)

```powershell
.\.venv\Scripts\python scripts\check_photos.py ..\data\kisi1\*
```

Dosya başına boyut, yaw/pitch/roll, yuva ve uyarı kodlarını yazar; görüntü göstermez. Kişinin kendi sağına
döndüğü fotoğrafta `right_45` çıkmalı. Ters çıkarsa `YAW_SIGN` değerini değiştirin.

Gizlilik: fotoğrafları, ekran görüntülerini ya da modelleri AI asistanlarına ve repoya koymayın; yalnız bu sayısal çıktıyı paylaşın.
