# Yüklü modeller: uygulama planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Amaç:** Taranan modelleri burun ayarlarıyla birlikte kalıcı olarak saklamak, onları "Yüklü modeller" sayfasından yeniden açıp düzenlemeye devam edebilmek.

**Mimari:**
- Arka uçta yeni bir `SavedModels` sınıfı (`backend/saved_models.py`) `workspace/saved/<id>/` klasörünü yönetir. `app.py` buna yalnızca ince uçlar ekler.
- Ön yüzde üçüncü bir ekran (`screen === 'library'`) bulunur. Saf yardımcılar `src/library.js`, küçük resim çizimi `src/thumbnail.js` dosyasındadır.
- Modeli yükleme kodu `generate()` içinden ayrılır ve yeni tarama ile kayıtlı model tarafından ortak kullanılır.

**Teknoloji:** FastAPI (Python 3.12), Alpine.js + Three.js (düz JS, Vite), Node 24'ün yerleşik `node:test` modülü (yeni npm bağımlılığı yok).

**Tasarım:** `docs/yuklu-modeller-tasarim.md`. Bu plan o belgeye dayanır, ikisi birlikte okunur.

## Ortak kurallar

- Çalışma kopyası `C:/projeler/3d-yuz-burun-modelleme-modeller`, dal `feat/yuklu-modeller`. Ana kopyaya (`C:/projeler/3d-yuz-burun-modelleme`, saç oturumu, `feat/sac-tam`) **hiçbir şey yazılmaz**, orada dal değiştirilmez.
- `texture.py`, `fit.py`, `hair_volume.py`, `runner.py` dosyalarına dokunulmaz.
- Python: `PY="C:/projeler/3d-yuz-burun-modelleme/.venv/Scripts/python.exe"`. Komutlar çalışma kopyasının kökünden çalıştırılır.
- Testler betik biçiminde yazılır (`python -m backend.tests.<ad>`). `main()` tüm `test_*` fonksiyonlarını çağırır ve sonunda `OK` yazar. Testlerde yalnızca sentetik veri kullanılır, gerçek yüz verisi açılmaz, okunmaz, listelenmez.
- Venv'e yeni paket kurulmaz (`httpx` yok, `TestClient` kullanılmaz). Uçlar fonksiyon olarak doğrudan çağrılarak sınanır.
- Ön yüz düz JS ile yazılır, yeni npm bağımlılığı eklenmez. Arayüz metinleri Türkçe ve teknik olmayan bir dille yazılır. `npm run build` hatasız tamamlanmalı.
- Commit mesajlarına Claude atfı (`Co-Authored-By`, "Generated with") **eklenmez**. Mesajlar ekibin biçimindedir, örneğin `Yüklü modeller: ...`.
- Kimlik biçimi `^[0-9a-f]{32}$` olur. `name` 1–60 karakter. `nose_values` en çok 32 anahtar, anahtar ≤ 40 karakter, değer sonlu sayı (bool değil). Küçük resim ≤ 300 KB ve JPEG (`FF D8 FF` ile başlar).
- Arayüz metinleri tasarımdaki gibi kullanılır:
  - "Yüklü modeller", "Yüklü modeller (N)", "← Geri", "Tümünü sil", "Aç", "Sil", "Açık", "Kayıtlı model"
  - "Bu model kalıcı olarak silinsin mi?"
  - "Fotoğraflar, modeller ve tüm yüklü modeller silinecek. Devam edilsin mi?"
  - "Fotoğraflar, modeller ve yüklü modeller silindi."
  - "Henüz kayıtlı model yok. Fotoğraf yükleyip model oluşturduğunuzda burada görünür."
  - "Ayarlar kaydedilemedi."

## Testlerin kapsamadığı riskler

1. **Kaydırıcı hızla oynatılınca otomatik kayıtlar sırasız varabilir.** Son durumun kazanması gerekir. Bunu Görev 3'teki `createSerialQueue` testi sınar.
2. **Açık model silinirse otomatik kayıt 404 alır.** Sessizce durmalı, hata yağdırmamalı. Bunu Görev 5'in tarayıcı adımı sınar.
3. **Türkçe karakterli, yalnızca boşluktan oluşan ya da 61 karakterlik ad girilebilir.** Türkçe ad korunmalı (UTF-8), diğer ikisi reddedilmeli. Bunu Görev 1 testleri sınar.
4. **Yarım kalmış klasörler olabilir** (çökme sonrası `state.json` yok ya da bozuk). Liste bunları atlamalı, 500 dönmemeli. Bunu Görev 1 testi sınar.
5. **Sunucu yeniden başlatılabilir ya da en büyük numaralı model silinebilir.** Numara yine de tekrar etmemeli. Bunu Görev 1 testi sınar.

---

### Görev 1: `SavedModels` depolama sınıfı

**Dosyalar:**
- Oluştur: `backend/saved_models.py`
- Test: `backend/tests/test_saved_models.py`

**Arayüz:**
- Üretir:
  ```python
  ID_RE = re.compile(r"^[0-9a-f]{32}$")
  class SavedModelError(Exception):
      def __init__(self, status: int, code: str, message: str): ...  # status 400 | 404
  class SavedModels:
      def __init__(self, root: Path, url_prefix: str = "/saved"): ...
      def save_from_output(self, model_id: str, out_dir: Path, app_version: str = "") -> bool: ...
      def list(self) -> list[dict]: ...                 # created_at'a göre yeniden eskiye
      def get(self, model_id: str) -> dict: ...         # yoksa SavedModelError(404)
      def update(self, model_id: str, payload: dict) -> dict: ...  # payload: {"name"?, "nose_values"?}
      def set_thumb(self, model_id: str, data: bytes) -> None: ...
      def delete(self, model_id: str) -> None: ...
  ```
- Kayıt sözlüğü (list, get ve update aynı biçimi döndürür):
  `{"id", "name", "created_at", "updated_at", "nose_values", "change_count", "model_url", "model_json_url", "thumb_url"}`. URL'ler `f"{url_prefix}/{id}/model.glb"`, `.../model.json`, `.../thumb.jpg` biçimindedir. Küçük resim yoksa `thumb_url = None` olur.
- Modül `pipeline` paketini **import etmez**: kök klasör parametre olarak gelir. Böylece hem `app.py` (`from saved_models import ...`) hem testler (`from backend.saved_models import ...`) kullanabilir.

- [ ] **Adım 1: Başarısız testleri yaz** (`backend/tests/test_saved_models.py`, her test `tempfile.TemporaryDirectory()` içinde)

  Ortak yardımcı: `_fake_output(tmp, source="fit") -> Path`. `out/model.glb` (birkaç bayt) ve `out/model.json` (`{"geometry_source": source}`) yazar.

  ```python
  def test_save_and_list():
      ok = store.save_from_output(ID1, out)
      assert ok is True
      [e] = store.list()
      assert e["id"] == ID1 and e["name"] == "Model 1" and e["change_count"] == 0
      assert e["model_url"] == f"/saved/{ID1}/model.glb" and e["thumb_url"] is None
      assert (root / ID1 / "model.json").exists() and (root / ID1 / "state.json").exists()

  def test_placeholder_not_saved():
      assert store.save_from_output(ID1, _fake_output(tmp, "placeholder")) is False
      assert store.list() == [] and not (root / ID1).exists()

  def test_missing_output_returns_false():          # out_dir'de model.glb yok
      assert store.save_from_output(ID1, empty_dir) is False and not (root / ID1).exists()

  def test_numbering_never_repeats():
      # ID1, ID2, ID3 kaydedilir → Model 1..3; ID3 silinir; yeni SavedModels(root) (yeniden başlatma)
      # ID4 kaydedilir → "Model 4"

  def test_update_nose_values_and_name():
      e = store.update(ID1, {"nose_values": {"dorsal_hump": -2.0, "tip_width": 0, "radix": 1}})
      assert e["nose_values"] == {"dorsal_hump": -2.0, "radix": 1.0} and e["change_count"] == 2
      e = store.update(ID1, {"name": "  Ayşe Gül Öztürk  "})
      assert e["name"] == "Ayşe Gül Öztürk"
      assert "Ayşe" in (root / ID1 / "state.json").read_text(encoding="utf-8")   # ensure_ascii=False

  def test_update_rejects_bad_input():               # her biri SavedModelError, status 400
      for bad in ({"name": "   "}, {"name": "x" * 61}, {"nose_values": {"a": "1"}},
                  {"nose_values": {"a": float("nan")}}, {"nose_values": {"a": True}},
                  {"nose_values": {f"k{i}": 1 for i in range(33)}}, {"nose_values": []}):
          ...

  def test_bad_or_unknown_id_is_404():
      for bad in ("../outputs", ID1.upper(), "abc", ID_UNKNOWN):
          # get / update / set_thumb / delete → SavedModelError status 404

  def test_thumb():
      store.set_thumb(ID1, b"\xff\xd8\xff" + b"0" * 100)
      assert store.get(ID1)["thumb_url"] == f"/saved/{ID1}/thumb.jpg"
      # PNG imzası → 400; 300*1024 + 1 bayt → 400

  def test_delete():
      store.delete(ID1); assert store.list() == [] and not (root / ID1).exists()

  def test_list_skips_broken_folders():
      # root/<geçerli id>/ içinde state.json yok; root/<başka id>/state.json = "{bozuk"; root/"rastgele"/
      assert [e["id"] for e in store.list()] == [ID1]

  def test_list_order_newest_first():
      # ID1 sonra ID2 kaydedilir (created_at farklı olsun: state.json'da elle eski tarih yazılabilir)
      assert [e["id"] for e in store.list()] == [ID2, ID1]
  ```

- [ ] **Adım 2: Testi çalıştır ve başarısız olduğunu gör**

  Çalıştır: `"$PY" -m backend.tests.test_saved_models`
  Beklenen: `ModuleNotFoundError: No module named 'backend.saved_models'`

- [ ] **Adım 3: `backend/saved_models.py` dosyasını yaz**
  - Disk düzeni: `root/<id>/{model.glb, model.json, state.json, thumb.jpg}` ve `root/.sayac` (son verilen numara, düz metin).
  - `state.json` alanları: `{"name", "created_at", "updated_at", "nose_values", "app_version"}`. Tarihler `datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")` biçimindedir.
  - Her yazma işlemi önce `<ad>.tmp` dosyasına yazar, sonra `os.replace` ile yerine taşır. JSON `ensure_ascii=False, indent=2` ile yazılır.
  - `save_from_output`:
    - `model.json` okunur. `geometry_source == "placeholder"` ise `False` döner.
    - Dosyalar önce `root/<id>.tmp/` klasörüne kopyalanır, sonra klasör yeniden adlandırılır.
    - Herhangi bir hatada yarım klasör silinir, `log.warning` yazılır ve `False` döner. Hiçbir durumda istisna dışarı sızmaz.
  - Numara: `max(sayaç, mevcut "Model K" adlarındaki en büyük K) + 1`. Sayaç bu değerle güncellenir.
  - Tüm genel metotlar tek bir `threading.Lock` altında çalışır.

- [ ] **Adım 4: Testi çalıştır ve geçtiğini gör**

  Çalıştır: `"$PY" -m backend.tests.test_saved_models`
  Beklenen: son satır `OK`

- [ ] **Adım 5: Commit**

  ```bash
  git add backend/saved_models.py backend/tests/test_saved_models.py
  git commit -m "Yüklü modeller: workspace/saved deposu (SavedModels) ve testleri"
  ```

### Görev 2: Uçlar, otomatik kayıt, temizlik (`app.py`)

**Dosyalar:**
- Değiştir: `backend/pipeline/config.py` (`UPLOAD_ROOT` satırının altına)
- Değiştir: `backend/app.py`: dizin oluşturma (≈44), `purge_all` (≈96-118), CORS (≈165), `no_cache_outputs` (≈173-178), `reconstruct` (≈320-376), `purge` (≈379-383), mount'lar (≈386-392)
- Değiştir: `backend/README.md` (uç tablosu, "sunucu açılışında da temizlik" cümlesi), `README.md` (gizlilik satırı)
- Test: `backend/tests/test_saved_models_api.py`

**Arayüz:**
- Kullanır: Görev 1'deki `SavedModels` ve `SavedModelError`.
- Üretir:
  - `config.SAVED_ROOT = REPO_ROOT / "workspace" / "saved"`
  - `app.saved: SavedModels` (modül düzeyi)
  - `purge_all(include_saved: bool = False) -> dict`. Açılış temizliği `purge_all()` çağırır, `/api/purge` ise `purge_all(include_saved=True)`.
  - Uçlar:

    | Fonksiyon | Uç | Dönüş |
    |---|---|---|
    | `list_models()` | `GET /api/models` | `{"models": [...]}` |
    | `update_model(model_id: str, payload: dict = Body(...))` | `PUT /api/models/{model_id}` | kayıt sözlüğü |
    | `upload_thumb(model_id: str, file: UploadFile = File(...))` | `PUT /api/models/{model_id}/thumb` | `{"ok": True}` |
    | `delete_model(model_id: str)` | `DELETE /api/models/{model_id}` | `{"ok": True}` |

  - `SavedModelError` → `ApiError(exc.status, exc.code, exc.message)`.
  - `reconstruct` yanıtına `"saved": bool` eklenir. Değer, `runner.run` başarılı olduktan sonra `saved.save_from_output(model_id, ctx.out_dir, config.APP_VERSION)` çağrısından gelir.
  - `/saved` adresi `StaticFiles(directory=config.SAVED_ROOT)` ile bağlanır. Bu mount, `/` (ön yüz) mount'undan **önce** gelmeli.
  - `no_cache_outputs` öneklerine `"/saved/"` eklenir. CORS `allow_methods` listesine `"PUT", "DELETE"` eklenir.
  - Kayıt uçları `_work_lock` kilidini **kullanmaz**.

- [ ] **Adım 1: Başarısız testleri yaz** (`backend/tests/test_saved_models_api.py`)

  Kurulum:
  - `sys.path.insert(0, str(BACKEND_DIR))`, ardından `import app`.
  - Kök: `REPO_ROOT/"workspace"/"_test_yuklu"/{outputs,uploads,saved}`, her testte temizlenip yeniden oluşturulur. `purge_all`'un güvenlik denetimi kökün repo içinde olmasını ve adının `outputs/uploads/saved` olmasını istiyor.
  - `app.config.OUTPUT_ROOT`, `UPLOAD_ROOT` ve `SAVED_ROOT` bu köke çevrilir. `app.saved = app.SavedModels(saved_root)` yapılır. **`app.SavedModels` kullanılmalı**, `backend.saved_models` değil, yoksa istisna sınıfları eşleşmez.
  - `app.runner.run` sahte bir fonksiyonla değiştirilir. Bu fonksiyon `ctx.out_dir`'e `model.glb` (`assets/flame_base.glb` kopyası) ve `model.json` (`{"geometry_source": <kaynak>}`) yazar ve şunu döner: `{"model_id": ctx.model_id, "geometry_source": <kaynak>, "stage_times_ms": {}, "total_ms": 1.0, "warnings": [], "views": []}`.
  - Yükleme: `UploadFile(filename="on.jpg", file=io.BytesIO(b"x"))`.
  - Testler bitince orijinal değerler geri konur ve `_test_yuklu` silinir.

  ```python
  def test_reconstruct_saves_model():
      r = app.reconstruct(files=[upload()], manual_slots=None, slots=None, safe_mode=None)
      assert r["saved"] is True
      assert [e["id"] for e in app.list_models()["models"]] == [r["model_id"]]

  def test_reconstruct_placeholder_not_saved():      # sahte run "placeholder" döner
      assert app.reconstruct(...)["saved"] is False and app.list_models()["models"] == []

  def test_startup_purge_keeps_saved():
      app.purge_all()
      assert len(app.list_models()["models"]) == 1 and not any(outputs_root.iterdir())

  def test_api_purge_removes_saved():
      app.purge()
      assert app.list_models()["models"] == [] and not any(saved_root.iterdir())   # .sayac da gider

  def test_route_errors_map_to_api_error():
      # app.update_model("../x", {}) → ApiError status 404
      # app.update_model(id, {"nose_values": {"a": "1"}}) → ApiError status 400
      # app.delete_model(id) sonra app.list_models() boş
  ```

- [ ] **Adım 2: Testi çalıştır ve başarısız olduğunu gör**

  Çalıştır: `"$PY" -m backend.tests.test_saved_models_api`
  Beklenen: `AttributeError` (`config` modülünde `SAVED_ROOT` yok ya da `app` modülünde `list_models` yok)

- [ ] **Adım 3: `config.py` ve `app.py` değişikliklerini yap** (Arayüz bölümündeki gibi). `SAVED_ROOT` açılışta `mkdir` edilen dizinlere eklenir. `purge_all`'un güvenlik denetimindeki ad listesine `"saved"` eklenir.

- [ ] **Adım 4: Testleri çalıştır ve geçtiklerini gör**

  Çalıştır: `"$PY" -m backend.tests.test_saved_models_api` ve `"$PY" -m backend.tests.test_saved_models`
  Beklenen: ikisinin de son satırı `OK`

- [ ] **Adım 5: Belgeleri güncelle**
  - `backend/README.md`: uç tablosuna dört yeni uç eklenir. `/api/purge` satırı "`outputs/`, `workspace/uploads/` ve `workspace/saved/` içindeki her şeyi siler" olur. Açılış cümlesine "kayıtlı modeller (`workspace/saved/`) açılışta silinmez" eklenir.
  - `README.md` gizlilik satırı: "Yüklü modeller `workspace/saved/` altında yerelde kalır, 'Verileri sil' hepsini siler. Etkinlik sonunda silinmeli."

- [ ] **Adım 6: Commit**

  ```bash
  git add backend/pipeline/config.py backend/app.py backend/tests/test_saved_models_api.py backend/README.md README.md
  git commit -m "Yüklü modeller: /api/models uçları, taramadan sonra otomatik kayıt, Verileri sil kayıtları da siler"
  ```

### Görev 3: Ön yüz istemcisi ve saf yardımcılar

**Dosyalar:**
- Değiştir: `frontend/src/api.js`
- Değiştir: `frontend/vite.config.js` (proxy)
- Oluştur: `frontend/src/library.js`
- Test: `frontend/src/library.test.js`
- Değiştir: `frontend/AGENTS.md` (API tablosu, gizlilik kuralı)

**Arayüz:**
- Kullanır: Görev 2'deki uçlar ve kayıt sözlüğü.
- Üretir (`api.js`):
  ```js
  export async function listModels()                 // → Array<Entry>; MOCK_API'de []
  export async function updateModel(id, patch)       // patch: {name?, nose_values?} → Entry
  export async function uploadThumb(id, blob)        // → void (multipart 'file')
  export async function deleteModel(id)              // → void
  ```
  - Hata nesnelerine `error.status` (HTTP kodu) eklenir.
  - `post` yerine genel bir `send(method, path, body, failure, headers)` yardımcısı kullanılır. `post` bunun üzerinde kalır.
  - `outputPath` artık `/saved/` önekini de kabul eder.
- Üretir (`library.js`, DOM ve Three içermez):
  ```js
  export function formatSavedDate(iso, now = new Date())   // "6 Ara 07:11"; başka yılsa "6 Ara 2025 07:11"; geçersizse ""
  export function changeLabel(count)                        // 0 → "ayar yok", n → `${n} burun ayarı`
  export function savedResult(entry)                        // → {model_id, model_url, model_json_url, saved: true}
  export function clearScenarioStorage(storage, prefix)     // prefix'li anahtarları siler, silinen sayıyı döner
  export function createSerialQueue()                       // → (task: () => Promise) => Promise; görevler sırayla çalışır, biri hata verse de sonraki çalışır
  ```

- [ ] **Adım 1: Başarısız testleri yaz** (`frontend/src/library.test.js`, `node:test` + `node:assert/strict`)

  ```js
  test('formatSavedDate', () => {
    const now = new Date('2026-12-06T09:00:00+03:00')
    assert.equal(formatSavedDate('2026-12-06T07:11:00+03:00', now), '6 Ara 07:11')
    assert.equal(formatSavedDate('2025-12-06T07:11:00+03:00', now), '6 Ara 2025 07:11')
    assert.equal(formatSavedDate('bozuk', now), '')
  })
  test('changeLabel', () => { assert.equal(changeLabel(0), 'ayar yok'); assert.equal(changeLabel(3), '3 burun ayarı') })
  test('savedResult', () => {
    assert.deepEqual(savedResult({ id: 'a', model_url: '/saved/a/model.glb', model_json_url: '/saved/a/model.json' }),
      { model_id: 'a', model_url: '/saved/a/model.glb', model_json_url: '/saved/a/model.json', saved: true })
  })
  test('clearScenarioStorage', () => {
    // Map tabanlı sahte storage (length, key(i), removeItem): 'burun3d.senaryolar:x', 'burun3d.senaryolar:y', 'baska'
    assert.equal(clearScenarioStorage(fake, 'burun3d.senaryolar:'), 2)   // 'baska' kalır
  })
  test('createSerialQueue: son görev en son biter, hata zinciri kırmaz', async () => {
    // 1. görev 30 ms bekleyip 'a' yazar, 2. görev hata fırlatır, 3. görev hemen 'c' yazar → sonuç ['a', 'c']
  })
  ```
  Tarih biçimi `Intl.DateTimeFormat('tr-TR', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })` ile kurulur. Node ile tarayıcı arasında ayraç farkı çıkarsa parçalar `formatToParts` ile elle birleştirilir. Test ayrıca saat dilimine bağlı olmamalı: `TZ=Europe/Istanbul` ile çalıştırılır.

- [ ] **Adım 2: Testi çalıştır ve başarısız olduğunu gör**

  Çalıştır (`frontend/` içinde): `TZ=Europe/Istanbul node --test src/library.test.js`
  Beklenen: `Cannot find module ... library.js`

- [ ] **Adım 3: `library.js` dosyasını ve `api.js` fonksiyonlarını yaz.** `vite.config.js` proxy ayarı `{ '/api': target, '/outputs': target, '/saved': target }` olur. `updateModel` JSON gövdeyi `Content-Type: application/json` ile gönderir.

- [ ] **Adım 4: Testi çalıştır ve geçtiğini gör, ardından derle**

  Çalıştır: `TZ=Europe/Istanbul node --test src/library.test.js`
  Beklenen: `# fail 0`
  Çalıştır: `npm run build` (ilk seferde `npm ci --prefer-offline` gerekir; bu kopyada `node_modules` yok)
  Beklenen: `✓ built in`

- [ ] **Adım 5: `frontend/AGENTS.md` dosyasını güncelle**
  - API tablosuna dört uç ve `reconstruct` çıktısındaki `saved` alanı eklenir.
  - "ASLA açma, okuma, listeleme" kuralına `workspace/saved/` eklenir.
  - Dosya haritasına `src/library.js` ve `src/library.test.js` (`node --test`) eklenir.

- [ ] **Adım 6: Commit**

  ```bash
  git add frontend/src/api.js frontend/vite.config.js frontend/src/library.js frontend/src/library.test.js frontend/AGENTS.md
  git commit -m "Yüklü modeller: ön yüz istemcisi (listModels/updateModel/uploadThumb/deleteModel) ve yardımcılar"
  ```

### Görev 4: "Yüklü modeller" ekranı (liste, ad değiştirme, silme)

**Dosyalar:**
- Değiştir: `frontend/index.html`: yükleme başlığı (≈15-22), üst bar (≈131-160), yeni `<main x-show="screen === 'library'">` bölümü (yükleme ekranının hemen altına)
- Değiştir: `frontend/src/main.js`: durum alanları (≈205-235), `init()` (≈390), `deleteData()` (≈646-659), yeni metotlar `newPhotos()`'un yanına
- Değiştir: `frontend/src/style.css` (kart ızgarası; mevcut CSS değişkenleri kullanılır, <900 px'de tek sütun)

**Arayüz:**
- Kullanır: Görev 3'teki `listModels`, `updateModel`, `deleteModel`, `purge`, `formatSavedDate`, `changeLabel`, `clearScenarioStorage`.
- Üretir (Alpine `app` içinde):
  - Durum: `savedModels: []`, `libraryError: ''`, `previousScreen: 'upload'`, `renamingId: null`, `renameText: ''`, `openingId: null`, `savedModelId: null`, `savedName: ''`
  - Metotlar:
    - `refreshSavedModels(): Promise<void>`
    - `openLibrary(): void` (gelinen ekranı hatırlar, listeyi tazeler)
    - `closeLibrary(): void`
    - `startRename(entry)`, `commitRename(entry): Promise<void>`, `cancelRename()`
    - `removeSavedModel(entry): Promise<void>` (`window.confirm` ile onay, sonra silme ve liste tazeleme; silinen kayıt açık modelse `savedModelId = null`)
  - `deleteData()` değişiklikleri:
    - `modelId` olmadan da çalışır, önce onay ister.
    - Başarıdan sonra `clearScenarioStorage(localStorage, SCENARIO_KEY + ':')` çağrılır, `savedModels = []` ve `savedModelId = null` yapılır, bildirimde tasarımdaki metin gösterilir.
    - Üst bardaki düğme artık `!modelId` iken devre dışı kalmaz.
  - Kütüphane sayfasında `deleteNotice` ve `deleteError` da gösterilir.
- "Aç" düğmesi bu görevde `openSavedModel(entry)` metodunu çağırır. Metot Görev 5'te yazılır, bu görevde boş bir taslak olarak bırakılır.

- [ ] **Adım 1: Durum alanlarını, metotları ve işaretlemeyi yaz.** Kart içeriği:
  - Küçük resim: `entry.thumb_url` varsa `<img>`, yoksa nötr bir SVG siluet.
  - Ad: `renamingId === entry.id` iken `<input>`, Enter kaydeder, Esc vazgeçer.
  - `formatSavedDate(entry.created_at) + ' · ' + changeLabel(entry.change_count)`.
  - "Aç" (`openingId === entry.id` iken "Açılıyor…"), "Sil".
  - `entry.id === savedModelId` iken "Açık" etiketi.
  - Yükleme başlığındaki düğme `'Yüklü modeller (' + savedModels.length + ')'` yazar.
  - Liste boşsa ızgara yerine boş durum metni görünür. "Tümünü sil" düğmesi liste boşken devre dışıdır.
  - `libraryError` boş değilse sayfanın üstünde gösterilir. Örneğin sunucuya ulaşılamazsa `listModels` hatasının mesajı burada çıkar.

- [ ] **Adım 2: Derle**

  Çalıştır (`frontend/`): `npm run build`
  Beklenen: `✓ built in`, uyarı yok

- [ ] **Adım 3: Tarayıcıda sentetik kayıtla doğrula**

  Sentetik kayıt yüz verisi içermez: FLAME ortalama kafası kullanılır. Kökten çalıştırılır:
  ```bash
  "$PY" -c "import sys,shutil,json,tempfile,pathlib,uuid; sys.path.insert(0,'backend'); from saved_models import SavedModels; d=pathlib.Path(tempfile.mkdtemp()); shutil.copy('assets/flame_base.glb', d/'model.glb'); (d/'model.json').write_text(json.dumps({'geometry_source':'template'})); print(SavedModels(pathlib.Path('workspace/saved')).save_from_output(uuid.uuid4().hex, d))"
  ```
  Arka uç `backend/` içinde başlatılır: `"$PY" app.py --port 8001`. Ön yüz `frontend/` içinde başlatılır: `VITE_API_TARGET=http://127.0.0.1:8001 npx vite --port 5174 --strictPort`. Kullanıcının 8000 ve 5173 portlarındaki sunucularına dokunulmaz.

  Yerleşik tarayıcıda http://localhost:5174 açılır ve şunlar kontrol edilir:
  - Başlıkta "Yüklü modeller (1)" görünür.
  - Sayfa açılınca kartta "Model 1" yazar.
  - Ad değiştirilip sayfa yenilenince yeni ad kalır.
  - "Sil" onayından sonra kart gider ve `workspace/saved/<id>` diskte bulunmaz.
  - Sentetik kayıt yeniden eklenip "Tümünü sil" basılınca `workspace/saved` boşalır ve `localStorage`'da `burun3d.senaryolar:` önekli anahtar kalmaz.

  Onay pencereleri hata ayıklama için `javascript_tool` ile `window.confirm = () => true` yapılarak geçilebilir.

- [ ] **Adım 4: Commit**

  ```bash
  git add frontend/index.html frontend/src/main.js frontend/src/style.css
  git commit -m "Yüklü modeller: kart ızgaralı sayfa, iki ekrandan giriş, ad değiştirme ve silme"
  ```

### Görev 5: Kayıtlı modeli açma, otomatik kayıt ve küçük resim

**Dosyalar:**
- Değiştir: `frontend/src/main.js`: `generate()` (≈530-619) bölünür, `commitNose()` (≈784), `restoreNose()` (≈807), `newPhotos()` (≈621), `get modelLabel` (≈350)
- Oluştur: `frontend/src/thumbnail.js`
- Değiştir: `frontend/index.html` ("Kayıtlı model" rozeti, üst bar ≈134)
- Değiştir: `frontend/AGENTS.md` (Durum bölümü, dosya haritasına `src/thumbnail.js`)

**Arayüz:**
- Kullanır:
  - Görev 3: `updateModel`, `uploadThumb`, `savedResult`, `createSerialQueue`.
  - Görev 4: `savedModelId`, `savedName`, `openingId`, `refreshSavedModels`.
  - `pafta.js` deseni: `addStudioLights`, `standardViewPosition` (`./engine/scene.js`) ve `stripOverlays` (`./modelExport.js`).
- Üretir:
  - `thumbnail.js`: `export async function renderThumbnail(model, target, { width = 320, height = 400, quality = 0.85 } = {})` → `Blob | null`. `pafta.js:drawFrames` gibi geçici bir `WebGLRenderer` kurar: arka plan `#DCE3EA`, `PerspectiveCamera(30, ...)`, `standardViewPosition('front', camera, target, 0.095)`, `stripOverlays(clone(model))`, `canvas.toBlob('image/jpeg', quality)`. `finally` bloğunda `dispose()` ve `forceContextLoss()` çağrılır. Hata olursa `null` döner.
  - `main.js`:
    - `loadModelResult(result, { template = false } = {}): Promise<metadata>`. `generate()` içindeki "Model ve ölçümler yükleniyor"dan `loadScenarios()`'a kadarki kısım (≈558-606) buraya taşınır, kronometre ve `stageTimes` `generate()`'te kalır.
    - `openSavedModel(entry): Promise<void>`
    - `persistNose(): void`
    - `captureThumbnail(id): Promise<void>`

- [ ] **Adım 1: `loadModelResult` fonksiyonunu ayır.** `generate()` davranışı değişmez: aynı etiketler, aynı hata mesajları, şablon yolu da aynı.

- [ ] **Adım 2: `openSavedModel(entry)` metodunu yaz.** Sırası:
  1. `openingId = entry.id`, `ensureViewer()`, `sentFiles = []`.
  2. `await loadModelResult(savedResult(entry))` çağrılır. `viewer.onChange` → `initNose()` bu çağrının içinde çalışır.
  3. `photoCameras = {}` yapılır ("Fotoğraf" düğmesi gizlenir), `buildSeconds = null`, `stageTimes = null`.
  4. `savedModelId = entry.id`, `savedName = entry.name`.
  5. Kayıtlı ayarlar uygulanır:
     - `noseValues = { ...entry.nose_values }`
     - `noseHistory = [{}, { ...entry.nose_values }]`, `historyIndex = 1` (değer yoksa `[{}]` ve `0`)
     - `viewer.noseDeformer?.apply(Alpine.raw(this.noseValues))`
     - `refreshMeasurements()`
  6. `entry.thumb_url` yoksa `captureThumbnail(entry.id)` çağrılır.
  7. `screen = 'editor'`. Hata olursa kütüphane sayfasında `libraryError` gösterilir ve `screen` değişmez. `finally` bloğunda `openingId = null`.

- [ ] **Adım 3: Otomatik kaydı bağla.**
  - Modül düzeyinde `const saveQueue = createSerialQueue()` tanımlanır.
  - `persistNose()`: `savedModelId` yoksa ya da `MOCK_API` açıksa çıkar. Yoksa sıfır olmayan değerleri `saveQueue(() => updateModel(id, { nose_values }))` ile gönderir.
  - Hata `status === 404` ise `savedModelId = null` yapılır (sessizce). Başka bir hatada `modelWarnings` listesine "Ayarlar kaydedilemedi." **bir kez** eklenir.
  - `persistNose()` iki yerden çağrılır: `commitNose()`'un geçmişe yazdığı dalın sonundan ve `restoreNose()`'un sonundan.

- [ ] **Adım 4: Yeni taramayı bağla.** `generate()` başarılı olup `result.saved === true` ise:
  - `savedModelId = result.model_id` yapılır.
  - `refreshSavedModels()` çağrılır, `savedName` listeden alınır.
  - `captureThumbnail(result.model_id)` çağrılır.

  `captureThumbnail(id)` şunları yapar: `renderThumbnail(viewer.beforeModel, this.framingTarget('face'))`, Blob varsa `uploadThumb(id, blob)`, ardından `refreshSavedModels()`. Hatalar yalnızca `console.warn` ile yazılır.

  `newPhotos()` içinde `savedModelId = null` ve `savedName = ''` yapılır.

- [ ] **Adım 5: Etiketleri güncelle.**
  - `modelLabel`: `savedName` varsa onu döndürür.
  - Üst bar: `savedModelId && buildSeconds === null` iken `<span class="chip-badge">Kayıtlı model</span>` görünür.

- [ ] **Adım 6: Derle ve testleri çalıştır**

  Çalıştır (`frontend/`): `TZ=Europe/Istanbul node --test src/library.test.js && npm run build`
  Beklenen: `# fail 0` ve `✓ built in`

- [ ] **Adım 7: Tarayıcıda sentetik kayıtla doğrula** (Görev 4 Adım 3'teki kurulum)
  1. Kart "Aç" ile açılır. 2 saniyenin altında editör gelir, "Kayıtlı model" rozeti ve "Model 1" adı görünür, "Fotoğraf" düğmesi yoktur.
  2. "Burun sırtı kemeri" −2 mm yapılır. Kütüphaneye dönülünce kartta "1 burun ayarı" yazar. Model yeniden açılınca kaydırıcı −2,0 mm'dedir. "Geri al" ile 0'a döner. Kütüphanede "ayar yok" görünür.
  3. `workspace/saved/<id>/thumb.jpg` diskte vardır ve kartta görünür. Görsel FLAME ortalama kafasıdır, yüz verisi değildir.
  4. Model açıkken kartı başka bir sekmeden silip ayar değiştirince konsolda yakalanmamış hata ya da uyarı yağmuru çıkmaz.
  5. Kaydırıcı klavyeyle hızla 10 adım oynatılınca son değer kaydedilir: model yeniden açılıp değer karşılaştırılır.
  6. "Şablonla dene" kaydedilmez, liste sayısı değişmez.

- [ ] **Adım 8: Commit**

  ```bash
  git add frontend/src/main.js frontend/src/thumbnail.js frontend/index.html frontend/AGENTS.md
  git commit -m "Yüklü modeller: kayıtlı modeli açma, burun ayarlarını otomatik kaydetme, küçük resim"
  ```

### Görev 6: Son kontrol

- [ ] **Adım 1: Tüm testler ve derleme**

  Çalıştır: `"$PY" -m backend.tests.test_saved_models && "$PY" -m backend.tests.test_saved_models_api`, ardından `frontend/` içinde `TZ=Europe/Istanbul node --test src/library.test.js && npm run build`
  Beklenen: iki `OK`, `# fail 0`, `✓ built in`

- [ ] **Adım 2: Sızıntı kontrolü**

  Çalıştır: `git status --short` (bu kopya) ve `git -C C:/projeler/3d-yuz-burun-modelleme status --short`
  Beklenen: `workspace/`, `outputs/` ya da kayıt dosyası görünmez. Ana kopya saç oturumunun bıraktığı hâlde kalır.

- [ ] **Adım 3: Temizlik**
  - 8001 ve 5174 portlarındaki sunucular durdurulur.
  - Bu kopyada `workspace/saved/` ve `workspace/_test_yuklu/` silinir.

- [ ] **Adım 4: Kullanıcıya bırakılan kontrol.** Gerçek fotoğraflarla tarama yapmak, sunucuyu yeniden başlatmak ve modeli yeniden açmak (tasarım §7 madde 1-3) Tuna'nın işidir. Asistan gerçek yüz görüntüsüne bakmaz.
