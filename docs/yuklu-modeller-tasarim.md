# Yüklü modeller: tasarım

**Tarih:** 2026-12-06 · **İsteyen:** Tuna (A) · **Dal:** `feat/yuklu-modeller` (ayrı çalışma kopyası: `C:/projeler/3d-yuz-burun-modelleme-modeller`)

## 1. Amaç

Şu an uygulama yalnızca o an yüklenen fotoğrafların modeliyle çalışıyor. Sunucu her açılışta `outputs/` klasörünü siliyor, ön yüzde de daha önce üretilmiş bir modele dönmenin yolu yok. Aynı yüzü tekrar görmek için fotoğrafları yeniden yükleyip yaklaşık 26 saniye beklemek gerekiyor, üstelik burun ayarları kayboluyor.

İstenen: taranan modeller kaydedilsin, "Yüklü modeller" sayfasından tekrar açılsın. Açılınca öncesi (orijinal) ve sonrası (son burun ayarları) görünsün, sonrası düzenlenmeye devam edilebilsin.

## 2. Hedefler, hedef olmayanlar, olmaması gerekenler

**Hedefler**
- Başarılı her tarama kendiliğinden kaydedilir.
- Burun ayarları değiştikçe son hâli kendiliğinden kaydedilir.
- Kayıtlar sunucu kapanıp açılınca da kalır.
- Kayıtlı bir model 2 saniyenin altında açılır (yeniden modelleme yapılmaz).
- Kayıtlar tek tek ya da "Verileri sil" ile topluca silinebilir.

**Hedef olmayanlar**
- Fotoğrafları saklamak. Bu yüzden kayıtlı modelde fotoğrafla üst üste koyan "Fotoğraf" karşılaştırması çalışmaz. Bu bilinçli bir karar. "Fotoğraf ışığı" fotoğraflara değil modelin dokusuna dayandığı için çalışmaya devam eder.
- Birden çok kullanıcı, hesap, bulut eşitleme.
- Ayar geçmişini (geri al adımlarını) saklamak. Yalnızca son hâl saklanır.
- Saç işinin (feat/sac-tam) dosyalarına dokunmak.

**Olmaması gerekenler (çalışsa bile başarısızlık sayılır)**
- Kayıtlı bir yüz verisinin repoya girebilmesi (`git status`'ta görünmesi).
- "Verileri sil"e basıldıktan sonra diskte kayıtlı model kalması.
- Bir fotoğraf pikselinin kayıt klasörüne yazılması.
- Kaydetme hatası yüzünden model oluşturmanın bozulması ya da yavaşlaması.

## 3. Kullanıcının verdiği kararlar

1. **Yerleşim A:** Ayrı bir tam sayfa, kart ızgarası. Hasta ile birlikte bakarken rahat seçilsin diye büyük kartlar kullanılır.
2. **Giriş noktaları:** Açılış (yükleme) ekranının başlığında "Şablonla dene"nin yanında **"Yüklü modeller (N)"**, modelleme ekranının üst barında "Yeni fotoğraflar"ın yanında **"Yüklü modeller"**. Sayfada bir "← Geri" düğmesi olur, gelinen ekrana döner.
3. **Saklanan:** 3B model ile burun ayarları. Fotoğraflar saklanmaz.
4. **Açınca:** Öncesi orijinal model olur, sonrası kayıtlı ayarlarla gelir. Kaydırıcılar o değerlerde durur ve düzenlemeye devam edilir.
5. **Kayıt otomatik:** Her başarılı tarama listeye düşer, ayrıca "Kaydet" düğmesi yoktur.
6. **Ayarlar otomatik kaydedilir:** Kaydedilen şey son hâldir.
7. **Küçük resim:** 3B modelin önden görüntüsüdür, fotoğraf değildir.
8. **Ad:** Varsayılan "Model N" olur, kullanıcı değiştirebilir.
9. **Kalıcılık:** Sunucu yeniden başlayınca kayıtlar kalır.
10. **Silme:** Her kartta "Sil" düğmesi vardır. "Verileri sil" kayıtları da siler.
11. **Senaryolar:** Zaten localStorage'da model kimliğine göre tutuluyor (`burun3d.senaryolar:<model_id>`). Model aynı kimlikle açıldığı için senaryoları da kendiliğinden geri gelir.

## 4. Kısıtlar

**Gizlilik (PLAN.md §13).** Yüz verisi kişisel veridir.
- Kayıt yeri `workspace/saved/<id>/`. `workspace/` zaten tamamen `.gitignore`'da, bu yüzden `model.json` gibi uzantısı engellenmeyen dosyalar da repoya giremez. `.gitignore`'a dokunmak gerekmez.
- Kayıt klasörüne yalnızca şunlar yazılır: `model.glb`, `model.json`, `state.json`, `thumb.jpg`. `model.json` fotoğraf pikseli içermez (`views[]` içinde yalnızca dosya adı, açı ve kalite alanları var).
- "Verileri sil" (`POST /api/purge`) kayıtları da siler. Etkinlik sonunda silme işi el ile yapılır, README'deki gizlilik notu buna göre güncellenir.
- `frontend/AGENTS.md`'deki "ASLA açma, okuma, listeleme" kuralına `workspace/saved/` de eklenir.

**Çakışma.** Saç oturumu ana çalışma kopyasında (`C:/projeler/3d-yuz-burun-modelleme`, dal `feat/sac-tam`) `texture.py`, `fit.py`, `hair_volume.py` ve testleriyle çalışıyor. Bu iş o klasöre girmez, bu dosyalara ve `runner.py`'ye dokunmaz.

**Dosya sahipliği.** `backend/app.py` D'nin (Yusuf), `frontend/` C'nin (Ayberk). Tuna isteği verdi, değişikliği takıma kendisi haber verecek. `app.py`'deki değişiklik ince tutulur, iş yeni bir modülde yapılır.

**Ön yüz kuralları (`frontend/AGENTS.md`).**
- Düz JavaScript kullanılır, yeni npm bağımlılığı eklenmez.
- Arayüz metinleri Türkçe ve teknik olmayan bir dille yazılır.
- `npm run build` hatasız tamamlanmalı.
- `src/engine/` UI'dan bağımsız kalır.
- API değişince `AGENTS.md`'deki API tablosu güncellenir.

**Arka uç.**
- Yerel ve tek kullanıcılı bir FastAPI sunucusu.
- Testler betik biçiminde yazılır: `python -m backend.tests.<ad>`, her test dosyasının `main()` fonksiyonu tüm testleri çağırıp `OK` yazar.
- Testler yalnızca sentetik veriyle çalışır, gerçek yüz verisi kullanılmaz.

## 5. Nasıl yapılacak

Aşağıdakiler kullanıcının kararlarından çıkan yapı. "(benim kararım)" ile işaretlenenler kullanıcıya sorulmadı, gerekirse değiştirilebilir.

### 5.1 Arka uç

**Yeni modül `backend/saved_models.py`** (benim kararım: `app.py`'de yalnızca uç tanımları kalsın diye). Saklama, listeleme, güncelleme ve silme bu modülde yapılır.

**Disk düzeni:** `workspace/saved/<id>/`
- `model.glb`, `model.json`: `outputs/<id>/` klasöründen kopyalanır.
- `state.json`: `{"name": "Model 3", "created_at": "...", "updated_at": "...", "nose_values": {"dorsal_hump": -2.0}, "app_version": "..."}`
- `thumb.jpg`: ön yüzün gönderdiği küçük resim. Gelmeyebilir.

**Kaydetme anı:** `/api/reconstruct` başarılı olup yanıt dönmeden hemen önce kayıt yapılır.
- `geometry_source == "placeholder"` olan modeller kaydedilmez (benim kararım: bunlar kişiye ait değil, yer tutucu kafa). `template` kaynaklı modeller kaydedilir, çünkü doku kişiye ait.
- Kopyalama hata verirse model yine döner. Hata loglanır ve yanıta `"saved": false` eklenir. Başarıda `"saved": true` döner.

**Eski modeller ve sınır:** Bu özellikten önce üretilip `outputs/` klasöründe duran modeller listeye taşınmaz. Kayıt sayısına sınır konmaz, model başına yaklaşık 0,6 MB yer tutar (benim kararım).

**Ad:** "Model N" biçimindedir. Silmeden sonra numara tekrar etmez (benim kararım). Bunun için son verilen numara `workspace/saved/.sayac` dosyasında tutulur. N, sayaç ile mevcut "Model K" adlarındaki en büyük K'nın büyüğüne 1 eklenerek bulunur. Toplu silme sayacı da siler, numaralar 1'den başlar.

**Uçlar:**

| Uç | Girdi | Çıktı |
|---|---|---|
| `GET /api/models` | — | `{"models": [{id, name, created_at, updated_at, nose_values, change_count, model_url, model_json_url, thumb_url}]}`, yeniden eskiye sıralı. `thumb_url` küçük resim yoksa `null`. `change_count` = sıfır olmayan ayar sayısı |
| `PUT /api/models/{id}` | JSON `{name?, nose_values?}` | güncel kayıt |
| `PUT /api/models/{id}/thumb` | multipart `file` (JPEG, ≤ 300 KB) | `{ok: true}` |
| `DELETE /api/models/{id}` | — | `{ok: true}` |
| `POST /api/purge` (var olan) | — | artık `workspace/saved/` klasörünü de siler |

- **Dosya sunumu:** `/saved` adresi `workspace/saved` klasörüne `StaticFiles` ile bağlanır. Böylece `model_url` = `/saved/<id>/model.glb` olur. `no_cache_outputs` ara katmanının önek listesine `/saved/` eklenir.
- **Kimlik doğrulama:** `id` tam olarak 32 küçük onaltılık karakter olmalı (`uuid4().hex`), değilse 404 döner. Bu, yol geçişini engeller.
- **Girdi doğrulama:**
  - `name`: boşluklar kırpılır, 1–60 karakter.
  - `nose_values`: en çok 32 anahtarlı bir sözlük. Anahtarlar kısa metin, değerler sonlu sayı olur. Sıfır değerler atılır.
- **Açılış temizliği:** `purge_all()` yalnızca `outputs/` ve `uploads/` klasörlerini silmeye devam eder. `/api/purge` buna ek olarak `saved/` klasörünü de siler (örneğin `purge_all(include_saved=True)`). `purge_all`'daki güvenlik denetimi (`root.name in ("outputs", "uploads")`) `saved` adını da kabul edecek şekilde genişletilir.
- **Kilit:** Kayıt uçları, model oluşturmanın uzun süren `_work_lock` kilidini **kullanmaz**. Kullansalardı model oluşturulurken yapılan otomatik kayıt 26 saniye beklerdi. Bunun yerine `saved_models` kendi kısa kilidini kullanır. `state.json` geçici bir dosyaya yazılıp yerine taşınır, böylece yarım dosya kalmaz.

### 5.2 Ön yüz

**Yeni ekran:** `screen === 'library'`. `previousScreen` değeri tutulur, Geri düğmesi oraya döner.

**Sayfa:**
- Başlık "Yüklü modeller" olur. Sağda "← Geri" ve onun yanında, "Verileri sil" gibi kırmızı yazılı **"Tümünü sil"** düğmesi bulunur (benim kararım). "Tümünü sil", "Verileri sil" ile aynı işi yapar ve aynı onayı ister. Açılış ekranında "Verileri sil" düğmesi olmadığı için modelleme ekranına girmeden silmenin tek yolu budur.
- Kart ızgarası geniş ekranda 3–4 sütun olur, mobilde (<900 px) tek sütuna düşer.
- Her kartta şunlar bulunur:
  - Küçük resim (yoksa nötr bir kafa silueti).
  - Ad. Tıklayınca yerinde düzenlenir, Enter ile kaydedilir, Esc ile vazgeçilir.
  - Tarih ve "N burun ayarı" ya da "ayar yok" bilgisi.
  - **Aç** ve **Sil** düğmeleri. Sil onay ister: "Bu model kalıcı olarak silinsin mi?"
- O an açık olan modelin kartında "Açık" işareti görünür.
- Boş durumda şu yazı görünür: "Henüz kayıtlı model yok. Fotoğraf yükleyip model oluşturduğunuzda burada görünür."

**Açma:**
- `generate()` içinde sonucu yükleyen kısım (yaklaşık `main.js:556-606`) ortak bir `loadModelResult(result, options)` fonksiyonuna ayrılır. Hem yeni tarama hem kayıtlı model bunu kullanır.
- Kayıtlı model için verilen değer `{model_id, model_url, model_json_url}` olur.
- `initNose()`'dan sonra kayıtlı `nose_values` uygulanır. Geçmiş `[{}, kayıtlı]` olarak kurulur ve `historyIndex = 1` yapılır, böylece "Geri al" orijinale döner. Ölçümler tazelenir.
- Kronometre çalışmaz, `buildSeconds = null` olur. Üst bardaki süre rozetinin yerinde "Kayıtlı model" yazar (benim kararım).
- `sentFiles` ve `photoCameras` boş olur. Böylece "Fotoğraf" düğmesi, şablon modelde olduğu gibi gizlenir. "Fotoğraf ışığı" dokuyu kullandığı için çalışmaya devam eder.

**Otomatik kayıt:**
- Ayarların kalıcı hâle geldiği iki yerde `PUT /api/models/{id}` çağrılır, gövdesi `{nose_values}` olur:
  - `commitNose()`: geri al adımı yazılınca. Sıfırla ve senaryo uygulama da buradan geçer.
  - `restoreNose()`: geri al ve ileri al.
- Çağrı sessizdir. Hata olursa Teknik sekmesinde ya da küçük bir uyarı olarak "Ayarlar kaydedilemedi" görünür, akış durmaz.
- Şablon modeli (`Şablonla dene`) ve `?mock` kipi kaydedilmez, otomatik kayıt da yapılmaz.

**Küçük resim:**
- Yeni taramadan sonra model ekrana ilk çizildiğinde öncesi modelin önden görüntüsü alınır (yaklaşık 320 px genişlikte JPEG) ve `PUT /api/models/{id}/thumb` ile gönderilir.
- Kayıtlı bir model açıldığında küçük resmi yoksa aynı işlem yapılır.
- Çizim katmanları (kalem izi, ölçüm çizgileri) görüntüye girmez.

**Silme:**
- Açık model listeden silinirse editörde kalır ama artık kaydedilmez. Otomatik kayıt 404 alınca sessizce durur (benim kararım).
- "Verileri sil" ve "Tümünü sil" şunları yapar:
  - Onay metni şöyle olur: "Fotoğraflar, modeller ve tüm yüklü modeller silinecek."
  - Başarıdan sonra localStorage'daki `burun3d.senaryolar:` önekli tüm anahtarlar da silinir.
  - Başarı mesajı şöyle olur: "Fotoğraflar, modeller ve yüklü modeller silindi."
- `deleteData()` artık `modelId` olmadan da çalışır (kütüphane sayfasından çağrıldığında).

**Sayaç:** Açılış ekranındaki düğme "Yüklü modeller (N)" biçimindedir. Ekran açılınca liste bir kez çekilir. Sayaç, kayıt eklenince, silinince ya da sayfaya girilince tazelenir.

### 5.3 Belgeler

- `frontend/AGENTS.md`: API tablosuna yeni uçlar, gizlilik kuralına `workspace/saved/`, dosya haritasına yeni ekran eklenir.
- `backend/README.md`: uç tablosu ve "açılışta temizlik" cümlesi güncellenir (kayıtlar açılışta silinmez, `/api/purge` siler).
- `README.md`: gizlilik satırı güncellenir. `PLAN.md`'ye dokunulmaz (ortak dosya).

## 6. Yapacak kişiye bırakılanlar

- CSS ayrıntıları, kart boyutu, boşluklar (mevcut "muayene odası" renk ve yazı tipleriyle).
- Küçük resmin nasıl alınacağı (görüntüleyicinin tuvali ya da `pafta.js`'deki bağımsız sahne yöntemi).
- `main.js`'in bölünmesi (kütüphane kodu ayrı bir dosyaya, örneğin `src/library.js`, alınabilir).
- Test vakalarının tam listesi.

## 7. Bitti sayılması için

1. Fotoğraflarla model oluşturulur ve model listede "Model N" olarak, küçük resmiyle görünür.
2. Sunucu kapatılıp açılır, model listede durmaya devam eder.
3. Burun ayarları değiştirilir, sayfaya dönülüp model yeniden açılır. Öncesi orijinal, sonrası son ayarlarla gelir, kaydırıcılar doğru değerdedir, "Geri al" orijinale döner. Model 2 saniyenin altında açılır.
4. Ad değiştirilir, sayfa yenilenince yeni ad kalır.
5. "Sil"den sonra kart kaybolur ve `workspace/saved/<id>` klasörü diskte bulunmaz.
6. "Verileri sil" ya da "Tümünü sil"den sonra `workspace/saved/` boşalır ve senaryo anahtarları gider.
7. Ana çalışma kopyasında da bu kopyada da `git status` hiçbir kayıt dosyası göstermez.
8. Arka uç betik testi (sentetik GLB/JSON ile) kaydetme, listeleme, güncelleme, küçük resim, silme, toplu silme, açılış temizliğinin kayıtlara dokunmaması ve geçersiz kimliğin 404 dönmesi durumlarını sınar ve `OK` yazar.
9. `npm run build` hatasız tamamlanır.

## 8. Takım için açık konular

- `frontend/AGENTS.md`'de "G3 06:00 özellik dondurma" kapısı yazıyor. Bu işin yarışma sürümüne girip girmeyeceği takımın kararı.
- Yusuf (`app.py`) ve Ayberk (`frontend/`) bu değişiklikten haberdar edilmeli.
