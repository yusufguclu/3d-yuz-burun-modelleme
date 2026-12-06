# Burun ince ayarı v2: neden ortalamaya çekiyordu, ne değişti

Yusuf'un NoW deneyi (18 kişi): ince ayar ortalamada kazandırmıyor (1,85 → 1,86 mm). Sinyal kemer yönünde ama gürültülü (8 iyi / 9 kötü). Profillerin çoğu reddediliyor. Bu belge, sentetik deneyle bulunan nedenleri ve `BURUN_NOSE_V2=1` anahtarının arkasındaki düzeltmeleri anlatır. Ekip görsel denemesinden sonra main'de **varsayılan açık**; kapatmak için sunucuyu `BURUN_NOSE_V2=0` ile başlatın. NoW tarama kipi ölçümü (Yusuf, `feat/burun-v2` dalındaki eval_faces ayarları) hâlâ yapılmalı.

## Bulunan nedenler

1. **Model konturu köşeden okunuyordu (asıl gürültü kaynağı).** Her satırda "± birkaç px içindeki en dış burun köşesi" model siluetine eşit sayılıyordu (`nose_edges` 1,5 px, `nose_modes`/`nose_free` 2,5 px). Burunda köşe aralığı 2–3 mm, yani görüntüde 5–8 px. Bu yüzden çoğu satırda bantta siluet köşesi yoktur ve seçilen köşe siluetin içinde kalır. Fotoğraf konturu ile bu iç köşe arasındaki fark "model geride" diye okunur ve köşe dışa itilir. Sonuç: satırdan satıra gürültü ve dışa şişirme. Kapı da aynı konturla ölçtüğü için "iyileşti" der.
2. **±45° kenar seçimi en güçlü gradyanı alıyordu.** ±6 mm pencerede yanak gölgesi, saç ya da arka plan kenarı burundan güçlüyse oraya atlıyor. Sentetik ölçümde kenar ile gerçek kontur arası ortalama |fark| 2,1 mm (satırların bir kısmında 3–4 mm dışarıda).
3. **Yarım profil fotoğrafları hiç kullanılamıyordu.** 90° yuvasına düşen fotoğrafa (90°, σ 10°) öncülü veriliyor ve arama 70°'den başlıyor. 60–63°'lik NoW fotoğrafı bu yüzden hiçbir zaman doğru kamerayı bulamıyor (sentetikte 9–13 mm hata, red). Bu fotoğrafların bir kısmında yüz bulunuyor, yani kamerası oturtmada zaten çözülmüş durumda, ama kullanılmıyordu.
4. **Saçsız profilde çökme:** `near_hair = False` iken `~False = -1`. Yusuf'un `fix/profil-sacsiz-kontur` düzeltmesi buraya da alındı.
5. **Yapısal sınır, değiştirilmedi:** `nose_mask.json` orta hatta y = 22 mm'de bitiyor, nasion ise 34 mm'de. Kök ile sırtın üst ~12 mm'si ince ayarda hiç oynamıyor. Kemer yukarıdaysa düzeltme sınırlı kalır. Maske büyütülürse (`make_nose_mask.py`) aynı deneyle ölçülmeli.

## Düzeltmeler (`BURUN_NOSE_V2=1` ya da tek tek)

| Anahtar | Ne yapar |
| --- | --- |
| `BURUN_NOSE_CONTOUR=edge` | Model siluetini satırın burun üçgen kenarlarını kestiği en dış noktadan bulur (`nose_contour.py`). Türev kenarın iki köşesine paylaştırılır, satır sabit tutulduğu için eğim düzeltmesi yapılır. `nose_modes`, `nose_free` ve `nose_edges` bunu kullanır. |
| `BURUN_NOSE_EDGE_DP=1` | ±45° kenarı satır satır sürekli bir eğri olarak seçer: tek kenar yönü (koyu→açık ya da tersi, ikisi de denenir), model konturuna yakınlık öncülü (σ 2,5 mm), satırlar arası süreklilik (dinamik programlama). |
| `BURUN_NOSE_PROFILE_CAM=fit` | Yüzü bulunan profil/yarım profil fotoğrafında oturtma kamerası kullanılır (yön de kameradan). Yüzsüzlerde 90° öncülü yok, 50–105° aranır, son kademe 2,5°. Baş siluetinin o satırda burundan değil başka yerden (karşı kaş, alın) geçtiği satırlar atılır. |

## Sentetik sonuç

Gerçek yüz yok. FLAME .pkl olmadığı için sahte şekil tabanı kullanıldı (`backend/tools/sentetik/`). 8 burun (kemer −2,5…+3 mm, uç −1,5…+2 mm), oturtma ortalamaya %48 çekilmiş, MediaPipe noktaları %50 çekilmiş, ön + ±45° + ±62° fotoğraf.

| Ayar | Burun hatası (mm) | \|kemer farkı\| (mm) |
| --- | --- | --- |
| ince ayarsız | 0,12 | 0,61 |
| varsayılan | 0,47–0,53 | 0,53–0,68 |
| **V2** | **0,34–0,39** | **0,14–0,40** |
| V2 + FREE=0 | 0,27–0,31 | 0,18–0,34 |

Aralıkların ilk sayısı yan fotoğrafta yüz bulunan, ikincisi bulunmayan durum. ±45° kenar doğruluğu: |kenar − gerçek kontur| 2,1 → 0,7 mm.

Uyarı: sentetikte oturtma gerçekte olduğundan çok iyi (0,12 mm; NoW'da 1,85 mm). Bu yüzden her ince ayar "burun hatası"nda ince ayarsızdan kötü görünüyor. Burada anlamlı olan, varsayılan ile V2'nin karşılaştırması ve kemer farkı. Karar NoW tarama kipiyle verilir.

## Doğrulama (Yusuf)

`backend/tools/eval_faces.py` SETTINGS listesine şu satırlar eklendi: `V2 (hepsi)`, `V2 FREE=0`, `kontur=kenar`, `kontur+DP`, `profil kamerası=oturtma`. Aynı komut:

```
backend/.venv/Scripts/python.exe backend/tools/eval_faces.py "data/now/*"
```

Tablo 2T'de `V2 (hepsi)` satırını `BURUN_NOSE=0` ve `varsayılan` ile karşılaştırın. Ayar 10 kişide seçilir, öbür 10'da doğrulanır. Main'de varsayılan zaten açık (`nose_contour.v2()`). Ölçüm kötü çıkarsa geri almak tek satır: `"1"` yerine `"0"`.
