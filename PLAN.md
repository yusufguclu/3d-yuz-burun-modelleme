# 3D Burun Hackathonu — 1.lik Planı

Dec 5, 2026 · @yusuf guclu

## 0. Tek bakışta

Hedef 135 puanın tamamı: 100 temel + 35 bonus. Yöntem: FLAME kafa şablonu + çok açılı yüz noktası oturtma + profil siluetiyle burun düzeltme + fotoğraflardan doku. Ağır yapay zekâ ağı yok; GPU'lu makinede 10–20 sn, GPU'suz bile 1 dakikanın altında.

- **Kazanma formülü:** A'yı (40) kaliteyle, B ve C'nin (50) tamamını eksiksiz özellikle, 35 bonusun tamamını sağlamlıkla al. Bonuslar neredeyse A kadar.
- **Burun kişiye özgü:** ±45° fotoğraflar burnu derinlikte görür; profil fotoğrafı ya da videonun en çok dönmüş karesi burnun profil eğrisini birebir verir; model bu eğriye önce burna özel FLAME modlarıyla, sonra köşe köşe oturtulur (3. bölüm).
- **Geliştirme seti yok:** Test setimiz kendi yüzlerimiz; bugün 15:30'da çekiyoruz (10. bölüm).

### Sıfır-kapıları: biri kaçarsa her şey biter

1. Yüz-1'in dokulu modeli 10 dakika içinde çıkmalı; çıkmazsa takım puan alamaz.
2. Saatin göründüğü üretim ekran kaydı 13:00'te yüklenmiş olmalı.
3. Telefon dosyaları sorunsuz açılmalı: HEIC, HEVC .MOV, EXIF döndürmesi, dikey video.

### Roller

| Kişi | Rol | Makine | Test günü görevi |
| --- | --- | --- | --- |
| A (Tuna) | Geometri: FLAME oturtma, ölçek, burun modları, profil siluetı ve ±45° burun konturu, burun ince ayarı | GPU'lu Windows laptop | Yedek makine, hata ayıklama |
| B (Yasin) | Doku ve dışa aktarma: UV dokusu, GLB/OBJ ve model.json, hız | GPU'lu Windows laptop | Operatör (ana üretim makinesi) |
| C (Ayberk) | Ön yüzün tamamı: yükleme, görüntüleyici, 6 görünüm, 12 burun aracı, karşılaştırma, ölçüm, fark haritası, pafta, mobil | Mac | Dışa aktarma kontrolü, sunum ekranı |
| D (Yusuf) | Girdi ve API: dosya açma, kalite kontrol, video kareleri, FastAPI ve akış; işi bitince A ve B'ye yardım; 06:00'dan sonra sunum ve belgeler | GPU'suz Windows laptop | Kayıt ve yükleme |

İşi biten A ve B'ye yardım eder; siluet ve kontur A'nın, D işini bitirince ona katılır. Ekip harfleri A–D; yarışmadaki "Kişi 1–3" test yüzleri demek. Herkes kendi modülünde kodlama asistanı kullanır.

### Kontrol kapıları

- **G0 16:30:** FLAME yükleniyor, MediaPipe ve video çözme çalışıyor, görüntüleyici GLB açıyor.
- **G1 19:30:** Uçtan uca ilk sürüm: fotoğraf → dokulu kafa → kaydırıcı burnu oynatıyor. Etiket v0.1 (acil durum sürümü).
- **G2 01:00:** Tüm zorunlular (F1–F12) 4 yüzde çalışıyor, süre 60 sn altında. Etiket v0.5.
- **G3 06:00:** Özellik dondurma. Etiket v0.9.
- **G4 11:30:** Sürüm adayı; 12:00 sert dondurma; 12:30 v1.0 ve test üretimi.

### Altın kurallar

1. Main dalında her saat çalışan bir sürüm dursun.
2. 06:00'dan sonra yeni özellik yok, yalnız hata düzeltme.
3. Test ve gönüllü fotoğrafları hiçbir buluta, AI asistanına ve repoya girmez.
4. Her riskli adımın arayüzde kapatma anahtarı olsun: 12:30'dan sonra kod değişmez.

## 1. Şimdi: ilk 30 dakika (15:00–15:30)

En kritik iş FLAME kaydı: ana yol bu dosyalara bağlı, kayıt hemen başlamalı.

- [ ] **Herkes:** Planı 10 dakikada oku, yöntemi onayla, isimleri A/B/C/D'ye yerleştir.
- [ ] **A:** flame.is.tue.mpg.de'ye kayıt ol, e-postayı onayla, FLAME 2023 Open'ı indir, lisansı oku. 16:00'ya kadar inmezse 14. bölümdeki B planı. İner inmez Adım 0: flame\_base.glb (β = 0, UV'li), nose\_mask.json ve nokta eşlemesi main'e; herkes bunlarla başlar.
- [ ] **B (GPU'lu makine):** Python 3.11 sanal ortamı; torch (CUDA), mediapipe, opencv-python, numpy, scipy, fastapi, uvicorn, open3d, trimesh, pillow, pillow-heif, imageio-ffmpeg. Hepsinin 3.11 tekerleği olduğunu kurulumda doğrula.
- [ ] **C:** GitHub'da özel repo (sonra jüriye açılacak). İlk commit'te .gitignore: data/, outputs/, \*.heic, \*.jpg, \*.jpeg, \*.mov, \*.mp4, \*.glb, \*.obj, \*.pkl, \*.npz; istisna: assets/ altındaki Adım 0 dosyaları (lisansı uygunsa). Arayüz görselleri SVG olsun. Vite + düz JS/TS + Three.js iskeleti; kütüphaneler npm ile yerelde, CDN yok.
- [ ] **D:** Organizasyona aşağıdaki soruları sor; çekim köşesini hazırla (düz açık renk duvar, eşit ışık); 15:30'da 4 kişinin test çekimini yönet; herkesin göz bebekleri arası mesafesini cetvelle ölç. GPU'suz laptopta kendi ortamını kur (9. bölüm).

### Organizasyona sorulacaklar

1. Test verisinde her kişi için hangi dosyalar olacak: ön ve ±45°'nin yanında ±90° profil ve video da var mı?
2. Formatlar ve dosya adları ne: HEIC mi JPG mi, MOV mu MP4 mü? Veri USB ile mi, link ile mi verilecek?
3. Veri tam saat kaçta geliyor, kod dondurma 12:30 mu? Veriden önce mi dondurmalıyız?
4. Raporun 10.4 maddesi açılışta geliştirme seti verileceğini yazıyor; biçim örneği olarak tek bir set alabilir miyiz?
5. Yükleme paneli ne zaman açılıyor; slayt ve raporu önceden yükleyebilir miyiz?
6. Sunumda HDMI ve ekran var mı, kendi laptopumuzla canlı demo yapabilir miyiz?
7. Hız bonusu için süre ne zaman başlıyor: dosyalar yüklenince mi, "Oluştur"a basınca mı?

## 2. Puan matematiği ve öncelikler

Bonuslar (35) neredeyse benzerlik (40) kadar. Raporda "Nice to Have" yazan F14–F17 aslında B ve C puanının içinde: hepsi puanlı iş.

| Kriter | Puan | Nasıl alırız | Sahibi | Öncelik |
| --- | --- | --- | --- | --- |
| A1 Genel benzerlik | 8 | Çok açılı oturtma, fotoğraf dokusu, fotoğrafla örtüşme görünümü | A, B | P1 |
| A2 Ten dokusu | 8 | Görünürlük ve maske ağırlıklı izdüşüm, pozlama eşitleme, çok bantlı harmanlama | B | P1 |
| A3 Profilde burun | 8 | Burun modları ve profil siluetiyle burun düzeltme (profil fotoğrafı ya da video karesi) | A | P1 |
| A4 Önden ve alttan burun | 8 | Ön fotoğraftan kanat genişliği ve orta hat; burunda ön fotoğraf dokusu öncelikli | A, B | P1 |
| A5 Bütünlük | 8 | Sınırlı ve düzgünleştirilmiş düzeltme, boyun deliğini kapatma, sivri ve çatlak kontrolü | A | P1 |
| B 6 temel araç | 24 | Araç başına \~4 puan: çalışır, birim doğru, geçiş yumuşak, simetrik ve anatomik | C | P1 |
| B 6 ek araç | 6 | Aynı deformasyon motoru, yeni bölgeler | C | P2 |
| C Görünüm ve karşılaştırma | \~12 | 6 standart görünüm, yan yana, perde, araç seçilince kamera geçişi | C | P1 |
| C Ek görseller | \~8 | Ölçüm çizgileri, mm fark haritası, PNG/PDF pafta | C | P2 |
| D Sunum ve teknik derinlik | 10 | Net anlatım, gerekçe, lisans beyanı, sınırlar, akıcı demo | D ve herkes | P1, son 6 saat |
| Hız bonusu | +20 | 1 dk altı: ağır ağ yok, ısınmış sunucu, süre ekranda | B, D | P1 |
| Video bonusu | +5 | Video kareleri profil, nokta ve doku kaynağı | D, A | P1 |
| Ek kişi bonusu | +10 | Yüz-2 ve Yüz-3 de otomatik ve sağlam çalışsın | Herkes | P1 |

A maddeleri 0–4 seviyeyle puanlanır; maddeler eşit ağırlıklıysa her seviye 2 puan. C'nin iç dağılımı raporda yok; \~ işaretli değerler tahmin. Hız bonuslarının birikmediğini, en yüksek dilimin (+20) geçtiğini varsayıyoruz.

## 3. Yöntem: ekip kararı

Ekip kararı: FLAME 2023 Open şablonu ön, ±45° fotoğraflara ve video karelerine MediaPipe noktalarıyla oturtulur. Sonra yalnız burun üç kaynakla ince ayarlanır: burun noktaları, profil/video siluetı ve ±45° burun konturu. Bu ayar iki adımlıdır: önce FLAME'in burna özel istatistiksel modları, sonra köşe bazlı serbest düzeltme. Oturtma kodunu kendimiz yazıyoruz; ayrı bir emniyet kemeri (yalnız yüz maskesi) kurulmuyor.

### Seçenekler

| Yöntem | Süre | Burun kişiye özgü mü? | Risk | Lisans | Karar |
| --- | --- | --- | --- | --- | --- |
| FLAME + çok açılı nokta oturtma + siluetle burun + fotoğraf dokusu | 10–30 sn, GPU gerekmez | Evet, 3 katmanla (aşağıda) | Orta; kod bizim | CC-BY-4.0, Apache-2.0 | Ana yol |
| Tek görüntüden FLAME tahmini (DECA, EMOCA, MICA vb.) | Hızlı | Hayır; burnu ortalamaya çeker, rapor da uyarıyor | Düşük | Çoğu ticari olmayan | Hayır |
| VGGT nokta bulutu + şablona oturtma | GPU'da birkaç sn | Belki; 3 geniş açılı yüz görüntüsünde derinlik gürültülü olabilir | Yüksek: VRAM ve kurulum | Ticari checkpoint başvuruyla | Yalnız vakit kalırsa deney |
| Skullptor (CVPR 2026) | Saniyeler | Muhtemelen iyi | Kod ve ağırlık yayını doğrulanamadı | Belirsiz | Hayır |
| Görselden genel 3D üretim (TRELLIS, Hunyuan3D vb.) | 10–60 sn | Hayır; ayrıntı uydurur, topoloji her seferinde farklı | Yüksek | Karışık | Hayır |
| Videodan fotogrametri (COLMAP) | Dakikalar | Yüzde doku az, sık başarısız | Yüksek | Açık | Hayır |

Kaynaklar: [Skullptor proje sayfası](https://ubisoft-laforge.github.io/character/skullptor), [VGGT-1B-Commercial](https://huggingface.co/facebook/VGGT-1B-Commercial), [FLAME](https://flame.is.tue.mpg.de/).

### Hibrit önerisinin değerlendirmesi

| Konu | Karar | Gerekçe |
| --- | --- | --- |
| Ana yol | FLAME + çok açılı nokta oturtma + yalnız burun ince ayarı | Ayberk'in A yöntemi ve 2 aşamalı planıyla aynı çekirdek; saniyeler sürer |
| Burun kaynakları | Burun noktaları, profil/video siluetı, ±45° burun konturu | Laplace yumuşaklık ve küçüklük cezası burnu buruşturmaz |
| Burna özel FLAME modları | 2. aşamanın ilk adımı | FLAME şekil uzayı burun bölgesine daraltılır, SVD ile \~20–30 mod çıkar; önce modlar, sonra serbest köşe ayarı oturtulur. Ek veri, lisans ve kayıt gerekmez; A için \~1 saat |
| MICA/DECA başlangıcı | Şimdilik yok | FLAME 2020 ve ticari olmayan lisans ister; kurulum 1–2 saat |
| Leeds burun veritabanı | Kullanılmıyor | 44 burun bir yüz modelinden üretilmiş; en yakınını seçmek kişinin kendi burnunu vermez; FLAME'e kayıt 3–5 saat |
| Diğer burun veri setleri (Headspace, FaceScape) | Kullanılmıyor | Ticari olmayan lisans ve imzalı başvuru istiyorlar; etkinlik süresinde gelmez |
| Emniyet kemeri (yalnız yüz maskesi) | Kurulmuyor | A güvencesi: güvenli mod ve yedek GPU'lu makine |
| Oturtma kodu | Kendimiz yazıyoruz | Multiview-3DMM-Fitting yalnız referans: FLAME 2020, burunda 9 noktalı landmark, lisansı doğrulanamadı |

Kaynaklar: [Leeds burun veritabanı (CC BY 4.0)](https://archive.researchdata.leeds.ac.uk/1084/), [Multiview-3DMM-Fitting](https://github.com/YuelangX/Multiview-3DMM-Fitting).

### Akış ve hedef süreler (GPU'lu makine için tahmin)

1. **Girdi:** Fotoğrafları EXIF yönüne göre düzelt, HEIC aç; videodan \~16 kare çıkar (ffmpeg). 1–2 sn.
2. **Yüz noktaları:** MediaPipe Face Landmarker; her görüntüde 478 nokta, iris ve ifade katsayıları. Yaw'a göre yuvaları otomatik ata, kalite kontrol yap. \~1 sn.
3. **Çok açılı oturtma:** Ortak FLAME şekli (β); görünüm başına kamera ve küçük ifade; perspektif kamera (EXIF odak uzaklığı); Huber kaybı. 2–5 sn.
4. **Ölçek:** İris çapı ≈ 11,7 mm varsayımıyla model gerçek ölçeğe getirilir. Anında.
5. **Burun düzeltme:** Önce \~20–30 burun modu, sonra köşe bazlı, düzgünleştirilmiş, sınırlı düzeltme; kaynaklar burun noktaları, profil/video siluetı ve ±45° burun konturu. 1–2 sn.
6. **Doku:** 2048² UV'ye izdüşüm; görünürlük, maske ve açı ağırlığı; pozlama eşitleme; çok bantlı harmanlama; boşluk doldurma. 3–8 sn.
7. **Dışa aktarma:** GLB (doku gömülü), OBJ/MTL/PNG ve model.json; tarayıcıda açılır. \~1 sn.

Toplam hedef 10–20 sn; CPU'da 40 sn altı. 1 dakika sınırına geniş pay kalır.

### Burnun ortalama değil, kişinin kendi burnu olması

1. **Çok açılı nokta oturtma:** ±45° fotoğraflar burun ucunun öne çıkıklığını ve sırt çizgisini derinlikte görür. Tek görüntülü yöntemlerin ortalamaya kaçışı burada kırılır. Burun noktaları 2–3 kat ağırlıklı.
2. **Burun modları ve şablon dışı siluet düzeltmesi:** Önce FLAME şekil uzayının burna daraltılmış \~20–30 istatistiksel modu üç kaynağa oturtulur; az parametre olduğu için burun hep makul bir burun olur. Sonra profil kaynağı (±90° fotoğraf, yoksa videonun en çok dönmüş kareleri) maskelenir. Modelin profil eğrisi alın–dudak–çene konturuyla hizalanır, burun bölgesi köşe köşe fotoğraf konturuna itilir. Kemer, uç çıkıklığı, nazolabial açı ve kolumella buradan gelir. ±45° fotoğraflarda burnun yanağa karşı konturu da kenar tabanlı bir yöntemle çıkarılır (ten tene olduğu için maske ayıramaz); profil fotoğrafı yoksa sırt ve uç şeklini o verir.
3. **Önden ve alttan:** Kanat tabanı genişliği, burun delikleri ve orta hattan yanal sapma ön fotoğraf noktalarından düzeltilir. Burun dokusu ağırlıkla ön fotoğraftan alınır.
4. **Kanıt:** Arayüzdeki "Fotoğrafla örtüşme" görünümü modeli kurtarılan kamerayla fotoğrafın üstüne bindirir ve ortalama kontur sapmasını mm olarak gösterir.

Ölçek varsayımı: iris çapı kişiden kişiye yaklaşık ±0,5 mm değişir; bu, modelde yaklaşık ±%4 ölçek belirsizliği demek. Sunumda sınır olarak açıkça söyleyin. 15:30 çekiminde ekibin göz bebekleri arası mesafesi cetvelle ölçülür; G1'de iris ölçeği FLAME'in kendi ölçeğiyle karşılaştırılır ve gerçeğe yakın olan varsayılan olur.

### Saat-0 doğrulamaları

Bu noktaları arama ile kesinleştiremedik; her biri süre sınırlı bir deneme ve B planıyla başlar.

| Doğrulanacak | Sahibi | Son saat | Olmazsa |
| --- | --- | --- | --- |
| FLAME 2023 Open paketinde UV'li şablon, MediaPipe nokta eşlemesi ve bölge maskeleri var mı; UV'li şablonda köşe ve UV noktası sayısı; hazır eşleme kaç noktayı, burunda kaçını kapsıyor | A | 16:30 | UV yoksa xatlas ile kendi UV'miz; eşleme yoksa MediaPipe kanonik yüz ağından kendi eşlememiz (\~1,5 saat) |
| FLAME .pkl dosyası chumpy istiyor mu | A | 16:00 | numpy<1.24'lü ayrı ortamda açıp .npz'ye çevir |
| MediaPipe profilde (60–90°) nokta buluyor mu | D | 16:30 | Profil kamerasını siluet hizalamasıyla bul; videonun 60–75° karelerini kullan |
| iPhone HEIC ve HEVC .MOV, Android JPG ve MP4 açılıyor mu | D | 16:30 | pillow-heif ve imageio-ffmpeg; son çare ffmpeg komut satırı |
| Three.js'te iki görünüm ve perde (scissor) | C | 16:30 | Tek görünüm ve iki render hedefi |

## 4. Mimari ve ortak sözleşmeler

Tek repo, iki parça: Python FastAPI arka uç (localhost:8000) ve Vite + JS/TS + Three.js ön yüz. Her şey yerelde çalışır; internete veri gitmez. Test günü sunucu yalnız 127.0.0.1'de dinler.

```text
TARAYICI (Vite + JS/TS + Three.js)
  [Yükleme ekranı] --POST /api/reconstruct--> YEREL API
  [Model ve düzenleme] <--model.glb, süreler, kameralar-- YEREL API
  [Karşılaştırma ve çıktı]: yan yana, perde, ölçüm, fark haritası, pafta, değişiklik JSON

YEREL API (Python FastAPI, yalnız 127.0.0.1:8000)
  [Girdi ve kalite] -> [Geometri: FLAME çok açılı, iris ile gerçek ölçek, burun modları ve siluet]
                    -> [Doku: UV izdüşümü, pozlama eşitleme, çok bantlı harman]
                    -> [Dışa aktarma: GLB, OBJ + PNG, model.json] --otomatik kayıt--> outputs/yuz-1/
```

Tarayıcı fotoğrafları yerel API'ye yollar; API dört aşamadan sonra dokulu GLB'yi döner ve aynı anda outputs klasörüne kaydeder. Burun araçları tarayıcıda çalışır; her kaydırıcı hareketinde model orijinalden yeniden hesaplanır.

### Repo yapısı

```text
backend/   app.py (FastAPI)
           pipeline/  io, qc, landmarks, fit, nose, texture, export
           assets/    Adım 0 dosyaları (lisansı uygunsa repoda); FLAME .pkl ve UV önbelleği repoya girmez
frontend/  src/  upload, viewer, compare, tools, measure, pafta
docs/      plan, sözleşmeler, lisanslar
data/, outputs/  → .gitignore
```

### Ortak kurallar

- **Birim:** Dosya ve sahne metre (glTF standardı, FLAME'in kendi birimi); kaydırıcı, ölçüm ve değişiklik JSON'u mm ve derece. Araçlar mm değerini ×0,001 ile uygular. Three.js kamerası near 0,01, far 10.
- **Eksenler:** Y yukarı, Z ileri (yüzün baktığı yön), X yanal. FLAME'in eksenlerini ilk saatte doğrulayın; sağ-sol işaretini (kişinin sağı mı, bakanın sağı mı) bir kez yazın, herkes ona uysun.
- **Sabit topoloji:** FLAME köşe numaraları değişmez. Çapa noktaları bölünmemiş FLAME şablonunda köşe numarasıyla bir kez seçilir; arka uç bu noktaların kişiye özgü koordinatlarını model.json'da verir. GLB, UV dikişlerinde köşeleri çoğalttığı için araçlar ve ölçümler köşe numarasıyla değil bu koordinatlarla çalışır; dikişteki çift köşeler aynı yer değiştirmeyi alır, çatlak oluşmaz.
- **Siluet sözleşmesi:** silhouettes.json; her görünüm için view\_id, görüntü yolu, tahmini yaw, taraf (sağ/sol) ve nasion → pronasale → subnazale boyunca 40 noktalık 2D kontur. A üretir, D işini bitirince katılır; burun ince ayarı yalnız bu dosyayı okur.
- **Dışa aktarma:** "Model" dosyası her zaman düzenlenmemiş orijinaldir; düzenlenmiş GLB ayrıca verilir.

### API

| Uç | Girdi | Çıktı |
| --- | --- | --- |
| POST /api/check | Tek dosya | Yuva tahmini (ön, sağ 45, sol 45, sağ 90, sol 90, video), yaw, uyarılar |
| POST /api/reconstruct | Tüm dosyalar, herhangi sırada; isteğe bağlı elle yuva | Model kimliği, model.glb adresi, aşama süreleri, uyarılar, çapa noktaları, kameralar, metrikler |
| GET /outputs/{id}/… | — | model.glb, model.obj + .mtl + texture.png, model.json |
| POST /api/purge | — | Yüklenen ve üretilen tüm verileri siler |

### Araç tablosu (tek doğru kaynak; arayüz bu tablodan üretilir)

| Kimlik | Araç | Birim, aralık | Referans görünüm | Seviye | Deformasyon |
| --- | --- | --- | --- | --- | --- |
| dorsal\_hump | Burun sırtı kemeri | mm, −4/+2 | Profil | Temel | Sırt boyunca tümsek ağırlığıyla Z yönünde öteleme; tepe = değer |
| tip\_projection | Burun ucu çıkıklığı | mm, ±4 | Profil, alt | Temel | Uç löbülü Z yönünde öteleme |
| tip\_rotation | Burun ucu kalkıklığı | derece, ±15 | Profil | Temel | Subnazale pivotunda X ekseni etrafında dönme; nazolabial açı tam değer kadar değişir |
| tip\_width | Burun ucu genişliği | mm, −3/+1 | Ön, alt | Temel | Uç bölgesinde orta hatta göre X ölçekleme |
| alar\_base\_width | Kanat tabanı genişliği | mm, −4/+2 | Ön, alt | Temel | Kanat tabanında X ölçekleme, iki taraf eşit |
| dorsal\_width | Burun sırtı genişliği | mm, ±2 | Ön | Temel | Sırt yan duvarlarında X ölçekleme |
| radix | Burun kökü | mm, ±3 | Profil | Ek | Nasion çevresinde Z öteleme |
| nose\_length | Burun uzunluğu | mm, ±5 | Profil | Ek | Uç, nasion→uç ekseninde öteleme; sırt doğrusal gerilir |
| columella | Delikler arası köprü | mm, ±3 | Profil, alt | Ek | Kolumella Y yönünde öteleme |
| alar\_flare | Kanat açıklığı | mm, ±2 | Alt, ön | Ek | Kanat kenarı dışa öteleme |
| deviation | Eğrilik düzeltme | %, 0–100 | Ön | Ek | Burnun yüz orta düzlemine göre asimetrik kısmını yüzde kadar siler |
| supratip | Uç üstü çukurluğu | mm, ±2 | Profil, çapraz | Ek | Uç üstünde küçük Gauss çukuru (Z) |

### Değişiklik JSON'u (F12)

```json
{"model_id": "yuz-1", "app_version": "v1.0",
 "units": {"length": "mm", "angle": "deg"},
 "changes": [{"tool": "dorsal_hump", "label": "Burun sırtı kemeri", "value": -2.0, "unit": "mm"}],
 "measurements": {"before": {"nasolabial_deg": 94.0}, "after": {"nasolabial_deg": 104.0}},
 "created_at": "2026-12-06T12:34:00+03:00"}
```

## 5. Zaman çizelgesi ve kapılar

| Saat | Faz | İçerik | Kapı |
| --- | --- | --- | --- |
| Cmt 15:00–16:30 | Kurulum | FLAME, ortam, test çekimi, saat-0 doğrulamaları | G0 16:30 |
| Cmt 16:30–19:30 | Faz 1 · İskelet | Fotoğraf → dokulu kafa → kaydırıcı burnu oynatır | G1 19:30 (v0.1) |
| Cmt 20:00–01:00 | Faz 2 · Zorunlular | F1–F12 dört yüzde, kalite, 60 sn altı | G2 01:00 (v0.5) |
| Paz 01:00–06:00 | Faz 3 · Puan toplama | Ek araçlar, ölçüm, pafta; uyku: önce C+D, sonra A+B | G3 06:00 (v0.9, özellik dondurma) |
| Paz 06:00–12:00 | Faz 4 · Sağlamlaştırma | Yalnız hata düzeltme; provalar 08:00, 10:30, 11:45 | G4 11:30 (v1.0-rc), 12:00 sert dondurma |
| Paz 12:30–16:00 | Test ve sunum | 12:30 veri, 13:00 teslim, 13:30 sonrası 5 dk sunum | 12:30 v1.0 |

Bir kapı tutmazsa yeni işe geçilmez; herkes o kapıyı geçirmek için entegrasyona döner. Uyku vardiyaları: C ve D 01:00–03:30, A ve B 03:30–06:00. Sunumu yapacak kişi mutlaka uyusun.

## 6. Kişi A — Geometri (rekonstrüksiyon ve burun)

A, fotoğraflardan kişiye özgü FLAME kafasını gerçek ölçekte (metre) çıkarır; profil siluetini ve ±45° burun konturunu çıkarıp burnu bunlara oturtur. D, işini bitirince siluet ve konturda A'ya katılır. A1, A3, A4 ve A5'in sahibi.

### İlk 2 saat (15:00–17:00)

- [ ] FLAME kaydı, indirme, lisans. Paketi incele: şablon, UV, bölge maskeleri, nokta eşlemesi. UV'li şablonda köşe ve UV noktası sayısını not et; farklıysa GLB köşeleri dikişte çoğaltır.
- [ ] Kendi küçük FLAME katmanın (PyTorch): v = şablon + shapedirs·β + exprdirs·ψ; poz şimdilik sıfır. Adım 0 (\~30 dk): flame\_base.glb (β = 0, ifade 0, UV'li), nose\_mask.json ve nokta eşlemesini main'e at; C'nin görüntüleyicisinde açıldığını gör. B ve C bunlarla başlar.
- [ ] MediaPipe → FLAME nokta eşlemesi: pakette varsa kullan. Yoksa MediaPipe kanonik yüz ağını (468 nokta, Apache-2.0) \~10 çapa noktayla FLAME'e hizala, her noktaya en yakın yüzey noktasını (üçgen + barisentrik) ata. Yüz ovali noktalarını çıkar. Hazır eşlemenin kaç noktayı, burunda kaçını kapsadığını say.
- [ ] Ön fotoğrafla tek görünümlü oturtma (cv2.solvePnP + β); sonucu fotoğrafa bindirerek kontrol et. Yapı için Multiview-3DMM-Fitting reposuna yalnız referans olarak bakılır; kod bizim yazılır.

### Faz 1 (17:00–19:30) → G1

1. Çok açılı ortak oturtma: ortak β (100–300 bileşen), görünüm başına R, t ve küçük ψ. Perspektif kamera; odak EXIF'ten başlar ve ortak f hafif düzenlileştirmeyle optimize edilir: f\_px = f35 / 36 × uzun kenar px (EXIF yoksa 26 mm varsay).
2. Kayıp: Huber(yeniden izdüşüm hatası) + λ‖β‖² + λ‖ψ‖². |yaw| > 25° olan görünümde uzak taraf noktalarının ağırlığı 0; burun noktaları ×2–3.
3. Kanonik hizalama: baş dik, yüz +Z. Mesh ve kameraları B'ye ver.

### Faz 2 (20:00–01:00) → G2

1. **Ölçek:** Ön fotoğrafta IPD\_mm = 11,7 × IPD\_px / iris\_çapı\_px. İris ve göz bebekleri aynı derinlikte olduğundan perspektif sadeleşir. Modeli bu IPD'ye ölçekle. G1'de çekimdeki cetvel ölçümleriyle karşılaştır; FLAME'in kendi ölçeği daha yakınsa varsayılan o olur. 54–74 mm dışındaki sonuçta uyar.
2. **Profil kaynağı:** ±90° fotoğraf varsa o; yoksa videonun en büyük |yaw| kareleri, iki taraftan.
3. **Profil kamerası:** Noktalar bulunursa onlardan. Bulunmazsa yaw ±90° ile başlat; burun hariç alın–dudak–çene konturuyla 2D benzerlik ICP yap.
4. **±45° burun konturu (silhouettes.json; D işini bitirince katılır):** Burun yanağın önünde, ten tene durur; kişi maskesi ayıramaz, kenar tabanlı çıkar. MediaPipe burun noktalarıyla ilgi bölgesi; bilateral filtre + Scharr; kenarı kaba modelin izdüşen konturuna dik doğrultuda ±15 px içinde ara. Nasion → pronasale → subnazale boyunca 40 nokta; debug görseli yalnız yerelde. Hedef 3 sn altı.
5. **Burun modları (ince ayarın ilk adımı):** FLAME'in yalnız kimlik (şekil) sütunlarını al; shapedirs boyutuna bak, ifade sütunlarını dışarıda bırak. Burun bölgesi köşelerini, bölge kenarında sıfıra inen ağırlıkla SVD'den önce çarp; \~20–30 istatistiksel burun modu çıkar, bir kez hesaplayıp önbelleğe al. 2. aşamada β donuk kalır; ayrı mod katsayıları α (öncül ‖α‖²) önce üç veri terimine oturtulur, serbest köşe düzeltmesi bunun üstüne gelir. Modların neye karşılık geldiğini (kemer, kalkıklık vb.) render'a bakarak doğrula. Kendi kapatma anahtarı olsun; güvenli modda yalnız burun noktalarıyla çalışır. \~1 saat.
6. **Serbest burun düzeltmesi (modlardan sonra):** Modelin burun siluet köşelerini fotoğraf konturuna doğru it. Veri terimleri: burun noktaları, profil/video siluetı, ±45° burun konturu. Cezalar: Laplace yumuşaklık ve küçüklük (‖Δ‖²). Varsayılan simetrik, |Δ| ≤ 6 mm, bölge kenarında sıfıra inen ağırlık. Ortalama kontur sapması eşiği aşarsa düzeltmeyi otomatik kapat ve logla.
7. **Önden düzeltme:** Kanat genişliği ve burun orta hattının yanal sapması.
8. **Bütünlük:** Boyun deliğini kapat (alt görünümde kafanın içi görünmesin), göz kürelerini koru.

### Faz 3 (01:00–06:00) → G3

- Saç hacmi (isteğe bağlı): kafa derisini ön ve profil siluetine göre dışa şişir. Aynı siluet kodu; sınırlı ve düzgünleştirilmiş.
- Daha pürüzsüz profil için bir kez alt bölme (isteğe bağlı; UV'yi yüz köşesi bazında böl).
- 4 ve daha fazla yüzde parametre ayarı; Frankfort düzlemine hizalama (isteğe bağlı).

### Bitti tanımı (hedefler)

- 4 takım yüzünde oturtma 5 sn, geometri toplamı (kontur ve burun dahil) 10 sn altında; profil kontur sapması 1,5 mm altında; hiçbir açıdan sivri, basamak ya da çatlak yok.

### Tuzaklar

- FLAME .pkl chumpy hatası verebilir: numpy<1.24'lü ayrı ortamda açıp .npz'ye çevir.
- Ortografik kamera burnu büyütür: telefon yakından çeker, perspektif şart.
- MediaPipe ±45°'de görünmeyen yanağın noktalarını da uydurur; ağırlığını sıfırla.
- Fotoğraflar arasında ifade farkı olabilir: ψ görünüm başına, ama küçük tutulmalı.

## 7. Kişi B — Doku ve dışa aktarma (test günü operatörü)

B dokuyu üretir, modeli dışa aktarır ve akışı üretim makinesinde 1 dakikanın altında tutar. A2'nin sahibi; hız bonusunda D ile birlikte.

### İlk 2 saat (15:00–17:00)

- [ ] GPU'lu makinede ortam (1. bölüm); MediaPipe face\_landmarker.task ve selfie multiclass segmentasyon modellerini indir.
- [ ] UV rasterleştirme önbelleği: A'nın Adım 0 şablonuyla texel → üçgen + barisentrik tablo; bir kez hesaplanır.
- [ ] GLB yazıcı: trimesh, doku gömülü JPEG, metre birimi, roughness 0,85, metallic 0; C'nin görüntüleyicisinde açılıyor.
- [ ] Şablon ve ön fotoğrafla ilk izdüşüm denemesi; A'nın kameraları gelene kadar cv2.solvePnP ile.

### Faz 1 (17:00–19:30) → G1

1. **İlk doku:** Ön ve ±45° görünümlerden basit ağırlıklı ortalama (görünür × max(0, n·v)³). Kaba ama uçtan uca.
2. **Dışa aktarma:** outputs/\<id>/ altına model.glb (doku gömülü), model.obj + .mtl + texture.png ve model.json (çapa noktaları, kameralar, süreler).
3. **Entegrasyon:** D'nin API'siyle GPU'lu makinede uçtan uca ilk çalıştırma.

### Faz 2 (20:00–01:00) → G2

1. **Doku izdüşümü:** Kişi başına texel konumu ve normali → her görünüme izdüşüm → görünürlük (Open3D RaycastingScene ya da kendi z-buffer'ın). Ağırlık = görünür × kişi maskesi × max(0, n·v)³ × yüz ortasında ön görünüm önceliği.
2. **Pozlama eşitleme:** Her görünüm için ön görünüme göre kanal kazancı, ortak texel'lerden.
3. **Çok bantlı harmanlama:** 2048² UV'de Laplace piramidi, 5 seviye; dikiş izi kalmaz.
4. **Boşluklar:** Görülmeyen kafa derisi saç rengiyle, diğerleri ten rengiyle yumuşak doldurulur. UV adası kenarları 8 px genişletilir. Göz küreleri yalnız ön görünümden.
5. **Video kareleri:** D'nin seçtiği yan kareler yanak ve kulak önü için ek doku kaynağı.

### Faz 3 (01:00–06:00) → G3

- **Hız:** Doku için 2048 px görüntü, görünüm başına iş parçacığı; GPU'lu makinede doku + GLB 4 sn altı. Isınma ve süre ölçümü D ile birlikte.
- **Kötü görünümü çıkar:** A'nın görünüm başına yeniden izdüşüm hatası eşiği aşarsa o görünüm dokuya katılmaz.

### Bitti tanımı (hedefler)

- 4 yüzde doku + GLB GPU'lu makinede 4 sn altında; toplam akış GPU'da 20 sn, CPU'da 40 sn altında.
- Dikiş ve hayalet (çift kenar) görünmüyor.
- outputs/\<id>/ altında GLB, OBJ + MTL + PNG ve model.json otomatik oluşuyor.

### Tuzaklar

- Kişi maskesi kullanılmazsa duvar rengi burun ucuna boyanır.
- Doku zaten fotoğraf ışığını taşır; parlak malzeme plastik gösterir.
- GLB köşeleri UV dikişlerinde çoğaltır: model.json'daki çapa noktaları FLAME köşe numarasından hesaplanır, GLB numarasından değil.

## 8. Kişi C — Ön yüz

C, hekim ve hastanın teknik bilgi olmadan kullanacağı tüm ekranları ve 12 burun aracını yapar. B (30) ve C (20) kriterlerinin sahibi. Ön yüz tek kişide olduğu için sıra önemli: önce F1–F12 (P1), sonra ek araçlar, ölçüm, fark haritası ve pafta (P2).

### İlk 2 saat (15:00–17:00)

- [ ] Repo, .gitignore ve Vite + düz JS/TS + Three.js iskeleti (npm ile yerelde, CDN yok); /api isteğini arka uca yönlendiren proxy (geliştirmede takım hotspot'unda D'nin yerel IP'si, test günü 127.0.0.1:8000).
- [ ] Görüntüleyici: GLTFLoader + OrbitControls (fare ve dokunma); renk uzayı sRGB; sahne metre biriminde.
- [ ] 6 standart görünüm düğmesi: 0°, +45°, +90°, −45°, −90°, alt. Sabit kamera konumları, yumuşak geçiş.
- [ ] Perde prototipi (saat-0 doğrulaması): aynı sahnede iki mesh, scissor ile ekranı böl, sürüklenebilir çizgi.
- [ ] Deformasyon motoru iskeleti: deform(P0, çapalar, parametreler) → P. Her değişiklikte orijinalden baştan hesaplanır; geri alma ve araç sırası sorun çıkarmaz. \~20 bin köşede 2 ms altı.

### Faz 1 (17:00–19:30) → G1

1. **Yükleme ekranı:** Tek büyük bırakma alanı + 3 etiketli zorunlu yuva (poz çizimleri SVG) + isteğe bağlı sağ profil, sol profil, video.
2. **Otomatik yerleşim:** Dosya bırakılınca /api/check çağrılır; dosya doğru yuvaya oturur, uyarı kartları ve "yer değiştir" önerisi çıkar.
3. **Üretim:** "Modeli oluştur" → aşama adlarıyla ilerleme ve kronometre. Kronometre ilk dosya bırakıldığı anda başlar (F18).
4. **Köşe seçici debug sayfası:** Bölünmemiş FLAME şablonuna (Adım 0) tıkla → FLAME köşe numarası. Numaralar A'ya; arka uç koordinatlarını model.json'da döner. Çapa noktaları: glabella, nasion, rhinion, supratip, pronasale, kolumella, subnazale, labrale superius, alar crest sağ/sol, kanat tabanı sağ/sol, sırt sağ/sol, iç kantüs sağ/sol.
5. **Model ekranı ve ilk iki araç:** Ortada büyük model, yanda araç paneli (4. bölümdeki araç tablosundan otomatik üretilir); burun ucu çıkıklığı ve kemer.

### Faz 2 (20:00–01:00) → G2

1. **Ağırlıklar:** Çapa noktalarına uzaklıkla C¹ yumuşak düşüş (smoothstep ya da Wendland). Bölge çekirdeğinde ağırlık 1, böylece kaydırıcı değeri gerçek mm olur (sahnede ×0,001).
2. **Genişlik araçları:** x' = x · (1 + v·w / W0); W0 o bölgenin mevcut genişliği. Sağ ve sol eşit etkilenir, orta hatta süreksizlik olmaz.
3. **Uç kalkıklığı:** Subnazale pivotunda X ekseni etrafında v·w kadar dönme. Kolumella teğeti v° döner, nazolabial açı tam v° değişir.
4. **Sınırlar ve doğrulama:** Aralık uçlarında kendini kesme ve çökme testi; gerekirse yumuşak kırpma. Örnek: kemer azaltma düz sırt çizgisinin 1 mm'den fazla altına inmesin. Her araç için değer ver, ilgili mesafeyi ya da açıyı ölç: hata 0,05 mm / 0,5° altında. Arayüzde "Doğrulama" paneli; jüri sorusu 5'in cevabı.
5. **Kamera ve karşılaştırma:** Araç seçilince kamera referans görünüme döner (F7); birden çok referans varsa küçük geçiş düğmeleri. Öncesi/sonrası yan yana (iki görünüm, aynı kamera) ve perde (F8, F9); ÖNCESİ ve SONRASI etiketleri her zaman görünür.
6. **Geçmiş ve dışa aktarma:** Geri al, ileri al, sıfırla (F11). Dışa aktarma menüsü (F12): orijinal GLB, düzenlenmiş GLB (GLTFExporter, metre), OBJ zip, değişiklik JSON'u.
7. **Boş ve hata durumları:** Anlamlı metin, ör. "Henüz fotoğraf yüklenmedi".

### Faz 3 (01:00–06:00) → G3

- **6 ek araç:** 4. bölümdeki araç tablosu.
- **Ölçüm çizgileri (F15):** Profilde nazofrontal açı, nazolabial açı, uç çıkıklığı (mm ve Goode oranı), burun uzunluğu. Önde orta çizgi, kanat genişliği, iç kantüs arası. Altta kanat tabanı ve kolumella. 3D çizgi + etiket, öncesi → sonrası değerle.
- **Fark haritası (F16):** Köşe başına normal yönünde işaretli fark (mm): mavi azaltma, beyaz sıfır, kırmızı artırma; mm lejantı.
- **Pafta (F17):** Ekran dışı render; 6 görünüm × öncesi/sonrası ızgara, değişiklik listesi, ölçüm tablosu ve "Bu bir simülasyondur, cerrahi sonuç garantisi değildir" notu. PNG ve PDF (jsPDF).
- **Fotoğrafla örtüşme görünümü:** Giriş fotoğrafı + modelin aynı kamerayla render'ı, saydamlık kaydırıcısı. Jüri benzerliği kendi gözüyle görür.
- **Mobil uyum (F19):** Dar ekranda model üstte, araçlar alt panelde; büyük dokunma hedefleri.
- **Cila:** Işık modu (Fotoğraf: ışıksız doku / Stüdyo), "Video kullanıldı: N kare" rozeti, aşama süreleri paneli.

### Bitti tanımı

- Demo akışı takılmadan 2 dakikada yapılabiliyor.
- 12 araç aralık uçlarında anatomik görünüyor, doğrulama testleri geçiyor, ölçümler kaydırıcıyla canlı güncelleniyor.
- Mobil düzen telefonda, takımın hotspot'unda ve yüzsüz şablon modelle deneniyor.

### Tuzaklar

- Doku soluk görünüyorsa renk uzayı yanlıştır: texture.colorSpace = SRGBColorSpace.
- Doku zaten fotoğraf ışığını taşır; güçlü sahne ışığı çift gölge yapar.
- Metre biriminde kamera near/far (0,01 / 10) ayarlanmazsa model kırpılır.
- GLB köşeleri UV dikişlerinde çoğalır: araçlar köşe numarasıyla değil, model.json'daki çapa koordinatlarıyla çalışır.

## 9. Kişi D — Girdi, API ve sunum

D dosyaları açar, kalite kontrolünü ve video karelerini yapar, FastAPI sunucusunu yazar ve akışı birleştirir. İşi bitince A'ya (siluet ve ±45° kontur) ve B'ye yardım eder; 06:00'dan sonra sunumu ve belgeleri yönetir. F2'nin, video bonusunun ve D kriterinin (10) sahibi; hız bonusunda B ile birlikte.

### İlk 2 saat (15:00–17:00)

- [ ] Organizasyona soruları sor; 15:30'da test çekimini yönet (10. bölüm); herkesin göz bebekleri arası mesafesini cetvelle ölç.
- [ ] GPU'suz laptopta ortam: Python 3.11, CPU torch, mediapipe, opencv-python, numpy, scipy, fastapi, uvicorn, pillow, pillow-heif, imageio-ffmpeg.
- [ ] Gerçek telefon dosyalarıyla girdi testi: Pillow + pillow-heif + ImageOps.exif\_transpose; videodan imageio-ffmpeg ile kare çıkarma (HEVC .MOV, dikey video).
- [ ] MediaPipe'ı tüm video karelerinde çalıştır, kare başına yaw listesi çıkar: profilde nokta kaç dereceye kadar bulunuyor? Sonucu A'ya ver.
- [ ] FastAPI iskeleti: /api/check ve /api/reconstruct şimdilik FLAME şablonunun GLB'sini dönsün; outputs/ klasörü; aşama süresi ölçümü. Sunucu test günü yalnız 127.0.0.1'de; geliştirmede C için yalnız takım hotspot'undaki IP'de.

### Faz 1 (17:00–19:30) → G1

1. **Yuva atama:** MediaPipe dönüşüm matrisinden yaw: ön 15°'nin altında, çaprazlar 25–60°, profil 60°'nin üstünde (ya da yüz yoksa siluetle). Sağ-sol işaretini kendi fotoğraflarınızla doğrulayın.
2. **Akış:** /api/reconstruct → girdi → noktalar → A'nın geometrisi → B'nin dokusu ve dışa aktarması; aşama süreleri yanıtta.
3. **Video kareleri:** 15°'lik yaw kovaları (−75° … +75°), her kovada en keskin kare (Laplace varyansı); \~8–16 kare.
4. **Ön yüz dağıtımı:** Vite'ın derlediği dist/ klasörünü FastAPI aynı adresten (127.0.0.1:8000) sunar; uygulama tek komutla açılır. G1'de ana ve yedek GPU'lu makinelere ilk kurulum, her kapıda C'nin son derlemesiyle güncelle.

### Faz 2 (20:00–01:00) → G2

1. **Kalite kontrol (F2):** Türkçe, teknik olmayan mesajlar; arkadaşın planındaki metinler temel alınır. Durumlar: yüz yok, birden çok yüz, bulanık (Laplace varyansı, yüz bölgesi sabit boyuta ölçeklenerek), yüz küçük, yanlış poz (yer değiştirme önerisi), karanlık ya da aşırı parlak, dengesiz ışık, nötr değil (gülümseme, ağız açık), alın kapalı (saç maskesi). Tek engelleyici durum: ön fotoğrafta yüz yok. Diğerleri uyarı + "Yine de devam et".
2. **Video yönlendirme:** Noktalar oturtmaya, uç kareler A'nın siluetine, yan kareler B'nin dokusuna.
3. **Güvenli mod anahtarı:** Siluet ve video kapalı; nokta oturtma, yalnız burun noktalarıyla burun modları ve ön ağırlıklı doku.
4. **Asla çökme:** Her aşamada try/except ve geri düşüş. /api/purge ve sunucu açılışında otomatik temizlik.
5. **İşin bitince:** Siluet ve ±45° burun konturunda A'ya katıl (silhouettes.json), sonra B'ye.

### Faz 3 (01:00–06:00) → G3

- **Hız:** Sunucu açılışında modelleri yükle ve ısınma çalıştırması yap. Noktalar için görüntüleri 1280 px'e küçült; ffmpeg ile kare atla.
- **Sağlamlık:** 4 ve daha fazla yüzde uçtan uca deneme ve süre tablosu; karışık adlı dosya ve kötü örnek testleri.

### Faz 4 (06:00 sonrası): sunum sahibi

- README, proje raporu (2–3 sayfa PDF), 6 slayt, 2–3 dakikalık demo videosu ve jüri cevapları (12. bölüm).
- Lisans tablosunu (13. bölüm) resmi LICENSE dosyalarından doğrula.
- Test günü kayıt ve yükleme. Sunumu takımın en iyi konuşanı yapar; D hazırlar.

### Bitti tanımı

- Tüm telefon formatları açılıyor; karışık adlı dosyalar doğru yuvaya oturuyor; kalite uyarıları kötü örneklerde doğru çıkıyor.
- /api/reconstruct 4 yüzde uçtan uca çalışıyor; aşama süreleri yanıtta ve ekranda.

### Tuzaklar

- EXIF döndürmesi unutulursa yüz yan yatık gelir ve hiçbir adım çalışmaz.
- OpenCV iPhone HEVC .MOV dosyasını açamayabilir; ffmpeg kullanın.
- İlk istek model yükleme yüzünden yavaştır; ısınmayı kayıttan önce yapın.
- Sunucuyu 0.0.0.0'a açmayın; ortak Wi-Fi'da yüz fotoğrafları başkalarına açılır.

## 10. Test verisi ve sağlamlık

Geliştirme seti verilmiyor; test setimiz kendi yüzlerimiz. 15:30'da 4 kişi iki telefonla çekilir, gece başka gönüllülerle çeşitlendirilir.

### Çekim protokolü (kişi başı \~4 dk)

- **Telefonlar:** Bir iPhone (HEIC, HEVC .MOV) ve bir Android (JPG, MP4); varsayılan ana kamera.
- **Ortam:** Düz açık renk duvar, eşit ışık, nötr ifade, alın açık, gözlüksüz, yüz kadrajın büyük kısmında.
- **Pozlar:** Ön, sağ 45°, sol 45°, sağ 90°, sol 90° ve 5–10 sn video (baş sağdan sola yavaşça döner).
- **Kötü örnekler (kalite kontrol testi):** Bulanık, karanlık, gülümseyen, yanlış poz, gözlüklü, yüz çok küçük.
- **Klasör:** data/yuz-A/ … (repoya girmez). Bir kopyayı karışık dosya adlarıyla tutun; otomatik yuva atamayı böyle test edin.
- **Ölçek kontrolü:** Herkesin göz bebekleri arası mesafesi cetvelle ölçülüp not edilir; iris ölçeği ve FLAME'in kendi ölçeği bununla karşılaştırılır.

### Çeşitlilik (gece; yazılı onayla, etkinlik sonunda silinir)

- 3–4 gönüllü: sakallı, uzun saçlı, farklı ten renkleri, kemerli ve kalkık burunlar.

### Her yüzde çalışma kuralları

- Ön fotoğraf zorunlu; diğer yuvalar eksikse uyarıyla devam.
- MediaPipe yüz bulamazsa: yeniden boyutlandır, kenar dolgusu ekle, tekrar dene; yine olmazsa o görünümü atla.
- Siluet düzeltmesi hata eşiğini aşarsa otomatik kapanır; yüksek hatalı görünüm dokudan çıkarılır.
- İsteğe bağlı bir aşama süre sınırını aşarsa atlanır.
- Arayüzde "Güvenli mod" düğmesi; aynı girdi her seferinde aynı sonucu verir.

## 11. Test günü runbook (12:30–13:00)

Hedef: üç yüz 12:45'e kadar bitmiş, yükleme 12:55'te tamam. Operatör B, kayıt ve yükleme D, yedek makine A, dışa aktarma kontrolü C.

1. **12:00** Sert dondurma: v1.0-rc etiketi iki makinede de çalışıyor.
2. **12:10** Ana üretim makinesi prize takılı, yüksek performans modu, gereksiz uygulamalar kapalı, en az 10 GB boş disk, outputs/ boş. Sunucu açık, ısınma çalıştırması yapıldı, tarayıcı yükleme ekranında.
3. **12:20** OBS: tam ekran ve saat görünür (Windows saati ya da OBS saat kaynağı); 1080p, 30 fps, \~2500 kbps. 30 dakika ≈ 0,6 GB, dosya sınırı 2 GB. 10 saniyelik deneme kaydı al.
4. **12:28** Kayıt başlar. 12:30'da kod etiketi v1.0 ve push.
5. **12:30** Veri gelir → C:\\test\\yuz-1, yuz-2, yuz-3. Dosya sayısını ve formatları kontrol et.
6. **12:31** Yüz-1: tüm dosyaları tek seferde sürükle → yuvaları kontrol et → Oluştur → model (30 sn altı) → 6 görünümde hızlı tur → bir aracı oynat → GLB, JSON ve paftayı dışa aktar.
7. **12:36** Yüz-2; **12:41** Yüz-3; aynı adımlar.
8. **12:47** outputs/ altında her yüz için GLB, OBJ + doku, JSON ve pafta var mı?
9. **12:48** Kaydı durdur, dosyayı oynatıp kontrol et.
10. **12:50** hackathon.prosicht.com'a takım koduyla yükle: kayıt, modeller, JSON'lar. Slayt ve rapor önceden yüklenmiş olmalı.

### Bir yüz hata verirse (her deneme ≤ 2 dk; kişi başı sınır 10 dk)

1. Güvenli mod ile tekrar çalıştır.
2. Videoyu çıkarıp tekrar çalıştır.
3. Yuvaları elle ata.
4. Aynı sürümle yedek GPU'lu makinede çalıştır.

12:30'dan sonra kod değişmez; tüm geri düşüşler arayüzdeki anahtarlarla yapılır.

### Provalar

- **08:00, 10:30 ve 11:45:** Üçü de kayıtla, kronometreyle ve gerçek bir yükleme denemesiyle. Wi-Fi yükleme hızını ölçün; yavaşsa telefon hotspot'u yedek.

## 12. Teslim, sunum ve jüri soruları

Sunum 5 dakika: 2,5 dk slayt, 2 dk canlı demo, 30 sn pay. Canlı demo çökerse önceden çekilmiş demo videosu açılır.

### Teslim listesi

- [ ] GitHub repo (jüriye erişim) ve v1.0 etiketi
- [ ] README: kurulum, donanım, modeller ve lisanslar (ticari olmayanlar işaretli), kısa mimari, gizlilik
- [ ] Üç yüz için dokulu GLB, OBJ/MTL/PNG ve değişiklik JSON'u
- [ ] Saat görünen üretim ekran kaydı
- [ ] 2–3 dakikalık demo videosu (takım yüzleriyle, onaylı)
- [ ] 5–7 slayt (PDF)
- [ ] Proje raporu (PDF)

### Slayt akışı

1. Problem ve sonuç tek cümlede: "3 fotoğraf + video → 20 saniyenin altında dokulu, kişiye özgü 3D kafa; 12 burun aracı mm hassasiyetinde."
2. Mimari ve aşama süreleri: hangi model hangi adımda.
3. Kişiye özgü burun: 3 katman, profil örtüşme görseli, sapma (mm).
4. Araçlar ve doğruluk: doğrulama tablosu, ölçüm çizgileri, fark haritası.
5. Gizli test sonuçları: slayt önceden ve sonuçsuz yüklenir, çünkü panel sunumdan önce kapanır; 3 yüzün modeli ve süreleri canlı demoda uygulamadan gösterilir.
6. Lisanslar, gizlilik, donanım, sınırlar ve gelecek.

### Demo akışı (2 dk)

Yüz-1 modelini döndür → "Kemer" aracını seç, kamera profile döner → −2 mm → perdeyle karşılaştır → ölçüm çizgisinde açı değişimi → fark haritası → pafta PDF.

### Jüri sorularına hazır cevaplar

| Soru | Cevabın özü |
| --- | --- |
| 1. Hangi modeli hangi adımda kullandınız? | MediaPipe Face Landmarker: noktalar, iris, ifade, kalite kontrol. MediaPipe segmentasyon: siluet ve saç maskesi. FLAME 2023 Open: şablon ve şekil uzayı. Oturtma, burun düzeltme ve doku kaynaştırma bizim kodumuz. |
| 2. Neden bu model, başka ne denediniz? | Sabit topoloji sayesinde araçlar bir kez tanımlanır; CPU'da bile 1 dk altı; ticari kullanıma uygun lisanslar. Tek görüntülü tahminciler burnu ortalamaya çeker, genel 3D üreticiler ayrıntı uydurur; VGGT ve Skullptor'u gürültü, lisans ve yayın durumu yüzünden eledik. |
| 3. Hazır modelin üstüne ne eklediniz? | Perspektif çok açılı oturtma, iris ile gerçek ölçek, burna özel FLAME modları ve siluetle şablon dışı burun düzeltmesi, görünürlük ve maske ağırlıklı çok bantlı doku, 12 doğrulanmış araç, ölçümler, fark haritası, pafta, kalite kontrol. |
| 4. Burun nasıl kişinin kendi burnu? | 3. bölümdeki 3 katman; örtüşme görünümünde profil sapması mm olarak görünür. |
| 5. mm değerini nasıl doğruladınız? | Ölçek iris çapından gelir ve çekimde cetvelle ölçülen göz bebeği mesafeleriyle karşılaştırılır. Otomatik testler her aracın kontrol noktasının tam değer kadar hareket ettiğini ölçer; ölçüm çizgileri ve fark haritası bunu canlı gösterir. |
| 6. Nerede yetersiz kaldınız? | Saç gerçek geometri değil, boyalı yüzey; fotoğraf ışığı dokuda gömülü; burun deliği içi modellenmiyor; ölçekte yaklaşık ±%4 belirsizlik; yumuşak doku tepkisi simüle edilmiyor. Daha fazla sürede: normal tahminiyle ince ayrıntı, ışık arındırma, saç modeli. |
| 7. En çok süre nerede, hangi donanım? | Ekrandaki aşama süreleri (muhtemelen doku en uzun); GPU'lu ana makine ve yedek makine. |
| 8. Lisanslar ve gizlilik? | 13. bölümdeki tablo; tamamen yerel işlem, bulut yok, fotoğraflar repoya girmez, "Verileri sil" düğmesi, etkinlik sonunda silme. |

## 13. Gizlilik ve lisans kuralları

Yüz fotoğrafları kişisel veridir: hiçbir buluta, hiçbir AI asistanına ve repoya girmez; tüm işlem kendi makinelerimizde yapılır.

- Test seti ve gönüllü fotoğraflarını ChatGPT, Claude, Copilot gibi asistanlara yüklemeyin, ekran görüntüsü yapıştırmayın. Hata ayıklarken sayısal çıktı ve log paylaşın.
- data/ ve outputs/ ilk commit'ten itibaren .gitignore'da. GLB'ler yalnız yarışma paneline yüklenir.
- Etkinlik sonunda tüm yüz verilerini ve modelleri silin; arayüzde "Verileri sil" düğmesi olsun.
- Takım yüzleriyle demo videosu yalnız o kişilerin onayıyla çekilir.
- Sunucu test günü yalnız 127.0.0.1'e bağlanır; geliştirmede başka makineden erişim yalnız takımın telefon hotspot'unda, yerel IP ile. ngrok gibi internet tünelleri kullanılmaz: yüz verisi üçüncü taraf sunuculardan geçer ve adres internete açılır. Gönüllü görselleri slayta ancak onayla girer.

### Lisans tablosu (README ve son slayt)

| Bileşen | Kullanım | Lisans | Not |
| --- | --- | --- | --- |
| FLAME 2023 Open | Kafa şablonu, şekil uzayı | CC-BY-4.0 | Atıf zorunlu; paketteki diğer dosyaların lisansını ayrıca kontrol edin |
| MediaPipe Face Landmarker | Yüz noktaları, iris, ifade | Apache-2.0 |  |
| MediaPipe Image Segmenter (selfie multiclass) | Siluet, saç maskesi | Apache-2.0 | Model kartından doğrulayın |
| Three.js, Vite | Ön yüz | MIT |  |
| FastAPI, PyTorch, NumPy, SciPy, OpenCV | Arka uç | MIT, BSD, Apache-2.0 |  |
| Open3D, trimesh, xatlas | Görünürlük, dışa aktarma, UV | MIT |  |
| ffmpeg (imageio-ffmpeg ile) | Video kareleri | LGPL/GPL | README'de belirtin |
| pillow-heif | HEIC okuma | BSD-3 (libheif LGPL) |  |
| jsPDF | Pafta PDF | MIT |  |

Tablo hafızadan derlendi; D her satırı resmi LICENSE dosyasından doğrulasın. Ticari kullanıma izin vermeyen bir bileşen eklenirse README'de ayrıca işaretlenir (raporun 10.3 kuralı).

## 14. Riskler ve B planları

En büyük risk FLAME erişimidir; ayrı bir emniyet kemeri kurulmadığı için kayıt sorunu ilk saatte çözülmelidir.

| Risk | Belirti | B planı | Sahibi |
| --- | --- | --- | --- |
| FLAME erişimi gecikir | 16:00'ya kadar dosya yok | İkinci bir üye de kayıt olsun, FLAME desteğine yazın; bu arada FLAME'e bağlı olmayan işler ilerler (girdi, kalite kontrol, arayüz, araç motoru). Son çare: lisansı doğrulanırsa ICT-FaceKit şablonu | A |
| chumpy / pkl hatası | .pkl açılmıyor | numpy<1.24'lü ayrı ortamda açıp .npz'ye çevir | A |
| MediaPipe profilde çalışmaz | ±90°'de nokta yok | Siluet hizalamasıyla profil kamerası; videonun 60–75° kareleri | A, D |
| Siluet düzeltmesi bozulma yapar (A5) | Sivri uç, basamak | Sınır + Laplace + otomatik kapatma eşiği; güvenli mod | A |
| Doku dikişi ve hayalet (A2) | Çift kenar, renk sıçraması | Ön görünüm önceliği, pozlama eşitleme, çok bantlı harmanlama; yüksek hatalı görünümü çıkar | B |
| 1 dakika aşılır | Süre 60 sn üstü | Isınma, görüntü küçültme, ffmpeg ile kare atlama, daha az video karesi | B, D |
| Test verisi formatı sürpriz | HEIC, PNG, dikey video, dev çözünürlük | Hepsini önceden test et; yuvaları elle atama | D |
| Canlı demo çöker | Tarayıcı ya da sunucu hatası | Demo videosu ve ekran görüntüleri; yedek makine | D |
| Wi-Fi yavaş | Yükleme bitmiyor | Küçük kayıt dosyası, 12:50'de başla, telefon hotspot'u | D |
| Yorgunluk | Hatalar artar | Uyku vardiyaları; sunumu yapan en az 2,5 saat uyusun | Herkes |
| Ön yüz tek kişide geride kalır | G1 ya da G2'de ön yüz işleri eksik | Önce F1–F12 (P1), sonra ek araçlar, ölçüm, fark haritası ve pafta; kapı kuralı gereği işi biten kişi tutmayan kapının işine geçer | C |
