# assets

## flame_base.obj / flame_base.glb

Arayüz testi için FLAME ortalama kafası: şekil (β), ifade ve poz sıfır. 5023 köşe, 9976 üçgen; birim metre; Y yukarı, Z ileri (yüzün baktığı yön), +X kişinin solu. Yalnız geometri ve köşe normalleri var, UV ve doku yok. GLB'de düz bir ten rengi malzeme var.

Yeniden üretmek için (FLAME dosyaları `assets/flame/` altında olmalı; bu dosyalar repoya girmez):

```
python backend/tools/export_flame_base.py
```

### Lisans ve atıf

Model, [FLAME 2023 Open](https://flame.is.tue.mpg.de/) (Max Planck Institute for Intelligent Systems) şablonundan türetildi; lisansı [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Değişiklik: `v_template` ortalama şablonu, geometrisine dokunulmadan OBJ ve GLB biçimine çevrildi ve köşe normalleri hesaplandı.

T. Li, T. Bolkart, M. J. Black, H. Li, J. Romero. *Learning a model of facial shape and expression from 4D scans.* ACM Transactions on Graphics (SIGGRAPH Asia), 2017.
