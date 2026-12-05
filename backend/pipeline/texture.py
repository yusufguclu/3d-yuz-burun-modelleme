"""DOKU — Kişi B'nin giriş noktası.

Şimdilik None döner (doku yok; GLB şablonun kendi malzemesiyle gelir).

Sözleşme:
- Girdi: `views` (EXIF düzeltilmiş tam çözünürlük görüntüler + yuvalar), A'nın `Geometry`'si.
  Güvenli modda yalnız ön ağırlıklı doku, video kareleri kullanılmaz.
- Çıktı: `Texture` (UV dokusu PNG yolu, ctx.out_dir altında).
- Hata fırlatabilir: akış yakalar, uyarı ekler ve dokusuz devam eder.
"""
from __future__ import annotations

from .context import Context, Geometry, Texture, View


def bake_texture(views: list[View], geometry: Geometry, ctx: Context) -> Texture | None:
    # TODO(B): UV izdüşümü, pozlama eşitleme, çok bantlı harman.
    return None
