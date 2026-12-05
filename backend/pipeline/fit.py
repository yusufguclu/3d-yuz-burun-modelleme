"""GEOMETRİ — Kişi A'nın giriş noktası.

D'nin akışı bu fonksiyonu çağırır. Şimdilik None döner: akış A'nın şablonuna
(assets/flame_base.glb) ya da yer tutucu kafaya düşer.

Sözleşme:
- Girdi: `views` (EXIF düzeltilmiş görüntüler, yuvalar, yaw, 478 nokta, dönüşüm matrisleri),
  `ctx.safe_mode` (açıkken siluet ve video kullanılmaz).
- Çıktı: `Geometry` (metre, Y yukarı, +Z ileri). `anchors` model.json'a çapa koordinatları
  olarak yazılır; `cameras` görünüm başına kamera parametreleri.
- Hata fırlatabilir: akış yakalar, uyarı ekler ve şablona düşer.
"""
from __future__ import annotations

from .context import Context, Geometry, View


def fit_geometry(views: list[View], ctx: Context) -> Geometry | None:
    # TODO(A): FLAME çok açılı oturtma, iris ile ölçek, burun modları, siluet (nose.py).
    return None
