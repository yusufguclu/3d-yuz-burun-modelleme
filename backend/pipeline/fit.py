"""GEOMETRİ — Kişi A'nın giriş noktası.

D'nin akışı bu fonksiyonu çağırır. Çok açılı FLAME oturtması `fitting.py`'de.

Sözleşme:
- Girdi: `views` (EXIF düzeltilmiş görüntüler, yuvalar, yaw, 478 nokta, dönüşüm matrisleri),
  `ctx.safe_mode` (açıkken siluet ve video kullanılmaz).
- Çıktı: `Geometry` (metre, Y yukarı, +Z ileri). `anchors` model.json'a çapa koordinatları
  olarak yazılır; `cameras` görünüm başına kamera parametreleri (B'nin sözleşmesi: R, t, f, cx, cy,
  width, height, reproj_error_px, view_index).
- Hata fırlatabilir: akış yakalar, uyarı ekler ve şablona düşer.

Isınma: bu modül sunucu açılışında (runner import edilirken) içe aktarılır; FLAME yükleme ve
torch'un ilk çağrı maliyeti (~2–10 sn) arka plan iş parçacığında o an ödenir. İlk istek ısınma
bitmeden gelirse bekler. torch kurulu değilse (requirements-cpu.txt) oturtma atlanır, akış şablona düşer.
"""
from __future__ import annotations

import logging
import threading
import time

from .context import Context, Geometry, View

log = logging.getLogger("burun.fit")

_ready = threading.Event()
_error: str | None = None
FIT_THREADS = 4  # küçük problem: fazla torch iş parçacığı diğer aşamalarla yarışıp yavaşlatıyor (ölçüldü)


def _warmup() -> None:
    global _error
    try:
        import torch

        torch.set_num_threads(FIT_THREADS)
        from . import fitting

        ms = fitting.warmup()
        log.info("FLAME oturtma ısındı (%.0f ms)", ms)
    except Exception as exc:  # torch yok, FLAME dosyası yok vb.
        _error = f"{type(exc).__name__}: {exc}"
        log.warning("FLAME oturtma kullanılamıyor: %s", _error)
    finally:
        _ready.set()


threading.Thread(target=_warmup, name="flame-warmup", daemon=True).start()


def fit_geometry(views: list[View], ctx: Context) -> Geometry | None:
    t0 = time.perf_counter()
    _ready.wait(timeout=60)
    waited = round((time.perf_counter() - t0) * 1000, 1)
    if _error is not None:
        ctx.debug["fit"] = f"oturtma kapalı: {_error}"
        return None
    from .fitting import fit_from_views

    g = Geometry(**fit_from_views(views, safe_mode=ctx.safe_mode and not ctx.allow_frames))
    g.metrics.setdefault("fit", {})["warmup_wait_ms"] = waited
    # Saç hacmi: glb'den önce, böylece geometry.glb ve sonraki burun ince ayarı hacimli kafayla çalışır.
    # İçe aktarma da korumalı: saç yüzünden oturtma asla düşmez.
    try:
        from .hair_volume import refine_hair

        refine_hair(g, views, ctx)
    except Exception as exc:
        g.metrics["hair"] = {"applied": False, "reason": f"{type(exc).__name__}: {exc}"}
        log.warning("saç hacmi atlandı: %s", g.metrics["hair"]["reason"])
    # Dokusuz kişiye özgü kafa: B'nin dokulu dışa aktarması yoksa akış bunu sunar (şablon yerine).
    try:
        from .mesh_glb import write_flame_glb

        g.glb_path = write_flame_glb(ctx.out_dir / "geometry.glb", g.vertices, g.faces)
    except Exception as exc:
        ctx.debug["fit_glb"] = f"{type(exc).__name__}: {exc}"
    skipped = g.metrics["fit"].get("skipped_views") or []
    if skipped:
        ctx.debug["fit_skipped"] = skipped
    return g
