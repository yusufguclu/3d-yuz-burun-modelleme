"""Girdi: telefon fotoğrafları (HEIC/JPG/PNG/WEBP) ve videolar (MOV/MP4).

Not: bu modül paket içinden içe aktarılır (`from pipeline import io`); doğrudan
betik olarak çalıştırmayın, standart `io` modülünü gölgeler. CLI'lar scripts/ altında.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageOps

from . import config

try:  # HEIC/HEIF desteği
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_OK = True
except Exception:  # pragma: no cover - kurulum sorunu
    HEIF_OK = False


def file_kind(name: str) -> str | None:
    """Uzantıdan tür: 'image', 'video' ya da None (büyük-küçük harf duyarsız)."""
    ext = Path(name).suffix.lower()
    if ext in config.IMAGE_EXTS:
        return "image"
    if ext in config.VIDEO_EXTS:
        return "video"
    return None


def load_image(path: Path) -> np.ndarray:
    """Görüntüyü EXIF döndürmesi uygulanmış RGB uint8 dizisi (H, W, 3) olarak okur."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        return np.asarray(im).copy()


def resize_max_side(rgb: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Uzun kenarı max_side'ı geçiyorsa küçültür. (görüntü, ölçek) döner."""
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    if scale >= 1.0:
        return rgb, 1.0
    import cv2

    out = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return out, scale


# --- Video -----------------------------------------------------------------

def video_info(path: Path) -> dict:
    """Kare sayısı ve süre (sn). ffmpeg dosyayı baştan sona tarar; uzun videoda yavaş olabilir."""
    import imageio_ffmpeg

    nframes, secs = imageio_ffmpeg.count_frames_and_secs(str(path))
    return {"frames": int(nframes), "seconds": float(secs)}


def iter_video_frames(
    path: Path,
    fps: float = 5.0,
    max_side: int = config.LANDMARK_MAX_SIDE,
    max_frames: int = 300,
) -> Iterator[tuple[float, np.ndarray]]:
    """Videodan (zaman_sn, RGB kare) üretir.

    - ffmpeg döndürme bilgisini (dikey iPhone videosu) kendisi uygular; boyutu
      başlıktan değil ffmpeg'in verdiği çıkış akışından alırız.
    - `fps` ile kare atlanır (hız), `max_side` ile küçültülür.
    - HEVC .MOV için OpenCV değil ffmpeg kullanılır (PLAN 9. bölüm tuzakları).
    """
    import logging

    import imageio_ffmpeg

    # Dikey/küçültülmüş videoda imageio-ffmpeg "frame size ... different" logu basar; beklenen durum.
    logging.getLogger("imageio_ffmpeg").setLevel(logging.ERROR)
    vf = (
        f"fps={fps},"
        f"scale='if(gt(iw,ih),min({max_side},iw),-2)':'if(gt(iw,ih),-2,min({max_side},ih))'"
    )
    gen = imageio_ffmpeg.read_frames(str(path), output_params=["-vf", vf])
    try:
        meta = next(gen)
        w, h = meta["size"]
        for i, raw in enumerate(gen):
            if i >= max_frames:
                break
            frame = np.frombuffer(raw, dtype=np.uint8)
            if frame.size != w * h * 3:  # başlık ile gelen veri uyuşmazsa güvenli dur
                raise ValueError(f"kare boyutu uyuşmuyor: {frame.size} != {w}x{h}x3")
            yield i / fps, frame.reshape(h, w, 3)
    finally:
        gen.close()  # ffmpeg sürecini kapat (Windows'ta dosya kilidi kalmasın)


def extract_video_frames_by_index(
    path: Path,
    indices: set[int],
    fps: float = 3.0,
    max_side: int = 2160,
) -> dict[int, np.ndarray]:
    """Seçilen kare indekslerini yüksek çözünürlükle (<= max_side) çıkarır; küçük akışta ek geçiş yapmaz."""
    out: dict[int, np.ndarray] = {}
    if not indices:
        return out
    import logging

    import imageio_ffmpeg

    logging.getLogger("imageio_ffmpeg").setLevel(logging.ERROR)
    probe = imageio_ffmpeg.read_frames(str(path))
    try:
        meta0 = next(probe)
        src_w, src_h = meta0.get("size") or (0, 0)
    finally:
        probe.close()
    if max(int(src_w), int(src_h)) <= config.LANDMARK_MAX_SIDE:
        return out

    vf = (
        f"fps={fps},"
        f"scale='if(gt(iw,ih),min({max_side},iw),-2)':'if(gt(iw,ih),-2,min({max_side},ih))'"
    )
    gen = imageio_ffmpeg.read_frames(str(path), output_params=["-vf", vf])
    stop_after = max(indices)
    try:
        meta = next(gen)
        w, h = meta["size"]
        for i, raw in enumerate(gen):
            if i > stop_after:
                break
            if i not in indices:
                continue
            frame = np.frombuffer(raw, dtype=np.uint8)
            if frame.size == w * h * 3:
                out[i] = frame.reshape(h, w, 3).copy()
    finally:
        gen.close()
    return out


def read_f35(path: Path) -> float | None:
    """EXIF'ten 35 mm eşdeğer odak uzunluğu (mm). Yoksa None.

    B'nin kamera tahmini (texture.estimate_focal_px) ve A'nın oturtması bunu kullanır:
    f_px = f35 / 36 * uzun_kenar_px. Telefon ana kamerası tipik olarak 24–28 mm.
    Önce FocalLengthIn35mmFilm (0xA405); yoksa FocalLength (0x920A) × ölçek bilinmediği
    için kullanılmaz. Değer 10–200 mm dışında ise güvenilmez sayılır.
    """
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if not exif:
                return None
            val = None
            try:
                val = exif.get_ifd(0x8769).get(0xA405)  # Exif alt-IFD
            except Exception:
                val = None
            if val is None:
                val = exif.get(0xA405)
            if val is None:
                return None
            f = float(val)
            return f if 10.0 <= f <= 200.0 else None
    except Exception:
        return None
