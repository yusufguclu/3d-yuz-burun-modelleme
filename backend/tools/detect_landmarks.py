"""Geliştirme aracı (A): bir klasördeki fotoğraflarda MediaPipe noktalarını bulur, yalnız SAYISAL özet yazar.

Görüntü göstermez, kaydetmez. Noktalar workspace/debug/<klasör adı>/landmarks.npz'ye önbelleklenir
(outputs/ gitignore'da). Yaw kuralı D'nin pipeline/config.py'si ile aynı: ham yaw = atan2(R[0,2], R[2,2]),
YAW_SIGN = -1 ile çarpılır; POZİTİF yaw = kişinin kendi sağına dönmesi (right45/right90).

Kullanım (repo kökünden):
  python backend/tools/detect_landmarks.py data/yuz-tuna            # özet + önbellek
  python backend/tools/detect_landmarks.py data/yuz-tuna --rename   # yuvaya göre front/right45/left45 adlandır
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "assets" / "mediapipe" / "face_landmarker.task"
IMG_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}
VID_EXT = {".mp4", ".mov", ".m4v"}
YAW_SIGN = -1.0  # D: pipeline/config.py
YAW_FRONT_MAX, YAW_DIAG_MIN, YAW_DIAG_MAX = 15.0, 25.0, 60.0


def load_image(path):
    if path.suffix.lower() in {".heic", ".heif"}:
        import pillow_heif
        pillow_heif.register_heif_opener()
    im = Image.open(path)
    exif = im.getexif()
    focal35 = None
    try:
        focal35 = exif.get_ifd(0x8769).get(0xA405)  # FocalLengthIn35mmFilm
    except Exception:
        pass
    im = ImageOps.exif_transpose(im).convert("RGB")
    return np.asarray(im), (float(focal35) if focal35 else None)


def make_landmarker():
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=TASK.read_bytes()),
        running_mode=vision.RunningMode.IMAGE, num_faces=1,
        output_face_blendshapes=False, output_facial_transformation_matrixes=True)
    return vision.FaceLandmarker.create_from_options(opts)


def detect(lm, rgb):
    import mediapipe as mp

    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.face_landmarks:
        return None
    pts = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]], np.float32)
    m = np.asarray(res.facial_transformation_matrixes[0], np.float64)
    r = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)
    yaw = YAW_SIGN * math.degrees(math.atan2(r[0, 2], r[2, 2]))
    pitch = math.degrees(math.atan2(-r[1, 2], math.hypot(r[0, 2], r[2, 2])))
    roll = math.degrees(math.atan2(r[1, 0], r[1, 1]))
    return pts, m, yaw, pitch, roll


def slot_from_yaw(yaw):
    a = abs(yaw)
    side = "right" if yaw > 0 else "left"
    if a < YAW_FRONT_MAX:
        return "front"
    if a <= YAW_DIAG_MAX:
        return f"{side}45"
    return f"{side}90"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--rename", action="store_true", help="fotoğrafları yuva adıyla, videoyu video.<ext> diye adlandır")
    args = ap.parse_args()
    folder = Path(args.folder)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT | VID_EXT)
    lm = make_landmarker()
    out_dir = ROOT / "workspace" / "debug" / folder.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cache, plan = {}, []
    for i, p in enumerate(files):
        tag = f"dosya {i + 1}"
        if p.suffix.lower() in VID_EXT:
            print(f"{tag}: video ({p.stat().st_size / 1e6:.1f} MB)")
            plan.append((p, "video"))
            continue
        rgb, f35 = load_image(p)
        h, w = rgb.shape[:2]
        r = detect(lm, rgb)
        if r is None:
            print(f"{tag}: {w}x{h}, yüz YOK")
            plan.append((p, None))
            continue
        pts, m, yaw, pitch, roll = r
        slot = slot_from_yaw(yaw)
        xs, ys = pts[:, 0] * w, pts[:, 1] * h
        face_h = (ys.max() - ys.min())
        print(f"{tag}: {w}x{h}, odak35={f35 or 'EXIF yok'}, yaw {yaw:+.1f}°, pitch {pitch:+.1f}°, roll {roll:+.1f}°"
              f" -> {slot}; yüz yüksekliği {face_h:.0f} px ({100 * face_h / h:.0f}% kadraj)")
        plan.append((p, slot))
        cache[slot if slot not in cache else f"{slot}_{i}"] = {"pts": pts, "m": m, "wh": (w, h), "f35": f35 or 0.0}
    np.savez(out_dir / "landmarks.npz", **{f"{k}__{f}": np.asarray(v[f]) for k, v in cache.items() for f in v})
    print(f"önbellek -> {(out_dir / 'landmarks.npz').relative_to(ROOT)}")

    if args.rename:
        names = [s for _, s in plan]
        if len(set(n for n in names if n)) != len([n for n in names if n]) or None in names:
            sys.exit("yuvalar tekil değil ya da yüzsüz dosya var; elle adlandırın")
        for p, s in plan:
            target = p.with_name(f"{s}{'.jpg' if p.suffix.lower() == '.jpeg' else p.suffix.lower()}")
            p.rename(target)
            print(f"{p.name[:12]}… -> {target.name}")


if __name__ == "__main__":
    main()
