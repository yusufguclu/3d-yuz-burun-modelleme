"""Geliştirme aracı (A): profil kamerası + burun bandında fotoğraf/model kontur farkı; yalnız SAYISAL özet.

Önce detect_landmarks.py ve profile_dev.py çalışmış olmalı. Görsel (yalnız yerelde):
  profile_cam_<taraf>.jpg : kırmızı = fotoğraf konturu, mavi = hizalanmış model konturu
Kullanım:  python backend/tools/profile_cam_dev.py data/yuz-tuna
"""
import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "tools"))
from fit_folder import load_cache  # noqa: E402
from pipeline import silhouette  # noqa: E402
from pipeline.fitting import fit_multiview  # noqa: E402
from pipeline.flame import get_flame  # noqa: E402


def bands(verts):
    m = pickle.load(open(ROOT / "assets" / "flame" / "FLAME_masks.pkl", "rb"), encoding="latin1")
    ny = verts[np.asarray(m["nose"]), 1]
    fy = verts[np.asarray(m["face"]), 1]
    return (float(ny.min()), float(ny.max())), (float(fy.min()), float(fy.max()))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    args = ap.parse_args()
    folder = Path(args.folder)
    out = ROOT / "workspace" / "debug" / folder.name
    flame = get_flame()
    res = fit_multiview(load_cache(folder), flame)
    verts, faces = res.vertices, flame.faces_np
    nb, fb = bands(verts)
    print(f"model: burun Y bandı {np.round(np.array(nb) * 1000, 1).tolist()} mm, yüz Y bandı {np.round(np.array(fb) * 1000, 1).tolist()} mm")
    for side in ("left", "right"):
        fp = out / f"profile_{side}_frame.jpg"
        if not fp.exists():
            continue
        rgb = cv2.imread(str(fp))[..., ::-1].copy()
        obs = silhouette.observe(side, rgb)
        fr = (obs.contour[:, 1] >= obs.face_rows[0]) & (obs.contour[:, 1] <= obs.face_rows[1])
        if obs.border[fr].mean() > 0.05:
            print(f"  {side}: REDDEDİLDİ, yüz konturunun %{100 * obs.border[fr].mean():.0f}'i kare kenarında (kadraj dışı)")
            continue
        import json
        an = {k: int(x["vertex"]) for k, x in json.load(open(ROOT / "assets" / "flame_anchors.json", encoding="utf-8"))["anchors"].items()}
        cam = silhouette.fit_profile_camera(obs, verts, faces, nb, fb, an["pronasale"], an["nasion"], float(verts[an["glabella"], 1]))
        tip_i, nas_i = silhouette.image_nose_points(obs)
        print(f"  {side}: fotoğrafta burun ucu {tip_i.round(0).tolist()}, burun kökü {nas_i.round(0).tolist()}")
        # burun bandı: fotoğraf ve model konturunu aynı satırda karşılaştır
        band = (verts[:, 1] >= nb[0]) & (verts[:, 1] <= nb[1])
        pb = cam.project(verts[band])
        y0, y1 = pb[:, 1].min(), pb[:, 1].max()
        img = obs.contour[(obs.contour[:, 1] >= y0) & (obs.contour[:, 1] <= y1) & ~obs.border]
        mc = cam.model_contour
        diffs = []
        for x, y in img:
            k = np.abs(mc[:, 1] - y).argmin()
            if abs(mc[k, 1] - y) < 2:
                diffs.append((y, (x - mc[k, 0]) * obs.direction * cam.mm_per_px))
        diffs = np.array(diffs)
        print(f"  {side}: profil açısı {cam.yaw:.0f}°, eğim {cam.pitch:.0f}°, burun dışı kontur hatası {cam.rms_px:.1f} px "
              f"(≈{cam.rms_px * cam.mm_per_px:.2f} mm), 1 px ≈ {cam.mm_per_px:.2f} mm")
        if len(diffs):
            print(f"     burun bandı fark (fotoğraf − model, + = fotoğraf daha önde): ort {diffs[:, 1].mean():+.2f} mm, "
                  f"min {diffs[:, 1].min():+.2f}, maks {diffs[:, 1].max():+.2f} mm")
            step = max(1, len(diffs) // 12)
            print("     yukarıdan aşağı (kök → uç → burun altı):", " ".join(f"{d:+.1f}" for d in diffs[::step, 1]))
        vis = rgb[..., ::-1].copy()
        for x, y in obs.contour[fr].astype(int):
            cv2.circle(vis, (x, y), 1, (0, 0, 255), -1)
        for x, y in mc.astype(int):
            cv2.circle(vis, (x, y), 1, (255, 120, 0), -1)
        cv2.imwrite(str(out / f"profile_cam_{side}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"görsel kontrol (yalnız yerelde): {out.relative_to(ROOT)}\profile_cam_*.jpg")


if __name__ == "__main__":
    main()
