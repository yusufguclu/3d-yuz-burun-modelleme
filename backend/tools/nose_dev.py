"""Geliştirme aracı (A): burun modlarını profil siluetı + burun noktalarına oturtur; yalnız SAYISAL özet.

Önce detect_landmarks.py ve profile_dev.py çalışmış olmalı. Görsel (yalnız yerelde):
  nose_fit_<taraf>.jpg : kırmızı = fotoğraf konturu, mavi = önce, yeşil = sonra (model konturu)
  fit_nose.obj         : burnu düzeltilmiş kafa
Kullanım:  python backend/tools/nose_dev.py data/yuz-tuna
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "tools"))
from fit_folder import load_cache, write_obj  # noqa: E402
from pipeline import nose_modes, silhouette  # noqa: E402
from pipeline.fitting import fit_multiview  # noqa: E402
from pipeline.flame import get_flame  # noqa: E402
from profile_cam_dev import bands  # noqa: E402


def nose_rows(cam, verts, nb):
    band = (verts[:, 1] >= nb[0]) & (verts[:, 1] <= nb[1])
    p = cam.project(verts[band])
    return float(p[:, 1].min()), float(p[:, 1].max())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    args = ap.parse_args()
    folder = Path(args.folder)
    out = ROOT / "workspace" / "debug" / folder.name
    flame = get_flame()
    views = load_cache(folder)
    res = fit_multiview(views, flame)
    verts, faces = res.vertices, flame.faces_np
    nb, fb = bands(verts)
    an = {k: int(x["vertex"]) for k, x in json.load(open(ROOT / "assets" / "flame_anchors.json", encoding="utf-8"))["anchors"].items()}
    modes = nose_modes.build(flame)
    L = lambda vv, a, b: np.linalg.norm(vv[an[a]] - vv[an[b]]) * 1000  # noqa: E731
    mag = np.linalg.norm(modes.basis, axis=2).max(1) * 1000
    print(f"burun modları: {len(modes.sigma)}; birim α'da en büyük yer değiştirme (mm), ilk 8: {np.round(mag[:8], 1).tolist()}")

    profiles = []
    for side in ("left", "right"):
        fp = out / f"profile_{side}_frame.jpg"
        if not fp.exists():
            continue
        rgb = cv2.imread(str(fp))[..., ::-1].copy()
        obs = silhouette.observe(side, rgb)
        fr = (obs.contour[:, 1] >= obs.face_rows[0]) & (obs.contour[:, 1] <= obs.face_rows[1])
        if obs.border[fr].mean() > 0.05:
            print(f"  {side}: reddedildi (kadraj dışı)")
            continue
        cam = silhouette.fit_profile_camera(obs, verts, faces, nb, fb, an["pronasale"], an["nasion"],
                                            float(verts[an["glabella"], 1]))
        print(f"  {side}: profil açısı {cam.yaw:.0f}°, eğim {cam.pitch:.0f}°, burun dışı hata {cam.rms_px * cam.mm_per_px:.2f} mm")
        profiles.append((obs, cam, nose_rows(cam, verts, nb), rgb))
    lviews = [(c, v.pts_px) for c, v in zip(res.cameras, views)]
    t0 = time.perf_counter()
    alpha, rep = nose_modes.fit(verts, modes, [p[:3] for p in profiles], lviews, flame)
    el = time.perf_counter() - t0
    for k, r in rep.items():
        print(f"  {k}: profil |fark| ort {r['profile_mm_mean']:.2f} mm (işaretli {r['profile_mm_signed']:+.2f}), "
              f"burun noktası hatası {r['landmark_mm_mean']:.2f} mm, |α| {r['alpha_norm']:.2f}")
    print(f"  α: {np.round(alpha, 2).tolist()}  ({el:.1f} sn)")
    v2 = nose_modes.apply(verts, modes, alpha)
    from pipeline import nose_free
    t1 = time.perf_counter()
    v3, frep = nose_free.fit(v2, flame, [p[:3] for p in profiles], lviews)
    print(f"  serbest düzeltme ({time.perf_counter() - t1:.1f} sn):")
    for k, r in frep.items():
        if k.startswith("iter"):
            print(f"    {k}: profil |fark| {r['profile_mm_mean']:.2f} mm (işaretli {r['profile_mm_signed']:+.2f}), "
                  f"burun noktası {r['landmark_mm_mean']:.2f} mm, en büyük yer değiştirme {r['max_disp_mm']:.2f} mm")
    print(f"    düzgünlük (Laplace) maks {frep['smoothness_mm_max']:.2f} mm")
    dv3 = np.linalg.norm(v3 - v2, axis=1) * 1000
    print(f"    burun dışı maks yer değiştirme {np.delete(dv3, modes.vertices).max():.3f} mm")
    print(f"    ölçüler modlar → serbest: uç çıkıklığı {(v2[an['pronasale'], 2] - v2[an['subnasale'], 2]) * 1000:.1f} → "
          f"{(v3[an['pronasale'], 2] - v3[an['subnasale'], 2]) * 1000:.1f} mm; rhinion Z {v2[an['rhinion'], 2] * 1000:.1f} → "
          f"{v3[an['rhinion'], 2] * 1000:.1f} mm; kanat tabanı {L(v2, 'alar_base_l', 'alar_base_r'):.1f} → {L(v3, 'alar_base_l', 'alar_base_r'):.1f} mm")
    dv = np.linalg.norm(v2 - verts, axis=1) * 1000
    print(f"  burun köşe yer değiştirmesi maks {dv.max():.2f} mm; burun dışı maks {np.delete(dv, modes.vertices).max():.3f} mm")
    print(f"  ölçüler önce → sonra: uç çıkıklığı (pronasale-subnasale Z) {(verts[an['pronasale'], 2] - verts[an['subnasale'], 2]) * 1000:.1f} → "
          f"{(v2[an['pronasale'], 2] - v2[an['subnasale'], 2]) * 1000:.1f} mm; burun uzunluğu {L(verts, 'nasion', 'pronasale'):.1f} → "
          f"{L(v2, 'nasion', 'pronasale'):.1f} mm; kanat tabanı {L(verts, 'alar_base_l', 'alar_base_r'):.1f} → {L(v2, 'alar_base_l', 'alar_base_r'):.1f} mm; "
          f"rhinion Z {verts[an['rhinion'], 2] * 1000:.1f} → {v2[an['rhinion'], 2] * 1000:.1f} mm")
    write_obj(out / "fit_nose.obj", v3, flame)
    for obs, cam, _, rgb in profiles:
        vis = rgb[..., ::-1].copy()
        for x, y in obs.contour.astype(int):
            cv2.circle(vis, (x, y), 1, (0, 0, 255), -1)
        for vv, col in ((verts, (255, 120, 0)), (v2, (0, 200, 0)), (v3, (255, 0, 255))):
            mc, _ = silhouette._model_contour(vv, faces, cam.R, cam.t, cam.f, np.array([cam.cx, cam.cy]), obs.wh, obs.direction)
            s, r2, T = cam.sim
            for x, y in (s * mc @ r2.T + T).astype(int):
                cv2.circle(vis, (x, y), 1, col, -1)
        cv2.imwrite(str(out / f"nose_fit_{obs.view_id}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"görsel kontrol (yalnız yerelde): {out.relative_to(ROOT)}\\nose_fit_*.jpg, fit_nose.obj")


if __name__ == "__main__":
    main()
