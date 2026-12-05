"""BURUN İNCE AYARI — Kişi A'nın giriş noktası (PLAN 6. bölüm Faz 2 madde 2–5).

Akış: oturtmadan (fit.py) sonra, dokudan önce çağrılır; güvenli modda çağrılmaz.
1. Profil kaynakları: `roles` içinde "silhouette" olan görünümler (±90° fotoğraf, videonun yüzsüz profil
   adayı ya da |yaw| ≥ 60° karesi). Baş maskesi (segmentasyon) → ön kontur. Kontur burun bölgesinde kare
   kenarına değiyorsa (kadraj dışı) görünüm atlanır.
2. Profil kamerası: burun ucu + kökü ile başlangıç, burun dışı konturda (kaş–burun kökü, dudak–çene)
   2B benzerlik ICP'si; yan açı ve eğim taranır. Burun dışı hata > MAX_CAM_MM ise görünüm atlanır.
3. Burun modları (nose_modes.py): α, profil siluetı + oturtma kameralarındaki burun noktalarına oturtulur.
4. Güvenlik: düzeltme profil farkını azaltmıyorsa uygulanmaz. Her şey metrics["nose"]'a yazılır.
Anahtar: BURUN_NOSE=0 → burun ince ayarı kapalı.
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from .context import Context, Geometry, View

log = logging.getLogger("burun.nose")

ASSETS = Path(__file__).resolve().parents[2] / "assets"
MAX_CAM_MM = 2.5          # profil kamerasının burun dışı kontur hatası bundan büyükse görünüm atlanır
MAX_BORDER = 0.05         # yüz konturunun bu oranı kare kenarındaysa görünüm atlanır


@lru_cache(maxsize=1)
def _static():
    m = pickle.load(open(ASSETS / "flame" / "FLAME_masks.pkl", "rb"), encoding="latin1")
    an = json.loads((ASSETS / "flame_anchors.json").read_text(encoding="utf-8"))["anchors"]
    return np.asarray(m["nose"]), np.asarray(m["face"]), {k: int(v["vertex"]) for k, v in an.items() if v.get("vertex") is not None}


def _bands(verts, nose_idx, face_idx):
    ny, fy = verts[nose_idx, 1], verts[face_idx, 1]
    return (float(ny.min()), float(ny.max())), (float(fy.min()), float(fy.max()))


def refine_nose(geometry: Geometry, views: list[View], ctx: Context) -> Geometry:
    if os.environ.get("BURUN_NOSE", "1") == "0" or geometry.vertices is None:
        return geometry
    from . import nose_modes, silhouette
    from .flame import get_flame

    t0 = time.perf_counter()
    rep: dict = {"profiles": [], "applied": False}
    geometry.metrics["nose"] = rep
    if not silhouette.available():
        rep["reason"] = "segmentasyon modeli yok (backend/models/selfie_multiclass_256x256.tflite)"
        return geometry
    flame = get_flame()
    verts = np.asarray(geometry.vertices, np.float64)
    nose_idx, face_idx, an = _static()
    nb, fb = _bands(verts, nose_idx, face_idx)
    f35 = float(geometry.metrics.get("fit", {}).get("f35") or 26.0)

    profiles = []
    for v in views:
        if "silhouette" not in (v.roles or []) or v.image is None:
            continue
        vid = f"{v.slot or 'view'}#{v.index}"
        try:
            obs = silhouette.observe(vid, v.image)
            fr = (obs.contour[:, 1] >= obs.face_rows[0]) & (obs.contour[:, 1] <= obs.face_rows[1])
            border = float(obs.border[fr].mean()) if fr.any() else 1.0
            if border > MAX_BORDER:
                rep["profiles"].append({"view": vid, "skip": f"kadraj dışı (%{100 * border:.0f} kenarda)"})
                continue
            cam = silhouette.fit_profile_camera(obs, verts, flame.faces_np, nb, fb, an["pronasale"], an["nasion"],
                                                float(verts[an["glabella"], 1]), f35=f35)
            cam_mm = cam.rms_px * cam.mm_per_px
            if cam_mm > MAX_CAM_MM:
                rep["profiles"].append({"view": vid, "skip": f"hizalama zayıf ({cam_mm:.1f} mm)", "yaw": cam.yaw})
                continue
            band = (verts[:, 1] >= nb[0]) & (verts[:, 1] <= nb[1])
            pb = cam.project(verts[band])
            profiles.append((obs, cam, (float(pb[:, 1].min()), float(pb[:, 1].max()))))
            rep["profiles"].append({"view": vid, "yaw": cam.yaw, "pitch": cam.pitch, "cam_mm": round(cam_mm, 2)})
        except Exception as exc:  # tek görünüm akışı durdurmasın
            rep["profiles"].append({"view": vid, "skip": f"{type(exc).__name__}: {exc}"})
    if not profiles:
        rep["reason"] = "kullanılabilir profil görüntüsü yok"
        rep["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return geometry

    by_index = {v.index: v for v in views}
    lviews = []
    for cam in geometry.cameras:
        v = by_index.get(cam.get("view_index"))
        if v is not None and v.landmarks is not None:
            lviews.append((cam, np.asarray(v.landmarks, np.float64)[:, :2] * np.array([cam["width"], cam["height"]])))
    modes = nose_modes.build(flame)
    alpha, fit_rep = nose_modes.fit(verts, modes, profiles, lviews, flame)
    first, last = fit_rep["iter0"], fit_rep[max(fit_rep)]
    rep.update({"alpha_norm": round(float(np.linalg.norm(alpha)), 3),
                "profile_mm_before": round(first["profile_mm_mean"], 2), "profile_mm_after": round(last["profile_mm_mean"], 2),
                "landmark_mm_before": round(first["landmark_mm_mean"] or 0, 2), "landmark_mm_after": round(last["landmark_mm_mean"] or 0, 2)})
    if last["profile_mm_mean"] >= first["profile_mm_mean"]:
        rep["reason"] = "düzeltme profil farkını azaltmadı; uygulanmadı"
    else:
        v2 = nose_modes.apply(verts, modes, alpha)
        geometry.vertices = v2.astype(np.float32)
        geometry.anchors = {k: v2[i].round(6).tolist() for k, i in an.items()}
        rep["applied"] = True
        rep["max_disp_mm"] = round(float(np.linalg.norm(v2 - verts, axis=1).max() * 1000), 2)
        try:  # dokusuz kişiye özgü kafa (B'nin dokusu yoksa sunulan) güncel burunla yeniden yazılır
            if geometry.glb_path:
                from .mesh_glb import write_flame_glb

                write_flame_glb(geometry.glb_path, geometry.vertices, geometry.faces)
        except Exception as exc:
            ctx.debug["nose_glb"] = f"{type(exc).__name__}: {exc}"
    rep["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    log.info("burun ince ayarı: %s", rep)
    return geometry
