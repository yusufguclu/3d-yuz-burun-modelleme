"""BURUN İNCE AYARI — Kişi A'nın giriş noktası (PLAN 6. bölüm Faz 2 madde 2–5).

Akış: oturtmadan (fit.py) sonra, dokudan önce çağrılır; güvenli modda çağrılmaz.
0. ±45° burun konturu (nose_edges.py): zorunlu çapraz fotoğraflarda burnun yanağa karşı dış çizgisi, kenar
   tabanlı (zorunlu üç fotoğrafla da çalışır). Anahtar BURUN_NOSE_EDGES=0.
1. Profil kaynakları: `roles` içinde "silhouette" olan görünümler (±90° fotoğraf, videonun yüzsüz profil
   adayı ya da |yaw| ≥ 60° karesi). Baş maskesi (segmentasyon) → ön kontur. Kontur burun bölgesinde kare
   kenarına değiyorsa (kadraj dışı) görünüm atlanır.
2. Profil kamerası: burun ucu + kökü ile başlangıç, burun dışı konturda (kaş–burun kökü, dudak–çene)
   2B benzerlik ICP'si; yan açı ve eğim taranır. Burun dışı hata > MAX_CAM_MM ise görünüm atlanır.
3. Burun modları (nose_modes.py): α, profil siluetı + oturtma kameralarındaki burun noktalarına oturtulur.
4. Serbest düzeltme (nose_free.py): modlardan sonra burun köşeleri doğrudan; Laplace yumuşaklık, simetri, ≤ 6 mm.
5. Güvenlik: her adım profil farkını azaltmıyorsa uygulanmaz; serbest adım ayrıca burun noktaları
   > FREE_MAX_LMK_WORSE mm kötüleşirse ya da düzgünlük > FREE_MAX_LAP_MM ise uygulanmaz. metrics["nose"].
Anahtarlar: BURUN_NOSE=0 → burun ince ayarı kapalı; BURUN_NOSE_FREE=0 → yalnız serbest adım kapalı.
"""
from __future__ import annotations

import copy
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
FREE_MAX_LMK_WORSE = 0.35 # serbest adım burun noktalarını bundan fazla kötüleştirirse uygulanmaz (mm)
FREE_MAX_LAP_MM = 1.8     # serbest adımın düzgünlük (Laplace) üst sınırı (mm); üstü = sivri/basamak riski
PROFILE_MAX_SIDE = 1200   # profil görüntüsü bu boyuta küçültülür (hassasiyet/hız dengesi, ölçüldü)


@lru_cache(maxsize=1)
def _static():
    m = pickle.load(open(ASSETS / "flame" / "FLAME_masks.pkl", "rb"), encoding="latin1")
    nm = json.loads((ASSETS / "nose_mask.json").read_text(encoding="utf-8"))
    an = json.loads((ASSETS / "flame_anchors.json").read_text(encoding="utf-8"))["anchors"]
    return np.asarray(nm["vertices"], np.int64), np.asarray(m["face"]), {k: int(v["vertex"]) for k, v in an.items() if v.get("vertex") is not None}


def _bands(verts, nose_idx, face_idx):
    ny, fy = verts[nose_idx, 1], verts[face_idx, 1]
    return (float(ny.min()), float(ny.max())), (float(fy.min()), float(fy.max()))


def _fit_camera_as_profile(cam: dict, img: np.ndarray):
    """Oturtma kamerasını (OpenCV, tam çözünürlük) küçültülmüş profil görüntüsüne ProfileCamera olarak taşır."""
    from .nose_edges import _view_angle
    from .silhouette import ProfileCamera

    sx, sy = img.shape[1] / cam["width"], img.shape[0] / cam["height"]
    R, t = np.asarray(cam["R"], np.float64), np.asarray(cam["t"], np.float64)
    return ProfileCamera(
        _view_angle(R)[0], 0.0, R, t, cam["f"] * sx, cam["cx"] * sx, cam["cy"] * sy,
        (1.0, np.eye(2), np.zeros(2)), 0.0, 0.0, np.zeros((0, 2)),
    )


def _mask_non_nose_rows(obs, cam, verts: np.ndarray, faces: np.ndarray, nose_idx: np.ndarray) -> None:
    """Baş siluetinin burun dışı bölgelerden (yarım profilde kaş, göz çukuru, alın) geçtiği satırları
    maskeler ve mm_per_px hesabını doldurur."""
    from . import nose_contour, silhouette

    pall = cam.project(verts)
    zc = (verts @ cam.R.T + cam.t)[:, 2]
    if not cam.mm_per_px:
        s = cam.sim[0]
        cam.mm_per_px = float(np.median(zc[nose_idx])) / cam.f / s * 1000.0
    m = silhouette.render_mask(pall, zc, faces, obs.wh)
    full = silhouette.front_contour(m, obs.direction)
    full_x = {int(y): x for x, y in full}
    edges = nose_contour.local_edges(faces, nose_idx, len(verts))
    ok, nx, *_ = nose_contour.rows(pall[nose_idx], edges, obs.contour[:, 1], obs.direction)
    # Tam profile yakın açılarda (≥ 80°) alın/kaş geçişini koru; yalnız bariz dış kaş/alın taşmasını ele
    tol_px = 4.0 if abs(cam.yaw) >= 80.0 else 2.2
    bad = np.zeros(len(obs.contour), bool)
    for i, (_, y) in enumerate(obs.contour):
        fx = full_x.get(int(y))
        if ok[i] and fx is not None and (fx - nx[i]) * obs.direction > tol_px:
            bad[i] = True
    obs.border = obs.border | bad


def refine_nose(geometry: Geometry, views: list[View], ctx: Context) -> Geometry:
    if os.environ.get("BURUN_NOSE", "1") == "0" or geometry.vertices is None:
        return geometry
    from . import nose_contour, nose_modes, silhouette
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

    new_cam = nose_contour.profile_fit_camera()
    fit_cams = {c.get("view_index"): c for c in geometry.cameras} if new_cam else {}
    profiles = []
    ray_profiles = []
    sil_views_used: set[int] = set()
    n_vid_prof = 0
    from . import nose_edges

    for v in views:
        if "silhouette" not in (v.roles or []) or v.image is None:
            continue
        vid = f"{v.slot or 'view'}#{v.index}"
        try:
            img = v.image
            k = PROFILE_MAX_SIDE / max(img.shape[:2])
            if k < 1:
                import cv2

                img = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
            fc = fit_cams.get(v.index)
            if fc is not None:
                ang_fc, dir_fc = nose_edges._view_angle(np.asarray(fc["R"]))
                if ang_fc < 70.0:
                    # 50-70° arası yarı-profilde burun yanağın üstüne biner: siluet yerine kenar (nose_edges) daha güvenlidir
                    rep["profiles"].append({"view": vid, "skip": f"yarı-profil ({ang_fc:.1f}°); kenar yoluna bırakıldı"})
                    continue
                obs = silhouette.observe(vid, img, direction=dir_fc)
            else:
                obs = silhouette.observe(vid, img)
            fr = (obs.contour[:, 1] >= obs.face_rows[0]) & (obs.contour[:, 1] <= obs.face_rows[1])
            border = float(obs.border[fr].mean()) if fr.any() else 1.0
            if border > MAX_BORDER:
                rep["profiles"].append({"view": vid, "skip": f"kadraj dışı (%{100 * border:.0f} kenarda)"})
                continue
            if fc is not None:
                cam = _fit_camera_as_profile(fc, img)
                cam_mm = 0.0
            else:
                # kullanıcının/otomatiğin 90° yuvasına koyduğu FOTOĞRAF ≈ tam profil; video karesinin açısı bilinmez
                prior = (90.0, 10.0) if v.kind == "image" and str(v.slot or "").endswith("90") else None
                nb_icp = (nb[0], min(nb[1], 0.022))
                cam = silhouette.fit_profile_camera(
                    obs, verts, flame.faces_np, nb_icp, fb, an["pronasale"], an["nasion"],
                    float(verts[an["glabella"], 1]), f35=f35, yaw_prior=prior, wide=(prior is None),
                )
                cam_mm = cam.rms_px * cam.mm_per_px
            _mask_non_nose_rows(obs, cam, verts, flame.faces_np, nose_idx)
            if cam_mm > MAX_CAM_MM:
                rep["profiles"].append({"view": vid, "skip": f"hizalama zayıf ({cam_mm:.1f} mm)", "yaw": cam.yaw})
                continue
            band = (verts[:, 1] >= nb[0]) & (verts[:, 1] <= nb[1])
            pb = cam.project(verts[band])
            near_90 = abs(float(cam.yaw)) >= 82.0
            obs.weight = 1.0 if v.kind == "image" else 0.75
            if not near_90:
                obs.weight *= 0.65
            if v.kind != "image":
                n_vid_prof += 1
            rgb_ref = (
                silhouette.refine_nose_contour_rgb(
                    img, obs, cam, verts, an["nasion"], an["pronasale"], an["subnasale"],
                )
                if nose_contour.v2()
                else None
            )
            rays_added = 0
            if rgb_ref is not None:
                q_clean, q_under, nrm_under, itip_c = rgb_ref
                obs_dors = copy.copy(obs)
                obs_dors.contour = q_clean[:itip_c + 2]
                obs_dors.border = np.zeros(len(obs_dors.contour), dtype=bool)
                y_lo = float(pb[:, 1].min())
                y_hi = float(q_clean[itip_c, 1]) + 1.0
                profiles.append((obs_dors, cam, (y_lo, y_hi)))
                # Yalnız gerçek profile yakın (|yaw| >= 82°) karelerde tam burun altı ışını çalıştır;
                # 70-81° yarı-profil video karelerinde burun altı oblik gölge olabileceğinden hafif ağırlıkla uyar
                if len(q_under):
                    ray_profiles.append([vid, q_under, nrm_under, cam, obs_dors, 1.0 if near_90 else 0.28])
                    rays_added = len(q_under)
            else:
                profiles.append((obs, cam, (float(pb[:, 1].min()), float(pb[:, 1].max()))))
            sil_views_used.add(v.index)
            rep["profiles"].append({
                "view": vid, "kind": v.kind, "yaw": round(cam.yaw, 1), "pitch": round(cam.pitch, 1),
                "cam_mm": round(cam_mm, 2), "camera": "oturtma" if fc is not None else "siluet",
                **({"rays": int(rays_added)} if rays_added else {}),
            })
        except Exception as exc:  # tek görünüm akışı durdurmasın
            rep["profiles"].append({"view": vid, "skip": f"{type(exc).__name__}: {exc}"})

    # Video siluet kareleri çok sayıdaysa ağırlıklarını dengele; gerçek 90° foto varsa ±45° kenarları yardımcı yap
    has_img_prof = any(r.get("kind") == "image" and "skip" not in r for r in rep["profiles"])
    if n_vid_prof > 1:
        vid_scale = (0.75 if has_img_prof else 0.90) / (n_vid_prof ** 0.5)
        for obs, cam_p, _ in profiles:
            if obs.weight < 1.0:
                obs.weight = float(vid_scale * (0.65 if abs(float(cam_p.yaw)) < 82.0 else 1.0))
    for rp in ray_profiles:
        rp[4] = float(rp[4].weight) * float(rp[5])
    ray_profiles = [tuple(rp[:5]) for rp in ray_profiles]
    has_true_profile = len(profiles) > 0

    # ±45° burun konturu: oturtma kamerası olan çapraz görünümler (zorunlu üç fotoğrafla da çalışır)
    by_index = {v.index: v for v in views}
    kenar_profs = []
    n_vid_kenar = 0
    if os.environ.get("BURUN_NOSE_EDGES", "1") != "0":
        for cam in geometry.cameras:
            v = by_index.get(cam.get("view_index"))
            if v is None or v.image is None or v.landmarks is None or v.index in sil_views_used:
                continue
            # Gerçek 90° profil varken video çapraz konturlarını atla; yoksa video karelerini mutlaka koru.
            if has_true_profile and v.kind == "frame":
                continue
            vid = f"{v.slot or 'view'}#{v.index}"
            try:
                lm = np.asarray(v.landmarks)
                face_h = float(np.ptp(lm[:, 1]) * cam["height"])
                res = nose_edges.side_contour(
                    vid, v.image, cam, verts, nose_idx, an["pronasale"], an["nasion"], face_h,
                    landmarks_norm=v.landmarks, subnasale_vid=an.get("subnasale"), faces=flame.faces_np,
                )
                if res is not None:
                    if has_true_profile:
                        res[0].weight *= 0.22
                    elif v.kind == "frame":
                        n_vid_kenar += 1
                    kenar_profs.append((res, v.kind, vid))
            except Exception as exc:
                rep["profiles"].append({"view": vid, "kind": "kenar", "skip": f"{type(exc).__name__}: {exc}"})
    if n_vid_kenar:
        k_scale = min(0.65, 0.85 / (n_vid_kenar ** 0.5))
        for res, vkind, _ in kenar_profs:
            if not has_true_profile and vkind == "frame":
                res[0].weight *= float(k_scale)
    for res, _, vid in kenar_profs:
        profiles.append(res)
        rep["profiles"].append({"view": vid, "kind": "kenar", "angle": round(res[1].yaw, 1), "points": int(len(res[0].contour)), "w": round(res[0].weight, 2)})
    if not profiles:
        rep["reason"] = "kullanılabilir profil ya da çapraz burun konturu yok"
        rep["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return geometry

    lviews = []
    for cam in geometry.cameras:
        v = by_index.get(cam.get("view_index"))
        if v is not None and v.landmarks is not None:
            lviews.append((cam, np.asarray(v.landmarks, np.float64)[:, :2] * np.array([cam["width"], cam["height"]]), v.kind))
    modes = nose_modes.build(flame, v_ref=verts, anchors=an)
    alpha, fit_rep = nose_modes.fit(
        verts, modes, profiles, lviews, flame,
        ray_profiles=ray_profiles, subnasale_vid=an.get("subnasale"),
    )
    first, last = fit_rep["iter0"], fit_rep[max(fit_rep, key=lambda k: int(k[4:]))]
    m0 = first["profile_mm_mean"]
    m1 = last["profile_mm_mean"]
    rep.update({"alpha_norm": round(float(np.linalg.norm(alpha)), 3),
                "profile_mm_before": round(m0, 2) if m0 is not None else None,
                "profile_mm_after": round(m1, 2) if m1 is not None else None,
                "landmark_mm_before": round(first["landmark_mm_mean"] or 0, 2),
                "landmark_mm_after": round(last["landmark_mm_mean"] or 0, 2)})
    v2 = verts
    if m0 is None or m1 is None or m1 >= m0:
        rep["reason"] = "modlar profil farkını azaltmadı; uygulanmadı"
    else:
        v2 = nose_modes.apply(verts, modes, alpha)
        rep["modes_applied"] = True
    if os.environ.get("BURUN_NOSE_FREE", "1") != "0":
        from . import nose_free

        v3, frep = nose_free.fit(
            v2, flame, profiles, lviews,
            ray_profiles=ray_profiles, subnasale_vid=an.get("subnasale"),
        )
        if frep["smoothness_mm_max"] > FREE_MAX_LAP_MM:  # bir kez daha, 3 kat yumuşak
            lam0 = nose_free.LAMBDA_L
            try:
                nose_free.LAMBDA_L = lam0 * 3
                v3, frep = nose_free.fit(
                    v2, flame, profiles, lviews,
                    ray_profiles=ray_profiles, subnasale_vid=an.get("subnasale"),
                )
                frep["lambda_l"] = nose_free.LAMBDA_L
            finally:
                nose_free.LAMBDA_L = lam0
        f0, f1 = frep["iter0"], frep[f"iter{nose_free.ITERS}"]
        fm0, fm1 = f0["profile_mm_mean"], f1["profile_mm_mean"]
        free = {"profile_mm_before": round(fm0, 2) if fm0 is not None else None,
                "profile_mm_after": round(fm1, 2) if fm1 is not None else None,
                "landmark_mm_before": round(f0["landmark_mm_mean"] or 0, 2),
                "landmark_mm_after": round(f1["landmark_mm_mean"] or 0, 2),
                "smoothness_mm_max": round(frep["smoothness_mm_max"], 2), "max_disp_mm": round(f1["max_disp_mm"], 2),
                "lambda_l": frep.get("lambda_l", nose_free.LAMBDA_L)}
        max_lmk_worse = 0.65 if ray_profiles else FREE_MAX_LMK_WORSE
        ok = (fm0 is not None and fm1 is not None and fm1 < fm0
              and (f1["landmark_mm_mean"] or 0) <= (f0["landmark_mm_mean"] or 0) + max_lmk_worse
              and frep["smoothness_mm_max"] <= FREE_MAX_LAP_MM)
        free["applied"] = bool(ok)
        if ok:
            v2 = v3
        else:
            free["reason"] = "güvenlik eşiği: profil iyileşmedi, burun noktaları kötüleşti ya da yüzey düzgün değil"
            log.warning("serbest burun düzeltmesi kapatıldı: %s", free)
        rep["free"] = free
    if v2 is verts:
        rep.setdefault("reason", "hiçbir adım uygulanmadı")
    else:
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
