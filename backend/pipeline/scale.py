"""GERÇEK ÖLÇEK (Kişi A, PLAN 6. bölüm Faz 2 madde 1): iris çapından göz bebekleri arası mesafe (IPD).

Yöntem: ön görünümde IPD_mm = 11,7 × IPD_px / iris_çapı_px. İris ve göz bebekleri yaklaşık aynı
derinlikte olduğundan perspektif ve odak uzaklığı sadeleşir (EXIF gerekmez).

Yakınsama düzeltmesi: kişi yakındaki kameraya baktığı için iki göz içe döner ve ölçülen IPD,
uzağa bakış IPD'sinden küçük çıkar. Modelin (FLAME) gözleri paralel bakar → uzak IPD ile
karşılaştırılmalı: IPD_uzak = IPD_yakın + 2 · r · sin θ, θ = atan((IPD/2) / göz uzaklığı),
r ≈ 11 mm (göz dönme merkezi → göz bebeği). θ ölçekten bağımsızdır (oturtulmuş kameradan).

Sonra mesh ve kameralar s = IPD_uzak / IPD_model oranıyla ölçeklenir (X_cam = R(sX) + s·t:
görüntüye izdüşüm değişmez). Sınır: IPD 54–74 mm dışında ölçek uygulanmaz, uyarı yazılır.
Belirsizlik: iris çapı kişiden kişiye ±0,5 mm → ölçekte yaklaşık ±%4.

Anahtar: BURUN_SCALE=iris → ölçek uygulanır. VARSAYILAN flame: ölçek uygulanmaz (FLAME'in oturtulmuş
ölçeği), ölçüm yalnız raporlanır. Neden: yuz-tuna'da cetvel 64–65 mm; FLAME 63,35 mm (−1,2), iris yatay
çapla 60,7 mm (−3,8). Plan kuralı: cetvele yakın olan varsayılan. Dikey çaplı tahmin (~64 mm) de
kaydediliyor; daha fazla cetvel verisiyle yöntem yeniden seçilecek.
"""
from __future__ import annotations

import math
import os

import numpy as np

IRIS_MM = 11.7
EYE_ROT_R_MM = 11.0
IPD_MIN_MM, IPD_MAX_MM = 54.0, 74.0
FRONT_MAX_DEG = 20.0          # baş kameraya bu açıdan fazla dönükse görünüm kullanılmaz
IRIS_MISMATCH = 0.15          # iki irisin çapı bundan fazla farklıysa görünüm kullanılmaz
# FLAME 2023 Open göz bebekleri: FLAME_masks göz küresi köşelerinden öne (+Z) en çok çıkan köşe
PUPIL_L, PUPIL_R = 4051, 4597  # +X kişinin solu, -X kişinin sağı
# MediaPipe iris: 468 merkez + 469..472 (kişinin sağ gözü), 473 merkez + 474..477 (sol göz);
# 469↔471 / 474↔476 yatay çap, 470↔472 / 475↔477 dikey çap
MP_IRIS_R = (468, 469, 471, 470, 472)
MP_IRIS_L = (473, 474, 476, 475, 477)


def mode() -> str:
    return os.environ.get("BURUN_SCALE", "flame").strip().lower()


def _view_angle_deg(R: np.ndarray) -> float:
    """Yüzün baktığı yön (+Z) ile kameraya bakış arasındaki açı (0 = tam karşıdan)."""
    n = np.asarray(R) @ np.array([0.0, 0.0, 1.0])
    return math.degrees(math.acos(float(np.clip(-n[2], -1.0, 1.0))))


def measure(views, cameras: list[dict], vertices: np.ndarray) -> dict:
    """Görünüm başına iris ölçümü ve birleşik IPD. views: FitView listesi (pts_px (478, 2), name, kind)."""
    by_name = {v.name: v for v in views}
    ipd_model_mm = float(np.linalg.norm(vertices[PUPIL_L] - vertices[PUPIL_R]) * 1000.0)
    rows = []
    for cam in cameras:
        v = by_name.get(cam["view_id"])
        if v is None or v.pts_px.shape[0] < 478:
            continue
        R, t = np.asarray(cam["R"]), np.asarray(cam["t"])
        ang = _view_angle_deg(R)
        p = v.pts_px
        d_r = float(np.linalg.norm(p[MP_IRIS_R[1]] - p[MP_IRIS_R[2]]))
        d_l = float(np.linalg.norm(p[MP_IRIS_L[1]] - p[MP_IRIS_L[2]]))
        ipd_px = float(np.linalg.norm(p[MP_IRIS_R[0]] - p[MP_IRIS_L[0]]))
        row = {"view": v.name, "kind": getattr(v, "kind", "image"), "angle_deg": round(ang, 1),
               "iris_px": round((d_r + d_l) / 2, 1), "ipd_px": round(ipd_px, 1)}
        mism = abs(d_r - d_l) / max(d_r, d_l, 1e-6)
        if ang > FRONT_MAX_DEG:
            row["skip"] = "karşıdan değil"
        elif min(d_r, d_l) < 5 or mism > IRIS_MISMATCH:
            row["skip"] = f"iris tutarsız ({100 * mism:.0f}%)"
        else:
            near = IRIS_MM * ipd_px / ((d_r + d_l) / 2)
            pc = np.stack([R @ vertices[PUPIL_L] + t, R @ vertices[PUPIL_R] + t])
            theta = math.atan((np.linalg.norm(pc[0] - pc[1]) / 2) / float(pc[:, 2].mean()))
            corr = 2 * EYE_ROT_R_MM * math.sin(theta)
            far = near + corr
            # Kayıt için: dikey çapla aynı hesap (göz kapağı kırpabilir; yöntem seçimi için veri)
            v_r = float(np.linalg.norm(p[MP_IRIS_R[3]] - p[MP_IRIS_R[4]]))
            v_l = float(np.linalg.norm(p[MP_IRIS_L[3]] - p[MP_IRIS_L[4]]))
            far_v = IRIS_MM * ipd_px / ((v_r + v_l) / 2) + corr
            row.update({"ipd_near_mm": round(near, 2), "ipd_far_mm": round(far, 2),
                        "iris_v_px": round((v_r + v_l) / 2, 1), "ipd_far_mm_vertical": round(far_v, 2),
                        "eye_dist_m_model": round(float(pc[:, 2].mean()), 3)})
        rows.append(row)
    good = [r for r in rows if "ipd_far_mm" in r]
    photos = [r for r in good if r["kind"] == "image"]
    use = photos or good                                    # fotoğraf varsa yalnız fotoğraflar
    out = {"mode": mode(), "ipd_model_mm": round(ipd_model_mm, 2), "views": rows, "used": [r["view"] for r in use]}
    if use:
        out["ipd_near_mm"] = round(float(np.median([r["ipd_near_mm"] for r in use])), 2)
        out["ipd_far_mm"] = round(float(np.median([r["ipd_far_mm"] for r in use])), 2)
        out["ipd_far_mm_vertical"] = round(float(np.median([r["ipd_far_mm_vertical"] for r in use])), 2)
    return out


def apply(vertices: np.ndarray, cameras: list[dict], info: dict) -> tuple[np.ndarray, list[dict], dict]:
    """Ölçeği uygular (mode == iris ve IPD makulse). Döner: (köşeler, kameralar, info + scale/applied/warning)."""
    ipd = info.get("ipd_far_mm")
    info = dict(info, scale=1.0, applied=False)
    if ipd is None:
        info["warning"] = "karşıdan iris ölçümü yok; FLAME ölçeği kullanıldı"
        return vertices, cameras, info
    if not (IPD_MIN_MM <= ipd <= IPD_MAX_MM):
        info["warning"] = f"IPD {ipd:.1f} mm makul aralık dışında ({IPD_MIN_MM:.0f}–{IPD_MAX_MM:.0f}); FLAME ölçeği kullanıldı"
        return vertices, cameras, info
    s = ipd / info["ipd_model_mm"]
    info["scale"] = round(s, 4)
    if info["mode"] != "iris":
        return vertices, cameras, info
    cams = [dict(c, t=(np.asarray(c["t"]) * s).tolist()) for c in cameras]
    info["applied"] = True
    return vertices * s, cams, info
