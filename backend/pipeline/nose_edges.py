"""±45° BURUN KONTURU (Kişi A, PLAN 6. bölüm Faz 2 madde 4) — zorunlu çapraz fotoğraflardan.

Rapor yalnız üç fotoğrafı (ön, sağ çapraz, sol çapraz) zorunlu tutuyor; profil fotoğrafı ve video
olmayabilir. Çapraz fotoğrafta burnun dış çizgisi (kemer, uç) yanağın önünde görünür; ten tene olduğu
için segmentasyon ayıramaz → kenar tabanlı:
1. Kamera oturtmadan gelir (burun noktalarıyla oturmuş). Modelin burun köşeleri izdüşürülür; her satırda
   burnun görüntüde baktığı taraftaki en dış nokta = model burun siluetı (yalnız burun kökü ile uç arası).
2. Fotoğrafta bu noktanın çevresinde (± SEARCH_FRAC × yüz yüksekliği) yatay kenar aranır: gri ton,
   ikili süzgeç (bilateral) + Scharr |gx|; en güçlü kenar, ROI'nin 95. yüzdelik gradyanının EDGE_REL_THR
   oranından güçlüyse kabul. Komşularından sıçrayan eşleşmeler atılır.
3. Bulunan noktalar profil siluetı ile aynı biçimde (ProfileObs + ProfileCamera) burun modlarına ve
   serbest düzeltmeye veri olarak verilir.
Fikir ve başlangıç parametreleri Ayberk'in feat/nose-refine dalındaki kenar aramasından alındı.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .silhouette import ProfileCamera, ProfileObs

SIDE_MIN_DEG = 32.0      # bundan az dönük görünümde burun yanağın önünde ayrışmaz, iç kenar yakalanır
SIDE_MAX_DEG = 72.0      # bundan çok dönükse profil siluetı yolu (silhouette.py) daha iyi
SEARCH_FRAC = 0.042      # kenar arama yarı genişliği (yüz yüksekliği oranı)
EDGE_REL_THR = 0.22
OUTLIER_FRAC = 0.0055    # komşu medyanından sapma eşiği (yüz yüksekliği oranı)
MIN_MATCHES = 12
MAX_SIDE = 1600          # kenar arama bu çözünürlükte (uzun kenar)

# MediaPipe yalnız göz açıklığı poligonları (kaşları silmeden karşı kirpik/irise sıçramayı engeller)
_EYE_POLYS = (
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382],
)


def _eye_forbid_mask(shape_hw: tuple[int, int], landmarks_norm: np.ndarray | None, face_h: float) -> np.ndarray | None:
    if landmarks_norm is None or len(landmarks_norm) < 400:
        return None
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    pts_all = np.asarray(landmarks_norm, dtype=np.float64)[:, :2] * np.array([w, h], dtype=np.float64)
    for idxs in _EYE_POLYS:
        poly = np.round(pts_all[idxs]).astype(np.int32)
        cv2.fillPoly(mask, [poly], 1)
    pad = max(3, int(round(0.011 * face_h)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    return cv2.dilate(mask, k, iterations=1) > 0


def _dp_track_contour(
    gx: np.ndarray,
    eye_forbid: np.ndarray | None,
    row_specs: list[tuple[int, int, int, float]],
    thr: float,
) -> tuple[list[tuple[float, float]], list[float], float]:
    """Viterbi / dinamik programlama ile satırlar boyunca pürüzsüz burun konturu takip eder (gürültü/kirpik sıçramaz)."""
    n_rows = len(row_specs)
    if n_rows < MIN_MATCHES:
        return [], [], 0.0
    # Her satır için olası x aralığı genişliği maks ~2*half+1 (~60 px)
    dp_scores: list[np.ndarray] = []
    dp_prev: list[np.ndarray] = []
    xs_list: list[np.ndarray] = []
    scale = max(thr, 1e-3)

    for i, (y, a, b, xm) in enumerate(row_specs):
        xs = np.arange(a, b + 1, dtype=np.float64)
        xs_list.append(xs)
        seg = gx[y, a:b + 1].astype(np.float64) / scale
        if eye_forbid is not None:
            forb = eye_forbid[y, a:b + 1]
            seg = np.where(forb, -5.0, seg)
        # İlk konum öncülünden aşırı uzağa sıçramayı hafifçe cezalandır
        prior_pen = 0.012 * ((xs - xm) ** 2) / max(len(xs) * 0.25, 4.0)
        node = seg - prior_pen
        if i == 0:
            dp_scores.append(node)
            dp_prev.append(np.full(len(xs), -1, dtype=np.int32))
            continue

        prev_s = dp_scores[-1]
        prev_xs = xs_list[-2]
        dy = float(y - row_specs[i - 1][0])
        # İzin verilen yatay sıçrama: dikey boşlukla orantılı, en fazla ±(3*dy+2) px
        step_pen = (0.14 / max(dy, 1.0)) * ((xs[:, None] - prev_xs[None, :]) ** 2)
        cand = prev_s[None, :] - step_pen
        best_j = np.argmax(cand, axis=1)
        dp_scores.append(node + cand[np.arange(len(xs)), best_j])
        dp_prev.append(best_j.astype(np.int32))

    # Geri izleme
    path_idx = [0] * n_rows
    path_idx[-1] = int(np.argmax(dp_scores[-1]))
    for i in range(n_rows - 1, 0, -1):
        path_idx[i - 1] = int(dp_prev[i][path_idx[i]])

    pts: list[tuple[float, float]] = []
    model_x: list[float] = []
    score_sum = 0.0
    for i, (y, a, _, xm) in enumerate(row_specs):
        x_int = a + path_idx[i]
        if eye_forbid is not None and eye_forbid[y, x_int]:
            continue
        gval = float(gx[y, x_int])
        if gval < 0.90 * thr:
            continue
        pts.append((float(x_int) + 0.5, float(y) + 0.5))
        model_x.append(float(xm))
        score_sum += gval / scale
    return pts, model_x, score_sum


def _view_angle(R: np.ndarray) -> tuple[float, int]:
    """Yüzün kameraya göre dönüklüğü (derece) ve burnun görüntüde baktığı yön (−1 sol, +1 sağ)."""
    n = np.asarray(R) @ np.array([0.0, 0.0, 1.0])
    ang = math.degrees(math.acos(float(np.clip(-n[2], -1.0, 1.0))))
    return ang, (1 if n[0] > 0 else -1)


def side_contour(view_id: str, rgb: np.ndarray, cam: dict, verts: np.ndarray, nose_idx: np.ndarray,
                 tip_vid: int, nasion_vid: int, face_h_px: float,
                 landmarks_norm: np.ndarray | None = None,
                 subnasale_vid: int | None = None,
                 faces: np.ndarray | None = None) -> tuple[ProfileObs, ProfileCamera, tuple] | None:
    """Bir çapraz görünümde burun dış çizgisi kenarlarını bulur. Uygun değilse None."""
    R, t = np.asarray(cam["R"]), np.asarray(cam["t"])
    ang, d = _view_angle(R)
    if not (SIDE_MIN_DEG <= ang <= SIDE_MAX_DEG):
        return None
    k = min(1.0, MAX_SIDE / max(rgb.shape[:2]))
    img = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else rgb
    f, cx, cy = cam["f"] * k * rgb.shape[1] / cam["width"], cam["cx"] * k * rgb.shape[1] / cam["width"], cam["cy"] * k * rgb.shape[0] / cam["height"]
    pcam = ProfileCamera(ang, 0.0, R, t, f, cx, cy, (1.0, np.eye(2), np.zeros(2)), 0.0, 0.0, np.zeros((0, 2)))
    pv = pcam.project(verts[nose_idx])
    p_tip, p_nas = pcam.project(verts[[tip_vid, nasion_vid]])
    z = float(np.median((verts[nose_idx] @ R.T + t)[:, 2]))
    pcam.mm_per_px = z / f * 1000.0
    fh = face_h_px * k
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    gray = cv2.addWeighted(gray, 0.55, clahe.apply(gray), 0.45, 0.0)
    d_bilat = max(5, min(9, int(round(fh / 45.0)) | 1))
    gray = cv2.bilateralFilter(gray, d_bilat, 28, d_bilat)
    gx_signed = cv2.Scharr(gray.astype(np.float32), cv2.CV_32F, 1, 0)
    eye_forbid = _eye_forbid_mask(img.shape[:2], landmarks_norm, fh)
    if eye_forbid is not None:
        gx_signed[eye_forbid] = 0.0
    half = max(4, int(round(SEARCH_FRAC * fh)))
    if subnasale_vid is not None:
        p_sub = pcam.project(verts[[subnasale_vid]])[0]
        # Çapraz açıda burun ucu altındaki burun deliği gölgesine dikey sıçramayı önle
        y_tip_ext = float(p_tip[1]) + 0.16 * max(0.0, float(p_sub[1]) - float(p_tip[1]))
    else:
        y_tip_ext = float(p_tip[1]) + 0.015 * fh
    y0, y1 = int(math.ceil(min(p_nas[1], p_tip[1]))), int(math.floor(max(p_nas[1], y_tip_ext)))
    ys_all = np.arange(max(0, y0), min(gx_signed.shape[0], y1 + 1), dtype=np.int32)
    if len(ys_all) < MIN_MATCHES:
        return None

    row_specs: list[tuple[int, int, int, float]] = []
    if faces is not None:
        from . import nose_contour

        edges = nose_contour.local_edges(faces, nose_idx, len(verts))
        ok_r, xm_r, _, _, _, k_r = nose_contour.rows(pv, edges, ys_all.astype(np.float64) + 0.5, d)
        for yi, y in enumerate(ys_all):
            if not ok_r[yi] or abs(float(k_r[yi])) > 2.2:
                continue
            xm = float(xm_r[yi])
            a, b = int(max(0, xm - half)), int(min(gx_signed.shape[1] - 1, xm + half))
            if b <= a or (eye_forbid is not None and eye_forbid[int(y), a:b + 1].all()):
                continue
            row_specs.append((int(y), a, b, xm))
    else:
        for y in ys_all:
            near = np.flatnonzero(np.abs(pv[:, 1] - y) < 1.5)
            if not len(near):
                continue
            xm = float(pv[near, 0][np.argmax(pv[near, 0] * d)])
            a, b = int(max(0, xm - half)), int(min(gx_signed.shape[1] - 1, xm + half))
            if b <= a or (eye_forbid is not None and eye_forbid[int(y), a:b + 1].all()):
                continue
            row_specs.append((int(y), a, b, xm))

    if len(row_specs) < MIN_MATCHES:
        return None
    row_peaks = np.array([float(np.abs(gx_signed[y, a:b + 1]).max()) for y, a, b, _ in row_specs], dtype=np.float64)
    thr = max(12.0, EDGE_REL_THR * float(np.percentile(row_peaks, 90)))

    # Tek işaretli çift polarite DP: aydınlık yanak/koyu burun veya tersi boyunca işaret değiştirmeden iz sürer
    pts_p, mx_p, sc_p = _dp_track_contour(np.maximum(gx_signed, 0.0), eye_forbid, row_specs, thr)
    pts_n, mx_n, sc_n = _dp_track_contour(np.maximum(-gx_signed, 0.0), eye_forbid, row_specs, thr)
    if len(pts_p) >= MIN_MATCHES and (len(pts_n) < MIN_MATCHES or sc_p >= sc_n):
        pts_list, model_x = pts_p, mx_p
    else:
        pts_list, model_x = pts_n, mx_n
    if len(pts_list) < MIN_MATCHES:
        return None
    pts = np.asarray(pts_list)
    off = pts[:, 0] - np.asarray(model_x)
    med = np.array([np.median(off[max(0, i - 4):i + 5]) for i in range(len(off))])
    keep = np.abs(off - med) <= max(1.5, OUTLIER_FRAC * fh)
    pts = pts[keep]
    if len(pts) < MIN_MATCHES:
        return None
    edge_weight = float(np.clip((ang - 24.0) / 22.0, 0.25, 1.0))
    obs = ProfileObs(view_id, (img.shape[1], img.shape[0]), d, pts, (y0, y1), np.zeros(1, bool),
                     np.zeros(len(pts), bool), np.ones(len(pts), bool), weight=edge_weight)
    return obs, pcam, (float(y0), float(y1))
