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

SIDE_MIN_DEG = 25.0      # bundan az dönük görünümde burun dış çizgisi yanağın önünde değil
SIDE_MAX_DEG = 75.0      # bundan çok dönükse profil siluetı yolu (silhouette.py) daha iyi
SEARCH_FRAC = 0.045      # kenar arama yarı genişliği (yüz yüksekliği oranı)
EDGE_REL_THR = 0.25
OUTLIER_FRAC = 0.006     # komşu medyanından sapma eşiği (yüz yüksekliği oranı)
MIN_MATCHES = 12
MAX_SIDE = 1600          # kenar arama bu çözünürlükte (uzun kenar)


def _view_angle(R: np.ndarray) -> tuple[float, int]:
    """Yüzün kameraya göre dönüklüğü (derece) ve burnun görüntüde baktığı yön (−1 sol, +1 sağ)."""
    n = np.asarray(R) @ np.array([0.0, 0.0, 1.0])
    ang = math.degrees(math.acos(float(np.clip(-n[2], -1.0, 1.0))))
    return ang, (1 if n[0] > 0 else -1)


def side_contour(view_id: str, rgb: np.ndarray, cam: dict, verts: np.ndarray, nose_idx: np.ndarray,
                 tip_vid: int, nasion_vid: int, face_h_px: float) -> tuple[ProfileObs, ProfileCamera, tuple] | None:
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
    gray = cv2.bilateralFilter(gray, 7, 30, 7)
    gx = np.abs(cv2.Scharr(gray.astype(np.float32), cv2.CV_32F, 1, 0))
    half = max(4, int(round(SEARCH_FRAC * fh)))
    y0, y1 = int(math.ceil(min(p_nas[1], p_tip[1]))), int(math.floor(max(p_nas[1], p_tip[1])))
    roi = gx[max(0, y0):min(gx.shape[0], y1 + 1)]
    if roi.size == 0:
        return None
    thr = EDGE_REL_THR * float(np.percentile(roi, 95))
    pts, model_x = [], []
    for y in range(y0, y1 + 1):
        near = np.flatnonzero(np.abs(pv[:, 1] - y) < 1.5)
        if not len(near):
            continue
        xm = float(pv[near, 0][np.argmax(pv[near, 0] * d)])
        a, b = int(max(0, xm - half)), int(min(gx.shape[1] - 1, xm + half))
        if b <= a or not (0 <= y < gx.shape[0]):
            continue
        seg = gx[y, a:b + 1]
        j = int(np.argmax(seg))
        if seg[j] < thr:
            continue
        pts.append((a + j + 0.5, y + 0.5))
        model_x.append(xm)
    if len(pts) < MIN_MATCHES:
        return None
    pts = np.asarray(pts)
    off = pts[:, 0] - np.asarray(model_x)
    med = np.array([np.median(off[max(0, i - 4):i + 5]) for i in range(len(off))])
    keep = np.abs(off - med) <= max(1.5, OUTLIER_FRAC * fh)
    pts = pts[keep]
    if len(pts) < MIN_MATCHES:
        return None
    obs = ProfileObs(view_id, (img.shape[1], img.shape[0]), d, pts, (y0, y1), np.zeros(1, bool),
                     np.zeros(len(pts), bool), np.ones(len(pts), bool))
    return obs, pcam, (float(y0), float(y1))
