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


TIP_EXT = 0.25         # V2: kenar satırları uçtan bu kadar (kök–uç boyunun oranı) aşağı uzar
DP_SIGMA_MM = 2.5      # kenarın model konturundan beklenen sapması (öncül)
DP_JUMP = 0.15         # satırdan satıra 1 px yana kaymanın cezası (kenar gücü birimi)
DP_MAX_STEP = 3        # satır başına en çok bu kadar px yana kayabilir
DP_SWITCH = 1.0        # çizgi boyunca kenar yönünün değişme cezası (kenar gücü birimi)


def _tip_ext() -> float:
    from . import nose_contour

    return TIP_EXT if nose_contour.edge_dp() else 0.0


def _dp_chain(gx: np.ndarray, row_x: dict, d: int, half: int, g_ref: float, mmpp: float):
    """Burun dış çizgisini satır satır SÜREKLİ bir eğri olarak seçer (BURUN_NOSE_EDGE_DP=1).

    Eski seçim her satırda pencere içindeki en güçlü kenarı alıyordu: yanaktaki gölge, saç ya da arka plan
    kenarı burun konturundan güçlüyse oraya atlıyor (sentetik ölçüm: ortalama 1,5–3 mm dışarıda). Burada:
    - Kenarın yönü (koyudan açığa ya da tersi) tüm çizgide aynıdır: iki yön ayrı ayrı denenir, iyisi seçilir.
    - Model konturuna yakınlık öncülü (σ = DP_SIGMA_MM) ve satırlar arası süreklilik (dinamik programlama).
    Döner (noktalar, model x'leri); güçsüz satırlar atılır."""
    ys = sorted(row_x)
    if len(ys) < 3 or g_ref <= 0:
        return [], []
    offs = np.arange(-half, half + 1)
    sig_px = max(1.0, DP_SIGMA_MM / max(mmpp, 1e-6))
    prior = 0.5 * (offs / sig_px) ** 2
    G = np.zeros((len(ys), len(offs)))
    for i, y in enumerate(ys):
        xs = np.round(row_x[y] + offs).astype(int)
        okx = (xs >= 0) & (xs < gx.shape[1]) & (0 <= y < gx.shape[0])
        G[i, okx] = gx[y, xs[okx]] * d / g_ref          # dışa doğru işaretli gradyan
    # Durum = (kenar yönü, kayma). Yön çizgi boyunca değişebilir (sırtta yanak karşısında koyu→açık,
    # uç altında burun deliği gölgesi açık→koyu gibi) ama her değişim DP_SWITCH kadar cezalıdır.
    n = len(offs)
    E2 = np.stack([np.maximum(0.0, G), np.maximum(0.0, -G)], 1)       # (rows, 2, n)
    U = E2 - prior[None, None, :]
    acc = U[0].copy()                                                   # (2, n)
    back = np.zeros((len(ys), 2, n, 2), np.int64)                       # önceki (yön, kayma)
    for i in range(1, len(ys)):
        new_acc = np.full((2, n), -np.inf)
        for p_to in range(2):
            for p_from in range(2):
                pen = 0.0 if p_to == p_from else DP_SWITCH
                for st in range(-DP_MAX_STEP, DP_MAX_STEP + 1):
                    src = np.arange(n) - st
                    ok = (src >= 0) & (src < n)
                    val = np.full(n, -np.inf)
                    val[ok] = acc[p_from, src[ok]] - DP_JUMP * abs(st) - pen
                    better = val > new_acc[p_to]
                    new_acc[p_to, better] = val[better]
                    back[i, p_to, better, 0] = p_from
                    back[i, p_to, better, 1] = src[better]
        acc = new_acc + U[i]
    p, j = np.unravel_index(int(np.argmax(acc)), acc.shape)
    path, pols = [int(j)], [int(p)]
    for i in range(len(ys) - 1, 0, -1):
        p, j = back[i, p, j]
        path.append(int(j))
        pols.append(int(p))
    path, pols = path[::-1], pols[::-1]
    E = np.stack([E2[i, pols[i]] for i in range(len(ys))])
    pts, model_x = [], []
    for i, (y, j) in enumerate(zip(ys, path)):
        if E[i, j] < EDGE_REL_THR:
            continue
        # alt piksel: komşu üç değere parabol
        frac = 0.0
        if 0 < j < len(offs) - 1:
            a, b, c = E[i, j - 1], E[i, j], E[i, j + 1]
            den = a - 2 * b + c
            frac = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if abs(den) > 1e-9 else 0.0
        pts.append((row_x[y] + offs[j] + frac + 0.5, y + 0.5))
        model_x.append(row_x[y])
    return pts, model_x


def _view_angle(R: np.ndarray) -> tuple[float, int]:
    """Yüzün kameraya göre dönüklüğü (derece) ve burnun görüntüde baktığı yön (−1 sol, +1 sağ)."""
    n = np.asarray(R) @ np.array([0.0, 0.0, 1.0])
    ang = math.degrees(math.acos(float(np.clip(-n[2], -1.0, 1.0))))
    return ang, (1 if n[0] > 0 else -1)


def side_contour(view_id: str, rgb: np.ndarray, cam: dict, verts: np.ndarray, nose_idx: np.ndarray,
                 tip_vid: int, nasion_vid: int, face_h_px: float,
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
    gray = cv2.bilateralFilter(gray, 7, 30, 7)
    gx = np.abs(cv2.Scharr(gray.astype(np.float32), cv2.CV_32F, 1, 0))
    half = max(4, int(round(SEARCH_FRAC * fh)))
    y0, y1 = int(math.ceil(min(p_nas[1], p_tip[1]))), int(math.floor(max(p_nas[1], p_tip[1])))
    # uç löbülü uç noktasının ALTINA da uzanır (uç → kolumella). Satırlar uçta kesilirse löbülün alt yarısı
    # veri almaz ve uç yalnız üstten itilir: basık/küt uç. TIP_EXT × (kök–uç boyu) kadar aşağı uzatılır.
    ext = _tip_ext()
    if ext > 0:
        y1 = int(math.floor(max(p_nas[1], p_tip[1]) + ext * abs(p_tip[1] - p_nas[1])))
    roi = gx[max(0, y0):min(gx.shape[0], y1 + 1)]
    if roi.size == 0:
        return None
    thr = EDGE_REL_THR * float(np.percentile(roi, 95))
    from . import nose_contour

    row_x = None
    if nose_contour.enabled():   # siluetin satırdaki gerçek yeri (köşe değil, üçgen kenarı)
        edges = nose_contour.local_edges(faces, nose_idx, len(verts)) if faces is not None else None
        if edges is not None and len(edges):
            ys = np.arange(y0, y1 + 1, dtype=np.float64)
            ok, xs, *_ = nose_contour.rows(pv, edges, ys, d)
            row_x = {int(y): float(x) for y, x, o in zip(ys, xs, ok) if o}
    pts, model_x = [], []
    if row_x is not None and nose_contour.edge_dp():
        # Konum için yalnız YATAY süzgeç + [-1, 0, 1] türev: 2B bulanıklık (ikili süzgeç, Scharr'ın 3 satırı)
        # dışbükey uçta komşu satırları karıştırıp kenarı içeri kaydırıyordu (sentetik: uçta −0,7…−0,9 mm).
        raw = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        raw = cv2.GaussianBlur(raw, (7, 1), 1.2)
        gxs = cv2.Sobel(raw, cv2.CV_32F, 1, 0, ksize=1)
        roi_s = np.abs(gxs[max(0, y0):min(gxs.shape[0], y1 + 1)])
        pts, model_x = _dp_chain(gxs, row_x, d, half, float(np.percentile(roi_s, 95)), pcam.mm_per_px)
    for y in ([] if pts else range(y0, y1 + 1)):
        if row_x is not None:
            if y not in row_x:
                continue
            xm = row_x[y]
        else:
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
