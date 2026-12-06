"""PROFİL SİLUETİ (Kişi A, PLAN 6. bölüm Faz 2 madde 2–3).

MediaPipe profilde (~59° sonrası) yüz noktası bulamıyor; burnun profil eğrisi (kemer, uç çıkıklığı,
burun–dudak açısı) yalnız siluetten gelir. Bu modül:
1. Kişi maskesi: MediaPipe Selfie Multiclass (0 arka plan, 1 saç, 2 vücut teni, 3 yüz teni, 4 giysi, 5 diğer).
2. Yüzün baktığı yön: yüz teni (3) ağırlık merkezi saçınkinin (1) hangi tarafında.
3. Ön kontur: her satırda kişi maskesinin yüz tarafındaki en uç pikseli (alın → burun → dudak → çene).
Model tarafı: mesh'i kameraya izdüşürüp aynı satır-uç konturunu çıkarır; ikisi aynı biçimde karşılaştırılır.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SEGMENTER = Path(__file__).resolve().parents[1] / "models" / "selfie_multiclass_256x256.tflite"
BG, HAIR, BODY_SKIN, FACE_SKIN, CLOTHES, OTHER = range(6)
BORDER_PX = 3  # kontur kenara bu kadar yakınsa kadraj dışına taşmış sayılır

_lock = threading.Lock()
_seg = None


def _segmenter():
    global _seg
    with _lock:
        if _seg is None:
            from mediapipe.tasks.python import BaseOptions, vision

            _seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_buffer=SEGMENTER.read_bytes()), output_category_mask=True))
        return _seg


def available() -> bool:
    return SEGMENTER.exists()


def categories(rgb: np.ndarray) -> np.ndarray:
    """(H, W) uint8 sınıf maskesi, görüntü çözünürlüğünde."""
    import mediapipe as mp

    res = _segmenter().segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    m = res.category_mask.numpy_view()[..., 0] if res.category_mask.numpy_view().ndim == 3 else res.category_mask.numpy_view()
    if m.shape != rgb.shape[:2]:
        m = cv2.resize(m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    return m.astype(np.uint8)


def person_mask(cat: np.ndarray, head_only: bool = True) -> np.ndarray:
    """Baş maskesi (yüz teni + saç; head_only=False: arka plan dışı her şey); en büyük bileşen, delikler kapalı.

    Profilde baş dönükken gövde kameraya dönük kalır: omuz ve giysi çene/ağız hizasında yüzün önüne
    taşar. Bu yüzden ön kontur yalnız baş sınıflarından çıkarılır.
    """
    m = (np.isin(cat, (HAIR, FACE_SKIN)) if head_only else (cat != BG)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        m = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return m.astype(bool)


def facing(cat: np.ndarray, mask: np.ndarray | None = None) -> int:
    """Yüzün görüntüde baktığı yön: -1 sola (küçük x), +1 sağa. Yüz teni merkezi saç merkezinin önündedir."""
    in_head = mask if mask is not None else np.ones(cat.shape[:2], dtype=bool)
    fy, fx = np.nonzero(in_head & (cat == FACE_SKIN))
    if len(fx) < 50:
        fy, fx = np.nonzero(cat == FACE_SKIN)
    if len(fx) < 50:
        raise ValueError("profil karesinde yüz teni bulunamadı")
    hy, hx = np.nonzero(in_head & (cat == HAIR))
    if len(hx) < 50:  # saç yoksa: yüz tenini baş maskesinin merkezine göre
        py, px = np.nonzero(in_head & (cat != BG))
        if len(px) < 50:
            py, px = np.nonzero(cat != BG)
        return int(np.sign(fx.mean() - px.mean()) or 1)
    return int(np.sign(fx.mean() - hx.mean()) or 1)


def front_contour(mask: np.ndarray, direction: int, rows: tuple[int, int] | None = None) -> np.ndarray:
    """Satır başına yüz tarafındaki en uç x. Döner (N, 2) [x, y] float; maskesiz satırlar yok."""
    h = mask.shape[0]
    y0, y1 = rows if rows else (0, h)
    pts = []
    for y in range(max(0, y0), min(h, y1)):
        xs = np.flatnonzero(mask[y])
        if len(xs):
            pts.append((xs.max() + 0.5 if direction > 0 else xs.min() - 0.5, y + 0.5))
    return np.asarray(pts, np.float64)


@dataclass
class ProfileObs:
    """Bir profil görüntüsünün siluet gözlemi."""
    view_id: str
    wh: tuple[int, int]
    direction: int               # -1: yüz görüntüde sola bakıyor, +1: sağa
    contour: np.ndarray          # (N, 2) ön kontur [x, y] px
    face_rows: tuple[int, int]   # yüz teni maskesinin satır aralığı
    mask: np.ndarray             # (H, W) bool baş maskesi
    border: np.ndarray           # (N,) bool: kontur noktası kare kenarına değiyor (kadraj dışı olabilir)
    skin: np.ndarray | None = None  # (N,) bool: kontur noktası yüz teni (saç sınırı değil: perçem, sakal)
    weight: float = 1.0          # bu profil gözleminin göreceli güven ağırlığı


def observe(view_id: str, rgb: np.ndarray, direction: int | None = None) -> ProfileObs:
    cat = categories(rgb)
    mask = person_mask(cat)
    h, w = rgb.shape[:2]
    my, mx = np.nonzero(mask)
    if len(my) < 50:
        raise ValueError("profil karesinde baş maskesi bulunamadı")
    y0b, y1b = int(my.min()), int(my.max()) + 1
    x0b, x1b = int(mx.min()), int(mx.max()) + 1
    if (y1b - y0b) / float(h) < 0.58 and (x1b - x0b) / float(w) < 0.58:
        # Uzak çekim veya kalabalık kadraj: başı kırpıp 256x256 segmenteri ikinci kez çalıştır
        pad = max(32, int(round(0.35 * max(y1b - y0b, x1b - x0b))))
        cy0, cy1 = max(0, y0b - pad), min(h, y1b + pad)
        cx0, cx1 = max(0, x0b - pad), min(w, x1b + pad)
        if (cy1 - cy0) < int(0.88 * h) or (cx1 - cx0) < int(0.88 * w):
            cat_c = categories(rgb[cy0:cy1, cx0:cx1])
            mask_c = person_mask(cat_c)
            orig_area = max(1, int(mask[cy0:cy1, cx0:cx1].sum()))
            if int((mask_c & (cat_c == FACE_SKIN)).sum()) >= 50 and int(mask_c.sum()) >= int(0.65 * orig_area):
                cat_full = cat.copy()
                cat_full[cy0:cy1, cx0:cx1] = cat_c
                cat = cat_full
                mask_full = np.zeros_like(mask)
                mask_full[cy0:cy1, cx0:cx1] = mask_c
                mask = mask_full

    d = int(np.sign(direction)) if direction else facing(cat, mask)
    d = d or 1
    fy = np.nonzero(mask & (cat == FACE_SKIN))[0]
    if len(fy) < 50:
        fy = np.nonzero(cat == FACE_SKIN)[0]
    if len(fy) == 0:
        raise ValueError("profil karesinde yüz teni bulunamadı")
    rows = (int(np.percentile(fy, 0.5)), int(np.percentile(fy, 99.5)))
    c = front_contour(mask, d)
    if len(c) == 0:
        raise ValueError("profil karesinde kontur bulunamadı")
    border = (c[:, 0] <= BORDER_PX) | (c[:, 0] >= w - BORDER_PX)
    # kontur noktasının hemen içindeki 3 pikselden biri baş içinde yüz teniyse "ten" (saç/arka plan değil)
    xi = np.clip(np.round(c[:, 0] - 0.5 * d).astype(int), 0, w - 1)
    yi = np.clip(c[:, 1].astype(int), 0, h - 1)
    skin = np.zeros(len(c), bool)
    for k in range(3):
        xk = np.clip(xi - d * k, 0, w - 1)
        skin |= mask[yi, xk] & (cat[yi, xk] == FACE_SKIN)
    return ProfileObs(view_id, (w, h), d, c, rows, mask, border, skin)


def render_mask(verts_px: np.ndarray, z: np.ndarray, faces: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    """İzdüşmüş mesh'in ikili maskesi (kameranın önündeki üçgenler)."""
    m = np.zeros((wh[1], wh[0]), np.uint8)
    ok = (z[faces] > 0).all(1)
    tri = np.round(verts_px[faces[ok]] * 4).astype(np.int32)  # 2 bit alt piksel
    cv2.fillPoly(m, list(tri), 1, lineType=cv2.LINE_8, shift=2)
    return m.astype(bool)


# ---------------------------------------------------------------- profil kamerası (siluet hizalama)

def _rot_y(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


R_FRONT = np.diag([1.0, -1.0, -1.0])  # FLAME (Y yukarı, +Z yüz) -> OpenCV kamera (y aşağı, z ileri), karşıdan


def _umeyama2d(src: np.ndarray, dst: np.ndarray, w: np.ndarray | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """Ağırlıklı 2B benzerlik: dst ≈ s R src + T."""
    w = np.ones(len(src)) if w is None else np.asarray(w, np.float64)
    w = w / w.sum()
    ms, md = w @ src, w @ dst
    a, b = src - ms, dst - md
    u, sig, vt = np.linalg.svd((b * w[:, None]).T @ a)
    d = np.diag([1, np.sign(np.linalg.det(u @ vt))])
    r = u @ d @ vt
    s = float(np.trace(np.diag(sig) @ d) / (w @ (a ** 2).sum(1)))
    return s, r, md - s * r @ ms


@dataclass
class ProfileCamera:
    yaw: float
    pitch: float
    R: np.ndarray            # dünya -> kamera (perspektif kısım)
    t: np.ndarray
    f: float
    cx: float
    cy: float
    sim: tuple               # izdüşüm sonrası 2B benzerlik (s, R2, T): p_img = s R2 p + T
    rms_px: float            # burun dışı kontur hatası (px)
    mm_per_px: float         # yüz derinliğinde 1 px kaç mm
    model_contour: np.ndarray

    def project(self, X: np.ndarray) -> np.ndarray:
        pc = X @ self.R.T + self.t
        p = self.f * pc[:, :2] / pc[:, 2:3] + np.array([self.cx, self.cy])
        s, r2, T = self.sim
        return s * p @ r2.T + T


def _model_contour(verts, faces, R, t, f, c, wh, direction):
    pc = verts @ R.T + t
    p = f * pc[:, :2] / pc[:, 2:3] + c
    m = render_mask(p, pc[:, 2], faces, wh)
    return front_contour(m, direction), p


def image_nose_points(obs: ProfileObs) -> tuple[np.ndarray, np.ndarray]:
    """Fotoğraf konturunda burun ucu (yüzün alt %70'inde en önde) ve burun kökü (uç ile alın arasında en geri)."""
    fr0, fr1 = obs.face_rows
    h = fr1 - fr0
    keep = ~obs.border & (obs.skin if obs.skin is not None else True)
    c = obs.contour[keep]
    proj = c[:, 0] * obs.direction
    low = (c[:, 1] >= fr0 + 0.3 * h) & (c[:, 1] <= fr1)
    tip = c[low][np.argmax(proj[low])]
    mid = (c[:, 1] >= tip[1] - 0.35 * h) & (c[:, 1] <= tip[1] - 0.10 * h)
    if not mid.any():
        raise ValueError("burun kökü aranacak satır yok")
    nasion = c[mid][np.argmin(proj[mid])]
    return tip, nasion


HAIR_MARGIN_PX = 12   # saç sınırına bu kadar satır yakın ten noktaları hizalamaya katılmaz
CHIN_MARGIN_M = 0.015  # yüz maskesinin altından bu kadar yukarısı (çene altı/boyun, sakal gölgesi hariç)
ANCHOR_WEIGHT = 0.0   # burun ucu+kökü ICP sabitlemesi: ölçüldü, model burnu farklı olduğu için zararlı (2-3 -> 4-5 mm)


def fit_profile_camera(obs: ProfileObs, verts: np.ndarray, faces: np.ndarray, nose_y_band: tuple[float, float],
                       face_y_band: tuple[float, float], tip_vid: int, nasion_vid: int, glabella_y: float,
                       f35: float = 26.0, yaw_prior: tuple[float, float] | None = None,
                       yaws=None, pitches=None, iters: int = 20, wide: bool = False) -> ProfileCamera:
    """Profil kamerası: burun ucu + kökü ile başlangıç, sonra burun dışı konturda 2B benzerlik ICP'si.

    Hizalama bölgesi: kaş (glabella + 5 mm) ile burun bandı üstü (burun kökü) ve burun bandı altı ile
    çene. Kaş üstü (perçem/saç) ve burun bandı katılmaz; burun sonra bu kameraya göre oturtulur.
    Burun ucu ve kökü eşleşmesi ICP'ye de ağırlıklı katılır (ölçek/konum kaymasın; bölge küçük, çenede
    sakal olabilir). Puan = iki yönlü kontur hatası (mm) + açı öncülü:
    yaw_prior (ortalama, σ): kullanıcının 90° yuvasına koyduğu fotoğrafta (90, 10); yoksa öncül yok.
    Eğim ±10° (öncül σ 10°). Arama kabadan inceye (10° sonra 5°/2.5°).
    """
    if yaws is None and pitches is None:
        lo = 70 if yaw_prior else (50 if wide else 60)
        coarse = fit_profile_camera(obs, verts, faces, nose_y_band, face_y_band, tip_vid, nasion_vid, glabella_y,
                                    f35, yaw_prior, range(lo, 106, 10), (-10, 0, 10), iters, wide)
        fine_yaws = ([coarse.yaw - 5, coarse.yaw - 2.5, coarse.yaw, coarse.yaw + 2.5, coarse.yaw + 5]
                     if wide else [coarse.yaw - 5, coarse.yaw, coarse.yaw + 5])
        return fit_profile_camera(obs, verts, faces, nose_y_band, face_y_band, tip_vid, nasion_vid, glabella_y, f35,
                                  yaw_prior, fine_yaws,
                                  sorted({max(-10, coarse.pitch - 5), coarse.pitch, min(10, coarse.pitch + 5)}), iters, wide)
    w, h = obs.wh
    f = f35 / 36.0 * max(w, h)
    c = np.array([w / 2, h / 2])
    tip_i, nas_i = image_nose_points(obs)
    ok_pts = ~obs.border
    if obs.skin is not None:
        # saç sınırı (perçem, sakal) ve ona HAIR_MARGIN_PX satırdan yakın ten noktaları hizalamaya katılmaz:
        # perçemin hemen altında alın görünmez, ten konturu saç sınırında kesilir
        hair_y = obs.contour[~obs.skin, 1]
        if len(hair_y):
            near_hair = (np.abs(obs.contour[:, 1][:, None] - hair_y[None, :]) < HAIR_MARGIN_PX).any(1)
            ok_pts &= obs.skin & ~near_hair
        else:
            ok_pts &= obs.skin
    allimg = obs.contour[ok_pts]
    yn0, yn1 = nose_y_band
    # Genişletilmiş burun maskesi nasion'a kadar çıksa da hizalama ICP'si için kaş/alın bandını koru
    yn1 = min(yn1, float(verts[nasion_vid, 1]) - 0.002)
    top = min(glabella_y + 0.006, float(verts[nasion_vid, 1]) + 0.014)   # kaş üstü/perçem bölgesi hariç
    best = None
    for yaw in yaws:
        for pitch in pitches:
            R = R_FRONT @ _rot_x(pitch) @ _rot_y(obs.direction * yaw)
            t = np.array([0.0, 0.0, 0.45])
            mc, p = _model_contour(verts, faces, R, t, f, c, (w, h), obs.direction)
            if len(mc) < 20:
                continue
            band = (verts[:, 1] <= yn1) & (verts[:, 1] >= yn0)
            ny0, ny1 = p[band, 1].min(), p[band, 1].max()
            fb = (verts[:, 1] <= top) & (verts[:, 1] >= face_y_band[0] + CHIN_MARGIN_M)
            fy0, fy1 = p[fb, 1].min(), p[fb, 1].max()
            src_all = mc[(mc[:, 1] >= fy0) & (mc[:, 1] <= fy1)]
            src = src_all[(src_all[:, 1] < ny0) | (src_all[:, 1] > ny1)][::2]   # ICP için yarı yoğunluk
            if len(src) < 10:
                continue
            anc_src = np.stack([p[tip_vid], p[nasion_vid]])
            anc_dst = np.stack([tip_i, nas_i])
            s, r2, T = _umeyama2d(anc_src, anc_dst)
            for _ in range(iters):
                q = s * src @ r2.T + T
                img = allimg[(allimg[:, 1] >= q[:, 1].min() - 5) & (allimg[:, 1] <= q[:, 1].max() + 5)]
                if len(img) < 10:
                    break
                d2 = ((q[:, None, :] - img[None, :, :]) ** 2).sum(-1)
                j = d2.argmin(1)
                dist_px = np.sqrt(d2[np.arange(len(q)), j])
                ok = dist_px < max(6.0, np.percentile(dist_px, 85))
                if ok.sum() < 10:
                    break
                wa = ANCHOR_WEIGHT * ok.sum()
                s, r2, T = _umeyama2d(np.vstack([src[ok], anc_src]), np.vstack([img[j[ok]], anc_dst]),
                                      np.concatenate([np.ones(ok.sum()), [wa, wa]]))
            q = s * src @ r2.T + T
            # iki yönlü hata: model→foto ve (aynı satır aralığında, burun bandı dışı) foto→model
            qn = s * src_all @ r2.T + T
            nb0, nb1 = (s * np.array([[0, ny0], [0, ny1]]) @ r2.T + T)[:, 1]
            img = allimg[(allimg[:, 1] >= qn[:, 1].min()) & (allimg[:, 1] <= qn[:, 1].max())
                         & ((allimg[:, 1] < min(nb0, nb1)) | (allimg[:, 1] > max(nb0, nb1)))]
            if len(img) < 10:
                continue
            d_mi = np.sqrt(((q[:, None, :] - img[None, :, :]) ** 2).sum(-1).min(1))
            d_im = np.sqrt(((img[:, None, :] - q[None, :, :]) ** 2).sum(-1).min(1))
            rms = float(np.sqrt((np.mean(np.minimum(d_mi, 30.0) ** 2) + np.mean(np.minimum(d_im, 30.0) ** 2)) / 2))
            z = float(np.median((verts @ R.T + t)[:, 2]))
            mmpp = z / f / s * 1000.0
            score = rms * mmpp + 0.3 * (pitch / 10.0) ** 2
            if yaw_prior:
                score += 0.5 * ((yaw - yaw_prior[0]) / yaw_prior[1]) ** 2
            if best is None or score < best[0]:
                best = (score, ProfileCamera(float(yaw), float(pitch), R, t, f, float(c[0]), float(c[1]), (s, r2, T), rms,
                                             mmpp, s * mc @ r2.T + T))
    if best is None:
        raise ValueError("profil kamerası bulunamadı")
    return best[1]
