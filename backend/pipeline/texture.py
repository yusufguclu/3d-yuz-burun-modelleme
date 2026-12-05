"""Çok açılı UV ten dokusu harmanlama modülü (Kişi B — Faz 1 & Faz 2).

Özellikler:
- Pillow + pillow-heif + EXIF yön düzeltmesi ile tüm telefon fotoğraf formatlarını açar.
- Tuna'nın (Kişi A) kamera matrisleri (`R, t, f`) verilmezse tek/çok açılı test için
  MediaPipe FaceLandmarker + `cv2.solvePnP` ile başlangıç kamera pozu hesaplar.
- MediaPipe ImageSegmenter (`selfie_multiclass_256x256.tflite`) ile kişi/saç maskesi
  çıkararak arka plan duvar renginin yüze bulaşmasını engeller.
- Open3D RaycastingScene ile görünürlük (occlusion) testi yapar.
- Ön görünüm merkez önceliği, pozlama eşitleme, 5 seviyeli Laplace piramidi
  harmanlaması, boşluk doldurma ve 8 px UV kenar genişletme uygular.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import open3d as o3d
from PIL import ExifTags, Image, ImageOps
from pillow_heif import register_heif_opener

from .context import Context, Geometry, Texture, View
from .uv_cache import (
    ROOT,
    UVRasterCache,
    UVTemplate,
    build_or_load_uv_raster_cache,
    build_or_load_uv_template,
    sample_texel_geometry,
)

register_heif_opener()

DEFAULT_LANDMARKER_MODEL = ROOT / "backend" / "models" / "face_landmarker.task"
DEFAULT_SEGMENTER_MODEL = ROOT / "backend" / "models" / "selfie_multiclass_256x256.tflite"

# MediaPipe 478 landmark -> bölünmemiş FLAME 5023 köşe indeksleri (geçici solvePnP için)
MP_TO_FLAME_PNP: list[tuple[int, int]] = [
    (9, 3540),    # glabella
    (168, 3572),  # nasion
    (1, 3564),    # pronasale (burun ucu)
    (2, 3551),    # subnasale
    (0, 3543),    # labrale superius
    (152, 3414),  # çene ucu (menton)
    (362, 1362),  # sol iç göz köşesi (+X)
    (133, 2511),  # sağ iç göz köşesi (-X)
    (263, 4259),  # sol dış göz köşesi (+X)
    (33, 4622),   # sağ dış göz köşesi (-X)
    (291, 1773),  # sol ağız köşesi (+X)
    (61, 2880),   # sağ ağız köşesi (-X)
    (454, 1611),  # sol yan burun / kanat desteği (yedek yerine burun kanadı 358/460? -> alar base aşağıda)
]

# Daha temiz ikili set (MediaPipe 478 -> FLAME 5023)
MP_TO_FLAME_12: list[tuple[int, int]] = [
    (9, 3540),    # glabella
    (168, 3572),  # nasion
    (1, 3564),    # pronasale
    (2, 3551),    # subnasale
    (0, 3543),    # labrale_superius
    (152, 3414),  # menton (çene)
    (362, 1362),  # sol iç göz (+X)
    (133, 2511),  # sağ iç göz (-X)
    (263, 4259),  # sol dış göz (+X)
    (33, 4622),   # sağ dış göz (-X)
    (291, 1773),  # sol ağız köşesi (+X)
    (61, 2880),   # sağ ağız köşesi (-X)
]


@dataclass
class CameraView:
    """Doku izdüşümü için tek bir fotoğraf görünümü ve kamera parametreleri."""

    view_id: str
    image_rgb: np.ndarray  # (H, W, 3) uint8
    R: np.ndarray          # (3, 3) float32: world -> camera
    t: np.ndarray          # (3,) float32: world -> camera
    f: float               # piksel odak uzaklığı
    cx: float
    cy: float
    reproj_error_px: float = 0.0
    is_front: bool = False
    person_mask: np.ndarray | None = None  # (H, W) float32 in [0, 1] (yalnız ten)
    hair_mask: np.ndarray | None = None    # (H, W) float32 in [0, 1] (saç)
    hair_color_rgb: np.ndarray | None = None  # (3,) float32 kişinin ortalama saç rengi

    def to_dict(self) -> dict[str, Any]:
        """model.json / cameras.json için standart kamera sözleşmesini döndürür."""
        h, w = self.image_rgb.shape[:2]
        return {
            "R": self.R.tolist(),
            "t": self.t.tolist(),
            "f": round(float(self.f), 2),
            "cx": round(float(self.cx), 2),
            "cy": round(float(self.cy), 2),
            "width": int(w),
            "height": int(h),
            "reproj_error_px": round(float(self.reproj_error_px), 2),
        }


def load_image_rgb(path: Path, max_dim: int = 2048) -> tuple[np.ndarray, float | None]:
    """Fotoğrafı EXIF yönünü düzelterek RGB uint8 (H, W, 3) ve varsa 35mm odak değerini döner."""
    with Image.open(path) as img:
        f35: float | None = None
        exif = img.getexif()
        if exif:
            for tag_id, val in exif.items():
                if ExifTags.TAGS.get(tag_id) == "FocalLengthIn35mmFilm":
                    try:
                        f35 = float(val)
                    except (TypeError, ValueError):
                        f35 = None
                    break

        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
        return np.asarray(img, dtype=np.uint8), f35


def estimate_focal_px(width: int, height: int, f35: float | None = None) -> float:
    """EXIF 35mm odak değerinden piksel odak uzaklığı hesaplar (yoksa 28mm eşdeğeri)."""
    focal_35 = f35 if (f35 is not None and 14.0 <= f35 <= 120.0) else 28.0
    return float((focal_35 / 36.0) * max(width, height))


def estimate_camera_solvepnp(
    image_rgb: np.ndarray,
    vertices_5023: np.ndarray,
    view_id: str,
    f_px: float | None = None,
    landmarker: mp_vision.FaceLandmarker | None = None,
    landmarks_norm: np.ndarray | None = None,
) -> CameraView | None:
    """MediaPipe FaceLandmarker + cv2.solvePnP ile kamera pozu (R, t, f) kestirir."""
    h, w = image_rgb.shape[:2]
    f = float(f_px) if f_px is not None else estimate_focal_px(w, h)
    cx, cy = w * 0.5, h * 0.5

    if landmarks_norm is not None and len(landmarks_norm) >= 468:
        img_pts = np.array(
            [[float(landmarks_norm[m_idx, 0]) * w, float(landmarks_norm[m_idx, 1]) * h] for m_idx, _ in MP_TO_FLAME_12],
            dtype=np.float64,
        )
    else:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        if landmarker is not None:
            res = landmarker.detect(mp_img)
        else:
            with mp_vision.FaceLandmarker.create_from_options(
                mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_LANDMARKER_MODEL)),
                    num_faces=1,
                )
            ) as lm:
                res = lm.detect(mp_img)

        if not res.face_landmarks:
            return None

        lmks = res.face_landmarks[0]
        img_pts = np.array([[lmks[m_idx].x * w, lmks[m_idx].y * h] for m_idx, _ in MP_TO_FLAME_12], dtype=np.float64)

    obj_pts = np.array([vertices_5023[v_idx] for _, v_idx in MP_TO_FLAME_12], dtype=np.float64)

    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return None
    ok, rvec, tvec = cv2.solvePnP(
        obj_pts, img_pts, K, dist, rvec=rvec, tvec=tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return None

    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)))
    R, _ = cv2.Rodrigues(rvec)

    return CameraView(
        view_id=view_id,
        image_rgb=image_rgb,
        R=R.astype(np.float32),
        t=tvec.reshape(3).astype(np.float32),
        f=f,
        cx=cx,
        cy=cy,
        reproj_error_px=err,
        is_front=("front" in view_id.lower() or view_id == "0"),
    )


def compute_person_and_hair_masks(
    image_rgb: np.ndarray,
    segmenter: mp_vision.ImageSegmenter | None = None,
    erode_px: int = 3,
    exclude_hair_from_skin: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """MediaPipe selfie_multiclass segmentasyonu ile ten maskesi, saç maskesi ve ortalama saç rengini döner."""
    h, w = image_rgb.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    if segmenter is not None:
        res = segmenter.segment(mp_img)
    else:
        with mp_vision.ImageSegmenter.create_from_options(
            mp_vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_SEGMENTER_MODEL)),
                output_category_mask=True,
            )
        ) as seg:
            res = seg.segment(mp_img)

    cat = np.squeeze(res.category_mask.numpy_view())
    # Kategoriler: 0=arka plan, 1=saç, 2=vücut teni, 3=yüz teni, 4=kıyafet, 5=diğer
    if exclude_hair_from_skin:
        person = ((cat == 2) | (cat == 3)).astype(np.uint8) * 255
    else:
        person = ((cat == 1) | (cat == 2) | (cat == 3)).astype(np.uint8) * 255
    hair = (cat == 1).astype(np.uint8) * 255

    hair_color: np.ndarray | None = None
    hair_cat = cat == 1
    if np.count_nonzero(hair_cat) >= 150:
        # Göz kamaştırıcı parlama/gölge uçlarını kırmak için medyan saç rengi
        if hair_cat.shape != (h, w):
            hair_resized = cv2.resize(hair, (w, h), interpolation=cv2.INTER_NEAREST) > 127
            hair_color = np.median(image_rgb[hair_resized], axis=0).astype(np.float32)
        else:
            hair_color = np.median(image_rgb[hair_cat], axis=0).astype(np.float32)

    if person.shape[:2] != (h, w):
        person = cv2.resize(person, (w, h), interpolation=cv2.INTER_NEAREST)
        hair = cv2.resize(hair, (w, h), interpolation=cv2.INTER_NEAREST)

    if erode_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
        person = cv2.erode(person, kernel, iterations=1)
        # Kıyafet (yaka) ve arka plan sınırından 5 px daha geri çek ki yaka kenarı boyna taşmasın
        non_bg_clothes = ((cat != 0) & (cat != 4) & (cat != 5)).astype(np.uint8) * 255
        if non_bg_clothes.shape[:2] != (h, w):
            non_bg_clothes = cv2.resize(non_bg_clothes, (w, h), interpolation=cv2.INTER_NEAREST)
        k_collar = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        non_bg_clothes = cv2.erode(non_bg_clothes, k_collar, iterations=1)
        person = cv2.bitwise_and(person, non_bg_clothes)

    person_f = cv2.GaussianBlur(person.astype(np.float32) / 255.0, (7, 7), 0)
    hair_f = cv2.GaussianBlur(hair.astype(np.float32) / 255.0, (7, 7), 0)
    return person_f, hair_f, hair_color


def _build_raycasting_scene(vertices_5023: np.ndarray, faces: np.ndarray) -> o3d.t.geometry.RaycastingScene:
    scene = o3d.t.geometry.RaycastingScene()
    v_tensor = o3d.core.Tensor(np.ascontiguousarray(vertices_5023, dtype=np.float32))
    f_tensor = o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.uint32))
    scene.add_triangles(v_tensor, f_tensor)
    return scene


def _bilinear_sample(
    arr: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    border_mode: int,
    border_val: float = 0.0,
) -> np.ndarray:
    """`cv2.remap` için SHRT_MAX (32767) satır sınırını aşmadan 2D blok halinde örnekleme."""
    n = len(u)
    cols = 4096
    rows = (n + cols - 1) // cols
    pad = rows * cols - n
    if pad:
        u_grid = np.pad(u, (0, pad), mode="constant").reshape(rows, cols)
        v_grid = np.pad(v, (0, pad), mode="constant").reshape(rows, cols)
    else:
        u_grid = u.reshape(rows, cols)
        v_grid = v.reshape(rows, cols)
    sampled = cv2.remap(
        arr,
        u_grid,
        v_grid,
        interpolation=cv2.INTER_LINEAR,
        borderMode=border_mode,
        borderValue=border_val,
    )
    if arr.ndim == 3:
        return sampled.reshape(-1, arr.shape[2])[:n]
    return sampled.reshape(-1)[:n]


def _sample_view_colors_and_weights(
    view: CameraView,
    pos: np.ndarray,
    nrm: np.ndarray,
    rc_scene: o3d.t.geometry.RaycastingScene,
    front_center_boost: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Tek bir görünümü UV texel'lerine izdüşürür, görünürlük/maske/açı ağırlığını döner."""
    h, w = view.image_rgb.shape[:2]
    n_tex = len(pos)
    colors = np.zeros((n_tex, 3), dtype=np.float32)
    weights = np.zeros((n_tex,), dtype=np.float32)

    cam_center = -(view.R.T @ view.t)  # (3,) dünya uzayında kamera merkezi
    to_cam = cam_center[None, :] - pos
    dist = np.linalg.norm(to_cam, axis=1)
    dir_unit = to_cam / np.clip(dist[:, None], 1e-6, None)
    ndotv = np.sum(nrm * dir_unit, axis=1)

    p_cam = pos @ view.R.T + view.t[None, :]
    z = p_cam[:, 2]
    u = view.f * (p_cam[:, 0] / np.clip(z, 1e-4, None)) + view.cx
    v = view.f * (p_cam[:, 1] / np.clip(z, 1e-4, None)) + view.cy

    cand = (
        (z > 0.05)
        & (ndotv > 0.08)
        & (u >= 1.0)
        & (u < w - 2.0)
        & (v >= 1.0)
        & (v < h - 2.0)
    )
    cand_idx = np.nonzero(cand)[0]
    if len(cand_idx) == 0:
        return colors, weights

    # Open3D raycasting ile görünürlük testi (ör. burun arkasındaki yanağı maskele)
    origins = pos[cand_idx] + 0.0008 * nrm[cand_idx]
    dirs = dir_unit[cand_idx]
    rays = np.concatenate([origins, dirs], axis=1).astype(np.float32)
    ray_res = rc_scene.cast_rays(o3d.core.Tensor(rays))
    t_hit = ray_res["t_hit"].numpy()
    target_dist = dist[cand_idx]
    visible = np.isinf(t_hit) | (t_hit >= (target_dist - 0.004))

    vis_idx = cand_idx[visible]
    if len(vis_idx) == 0:
        return colors, weights

    u_vis = u[vis_idx].astype(np.float32)
    v_vis = v[vis_idx].astype(np.float32)

    # Bilinear renk örnekleme
    sampled_rgb = _bilinear_sample(view.image_rgb, u_vis, v_vis, cv2.BORDER_REPLICATE)

    w_vis = np.power(ndotv[vis_idx], 3.0)

    if view.person_mask is not None:
        m_vis = _bilinear_sample(view.person_mask, u_vis, v_vis, cv2.BORDER_CONSTANT, 0.0)
        m_vis = np.clip(m_vis, 0.0, 1.0)
        # Yüz, yanak, faul ve kulakları (y < 0.054 ve z > -0.065) koru; sadece alın üstü ve baş arkası saçlarını maskele
        pv_all = pos[vis_idx]
        face_core = (
            (pv_all[:, 1] > -0.105)
            & (pv_all[:, 1] < 0.054)
            & (pv_all[:, 2] > -0.065)
        )
        if view.hair_mask is not None:
            h_vis = _bilinear_sample(view.hair_mask, u_vis, v_vis, cv2.BORDER_CONSTANT, 0.0)
            # Çekirdek içindeki kaş/sakalı geri ekle, dışarıda saçları tamamen bastır
            m_vis = np.where(face_core, np.maximum(m_vis, np.clip(m_vis + h_vis, 0.0, 1.0)), m_vis * (1.0 - np.clip(h_vis, 0.0, 1.0)))
        w_vis *= m_vis

    # Alt boyun / yaka çizgisini (-0.132 m altı) tamamen sıfırla ki tişört yakası boyna sızmasın
    w_vis[pos[vis_idx, 1] < -0.132] = 0.0

    # Ön görünüm için yüz merkezinde (göz, kaş, burun önü, dudak) öncelik artır
    if view.is_front:
        pv = pos[vis_idx]
        center_mask = (np.abs(pv[:, 0]) < 0.055) & (pv[:, 1] > -0.065) & (pv[:, 1] < 0.060) & (pv[:, 2] > 0.020)
        w_vis = np.where(center_mask, w_vis * front_center_boost, w_vis)

    colors[vis_idx] = sampled_rgb.astype(np.float32)
    weights[vis_idx] = w_vis.astype(np.float32)
    return colors, weights


def _match_exposure_to_front(
    view_colors: list[np.ndarray],
    view_weights: list[np.ndarray],
    front_idx: int,
) -> list[np.ndarray]:
    """Ortak görünür texel'ler üzerinden yan görünümlerin kanal kazancını ön görünüme eşitler."""
    ref_c = view_colors[front_idx]
    ref_w = view_weights[front_idx]
    matched: list[np.ndarray] = []

    for idx, (c, w) in enumerate(zip(view_colors, view_weights)):
        if idx == front_idx:
            matched.append(c)
            continue
        overlap = (ref_w > 0.05) & (w > 0.05)
        if np.count_nonzero(overlap) < 500:
            matched.append(c)
            continue
        ref_mean = np.median(ref_c[overlap], axis=0)
        cur_mean = np.median(c[overlap], axis=0)
        gain = np.clip(ref_mean / np.clip(cur_mean, 10.0, 255.0), 0.72, 1.38)
        matched.append(np.clip(c * gain[None, :], 0.0, 255.0))
    return matched


def _laplacian_pyramid_blend(
    images: list[np.ndarray],
    weights: list[np.ndarray],
    levels: int = 5,
) -> np.ndarray:
    """5 seviyeli Laplace piramidi ile dikişsiz çok bantlı harmanlama yapar."""
    # Görünüm başına normalize ağırlık haritaları (son seviye yumuşak geçişli)
    w_sum = np.zeros_like(weights[0])
    for w in weights:
        w_sum += w
    valid = w_sum > 1e-6

    norm_weights = [
        np.where(valid, w / np.clip(w_sum, 1e-6, None), 0.0).astype(np.float32)
        for w in weights
    ]

    # Her görüntüde ağırlığı 0 olan yerleri komşu/ortalama ile doldur ki yüksek frekans sızmasın
    fallback = np.zeros_like(images[0])
    for img, nw in zip(images, norm_weights):
        fallback += img * nw[:, :, None]

    if np.any(valid):
        mean_color = np.median(fallback[valid], axis=0)
    else:
        mean_color = np.array([205.0, 165.0, 145.0], dtype=np.float32)
    fallback[~valid] = mean_color

    filled_imgs = []
    for img, w in zip(images, weights):
        m = (w > 1e-4)[:, :, None]
        filled_imgs.append(np.where(m, img, fallback).astype(np.float32))

    # Piramitleri oluştur
    lap_blend: list[np.ndarray] = []
    gp_weights: list[list[np.ndarray]] = []
    for nw in norm_weights:
        gp = [nw]
        cur = nw
        for _ in range(levels - 1):
            cur = cv2.pyrDown(cur)
            gp.append(cur)
        gp_weights.append(gp)

    lp_imgs: list[list[np.ndarray]] = []
    for img in filled_imgs:
        gp = [img]
        cur = img
        for _ in range(levels - 1):
            cur = cv2.pyrDown(cur)
            gp.append(cur)
        lp = []
        for lvl in range(levels - 1):
            up = cv2.pyrUp(gp[lvl + 1], dstsize=(gp[lvl].shape[1], gp[lvl].shape[0]))
            lp.append(gp[lvl] - up)
        lp.append(gp[-1])
        lp_imgs.append(lp)

    for lvl in range(levels):
        # KRİTİK: Her piramit seviyesinde ağırlık toplamını 1.0'a normalize et;
        # aksi halde ada sınırlarında ağırlık 0.5'e düşüp siyah hale çizgileri oluşturur.
        w_sum_lvl = np.zeros_like(gp_weights[0][lvl])
        for v_i in range(len(images)):
            w_sum_lvl += gp_weights[v_i][lvl]
        acc = np.zeros_like(lp_imgs[0][lvl])
        inv_n = 1.0 / float(len(images))
        has_w = w_sum_lvl > 1e-5
        for v_i in range(len(images)):
            nw_lvl = np.where(has_w, gp_weights[v_i][lvl] / np.clip(w_sum_lvl, 1e-5, None), inv_n)
            acc += lp_imgs[v_i][lvl] * nw_lvl[:, :, None]
        lap_blend.append(acc)

    out = lap_blend[-1]
    for lvl in range(levels - 2, -1, -1):
        out = cv2.pyrUp(out, dstsize=(lap_blend[lvl].shape[1], lap_blend[lvl].shape[0])) + lap_blend[lvl]
    return np.clip(out, 0.0, 255.0)


def _inpaint_unseen(
    img: np.ndarray,
    known_mask: np.ndarray,
    target_mask: np.ndarray,
) -> np.ndarray:
    """Bilinmeyen pikselleri (ör. çene altı, yaka) komşu doku renkleriyle çok ölçekli akıcı doldurur."""
    out = img.copy()
    valid = known_mask.copy()
    # Piramit küçült-büyüt (pull-push) ile büyük boşlukları dikişsiz doldur (sıfır yamalı blob)
    work = out.copy()
    work[~valid] = 0.0
    m = valid.astype(np.float32)

    pyr_c = [work]
    pyr_m = [m]
    for _ in range(7):
        c_down = cv2.pyrDown(pyr_c[-1])
        m_down = cv2.pyrDown(pyr_m[-1])
        pyr_c.append(c_down)
        pyr_m.append(m_down)

    # En kaba seviyede bilinen rengi yay
    coarse_m = pyr_m[-1] > 1e-4
    coarse_c = np.zeros_like(pyr_c[-1])
    if np.any(coarse_m):
        coarse_c[coarse_m] = pyr_c[-1][coarse_m] / pyr_m[-1][coarse_m, None]
        mean_c = np.median(coarse_c[coarse_m], axis=0)
        coarse_c[~coarse_m] = mean_c
    else:
        coarse_c[:] = np.array([200.0, 160.0, 140.0], dtype=np.float32)

    cur = coarse_c
    for lvl in range(len(pyr_c) - 2, -1, -1):
        up = cv2.pyrUp(cur, dstsize=(pyr_c[lvl].shape[1], pyr_c[lvl].shape[0]))
        ml = pyr_m[lvl]
        has = ml > 1e-3
        # Sadece güvenilir bilinen piksellerde orijinali koru, sınırda yumuşak harmanla
        alpha = np.clip(ml, 0.0, 1.0)[:, :, None]
        known_val = np.where(has[:, :, None], pyr_c[lvl] / np.clip(ml[:, :, None], 1e-3, None), up)
        cur = known_val * alpha + up * (1.0 - alpha)

    fill_sel = target_mask & (~valid)
    out[fill_sel] = cur[fill_sel]
    return out


def _compute_smooth_scalp_weights(pos: np.ndarray) -> np.ndarray:
    """Kulakları, faulleri ve yüzü koruyarak pürüzsüz, yuvarlak hatlı 3-numara saçlı deri ağırlığı [0, 1] üretir."""
    x = pos[:, 0]
    y = pos[:, 1]
    z = pos[:, 2]

    # Alın üstü + şakaklarda faullere inmeden doğal kavisli saç çizgisi
    hairline_y = 0.080 - 1.2 * (x ** 2) - 0.18 * np.clip(0.010 - z, 0.0, 0.08)
    top_t = np.clip((y - hairline_y) / 0.018 + 0.5, 0.0, 1.0)

    # Kafa arkası (kulak arkası -> ense üstü): z = -0.074 arkasından başlar, faul/kulak önüne girmez
    back_z_thresh = -0.074 - 0.15 * np.clip(-0.02 - y, 0.0, 0.08)
    back_t = np.clip((back_z_thresh - z) / 0.024 + 0.5, 0.0, 1.0)
    nape_t = np.clip((y - (-0.065)) / 0.024 + 0.5, 0.0, 1.0)
    back_weight = back_t * nape_t

    scalp_w = np.maximum(top_t, back_weight)

    # Kulakları ve kulak önü faul bölgesini 3D elipsoidle saç bölgesinden koru
    ear_dx = (np.abs(x) - 0.080) / 0.024
    ear_dy = (y - 0.002) / 0.046
    ear_dz = (z - (-0.052)) / 0.044
    ear_dist2 = ear_dx ** 2 + ear_dy ** 2 + ear_dz ** 2
    ear_mask = np.clip((ear_dist2 - 0.90) / 0.55, 0.0, 1.0)
    scalp_w = scalp_w * np.where(ear_dist2 < 1.5, ear_mask, 1.0)
    return np.clip(scalp_w, 0.0, 1.0).astype(np.float32)


def _fill_unseen_and_dilate(
    tex: np.ndarray,
    seen_mask: np.ndarray,
    uv_island_mask: np.ndarray,
    pos: np.ndarray,
    rc: UVRasterCache,
    hair_color_rgb: np.ndarray | None = None,
    buzzcut_scalp: bool = True,
    dilate_px: int = 8,
) -> np.ndarray:
    """Görülmeyen alanları pull-push ile doldurur, (varsa) saçlı deriyi 3-numara tonlar ve 8 px genişletir."""
    out = tex.copy()

    # Önce tüm görülmeyen ten/çene-altı/boyun/kulak bölgelerini komşu dokudan pull-push ile akıcı doldur
    out = _inpaint_unseen(out, known_mask=seen_mask, target_mask=uv_island_mask)

    if buzzcut_scalp:
        if hair_color_rgb is not None:
            scalp_color = hair_color_rgb.astype(np.float32)
        else:
            scalp_sel = seen_mask[rc.py, rc.px] & ((pos[:, 1] > 0.075) | (pos[:, 2] < -0.05))
            if np.count_nonzero(scalp_sel) > 200:
                scalp_color = np.median(out[rc.py[scalp_sel], rc.px[scalp_sel]], axis=0)
            else:
                scalp_color = np.array([62.0, 48.0, 40.0], dtype=np.float32)

        scalp_w_texels = _compute_smooth_scalp_weights(pos)
        scalp_img = np.zeros(tex.shape[:2], dtype=np.float32)
        scalp_img[rc.py, rc.px] = scalp_w_texels
        # UV uzayında ek yumuşatma (4 adalı haritada yüz tek parça olduğu için dikişten kesilmez)
        scalp_alpha = cv2.GaussianBlur(scalp_img, (25, 25), 0) * uv_island_mask.astype(np.float32)
        out = out * (1.0 - scalp_alpha[:, :, None]) + scalp_color[None, None, :] * scalp_alpha[:, :, None]

    # UV adası dışını komşu ada kenar rengiyle 8 px genişlet (dilation)
    filled = uv_island_mask.copy()
    kernel = np.ones((3, 3), dtype=np.uint8)
    for _ in range(dilate_px):
        dil = cv2.dilate(filled.astype(np.uint8), kernel, iterations=1) > 0
        ring = dil & (~filled)
        if not np.any(ring):
            break
        nbr = cv2.blur(out * filled[:, :, None], (3, 3))
        cnt = cv2.blur(filled.astype(np.float32), (3, 3))
        out[ring] = nbr[ring] / np.clip(cnt[ring, None], 1e-6, None)
        filled = dil

    return np.clip(out, 0, 255).astype(np.uint8)


def blend_multiview_texture(
    vertices_5023: np.ndarray,
    views: list[CameraView],
    uv_template: UVTemplate | None = None,
    raster_cache: UVRasterCache | None = None,
    texture_size: int = 2048,
    use_multiband: bool = True,
    buzzcut_scalp: bool = True,
    max_reproj_error_px: float = 45.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Çok açılı görünümlerden `texture_size × texture_size` sRGB ten dokusu üretir."""
    if not views:
        raise ValueError("Doku üretimi için en az bir kamera görünümü gerekli.")

    tpl = uv_template if uv_template is not None else build_or_load_uv_template()
    rc = raster_cache if raster_cache is not None else build_or_load_uv_raster_cache(tpl, size=texture_size)

    # Kötü görünümleri ele (ön görünümü her zaman koru)
    filtered_views = [
        v for v in views if v.is_front or v.reproj_error_px <= max_reproj_error_px
    ]
    if not filtered_views:
        filtered_views = views

    pos, nrm = sample_texel_geometry(vertices_5023, tpl, rc)
    rc_scene = _build_raycasting_scene(vertices_5023, tpl.base_faces)

    # Eksik kişi maskelerini oluştur
    need_seg = any(v.person_mask is None for v in filtered_views)
    if need_seg and DEFAULT_SEGMENTER_MODEL.exists():
        with mp_vision.ImageSegmenter.create_from_options(
            mp_vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_SEGMENTER_MODEL)),
                output_category_mask=True,
            )
        ) as seg:
            for v in filtered_views:
                if v.person_mask is None:
                    v.person_mask, v.hair_mask, v.hair_color_rgb = compute_person_and_hair_masks(
                        v.image_rgb, segmenter=seg, exclude_hair_from_skin=buzzcut_scalp
                    )

    per_view_colors: list[np.ndarray] = []
    per_view_weights: list[np.ndarray] = []
    for v in filtered_views:
        c, w = _sample_view_colors_and_weights(v, pos, nrm, rc_scene)
        per_view_colors.append(c)
        per_view_weights.append(w)

    front_indices = [i for i, v in enumerate(filtered_views) if v.is_front]
    front_idx = front_indices[0] if front_indices else 0
    if len(filtered_views) > 1:
        per_view_colors = _match_exposure_to_front(per_view_colors, per_view_weights, front_idx)

    # Texel listelerini (H, W) UV görüntülerine yerleştir
    uv_imgs: list[np.ndarray] = []
    uv_weights: list[np.ndarray] = []
    for c, w in zip(per_view_colors, per_view_weights):
        img = np.zeros((texture_size, texture_size, 3), dtype=np.float32)
        w_img = np.zeros((texture_size, texture_size), dtype=np.float32)
        img[rc.py, rc.px] = c
        w_img[rc.py, rc.px] = w
        uv_imgs.append(img)
        uv_weights.append(w_img)

    total_w = np.sum(uv_weights, axis=0)
    seen_mask = total_w > 1e-4

    if use_multiband and len(uv_imgs) > 1:
        blended = _laplacian_pyramid_blend(uv_imgs, uv_weights, levels=5)
    else:
        blended = np.zeros((texture_size, texture_size, 3), dtype=np.float32)
        for img, w in zip(uv_imgs, uv_weights):
            blended += img * w[:, :, None]
        blended[seen_mask] /= total_w[seen_mask, None]

    uv_island_mask = np.zeros((texture_size, texture_size), dtype=bool)
    uv_island_mask[rc.py, rc.px] = True

    hair_samples = [v.hair_color_rgb for v in filtered_views if v.hair_color_rgb is not None]
    avg_hair_color = np.median(np.stack(hair_samples, axis=0), axis=0) if hair_samples else None

    final_tex = _fill_unseen_and_dilate(
        tex=blended,
        seen_mask=seen_mask,
        uv_island_mask=uv_island_mask,
        pos=pos,
        rc=rc,
        hair_color_rgb=avg_hair_color,
        buzzcut_scalp=buzzcut_scalp,
        dilate_px=8,
    )

    stats = {
        "views_used": [v.view_id for v in filtered_views],
        "reproj_errors_px": {v.view_id: round(v.reproj_error_px, 2) for v in filtered_views},
        "coverage_pct": round(100.0 * float(np.count_nonzero(seen_mask[rc.py, rc.px])) / len(rc.py), 1),
    }
    return final_tex, stats


def _resize_rgb_if_needed(img_rgb: np.ndarray, max_dim: int = 1600) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    if max(h, w) <= max_dim:
        return img_rgb
    scale = max_dim / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _match_geometry_camera(view: View, cameras: list[dict] | dict[str, Any] | None) -> dict[str, Any] | None:
    """`geometry.cameras` içinden ilgili `View` için kamera sözlüğünü bulur."""
    if not cameras:
        return None
    if isinstance(cameras, dict):
        for key in (str(view.index), view.index, view.slot, f"view_{view.index}"):
            if key is not None and key in cameras:
                return cameras[key]
        return None

    # list[dict] biçimi: view_index > index > view_id > slot sırasıyla eşle
    for cam in cameras:
        if not isinstance(cam, dict):
            continue
        if cam.get("view_index") == view.index or cam.get("index") == view.index:
            return cam
    if view.slot:
        for cam in cameras:
            if isinstance(cam, dict) and (cam.get("view_id") == view.slot or cam.get("slot") == view.slot):
                return cam
    return None


def _camera_view_from_dict(view: View, img_rgb: np.ndarray, cam_dict: dict[str, Any]) -> CameraView | None:
    if "R" not in cam_dict or "t" not in cam_dict:
        return None
    h, w = img_rgb.shape[:2]
    R = np.asarray(cam_dict["R"], dtype=np.float32).reshape(3, 3)
    t = np.asarray(cam_dict["t"], dtype=np.float32).reshape(3)

    if "K" in cam_dict:
        K = np.asarray(cam_dict["K"], dtype=np.float64).reshape(3, 3)
        f = float(0.5 * (K[0, 0] + K[1, 1]))
        cx = float(K[0, 2])
        cy = float(K[1, 2])
    else:
        f_raw = cam_dict.get("f_px", cam_dict.get("f"))
        if f_raw is None:
            return None
        f = float(f_raw)
        cam_w_raw = cam_dict.get("width")
        cam_h_raw = cam_dict.get("height")
        cx = float(cam_dict["cx"]) if "cx" in cam_dict else (float(cam_w_raw) * 0.5 if cam_w_raw else w * 0.5)
        cy = float(cam_dict["cy"]) if "cy" in cam_dict else (float(cam_h_raw) * 0.5 if cam_h_raw else h * 0.5)

    cam_w = float(cam_dict.get("width") or w)
    cam_h = float(cam_dict.get("height") or h)
    if cam_w > 0 and cam_h > 0 and (int(round(cam_w)) != w or int(round(cam_h)) != h):
        sx = w / cam_w
        sy = h / cam_h
        f *= 0.5 * (sx + sy)
        cx *= sx
        cy *= sy

    is_front = bool(cam_dict.get("is_front", view.slot == "front" or (view.yaw is not None and abs(view.yaw) < 15.0)))
    view_id = str(cam_dict.get("view_id") or view.slot or f"view_{view.index}")
    return CameraView(
        view_id=view_id,
        image_rgb=img_rgb,
        R=R,
        t=t,
        f=f,
        cx=cx,
        cy=cy,
        reproj_error_px=float(cam_dict.get("reproj_error_px", 0.0)),
        is_front=is_front,
    )


def bake_texture(views: list[View], geometry: Geometry, ctx: Context) -> Texture:
    """`runner.py` giriş noktası: `views` ve A'nın `geometry` çıktısından UV dokusu üretir."""
    if geometry.vertices is None:
        raise ValueError("bake_texture için geometry.vertices gerekli.")
    vertices_5023 = np.asarray(geometry.vertices, dtype=np.float32)
    if vertices_5023.shape != (5023, 3):
        raise ValueError(f"Beklenen vertex boyutu (5023, 3), gelen: {vertices_5023.shape}")

    tex_views_src = [
        v for v in views
        if v.image is not None
        and (
            (v.kind == "image" and ("texture" in v.roles or not v.roles))
            or (v.kind == "frame" and (not ctx.safe_mode or ctx.allow_frames) and "texture" in v.roles)
        )
    ]
    if not tex_views_src:
        raise ValueError("Doku üretimi için uygun görüntü bulunamadı.")

    buzzcut_scalp = bool(ctx.debug.get("buzzcut_scalp", True))
    texture_size = int(ctx.debug.get("texture_size", 2048))

    tpl = build_or_load_uv_template()
    rc = build_or_load_uv_raster_cache(tpl, size=texture_size)

    cam_views: list[CameraView] = []
    used_solvepnp = False

    landmarker_ctx = (
        mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_LANDMARKER_MODEL)),
                num_faces=1,
            )
        )
        if DEFAULT_LANDMARKER_MODEL.exists()
        else None
    )
    segmenter_ctx = (
        mp_vision.ImageSegmenter.create_from_options(
            mp_vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_SEGMENTER_MODEL)),
                output_category_mask=True,
            )
        )
        if DEFAULT_SEGMENTER_MODEL.exists()
        else None
    )

    try:
        landmarker = landmarker_ctx.__enter__() if landmarker_ctx is not None else None
        segmenter = segmenter_ctx.__enter__() if segmenter_ctx is not None else None

        for v in tex_views_src:
            img_rgb = _resize_rgb_if_needed(v.image, max_dim=1600)
            h, w = img_rgb.shape[:2]

            cam_dict = _match_geometry_camera(v, geometry.cameras)
            cam_view = _camera_view_from_dict(v, img_rgb, cam_dict) if cam_dict is not None else None
            if cam_view is None:
                used_solvepnp = True
                f35 = v.qc.get("f35") if isinstance(v.qc, dict) else None
                f_px = estimate_focal_px(w, h, f35=f35)
                view_id = v.slot or f"view_{v.index}"
                cam_view = estimate_camera_solvepnp(
                    image_rgb=img_rgb,
                    vertices_5023=vertices_5023,
                    view_id=view_id,
                    f_px=f_px,
                    landmarker=landmarker,
                    landmarks_norm=v.landmarks,
                )
                if cam_view is None:
                    continue
                if v.slot == "front" or (v.yaw is not None and abs(v.yaw) < 15.0):
                    cam_view.is_front = True

            if segmenter is not None:
                cam_view.person_mask, cam_view.hair_mask, cam_view.hair_color_rgb = compute_person_and_hair_masks(
                    img_rgb, segmenter=segmenter, exclude_hair_from_skin=buzzcut_scalp
                )
            cam_views.append(cam_view)
    finally:
        if segmenter_ctx is not None:
            segmenter_ctx.__exit__(None, None, None)
        if landmarker_ctx is not None:
            landmarker_ctx.__exit__(None, None, None)

    if not cam_views:
        raise RuntimeError("Hiçbir görüntü için kamera/doku görünümü oluşturulamadı.")

    max_err = 65.0 if used_solvepnp else 18.0
    tex_rgb, stats = blend_multiview_texture(
        vertices_5023=vertices_5023,
        views=cam_views,
        uv_template=tpl,
        raster_cache=rc,
        texture_size=texture_size,
        use_multiband=True,
        buzzcut_scalp=buzzcut_scalp,
        max_reproj_error_px=max_err,
    )
    stats["camera_source"] = "solvepnp_fallback" if used_solvepnp else "geometry_cameras"
    ctx.debug["texture_stats"] = stats
    return Texture(rgb=tex_rgb, metrics=stats)
