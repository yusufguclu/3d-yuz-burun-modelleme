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
import threading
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

_SEGMENTER_LOCK = threading.Lock()
_LANDMARKER_LOCK = threading.Lock()
_CACHED_SEGMENTER: mp_vision.ImageSegmenter | None = None
_CACHED_LANDMARKER: mp_vision.FaceLandmarker | None = None

try:
    import torch as _torch  # type: ignore
    import torch.nn.functional as _F  # type: ignore

    _HAS_CUDA = bool(_torch.cuda.is_available())
except Exception:
    _torch = None
    _F = None
    _HAS_CUDA = False


def _get_segmenter() -> mp_vision.ImageSegmenter | None:
    global _CACHED_SEGMENTER
    if _CACHED_SEGMENTER is None and DEFAULT_SEGMENTER_MODEL.exists():
        with _SEGMENTER_LOCK:
            if _CACHED_SEGMENTER is None:
                _CACHED_SEGMENTER = mp_vision.ImageSegmenter.create_from_options(
                    mp_vision.ImageSegmenterOptions(
                        base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_SEGMENTER_MODEL)),
                        output_category_mask=True,
                    )
                )
    return _CACHED_SEGMENTER


def _get_landmarker() -> mp_vision.FaceLandmarker | None:
    global _CACHED_LANDMARKER
    if _CACHED_LANDMARKER is None and DEFAULT_LANDMARKER_MODEL.exists():
        with _LANDMARKER_LOCK:
            if _CACHED_LANDMARKER is None:
                _CACHED_LANDMARKER = mp_vision.FaceLandmarker.create_from_options(
                    mp_vision.FaceLandmarkerOptions(
                        base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_LANDMARKER_MODEL)),
                        num_faces=1,
                    )
                )
    return _CACHED_LANDMARKER


def warmup_texture_models(texture_size: int = 2048) -> None:
    """Sunucu açılışında UV önbelleği, CUDA bağlamı ve segmentasyon modelini RAM'e ön-yükler."""
    tpl = build_or_load_uv_template()
    build_or_load_uv_raster_cache(tpl, size=texture_size)
    _get_segmenter()
    if _HAS_CUDA and _torch is not None:
        _torch.zeros(1, device="cuda")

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
        lm = landmarker or _get_landmarker()
        if lm is None:
            return None
        with _LANDMARKER_LOCK:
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
    seg = segmenter or _get_segmenter()
    if seg is None:
        return np.ones((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32), None

    # Model zaten 256x256 çalıştığı için 512 px kopya vererek kopya/morfoloji süresini hızlandır
    if max(h, w) > 512:
        scale = 512.0 / float(max(h, w))
        sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        seg_rgb = cv2.resize(image_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sw, sh = w, h
        seg_rgb = image_rgb

    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=seg_rgb)
    with _SEGMENTER_LOCK:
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
        if hair_cat.shape != (sh, sw):
            hair_resized = cv2.resize(hair, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127
            hair_color = np.median(seg_rgb[hair_resized], axis=0).astype(np.float32)
        else:
            hair_color = np.median(seg_rgb[hair_cat], axis=0).astype(np.float32)

    if person.shape[:2] != (sh, sw):
        person = cv2.resize(person, (sw, sh), interpolation=cv2.INTER_NEAREST)
        hair = cv2.resize(hair, (sw, sh), interpolation=cv2.INTER_NEAREST)

    if erode_px > 0:
        er_s = max(1, int(round(erode_px * (max(sh, sw) / float(max(h, w))))))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er_s * 2 + 1, er_s * 2 + 1))
        person = cv2.erode(person, kernel, iterations=1)
        # Kıyafet (yaka) ve arka plan sınırından geri çek ki yaka kenarı boyna taşmasın
        non_bg_clothes = ((cat != 0) & (cat != 4) & (cat != 5)).astype(np.uint8) * 255
        if non_bg_clothes.shape[:2] != (sh, sw):
            non_bg_clothes = cv2.resize(non_bg_clothes, (sw, sh), interpolation=cv2.INTER_NEAREST)
        k_size = max(5, er_s * 2 + 3)
        k_collar = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        non_bg_clothes = cv2.erode(non_bg_clothes, k_collar, iterations=1)
        person = cv2.bitwise_and(person, non_bg_clothes)

    person_f = cv2.GaussianBlur(person.astype(np.float32) / 255.0, (5, 5), 0)
    hair_f = cv2.GaussianBlur(hair.astype(np.float32) / 255.0, (5, 5), 0)
    if (sh, sw) != (h, w):
        person_f = cv2.resize(person_f, (w, h), interpolation=cv2.INTER_LINEAR)
        hair_f = cv2.resize(hair_f, (w, h), interpolation=cv2.INTER_LINEAR)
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
    eyeball_mask: np.ndarray | None = None,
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
        # Segmentasyon/yaka sınırındaki bulanık arka plan ve tişört taşmalarını temiz kes
        m_vis = np.clip((m_vis - 0.30) / 0.55, 0.0, 1.0)
        pv_all = pos[vis_idx]
        hairline_curve = 0.072 - 1.15 * (pv_all[:, 0] ** 2) - 0.16 * np.clip(0.010 - pv_all[:, 2], 0.0, 0.08)
        face_core = (
            (pv_all[:, 1] > -0.108)
            & (pv_all[:, 1] < hairline_curve)
            & (pv_all[:, 2] > -0.062)
        )
        if view.hair_mask is not None:
            h_vis = _bilinear_sample(view.hair_mask, u_vis, v_vis, cv2.BORDER_CONSTANT, 0.0)
            # Çekirdek içindeki kaş/sakal/faulü koru, üst saç sınırında yumuşak azalt
            m_vis = np.where(face_core, np.maximum(m_vis, np.clip(m_vis + h_vis, 0.0, 1.0)), m_vis * (1.0 - np.clip(h_vis, 0.0, 1.0)))
        w_vis *= m_vis

    # Alt boyun / yaka çizgisinde yumuşak sönümleme ve çene-altı teğet gölge bastırma
    pv_neck = pos[vis_idx]
    neck_fade = np.clip((pv_neck[:, 1] - (-0.126)) / 0.022, 0.0, 1.0)
    grazing_chin = np.where(
        pv_neck[:, 1] < -0.082,
        np.clip((ndotv[vis_idx] - 0.06) / 0.16, 0.0, 1.0),
        1.0,
    )
    w_vis *= neck_fade * grazing_chin

    # Ön görünüm için yüz merkezinde (göz, kaş, burun önü, dudak) öncelik artır;
    # göz küreleri yalnızca ön görünümden alınır (yan açılarda çift kenar oluşmasın).
    if view.is_front:
        pv = pos[vis_idx]
        center_mask = (np.abs(pv[:, 0]) < 0.055) & (pv[:, 1] > -0.065) & (pv[:, 1] < 0.060) & (pv[:, 2] > 0.020)
        w_vis = np.where(center_mask, w_vis * front_center_boost, w_vis)
    elif eyeball_mask is not None:
        w_vis[eyeball_mask[vis_idx]] = 0.0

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
        inv_w = np.where(has_w, 1.0 / np.maximum(w_sum_lvl, 1e-5), 0.0).astype(np.float32)
        for v_i in range(len(images)):
            nw_lvl = np.where(has_w, gp_weights[v_i][lvl] * inv_w, inv_n)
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
    """Bilinmeyen pikselleri (ör. çene altı, yaka) yerel komşu dokudan hızlı pull-push ile doldurur."""
    h, w = img.shape[:2]
    work_full = img.copy()
    work_full[~known_mask] = 0.0
    m_full = known_mask.astype(np.float32)

    # Boşluk doldurma düşük frekanslı olduğu için >=1024 px haritalarda yarı çözünürlükte çalış (hız x4, sıfır leke)
    ds = (h >= 1024)
    if ds:
        work = cv2.pyrDown(work_full)
        m = cv2.pyrDown(m_full)
        levels = 5
    else:
        work = work_full
        m = m_full
        levels = 5

    pyr_c = [work]
    pyr_m = [m]
    for _ in range(levels):
        pyr_c.append(cv2.pyrDown(pyr_c[-1]))
        pyr_m.append(cv2.pyrDown(pyr_m[-1]))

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
        alpha = np.clip(ml, 0.0, 1.0)[:, :, None]
        known_val = np.where(has[:, :, None], pyr_c[lvl] / np.clip(ml[:, :, None], 1e-3, None), up)
        cur = known_val * alpha + up * (1.0 - alpha)

    if ds:
        cur = cv2.pyrUp(cur, dstsize=(w, h))

    out = img.copy()
    fill_sel = target_mask & (~known_mask)
    out[fill_sel] = cur[fill_sel]
    return out


def _compute_smooth_scalp_weights(pos: np.ndarray) -> np.ndarray:
    """3D uzayda UV dikişsiz, kulak arkasında boşluk/zikzak bırakmayan pürüzsüz saçlı deri ağırlığı [0, 1] üretir."""
    x = pos[:, 0]
    y = pos[:, 1]
    z = pos[:, 2]

    # Alın üstü + şakaklarda face_core eğrisiyle birebir hizalı doğal saç çizgisi
    hairline_y = 0.072 - 1.15 * (x ** 2) - 0.16 * np.clip(0.010 - z, 0.0, 0.08)
    top_t = np.clip((y - hairline_y) / 0.028 + 0.5, 0.0, 1.0)

    # Kafa arkası (kulak arkası -> ense): z = -0.058'den yumuşak başlar, kulak arkasında pembe boşluk bırakmaz
    back_z_thresh = -0.058 - 0.10 * np.clip(-0.020 - y, 0.0, 0.070)
    back_t = np.clip((back_z_thresh - z) / 0.026 + 0.5, 0.0, 1.0)
    nape_line = -0.070 + 0.16 * np.clip(0.065 - np.abs(x), 0.0, 0.065)
    nape_t = np.clip((y - nape_line) / 0.036 + 0.5, 0.0, 1.0)
    back_weight = back_t * nape_t

    scalp_w = np.maximum(top_t, back_weight)

    # Asimetrik kulak kepçesi koruması: kulağın önünü/kendisini korur, kulak arkasını (z < -0.048) dar tutar
    ear_dx = (np.abs(x) - 0.080) / 0.022
    ear_dy = (y - 0.000) / 0.040
    z_rel = z - (-0.048)
    ear_dz = z_rel / np.where(z_rel >= 0.0, 0.030, 0.016)
    ear_dist2 = ear_dx ** 2 + ear_dy ** 2 + ear_dz ** 2
    ear_mask = np.clip((ear_dist2 - 0.90) / 0.60, 0.0, 1.0)
    scalp_w = scalp_w * np.where(ear_dist2 < 1.6, ear_mask, 1.0)
    return np.clip(scalp_w, 0.0, 1.0).astype(np.float32)


def _synthesize_scalp_texture(pos: np.ndarray, base_color: np.ndarray) -> np.ndarray:
    """3D kafa koordinatları üzerinden tepe kutbu çizgisiz, doğal gölgeli kısa saç (buzzcut) dokusu üretir."""
    x = pos[:, 0]
    y = pos[:, 1]
    z = pos[:, 2]

    # Üst tepe aydınlık, ense altı hafif ortam gölgeli (ambient occlusion)
    crown_shade = np.clip(0.87 + 0.18 * ((y - (-0.06)) / 0.20), 0.85, 1.06)
    # Tepe kutbunda çizgi toplamayan 3D uzaysal mikro doku (farklı eksenli çoklu frekanslar)
    grain = (
        0.45 * np.sin(x * 380.0 + z * 210.0 + 0.5 * np.sin(y * 190.0))
        + 0.35 * np.cos(z * 430.0 - x * 260.0 + 0.4 * np.cos(y * 230.0))
        + 0.20 * np.sin((x - z) * 610.0 + y * 520.0)
    )
    mod = crown_shade * (1.0 + 0.032 * grain)
    return np.clip(base_color[None, :] * mod[:, None] + 1.5 * grain[:, None], 0.0, 255.0).astype(np.float32)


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
    """Görülmeyen alanları temiz kenarla doldurur, boyun/çene-altı dikişini eşitler, saçlı deriyi gölgeler ve 8 px genişletir."""
    # Görünürlük/yaka/boğaz sınırındaki karanlık kenar saçaklarını temizle (boyun/boğazda 2 px erezyon)
    clean_face = (cv2.erode(seen_mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0) & uv_island_mask
    clean_neck = (cv2.erode(seen_mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0) & uv_island_mask
    is_lower_tex = pos[:, 1] < -0.085
    clean_known = clean_face.copy()
    clean_known[rc.py[is_lower_tex], rc.px[is_lower_tex]] = clean_neck[rc.py[is_lower_tex], rc.px[is_lower_tex]]
    if np.count_nonzero(clean_known) < 1000:
        clean_known = seen_mask & uv_island_mask

    out = _inpaint_unseen(tex, known_mask=clean_known, target_mask=uv_island_mask)

    # Alt boyun rengini doğrudan üst boyun/yan boyun teninden örnekle (çene/yanaktan çekmesin)
    seen_texels = clean_known[rc.py, rc.px]
    neck_skin_sel = seen_texels & (pos[:, 1] > -0.118) & (pos[:, 1] < -0.078)
    if np.count_nonzero(neck_skin_sel) < 250:
        neck_skin_sel = seen_texels & (pos[:, 1] > -0.118) & (pos[:, 1] < -0.050)
    if np.count_nonzero(neck_skin_sel) > 200:
        neck_samples = out[rc.py[neck_skin_sel], rc.px[neck_skin_sel]]
        lum = 0.299 * neck_samples[:, 0] + 0.587 * neck_samples[:, 1] + 0.114 * neck_samples[:, 2]
        med_lum = float(np.median(lum))
        bright_skin = neck_samples[lum >= 0.65 * med_lum]
        neck_skin_color = np.median(bright_skin if len(bright_skin) > 80 else neck_samples, axis=0).astype(np.float32)
    else:
        face_sel = seen_texels & (pos[:, 1] > -0.05) & (pos[:, 1] < 0.06)
        if np.any(face_sel):
            neck_skin_color = np.median(out[rc.py[face_sel], rc.px[face_sel]], axis=0).astype(np.float32)
        else:
            neck_skin_color = np.array([195.0, 155.0, 135.0], dtype=np.float32)

    # Mesafe dönüşümü (yarı çözünürlükte güvenli hesapla): alt boyun V-dikişini iki taraftan aynı tona kavuştur
    h_uv, w_uv = tex.shape[:2]
    if h_uv >= 1024:
        known_ds = cv2.resize(clean_known.astype(np.uint8), (w_uv // 2, h_uv // 2), interpolation=cv2.INTER_NEAREST)
        dist_ds = np.minimum(cv2.distanceTransform((known_ds == 0).astype(np.uint8), cv2.DIST_L2, 3), 200.0)
        dist_full = cv2.resize(dist_ds, (w_uv, h_uv), interpolation=cv2.INTER_LINEAR) * 2.0
    else:
        dist_full = np.minimum(cv2.distanceTransform((~clean_known).astype(np.uint8), cv2.DIST_L2, 3), 400.0)

    # Çene altındaki sakal/gölgeyi bozmamak için ortak boyun tonu geçişini yalnız alt boyunda (-0.112 altı) başlat
    unseen_tex = ~clean_known[rc.py, rc.px]
    below_jaw = unseen_tex & (pos[:, 1] < -0.112)
    if np.any(below_jaw):
        d_px = dist_full[rc.py[below_jaw], rc.px[below_jaw]]
        y_fade = np.clip((-0.112 - pos[below_jaw, 1]) / 0.024, 0.0, 1.0)
        d_fade = np.clip((d_px - 8.0) / 26.0, 0.0, 1.0)
        blend_t = np.clip(np.maximum(y_fade * 0.90, d_fade) * (0.25 + 0.75 * y_fade), 0.0, 1.0)[:, None]
        cur_col = out[rc.py[below_jaw], rc.px[below_jaw]]
        out[rc.py[below_jaw], rc.px[below_jaw]] = cur_col * (1.0 - blend_t) + neck_skin_color[None, :] * blend_t

    if buzzcut_scalp:
        if hair_color_rgb is not None:
            scalp_color = hair_color_rgb.astype(np.float32)
        else:
            scalp_sel = seen_texels & ((pos[:, 1] > 0.075) | (pos[:, 2] < -0.05))
            if np.count_nonzero(scalp_sel) > 200:
                scalp_color = np.median(out[rc.py[scalp_sel], rc.px[scalp_sel]], axis=0)
            else:
                scalp_color = np.array([62.0, 48.0, 40.0], dtype=np.float32)

        # 3D uzayda sürekli ağırlığı doğrudan kullan (2D UV bulanıklaştırma dikişte zikzak üretmez)
        a_tex = _compute_smooth_scalp_weights(pos)
        scalp_rgb_tex = _synthesize_scalp_texture(pos, scalp_color)
        base_tex = out[rc.py, rc.px]
        out[rc.py, rc.px] = base_tex * (1.0 - a_tex[:, None]) + scalp_rgb_tex * a_tex[:, None]

    # UV adası dışını komşu ada kenar rengiyle 8 px genişlet, kalan boşlukları sıcak ten tonuyla doldur
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    out_u8[~uv_island_mask] = 0
    filled = uv_island_mask.copy()
    kernel = np.ones((3, 3), dtype=np.uint8)
    for _ in range(dilate_px):
        dil_u8 = cv2.dilate(out_u8, kernel, iterations=1)
        dil_mask = cv2.dilate(filled.astype(np.uint8), kernel, iterations=1) > 0
        ring = dil_mask & (~filled)
        if not np.any(ring):
            break
        out_u8[ring] = dil_u8[ring]
        filled = dil_mask

    out_u8[~filled] = np.clip(neck_skin_color, 0, 255).astype(np.uint8)
    return out_u8


def _cuda_pyr_kernel(channels: int, device: object) -> object:
    k1 = _torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device, dtype=_torch.float32) / 16.0
    return (k1[:, None] * k1[None, :]).view(1, 1, 5, 5).expand(channels, 1, 5, 5).contiguous()


def _cuda_pyr_down(x: object, k2: object) -> object:
    return _F.conv2d(_F.pad(x, (2, 2, 2, 2), mode="reflect"), k2, stride=2, groups=x.shape[1])


def _cuda_pyr_up(x: object, k2: object, out_h: int, out_w: int) -> object:
    up = _torch.zeros((x.shape[0], x.shape[1], out_h, out_w), device=x.device, dtype=x.dtype)
    up[:, :, ::2, ::2] = x[:, :, : (out_h + 1) // 2, : (out_w + 1) // 2]
    return _F.conv2d(_F.pad(up, (2, 2, 2, 2), mode="reflect"), 4.0 * k2, groups=x.shape[1])


def _cuda_grid_sample_1d(img_chw: object, u: object, v: object, border_mode: str) -> object:
    _, c, h, w = img_chw.shape
    gx = 2.0 * u / max(1, w - 1) - 1.0
    gy = 2.0 * v / max(1, h - 1) - 1.0
    grid = _torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)
    sampled = _F.grid_sample(img_chw, grid, mode="bilinear", padding_mode=border_mode, align_corners=True)
    return sampled.view(c, -1).T


def _blend_multiview_cuda(
    pos: np.ndarray,
    nrm: np.ndarray,
    rc: UVRasterCache,
    rc_scene: o3d.t.geometry.RaycastingScene,
    filtered_views: list[CameraView],
    eyeball_mask: np.ndarray,
    texture_size: int,
    use_multiband: bool,
    front_center_boost: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """CUDA GPU üzerinde çok açılı örnekleme, pozlama eşitleme ve 5 seviyeli Laplace harmanlaması."""
    dev = _torch.device("cuda")
    with _torch.inference_mode():
        pos_t = _torch.from_numpy(pos).to(dev, non_blocking=True)
        nrm_t = _torch.from_numpy(nrm).to(dev, non_blocking=True)
        eyeball_t = _torch.from_numpy(eyeball_mask).to(dev, non_blocking=True)
        py_t = _torch.from_numpy(rc.py.astype(np.int64)).to(dev, non_blocking=True)
        px_t = _torch.from_numpy(rc.px.astype(np.int64)).to(dev, non_blocking=True)
        n_tex = pos_t.shape[0]

        hairline_curve_t = 0.072 - 1.15 * (pos_t[:, 0] ** 2) - 0.16 * _torch.clamp(0.010 - pos_t[:, 2], 0.0, 0.08)
        face_core_all = (
            (pos_t[:, 1] > -0.108)
            & (pos_t[:, 1] < hairline_curve_t)
            & (pos_t[:, 2] > -0.062)
        )
        neck_fade_all = _torch.clamp((pos_t[:, 1] - (-0.126)) / 0.022, 0.0, 1.0)
        center_mask_all = (
            (_torch.abs(pos_t[:, 0]) < 0.055)
            & (pos_t[:, 1] > -0.065)
            & (pos_t[:, 1] < 0.060)
            & (pos_t[:, 2] > 0.020)
        )

        per_colors: list[object] = []
        per_weights: list[object] = []

        for view in filtered_views:
            h, w = view.image_rgb.shape[:2]
            c_v = _torch.zeros((n_tex, 3), device=dev, dtype=_torch.float32)
            w_v = _torch.zeros((n_tex,), device=dev, dtype=_torch.float32)

            R_t = _torch.from_numpy(view.R).to(dev)
            t_t = _torch.from_numpy(view.t).to(dev)
            cam_center = -(R_t.T @ t_t)
            to_cam = cam_center[None, :] - pos_t
            dist = _torch.linalg.norm(to_cam, dim=1)
            dir_unit = to_cam / _torch.clamp(dist[:, None], min=1e-6)
            ndotv = _torch.sum(nrm_t * dir_unit, dim=1)

            p_cam = pos_t @ R_t.T + t_t[None, :]
            z = p_cam[:, 2]
            z_safe = _torch.clamp(z, min=1e-4)
            u = float(view.f) * (p_cam[:, 0] / z_safe) + float(view.cx)
            v_coord = float(view.f) * (p_cam[:, 1] / z_safe) + float(view.cy)

            cand = (
                (z > 0.05)
                & (ndotv > 0.08)
                & (u >= 1.0)
                & (u < w - 2.0)
                & (v_coord >= 1.0)
                & (v_coord < h - 2.0)
            )
            if not view.is_front:
                cand = cand & (~eyeball_t)

            cand_idx = _torch.nonzero(cand, as_tuple=False).squeeze(1)
            if cand_idx.numel() == 0:
                per_colors.append(c_v)
                per_weights.append(w_v)
                continue

            # Kişi maskesi varsa arka plan/saç ışınlarını Open3D raycast öncesi ele
            pm_t = None
            hm_t = None
            if view.person_mask is not None:
                pm_t = _torch.from_numpy(np.ascontiguousarray(view.person_mask, dtype=np.float32)).to(dev).view(1, 1, h, w)
                if view.hair_mask is not None:
                    hm_t = _torch.from_numpy(np.ascontiguousarray(view.hair_mask, dtype=np.float32)).to(dev).view(1, 1, h, w)
                if hm_t is None:
                    m_pre = _cuda_grid_sample_1d(pm_t, u[cand_idx], v_coord[cand_idx], "zeros").squeeze(1)
                    keep = m_pre >= 0.30
                    cand_idx = cand_idx[keep]
                    if cand_idx.numel() == 0:
                        per_colors.append(c_v)
                        per_weights.append(w_v)
                        continue

            origins = (pos_t[cand_idx] + 0.0008 * nrm_t[cand_idx]).cpu().numpy()
            dirs = dir_unit[cand_idx].cpu().numpy()
            rays = np.concatenate([origins, dirs], axis=1).astype(np.float32)
            ray_res = rc_scene.cast_rays(o3d.core.Tensor(rays))
            t_hit = ray_res["t_hit"].numpy()
            target_dist = dist[cand_idx].cpu().numpy()
            visible_np = np.isinf(t_hit) | (t_hit >= (target_dist - 0.004))

            vis_idx = cand_idx[_torch.from_numpy(visible_np).to(dev)]
            if vis_idx.numel() == 0:
                per_colors.append(c_v)
                per_weights.append(w_v)
                continue

            u_vis = u[vis_idx]
            v_vis = v_coord[vis_idx]

            img_t = (
                _torch.from_numpy(np.ascontiguousarray(view.image_rgb, dtype=np.float32))
                .to(dev)
                .permute(2, 0, 1)
                .unsqueeze(0)
            )
            sampled_rgb = _cuda_grid_sample_1d(img_t, u_vis, v_vis, "border")
            w_vis = _torch.pow(ndotv[vis_idx], 3.0)

            if pm_t is not None:
                m_vis = _cuda_grid_sample_1d(pm_t, u_vis, v_vis, "zeros").squeeze(1)
                m_vis = _torch.clamp((m_vis - 0.30) / 0.55, 0.0, 1.0)
                if hm_t is not None:
                    h_vis = _cuda_grid_sample_1d(hm_t, u_vis, v_vis, "zeros").squeeze(1)
                    fc = face_core_all[vis_idx]
                    m_vis = _torch.where(
                        fc,
                        _torch.maximum(m_vis, _torch.clamp(m_vis + h_vis, 0.0, 1.0)),
                        m_vis * (1.0 - _torch.clamp(h_vis, 0.0, 1.0)),
                    )
                w_vis = w_vis * m_vis

            grazing_chin = _torch.where(
                pos_t[vis_idx, 1] < -0.082,
                _torch.clamp((ndotv[vis_idx] - 0.06) / 0.16, 0.0, 1.0),
                1.0,
            )
            w_vis = w_vis * neck_fade_all[vis_idx] * grazing_chin

            if view.is_front:
                w_vis = _torch.where(center_mask_all[vis_idx], w_vis * front_center_boost, w_vis)

            c_v[vis_idx] = sampled_rgb
            w_v[vis_idx] = w_vis
            per_colors.append(c_v)
            per_weights.append(w_v)

        front_indices = [i for i, vw in enumerate(filtered_views) if vw.is_front]
        front_idx = front_indices[0] if front_indices else 0
        if len(filtered_views) > 1:
            ref_c = per_colors[front_idx]
            ref_w = per_weights[front_idx]
            for idx in range(len(per_colors)):
                if idx == front_idx:
                    continue
                overlap = (ref_w > 0.05) & (per_weights[idx] > 0.05)
                if int(_torch.count_nonzero(overlap).item()) < 500:
                    continue
                ref_mean = _torch.median(ref_c[overlap], dim=0).values
                cur_mean = _torch.median(per_colors[idx][overlap], dim=0).values
                gain = _torch.clamp(ref_mean / _torch.clamp(cur_mean, min=10.0, max=255.0), 0.72, 1.38)
                per_colors[idx] = _torch.clamp(per_colors[idx] * gain[None, :], 0.0, 255.0)

        w_sum_tex = _torch.zeros((n_tex,), device=dev, dtype=_torch.float32)
        for w_v in per_weights:
            w_sum_tex = w_sum_tex + w_v

        total_w_img = _torch.zeros((texture_size, texture_size), device=dev, dtype=_torch.float32)
        total_w_img[py_t, px_t] = w_sum_tex
        seen_mask_t = total_w_img > 0.020
        if int(_torch.count_nonzero(seen_mask_t).item()) < 1000:
            seen_mask_t = total_w_img > 1e-4

        if use_multiband and len(per_colors) > 1:
            levels = 5
            valid_tex = w_sum_tex > 1e-6
            inv_w_tex = _torch.where(valid_tex, 1.0 / _torch.clamp(w_sum_tex, min=1e-6), 0.0)
            fallback_tex = _torch.zeros((n_tex, 3), device=dev, dtype=_torch.float32)
            for c_v, w_v in zip(per_colors, per_weights):
                fallback_tex = fallback_tex + c_v * (w_v * inv_w_tex)[:, None]
            if bool(_torch.any(valid_tex).item()):
                mean_color = _torch.median(fallback_tex[valid_tex], dim=0).values
            else:
                mean_color = _torch.tensor([205.0, 165.0, 145.0], device=dev, dtype=_torch.float32)
            fallback_img = mean_color.view(1, 3, 1, 1).expand(1, 3, texture_size, texture_size).clone()
            fallback_img[0, :, py_t[valid_tex], px_t[valid_tex]] = fallback_tex[valid_tex].T

            k3 = _cuda_pyr_kernel(3, dev)
            k1 = _cuda_pyr_kernel(1, dev)

            # Pass 1: her seviyedeki ağırlık toplamını ve normalize ağırlık piramitlerini hesapla
            gp_weights: list[list[object]] = []
            w_sum_lvls: list[object] = []
            for w_v in per_weights:
                nw_img = _torch.zeros((1, 1, texture_size, texture_size), device=dev, dtype=_torch.float32)
                nw_img[0, 0, py_t, px_t] = w_v * inv_w_tex
                gp = [nw_img]
                cur = nw_img
                for _ in range(levels - 1):
                    cur = _cuda_pyr_down(cur, k1)
                    gp.append(cur)
                gp_weights.append(gp)

            for lvl in range(levels):
                ws = _torch.zeros_like(gp_weights[0][lvl])
                for v_i in range(len(per_weights)):
                    ws = ws + gp_weights[v_i][lvl]
                w_sum_lvls.append(ws)

            # Pass 2: her görünümü tek tek piramide açıp seviyelere ekle (düşük VRAM)
            lap_blend = [_torch.zeros((1, 3, ws.shape[2], ws.shape[3]), device=dev, dtype=_torch.float32) for ws in w_sum_lvls]
            inv_n = 1.0 / float(len(per_colors))
            inv_w_lvls = [
                _torch.where(ws > 1e-5, 1.0 / _torch.clamp(ws, min=1e-5), 0.0)
                for ws in w_sum_lvls
            ]
            has_w_lvls = [ws > 1e-5 for ws in w_sum_lvls]

            for v_i, (c_v, w_v) in enumerate(zip(per_colors, per_weights)):
                img_t = fallback_img.clone()
                m_v = w_v > 1e-4
                img_t[0, :, py_t[m_v], px_t[m_v]] = c_v[m_v].T
                gp_img = [img_t]
                cur = img_t
                for _ in range(levels - 1):
                    cur = _cuda_pyr_down(cur, k3)
                    gp_img.append(cur)
                for lvl in range(levels):
                    if lvl < levels - 1:
                        up = _cuda_pyr_up(gp_img[lvl + 1], k3, gp_img[lvl].shape[2], gp_img[lvl].shape[3])
                        lp_lvl = gp_img[lvl] - up
                    else:
                        lp_lvl = gp_img[lvl]
                    nw_lvl = _torch.where(has_w_lvls[lvl], gp_weights[v_i][lvl] * inv_w_lvls[lvl], inv_n)
                    lap_blend[lvl] = lap_blend[lvl] + lp_lvl * nw_lvl

            out_t = lap_blend[-1]
            for lvl in range(levels - 2, -1, -1):
                out_t = _cuda_pyr_up(out_t, k3, lap_blend[lvl].shape[2], lap_blend[lvl].shape[3]) + lap_blend[lvl]
            blended_t = _torch.clamp(out_t[0].permute(1, 2, 0), 0.0, 255.0)
        else:
            blended_t = _torch.zeros((texture_size, texture_size, 3), device=dev, dtype=_torch.float32)
            num_tex = _torch.zeros((n_tex, 3), device=dev, dtype=_torch.float32)
            for c_v, w_v in zip(per_colors, per_weights):
                num_tex = num_tex + c_v * w_v[:, None]
            valid_tex = w_sum_tex > 1e-4
            num_tex[valid_tex] = num_tex[valid_tex] / w_sum_tex[valid_tex, None]
            blended_t[py_t, px_t] = num_tex

        return blended_t.cpu().numpy(), seen_mask_t.cpu().numpy()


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
    eyeball_mask = tpl.vmapping[tpl.uv_faces[rc.tri_idx, 0]] >= 3931
    rc_scene = _build_raycasting_scene(vertices_5023, tpl.base_faces)

    # Eksik kişi maskelerini oluştur (önbellekteki segmenter singleton'ını kullan)
    seg = _get_segmenter()
    if seg is not None:
        for v in filtered_views:
            if v.person_mask is None:
                v.person_mask, v.hair_mask, v.hair_color_rgb = compute_person_and_hair_masks(
                    v.image_rgb, segmenter=seg, exclude_hair_from_skin=buzzcut_scalp
                )

    per_view_colors: list[np.ndarray] = []
    per_view_weights: list[np.ndarray] = []
    if _HAS_CUDA and _torch is not None:
        blended, seen_mask = _blend_multiview_cuda(
            pos=pos,
            nrm=nrm,
            rc=rc,
            rc_scene=rc_scene,
            filtered_views=filtered_views,
            eyeball_mask=eyeball_mask,
            texture_size=texture_size,
            use_multiband=use_multiband,
        )
        accel_mode = "cuda"
    else:
        for v in filtered_views:
            c_v, w_v = _sample_view_colors_and_weights(
                v, pos, nrm, rc_scene, eyeball_mask=eyeball_mask
            )
            per_view_colors.append(c_v)
            per_view_weights.append(w_v)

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
        seen_mask = total_w > 0.020
        if np.count_nonzero(seen_mask) < 1000:
            seen_mask = total_w > 1e-4

        if use_multiband and len(uv_imgs) > 1:
            blended = _laplacian_pyramid_blend(uv_imgs, uv_weights, levels=5)
        else:
            blended = np.zeros((texture_size, texture_size, 3), dtype=np.float32)
            for img, w in zip(uv_imgs, uv_weights):
                blended += img * w[:, :, None]
            blended[seen_mask] /= total_w[seen_mask, None]
        accel_mode = "cpu"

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
        "accel": accel_mode,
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
    base_id = str(cam_dict.get("view_id") or view.slot or f"view_{view.index}")
    view_id = f"{base_id}_f{view.index}" if view.kind == "frame" and f"#{view.index}" not in base_id else base_id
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


def _select_video_frames_for_texture(photos: list[View], frames: list[View]) -> list[View]:
    """Keskin fotoğrafları bulanıklaştırmamak ve hızı korumak için videodan yalnız eksik/uç yan kareleri seçer."""
    if not frames:
        return []
    photo_slots = {v.slot for v in photos if v.slot}
    chosen: list[View] = []
    used_idx: set[int] = set()

    def _sharpness(v: View) -> float:
        return float((v.qc or {}).get("sharpness") or 0.0)

    # Ön fotoğraf yoksa (yalnız video) yüzün önü için en keskin ön kareyi seç
    if "front" not in photo_slots:
        cand = [f for f in frames if f.yaw is not None and abs(f.yaw) < 15.0]
        if cand:
            best = max(cand, key=_sharpness)
            chosen.append(best)
            used_idx.add(best.index)

    # Çapraz fotoğraf eksikse o tarafın 15-60° arasından en keskin kareyi al
    if "right_45" not in photo_slots:
        cand = [f for f in frames if f.yaw is not None and 15.0 <= f.yaw < 60.0]
        if cand:
            best = max(cand, key=_sharpness)
            chosen.append(best)
            used_idx.add(best.index)
    if "left_45" not in photo_slots:
        cand = [f for f in frames if f.yaw is not None and -60.0 < f.yaw <= -15.0]
        if cand:
            best = max(cand, key=_sharpness)
            chosen.append(best)
            used_idx.add(best.index)

    # Kulak önü / yanak kenarı için her iki taraftan en dönük (|yaw| >= 48°) en keskin 1 kare (profil yoksa)
    if "right_90" not in photo_slots:
        cand = [f for f in frames if f.index not in used_idx and f.yaw is not None and f.yaw >= 48.0]
        if cand:
            best = max(cand, key=_sharpness)
            chosen.append(best)
            used_idx.add(best.index)
    if "left_90" not in photo_slots:
        cand = [f for f in frames if f.index not in used_idx and f.yaw is not None and f.yaw <= -48.0]
        if cand:
            best = max(cand, key=_sharpness)
            chosen.append(best)
            used_idx.add(best.index)

    return chosen


def bake_texture(views: list[View], geometry: Geometry, ctx: Context) -> Texture:
    """`runner.py` giriş noktası: `views` ve A'nın `geometry` çıktısından UV dokusu üretir."""
    if geometry.vertices is None:
        raise ValueError("bake_texture için geometry.vertices gerekli.")
    vertices_5023 = np.asarray(geometry.vertices, dtype=np.float32)
    if vertices_5023.shape != (5023, 3):
        raise ValueError(f"Beklenen vertex boyutu (5023, 3), gelen: {vertices_5023.shape}")

    photo_views = [
        v for v in views
        if v.image is not None and v.kind == "image" and ("texture" in v.roles or not v.roles)
    ]
    raw_frames = [
        v for v in views
        if v.image is not None and v.kind == "frame" and (not ctx.safe_mode or ctx.allow_frames) and "texture" in v.roles
    ]
    selected_frames = raw_frames if ctx.debug.get("all_video_frames") else _select_video_frames_for_texture(photo_views, raw_frames)
    tex_views_src = photo_views + selected_frames
    if not tex_views_src:
        raise ValueError("Doku üretimi için uygun görüntü bulunamadı.")

    buzzcut_scalp = bool(ctx.debug.get("buzzcut_scalp", True))
    texture_size = int(ctx.debug.get("texture_size", 2048))

    tpl = build_or_load_uv_template()
    rc = build_or_load_uv_raster_cache(tpl, size=texture_size)

    cam_views: list[CameraView] = []
    used_solvepnp = False

    landmarker = _get_landmarker()
    segmenter = _get_segmenter()

    for v in tex_views_src:
        img_rgb = _resize_rgb_if_needed(v.image, max_dim=1600)
        h, w = img_rgb.shape[:2]

        cam_dict = _match_geometry_camera(v, geometry.cameras)
        cam_view = _camera_view_from_dict(v, img_rgb, cam_dict) if cam_dict is not None else None
        if cam_view is None:
            used_solvepnp = True
            f35 = v.qc.get("f35") if isinstance(v.qc, dict) else None
            f_px = estimate_focal_px(w, h, f35=f35)
            view_id = f"{v.slot or 'frame'}_f{v.index}" if v.kind == "frame" else (v.slot or f"view_{v.index}")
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
            erode_px = 5 if v.kind == "frame" else 3
            cam_view.person_mask, cam_view.hair_mask, cam_view.hair_color_rgb = compute_person_and_hair_masks(
                img_rgb, segmenter=segmenter, erode_px=erode_px, exclude_hair_from_skin=buzzcut_scalp
            )
        cam_views.append(cam_view)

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
