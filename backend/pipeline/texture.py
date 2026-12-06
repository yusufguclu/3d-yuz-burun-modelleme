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
import json
import logging
from pathlib import Path
import pickle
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
FLAME_MASKS_PATH = ROOT / "assets" / "flame" / "FLAME_masks.pkl"

_SEGMENTER_LOCK = threading.Lock()
_LANDMARKER_LOCK = threading.Lock()
_CACHED_SEGMENTER: mp_vision.ImageSegmenter | None = None
_CACHED_LANDMARKER: mp_vision.FaceLandmarker | None = None
_CACHED_FLAME_MASKS: dict[str, np.ndarray] | None = None
_FLAME_MASKS_LOADED = False


def _load_flame_masks() -> dict[str, np.ndarray] | None:
    """FLAME_masks.pkl sözlüğünü (5023 köşe bölgesi indeksleri) önbellekten döndürür."""
    global _CACHED_FLAME_MASKS, _FLAME_MASKS_LOADED
    if _FLAME_MASKS_LOADED:
        return _CACHED_FLAME_MASKS
    _FLAME_MASKS_LOADED = True
    if not FLAME_MASKS_PATH.exists():
        return None
    try:
        with FLAME_MASKS_PATH.open("rb") as f:
            raw = pickle.load(f, encoding="latin1")
        _CACHED_FLAME_MASKS = {k: np.asarray(v, dtype=np.int64) for k, v in raw.items()}
    except Exception:
        _CACHED_FLAME_MASKS = None
    return _CACHED_FLAME_MASKS


def _build_uv_ear_mask(
    tpl: UVTemplate,
    rc: UVRasterCache,
    pos: np.ndarray,
    texture_size: int,
) -> np.ndarray | None:
    """FLAME kulak üçgenlerinden (yalnız şakak dışı kepçe |x|>0.073) pürüzsüz [0, 1] kulak koruması üretir."""
    masks = _load_flame_masks()
    if not masks:
        return None
    parts = [masks[k] for k in ("left_ear", "right_ear") if k in masks]
    if not parts:
        return None
    ear_idx = np.unique(np.concatenate(parts))
    tri_verts = tpl.vmapping[tpl.uv_faces[rc.tri_idx]]
    in_ear = np.isin(tri_verts, ear_idx).all(axis=1) & (np.abs(pos[:, 0]) > 0.073)
    if not np.any(in_ear):
        return None
    mask_u8 = np.zeros((texture_size, texture_size), dtype=np.float32)
    mask_u8[rc.py[in_ear], rc.px[in_ear]] = 1.0
    mask_smooth = cv2.GaussianBlur(mask_u8, (0, 0), sigmaX=2.5, sigmaY=2.5)
    ear_tex = np.maximum(mask_u8, mask_smooth)
    return ear_tex[rc.py, rc.px].astype(np.float32)


def _build_uv_eyelid_mask(
    tpl: UVTemplate,
    rc: UVRasterCache,
    eyeball_mask: np.ndarray | None,
) -> np.ndarray | None:
    """Göz küresi dışındaki sol/sağ göz kapağı üçgenlerini döndürür (göz akı taşmasını temizlemek için)."""
    masks = _load_flame_masks()
    if not masks:
        return None
    parts = [masks[k] for k in ("left_eye_region", "right_eye_region") if k in masks]
    if not parts:
        return None
    eye_idx = np.unique(np.concatenate(parts))
    tri_verts = tpl.vmapping[tpl.uv_faces[rc.tri_idx]]
    in_lid = np.isin(tri_verts, eye_idx).any(axis=1)
    if eyeball_mask is not None:
        in_lid = in_lid & (~eyeball_mask)
    return in_lid if np.any(in_lid) else None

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
    quality_weight: float = 1.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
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
    R_f32 = R.astype(np.float32)
    yaw_d, pitch_d = _view_yaw_pitch(R_f32)
    is_front = (("front" in view_id.lower() or view_id == "0") or abs(yaw_d) < 15.0) and abs(pitch_d) < 18.0

    return CameraView(
        view_id=view_id,
        image_rgb=image_rgb,
        R=R_f32,
        t=tvec.reshape(3).astype(np.float32),
        f=f,
        cx=cx,
        cy=cy,
        reproj_error_px=err,
        is_front=is_front,
        yaw_deg=yaw_d,
        pitch_deg=pitch_d,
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
    cat_sw = cv2.resize(cat, (sw, sh), interpolation=cv2.INTER_NEAREST) if cat.shape[:2] != (sh, sw) else cat.copy()

    # Uzak veya kalabalık kadrajda baş/üst gövde kırpımında segmentasyonu ikinci kez netleştir
    head_frac = 1.0
    head_bin = ((cat_sw == 1) | (cat_sw == 3)).astype(np.uint8)
    n_cc, _, st_cc, _ = cv2.connectedComponentsWithStats(head_bin, 8)
    if n_cc > 1:
        main_id = 1 + int(np.argmax(st_cc[1:, cv2.CC_STAT_AREA]))
        hx0, hy0, hw, hh, area = [int(v) for v in st_cc[main_id]]
        head_frac = max(hh / float(sh), hw / float(sw))
        if area >= 80 and hh / float(sh) < 0.58 and hw / float(sw) < 0.58 and max(h, w) > 512:
            sx_img, sy_img = w / float(sw), h / float(sh)
            pad_x = max(48, int(round(0.65 * hw * sx_img)))
            pad_top = max(48, int(round(0.50 * hh * sy_img)))
            pad_bot = max(64, int(round(0.85 * hh * sy_img)))
            cx0 = max(0, int(round(hx0 * sx_img)) - pad_x)
            cy0 = max(0, int(round(hy0 * sy_img)) - pad_top)
            cx1 = min(w, int(round((hx0 + hw) * sx_img)) + pad_x)
            cy1 = min(h, int(round((hy0 + hh) * sy_img)) + pad_bot)
            cw_r, ch_r = cx1 - cx0, cy1 - cy0
            if cw_r >= 128 and ch_r >= 128 and (cw_r < int(0.88 * w) or ch_r < int(0.88 * h)):
                crop = image_rgb[cy0:cy1, cx0:cx1]
                if max(ch_r, cw_r) > 512:
                    sc_c = 512.0 / float(max(ch_r, cw_r))
                    crop_seg = cv2.resize(crop, (max(1, int(round(cw_r * sc_c))), max(1, int(round(ch_r * sc_c)))), interpolation=cv2.INTER_AREA)
                else:
                    crop_seg = np.ascontiguousarray(crop)
                mp_crop = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_seg)
                with _SEGMENTER_LOCK:
                    res_c = seg.segment(mp_crop)
                cat_c = np.squeeze(res_c.category_mask.numpy_view())
                sx0, sy0 = max(0, int(round(cx0 * sw / float(w)))), max(0, int(round(cy0 * sh / float(h))))
                sx1, sy1 = min(sw, int(round(cx1 * sw / float(w)))), min(sh, int(round(cy1 * sh / float(h))))
                if sx1 > sx0 and sy1 > sy0:
                    cat_c_sw = cv2.resize(cat_c, (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_NEAREST)
                    if int((cat_c_sw == 3).sum()) >= 30:
                        cat_sw[sy0:sy1, sx0:sx1] = cat_c_sw

    # Kategoriler: 0=arka plan, 1=saç, 2=vücut teni, 3=yüz teni, 4=kıyafet, 5=diğer
    if exclude_hair_from_skin:
        person = ((cat_sw == 2) | (cat_sw == 3)).astype(np.uint8) * 255
    else:
        person = ((cat_sw == 1) | (cat_sw == 2) | (cat_sw == 3)).astype(np.uint8) * 255
    hair = (cat_sw == 1).astype(np.uint8) * 255

    hair_color: np.ndarray | None = None
    hair_cat = cat_sw == 1
    if np.count_nonzero(hair_cat) >= 150:
        hair_color = np.median(seg_rgb[hair_cat], axis=0).astype(np.float32)

    if erode_px > 0:
        head_scale = min(1.0, max(0.5, head_frac / 0.45))
        er_s = max(1, int(round(erode_px * head_scale * (max(sh, sw) / float(max(h, w))))))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er_s * 2 + 1, er_s * 2 + 1))
        person = cv2.erode(person, kernel, iterations=1)
        # Kıyafet (yaka) ve arka plan sınırından geri çek ki yaka kenarı boyna taşmasın
        non_bg_clothes = ((cat_sw != 0) & (cat_sw != 4) & (cat_sw != 5)).astype(np.uint8) * 255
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
    ear_mask: np.ndarray | None = None,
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
        hairline_curve = 0.084 - 1.15 * (pv_all[:, 0] ** 2) - 0.16 * np.clip(0.010 - pv_all[:, 2], 0.0, 0.08)
        if view.hair_mask is not None:
            h_vis = _bilinear_sample(view.hair_mask, u_vis, v_vis, cv2.BORDER_CONSTANT, 0.0)
            h_clamped = np.clip(h_vis, 0.0, 1.0)
            # Çekirdek içindeki kaş/sakal/faulü koru; üst saç/arka kafa ve kulak içine saç sızmasına yumuşak geçiş yap
            fc_y = np.clip((hairline_curve - pv_all[:, 1]) / 0.022 + 0.5, 0.0, 1.0) * np.clip(
                (pv_all[:, 1] - (-0.112)) / 0.018 + 0.5, 0.0, 1.0
            )
            fc_z = np.clip((pv_all[:, 2] - (-0.074)) / 0.024 + 0.5, 0.0, 1.0)
            face_core_w = fc_y * fc_z
            if ear_mask is not None:
                face_core_w = face_core_w * (1.0 - np.clip((ear_mask[vis_idx] - 0.35) / 0.55, 0.0, 1.0))
            m_keep = np.maximum(m_vis, np.clip(m_vis + h_vis, 0.0, 1.0))
            m_drop = m_vis * (1.0 - h_clamped)
            m_vis = m_drop + face_core_w * (m_keep - m_drop)
        w_vis *= m_vis

    # Alt boyun / yaka çizgisinde sürekli z-rampalı yumuşak sönümleme (basamak/zikzak ve ense kolyesi yok)
    pv_neck = pos[vis_idx]
    submental_drop = (
        0.015
        * np.clip((pv_neck[:, 2] - (-0.010)) / 0.020, 0.0, 1.0)
        * np.clip((0.058 - np.abs(pv_neck[:, 0])) / 0.016, 0.0, 1.0)
    )
    neck_low = -0.120 - submental_drop + 0.036 * np.clip((-0.005 - pv_neck[:, 2]) / 0.050, 0.0, 1.0)
    neck_fade = np.clip((pv_neck[:, 1] - neck_low) / 0.022, 0.0, 1.0)
    if view.pitch_deg > 12.0:
        grazing_chin = 1.0
    else:
        chin_or_neck = (pv_neck[:, 1] < -0.102) | ((pv_neck[:, 1] < -0.070) & (nrm[vis_idx, 1] < -0.22))
        grazing_chin = np.where(
            chin_or_neck,
            np.clip((ndotv[vis_idx] - 0.22) / 0.20, 0.0, 1.0),
            1.0,
        )
    # 90° profil fotoğrafları kaş/göz/burun önü bölgesinde çift kenar yapmasın: yalnız yanak/kulak/faul için kullan
    if abs(float(view.yaw_deg)) >= 68.0:
        lat_x = np.clip((np.abs(pv_neck[:, 0]) - 0.058) / 0.020, 0.0, 1.0)
        lat_z = np.clip((-0.010 - pv_neck[:, 2]) / 0.022, 0.0, 1.0)
        prof_lat = np.maximum(lat_x, lat_z)
        front_box = (pv_neck[:, 1] > -0.065) & (pv_neck[:, 2] > -0.032)
        prof_gate = np.where(front_box, prof_lat, 1.0)
    else:
        prof_gate = 1.0
    w_vis *= neck_fade * grazing_chin * prof_gate * float(view.quality_weight)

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


def _view_yaw_pitch(R: np.ndarray) -> tuple[float, float]:
    """Kamera dönüş matrisinden başın yatay (yaw) ve dikey (pitch) açısını derece olarak hesaplar."""
    n = np.asarray(R, dtype=np.float64) @ np.array([0.0, 0.0, 1.0])
    yaw = float(np.degrees(np.arctan2(n[0], -n[2])))
    pitch = float(np.degrees(np.arcsin(np.clip(-n[1], -1.0, 1.0))))
    return yaw, pitch


def _select_best_front_idx(views: list[CameraView]) -> int:
    """Pozlama eşitlemesi ve göz küreleri için en net, en düz ön görünüm indeksini seçer."""
    front_indices = [i for i, v in enumerate(views) if v.is_front]
    if not front_indices:
        return min(
            range(len(views)),
            key=lambda i: abs(float(views[i].yaw_deg)) + 1.5 * abs(float(views[i].pitch_deg)),
        )
    return max(
        front_indices,
        key=lambda i: float(views[i].quality_weight) / (
            1.0 + abs(float(views[i].yaw_deg)) / 10.0 + 1.5 * abs(float(views[i].pitch_deg)) / 10.0
        ),
    )


def _match_exposure_to_front(
    view_colors: list[np.ndarray],
    view_weights: list[np.ndarray],
    front_idx: int,
    views: list[CameraView] | None = None,
) -> list[np.ndarray]:
    """Kademeli açı sırasıyla (0° → ±45° → ±90°) kanal kazancını referansa eşitler."""
    n = len(view_colors)
    matched = [c.copy() for c in view_colors]
    ref_num = view_colors[front_idx] * view_weights[front_idx][:, None]
    ref_w = view_weights[front_idx].copy()

    order = [i for i in range(n) if i != front_idx]
    if views is not None:
        order.sort(key=lambda i: abs(float(views[i].yaw_deg)))

    for idx in order:
        c = view_colors[idx]
        w = view_weights[idx]
        has_ref = ref_w > 0.05
        overlap = has_ref & (w > 0.05)
        if np.count_nonzero(overlap) >= 500:
            ref_ov = ref_num[overlap] / np.clip(ref_w[overlap, None], 1e-4, None)
            ref_mean = np.median(ref_ov, axis=0)
            cur_mean = np.median(c[overlap], axis=0)
            gain = np.clip(ref_mean / np.clip(cur_mean, 10.0, 255.0), 0.65, 1.48)
            adj = np.clip(c * gain[None, :], 0.0, 255.0)
        else:
            adj = c
        matched[idx] = adj
        ref_num = ref_num + adj * w[:, None]
        ref_w = ref_w + w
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


def _compute_smooth_scalp_weights(
    pos: np.ndarray,
    ear_mask: np.ndarray | None = None,
) -> np.ndarray:
    """3D uzayda UV dikişsiz, kulak kepçesini tamamen koruyan pürüzsüz saçlı deri ağırlığı [0, 1] üretir."""
    x = pos[:, 0]
    y = pos[:, 1]
    z = pos[:, 2]

    # Alın üstü + şakaklarda gerçek saç çizgisiyle uyumlu yumuşak saçlı deri geçişi
    hairline_y = 0.082 - 1.15 * (x ** 2) - 0.16 * np.clip(0.010 - z, 0.0, 0.08)
    top_t = np.clip((y - hairline_y) / 0.032 + 0.5, 0.0, 1.0)

    # Kafa arkası (kulak arkası -> ense): alt enseye doğru kavisle daralarak yumuşak biter (köşe flap yapmaz)
    back_z_thresh = -0.058 + 0.18 * np.clip(-0.032 - y, 0.0, 0.055)
    back_t = np.clip((back_z_thresh - z) / 0.026 + 0.5, 0.0, 1.0)
    nape_line = -0.066 + 0.020 * np.clip(1.0 - (np.abs(x) / 0.065), 0.0, 1.0)
    nape_t = np.clip((y - nape_line) / 0.030 + 0.5, 0.0, 1.0)
    back_weight = back_t * nape_t

    scalp_w = np.maximum(top_t, back_weight)

    # FLAME kulak UV maskesiyle (tırtıksız) tüm kulak kepçesini saç boyasından koru
    if ear_mask is not None:
        scalp_w = scalp_w * (1.0 - np.clip(ear_mask, 0.0, 1.0))
    else:
        ear_dx = (np.abs(x) - 0.078) / 0.024
        ear_dy = (y - 0.004) / 0.042
        z_rel = z - (-0.048)
        ear_dz = z_rel / np.where(z_rel >= 0.0, 0.032, 0.024)
        ear_dist2 = ear_dx ** 2 + ear_dy ** 2 + ear_dz ** 2
        ear_el = np.clip((ear_dist2 - 1.05) / 0.65, 0.0, 1.0)
        scalp_w = scalp_w * np.where(ear_dist2 < 1.8, ear_el, 1.0)
    return np.clip(scalp_w, 0.0, 1.0).astype(np.float32)


def _synthesize_scalp_texture(pos: np.ndarray, base_color: np.ndarray) -> np.ndarray:
    """3D kafa koordinatları üzerinden tepe kutbu çizgisiz, doğal gölgeli kısa saç (buzzcut) dokusu üretir."""
    x = pos[:, 0]
    y = pos[:, 1]
    z = pos[:, 2]

    # Üst tepe aydınlık, ense altı hafif yumuşak ortam gölgeli (alın üstünde koyu bant yapmaz)
    crown_shade = np.clip(0.92 + 0.12 * ((y - (-0.06)) / 0.20), 0.90, 1.05)
    # Tepe kutbunda çizgi toplamayan 3D uzaysal mikro doku (farklı eksenli çoklu frekanslar)
    grain = (
        0.45 * np.sin(x * 380.0 + z * 210.0 + 0.5 * np.sin(y * 190.0))
        + 0.35 * np.cos(z * 430.0 - x * 260.0 + 0.4 * np.cos(y * 230.0))
        + 0.20 * np.sin((x - z) * 610.0 + y * 520.0)
    )
    mod = crown_shade * (1.0 + 0.032 * grain)
    return np.clip(base_color[None, :] * mod[:, None] + 1.5 * grain[:, None], 0.0, 255.0).astype(np.float32)


def _solve_harmonic_roi(img_roi: np.ndarray, known_roi: np.ndarray) -> np.ndarray:
    """Bölgesel çene altı deliğinde S-0 sınır sürekliliği sağlayan 6 katmanlı harmonik çözücü."""
    levels_img = [img_roi.astype(np.float32)]
    levels_msk = [known_roi.astype(bool)]
    cur_i, cur_m = levels_img[0], levels_msk[0]
    for _ in range(5):
        nh, nw = max(4, cur_i.shape[0] // 2), max(4, cur_i.shape[1] // 2)
        num = cv2.resize(np.where(cur_m[:, :, None], cur_i, 0.0), (nw, nh), interpolation=cv2.INTER_AREA)
        den = cv2.resize(cur_m.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
        nxt_m = den > 0.25
        nxt_i = np.zeros((nh, nw, 3), dtype=np.float32)
        nxt_i[nxt_m] = num[nxt_m] / den[nxt_m, None]
        fill_c = np.median(nxt_i[nxt_m], axis=0) if np.any(nxt_m) else np.array([120.0, 90.0, 75.0], dtype=np.float32)
        nxt_i[~nxt_m] = fill_c
        levels_img.append(nxt_i)
        levels_msk.append(nxt_m)
        cur_i, cur_m = nxt_i, nxt_m

    iters_per_lvl = [18, 30, 50, 80, 120, 160]
    if _HAS_CUDA and _torch is not None and _F is not None:
        dev = _torch.device("cuda")
        with _torch.inference_mode():
            k4_t = _torch.tensor(
                [[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]],
                device=dev,
                dtype=_torch.float32,
            ).view(1, 1, 3, 3).expand(3, 1, 3, 3).contiguous()
            cur_t = _torch.from_numpy(np.ascontiguousarray(levels_img[-1])).to(dev).permute(2, 0, 1).unsqueeze(0)
            for lvl in range(len(levels_img) - 1, -1, -1):
                ref_np = levels_img[lvl]
                msk_np = levels_msk[lvl]
                if lvl < len(levels_img) - 1:
                    cur_t = _F.interpolate(cur_t, size=ref_np.shape[:2], mode="bilinear", align_corners=False)
                ref_t = _torch.from_numpy(np.ascontiguousarray(ref_np)).to(dev).permute(2, 0, 1).unsqueeze(0)
                msk_t = _torch.from_numpy(np.ascontiguousarray(msk_np)).to(dev).view(1, 1, ref_np.shape[0], ref_np.shape[1])
                cur_t = _torch.where(msk_t, ref_t, cur_t)
                if bool(_torch.all(msk_t).item()):
                    continue
                n_it = iters_per_lvl[min(lvl, len(iters_per_lvl) - 1)]
                for _ in range(n_it):
                    nxt_t = _F.conv2d(_F.pad(cur_t, (1, 1, 1, 1), mode="replicate"), k4_t, groups=3)
                    cur_t = _torch.where(msk_t, ref_t, nxt_t)
            return _torch.clamp(cur_t[0].permute(1, 2, 0), 0.0, 255.0).cpu().numpy()

    k4 = np.array([[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float32)
    cur = levels_img[-1].copy()
    for lvl in range(len(levels_img) - 1, -1, -1):
        ref = levels_img[lvl]
        msk = levels_msk[lvl]
        if lvl < len(levels_img) - 1:
            cur = cv2.resize(cur, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_LINEAR)
        cur[msk] = ref[msk]
        unk = ~msk
        if not np.any(unk):
            continue
        n_it = iters_per_lvl[min(lvl, len(iters_per_lvl) - 1)]
        for _ in range(n_it):
            nxt = cv2.filter2D(cur, -1, k4, borderType=cv2.BORDER_REPLICATE)
            cur[unk] = nxt[unk]
    return np.clip(cur, 0.0, 255.0)


def _synthesize_chin_hf_patches(
    hf_src: np.ndarray,
    low_src: np.ndarray,
    harm_low: np.ndarray,
    donor_mask: np.ndarray,
    fill_mask: np.ndarray,
    patch_size: int = 44,
    stride: int = 20,
    uv_scale: float = 1.0,
) -> np.ndarray:
    """Eğme/izbara oluşmadan aynalı Hann pencereli sert çene dokusu (sakal/gözenek) aktarımı."""
    rh, rw = hf_src.shape[:2]
    half = patch_size // 2
    if half < 2 or rh <= patch_size or rw <= patch_size:
        return np.zeros_like(hf_src)

    don_f = donor_mask.astype(np.float32)
    cov = cv2.boxFilter(don_f, -1, (patch_size, patch_size), normalize=True, borderType=cv2.BORDER_CONSTANT)

    hf_abs = np.max(np.abs(hf_src), axis=2) * don_f
    hf_max_local = cv2.dilate(hf_abs, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (patch_size, patch_size)))
    hf_sq_mean = cv2.boxFilter(hf_abs * hf_abs, -1, (patch_size, patch_size), normalize=True, borderType=cv2.BORDER_CONSTANT)
    hf_rms_local = np.sqrt(np.maximum(hf_sq_mean, 0.0))

    cand_step = max(2, int(round(6.0 * uv_scale)))
    cand_ys = np.arange(half, rh - half, cand_step, dtype=np.int32)
    cand_xs = np.arange(half, rw - half, cand_step, dtype=np.int32)
    if len(cand_ys) == 0 or len(cand_xs) == 0:
        return np.zeros_like(hf_src)
    cy_grid, cx_grid = np.meshgrid(cand_ys, cand_xs, indexing="ij")
    cy_all = cy_grid.ravel()
    cx_all = cx_grid.ravel()

    ratio_ok = hf_max_local[cy_all, cx_all] <= 4.8 * np.maximum(hf_rms_local[cy_all, cx_all], 5.0)
    valid_c = (cov[cy_all, cx_all] >= 0.94) & ratio_ok
    if np.count_nonzero(valid_c) < 12:
        valid_c = cov[cy_all, cx_all] >= 0.85
    if np.count_nonzero(valid_c) < 4:
        valid_c = cov[cy_all, cx_all] >= 0.45
    cy_c = cy_all[valid_c]
    cx_c = cx_all[valid_c]
    if len(cy_c) == 0:
        return np.zeros_like(hf_src)

    cand_col = low_src[cy_c, cx_c]
    u1d = np.sin(np.pi * (np.arange(patch_size, dtype=np.float32) + 0.5) / float(patch_size))
    win2d = (u1d[:, None] * u1d[None, :]).astype(np.float32)

    out_hf = np.zeros_like(hf_src, dtype=np.float32)
    out_w2 = np.zeros((rh, rw), dtype=np.float32)

    jitter = max(1, int(round(5.0 * uv_scale)))
    edge_pad = max(1, jitter + 1)
    ys_base = list(range(-half + edge_pad, rh - edge_pad, max(2, stride)))
    xs_base = list(range(-half + edge_pad, rw - edge_pad, max(2, stride)))
    used_counts = np.zeros(len(cy_c), dtype=np.int32)
    rng = np.random.default_rng(107)

    for ty_b in ys_base:
        for tx_b in xs_base:
            ty0 = int(ty_b + rng.integers(-jitter, jitter + 1))
            tx0 = int(tx_b + rng.integers(-jitter, jitter + 1))
            ty1 = ty0 + patch_size
            tx1 = tx0 + patch_size
            oy0, oy1 = max(0, ty0), min(rh, ty1)
            ox0, ox1 = max(0, tx0), min(rw, tx1)
            if oy1 <= oy0 or ox1 <= ox0:
                continue
            if not np.any(fill_mask[oy0:oy1, ox0:ox1]):
                continue

            py_c = int(np.clip((oy0 + oy1) // 2, 0, rh - 1))
            px_c = int(np.clip((ox0 + ox1) // 2, 0, rw - 1))
            tgt_col = harm_low[py_c, px_c]

            d_col = np.linalg.norm(cand_col - tgt_col[None, :], axis=1)
            d_spa = np.hypot(cy_c - py_c, cx_c - px_c)
            score = d_col * 4.5 + (d_spa / max(uv_scale, 0.25)) * 0.25 + used_counts * 10.0
            k_top = min(6, len(cy_c))
            top_idx = np.argpartition(score, k_top - 1)[:k_top]
            best_idx = int(rng.choice(top_idx))
            used_counts[best_idx] += 1
            sy_c, sx_c = int(cy_c[best_idx]), int(cx_c[best_idx])
            sy0_d, sx0_d = sy_c - half, sx_c - half

            patch_full = hf_src[sy0_d:sy0_d + patch_size, sx0_d:sx0_d + patch_size]
            if rng.random() < 0.5:
                patch_full = patch_full[:, ::-1]

            wy0, wy1 = oy0 - ty0, oy1 - ty0
            wx0, wx1 = ox0 - tx0, ox1 - tx0
            patch_hf = patch_full[wy0:wy1, wx0:wx1]
            w_sub = win2d[wy0:wy1, wx0:wx1]
            out_hf[oy0:oy1, ox0:ox1] += patch_hf * w_sub[:, :, None]
            out_w2[oy0:oy1, ox0:ox1] += w_sub * w_sub

    valid_w = out_w2 > 1e-4
    out_hf[valid_w] /= np.sqrt(out_w2[valid_w, None])
    return out_hf


def _fill_unseen_and_dilate(
    tex: np.ndarray,
    seen_mask: np.ndarray,
    uv_island_mask: np.ndarray,
    pos: np.ndarray,
    rc: UVRasterCache,
    hair_color_rgb: np.ndarray | None = None,
    buzzcut_scalp: bool = True,
    dilate_px: int = 8,
    ear_mask: np.ndarray | None = None,
    eyelid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Görülmeyen alanları temiz kenarla doldurur, boyun/çene-altı dikişini eşitler, saçlı deriyi gölgeler ve 8 px genişletir."""
    h_uv, w_uv = tex.shape[:2]
    uv_scale = max(0.25, float(h_uv) / 2048.0)

    # Görünürlük/yaka/çene-altı sınırındaki karanlık/arka-plan saçaklarını elips çekirdekle temizle
    el3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    el5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    rim_k = max(3, int(round(11.0 * uv_scale)) | 1)
    el_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim_k, rim_k))

    clean_face = (cv2.erode(seen_mask.astype(np.uint8), el3, iterations=1) > 0) & uv_island_mask
    clean_neck = (cv2.erode(seen_mask.astype(np.uint8), el5, iterations=1) > 0) & uv_island_mask
    clean_rim = (cv2.erode(seen_mask.astype(np.uint8), el_rim, iterations=1) > 0) & uv_island_mask
    is_lower_tex = pos[:, 1] < -0.105
    is_chin_rim = (pos[:, 1] < -0.076) & (pos[:, 1] >= -0.115) & (pos[:, 2] > 0.002) & (np.abs(pos[:, 0]) < 0.056)
    clean_known = clean_face.copy()
    clean_known[rc.py[is_lower_tex], rc.px[is_lower_tex]] = clean_neck[rc.py[is_lower_tex], rc.px[is_lower_tex]]
    clean_known[rc.py[is_chin_rim], rc.px[is_chin_rim]] = clean_rim[rc.py[is_chin_rim], rc.px[is_chin_rim]]

    # Çene altı sınırındaki aşırı koyu gölge bandı veya sakal arkasından sızan parlak duvar saçaklarını buda
    raw_lum = 0.299 * tex[:, :, 0] + 0.587 * tex[:, :, 1] + 0.114 * tex[:, :, 2]
    blur_lum = cv2.GaussianBlur(raw_lum, (0, 0), sigmaX=max(1.0, 2.5 * uv_scale), sigmaY=max(1.0, 2.5 * uv_scale))
    chin_over_sel = clean_known[rc.py, rc.px] & (pos[:, 1] >= -0.100) & (pos[:, 1] <= -0.080) & (np.abs(pos[:, 0]) < 0.054) & (pos[:, 2] > 0.004)
    if np.count_nonzero(chin_over_sel) >= 150:
        med_over = float(np.median(raw_lum[rc.py[chin_over_sel], rc.px[chin_over_sel]]))
        d_from_hole = cv2.distanceTransform(clean_known.astype(np.uint8), cv2.DIST_L2, 5)
        rim_tex = clean_known[rc.py, rc.px] & is_chin_rim & (d_from_hole[rc.py, rc.px] <= 20.0 * uv_scale)
        if np.any(rim_tex):
            rim_lum = raw_lum[rc.py[rim_tex], rc.px[rim_tex]]
            rim_blur = blur_lum[rc.py[rim_tex], rc.px[rim_tex]]
            bad_dark = rim_blur < max(36.0, 0.56 * med_over)
            bad_bright = (med_over < 100.0) & (rim_lum > max(96.0, 1.32 * med_over))
            bad_rim = bad_dark | bad_bright
            if np.any(bad_rim):
                bad_mask = np.zeros((h_uv, w_uv), dtype=bool)
                bad_mask[rc.py[rim_tex][bad_rim], rc.px[rim_tex][bad_rim]] = True
                bad_mask = cv2.dilate(bad_mask.astype(np.uint8), el5, iterations=1) > 0
                clean_known[bad_mask] = False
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

    # Tam çözünürlükte mesafe dönüşümü (doku sınırında yumuşak geçiş için)
    unseen_u8 = (~clean_known).astype(np.uint8)
    dist_full = np.minimum(cv2.distanceTransform(unseen_u8, cv2.DIST_L2, 5), 400.0)

    # Çene altındaki görülmemiş alanda harmonik ton devamlılığı + aynalı yama dokusu sentezi
    submental_drop = (
        0.010
        * np.clip((pos[:, 2] - (-0.008)) / 0.020, 0.0, 1.0)
        * np.clip((0.058 - np.abs(pos[:, 0])) / 0.016, 0.0, 1.0)
    )
    neck_low_pos = -0.120 - submental_drop + 0.036 * np.clip((-0.005 - pos[:, 2]) / 0.050, 0.0, 1.0)

    chin_roi_tex = (pos[:, 1] >= -0.118) & (pos[:, 1] < -0.068) & (pos[:, 2] > -0.012) & (np.abs(pos[:, 0]) < 0.068)
    chin_unseen = (
        (~clean_known[rc.py, rc.px])
        & (pos[:, 1] >= -0.116)
        & (pos[:, 1] < -0.068)
        & (pos[:, 2] > -0.012)
        & (np.abs(pos[:, 0]) < 0.060)
    )
    if ear_mask is not None:
        chin_unseen = chin_unseen & (ear_mask < 0.30)

    if np.any(chin_unseen) and np.any(chin_roi_tex):
        py_all, px_all = rc.py[chin_roi_tex], rc.px[chin_roi_tex]
        py_f, px_f = rc.py[chin_unseen], rc.px[chin_unseen]
        pad_roi = max(16, int(round(60.0 * uv_scale)))
        ry0 = max(0, int(py_all.min()) - pad_roi)
        ry1 = min(h_uv, int(py_all.max()) + pad_roi)
        rx0 = max(0, int(px_all.min()) - pad_roi)
        rx1 = min(w_uv, int(px_all.max()) + pad_roi)

        fill_mask_roi = np.zeros((h_uv, w_uv), dtype=bool)
        fill_mask_roi[py_f, px_f] = True
        fill_roi = fill_mask_roi[ry0:ry1, rx0:rx1]

        y3d_map = np.full((h_uv, w_uv), -0.08, dtype=np.float32)
        y3d_map[rc.py, rc.px] = pos[:, 1]
        y3d_roi = y3d_map[ry0:ry1, rx0:rx1]

        known_harm = clean_known[ry0:ry1, rx0:rx1]
        known_upper = known_harm & (y3d_roi >= -0.103)
        if np.count_nonzero(known_upper) < max(80, int(500 * uv_scale * uv_scale)):
            known_upper = known_harm

        img_roi = out[ry0:ry1, rx0:rx1].copy()
        harm_raw_full = _solve_harmonic_roi(img_roi, known_harm)
        harm_raw_up = _solve_harmonic_roi(img_roi, known_upper)

        sig_low = max(2.0, 7.0 * uv_scale)
        k_f = known_harm.astype(np.float32)
        den = np.maximum(cv2.GaussianBlur(k_f, (0, 0), sigmaX=sig_low, sigmaY=sig_low), 1e-4)
        low_known = cv2.GaussianBlur(img_roi * k_f[:, :, None], (0, 0), sigmaX=sig_low, sigmaY=sig_low) / den[:, :, None]

        harm_low_full = _solve_harmonic_roi(low_known, known_harm)
        harm_low_up = _solve_harmonic_roi(low_known, known_upper)

        t_jaw = np.clip((-0.101 - y3d_roi) / 0.008, 0.0, 1.0)
        t_jaw = t_jaw * t_jaw * (3.0 - 2.0 * t_jaw)
        harm_raw = harm_raw_up * (1.0 - t_jaw[:, :, None]) + harm_raw_full * t_jaw[:, :, None]
        harm_low = harm_low_up * (1.0 - t_jaw[:, :, None]) + harm_low_full * t_jaw[:, :, None]

        hf_src = (img_roi - low_known) * k_f[:, :, None]
        donor_tex = (
            seen_texels
            & (pos[:, 1] >= -0.108)
            & (pos[:, 1] < -0.077)
            & (pos[:, 2] > -0.008)
            & (np.abs(pos[:, 0]) < 0.068)
        )
        don_roi = np.zeros((h_uv, w_uv), dtype=bool)
        don_roi[rc.py[donor_tex], rc.px[donor_tex]] = True
        don_sub = cv2.erode(don_roi[ry0:ry1, rx0:rx1].astype(np.uint8), el3, iterations=1) > 0
        patch_sz = max(12, int(round(44.0 * uv_scale)) & ~1)
        patch_st = max(6, int(round(20.0 * uv_scale)))
        if np.count_nonzero(don_sub) >= max(60, int(300 * uv_scale * uv_scale)):
            hf_synth = _synthesize_chin_hf_patches(
                hf_src, low_known, harm_low, don_sub, fill_roi,
                patch_size=patch_sz, stride=patch_st, uv_scale=uv_scale,
            )
        else:
            hf_synth = np.zeros_like(img_roi)

        d_hole = cv2.distanceTransform((~known_harm).astype(np.uint8), cv2.DIST_L2, 5)[py_f - ry0, px_f - rx0]
        t_fe = np.clip(d_hole / max(3.0, 12.0 * uv_scale), 0.0, 1.0)
        fade_in = t_fe * t_fe * (3.0 - 2.0 * t_fe)

        lifted = (
            harm_raw[py_f - ry0, px_f - rx0] * (1.0 - fade_in[:, None])
            + harm_low[py_f - ry0, px_f - rx0] * fade_in[:, None]
        )
        detail = hf_synth[py_f - ry0, px_f - rx0] * (fade_in * 1.10)[:, None]
        out[py_f, px_f] = np.clip(lifted + detail, 0.0, 255.0)

    # Sakal kıllarını koruyup sadece çıplak alt boğazdaki tek açılı parlama bantlarını yumuşat
    neck_lum_ref = float(0.299 * neck_skin_color[0] + 0.587 * neck_skin_color[1] + 0.114 * neck_skin_color[2])
    throat_bare = (pos[:, 1] < -0.101) & (pos[:, 2] > -0.025) & (np.abs(pos[:, 0]) < 0.058)
    if np.any(throat_bare):
        tb_col = out[rc.py[throat_bare], rc.px[throat_bare]]
        tb_lum = 0.299 * tb_col[:, 0] + 0.587 * tb_col[:, 1] + 0.114 * tb_col[:, 2]
        is_bare_skin = np.clip((tb_lum - 0.80 * neck_lum_ref) / max(0.20 * neck_lum_ref, 8.0), 0.0, 1.0)
        t_tb = np.clip((-0.101 - pos[throat_bare, 1]) / 0.015, 0.0, 1.0)
        t_tb = (t_tb * t_tb * (3.0 - 2.0 * t_tb)) * is_bare_skin
        out[rc.py[throat_bare], rc.px[throat_bare]] = tb_col * (1.0 - t_tb[:, None]) + neck_skin_color[None, :] * t_tb[:, None]

    # Görülmemiş üst/arka kulak kenarlarına şakak saçının koyu inpaint sızmasını tırtıksız UV kulak maskesiyle temizle.
    if ear_mask is not None:
        ear_skin_sel = seen_texels & (ear_mask >= 0.55)
        ear_skin_color = neck_skin_color
        if np.count_nonzero(ear_skin_sel) > 80:
            ear_samples = out[rc.py[ear_skin_sel], rc.px[ear_skin_sel]]
            e_lum = 0.299 * ear_samples[:, 0] + 0.587 * ear_samples[:, 1] + 0.114 * ear_samples[:, 2]
            med_el = float(np.median(e_lum))
            bright_ear = ear_samples[e_lum >= 0.70 * med_el]
            if len(bright_ear) > 30:
                ear_skin_color = np.median(bright_ear, axis=0).astype(np.float32)
        ear_unseen = (~clean_known[rc.py, rc.px]) & (ear_mask > 0.35)
        if np.any(ear_unseen):
            cur_ear = out[rc.py[ear_unseen], rc.px[ear_unseen]]
            cur_lum = 0.299 * cur_ear[:, 0] + 0.587 * cur_ear[:, 1] + 0.114 * cur_ear[:, 2]
            ear_ref_lum = float(0.299 * ear_skin_color[0] + 0.587 * ear_skin_color[1] + 0.114 * ear_skin_color[2])
            dark_bleed = np.clip((0.78 * ear_ref_lum - cur_lum) / max(0.35 * ear_ref_lum, 10.0), 0.0, 1.0)
            shape_w = np.clip((ear_mask[ear_unseen] - 0.35) / 0.55, 0.0, 1.0)
            ear_t = np.clip(dark_bleed * shape_w, 0.0, 1.0)[:, None]
            out[rc.py[ear_unseen], rc.px[ear_unseen]] = cur_ear * (1.0 - ear_t) + ear_skin_color[None, :] * ear_t

    # Alt boyundaki görülen + görülmeyen tüm texel'leri sürekli z-rampasıyla yumuşakça ortak boyun tenine geçir
    # (boğazda kare kesim kutusu ve yan boyunda L-basamak oluşmaz; çene/sakal hattı -0.096 üstünde korunur)
    neck_top_pos = neck_low_pos + 0.024
    neck_zone = pos[:, 1] < neck_top_pos
    if np.any(neck_zone):
        raw_t = np.clip((neck_top_pos[neck_zone] - pos[neck_zone, 1]) / 0.022, 0.0, 1.0)
        # smoothstep eğrisi + üst sınırda 0'dan başlayan y_gate ile çene-altı keskin sınırı önle
        y_fade = raw_t * raw_t * (3.0 - 2.0 * raw_t)
        y_gate = np.clip((neck_top_pos[neck_zone] - pos[neck_zone, 1]) / 0.010, 0.0, 1.0)
        unseen_zone = ~clean_known[rc.py[neck_zone], rc.px[neck_zone]]
        d_px = dist_full[rc.py[neck_zone], rc.px[neck_zone]]
        d_fade = np.clip((d_px - 6.0) / 22.0, 0.0, 1.0)
        blend_t = np.where(unseen_zone, np.maximum(y_fade, d_fade * y_gate), y_fade)[:, None]
        cur_col = out[rc.py[neck_zone], rc.px[neck_zone]]
        out[rc.py[neck_zone], rc.px[neck_zone]] = cur_col * (1.0 - blend_t) + neck_skin_color[None, :] * blend_t

    # Göz kapağı kenarında nötr/kamera açısı farkından taşan beyaz göz akı (sclera) piksellerini yerel kapak tenine yumuşat
    if eyelid_mask is not None and np.any(eyelid_mask):
        dist_hole = cv2.distanceTransform(uv_island_mask.astype(np.uint8), cv2.DIST_L2, 3)
        d_hole_tex = dist_hole[rc.py, rc.px]
        for side_mask in (pos[:, 0] >= 0.0, pos[:, 0] < 0.0):
            ref_skin_sel = seen_texels & eyelid_mask & side_mask & (d_hole_tex >= 8.0) & (d_hole_tex <= 24.0)
            if np.count_nonzero(ref_skin_sel) <= 40:
                continue
            ref_px = out[rc.py[ref_skin_sel], rc.px[ref_skin_sel]]
            ref_lum = 0.299 * ref_px[:, 0] + 0.587 * ref_px[:, 1] + 0.114 * ref_px[:, 2]
            med_rl = float(np.median(ref_lum))
            bright_lid = ref_px[ref_lum >= 0.72 * med_rl]
            eye_skin = np.median(bright_lid if len(bright_lid) > 20 else ref_px, axis=0).astype(np.float32)
            skin_lum = float(0.299 * eye_skin[0] + 0.587 * eye_skin[1] + 0.114 * eye_skin[2])
            skin_warm = float(eye_skin[0] - eye_skin[2])

            rim_sel = seen_texels & eyelid_mask & side_mask & (d_hole_tex <= 7.0)
            if np.any(rim_sel):
                cur_rim = out[rc.py[rim_sel], rc.px[rim_sel]]
                c_lum = 0.299 * cur_rim[:, 0] + 0.587 * cur_rim[:, 1] + 0.114 * cur_rim[:, 2]
                c_warm = cur_rim[:, 0] - cur_rim[:, 2]
                is_sclera = (c_lum > 1.07 * skin_lum) & (c_warm < 0.72 * max(skin_warm, 12.0))
                if np.any(is_sclera):
                    t_sc = np.where(is_sclera, np.clip((1.0 - d_hole_tex[rim_sel] / 7.5) * 0.85, 0.0, 0.85), 0.0)[:, None]
                    out[rc.py[rim_sel], rc.px[rim_sel]] = cur_rim * (1.0 - t_sc) + eye_skin[None, :] * t_sc

    if buzzcut_scalp:
        a_tex = _compute_smooth_scalp_weights(pos, ear_mask=ear_mask)
        if hair_color_rgb is not None:
            scalp_color = hair_color_rgb.astype(np.float32)
        else:
            scalp_sel = seen_texels & ((pos[:, 1] > 0.082) | (pos[:, 2] < -0.055))
            if np.count_nonzero(scalp_sel) > 200:
                scalp_color = np.median(out[rc.py[scalp_sel], rc.px[scalp_sel]], axis=0)
            else:
                scalp_color = np.array([62.0, 48.0, 40.0], dtype=np.float32)

        # Şakak/alın sınırında görülen gerçek saç rengiyle sentetik kafa tepesi tonunu harmanla (sert ton bandı oluşmasın)
        neck_ref_lum = float(0.299 * neck_skin_color[0] + 0.587 * neck_skin_color[1] + 0.114 * neck_skin_color[2])
        hair_border = seen_texels & (a_tex >= 0.05) & (a_tex <= 0.70)
        if np.count_nonzero(hair_border) > 120:
            hb_rgb = out[rc.py[hair_border], rc.px[hair_border]]
            hb_lum = 0.299 * hb_rgb[:, 0] + 0.587 * hb_rgb[:, 1] + 0.114 * hb_rgb[:, 2]
            dark_hair = hb_rgb[hb_lum < 0.75 * neck_ref_lum]
            if len(dark_hair) > 80:
                seen_hair_col = np.median(dark_hair, axis=0).astype(np.float32)
                scalp_color = (0.65 * seen_hair_col + 0.35 * scalp_color).astype(np.float32)

        # 3D uzayda sürekli ağırlığı doğrudan kullan (2D UV bulanıklaştırma dikişte zikzak üretmez)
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
    ear_mask: np.ndarray | None = None,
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

        hairline_curve_t = 0.084 - 1.15 * (pos_t[:, 0] ** 2) - 0.16 * _torch.clamp(0.010 - pos_t[:, 2], 0.0, 0.08)
        fc_y_t = _torch.clamp((hairline_curve_t - pos_t[:, 1]) / 0.022 + 0.5, 0.0, 1.0) * _torch.clamp(
            (pos_t[:, 1] - (-0.112)) / 0.018 + 0.5, 0.0, 1.0
        )
        fc_z_t = _torch.clamp((pos_t[:, 2] - (-0.074)) / 0.024 + 0.5, 0.0, 1.0)
        face_core_w_all = fc_y_t * fc_z_t
        if ear_mask is not None:
            ear_t = _torch.from_numpy(ear_mask).to(dev, non_blocking=True)
            face_core_w_all = face_core_w_all * (1.0 - _torch.clamp((ear_t - 0.35) / 0.55, 0.0, 1.0))
        submental_all = (
            0.015
            * _torch.clamp((pos_t[:, 2] - (-0.010)) / 0.020, 0.0, 1.0)
            * _torch.clamp((0.058 - _torch.abs(pos_t[:, 0])) / 0.016, 0.0, 1.0)
        )
        neck_low_all = -0.120 - submental_all + 0.036 * _torch.clamp((-0.005 - pos_t[:, 2]) / 0.050, 0.0, 1.0)
        neck_fade_all = _torch.clamp((pos_t[:, 1] - neck_low_all) / 0.022, 0.0, 1.0)
        prof_lat_all = _torch.maximum(
            _torch.clamp((_torch.abs(pos_t[:, 0]) - 0.058) / 0.020, 0.0, 1.0),
            _torch.clamp((-0.010 - pos_t[:, 2]) / 0.022, 0.0, 1.0),
        )
        front_box_all = (pos_t[:, 1] > -0.065) & (pos_t[:, 2] > -0.032)
        prof_gate_all = _torch.where(front_box_all, prof_lat_all, 1.0)
        center_mask_all = (
            (_torch.abs(pos_t[:, 0]) < 0.055)
            & (pos_t[:, 1] > -0.065)
            & (pos_t[:, 1] < 0.060)
            & (pos_t[:, 2] > 0.020)
        )

        front_idx = _select_best_front_idx(filtered_views)
        per_colors: list[object] = []
        per_weights: list[object] = []

        for v_i, view in enumerate(filtered_views):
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
            if v_i != front_idx:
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
                    h_clamped = _torch.clamp(h_vis, 0.0, 1.0)
                    fc_w = face_core_w_all[vis_idx]
                    m_keep = _torch.maximum(m_vis, _torch.clamp(m_vis + h_vis, 0.0, 1.0))
                    m_drop = m_vis * (1.0 - h_clamped)
                    m_vis = m_drop + fc_w * (m_keep - m_drop)
                w_vis = w_vis * m_vis

            if view.pitch_deg > 12.0:
                grazing_chin = 1.0
            else:
                chin_or_neck = (pos_t[vis_idx, 1] < -0.102) | ((pos_t[vis_idx, 1] < -0.070) & (nrm_t[vis_idx, 1] < -0.22))
                grazing_chin = _torch.where(
                    chin_or_neck,
                    _torch.clamp((ndotv[vis_idx] - 0.22) / 0.20, 0.0, 1.0),
                    1.0,
                )
            w_vis = w_vis * neck_fade_all[vis_idx] * grazing_chin * float(view.quality_weight)
            if abs(float(view.yaw_deg)) >= 68.0:
                w_vis = w_vis * prof_gate_all[vis_idx]

            if v_i == front_idx or view.is_front:
                w_vis = _torch.where(center_mask_all[vis_idx], w_vis * front_center_boost, w_vis)

            c_v[vis_idx] = sampled_rgb
            w_v[vis_idx] = w_vis
            per_colors.append(c_v)
            per_weights.append(w_v)

        if len(filtered_views) > 1:
            # Kademeli açı sırası (0° -> ±45° -> ±90°) + yumuşak yerel UV aydınlatma dengelemesi
            ref_num_tex = per_colors[front_idx] * per_weights[front_idx][:, None]
            ref_w_tex = per_weights[front_idx].clone()
            order = sorted((i for i in range(len(per_colors)) if i != front_idx), key=lambda i: abs(float(filtered_views[i].yaw_deg)))

            for idx in order:
                c_cur = per_colors[idx]
                w_cur = per_weights[idx]
                overlap = (ref_w_tex > 0.05) & (w_cur > 0.05)
                if int(_torch.count_nonzero(overlap).item()) >= 500:
                    ref_ov = ref_num_tex[overlap] / _torch.clamp(ref_w_tex[overlap, None], min=1e-4)
                    ref_mean = _torch.median(ref_ov, dim=0).values
                    cur_mean = _torch.median(c_cur[overlap], dim=0).values
                    gain = _torch.clamp(ref_mean / _torch.clamp(cur_mean, min=10.0, max=255.0), 0.65, 1.48)
                    adj = _torch.clamp(c_cur * gain[None, :], 0.0, 255.0)

                    # Düşük frekanslı bölgesel ışık/gölge dengelemesi (yüz gözeneklerini korur)
                    ov_w = _torch.minimum(ref_w_tex, w_cur) * overlap.float()
                    ref_uv = _torch.zeros((1, 3, texture_size, texture_size), device=dev, dtype=_torch.float32)
                    adj_uv = _torch.zeros((1, 3, texture_size, texture_size), device=dev, dtype=_torch.float32)
                    ov_uv = _torch.zeros((1, 1, texture_size, texture_size), device=dev, dtype=_torch.float32)
                    ref_safe = _torch.zeros_like(c_cur)
                    ref_safe[overlap] = ref_ov
                    ref_uv[0, :, py_t[overlap], px_t[overlap]] = (ref_safe[overlap] * ov_w[overlap, None]).T
                    adj_uv[0, :, py_t[overlap], px_t[overlap]] = (adj[overlap] * ov_w[overlap, None]).T
                    ov_uv[0, 0, py_t[overlap], px_t[overlap]] = ov_w[overlap]

                    stride = max(16, texture_size // 64)
                    ref_ds = _F.avg_pool2d(ref_uv, stride, stride)
                    adj_ds = _F.avg_pool2d(adj_uv, stride, stride)
                    ov_ds = _F.avg_pool2d(ov_uv, stride, stride)
                    has_cell = ov_ds > 0.015
                    local_ratio = _torch.where(
                        has_cell,
                        _torch.clamp(ref_ds / _torch.clamp(adj_ds, min=1e-3), 0.84, 1.18),
                        1.0,
                    )
                    # Seyrek hücrelerde yumuşakça 1.0'a dön (kenar sıçramasın)
                    conf_cell = _torch.clamp(ov_ds / 0.08, 0.0, 1.0)
                    local_ratio = 1.0 + (local_ratio - 1.0) * conf_cell
                    local_full = _F.interpolate(local_ratio, size=(texture_size, texture_size), mode="bilinear", align_corners=False)
                    adj = _torch.clamp(adj * local_full[0, :, py_t, px_t].T, 0.0, 255.0)
                    per_colors[idx] = adj
                else:
                    adj = c_cur
                ref_num_tex = ref_num_tex + adj * w_cur[:, None]
                ref_w_tex = ref_w_tex + w_cur

        w_sum_tex = _torch.zeros((n_tex,), device=dev, dtype=_torch.float32)
        for w_v in per_weights:
            w_sum_tex = w_sum_tex + w_v

        total_w_img = _torch.zeros((texture_size, texture_size), device=dev, dtype=_torch.float32)
        total_w_img[py_t, px_t] = w_sum_tex
        seen_mask_t = total_w_img > 0.015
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
    ear_mask = _build_uv_ear_mask(tpl, rc, pos, texture_size)
    eyelid_mask = _build_uv_eyelid_mask(tpl, rc, eyeball_mask)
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
            ear_mask=ear_mask,
        )
        accel_mode = "cuda"
    else:
        front_idx = _select_best_front_idx(filtered_views)
        for v_i, v in enumerate(filtered_views):
            v_pass = v if v_i == front_idx or not v.is_front else CameraView(
                view_id=v.view_id, image_rgb=v.image_rgb, R=v.R, t=v.t, f=v.f, cx=v.cx, cy=v.cy,
                reproj_error_px=v.reproj_error_px, is_front=False, quality_weight=v.quality_weight,
                yaw_deg=v.yaw_deg, pitch_deg=v.pitch_deg, person_mask=v.person_mask,
                hair_mask=v.hair_mask, hair_color_rgb=v.hair_color_rgb,
            )
            c_v, w_v = _sample_view_colors_and_weights(
                v_pass, pos, nrm, rc_scene, eyeball_mask=eyeball_mask, ear_mask=ear_mask
            )
            per_view_colors.append(c_v)
            per_view_weights.append(w_v)

        if len(filtered_views) > 1:
            per_view_colors = _match_exposure_to_front(per_view_colors, per_view_weights, front_idx, views=filtered_views)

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
        seen_mask = total_w > 0.015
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
        ear_mask=ear_mask,
        eyelid_mask=eyelid_mask,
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
    has_indexed = any(isinstance(c, dict) and ("view_index" in c or "index" in c) for c in cameras)
    for cam in cameras:
        if not isinstance(cam, dict):
            continue
        if cam.get("view_index") == view.index or cam.get("index") == view.index:
            return cam
    if has_indexed:
        return None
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

    yaw_d, pitch_d = _view_yaw_pitch(R)
    is_front = bool(
        cam_dict.get("is_front", view.slot == "front" or (view.yaw is not None and abs(view.yaw) < 15.0))
    ) and abs(pitch_d) < 18.0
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
        yaw_deg=yaw_d,
        pitch_deg=pitch_d,
    )


def _camera_view_from_profile_fit(
    view: View,
    img_rgb: np.ndarray,
    vertices_5023: np.ndarray,
    faces: np.ndarray,
    view_id: str,
    f35: float = 26.0,
) -> CameraView | None:
    """±90° profil fotoğrafları için `silhouette.fit_profile_camera` üzerinden kamera görünümü üretir."""
    try:
        from . import silhouette
    except Exception as exc:
        logging.getLogger("burun.texture").warning("90° profil kamera uyumu başarısız (%s): %s", view_id, exc)
        return None
    if not silhouette.available():
        return None

    anchors_path = ROOT / "assets" / "flame_anchors.json"
    nose_path = ROOT / "assets" / "nose_mask.json"
    if not anchors_path.exists() or not nose_path.exists():
        return None

    try:
        an_raw = json.loads(anchors_path.read_text(encoding="utf-8")).get("anchors", {})
        an = {k: int(v["vertex"]) for k, v in an_raw.items() if isinstance(v, dict) and v.get("vertex") is not None}
        nose_idx = np.asarray(json.loads(nose_path.read_text(encoding="utf-8"))["vertices"], dtype=np.int64)
        face_mask_pkl = ROOT / "assets" / "flame" / "FLAME_masks.pkl"
        if face_mask_pkl.exists():
            import pickle
            m = pickle.load(open(face_mask_pkl, "rb"), encoding="latin1")
            face_idx = np.asarray(m["face"], dtype=np.int64)
        else:
            face_idx = np.flatnonzero((vertices_5023[:, 2] > -0.02) & (vertices_5023[:, 1] > -0.095) & (vertices_5023[:, 1] < 0.08))

        ny, fy = vertices_5023[nose_idx, 1], vertices_5023[face_idx, 1]
        nb = (float(ny.min()), float(ny.max()))
        fb = (float(fy.min()), float(fy.max()))

        h, w = img_rgb.shape[:2]
        k = min(1.0, 1200.0 / float(max(h, w)))
        img_prof = cv2.resize(img_rgb, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA) if k < 1.0 else img_rgb
        obs = silhouette.observe(view_id, img_prof)
        fr = (obs.contour[:, 1] >= obs.face_rows[0]) & (obs.contour[:, 1] <= obs.face_rows[1])
        border = float(obs.border[fr].mean()) if fr.any() else 1.0
        if border > 0.08:
            return None
        prior = (90.0, 10.0) if view.kind == "image" and str(view.slot or "").endswith("90") else None
        pcam = silhouette.fit_profile_camera(
            obs,
            np.asarray(vertices_5023, dtype=np.float64),
            faces,
            nb,
            fb,
            an["pronasale"],
            an["nasion"],
            float(vertices_5023[an["glabella"], 1]),
            f35=f35,
            yaw_prior=prior,
        )
        cam_mm = float(pcam.rms_px * pcam.mm_per_px)
        if cam_mm > 4.2:
            return None

        # 2D benzerliği (s, r2, T) tam 3D pinhole kameraya kat + img_rgb boyutuna ölçekle
        s, r2, T = pcam.sim
        R3_2d = np.eye(3, dtype=np.float64)
        R3_2d[:2, :2] = r2
        R_eff = (R3_2d @ pcam.R).astype(np.float32)
        t_eff = (R3_2d @ pcam.t).astype(np.float32)
        obs_w, obs_h = obs.wh
        sx = float(w) / float(obs_w)
        sy = float(h) / float(obs_h)
        f_eff = float(s * pcam.f * 0.5 * (sx + sy))
        c_obs = float(s) * (r2 @ np.array([pcam.cx, pcam.cy], dtype=np.float64)) + np.asarray(T, dtype=np.float64)
        cx_eff = float(c_obs[0] * sx)
        cy_eff = float(c_obs[1] * sy)
        yaw_d, pitch_d = _view_yaw_pitch(R_eff)
        return CameraView(
            view_id=view_id,
            image_rgb=img_rgb,
            R=R_eff,
            t=t_eff,
            f=f_eff,
            cx=cx_eff,
            cy=cy_eff,
            reproj_error_px=round(cam_mm * 3.0, 2),
            is_front=False,
            yaw_deg=yaw_d,
            pitch_deg=pitch_d,
        )
    except Exception as exc:
        logging.getLogger("burun.texture").warning("90° profil kamera uyumu başarısız (%s): %s", view_id, exc)
        return None


def _select_video_frames_for_texture(photos: list[View], frames: list[View]) -> list[View]:
    """Fotoğrafların zaten kapladığı açıları korur; videodan yalnız eksik açı dilimlerinin en keskin karelerini seçer."""
    if not frames:
        return []
    photo_slots = {v.slot for v in photos if v.slot}
    photo_yaws = [float(v.yaw) for v in photos if v.yaw is not None]
    if "right_90" in photo_slots and not any(y >= 65.0 for y in photo_yaws):
        photo_yaws.append(90.0)
    if "left_90" in photo_slots and not any(y <= -65.0 for y in photo_yaws):
        photo_yaws.append(-90.0)

    def _covered(target_yaw: float, tol: float = 15.0) -> bool:
        return any(abs(y - target_yaw) <= tol for y in photo_yaws)

    chosen: list[View] = []
    used_idx: set[int] = set()

    def _sharpness(v: View) -> float:
        return _view_sharpness(v)

    photo_sharps = [_sharpness(v) for v in photos if _sharpness(v) > 0.0]
    med_photo_sharp = float(np.median(photo_sharps)) if photo_sharps else 0.0
    has_core_photos = {"front", "right_45", "left_45"}.issubset(photo_slots)

    def _pick_crisp(cands: list[View], require_sharp: bool = False) -> View | None:
        if not cands:
            return None
        best = max(cands, key=_sharpness)
        sh_b = _sharpness(best)
        if require_sharp and med_photo_sharp > 0.0 and 0.0 < sh_b < 0.45 * med_photo_sharp:
            return None
        return best

    # Ön fotoğraf yoksa (yalnız video) yüzün önü için en keskin ön kareyi seç
    if "front" not in photo_slots and not _covered(0.0, 15.0):
        best = _pick_crisp([f for f in frames if f.yaw is not None and abs(f.yaw) < 15.0])
        if best is not None:
            chosen.append(best)
            used_idx.add(best.index)

    # Çapraz fotoğraf veya yakın açı eksikse o tarafın 15-60° arasından en keskin kareyi al
    if "right_45" not in photo_slots and not _covered(40.0, 18.0):
        best = _pick_crisp([f for f in frames if f.yaw is not None and 15.0 <= f.yaw < 60.0])
        if best is not None:
            chosen.append(best)
            used_idx.add(best.index)
    if "left_45" not in photo_slots and not _covered(-40.0, 18.0):
        best = _pick_crisp([f for f in frames if f.yaw is not None and -60.0 < f.yaw <= -15.0])
        if best is not None:
            chosen.append(best)
            used_idx.add(best.index)

    # Ana 3 fotoğraf tamamsa yalnız gerçekten net (> %45 foto netliği) video karelerini yan boşluklara ekle;
    # yalnız videoda yüzsüz ±90° profil adaylarını da kulak/yanak dokusu için kullan.
    if "right_90" not in photo_slots and not _covered(75.0, 20.0):
        best = _pick_crisp(
            [f for f in frames if f.index not in used_idx and f.yaw is not None and f.yaw >= 48.0],
            require_sharp=has_core_photos,
        )
        if best is None and not photos:
            best = _pick_crisp([f for f in frames if f.index not in used_idx and f.slot == "right_90"])
        if best is not None:
            chosen.append(best)
            used_idx.add(best.index)
    if "left_90" not in photo_slots and not _covered(-75.0, 20.0):
        best = _pick_crisp(
            [f for f in frames if f.index not in used_idx and f.yaw is not None and f.yaw <= -48.0],
            require_sharp=has_core_photos,
        )
        if best is None and not photos:
            best = _pick_crisp([f for f in frames if f.index not in used_idx and f.slot == "left_90"])
        if best is not None:
            chosen.append(best)
            used_idx.add(best.index)

    return chosen


def _view_sharpness(v: View) -> float:
    qc_d = v.qc if isinstance(v.qc, dict) else {}
    if "sharpness" in qc_d and qc_d["sharpness"] is not None:
        return float(qc_d["sharpness"])
    metrics = qc_d.get("metrics") if isinstance(qc_d.get("metrics"), dict) else qc_d
    if isinstance(metrics, dict) and metrics.get("blur_score") is not None:
        return float(metrics["blur_score"])
    return 0.0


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
    max_img_dim = int(ctx.debug.get("texture_max_img_dim", 2600))

    tpl = build_or_load_uv_template()
    rc = build_or_load_uv_raster_cache(tpl, size=texture_size)

    # Netlik normalizasyonu için fotoğraf medyan keskinliği
    photo_sharps = [_view_sharpness(v) for v in photo_views if _view_sharpness(v) > 0.0]
    med_sharp = float(np.median(photo_sharps)) if photo_sharps else 0.0
    fit_f35 = float((geometry.metrics or {}).get("fit", {}).get("f35") or 26.0)

    cam_views: list[CameraView] = []
    used_solvepnp = False

    landmarker = _get_landmarker()
    segmenter = _get_segmenter()

    for v in tex_views_src:
        img_rgb = _resize_rgb_if_needed(v.image, max_dim=max_img_dim)
        h, w = img_rgb.shape[:2]

        cam_dict = _match_geometry_camera(v, geometry.cameras)
        cam_view = _camera_view_from_dict(v, img_rgb, cam_dict) if cam_dict is not None else None
        view_id = f"{v.slot or 'frame'}_f{v.index}" if v.kind == "frame" else (v.slot or f"view_{v.index}")
        f35 = float((v.qc or {}).get("f35") or fit_f35) if isinstance(v.qc, dict) else fit_f35

        if cam_view is None and (v.landmarks is not None or (v.slot not in ("right_90", "left_90") and "silhouette" not in (v.roles or []))):
            used_solvepnp = True
            f_px = estimate_focal_px(w, h, f35=f35)
            cam_view = estimate_camera_solvepnp(
                image_rgb=img_rgb,
                vertices_5023=vertices_5023,
                view_id=view_id,
                f_px=f_px,
                landmarker=landmarker,
                landmarks_norm=v.landmarks,
            )
            if cam_view is not None:
                cam_view.yaw_deg, cam_view.pitch_deg = _view_yaw_pitch(cam_view.R)
                if (
                    v.slot != "bottom"
                    and (v.slot == "front" or (v.yaw is not None and abs(v.yaw) < 15.0))
                    and abs(cam_view.pitch_deg) < 18.0
                ):
                    cam_view.is_front = True

        # ±90° profil fotoğrafı (veya yüz noktası bulunamayan siluet adayları) için siluet kamerasını kullan
        used_profile_fit = False
        if cam_view is None and ("silhouette" in (v.roles or []) or str(v.slot or "").endswith("90")):
            cam_view = _camera_view_from_profile_fit(
                view=v,
                img_rgb=img_rgb,
                vertices_5023=vertices_5023,
                faces=tpl.base_faces,
                view_id=view_id,
                f35=f35,
            )
            used_profile_fit = cam_view is not None
        if cam_view is None:
            continue

        # Keskinlik, çözünürlüğe göre normalize yeniden izdüşüm hatası ve foto/video önceliği ağırlığı
        if not photo_views:
            kind_w = 0.55 if used_profile_fit else 1.0
        else:
            kind_w = 0.25 if used_profile_fit else (0.45 if v.kind == "frame" else 1.0)
        ref_dim = float(
            max(int(cam_dict.get("width", w)), int(cam_dict.get("height", h)))
        ) if cam_dict is not None else float(max(w, h))
        norm_err_px = float(cam_view.reproj_error_px) * (1600.0 / max(ref_dim, 400.0))
        err_w = 1.0 / (1.0 + (norm_err_px / 12.0) ** 2)
        sh = _view_sharpness(v)
        sharp_w = float(np.clip((sh / med_sharp) ** 1.15, 0.55, 1.45)) if (med_sharp > 0.0 and sh > 0.0) else 1.0
        if 0.0 < sh < 55.0:
            sharp_w *= max(0.30, (sh / 55.0) ** 1.4)
        cam_view.quality_weight = float(kind_w * err_w * sharp_w)

        if segmenter is not None:
            erode_px = 5 if v.kind == "frame" else 3
            cam_view.person_mask, cam_view.hair_mask, cam_view.hair_color_rgb = compute_person_and_hair_masks(
                img_rgb, segmenter=segmenter, erode_px=erode_px, exclude_hair_from_skin=buzzcut_scalp
            )
        cam_views.append(cam_view)

    if not cam_views:
        raise RuntimeError("Hiçbir görüntü için kamera/doku görünümü oluşturulamadı.")

    max_dim_all = max(max(v.image_rgb.shape[:2]) for v in cam_views)
    max_err = 65.0 if used_solvepnp else max(18.0, 18.0 * (float(max_dim_all) / 1600.0))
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
