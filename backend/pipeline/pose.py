"""Profil tarafı: MediaPipe Pose Landmarker ile burun ve kulak konumundan.

Yüz modeli (Face Landmarker) baş ~60°'den fazla döndüğünde yüzü kaybediyor (5 Ara, gerçek
videoda iki yanda da ~59°). Pose modeli tam profilde de burnu ve görünen kulağı bulur.
Bu modül yüz bulunamayan fotoğrafta yalnız şunu söyler: profil mi, hangi taraf, burun ve
kulak nerede (A'nın siluet hizalaması için kaba başlangıç). Yüz noktası üretmez.

Model: backend/models/pose_landmarker_full.task (scripts/download_models.py indirir).
Model yoksa `profile_side` None döner; akış eskisi gibi devam eder.
"""
from __future__ import annotations

import logging
import threading

import numpy as np

from . import config

log = logging.getLogger("burun.pose")

POSE_TASK = config.MODELS_DIR / "pose_landmarker_full.task"

# Pose noktaları (resmi tablo): 0 burun, 2 sol göz, 5 sağ göz, 7 sol kulak, 8 sağ kulak
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 2, 5, 7, 8

# Burun kulak aralığının dışına bu kadar çıkınca profil (oran tanımı side_from_points içinde).
PROFILE_RATIO_MIN = 1.2
MIN_NOSE_VISIBILITY = 0.5

_lock = threading.Lock()
_model = None
_load_error: str | None = None


def _get():
    global _model, _load_error
    if _model is not None or _load_error is not None:
        return _model
    try:
        if not POSE_TASK.exists():
            raise FileNotFoundError(f"{POSE_TASK.name} yok (scripts/download_models.py)")
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=POSE_TASK.read_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
        )
        _model = vision.PoseLandmarker.create_from_options(opts)
        log.info("Pose Landmarker yüklendi")
    except Exception as exc:
        _load_error = f"{type(exc).__name__}: {exc}"
        log.warning("Pose Landmarker yüklenemedi: %s", _load_error)
    return _model


def available() -> bool:
    with _lock:
        return _get() is not None


def load_error() -> str | None:
    return _load_error


def side_from_points(nose: tuple[float, float], ear_l: tuple[float, float], ear_r: tuple[float, float],
                     vis_l: float, vis_r: float) -> dict:
    """Piksel koordinatlarından profil kararı (model gerektirmez; test edilebilir).

    Burun, kulakların orta noktasının (görünürlükle ağırlıklı) solundaysa kişi görüntünün
    soluna bakıyordur. Ham yön → yaw işareti: gerçek fotoğrafta kişi kendi sağına dönünce
    burun görüntünün soluna gitti ve yüz modelinin ham yaw'ı negatifti. Aynı işaret
    kuralını (config.YAW_SIGN) kullanırız ki "sağ" iki yolda da aynı anlama gelsin.
    """
    # Oran = burnun kulak orta noktasından yatay uzaklığı / kulaklar arası yarı genişlik.
    # Önden ~0, 45°'de < 1 (burun iki kulak arasında), tam profilde > 1 (burun kulakların dışında;
    # Pose görünmeyen kulağı da görünenin hemen arkasına koyar, aralık daralır).
    mid_x = (ear_l[0] + ear_r[0]) / 2.0
    half = abs(ear_l[0] - ear_r[0]) / 2.0
    dx = nose[0] - mid_x
    ratio = min(abs(dx) / max(half, 1e-6), 99.0)
    ear = ear_l if vis_l >= vis_r else ear_r       # görünen kulak (A için)
    raw_yaw = -90.0 if dx < 0 else 90.0           # burun solda → ham yaw negatif
    signed = config.YAW_SIGN * raw_yaw
    return {
        "is_profile": ratio >= PROFILE_RATIO_MIN,
        "side": "right" if signed > 0 else "left",
        "ratio": round(ratio, 2),
        "nose_px": [round(nose[0], 1), round(nose[1], 1)],
        "ear_px": [round(ear[0], 1), round(ear[1], 1)],
    }


def profile_side(rgb: np.ndarray) -> dict | None:
    """Görüntüde kişi varsa profil kararı döner; kişi yoksa ya da model yoksa None."""
    with _lock:
        model = _get()
        if model is None:
            return None
        import mediapipe as mp

        res = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.pose_landmarks:
        return None
    lm = res.pose_landmarks[0]
    h, w = rgb.shape[:2]

    def px(i):
        return (lm[i].x * w, lm[i].y * h)

    def vis(i):
        v = getattr(lm[i], "visibility", None)
        return float(v) if v is not None else 1.0

    if vis(NOSE) < MIN_NOSE_VISIBILITY:
        return None
    out = side_from_points(px(NOSE), px(L_EAR), px(R_EAR), vis(L_EAR), vis(R_EAR))
    out["visibility"] = {"nose": round(vis(NOSE), 2), "ear_l": round(vis(L_EAR), 2), "ear_r": round(vis(R_EAR), 2)}
    return out
