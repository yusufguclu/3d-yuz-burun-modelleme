"""MediaPipe Face Landmarker: 478 nokta, dönüşüm matrisi, ifade katsayıları.

Model dosyası: backend/models/face_landmarker.task (scripts/download_models.py indirir).
Model yoksa `available()` False döner; sunucu yine açılır, yaw hesaplanmaz.
"""
from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field

import numpy as np

from . import config

log = logging.getLogger("burun.landmarks")

_lock = threading.Lock()
_landmarker = None
_load_error: str | None = None


@dataclass
class Face:
    landmarks: np.ndarray            # (478, 3) normalize x, y ∈ [0,1], z göreli
    transform: np.ndarray | None     # (4, 4) yüz dönüşüm matrisi
    blendshapes: dict = field(default_factory=dict)
    yaw: float | None = None         # derece, YAW_SIGN uygulanmış (pozitif = sağ yuvalar)
    pitch: float | None = None
    roll: float | None = None
    bbox: tuple[float, float, float, float] = (0, 0, 0, 0)  # normalize x0, y0, x1, y1


def _get():
    """Landmarker'ı ilk çağrıda yükler (önbellekli)."""
    global _landmarker, _load_error
    if _landmarker is not None or _load_error is not None:
        return _landmarker
    try:
        if not config.LANDMARKER_ENABLED:
            raise RuntimeError("kapalı (BURUN_LANDMARKER=0)")
        if not config.FACE_LANDMARKER_TASK.exists():
            raise FileNotFoundError(f"{config.FACE_LANDMARKER_TASK.name} yok")
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=config.FACE_LANDMARKER_TASK.read_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=2,  # birden çok yüz uyarısı için
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        _landmarker = vision.FaceLandmarker.create_from_options(opts)
        log.info("Face Landmarker yüklendi")
    except Exception as exc:
        _load_error = f"{type(exc).__name__}: {exc}"
        log.warning("Face Landmarker yüklenemedi: %s", _load_error)
    return _landmarker


def available() -> bool:
    with _lock:
        return _get() is not None


def load_error() -> str | None:
    return _load_error


def euler_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    """4x4 matristen (yaw, pitch, roll) derece. Yaw: Y ekseni etrafında; YAW_SIGN uygulanmış."""
    r = np.asarray(m, dtype=np.float64)[:3, :3]
    # Ölçek varsa sütunları normalize et
    norms = np.linalg.norm(r, axis=0)
    norms[norms == 0] = 1.0
    r = r / norms
    yaw = math.degrees(math.atan2(r[0, 2], r[2, 2]))
    pitch = math.degrees(math.atan2(-r[1, 2], math.hypot(r[0, 2], r[2, 2])))
    roll = math.degrees(math.atan2(r[1, 0], r[1, 1]))
    return config.YAW_SIGN * yaw, pitch, roll


def detect(rgb: np.ndarray) -> list[Face]:
    """RGB uint8 görüntüde yüzleri bulur. Model yoksa RuntimeError."""
    with _lock:
        lm = _get()
        if lm is None:
            raise RuntimeError(f"Face Landmarker yok: {_load_error}")
        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = lm.detect(image)

    faces: list[Face] = []
    for i, pts in enumerate(res.face_landmarks or []):
        arr = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)
        mat = None
        if res.facial_transformation_matrixes and i < len(res.facial_transformation_matrixes):
            mat = np.asarray(res.facial_transformation_matrixes[i], dtype=np.float64)
        bs = {}
        if res.face_blendshapes and i < len(res.face_blendshapes):
            bs = {c.category_name: float(c.score) for c in res.face_blendshapes[i]}
        f = Face(landmarks=arr, transform=mat, blendshapes=bs)
        if mat is not None:
            f.yaw, f.pitch, f.roll = euler_from_matrix(mat)
        x0, y0 = float(arr[:, 0].min()), float(arr[:, 1].min())
        x1, y1 = float(arr[:, 0].max()), float(arr[:, 1].max())
        f.bbox = (x0, y0, x1, y1)
        faces.append(f)
    # En büyük yüz önce
    faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    return faces
