"""Aşamalar arası ortak veri yapıları (A, B ve D bu tiplerle konuşur)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class View:
    """Yüklenen bir dosya (fotoğraf ya da video)."""
    index: int
    filename: str                    # istemcinin verdiği ad: YALNIZ gösterim için, yol kurmada kullanılmaz
    path: Path                       # sunucudaki güvenli yol (workspace/uploads/{id}/NN.ext)
    kind: str                        # "image" | "video"
    slot: str | None = None          # front, right45, left45, right90, left90, video
    slot_source: str | None = None   # "manual" | "auto"
    image: np.ndarray | None = None  # RGB uint8, EXIF düzeltilmiş, tam çözünürlük (yalnız fotoğraf)
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    landmarks: np.ndarray | None = None  # (478, 3), yüz noktaları (normalize)
    transform: np.ndarray | None = None  # (4, 4) MediaPipe yüz dönüşüm matrisi
    qc: dict = field(default_factory=dict)     # qc.analyze_image / analyze_video çıktısı
    frames: list[dict] = field(default_factory=list)  # video: seçilen kareler (t, yaw, bucket)


@dataclass
class Geometry:
    """A'nın çıktısı. Birim metre, Y yukarı, +Z yüzün baktığı yön."""
    glb_path: Path | None = None              # dokusuz/dokulu mesh (yoksa şablon kullanılır)
    vertices: np.ndarray | None = None        # (5023, 3) FLAME köşeleri, kişiye özgü
    faces: np.ndarray | None = None
    anchors: dict[str, list[float]] = field(default_factory=dict)  # çapa adı -> [x, y, z] (m)
    cameras: list[dict] = field(default_factory=list)              # görünüm başına kamera
    metrics: dict[str, Any] = field(default_factory=dict)
    source: str = "template"                  # "fit" | "template" | "placeholder"


@dataclass
class Texture:
    """B'nin çıktısı."""
    png_path: Path | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class Context:
    model_id: str
    out_dir: Path       # outputs/{id}/  (sunulur)
    work_dir: Path      # workspace/uploads/{id}/ (sunulmaz)
    safe_mode: bool = False
    warnings: list[dict] = field(default_factory=list)  # kullanıcıya giden Türkçe uyarılar
    debug: dict[str, Any] = field(default_factory=dict)  # geliştirici notları (sayısal, görüntüsüz)
