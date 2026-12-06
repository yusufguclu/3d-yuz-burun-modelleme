"""SAÇ HACMİ — kafa derisi köşelerini saç siluetine doğru dışa iter (docs/sac-plan.md).

Bu parça: kafa derisi ağırlık haritası ve görünüm başına baş gözlemi.
- scalp_weights(): şablonda kafa derisi köşeleri (alın, yüz, kulak, ense hariç) ve 0..1 ağırlıkları.
  Ağırlık, tabanın dışındaki köşelerden mesh üzerindeki mesafeyle (mm) smoothstep ile artar;
  taban kenarında 0, içeride 1 olur; böylece saç hacmi yüz ve kulak çevresinde basamak yapmaz.
- observe_head(): bir görünümden baş maskesi (segmentasyon) ve ölçeklenmiş kamera.
Birim metre; Y yukarı, +Z yüzün baktığı yön, +X kişinin solu.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from backend.pipeline import silhouette
from backend.pipeline.uv_cache import DEFAULT_BASE_OBJ, ROOT, load_obj_geometry

MASKS_PKL = ROOT / "assets" / "flame" / "FLAME_masks.pkl"
SCALP_MIN_Y = -0.040   # şablonda bu yüksekliğin altındaki kafa derisi köşeleri alınmaz (m)
FALLOFF_MM = 15.0      # tabanın kenarından bu kadar içeride ağırlık 1 olur
_EXCLUDE = ("face", "forehead", "left_ear", "right_ear", "neck")


def edge_graph(v, f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) * 1000.0  # mm
    a = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v), len(v)))
    return (a + a.T).tocsr()


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@lru_cache(maxsize=1)
def scalp_weights() -> tuple[np.ndarray, np.ndarray]:
    """(idx, w): kafa derisi köşe numaraları (N,) int64 ve ağırlıkları (N,) float64, şablon üzerinde."""
    v, f = load_obj_geometry(DEFAULT_BASE_OBJ)
    with open(MASKS_PKL, "rb") as fh:
        masks = pickle.load(fh, encoding="latin1")
    base = np.zeros(len(v), bool)
    base[np.asarray(masks["scalp"], dtype=np.int64)] = True
    base &= v[:, 1] > SCALP_MIN_Y
    for k in _EXCLUDE:
        base[np.asarray(masks[k], dtype=np.int64)] = False
    idx = np.flatnonzero(base).astype(np.int64)
    # taban dışındaki tüm köşelerden çok kaynaklı en kısa yol = kenardan içeri mesafe (mm)
    d_mm = dijkstra(edge_graph(v, f), indices=np.flatnonzero(~base), min_only=True)[idx]
    w = smoothstep(d_mm / FALLOFF_MM).astype(np.float64)
    idx.setflags(write=False)
    w.setflags(write=False)
    return idx, w


@dataclass
class HeadObs:
    view_id: str
    mask: np.ndarray  # (H, W) bool, baş + saç
    R: np.ndarray
    t: np.ndarray
    f: float
    cx: float
    cy: float


def observe_head(view_id: str, rgb: np.ndarray, cam: dict, max_side: int = 512) -> HeadObs:
    """Görüntüyü uzun kenarı max_side olacak biçimde küçültür, kamerayı ölçekler, baş maskesini çıkarır."""
    h, w = rgb.shape[:2]
    if max(h, w) > max_side:
        k = max_side / max(h, w)
        w2, h2 = max(1, round(w * k)), max(1, round(h * k))
        rgb = cv2.resize(rgb, (w2, h2), interpolation=cv2.INTER_AREA)
    else:
        w2 = w
    s = w2 / float(cam["width"])
    mask = silhouette.person_mask(silhouette.categories(rgb), head_only=True).astype(bool)
    return HeadObs(
        view_id=view_id,
        mask=mask,
        R=np.asarray(cam["R"], dtype=np.float64),
        t=np.asarray(cam["t"], dtype=np.float64),
        f=float(cam["f"]) * s,
        cx=float(cam["cx"]) * s,
        cy=float(cam["cy"]) * s,
    )
