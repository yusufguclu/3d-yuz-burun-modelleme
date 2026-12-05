"""FLAME 2023 Open katmanı (Kişi A): v = şablon + S·β + E·ψ, MediaPipe noktaları, burun maskesi.

Poz (çene, boyun, göz) şimdilik sıfır; baş dönüşü görünüm başına kamera dışsalında (R, t) taşınır.
Birim metre; Y yukarı, Z ileri (yüzün baktığı yön), +X kişinin solu.

FLAME .pkl repoya girmez (assets/flame/). İlk yüklemede diziler backend/cache/flame_arrays.npz'ye
yazılır (gitignore'da: *.npz); sonraki açılışlar ~50 ms.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
PKL = ASSETS / "flame" / "flame2023_Open.pkl"
CACHE = ROOT / "backend" / "cache" / "flame_arrays.npz"
N_SHAPE, N_EXPR = 300, 100


class _ChumpyStub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"state": state})


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _ChumpyStub
        return super().find_class(module, name)


def _load_arrays() -> dict[str, np.ndarray]:
    if CACHE.exists() and CACHE.stat().st_mtime >= PKL.stat().st_mtime:
        d = np.load(CACHE)
        return {k: d[k] for k in d.files}
    with open(PKL, "rb") as fh:
        raw = _Unpickler(fh, encoding="latin1").load()
    sd = np.asarray(raw["shapedirs"], np.float32)
    arrays = {
        "v_template": np.asarray(raw["v_template"], np.float32),
        "faces": np.asarray(raw["f"], np.int64),
        "shapedirs": sd[:, :, :N_SHAPE],
        "exprdirs": sd[:, :, N_SHAPE:N_SHAPE + N_EXPR],
    }
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **arrays)
    return arrays


@dataclass
class Landmarks:
    """MediaPipe nokta id -> FLAME üçgeni + barisentrik (assets/landmark_mapping.json)."""
    mp_ids: np.ndarray    # (L,) MediaPipe 478'lik dizideki indeks
    faces: np.ndarray     # (L,) FLAME üçgen
    bary: np.ndarray      # (L, 3)
    is_nose: np.ndarray   # (L,) bool
    source: list[str]


class Flame:
    """Sabit topolojili FLAME. Tüm tensörler float32, verilen cihazda."""

    def __init__(self, device: str | torch.device = "cpu"):
        a = _load_arrays()
        self.device = torch.device(device)
        t = lambda x: torch.as_tensor(x, device=self.device)  # noqa: E731
        self.v_template = t(a["v_template"])          # (V, 3)
        self.faces_np = a["faces"]
        self.faces = t(a["faces"])                    # (F, 3)
        self.shapedirs = t(a["shapedirs"])            # (V, 3, 300)
        self.exprdirs = t(a["exprdirs"])              # (V, 3, 100)
        m = json.loads((ASSETS / "landmark_mapping.json").read_text(encoding="utf-8"))
        self.lmk = Landmarks(np.asarray(m["mediapipe_ids"]), np.asarray(m["faces"]),
                             np.asarray(m["bary"], np.float32), np.asarray(m["is_nose"], bool), m["source"])
        nm = json.loads((ASSETS / "nose_mask.json").read_text(encoding="utf-8"))
        self.nose_vertices = np.asarray(nm["vertices"])
        self.nose_weights = np.asarray(nm["weights"], np.float32)

    @property
    def n_vertices(self) -> int:
        return self.v_template.shape[0]

    def vertices(self, beta: torch.Tensor | None = None, psi: torch.Tensor | None = None) -> torch.Tensor:
        """beta (..., nb ≤ 300), psi (..., ne ≤ 100) -> (..., V, 3)."""
        v = self.v_template
        if beta is not None:
            v = v + torch.einsum("vck,...k->...vc", self.shapedirs[..., :beta.shape[-1]], beta)
        if psi is not None:
            v = v + torch.einsum("vck,...k->...vc", self.exprdirs[..., :psi.shape[-1]], psi)
        return v

    def landmark_basis(self, n_shape: int, n_expr: int):
        """Nokta düzeyinde doğrusal model: lmk = L0 + Ls·β + Le·ψ  (oturtmada tüm mesh'i hesaplamadan)."""
        f = torch.as_tensor(self.faces_np[self.lmk.faces], device=self.device)   # (L, 3)
        b = torch.as_tensor(self.lmk.bary, device=self.device)[..., None]         # (L, 3, 1)
        l0 = (self.v_template[f] * b).sum(1)                                       # (L, 3)
        ls = (self.shapedirs[f][..., :n_shape] * b[..., None]).sum(1)              # (L, 3, nb)
        le = (self.exprdirs[f][..., :n_expr] * b[..., None]).sum(1)                # (L, 3, ne)
        return l0, ls, le

    def landmarks(self, verts: torch.Tensor) -> torch.Tensor:
        """(..., V, 3) -> (..., L, 3)."""
        f = torch.as_tensor(self.faces_np[self.lmk.faces], device=verts.device)
        b = torch.as_tensor(self.lmk.bary, device=verts.device)
        return (verts[..., f, :] * b[..., None]).sum(-2)

    def vertex_normals(self, verts: torch.Tensor) -> torch.Tensor:
        tri = verts[..., self.faces, :]
        fn = torch.cross(tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :], dim=-1)
        n = torch.zeros_like(verts)
        for i in range(3):
            n.index_add_(-2, self.faces[:, i], fn)
        return torch.nn.functional.normalize(n, dim=-1)


@lru_cache(maxsize=2)
def get_flame(device: str = "cpu") -> Flame:
    """Sunucu açılışında bir kez yüklenir (ısınma)."""
    return Flame(device)
