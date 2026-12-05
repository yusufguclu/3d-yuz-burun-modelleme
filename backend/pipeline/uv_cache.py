"""FLAME 5.023 köşeli şablon için sabit UV haritası ve texel rasterleştirme önbelleği.

Bu modül:
1. `assets/flame_base.obj` üzerinden deterministik `xatlas` UV açılımını bir kez üretir
   ve `backend/cache/uv_template.npz` dosyasına önbellekler.
2. `size × size` (varsayılan 2048×2048) UV ızgarasındaki her geçerli texel için
   üçgen indeksi ve barisentrik ağırlıkları (`backend/cache/uv_raster_<size>.npz`)
   hesaplar; böylece deforme edilmiş herhangi bir 5.023 köşeli FLAME mesh'i
   milisaniyeler içinde 3D texel konumlarına ve normallerine dönüştürülebilir.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xatlas

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_OBJ = ROOT / "assets" / "flame_base.obj"
DEFAULT_CACHE_DIR = ROOT / "backend" / "cache"


@dataclass(frozen=True)
class UVTemplate:
    """Sabit FLAME topolojisi için bölünmüş UV şablonu."""

    vmapping: np.ndarray  # (M,) uint32: UV köşesi -> FLAME köşesi (0..5022)
    uv_faces: np.ndarray  # (F, 3) uint32: UV köşelerine indeksler
    uvs: np.ndarray  # (M, 2) float32: [0, 1] aralığında (u, v), v=0 alt / v=1 üst (OpenGL/OBJ)
    base_faces: np.ndarray  # (F, 3) uint32: orijinal 5023 köşe indeksleri


@dataclass(frozen=True)
class UVRasterCache:
    """UV ızgarasındaki geçerli texel'ler için barisentrik rasterleştirme tablosu."""

    size: int
    py: np.ndarray  # (N,) uint16: görüntü satırı (0 = üst, size-1 = alt)
    px: np.ndarray  # (N,) uint16: görüntü sütunu (0 = sol, size-1 = sağ)
    tri_idx: np.ndarray  # (N,) int32: üçgen indeksi (0..F-1)
    bary: np.ndarray  # (N, 3) float32: (w0, w1, w2) barisentrik ağırlıklar


def load_obj_geometry(obj_path: Path = DEFAULT_BASE_OBJ) -> tuple[np.ndarray, np.ndarray]:
    """OBJ dosyasından köşe (N, 3) ve üçgen (F, 3) dizilerini okur."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with obj_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:4]
                faces.append([int(p.split("/")[0]) - 1 for p in parts])
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.uint32)


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Alan ağırlıklı birim köşe normalleri hesaplar."""
    tri = vertices[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(vertices, dtype=np.float32)
    for i in range(3):
        np.add.at(normals, faces[:, i], fn)
    norms = np.linalg.norm(normals, axis=1, keepdims=True).clip(min=1e-12)
    return (normals / norms).astype(np.float32)


def build_or_load_uv_template(
    base_obj: Path = DEFAULT_BASE_OBJ,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    resolution: int = 2048,
    padding: int = 8,
) -> UVTemplate:
    """Sabit UV şablonunu önbellekten yükler veya xatlas ile üretir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "uv_template.npz"

    base_verts, base_faces = load_obj_geometry(base_obj)

    if cache_path.exists():
        data = np.load(cache_path)
        return UVTemplate(
            vmapping=data["vmapping"],
            uv_faces=data["uv_faces"],
            uvs=data["uvs"],
            base_faces=base_faces,
        )

    atlas = xatlas.Atlas()
    atlas.add_mesh(base_verts, base_faces)
    chart_opts = xatlas.ChartOptions()
    pack_opts = xatlas.PackOptions()
    pack_opts.resolution = resolution
    pack_opts.padding = padding
    pack_opts.bilinear = True
    atlas.generate(chart_options=chart_opts, pack_options=pack_opts)

    vmapping, indices, uvs = atlas[0]
    vmapping = np.asarray(vmapping, dtype=np.uint32)
    uv_faces = np.asarray(indices, dtype=np.uint32)
    uvs = np.asarray(uvs, dtype=np.float32)

    np.savez_compressed(cache_path, vmapping=vmapping, uv_faces=uv_faces, uvs=uvs)
    return UVTemplate(
        vmapping=vmapping,
        uv_faces=uv_faces,
        uvs=uvs,
        base_faces=base_faces,
    )


def build_or_load_uv_raster_cache(
    uv_template: UVTemplate,
    size: int = 2048,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> UVRasterCache:
    """`size × size` UV ızgarası için barisentrik rasterleştirme önbelleğini üretir/yükler.

    Görüntü koordinatı: `py = 0` üst kenar (`v = 1`), `py = size - 1` alt kenar (`v = 0`).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"uv_raster_{size}.npz"

    if cache_path.exists():
        data = np.load(cache_path)
        return UVRasterCache(
            size=int(data["size"]),
            py=data["py"],
            px=data["px"],
            tri_idx=data["tri_idx"],
            bary=data["bary"],
        )

    uvs = uv_template.uvs
    faces = uv_template.uv_faces

    # OpenGL/OBJ (v=0 alt) -> Görüntü pikseli (y=0 üst) dönüşümü
    px_coords = uvs[:, 0] * (size - 1)
    py_coords = (1.0 - uvs[:, 1]) * (size - 1)
    tri_2d = np.stack([px_coords, py_coords], axis=-1)[faces]  # (F, 3, 2)

    tri_map = np.full((size, size), -1, dtype=np.int32)
    w0_map = np.zeros((size, size), dtype=np.float32)
    w1_map = np.zeros((size, size), dtype=np.float32)

    eps = -1e-4
    for t_idx in range(len(tri_2d)):
        p0, p1, p2 = tri_2d[t_idx]
        x_min = max(0, int(np.floor(min(p0[0], p1[0], p2[0]))))
        x_max = min(size - 1, int(np.ceil(max(p0[0], p1[0], p2[0]))))
        y_min = max(0, int(np.floor(min(p0[1], p1[1], p2[1]))))
        y_max = min(size - 1, int(np.ceil(max(p0[1], p1[1], p2[1]))))
        if x_min > x_max or y_min > y_max:
            continue

        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-8:
            continue

        xs = np.arange(x_min, x_max + 1, dtype=np.float32)
        ys = np.arange(y_min, y_max + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)

        w0 = ((p1[1] - p2[1]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gy - p2[1])) / denom
        w1 = ((p2[1] - p0[1]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gy - p2[1])) / denom
        w2 = 1.0 - w0 - w1

        inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        if not np.any(inside):
            continue

        sub_tri = tri_map[y_min : y_max + 1, x_min : x_max + 1]
        sub_w0 = w0_map[y_min : y_max + 1, x_min : x_max + 1]
        sub_w1 = w1_map[y_min : y_max + 1, x_min : x_max + 1]

        sub_tri[inside] = t_idx
        sub_w0[inside] = np.clip(w0[inside], 0.0, 1.0)
        sub_w1[inside] = np.clip(w1[inside], 0.0, 1.0)

    valid_y, valid_x = np.nonzero(tri_map >= 0)
    tri_idx = tri_map[valid_y, valid_x]
    w0 = w0_map[valid_y, valid_x]
    w1 = w1_map[valid_y, valid_x]
    w2 = np.clip(1.0 - w0 - w1, 0.0, 1.0)
    bary = np.stack([w0, w1, w2], axis=-1).astype(np.float32)

    py = valid_y.astype(np.uint16)
    px = valid_x.astype(np.uint16)
    np.savez(cache_path, size=np.int32(size), py=py, px=px, tri_idx=tri_idx, bary=bary)
    return UVRasterCache(size=size, py=py, px=px, tri_idx=tri_idx, bary=bary)


def sample_texel_geometry(
    vertices_5023: np.ndarray,
    uv_template: UVTemplate,
    raster_cache: UVRasterCache,
) -> tuple[np.ndarray, np.ndarray]:
    """5.023 köşeli mesh için her geçerli texel'in 3D konum ve normalini döndürür."""
    normals_5023 = compute_vertex_normals(vertices_5023, uv_template.base_faces)
    uv_verts = vertices_5023[uv_template.vmapping]
    uv_norms = normals_5023[uv_template.vmapping]

    tris = uv_template.uv_faces[raster_cache.tri_idx]  # (N, 3)
    b = raster_cache.bary  # (N, 3)

    pos = (
        b[:, 0:1] * uv_verts[tris[:, 0]]
        + b[:, 1:2] * uv_verts[tris[:, 1]]
        + b[:, 2:3] * uv_verts[tris[:, 2]]
    )
    nrm = (
        b[:, 0:1] * uv_norms[tris[:, 0]]
        + b[:, 1:2] * uv_norms[tris[:, 1]]
        + b[:, 2:3] * uv_norms[tris[:, 2]]
    )
    nrm_len = np.linalg.norm(nrm, axis=1, keepdims=True).clip(min=1e-12)
    nrm = (nrm / nrm_len).astype(np.float32)
    return pos.astype(np.float32), nrm
