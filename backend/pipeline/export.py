"""DIŞA AKTARMA — Kişi B'nin giriş noktası (+ D'nin yer tutucu GLB'si).

G1 davranışı: A bir mesh verdiyse onu, yoksa assets/flame_base.glb'yi, o da yoksa
outputs/{id}/ içine üretilen yer tutucu kafayı model.glb olarak yazar.
Yer tutucu ASLA assets/ altına yazılmaz (orası A'nın dosyası ve Vite'ın publicDir'i).

TODO(B): dokulu GLB, model.obj + .mtl + texture.png.
"""
from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import numpy as np

from . import config
from .context import Context, Geometry, Texture


def export_model(geometry: Geometry, texture: Texture | None, ctx: Context) -> dict:
    """outputs/{id}/model.glb yazar. Hangi kaynağın kullanıldığını döner."""
    dst = ctx.out_dir / "model.glb"
    if geometry.glb_path and Path(geometry.glb_path).exists():
        if Path(geometry.glb_path).resolve() != dst.resolve():
            shutil.copyfile(geometry.glb_path, dst)
        source = geometry.source
    elif config.TEMPLATE_GLB.exists():
        shutil.copyfile(config.TEMPLATE_GLB, dst)
        source = "template"
    else:
        write_placeholder_glb(dst)
        source = "placeholder"
    geometry.source = source
    return {"glb": dst, "source": source}


def write_model_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


# --- Yer tutucu kafa ---------------------------------------------------------

def placeholder_mesh(lat: int = 32, lon: int = 48):
    """Kafa boyutunda elipsoid + küçük burun çıkıntısı. Metre, Y yukarı, +Z ileri."""
    rx, ry, rz = 0.075, 0.11, 0.095
    th = np.linspace(0, np.pi, lat + 1)          # Y ekseninden kutup açısı
    ph = np.linspace(-np.pi, np.pi, lon + 1)     # Y etrafında; 0 = +Z (yüz)
    T, P = np.meshgrid(th, ph, indexing="ij")
    x = rx * np.sin(T) * np.sin(P)
    y = ry * np.cos(T)
    z = rz * np.sin(T) * np.cos(P)
    # Burun: yüzün önünde, ortanın biraz altında Gauss çıkıntı
    d2 = ((T - np.pi * 0.55) / 0.12) ** 2 + (P / 0.12) ** 2
    z = z + 0.022 * np.exp(-d2)
    pos = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32)
    uv = np.stack([(P + np.pi) / (2 * np.pi), T / np.pi], -1).reshape(-1, 2).astype(np.float32)

    idx = []
    for i in range(lat):
        for j in range(lon):
            a = i * (lon + 1) + j
            b = (i + 1) * (lon + 1) + j
            idx += [a, b, a + 1, a + 1, b, b + 1]
    tri = np.array(idx, dtype=np.uint32).reshape(-1, 3)
    # Dejenere (kutup) üçgenleri at
    v = pos[tri]
    fn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = np.linalg.norm(fn, axis=1)
    tri, fn = tri[area > 1e-12], fn[area > 1e-12]
    # Dışa bakan sarım (CCW) garanti
    centers = pos[tri].mean(1)
    if np.mean(np.einsum("ij,ij->i", fn, centers)) < 0:
        tri = tri[:, [0, 2, 1]]
        fn = -fn
    nrm = np.zeros_like(pos)
    for k in range(3):
        np.add.at(nrm, tri[:, k], fn)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return pos, nrm.astype(np.float32), uv, tri


def write_placeholder_glb(path: Path) -> None:
    pos, nrm, uv, tri = placeholder_mesh()
    blobs = [pos.tobytes(), nrm.tobytes(), uv.tobytes(), tri.astype(np.uint32).tobytes()]
    views, offset = [], 0
    for i, b in enumerate(blobs):
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(b),
                      "target": 34963 if i == 3 else 34962})
        offset += (len(b) + 3) & ~3
    bin_data = b"".join(b + b"\0" * (((len(b) + 3) & ~3) - len(b)) for b in blobs)
    gltf = {
        "asset": {"version": "2.0", "generator": "burun-backend placeholder"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "placeholder_head"}],
        "meshes": [{"name": "placeholder_head", "primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
            "indices": 3, "material": 0, "mode": 4}]}],
        "materials": [{"name": "skin", "pbrMetallicRoughness": {
            "baseColorFactor": [0.85, 0.68, 0.58, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.8}}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uv), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": int(tri.size), "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": len(bin_data)}],
        "extras": {"placeholder": True, "units": "m"},
    }
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * (((len(js) + 3) & ~3) - len(js))
    total = 12 + 8 + len(js) + 8 + len(bin_data)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(bin_data), b"BIN\0") + bin_data)
