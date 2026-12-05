"""Mesh yazıcıları (Kişi A): köşe normalleri, UV dikişinde köşe çoğaltma, GLB yazıcı.

Akış (`fit.py`: oturtulmuş kafa) kullanır. `backend/tools/export_flame_base.py`'deki yazıcının kopyası;
B'nin PR #7'siyle çakışmamak için ayrı tutuldu, PR #7 birleşince tek yere indirilebilir.
GLB: metre, Y yukarı, +Z ileri; UV varsa TEXCOORD_0 ve `_FLAME_INDEX` (GLB köşesi -> FLAME köşesi).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
UV_JSON = ROOT / "assets" / "flame_uv.json"


def vertex_normals(v, f):
    tri = v[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # alanla ağırlıklı
    n = np.zeros_like(v)
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
    return n.astype(np.float32)


def split_seams(v, n, f, vt, ft):
    """(FLAME köşesi, UV noktası) çiftlerini tekilleştirir: GLB/OBJ için dikişte köşe çoğaltma."""
    pairs = np.stack([f.reshape(-1).astype(np.int64), ft.reshape(-1)], axis=1)
    uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
    g2f = uniq[:, 0]
    return v[g2f], n[g2f], vt[uniq[:, 1]], inv.reshape(-1, 3).astype(np.uint32), g2f


def write_glb(path, v, n, f, uv=None, flame_index=None):
    blocks = [("idx", f.astype(np.uint32).tobytes()),
              ("pos", v.astype(np.float32).tobytes()),
              ("nrm", n.astype(np.float32).tobytes())]
    if uv is not None:
        # glTF UV kökeni sol üst: v' = 1 - v
        blocks.append(("uv", np.stack([uv[:, 0], 1.0 - uv[:, 1]], 1).astype(np.float32).tobytes()))
        blocks.append(("fid", flame_index.astype(np.float32).tobytes()))
    views, offset, blob = [], 0, b""
    for name, data in blocks:
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data),
                      "target": 34963 if name == "idx" else 34962})
        blob += data
        offset += len(data)  # hepsi 4 bayt katı
    accessors = [
        {"bufferView": 0, "componentType": 5125, "count": int(f.size), "type": "SCALAR"},
        {"bufferView": 1, "componentType": 5126, "count": len(v), "type": "VEC3",
         "min": v.min(0).tolist(), "max": v.max(0).tolist()},
        {"bufferView": 2, "componentType": 5126, "count": len(n), "type": "VEC3"},
    ]
    attributes = {"POSITION": 1, "NORMAL": 2}
    if uv is not None:
        accessors.append({"bufferView": 3, "componentType": 5126, "count": len(uv), "type": "VEC2"})
        accessors.append({"bufferView": 4, "componentType": 5126, "count": len(v), "type": "SCALAR"})
        attributes.update({"TEXCOORD_0": 3, "_FLAME_INDEX": 4})
    gltf = {
        "asset": {"version": "2.0", "generator": "export_flame_base.py",
                  "copyright": "FLAME 2023 Open, flame.is.tue.mpg.de, CC-BY-4.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "flame_base", "mesh": 0}],
        "meshes": [{"name": "flame_base", "primitives": [{
            "attributes": attributes, "indices": 0, "material": 0}]}],
        "materials": [{"name": "skin", "doubleSided": False, "pbrMetallicRoughness": {
            "baseColorFactor": [0.85, 0.68, 0.58, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.6}}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(blob), 0x004E4942) + blob)


def write_flame_glb(path, vertices: np.ndarray, faces: np.ndarray, uv_json: Path = UV_JSON) -> Path:
    """FLAME topolojisindeki (5023 köşe) bir kafayı ortak UV ile dokusuz GLB olarak yazar."""
    v = np.asarray(vertices, np.float32)
    f = np.asarray(faces, np.uint32)
    n = vertex_normals(v, f)
    if uv_json.exists():
        uv = json.loads(uv_json.read_text(encoding="utf-8"))
        vt, ft = np.asarray(uv["vt"], np.float32), np.asarray(uv["ft"], np.int64)
        gv, gn, guv, gf, g2f = split_seams(v, n, f, vt, ft)
        write_glb(path, gv, gn, gf, guv, g2f)
    else:
        write_glb(path, v, n, f)
    return Path(path)
