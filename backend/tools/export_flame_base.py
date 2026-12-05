"""FLAME 2023 Open ortalama kafasını (beta = 0, ifade = 0, poz = 0) OBJ ve GLB olarak dışa aktarır.

Arayüz testi için temel model. FLAME .pkl repoya girmez; assets/flame/ altına indirilmiş olmalı.
Birim metre; eksenler FLAME'in kendisi: Y yukarı, Z ileri (yüzün baktığı yön), X yanal.
UV yok: flame2023_Open.pkl UV içermiyor (UV şablonu FLAME sitesinde ayrı indirme).

Kullanım (repo kökünden):  python backend/tools/export_flame_base.py
Çıktı: assets/flame_base.obj, assets/flame_base.glb
"""
import json
import pickle
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PKL = ROOT / "assets" / "flame" / "flame2023_Open.pkl"
OUT_OBJ = ROOT / "assets" / "flame_base.obj"
OUT_GLB = ROOT / "assets" / "flame_base.glb"


class _ChumpyStub:
    """chumpy kurmadan .pkl açmak için: chumpy nesneleri yalnız taşınır, kullanılmaz."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"state": state})


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _ChumpyStub
        return super().find_class(module, name)


def load_flame(path):
    with open(path, "rb") as fh:
        d = _Unpickler(fh, encoding="latin1").load()
    v = np.asarray(d["v_template"], dtype=np.float32)
    f = np.asarray(d["f"], dtype=np.uint32)
    return v, f


def vertex_normals(v, f):
    tri = v[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # alanla ağırlıklı
    n = np.zeros_like(v)
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
    return n.astype(np.float32)


def write_obj(path, v, n, f):
    lines = ["# FLAME 2023 Open ortalama kafa (beta=0). Birim: metre. Y yukarı, Z ileri.",
             "# FLAME: flame.is.tue.mpg.de, CC-BY-4.0",
             "o flame_base"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v]
    lines += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in n]
    lines += [f"f {a}//{a} {b}//{b} {c}//{c}" for a, b, c in f + 1]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_glb(path, v, n, f):
    idx = f.astype(np.uint32).tobytes()
    pos = v.astype(np.float32).tobytes()
    nrm = n.astype(np.float32).tobytes()
    # 4 bayt hizalı ardışık bloklar: indeksler, konumlar, normaller
    blob = idx + pos + nrm
    gltf = {
        "asset": {"version": "2.0", "generator": "export_flame_base.py",
                  "copyright": "FLAME 2023 Open, flame.is.tue.mpg.de, CC-BY-4.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "flame_base", "mesh": 0}],
        "meshes": [{"name": "flame_base", "primitives": [{
            "attributes": {"POSITION": 1, "NORMAL": 2}, "indices": 0, "material": 0}]}],
        "materials": [{"name": "skin", "doubleSided": False, "pbrMetallicRoughness": {
            "baseColorFactor": [0.85, 0.68, 0.58, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.6}}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(idx), "target": 34963},
            {"buffer": 0, "byteOffset": len(idx), "byteLength": len(pos), "target": 34962},
            {"buffer": 0, "byteOffset": len(idx) + len(pos), "byteLength": len(nrm), "target": 34962},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5125, "count": int(f.size), "type": "SCALAR"},
            {"bufferView": 1, "componentType": 5126, "count": len(v), "type": "VEC3",
             "min": v.min(0).tolist(), "max": v.max(0).tolist()},
            {"bufferView": 2, "componentType": 5126, "count": len(n), "type": "VEC3"},
        ],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(blob), 0x004E4942) + blob)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolu (cp1252)
    v, f = load_flame(PKL)
    n = vertex_normals(v, f)
    write_obj(OUT_OBJ, v, n, f)
    write_glb(OUT_GLB, v, n, f)
    print(f"{len(v)} köşe, {len(f)} üçgen; boyut (m): {np.round(v.max(0) - v.min(0), 4).tolist()}")
    print(f"-> {OUT_OBJ.relative_to(ROOT)}\n-> {OUT_GLB.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
