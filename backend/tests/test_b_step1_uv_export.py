"""Kişi B Adım 1 doğrulama betiği: MediaPipe Tasks, UV önbelleği, GLB/OBJ/model.json ihracı."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import time

import numpy as np
import trimesh
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from backend.pipeline.export import export_textured_model
from backend.pipeline.uv_cache import (
    ROOT,
    build_or_load_uv_raster_cache,
    build_or_load_uv_template,
    load_obj_geometry,
    sample_texel_geometry,
)


def parse_glb_json(glb_bytes: bytes) -> tuple[dict, bytes]:
    magic, version, _ = struct.unpack_from("<III", glb_bytes, 0)
    assert magic == 0x46546C67 and version == 2
    json_len, json_type = struct.unpack_from("<II", glb_bytes, 12)
    assert json_type == 0x4E4F534A
    gltf = json.loads(glb_bytes[20 : 20 + json_len].decode("utf-8"))
    bin_offset = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", glb_bytes, bin_offset)
    assert bin_type == 0x004E4942
    bin_blob = glb_bytes[bin_offset + 8 : bin_offset + 8 + bin_len]
    return gltf, bin_blob


def main() -> None:
    # 1. MediaPipe Tasks modelleri açılıyor mu?
    lmk_model = ROOT / "backend" / "models" / "face_landmarker.task"
    seg_model = ROOT / "backend" / "models" / "selfie_multiclass_256x256.tflite"
    assert lmk_model.exists() and seg_model.exists(), "MediaPipe modelleri eksik"

    with mp_vision.FaceLandmarker.create_from_options(
        mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(lmk_model)),
            num_faces=1,
        )
    ) as _:
        pass

    with mp_vision.ImageSegmenter.create_from_options(
        mp_vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(seg_model)),
            output_category_mask=True,
        )
    ) as _:
        pass
    print("[OK] MediaPipe FaceLandmarker & ImageSegmenter Tasks API yüklendi.")

    # 2. UV şablonu ve 2048x2048 raster önbellek hızı
    t0 = time.perf_counter()
    verts, faces = load_obj_geometry()
    tpl = build_or_load_uv_template()
    rc = build_or_load_uv_raster_cache(tpl, size=2048)
    pos, nrm = sample_texel_geometry(verts, tpl, rc)
    t1 = time.perf_counter()
    assert verts.shape == (5023, 3) and faces.shape == (9976, 3)
    assert pos.shape == (len(rc.py), 3) and nrm.shape == (len(rc.py), 3)
    print(f"[OK] UV önbelleği (cached) + texel geometrisi: {t1 - t0:.3f} sn ({len(rc.py)} texel).")

    # 3. Normal bazlı sentetik test dokusu üret (yüz önden +Z sıcak ten, arkası koyu)
    tex = np.full((2048, 2048, 3), 180, dtype=np.uint8)
    skin_base = np.array([218.0, 174.0, 148.0], dtype=np.float32)
    shade = np.clip(0.55 + 0.45 * nrm[:, 2], 0.25, 1.0)[:, None]
    tex[rc.py, rc.px] = np.clip(skin_base * shade, 0, 255).astype(np.uint8)

    # 4. GLB + OBJ + MTL + PNG + model.json dışa aktarma
    out_dir = ROOT / "outputs" / "_test_step1"
    t2 = time.perf_counter()
    paths = export_textured_model(
        out_dir=out_dir,
        model_id="_test_step1",
        vertices_5023=verts,
        texture_rgb=tex,
        uv_template=tpl,
        stage_times={"uv_sample": round(t1 - t0, 3)},
    )
    t3 = time.perf_counter()
    print(f"[OK] Dışa aktarma süresi: {t3 - t2:.3f} sn")

    for k, p in paths.items():
        assert p.exists() and p.stat().st_size > 0, f"Eksik çıktı: {k}"

    # 5. GLB içeriğini doğrudan denetle
    glb_bytes = paths["glb"].read_bytes()
    gltf, bin_blob = parse_glb_json(glb_bytes)
    mat = gltf["materials"][0]
    pbr = mat["pbrMetallicRoughness"]
    assert abs(pbr["roughnessFactor"] - 0.85) < 1e-5, pbr
    assert abs(pbr.get("metallicFactor", 0.0) - 0.0) < 1e-5, pbr
    assert gltf["images"][0]["mimeType"] == "image/jpeg", gltf["images"][0]

    # TEXCOORD_0 V ekseni kontrolü: GLB (v_gltf = 1 - v_obj) -> piksel satırı py = v_gltf * (size-1) olmalı
    prim = gltf["meshes"][0]["primitives"][0]
    uv_acc = gltf["accessors"][prim["attributes"]["TEXCOORD_0"]]
    bv = gltf["bufferViews"][uv_acc["bufferView"]]
    uv_offset = bv.get("byteOffset", 0) + uv_acc.get("byteOffset", 0)
    uv_glb = np.frombuffer(bin_blob, dtype=np.float32, count=uv_acc["count"] * 2, offset=uv_offset).reshape(-1, 2)
    max_v_diff = float(np.max(np.abs(uv_glb[:, 1] - (1.0 - tpl.uvs[:, 1]))))
    assert max_v_diff < 1e-5, f"GLB UV V-ekseni uyuşmazlığı: {max_v_diff}"

    # _FLAME_INDEX kontrolü (C'nin NoseDeformer / çapa eşlemesi için şart)
    assert "_FLAME_INDEX" in prim["attributes"], prim["attributes"]
    fi_acc = gltf["accessors"][prim["attributes"]["_FLAME_INDEX"]]
    fi_bv = gltf["bufferViews"][fi_acc["bufferView"]]
    fi_offset = fi_bv.get("byteOffset", 0) + fi_acc.get("byteOffset", 0)
    fi_glb = np.frombuffer(bin_blob, dtype=np.float32, count=fi_acc["count"], offset=fi_offset)
    assert np.array_equal(np.round(fi_glb).astype(np.uint32), tpl.vmapping), "_FLAME_INDEX vmapping ile uyuşmuyor"

    # trimesh ile tekrar yükle
    loaded = trimesh.load(paths["glb"], force="mesh", process=False)
    assert len(loaded.vertices) == len(tpl.vmapping)
    assert len(loaded.faces) == 9976

    # model.json çapa kontrolü
    meta = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert meta["topology"]["flame_vertices"] == 5023
    assert "pronasale" in meta["anchors"] and len(meta["anchors"]["pronasale"]) == 3
    print(
        f"[OK] GLB doğrulandı: {len(loaded.vertices)} köşe, JPEG doku ({paths['glb'].stat().st_size // 1024} KB), "
        f"roughness={pbr['roughnessFactor']}, metallic={pbr.get('metallicFactor', 0.0)}, "
        f"UV V-uyumu max_err={max_v_diff:.2e}."
    )


if __name__ == "__main__":
    main()
