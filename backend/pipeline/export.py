"""Dokulu 3D kafa modeli (GLB, OBJ+MTL+PNG) ve çapa sözleşmesi (model.json) dışa aktarıcısı."""
from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from .uv_cache import (
    ROOT,
    UVTemplate,
    build_or_load_uv_template,
    compute_vertex_normals,
)

DEFAULT_ANCHORS_PATH = ROOT / "assets" / "flame_anchors.json"

# Ayberk'in assets/flame_anchors.json dosyasıyla birebir uyumlu bölünmemiş FLAME (0..5022) indeksleri
DEFAULT_ANCHOR_VERTICES: dict[str, int] = {
    "glabella": 3540,
    "nasion": 3572,
    "rhinion": 3561,
    "supratip": 3508,
    "pronasale": 3564,
    "columella": 3571,
    "subnasale": 3551,
    "labrale_superius": 3543,
    "dorsum_r": 2802,
    "dorsum_l": 1685,
    "alar_crest_r": 2763,
    "alar_crest_l": 1646,
    "alar_base_r": 2747,
    "alar_base_l": 1611,
}


def load_anchor_indices(anchors_path: Path = DEFAULT_ANCHORS_PATH) -> dict[str, int]:
    """Bölünmemiş FLAME çapa köşe indekslerini yükler (dosya yoksa yerleşik tabloyu kullanır)."""
    if anchors_path.exists():
        raw = json.loads(anchors_path.read_text(encoding="utf-8"))
        anchors = raw.get("anchors", {})
        parsed = {k: int(v["vertex"]) for k, v in anchors.items() if isinstance(v, dict) and "vertex" in v}
        if parsed:
            return parsed
    return dict(DEFAULT_ANCHOR_VERTICES)


def compute_anchor_coordinates(
    vertices_5023: np.ndarray,
    anchor_indices: dict[str, int] | None = None,
) -> dict[str, list[float]]:
    """5.023 köşeli kişiye özel mesh üzerinden çapa 3D koordinatlarını (metre) çıkarır."""
    indices = anchor_indices if anchor_indices is not None else load_anchor_indices()
    return {
        name: [round(float(x), 6) for x in vertices_5023[idx]]
        for name, idx in indices.items()
    }


def _encode_jpeg_image(texture_rgb: np.ndarray, quality: int = 92) -> Image.Image:
    """NumPy RGB görüntüsünü trimesh GLB exporter'ın JPEG olarak gömeceği PIL nesnesine çevirir."""
    pil_rgb = Image.fromarray(np.clip(texture_rgb, 0, 255).astype(np.uint8), mode="RGB")
    buf = BytesIO()
    pil_rgb.save(buf, format="JPEG", quality=quality, subsampling=0)
    buf.seek(0)
    jpeg_img = Image.open(buf)
    jpeg_img.load()
    return jpeg_img


def write_obj_mtl_png(
    out_dir: Path,
    uv_verts: np.ndarray,
    uv_normals: np.ndarray,
    uvs: np.ndarray,
    uv_faces: np.ndarray,
    texture_rgb: np.ndarray,
) -> tuple[Path, Path, Path]:
    """model.obj, model.mtl ve texture.png dosyalarını yazar."""
    obj_path = out_dir / "model.obj"
    mtl_path = out_dir / "model.mtl"
    png_path = out_dir / "texture.png"

    Image.fromarray(np.clip(texture_rgb, 0, 255).astype(np.uint8), mode="RGB").save(
        png_path, format="PNG", compress_level=1
    )

    mtl_text = (
        "# 3D Yüz ve Burun Modelleme\n"
        "newmtl skin\n"
        "Ka 1.000 1.000 1.000\n"
        "Kd 1.000 1.000 1.000\n"
        "Ks 0.050 0.050 0.050\n"
        "Ns 10.0\n"
        "d 1.0\n"
        "illum 2\n"
        "map_Kd texture.png\n"
    )
    mtl_path.write_text(mtl_text, encoding="utf-8")

    lines = [
        "# FLAME 2023 Open kişiye özel dokulu kafa (metre; +Y yukarı, +Z ileri, +X kişinin solu)",
        "mtllib model.mtl",
        "o head",
        "usemtl skin",
    ]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in uv_verts]
    lines += [f"vt {u:.6f} {v:.6f}" for u, v in uvs]
    lines += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in uv_normals]
    lines += [f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}" for a, b, c in (uv_faces + 1)]
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return obj_path, mtl_path, png_path


def export_textured_model(
    out_dir: Path,
    model_id: str,
    vertices_5023: np.ndarray,
    texture_rgb: np.ndarray,
    uv_template: UVTemplate | None = None,
    cameras: dict[str, Any] | list[dict[str, Any]] | None = None,
    stage_times: dict[str, float] | None = None,
    roughness: float = 0.85,
    metallic: float = 0.0,
    jpeg_quality: int = 95,
) -> dict[str, Path]:
    """Dokulu GLB, OBJ+MTL+PNG ve model.json dosyalarını `out_dir` altına yazar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tpl = uv_template if uv_template is not None else build_or_load_uv_template()

    verts_5023 = np.asarray(vertices_5023, dtype=np.float32)
    if verts_5023.shape != (5023, 3):
        raise ValueError(f"Beklenen mesh boyutu (5023, 3), gelen: {verts_5023.shape}")

    normals_5023 = compute_vertex_normals(verts_5023, tpl.base_faces)
    uv_verts = verts_5023[tpl.vmapping]
    uv_normals = normals_5023[tpl.vmapping]

    jpeg_img = _encode_jpeg_image(texture_rgb, quality=jpeg_quality)
    material = PBRMaterial(
        name="skin",
        baseColorTexture=jpeg_img,
        roughnessFactor=float(roughness),
        metallicFactor=float(metallic),
        doubleSided=False,
    )
    visual = TextureVisuals(uv=tpl.uvs, material=material)
    mesh = trimesh.Trimesh(
        vertices=uv_verts,
        faces=tpl.uv_faces,
        vertex_normals=uv_normals,
        vertex_attributes={"_FLAME_INDEX": tpl.vmapping.astype(np.float32)},
        visual=visual,
        process=False,
    )

    glb_path = out_dir / "model.glb"
    glb_bytes = trimesh.exchange.gltf.export_glb(mesh, include_normals=True)
    glb_path.write_bytes(glb_bytes)

    obj_path, mtl_path, png_path = write_obj_mtl_png(
        out_dir=out_dir,
        uv_verts=uv_verts,
        uv_normals=uv_normals,
        uvs=tpl.uvs,
        uv_faces=tpl.uv_faces,
        texture_rgb=texture_rgb,
    )

    anchors = compute_anchor_coordinates(verts_5023)
    model_meta = {
        "model_id": model_id,
        "units": {"mesh": "m", "tools": "mm", "angle": "deg"},
        "axes": {"up": "+Y", "forward": "+Z", "left": "+X", "right": "-X"},
        "topology": {
            "flame_vertices": 5023,
            "glb_vertices": int(len(uv_verts)),
            "faces": int(len(tpl.uv_faces)),
        },
        "anchors": anchors,
        "cameras": cameras if cameras is not None else {},
        "stage_times": stage_times if stage_times is not None else {},
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    json_path = out_dir / "model.json"
    json_path.write_text(json.dumps(model_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "glb": glb_path,
        "obj": obj_path,
        "mtl": mtl_path,
        "texture": png_path,
        "json": json_path,
    }
