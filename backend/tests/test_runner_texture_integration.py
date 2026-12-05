"""B'nin `bake_texture` + `export_textured_model` + `runner` veri sözleşmesi testi."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend.pipeline import export as b_export
from backend.pipeline import texture as b_texture
from backend.pipeline.context import Context, Geometry, View
from backend.pipeline.uv_cache import ROOT, load_obj_geometry


def main() -> None:
    verts, faces = load_obj_geometry()
    out_dir = ROOT / "outputs" / "_test_runner_b"
    work_dir = ROOT / "workspace" / "_test_runner_b"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Sentetik 640x480 RGB görüntüler (kişi fotoğrafı olmadan sözleşme testi)
    rng = np.random.default_rng(42)
    img_front = np.full((480, 640, 3), [210, 170, 145], dtype=np.uint8)
    img_front[180:300, 260:380] = rng.integers(185, 225, size=(120, 120, 3), dtype=np.uint8)
    img_side = np.full((480, 640, 3), [200, 160, 138], dtype=np.uint8)

    # Sentetik kamera: baş (0, 0, 0), kamera z = +0.55m'den bakıyor (OpenCV: R=diag(1,-1,-1), t=[0,0,0.55])
    R_front = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    t_front = np.array([0.0, 0.0, 0.55], dtype=np.float32)
    ang = np.deg2rad(45.0)
    Ry = np.array(
        [[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]],
        dtype=np.float32,
    )
    R_side = R_front @ Ry
    t_side = np.array([0.0, 0.0, 0.55], dtype=np.float32)

    views = [
        View(
            index=0,
            filename="front.jpg",
            path=work_dir / "00.jpg",
            kind="image",
            slot="front",
            roles=["landmarks", "texture"],
            image=img_front,
            yaw=0.0,
            qc={"f35": 28.0},
        ),
        View(
            index=1,
            filename="video.mp4 @ 1.5 sn",
            path=work_dir / "01.mp4",
            kind="frame",
            slot="right_45",
            roles=["landmarks", "texture"],
            image=img_side,
            yaw=45.0,
            parent_index=2,
            frame_t=1.5,
        ),
    ]

    # 1. Durum: A'dan gelen geometry.cameras (farklı çözünürlükte 1280x960 ölçekleme testi dahil)
    geometry = Geometry(
        vertices=verts,
        faces=faces,
        cameras=[
            {
                "view_index": 0,
                "view_id": "front",
                "R": R_front.tolist(),
                "t": t_front.tolist(),
                "f": 1400.0,
                "cx": 640.0,
                "cy": 480.0,
                "width": 1280,
                "height": 960,
                "reproj_error_px": 1.2,
            },
            {
                "view_index": 1,
                "view_id": "right_45",
                "R": R_side.tolist(),
                "t": t_side.tolist(),
                "f": 700.0,
                "cx": 320.0,
                "cy": 240.0,
                "width": 640,
                "height": 480,
                "reproj_error_px": 1.8,
            },
        ],
        source="fit",
    )

    ctx = Context(model_id="_test_runner_b", out_dir=out_dir, work_dir=work_dir, safe_mode=False)
    tex = b_texture.bake_texture(views, geometry, ctx)
    assert tex.rgb is not None and tex.rgb.shape == (2048, 2048, 3)
    assert tex.metrics["camera_source"] == "geometry_cameras"
    assert set(tex.metrics["views_used"]) == {"front", "right_45_f1"}

    # 2. Durum: safe_mode=True iken video frame dışlanmalı
    ctx_safe = Context(model_id="_test_runner_b_safe", out_dir=out_dir, work_dir=work_dir, safe_mode=True)
    tex_safe = b_texture.bake_texture(views, geometry, ctx_safe)
    assert tex_safe.metrics["views_used"] == ["front"]

    # 3. Export testi (runner.py çağrısıyla aynı imza)
    paths = b_export.export_textured_model(
        ctx.out_dir, ctx.model_id, geometry.vertices, tex.rgb, cameras=geometry.cameras
    )
    meta = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert len(meta["anchors"]) >= 14
    assert meta["topology"]["glb_vertices"] == 5189
    print(
        f"[OK] runner/bake_texture sözleşme testi geçti: views={tex.metrics['views_used']}, "
        f"safe_views={tex_safe.metrics['views_used']}, anchors={len(meta['anchors'])}, "
        f"glb_verts={meta['topology']['glb_vertices']}"
    )


if __name__ == "__main__":
    main()
