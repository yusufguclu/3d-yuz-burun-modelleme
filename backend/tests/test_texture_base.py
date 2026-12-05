"""Şablon model (assets/flame_base.obj) + gerçek klasördeki fotoğraflarla ilk doku denemesi.

Kullanım:
  python -m backend.tests.test_texture_base --input-dir data/yuz-A --out-dir outputs/yuz-A_base
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from backend.pipeline.export import export_textured_model
from backend.pipeline.texture import (
    DEFAULT_LANDMARKER_MODEL,
    DEFAULT_SEGMENTER_MODEL,
    CameraView,
    blend_multiview_texture,
    compute_person_and_hair_masks,
    estimate_camera_solvepnp,
    estimate_focal_px,
    load_image_rgb,
)
from backend.pipeline.uv_cache import (
    ROOT,
    build_or_load_uv_raster_cache,
    build_or_load_uv_template,
    load_obj_geometry,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Temel FLAME şablonu üzerinde ilk doku denemesi")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "yuz-A")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "yuz-A_base")
    parser.add_argument("--size", type=int, default=2048, choices=[1024, 2048])
    parser.add_argument("--no-buzzcut", action="store_true", help="Saçı silip 3-numara düz renk yapmayı kapat")
    args = parser.parse_args()

    t_total = time.perf_counter()
    verts, _ = load_obj_geometry()
    tpl = build_or_load_uv_template()
    rc = build_or_load_uv_raster_cache(tpl, size=args.size)

    photo_paths = sorted(
        p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not photo_paths:
        raise FileNotFoundError(f"Görüntü bulunamadı: {args.input_dir}")

    views: list[CameraView] = []
    t_pose = time.perf_counter()
    with (
        mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_LANDMARKER_MODEL)),
                num_faces=1,
            )
        ) as landmarker,
        mp_vision.ImageSegmenter.create_from_options(
            mp_vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_SEGMENTER_MODEL)),
                output_category_mask=True,
            )
        ) as segmenter,
    ):
        for p in photo_paths:
            img_rgb, f35 = load_image_rgb(p, max_dim=1600)
            h, w = img_rgb.shape[:2]
            f_px = estimate_focal_px(w, h, f35)
            cam = estimate_camera_solvepnp(
                image_rgb=img_rgb,
                vertices_5023=verts,
                view_id=p.stem,
                f_px=f_px,
                landmarker=landmarker,
            )
            if cam is None:
                print(f"[WARN] Yüz/poz bulunamadı, atlandı: {p.name}")
                continue
            cam.person_mask, cam.hair_mask, cam.hair_color_rgb = compute_person_and_hair_masks(
                img_rgb, segmenter=segmenter, exclude_hair_from_skin=not args.no_buzzcut
            )
            views.append(cam)
            print(
                f"[POSE] {p.name}: {w}x{h}, f={f_px:.1f}px, "
                f"reproj_err={cam.reproj_error_px:.2f}px, front={cam.is_front}"
            )
    t_pose_end = time.perf_counter()

    if not views:
        raise RuntimeError("Hiçbir fotoğrafta kamera pozu kestirilemedi.")

    t_tex = time.perf_counter()
    texture_rgb, stats = blend_multiview_texture(
        vertices_5023=verts,
        views=views,
        uv_template=tpl,
        raster_cache=rc,
        texture_size=args.size,
        use_multiband=True,
        buzzcut_scalp=not args.no_buzzcut,
        max_reproj_error_px=100.0,  # Şablon henüz kişiye oturtulmadığı için yüksek eşik
    )
    t_tex_end = time.perf_counter()

    cameras_meta = {v.view_id: v.to_dict() for v in views}
    t_exp = time.perf_counter()
    stage_times = {
        "pose_and_mask": round(t_pose_end - t_pose, 3),
        "texture_blend": round(t_tex_end - t_tex, 3),
    }
    paths = export_textured_model(
        out_dir=args.out_dir,
        model_id=args.input_dir.name,
        vertices_5023=verts,
        texture_rgb=texture_rgb,
        uv_template=tpl,
        cameras=cameras_meta,
        stage_times=stage_times,
    )
    t_exp_end = time.perf_counter()

    print(f"[TEX] Görünümler: {stats['views_used']}, kapsama: %{stats['coverage_pct']}")
    print(
        f"[TIME] pose+mask={t_pose_end - t_pose:.2f}s, "
        f"texture={t_tex_end - t_tex:.2f}s, export={t_exp_end - t_exp:.2f}s, "
        f"toplam={t_exp_end - t_total:.2f}s"
    )
    print(f"[OUT] GLB: {paths['glb']}")


if __name__ == "__main__":
    main()
