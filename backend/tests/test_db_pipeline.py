"""D (io + qc + landmarks + video kareleri) + B (bake_texture + export) uçtan uca yerel testi.

Not: Makinede torch veya FLAME .pkl yoksa A (fit_geometry) atlanır ve temel şablon köşeleri kullanılır.
Kullanım:
  python -m backend.tests.test_db_pipeline --input-dir data/yuz-B --out-dir outputs/yuz-B_test
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from backend.pipeline import config, export as b_export, fit, io as d_io, landmarks as d_lmk, qc as d_qc, runner, texture as b_texture
from backend.pipeline.context import Context, Geometry, View
from backend.pipeline.uv_cache import ROOT, load_obj_geometry


def main() -> None:
    parser = argparse.ArgumentParser(description="D + B (ve varsa A) akış testi")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "yuz-B")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "yuz-B_test")
    parser.add_argument("--safe-mode", action="store_true")
    args = parser.parse_args()

    files = sorted(p for p in args.input_dir.iterdir() if p.is_file())
    views: list[View] = []
    for idx, p in enumerate(files):
        ext = p.suffix.lower()
        if ext in config.IMAGE_EXTS:
            kind = "image"
        elif ext in config.VIDEO_EXTS:
            kind = "video"
        else:
            continue
        views.append(View(index=idx, filename=p.name, path=p, kind=kind))

    work_dir = ROOT / "workspace" / f"_test_{args.input_dir.name}"
    work_dir.mkdir(parents=True, exist_ok=True)
    ctx = Context(model_id=args.input_dir.name, out_dir=args.out_dir, work_dir=work_dir, safe_mode=args.safe_mode)

    t0 = time.perf_counter()
    # 1) Girdi + Noktalar + Video (D)
    frame_views: list[View] = []
    for v in views:
        if v.kind == "image":
            v.image = d_io.load_image(v.path)
            res = d_qc.analyze_image(v.image, slot_hint=None)
            face = res.pop("_face", None)
            v.qc = res
            v.yaw = res.get("yaw")
            if face is not None:
                v.landmarks, v.transform = face.landmarks, face.transform
                v.pitch, v.roll = face.pitch, face.roll
            if res.get("slot_guess"):
                v.slot, v.slot_source = res["slot_guess"], "auto"
            v.roles = (["landmarks"] if res.get("face_found") else []) + ["texture"]
            print(f"[D-IMG] {v.filename}: slot={v.slot}, yaw={v.yaw}, f35={res.get('f35')}, warns={[w['code'] for w in res.get('warnings', [])]}")
        elif v.kind == "video" and not ctx.safe_mode:
            res = d_qc.analyze_video(v.path, keep_images=True)
            selected = res.pop("selected", [])
            v.qc = res
            fvs = runner._frame_views(v, selected, start=len(views) + len(frame_views))
            frame_views.extend(fvs)
            tex_frames = [fv for fv in fvs if "texture" in fv.roles]
            print(f"[D-VID] {v.filename}: secilen={len(fvs)}, texture_rolu={len(tex_frames)}, yaws={[round(fv.yaw,1) if fv.yaw is not None else None for fv in fvs]}")

    views.extend(frame_views)
    t_d = time.perf_counter()

    # 2) Geometri (A — varsa; yoksa flame_base şablonu)
    geometry = fit.fit_geometry(views, ctx)
    if geometry is None or geometry.vertices is None:
        base_verts, base_faces = load_obj_geometry()
        geometry = Geometry(vertices=base_verts, faces=base_faces, source="template")
        print(f"[A-SKIP] Fit yok ({ctx.debug.get('fit', 'fallback')}); şablon köşeleri kullanılıyor.")
    else:
        print(f"[A-FIT] Oturtma tamamlandı: source={geometry.source}, cameras={len(geometry.cameras)}")
    t_a = time.perf_counter()

    # 3) Doku + Dışa aktarma (B)
    tex = b_texture.bake_texture(views, geometry, ctx)
    t_b_tex = time.perf_counter()
    paths = b_export.export_textured_model(
        ctx.out_dir, ctx.model_id, geometry.vertices, tex.rgb, cameras=geometry.cameras
    )
    t_b_exp = time.perf_counter()

    print(f"[B-TEX] metrics={tex.metrics}")
    print(
        f"[TIME] D(qc+video)={t_d - t0:.2f}s, A(fit)={t_a - t_d:.2f}s, "
        f"B(tex)={t_b_tex - t_a:.2f}s, B(exp)={t_b_exp - t_b_tex:.2f}s, toplam={t_b_exp - t0:.2f}s"
    )
    print(f"[OUT] {paths['glb']}")


if __name__ == "__main__":
    main()
